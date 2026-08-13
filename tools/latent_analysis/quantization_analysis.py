#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.latent_analysis.latent_io import load_normalization, load_sequences, write_csv, write_json
from tools.latent_analysis.quantization_utils import code_flip_statistics, no_flip_auc, trace_split_rvq
from tools.latent_analysis.analysis_statistics import normalize_direction, paired_summary


def build_direction(
    family: str,
    latent: np.ndarray,
    frame: int,
    rng: np.random.Generator,
    basis: np.ndarray | None,
    slow: np.ndarray | None,
    fast: np.ndarray | None,
) -> np.ndarray:
    if family == "random":
        direction = rng.standard_normal(latent.shape[1])
    elif family == "motion":
        direction = latent[frame] - latent[max(0, frame - 1)]
    elif family == "curvature":
        direction = latent[min(len(latent) - 1, frame + 1)] - 2 * latent[frame] + latent[max(0, frame - 1)]
    elif family in {"slow", "fast"}:
        if basis is None:
            raise ValueError(f"{family} direction requires --subspaces")
        indices = slow if family == "slow" else fast
        weights = rng.standard_normal(len(indices))
        direction = basis[:, indices] @ weights
    else:
        raise ValueError(family)
    return normalize_direction(direction).astype(np.float32)


def apply_local_perturbation(latent: np.ndarray, frame: int, delta: float, direction: np.ndarray) -> np.ndarray:
    output = latent.copy()
    output[frame] += delta * direction
    return output


def plot_outputs(robustness_rows: list[dict], stage_rows: list[dict], output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    if robustness_rows:
        for metric in ("local_q0_flip", "local_any_flip", "local_changed_codebooks", "any_flip"):
            fig, ax = plt.subplots(figsize=(8, 5))
            groups = sorted({(row["method"], row["direction_family"]) for row in robustness_rows})
            for method, family in groups:
                subset = [row for row in robustness_rows if row["method"] == method and row["direction_family"] == family]
                scales = sorted({abs(float(row["alpha"])) for row in subset})
                values = [np.mean([float(row[metric]) for row in subset if abs(float(row["alpha"])) == scale]) for scale in scales]
                ax.plot(scales, values, marker="o", label=f"{method}/{family}")
            ax.set(xlabel="|alpha| x median natural motion", ylabel=metric.replace("_", " "))
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(figure_dir / f"robustness_{metric}.png", dpi=180)
            plt.close(fig)
    if stage_rows:
        fig, ax = plt.subplots(figsize=(9, 5))
        for method in sorted({row["method"] for row in stage_rows}):
            subset = [row for row in stage_rows if row["method"] == method]
            stages = sorted({int(row["codebook"]) for row in subset})
            values = [np.mean([float(row["normalized_margin_mean"]) for row in subset if int(row["codebook"]) == stage]) for stage in stages]
            ax.plot(stages, values, marker=".", label=method)
        ax.set(xlabel="RVQ codebook", ylabel="Mean normalized margin")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figure_dir / "rvq_normalized_margin_by_stage.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="method=path[:field]")
    parser.add_argument("--target-method", default="ground_truth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subspaces", type=Path)
    parser.add_argument("--max-utterances", type=int, default=500)
    parser.add_argument("--num-quantizers", type=int, default=32)
    parser.add_argument("--distance-chunk-size", type=int, default=2048)
    parser.add_argument("--perturbation-scales", type=float, nargs="+", default=[-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0])
    parser.add_argument("--direction-families", nargs="+", default=["random", "motion", "curvature", "slow", "fast"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    complete = args.output_dir / "COMPLETE"
    if args.resume and complete.exists():
        print(f"already complete: {args.output_dir}")
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    basis = slow = fast = None
    if args.subspaces:
        data = np.load(args.subspaces)
        _, flow_std = load_normalization(REPO_ROOT)
        # A direction in standardized Flow coordinates maps to raw Mimi by
        # elementwise multiplication with the static standard deviation.
        basis = flow_std[:, None] * data["pca_basis"]
        slow = data["spectral_slow"]
        fast = data["spectral_fast"]
    rng = np.random.default_rng(args.seed)

    sequences_by_method = {}
    for spec in args.input:
        sequences = load_sequences(spec, REPO_ROOT, "raw_mimi")[: args.max_utterances]
        sequences_by_method[sequences[0].method] = sequences

    traces = {}
    sample_rows = []
    stage_rows = []
    transition_rows = []
    for method, sequences in sequences_by_method.items():
        traces[method] = {}
        for sequence in sequences:
            latent = torch.from_numpy(sequence.latent).to(device).float().T.unsqueeze(0)
            trace = trace_split_rvq(model.quantizer, latent, args.num_quantizers, args.distance_chunk_size)
            traces[method][sequence.sample_id] = {key: value.cpu() for key, value in trace.items()}
            sample_rows.append(
                {
                    "sample_id": sequence.sample_id,
                    "split": sequence.split,
                    "method": method,
                    "n_frames": latent.shape[-1],
                    "q0_margin_mean": float(trace["margin"][:, 0].mean().item()),
                    "q0_normalized_margin_mean": float(trace["normalized_margin"][:, 0].mean().item()),
                    "all_margin_mean": float(trace["margin"].mean().item()),
                    "all_normalized_margin_mean": float(trace["normalized_margin"].mean().item()),
                }
            )
            for codebook in range(args.num_quantizers):
                stage_rows.append(
                    {
                        "sample_id": sequence.sample_id,
                        "split": sequence.split,
                        "method": method,
                        "codebook": codebook,
                        "nearest_distance_mean": float(trace["nearest_distance"][:, codebook].mean().item()),
                        "second_distance_mean": float(trace["second_distance"][:, codebook].mean().item()),
                        "margin_mean": float(trace["margin"][:, codebook].mean().item()),
                        "normalized_margin_mean": float(trace["normalized_margin"][:, codebook].mean().item()),
                        "residual_norm_mean": float(trace["residual_norm"][:, codebook].mean().item()),
                    }
                )
            q0_codes = trace["codes"][0, 0]
            q0_book = model.quantizer.semantic_residual_vector_quantizer.layers[0].codebook.embed.float()
            if len(q0_codes) > 1:
                distances = torch.linalg.vector_norm(q0_book[q0_codes[1:]] - q0_book[q0_codes[:-1]], dim=-1)
                for index, value in enumerate(distances.cpu().tolist(), start=1):
                    transition_rows.append(
                        {
                            "sample_id": sequence.sample_id,
                            "method": method,
                            "frame": index,
                            "q0_changed": bool(q0_codes[index] != q0_codes[index - 1]),
                            "q0_embedding_distance": value,
                            "q0_margin": float(trace["margin"][0, 0, index].item()),
                        }
                    )

    agreement_rows = []
    if args.target_method in traces:
        target = traces[args.target_method]
        for method, method_traces in traces.items():
            for sample_id in sorted(set(target) & set(method_traces)):
                ref = target[sample_id]["codes"]
                cur = method_traces[sample_id]["codes"]
                length = min(ref.shape[-1], cur.shape[-1])
                stats = code_flip_statistics(ref[..., :length], cur[..., :length])
                target_q0 = ref[0, 0, :length]
                transition = torch.zeros(length, dtype=torch.bool)
                if length > 1:
                    transition[1:] = target_q0[1:].ne(target_q0[:-1])
                stable = ~transition
                q0_equal = ref[0, 0, :length].eq(cur[0, 0, :length])
                tuple_equal = ref[0, :, :length].eq(cur[0, :, :length]).all(dim=0)
                agreement_rows.append(
                    {
                        "sample_id": sample_id,
                        "method": method,
                        "target_method": args.target_method,
                        "q0_agreement": 1.0 - float(stats["q0_flip"].item()),
                        "any_codebook_agreement": 1.0 - float(stats["any_flip"].item()),
                        "changed_codebooks_mean": float(stats["changed_codebooks_mean"].item()),
                        "hamming_mean": float(stats["hamming_mean"].item()),
                        "full_tuple_agreement": float(stats["full_tuple_agreement"].item()),
                        "q0_agreement_transition": float(q0_equal[transition].float().mean().item()) if transition.any() else float("nan"),
                        "q0_agreement_stable": float(q0_equal[stable].float().mean().item()) if stable.any() else float("nan"),
                        "full_tuple_agreement_transition": float(tuple_equal[transition].float().mean().item()) if transition.any() else float("nan"),
                        "full_tuple_agreement_stable": float(tuple_equal[stable].float().mean().item()) if stable.any() else float("nan"),
                    }
                )

    robustness_rows = []
    for method, sequences in sequences_by_method.items():
        for sequence in sequences:
            if len(sequence.latent) < 3:
                continue
            frame = len(sequence.latent) // 2
            motion_scale = float(np.median(np.linalg.norm(np.diff(sequence.latent, axis=0), axis=1)))
            reference = traces[method][sequence.sample_id]["codes"]
            for family in args.direction_families:
                direction = build_direction(family, sequence.latent, frame, rng, basis, slow, fast)
                for alpha in args.perturbation_scales:
                    perturbed = apply_local_perturbation(sequence.latent, frame, alpha * motion_scale, direction)
                    latent = torch.from_numpy(perturbed).to(device).float().T.unsqueeze(0)
                    codes = model.quantizer.encode(latent, args.num_quantizers).transpose(0, 1).cpu()
                    stats = code_flip_statistics(reference, codes)
                    changed_local = reference[:, :, frame].ne(codes[:, :, frame])
                    robustness_rows.append(
                        {
                            "sample_id": sequence.sample_id,
                            "method": method,
                            "direction_family": family,
                            "alpha": alpha,
                            "natural_motion_scale": motion_scale,
                            **{key: float(value.item()) for key, value in stats.items()},
                            "local_q0_flip": float(changed_local[:, 0].float().mean().item()),
                            "local_any_flip": float(changed_local.any(dim=1).float().mean().item()),
                            "local_changed_codebooks": float(changed_local.float().sum(dim=1).mean().item()),
                        }
                    )

    robustness_summary = []
    for method in sequences_by_method:
        for family in args.direction_families:
            subset = [row for row in robustness_rows if row["method"] == method and row["direction_family"] == family]
            if not subset:
                continue
            scales = torch.tensor([abs(float(row["alpha"])) for row in subset])
            any_flip = torch.tensor([float(row["local_any_flip"]) for row in subset])
            robustness_summary.append(
                {
                    "method": method,
                    "direction_family": family,
                    "n_observations": len(subset),
                    "quantization_robustness_no_flip_auc": no_flip_auc(scales, any_flip),
                    "q0_flip_mean": float(np.mean([row["q0_flip"] for row in subset])),
                    "any_flip_mean": float(np.mean([row["any_flip"] for row in subset])),
                    "changed_codebooks_mean": float(np.mean([row["changed_codebooks_mean"] for row in subset])),
                    "local_q0_flip_mean": float(np.mean([row["local_q0_flip"] for row in subset])),
                    "local_any_flip_mean": float(np.mean([row["local_any_flip"] for row in subset])),
                    "local_changed_codebooks_mean": float(np.mean([row["local_changed_codebooks"] for row in subset])),
                }
            )

    paired_rows = []
    agreement_metrics = [
        ("q0_agreement", True),
        ("any_codebook_agreement", True),
        ("changed_codebooks_mean", False),
        ("hamming_mean", False),
        ("full_tuple_agreement", True),
        ("q0_agreement_transition", True),
        ("q0_agreement_stable", True),
        ("full_tuple_agreement_transition", True),
        ("full_tuple_agreement_stable", True),
    ]
    methods = sorted({row["method"] for row in agreement_rows})
    for pair_index, (baseline, candidate) in enumerate(itertools.combinations(methods, 2)):
        base = {row["sample_id"]: row for row in agreement_rows if row["method"] == baseline}
        current = {row["sample_id"]: row for row in agreement_rows if row["method"] == candidate}
        ids = sorted(set(base) & set(current))
        for metric, higher_better in agreement_metrics:
            differences = [
                (current[sample_id][metric] - base[sample_id][metric])
                if higher_better
                else (base[sample_id][metric] - current[sample_id][metric])
                for sample_id in ids
            ]
            paired_rows.append(
                {
                    "baseline": baseline,
                    "candidate": candidate,
                    "metric": metric,
                    "difference_definition": "positive favors candidate",
                    **paired_summary(differences, args.n_bootstrap, args.seed + pair_index),
                }
            )

    write_csv(args.output_dir / "per_sample.csv", sample_rows)
    write_csv(args.output_dir / "per_stage.csv", stage_rows)
    write_csv(args.output_dir / "target_code_agreement.csv", agreement_rows)
    write_csv(args.output_dir / "perturbation_robustness.csv", robustness_rows)
    write_csv(args.output_dir / "summary.csv", robustness_summary)
    write_csv(args.output_dir / "paired_method_comparisons.csv", paired_rows)
    write_csv(args.output_dir / "q0_transition_strength.csv", transition_rows)
    plot_outputs(robustness_rows, stage_rows, args.output_dir)
    write_json(
        args.output_dir / "metadata.json",
        {
            "inputs": args.input,
            "target_method": args.target_method,
            "num_quantizers": args.num_quantizers,
            "perturbation_scales": args.perturbation_scales,
            "direction_families": args.direction_families,
            "seed": args.seed,
            "n_bootstrap": args.n_bootstrap,
            "representation": "raw pre-quantization Mimi embedding [B,512,T]",
            "rvq_note": "semantic and acoustic RVQs are traced independently; residuals are sequential within each RVQ",
            "robustness_score": "trapezoidal area under 1-local_any_flip versus |alpha|, divided by sampled |alpha| span",
            "interpretation_warning": "lower flip probability is not automatically better at natural speech transitions",
        },
    )
    complete.touch()


if __name__ == "__main__":
    main()
