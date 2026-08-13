"""Evaluate Mimi semantic-code realization for oracle-semantic generations."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import MimiModel

from tcfm_redesign_metrics import load_audio


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def manifest_index(path):
    output = {}
    for row in read_rows(path):
        key = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        output[key] = row
        output[row.get("utt_id", key)] = row
    return output


@torch.no_grad()
def encode(model, waveform, sample_rate, device, quantizers):
    if sample_rate != model.config.sampling_rate:
        import torchaudio.functional as AF

        waveform = AF.resample(waveform, sample_rate, model.config.sampling_rate)
    encoded = model.encode(waveform.unsqueeze(0).to(device), num_quantizers=quantizers)
    codes = encoded.audio_codes
    # Transformers Mimi returns [batch, codebooks, frames].
    if codes.ndim == 4:
        codes = codes[:, 0]
    return codes.squeeze(0).transpose(0, 1).long().cpu()


def edit_counts(reference, hypothesis):
    rows, columns = len(reference) + 1, len(hypothesis) + 1
    cost = np.zeros((rows, columns), dtype=np.int32)
    operation = np.empty((rows, columns), dtype=object)
    cost[:, 0] = np.arange(rows)
    cost[0, :] = np.arange(columns)
    operation[1:, 0] = "deletion"
    operation[0, 1:] = "insertion"
    for i in range(1, rows):
        for j in range(1, columns):
            if reference[i - 1] == hypothesis[j - 1]:
                cost[i, j], operation[i, j] = cost[i - 1, j - 1], "match"
            else:
                candidates = [
                    (cost[i - 1, j - 1] + 1, "substitution"),
                    (cost[i - 1, j] + 1, "deletion"),
                    (cost[i, j - 1] + 1, "insertion"),
                ]
                cost[i, j], operation[i, j] = min(candidates, key=lambda item: item[0])
    counts = {"substitution": 0, "deletion": 0, "insertion": 0}
    i, j = len(reference), len(hypothesis)
    while i or j:
        current = operation[i, j]
        if current == "match":
            i, j = i - 1, j - 1
        elif current == "substitution":
            counts[current] += 1
            i, j = i - 1, j - 1
        elif current == "deletion":
            counts[current] += 1
            i -= 1
        else:
            counts["insertion"] += 1
            j -= 1
    counts["distance"] = int(cost[-1, -1])
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--generated_csv", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--model_name", default="kyutai/mimi")
    parser.add_argument("--num_quantizers", type=int, default=16)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--local_files_only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Mimi re-encoding must run in a Slurm GPU allocation")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = output_dir / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    model = MimiModel.from_pretrained(
        args.model_name, local_files_only=args.local_files_only
    ).to(device).eval()
    references = manifest_index(args.manifest)
    output = []
    for row in read_rows(args.generated_csv):
        if not row.get("conditioning_semantic_tokens"):
            raise ValueError("input is not an oracle-semantic generation CSV")
        record_path = sample_dir / f"{row['sample_id']}.json"
        archive_path = sample_dir / f"{row['sample_id']}.npz"
        if record_path.is_file() and archive_path.is_file():
            with open(record_path) as handle:
                output.append(json.load(handle))
            print(f"skip_completed={row['sample_id']}", flush=True)
            continue
        reference_row = references[row["prompt_id"]]
        generated = load_audio(row["wav_path"], args.sample_rate)
        natural = load_audio(
            Path(args.audio_root) / reference_row["path"],
            args.sample_rate,
            duration_sec=args.prefix_sec + args.future_sec,
        )
        generated_codes = encode(model, generated, args.sample_rate, device, args.num_quantizers)
        natural_codes = encode(model, natural, args.sample_rate, device, args.num_quantizers)
        prefix_frames = int(round(args.prefix_sec * 12.5))
        generated_future = generated_codes[prefix_frames:]
        natural_future = natural_codes[prefix_frames:]
        intended = torch.tensor(json.loads(row["conditioning_semantic_tokens"]), dtype=torch.long)[:, 0]
        length = min(len(intended), len(generated_future))
        intended_aligned = intended[:length]
        recovered_q0 = generated_future[:length, 0]
        edits = edit_counts(intended.tolist(), generated_future[:, 0].tolist())
        result = {
            "sample_id": row["sample_id"],
            "prompt_id": row["prompt_id"],
            "method": row["method"],
            "training_seed": row.get("training_seed", 0),
            "inference_seed": row.get("inference_seed"),
            "semantic_q0_frame_agreement": float((intended_aligned == recovered_q0).float().mean().item()),
            "semantic_q0_dtw_agreement": 1.0 - edits["distance"] / max(len(intended), len(generated_future), 1),
            "semantic_q0_substitution_rate": edits["substitution"] / max(len(intended), 1),
            "semantic_q0_deletion_rate": edits["deletion"] / max(len(intended), 1),
            "semantic_q0_insertion_rate": edits["insertion"] / max(len(intended), 1),
            "intended_frames": len(intended),
            "recovered_frames": len(generated_future),
        }
        paired_length = min(len(generated_future), len(natural_future))
        codebooks = min(generated_future.shape[1], natural_future.shape[1])
        paired_generated = generated_future[:paired_length, :codebooks]
        paired_natural = natural_future[:paired_length, :codebooks]
        agreement = paired_generated == paired_natural
        result["reference_rvq_full_code_agreement"] = float(agreement.float().mean().item())
        result["reference_rvq_full_frame_agreement"] = float(
            agreement.all(dim=1).float().mean().item()
        )
        result["reference_rvq_changed_any_code_rate"] = float(
            (~agreement).any(dim=1).float().mean().item()
        )
        result["reference_rvq_mean_changed_codebooks"] = float(
            (~agreement).float().sum(dim=1).mean().item()
        )
        for codebook in range(codebooks):
            result[f"reference_rvq_codebook_{codebook}_agreement"] = float(
                agreement[:, codebook].float().mean().item()
            )
        output.append(result)
        temporary_archive = archive_path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez_compressed(
            temporary_archive,
            generated_future_codes=generated_future.numpy(),
            natural_future_codes=natural_future.numpy(),
            intended_q0=intended.numpy(),
        )
        os.replace(temporary_archive, archive_path)
        temporary_record = record_path.with_suffix(f".{os.getpid()}.tmp")
        with open(temporary_record, "w") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
        os.replace(temporary_record, record_path)
        print(f"completed={row['sample_id']}", flush=True)
    write_rows(output_dir / "per_sample_semantic_code_realization.csv", output)
    with open(output_dir / "interpretation.json", "w") as handle:
        json.dump(
            {
                "semantic_q0": "Agreement with the first-codebook semantic sequence supplied during oracle-semantic generation.",
                "reference_rvq": "Paired reference diagnostic against natural future codes; these acoustic codebooks were not supplied as generation conditions.",
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
