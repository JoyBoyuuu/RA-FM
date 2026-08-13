"""Score an audio manifest with unnormalized Flow-SLM q0 likelihood."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import munch
import torch
import torchaudio
import torchaudio.functional as AF
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.benchmarks.semantic_likelihood import score_waveforms, semantic_parameter_hashes
from tools.evaluation.eval_tcfm_decoded import apply_adaptation
from trainer import LanguageModeling


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fallback_fields):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or fallback_fields)
        writer.writeheader()
        writer.writerows(rows)


def load_model(checkpoint, config, adaptation, device):
    with open(config) as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = type("Args", (), {"ignore_eos": True, "use_k_future_tokens": 1})()
    model = LanguageModeling(model_args, conf)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "epoch" in state:
        state = state["state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"base missing={len(missing)} unexpected={len(unexpected)} "
        f"missing_keys={missing[:5]} unexpected_keys={unexpected[:5]}",
        flush=True,
    )
    allowed_unexpected = {"gslm_pipeline.ssl_model.resample.kernel"}
    if missing or set(unexpected) - allowed_unexpected:
        raise RuntimeError(
            f"base checkpoint contract mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    if adaptation:
        apply_adaptation(model, adaptation, device)
    return model.eval()


def load_waveform(path, sample_rate):
    waveform, source_rate = torchaudio.load(path)
    waveform = waveform.mean(dim=0)
    if source_rate != sample_rate:
        waveform = AF.resample(waveform, source_rate, sample_rate)
    return waveform.float()


def score_batch(model, batch, device):
    # The pipeline rounds relative lengths against the padded encoded sequence.
    # Score each utterance alone so q0 targets and scores cannot depend on its batch mates.
    ids = []
    scores = []
    counts = []
    for audio_id, waveform in batch:
        waveform = waveform.unsqueeze(0).to(device=device, dtype=torch.bfloat16)
        relative_length = torch.ones(1, device=device, dtype=torch.float32)
        score, count, _, _ = score_waveforms(model, waveform, relative_length)
        ids.append(audio_id)
        scores.append(score.float().cpu())
        counts.append(count.cpu())
    return ids, torch.cat(scores), torch.cat(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--audio_root", default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--training_seed", type=int, default=0)
    parser.add_argument("--ckpt_path", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--adaptation_ckpt", default=None)
    parser.add_argument("--sample_rate", type=int, default=24000)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--expected_semantic_hash", default=None)
    parser.add_argument("--hash_only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("semantic likelihood scoring must run in a Slurm GPU allocation")

    device = torch.device("cuda")
    output_dir = Path(args.output_dir)
    record_dir = output_dir / "records"
    output_dir.mkdir(parents=True, exist_ok=True)
    record_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(args.ckpt_path, args.conf_path, args.adaptation_ckpt, device)
    hashes = semantic_parameter_hashes(model)
    hashes.update(
        {
            "method": args.method,
            "training_seed": args.training_seed,
            "base_checkpoint": str(Path(args.ckpt_path).resolve()),
            "adaptation_checkpoint": (
                str(Path(args.adaptation_ckpt).resolve()) if args.adaptation_ckpt else ""
            ),
        }
    )
    if args.expected_semantic_hash and hashes["overall_sha256"] != args.expected_semantic_hash:
        raise AssertionError(
            f"semantic hash mismatch: {hashes['overall_sha256']} != {args.expected_semantic_hash}"
        )
    with open(output_dir / "semantic_hash.json", "w") as handle:
        json.dump(hashes, handle, indent=2, sort_keys=True)
    if args.hash_only:
        return
    if not args.manifest or not args.audio_root:
        parser.error("--manifest and --audio_root are required unless --hash_only is used")
    model = model.to(device).to(torch.bfloat16).eval()

    manifest_rows = read_csv(args.manifest)
    selected = manifest_rows[args.offset :]
    if args.limit > 0:
        selected = selected[: args.limit]
    audio_root = Path(args.audio_root)
    failures = []
    for start in range(0, len(selected), args.batch_size):
        pending = []
        pending_rows = []
        for row in selected[start : start + args.batch_size]:
            audio_id = row["audio_id"]
            record_path = record_dir / f"{audio_id}.json"
            if record_path.is_file():
                continue
            try:
                value = load_waveform(audio_root / row["path"], args.sample_rate)
                pending.append((audio_id, value))
                pending_rows.append(row)
            except Exception as error:
                failures.append({"audio_id": audio_id, "error": repr(error)})
        if not pending:
            continue
        try:
            ids, scores, counts = score_batch(model, pending, device)
            for audio_id, score, token_count, source in zip(ids, scores, counts, pending_rows):
                result = {
                    **source,
                    "audio_id": audio_id,
                    "method": args.method,
                    "training_seed": args.training_seed,
                    "semantic_log_likelihood": float(score.item()),
                    "q0_token_count": int(token_count.item()),
                    "length_normalized": False,
                    "future_head": 0,
                }
                if not math.isfinite(result["semantic_log_likelihood"]):
                    raise ValueError(f"non-finite score for {audio_id}")
                temporary = record_dir / f"{audio_id}.{os.getpid()}.tmp"
                with open(temporary, "w") as handle:
                    json.dump(result, handle, indent=2, sort_keys=True)
                os.replace(temporary, record_dir / f"{audio_id}.json")
                print(f"completed={audio_id}", flush=True)
        except Exception as error:
            failures.extend({"audio_id": row["audio_id"], "error": repr(error)} for row in pending_rows)

    output = []
    for row in selected:
        record_path = record_dir / f"{row['audio_id']}.json"
        if record_path.is_file():
            with open(record_path) as handle:
                output.append(json.load(handle))
    write_csv(output_dir / "per_audio_scores.csv", output, ["audio_id", "semantic_log_likelihood"])
    with open(output_dir / "scores.txt", "w") as handle:
        for row in output:
            handle.write(f"{row['audio_id']} {row['semantic_log_likelihood']:.12f}\n")
    write_csv(output_dir / "retry_manifest.csv", failures, ["audio_id", "error"])
    missing_ids = sorted(set(row["audio_id"] for row in selected) - set(row["audio_id"] for row in output))
    summary = {
        "method": args.method,
        "manifest": str(Path(args.manifest).resolve()),
        "requested": len(selected),
        "completed": len(output),
        "failed": len(failures),
        "missing": len(missing_ids),
        "all_finite": all(math.isfinite(row["semantic_log_likelihood"]) for row in output),
        "semantic_hash": hashes["overall_sha256"],
        "scoring": "sum of first-future-head q0 log probabilities; no length normalization",
    }
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    if missing_ids or failures:
        raise RuntimeError(f"incomplete scoring: missing={len(missing_ids)} failures={len(failures)}")


if __name__ == "__main__":
    main()
