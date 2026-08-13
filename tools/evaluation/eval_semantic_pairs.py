"""Flow-SLM semantic-likelihood evaluation for sWUGGY/sBLIMP/SALMon pairs."""

import argparse
import csv
import json
import sys
from pathlib import Path

import munch
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.evaluation.eval_tcfm_decoded import apply_adaptation
from trainer import LanguageModeling


def load_model(checkpoint, config, device, adaptation=None):
    with open(config) as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    args = type("Args", (), {"ignore_eos": True, "use_k_future_tokens": 4})()
    model = LanguageModeling(args, conf)
    state = torch.load(checkpoint, map_location="cpu")
    if "epoch" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    if adaptation:
        apply_adaptation(model, adaptation, device)
    return model.to(device).to(torch.bfloat16).eval(), conf


def waveform(path, sample_rate):
    value, source_rate = torchaudio.load(path)
    value = value.mean(dim=0)
    return AF.resample(value, source_rate, sample_rate) if source_rate != sample_rate else value


@torch.no_grad()
def semantic_score(model, value, device):
    batch = (["pair"], value.unsqueeze(0).to(device=device, dtype=torch.bfloat16), torch.ones(1, device=device))
    _, _, token_nll, _ = model.forward(batch, reduction="utterance")
    if token_nll is None:
        raise RuntimeError("semantic token loss is disabled in this checkpoint")
    return -float(token_nll.squeeze().item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["swuggy", "sblimp", "salmon"], required=True)
    parser.add_argument("--pair_manifest", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--ckpt_path", default="checkpoints/flow_slm_1b_extended.bin")
    parser.add_argument("--conf_path", default="conf/1b_extended.yaml")
    parser.add_argument("--adaptation_ckpt", default=None)
    parser.add_argument("--method", required=True)
    parser.add_argument("--sample_rate", type=int, default=24000)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("semantic pair scoring must run in a Slurm GPU allocation")
    device = torch.device("cuda")
    model, _ = load_model(args.ckpt_path, args.conf_path, device, args.adaptation_ckpt)
    with open(args.pair_manifest, newline="") as handle:
        pairs = list(csv.DictReader(handle))
    output = []
    for pair in pairs:
        preferred_path = Path(args.audio_root) / pair["preferred_path"]
        rejected_path = Path(args.audio_root) / pair["rejected_path"]
        preferred = semantic_score(model, waveform(preferred_path, args.sample_rate), device)
        rejected = semantic_score(model, waveform(rejected_path, args.sample_rate), device)
        output.append(
            {
                "pair_id": pair.get("pair_id", len(output)),
                "benchmark": args.benchmark,
                "method": args.method,
                "preferred_score": preferred,
                "rejected_score": rejected,
                "margin": preferred - rejected,
                "correct": preferred > rejected,
            }
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "per_pair.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]) if output else ["pair_id"])
        writer.writeheader()
        writer.writerows(output)
    accuracy = float(np.mean([row["correct"] for row in output])) if output else None
    with open(output_dir / "summary.json", "w") as handle:
        json.dump(
            {
                "benchmark": args.benchmark,
                "method": args.method,
                "pairs": len(output),
                "accuracy": accuracy,
                "interpretation": (
                    "Semantic-model pairwise likelihood preference. This is not decoded-audio intelligibility "
                    "or direct acoustic continuity."
                ),
            },
            handle,
            indent=2,
        )


if __name__ == "__main__":
    main()
