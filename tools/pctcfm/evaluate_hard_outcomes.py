#!/usr/bin/env python3
"""Matched-C1 hard RVQ code and target-pair transition evaluator."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import MimiModel

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tcfm_utils import (
    TCFMDumpDataset,
    flow_endpoint_from_velocity,
    load_flowhead_adaptation,
    tcfm_collate,
)
from tools.pctcfm.rvq import MimiRVQAdapter
from tools.pctcfm.hard_outcomes import add_metrics, counts, sum_rows
from tools.training.train_tcfm_flowhead import load_flowhead


def adapted(base: torch.nn.Module, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = copy.deepcopy(base)
    load_flowhead_adaptation(model, payload)
    model.to(device).float().eval()
    for parameter in model.parameters():
        parameter.requires_grad = False
    return model


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--c1-checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--boundary-frames", type=int, default=16)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("hard endpoint evaluation must run in a Slurm GPU allocation")
    device = torch.device("cuda")
    dataset = TCFMDumpDataset(args.dump)
    base, conf = load_flowhead(args.base_checkpoint, args.config, device)
    base.eval()
    c1 = adapted(base, args.c1_checkpoint, device)
    candidate = adapted(base, args.candidate_checkpoint, device)
    mimi = MimiModel.from_pretrained("kyutai/mimi", local_files_only=True).to(device).eval()
    adapter = MimiRVQAdapter(
        mimi,
        torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_mean.npy")).float(),
        torch.from_numpy(np.load(REPO_ROOT / "statistics/mimi_std.npy")).float(),
        num_quantizers=16,
    ).to(device)
    sigma_min = float(conf.optimizer.sigma_min)
    rows: list[dict] = []

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=tcfm_collate)
    for batch in loader:
        values = {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}
        c1_velocity = c1(values["x_tau"], values["tau"], values["z_t"])
        candidate_velocity = candidate(values["x_tau"], values["tau"], values["z_t"])
        c1_endpoint = flow_endpoint_from_velocity(
            values["x_tau"], values["tau"], c1_velocity, values["x0"], sigma_min
        )
        candidate_endpoint = flow_endpoint_from_velocity(
            values["x_tau"], values["tau"], candidate_velocity, values["x0"], sigma_min
        )
        c1_codes = adapter.hard(c1_endpoint).codes_btk
        candidate_codes = adapter.hard(candidate_endpoint).codes_btk
        target_codes = adapter.hard(values["x1"]).codes_btk
        prefix_codes = adapter.hard(values["prefix_last_two"]).codes_btk[:, -1:]
        for item, utt_id in enumerate(batch["utt_id"]):
            length = int(values["lengths"][item])
            for codebook in range(16):
                for region, start, stop in (
                    ("boundary", 0, min(length, args.boundary_frames)),
                    ("interior", min(length, args.boundary_frames), length),
                    ("all", 0, length),
                ):
                    mask = torch.ones(max(stop - start, 0), dtype=torch.bool, device=device)
                    row = counts(
                        mask,
                        c1_codes[item, start:stop, codebook],
                        candidate_codes[item, start:stop, codebook],
                        target_codes[item, start:stop, codebook],
                        transition=False,
                    )
                    row.update({"kind": "code", "utt_id": utt_id, "codebook": codebook,
                                "region": region, "system": args.system, "seed": args.seed})
                    rows.append(add_metrics(row))

                c1_sequence = torch.cat([prefix_codes[item, :, codebook], c1_codes[item, :length, codebook]])
                candidate_sequence = torch.cat([
                    prefix_codes[item, :, codebook], candidate_codes[item, :length, codebook]
                ])
                target_sequence = torch.cat([
                    prefix_codes[item, :, codebook], target_codes[item, :length, codebook]
                ])
                teacher_pairs = torch.stack([c1_sequence[:-1], c1_sequence[1:]], -1)
                candidate_pairs = torch.stack([candidate_sequence[:-1], candidate_sequence[1:]], -1)
                target_pairs = torch.stack([target_sequence[:-1], target_sequence[1:]], -1)
                for region, positions in (
                    ("prefix_boundary", torch.arange(length, device=device).eq(0)),
                    ("early", (torch.arange(length, device=device) > 0) &
                              (torch.arange(length, device=device) < args.boundary_frames)),
                    ("interior", torch.arange(length, device=device) >= args.boundary_frames),
                    ("all", torch.ones(length, dtype=torch.bool, device=device)),
                ):
                    row = counts(
                        positions, teacher_pairs, candidate_pairs, target_pairs, transition=True
                    )
                    row.update({"kind": "transition", "utt_id": utt_id, "codebook": codebook,
                                "region": region, "system": args.system, "seed": args.seed})
                    rows.append(add_metrics(row))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "hard_outcomes.csv"
    fieldnames = sorted({key for row in rows for key in row})
    temporary = csv_path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, csv_path)
    aggregate = {
        "system": args.system,
        "seed": args.seed,
        "dump": str(args.dump.resolve()),
        "c1_checkpoint": str(args.c1_checkpoint.resolve()),
        "candidate_checkpoint": str(args.candidate_checkpoint.resolve()),
        "code": sum_rows([row for row in rows if row["kind"] == "code" and row["region"] == "all"], "code"),
        "transition": sum_rows(
            [row for row in rows if row["kind"] == "transition" and row["region"] == "all"],
            "transition",
        ),
        "rows": len(rows),
    }
    json_path = args.output_dir / "hard_summary.json"
    temporary_json = json_path.with_suffix(f".{os.getpid()}.tmp")
    temporary_json.write_text(json.dumps(aggregate, indent=2, sort_keys=True))
    os.replace(temporary_json, json_path)
    print(json.dumps(aggregate, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
