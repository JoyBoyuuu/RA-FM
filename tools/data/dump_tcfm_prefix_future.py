import argparse
import csv
import hashlib
import os
import random
import sys
from pathlib import Path

import munch
import numpy as np
import torch
import torchaudio
import torchaudio.functional as AF
import yaml
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trainer import LanguageModeling
from utils import batch_pad_right


class PrefixFutureDataset(Dataset):
    def __init__(self, audio_root, manifest, prefix_sec, future_sec, min_future_sec, sr=24000, offset=0, limit=None):
        self.audio_root = Path(audio_root)
        self.prefix_sec = prefix_sec
        self.future_sec = future_sec
        self.sr = sr
        with open(manifest, newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = rows[offset:]
        kept = []
        required_sec = prefix_sec + min_future_sec
        for row in rows:
            path = self.audio_root / row["path"]
            if not path.is_file():
                continue
            info = torchaudio.info(str(path))
            if info.num_frames / info.sample_rate < required_sec:
                continue
            kept.append(row)
            if limit is not None and len(kept) >= limit:
                break
        self.rows = kept
        print(f"manifest={manifest} kept={len(self.rows)} required_sec={required_sec}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.audio_root / row["path"]
        waveform, sample_rate = torchaudio.load(str(path))
        waveform = waveform.mean(dim=0) if waveform.ndim == 2 else waveform
        if sample_rate != self.sr:
            waveform = AF.resample(waveform, sample_rate, self.sr)
        end = min(waveform.shape[-1], int(round((self.prefix_sec + self.future_sec) * self.sr)))
        waveform = waveform[:end]
        utt_id = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        return utt_id, waveform


def collate(items):
    ids = [item[0] for item in items]
    waveforms, lengths = batch_pad_right([item[1] for item in items])
    return ids, waveforms, lengths


def load_model(checkpoint, config, device):
    with open(config) as handle:
        conf = munch.munchify(yaml.safe_load(handle))
    model_args = type("Args", (), {})()
    model = LanguageModeling(model_args, conf)
    state = torch.load(checkpoint, map_location="cpu")
    if "epoch" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return model.to(device).to(torch.bfloat16).eval(), conf


def make_flow_tensors(loss_fn, target):
    if loss_fn.t_dist == "uniform":
        tau = torch.rand(target.shape[:2], device=target.device, dtype=target.dtype)
    elif loss_fn.t_dist == "logit_normal":
        tau = torch.sigmoid(torch.randn(target.shape[:2], device=target.device, dtype=target.dtype))
    else:
        raise ValueError(f"unsupported flow-time distribution: {loss_fn.t_dist}")
    x0 = torch.randn_like(target)
    x_tau = (1.0 - (1.0 - loss_fn.sigma_min) * tau.unsqueeze(-1)) * x0 + tau.unsqueeze(-1) * target
    velocity = target - (1.0 - loss_fn.sigma_min) * x0
    return x0, tau, x_tau, velocity


def q0_stats(token_logits, tokens, token_padding_mask, conf):
    if token_logits is None or tokens is None or token_padding_mask is None:
        return None
    future_heads = int(getattr(conf.model, "extra_future_tokens", 1))
    logits = torch.chunk(token_logits, future_heads, dim=2)[0] if future_heads > 1 else token_logits
    length = logits.shape[1]
    target = tokens[:, :length].reshape(tokens.shape[0], length)
    probabilities = torch.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    return {
        "q0_target": target.long(),
        "q0_pred": prediction.long(),
        "q0_confidence": confidence,
        "q0_entropy": -(probabilities * probabilities.clamp_min(1e-9).log()).sum(dim=-1),
        "q0_correct": prediction.eq(target).float(),
        "token_mask": token_padding_mask[:, :length].float(),
    }


@torch.no_grad()
def dump(model, conf, loader, device, prefix_frames, future_frames, split_name, include_full_prefix=False):
    records = []
    for batch_index, (ids, waveforms, waveform_lengths) in enumerate(loader):
        waveforms = waveforms.to(device=device, dtype=torch.bfloat16)
        waveform_lengths = waveform_lengths.to(device).float()
        logits, clean, padding_mask, token_logits, tokens, token_padding_mask = model._run_pipeline(
            waveforms, waveform_lengths, eval_mode=True
        )
        valid_mask = padding_mask.squeeze(-1).bool()
        tokens_info = q0_stats(token_logits, tokens, token_padding_mask, conf)
        for index, utt_id in enumerate(ids):
            valid_length = int(valid_mask[index].sum().item())
            future_end = min(valid_length, prefix_frames + future_frames)
            if prefix_frames < 2 or future_end - prefix_frames < 3:
                continue
            target = clean[index : index + 1, prefix_frames:future_end]
            x0, tau, x_tau, velocity = make_flow_tensors(model.loss_fn, target)
            length = target.shape[1]
            record = {
                "utt_id": f"{split_name}_{utt_id}",
                "length": length,
                "prefix_last_two": clean[index, prefix_frames - 2 : prefix_frames].float().cpu(),
                "x1": target[0].float().cpu(),
                "x0": x0[0].float().cpu(),
                "tau": tau[0].float().cpu(),
                "x_tau": x_tau[0].float().cpu(),
                "z_t": logits[index, prefix_frames:future_end].float().cpu(),
                "u_gt": velocity[0].float().cpu(),
            }
            if include_full_prefix:
                record["prefix"] = clean[index, :prefix_frames].float().cpu()
            if tokens_info is not None:
                token_end = min(future_end, tokens_info["q0_target"].shape[1])
                token_length = max(0, token_end - prefix_frames)
                for key, value in tokens_info.items():
                    output = torch.zeros(length, dtype=value.dtype, device=value.device)
                    output[:token_length] = value[index, prefix_frames:token_end]
                    record[key] = output.cpu()
            records.append(record)
        print(f"batch={batch_index} records={len(records)}", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--conf_path", required=True)
    parser.add_argument("--audio_root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split_name", required=True)
    parser.add_argument("--prefix_sec", type=float, default=3.0)
    parser.add_argument("--future_sec", type=float, default=5.0)
    parser.add_argument("--min_future_sec", type=float, default=5.0)
    parser.add_argument("--frame_rate", type=float, default=12.5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sr", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--include_full_prefix", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, conf = load_model(args.ckpt_path, args.conf_path, device)
    dataset = PrefixFutureDataset(
        args.audio_root,
        args.manifest,
        args.prefix_sec,
        args.future_sec,
        args.min_future_sec,
        sr=args.sr,
        offset=args.offset,
        limit=args.limit,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    reduction = int(getattr(conf.model, "reduction_factor", 1))
    prefix_frames = round(args.prefix_sec * args.frame_rate / reduction)
    future_frames = round(args.future_sec * args.frame_rate / reduction)
    records = dump(
        model,
        conf,
        loader,
        device,
        prefix_frames,
        future_frames,
        args.split_name,
        include_full_prefix=args.include_full_prefix,
    )
    payload = {
        "records": records,
        "meta": {
            "source_manifest": args.manifest,
            "source_manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
            "split_name": args.split_name,
            "prefix_sec": args.prefix_sec,
            "future_sec": args.future_sec,
            "prefix_frames": prefix_frames,
            "future_frames": future_frames,
            "sigma_min": float(conf.optimizer.sigma_min),
            "t_dist": conf.optimizer.t_dist,
            "num_records": len(records),
            "has_q0_tokens": bool(records and "q0_target" in records[0]),
            "dump_seed": args.seed,
            "has_full_prefix": args.include_full_prefix,
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(f".{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output)
    print(f"saved={output} records={len(records)}", flush=True)


if __name__ == "__main__":
    main()
