import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

import munch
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


class CsvAudioDataset(Dataset):
    def __init__(self, root_dir: str, csv_path: str, sr: int = 24000, skip_missing: bool = False, offset: int = 0):
        self.root_dir = Path(root_dir)
        self.sr = sr
        self.rows = []
        skipped = 0
        with open(csv_path, "r") as f:
            for row in csv.DictReader(f):
                if skip_missing and not (self.root_dir / row["path"]).exists():
                    skipped += 1
                    continue
                self.rows.append(row)
        if offset:
            self.rows = self.rows[offset:]
        if skip_missing:
            print(f"[dataset] {csv_path}: kept={len(self.rows)} skipped_missing={skipped} offset={offset}", flush=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx) -> Tuple[str, torch.Tensor]:
        row = self.rows[idx]
        path = self.root_dir / row["path"]
        wav, sr = torchaudio.load(str(path))
        wav = wav[0] if wav.dim() == 2 else wav
        if sr != self.sr:
            wav = AF.resample(wav, sr, self.sr)
        utt_id = row["path"].replace("/", "_").replace(".flac", "").replace(".wav", "")
        return utt_id, wav


def collate(batch):
    ids = [x[0] for x in batch]
    wavs = [x[1] for x in batch]
    wavs, wav_len = batch_pad_right(wavs)
    return ids, wavs, wav_len


def load_conf(path):
    with open(path) as f:
        return munch.munchify(yaml.safe_load(f))


def load_model(args, conf, device):
    model_args = type("Args", (), {})()
    lm = LanguageModeling(model_args, conf)
    state_dict = torch.load(args.ckpt_path, map_location="cpu")
    if "epoch" in state_dict:
        state_dict = state_dict["state_dict"]
    lm.load_state_dict(state_dict, strict=False)
    lm = lm.to(device).to(torch.bfloat16)
    lm.eval()
    return lm


def make_flow_tensors(loss_fn, x1):
    if loss_fn.t_dist == "uniform":
        tau = torch.rand([x1.shape[0], x1.shape[1]], device=x1.device, dtype=x1.dtype)
    elif loss_fn.t_dist == "logit_normal":
        tau = torch.sigmoid(torch.randn([x1.shape[0], x1.shape[1]], device=x1.device, dtype=x1.dtype))
    else:
        raise NotImplementedError(loss_fn.t_dist)
    x0 = torch.randn_like(x1)
    tau_expand = tau.unsqueeze(-1)
    x_tau = (1 - (1 - loss_fn.sigma_min) * tau_expand) * x0 + tau_expand * x1
    u_gt = x1 - (1 - loss_fn.sigma_min) * x0
    return x0, tau, x_tau, u_gt


def first_future_token_stats(token_logits, tokens, token_padding_mask, conf):
    if token_logits is None or tokens is None or token_padding_mask is None:
        return None
    if getattr(conf.model, "extra_future_tokens", 1) > 1:
        q0_logits = torch.chunk(token_logits, conf.model.extra_future_tokens, dim=2)[0]
        length = q0_logits.shape[1]
        q0_target = tokens[:, :length].reshape(tokens.shape[0], length)
    else:
        q0_logits = token_logits
        length = q0_logits.shape[1]
        q0_target = tokens.reshape(tokens.shape[0], -1)[:, :length]
    q0_mask = token_padding_mask[:, :length].bool()
    probs = torch.softmax(q0_logits.float(), dim=-1)
    q0_conf, q0_pred = probs.max(dim=-1)
    entropy = -(probs * probs.clamp_min(1e-9).log()).sum(dim=-1)
    q0_correct = q0_pred.eq(q0_target).float()
    return {
        "q0_target": q0_target.long(),
        "q0_pred": q0_pred.long(),
        "q0_confidence": q0_conf.float(),
        "q0_entropy": entropy.float(),
        "q0_correct": q0_correct.float(),
        "token_mask": q0_mask.float(),
    }


@torch.no_grad()
def dump_split(lm, loader, device, max_batches: int, split_name: str) -> List[dict]:
    records = []
    for batch_idx, (ids, wavs, wav_len) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        wavs = wavs.to(device).to(torch.bfloat16)
        wav_len = wav_len.to(device).float()
        logits, x1, padding_mask, token_logits, tokens, token_padding_mask = lm._run_pipeline(wavs, wav_len, eval_mode=True)
        z_t = logits
        mask = padding_mask.squeeze(-1).bool()
        x0, tau, x_tau, u_gt = make_flow_tensors(lm.loss_fn, x1)
        token_stats = first_future_token_stats(token_logits, tokens, token_padding_mask, lm.conf)

        for i, utt_id in enumerate(ids):
            length = int(mask[i].sum().item())
            if length <= 2:
                continue
            record = {
                "utt_id": f"{split_name}_{utt_id}",
                "length": length,
                "x1": x1[i, :length].float().cpu(),
                "x0": x0[i, :length].float().cpu(),
                "tau": tau[i, :length].float().cpu(),
                "x_tau": x_tau[i, :length].float().cpu(),
                "z_t": z_t[i, :length].float().cpu(),
                "u_gt": u_gt[i, :length].float().cpu(),
            }
            if token_stats is not None:
                token_len = min(length, token_stats["q0_target"].shape[1])
                for key, value in token_stats.items():
                    padded = torch.zeros(length, dtype=value.dtype, device=value.device)
                    padded[:token_len] = value[i, :token_len]
                    record[key] = padded.cpu()
            records.append(record)
        print(f"[{split_name}] batch={batch_idx} records={len(records)}", flush=True)
    return records


def save_dump(path, records, args, conf):
    payload = {
        "records": records,
        "meta": {
            "ckpt_path": args.ckpt_path,
            "conf_path": args.conf_path,
            "sigma_min": float(conf.optimizer.sigma_min),
            "t_dist": conf.optimizer.t_dist,
            "num_records": len(records),
            "has_q0_tokens": bool(records and "q0_target" in records[0]),
            "extra_future_tokens": getattr(conf.model, "extra_future_tokens", None),
        },
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    print(f"saved {path} ({len(records)} records)")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--conf_path", required=True)
    p.add_argument("--audio_root", required=True)
    p.add_argument("--train_csv", required=True)
    p.add_argument("--valid_csv", default=None)
    p.add_argument("--output_train", default="results_tcfm/token_dump_train.pt")
    p.add_argument("--output_valid", default="results_tcfm/token_dump_valid.pt")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--max_train_batches", type=int, default=None)
    p.add_argument("--max_valid_batches", type=int, default=None)
    p.add_argument("--sr", type=int, default=24000)
    p.add_argument("--skip_missing_audio", action="store_true")
    p.add_argument("--train_offset", type=int, default=0)
    p.add_argument("--valid_offset", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    conf = load_conf(args.conf_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lm = load_model(args, conf, device)
    train_ds = CsvAudioDataset(args.audio_root, args.train_csv, sr=args.sr, skip_missing=args.skip_missing_audio, offset=args.train_offset)
    valid_ds = CsvAudioDataset(args.audio_root, args.valid_csv or args.train_csv, sr=args.sr, skip_missing=args.skip_missing_audio, offset=args.valid_offset)
    if len(train_ds) == 0 or len(valid_ds) == 0:
        raise RuntimeError(f"empty dataset after filtering: train={len(train_ds)} valid={len(valid_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    train_records = dump_split(lm, train_loader, device, args.max_train_batches, "train")
    valid_records = dump_split(lm, valid_loader, device, args.max_valid_batches, "valid")
    save_dump(args.output_train, train_records, args, conf)
    save_dump(args.output_valid, valid_records, args, conf)


if __name__ == "__main__":
    main()
