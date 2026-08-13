from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


@dataclass
class LatentSequence:
    sample_id: str
    split: str
    method: str
    latent: np.ndarray
    coordinate: str = "flow_normalized"
    q0: np.ndarray | None = None
    codes: np.ndarray | None = None
    extra: dict = field(default_factory=dict)


def load_normalization(repo_root: Path) -> tuple[np.ndarray, np.ndarray]:
    mean = np.load(repo_root / "statistics/mimi_mean.npy").astype(np.float64)
    std = np.load(repo_root / "statistics/mimi_std.npy").astype(np.float64)
    if mean.shape != (512,) or std.shape != (512,):
        raise ValueError(f"unexpected Mimi statistics: mean={mean.shape}, std={std.shape}")
    return mean, std


def convert_coordinate(
    latent: np.ndarray,
    source: str,
    target: str,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    if source == target:
        return np.asarray(latent, dtype=np.float32)
    if source == "flow_normalized" and target == "raw_mimi":
        return (np.asarray(latent) * std + mean).astype(np.float32)
    if source == "raw_mimi" and target == "flow_normalized":
        return ((np.asarray(latent) - mean) / std).astype(np.float32)
    raise ValueError(f"unsupported coordinate conversion: {source} -> {target}")


def _split_from_id(sample_id: str, fallback: str = "unknown") -> str:
    for name in ("test-clean", "test-other", "train", "valid", "test_clean", "test_other"):
        if name in sample_id:
            return name.replace("_", "-")
    return fallback


def _load_endpoint_records(payload: dict, method: str, field_name: str) -> list[LatentSequence]:
    output = []
    for record in payload["records"]:
        if field_name not in record:
            raise KeyError(f"record has no field {field_name!r}")
        length = int(record.get("length", record[field_name].shape[0]))
        sample_id = str(record.get("utt_id", record.get("sample_id", len(output))))
        q0 = record.get("q0_target")
        codes = record.get("codes")
        output.append(
            LatentSequence(
                sample_id=sample_id,
                split=_split_from_id(sample_id, payload.get("meta", {}).get("split", "unknown")),
                method=method,
                latent=record[field_name][:length].detach().float().cpu().numpy(),
                coordinate=payload.get("meta", {}).get("coordinate", "flow_normalized"),
                q0=q0[:length].detach().cpu().numpy() if torch.is_tensor(q0) else None,
                codes=codes[..., :length].detach().cpu().numpy() if torch.is_tensor(codes) else None,
                extra={"source_format": "endpoint_records"},
            )
        )
    return output


def _load_prediction_tensor(payload: dict, method: str, field_name: str) -> list[LatentSequence]:
    if field_name not in payload:
        raise KeyError(f"prediction payload has no field {field_name!r}")
    values = payload[field_name]
    masks = payload.get("mask", torch.ones(values.shape[:2], dtype=torch.bool))
    ids = payload.get("utt_id", [str(i) for i in range(values.shape[0])])
    output = []
    for index, sample_id in enumerate(ids):
        length = int(masks[index].sum().item())
        output.append(
            LatentSequence(
                sample_id=str(sample_id),
                split=_split_from_id(str(sample_id)),
                method=method,
                latent=values[index, :length].detach().float().cpu().numpy(),
                coordinate=payload.get("coordinate", "flow_normalized"),
                extra={"source_format": "prediction_tensor"},
            )
        )
    return output


def load_sequences(spec: str, repo_root: Path, coordinate: str) -> list[LatentSequence]:
    """Load `method=path[:field]` from supported torch payloads."""
    if "=" not in spec:
        raise ValueError("input must be method=path[:field]")
    method, source = spec.split("=", 1)
    field_name = None
    path = Path(source)
    if not path.exists() and ":" in source:
        path_text, field_name = source.rsplit(":", 1)
        path = Path(path_text)
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        sequences = _load_endpoint_records(payload, method, field_name or "x1")
    elif isinstance(payload, dict) and "mask" in payload:
        sequences = _load_prediction_tensor(payload, method, field_name or "y_hat")
    else:
        raise ValueError(f"unsupported latent payload: {path}")
    mean, std = load_normalization(repo_root)
    for sequence in sequences:
        sequence.latent = convert_coordinate(
            sequence.latent, sequence.coordinate, coordinate, mean, std
        )
        sequence.coordinate = coordinate
        sequence.extra["source_path"] = str(path)
        sequence.extra["source_field"] = field_name or (
            "x1" if "records" in payload else "y_hat"
        )
    return sequences


def deterministic_frame_sample(
    sequences: Iterable[LatentSequence], max_frames: int, seed: int
) -> np.ndarray:
    arrays = [np.asarray(sequence.latent, dtype=np.float32) for sequence in sequences]
    if not arrays:
        return np.empty((0, 512), dtype=np.float32)
    frames = np.concatenate(arrays, axis=0)
    if frames.shape[0] <= max_frames:
        return frames
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(frames.shape[0], size=max_frames, replace=False))
    return frames[indices]


def save_sequence_dump(path: Path, sequences: list[LatentSequence], metadata: dict) -> None:
    records = []
    for sequence in sequences:
        record = {
            "sample_id": sequence.sample_id,
            "split": sequence.split,
            "method": sequence.method,
            "latent": torch.from_numpy(np.asarray(sequence.latent, dtype=np.float32)),
            "coordinate": sequence.coordinate,
            "extra": sequence.extra,
        }
        if sequence.q0 is not None:
            record["q0"] = torch.from_numpy(np.asarray(sequence.q0))
        if sequence.codes is not None:
            record["codes"] = torch.from_numpy(np.asarray(sequence.codes))
        records.append(record)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"records": records, "meta": metadata}, path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def default(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)

    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=default)
