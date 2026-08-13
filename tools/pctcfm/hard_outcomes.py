"""Pure tensor bookkeeping for matched-baseline hard-code outcomes."""

from __future__ import annotations

import torch


CODE_FIELDS = (
    "correct_retained", "incorrect_corrected", "correct_corrupted",
    "incorrect_redirected", "incorrect_unchanged", "changed",
    "teacher_incorrect", "total",
)
PAIR_FIELDS = (
    "correct_retained", "incorrect_corrected", "correct_corrupted",
    "incorrect_redirected", "incorrect_unchanged", "false_transition_introduced",
    "missing_target_transition", "wrong_target_pair", "changed", "teacher_incorrect", "total",
)


def counts(mask: torch.Tensor, teacher: torch.Tensor, candidate: torch.Tensor,
           target: torch.Tensor, *, transition: bool) -> dict[str, int]:
    teacher_correct = teacher.eq(target) if not transition else (
        teacher[..., 0].eq(target[..., 0]) & teacher[..., 1].eq(target[..., 1])
    )
    candidate_correct = candidate.eq(target) if not transition else (
        candidate[..., 0].eq(target[..., 0]) & candidate[..., 1].eq(target[..., 1])
    )
    changed = candidate.ne(teacher) if not transition else candidate.ne(teacher).any(-1)
    result = {
        "correct_retained": int((mask & teacher_correct & candidate_correct).sum()),
        "incorrect_corrected": int((mask & ~teacher_correct & candidate_correct).sum()),
        "correct_corrupted": int((mask & teacher_correct & ~candidate_correct).sum()),
        "incorrect_redirected": int((mask & ~teacher_correct & ~candidate_correct & changed).sum()),
        "incorrect_unchanged": int((mask & ~teacher_correct & ~candidate_correct & ~changed).sum()),
        "changed": int((mask & changed).sum()),
        "teacher_incorrect": int((mask & ~teacher_correct).sum()),
        "total": int(mask.sum()),
    }
    if transition:
        target_change = target[..., 0].ne(target[..., 1])
        candidate_change = candidate[..., 0].ne(candidate[..., 1])
        result.update({
            "false_transition_introduced": int((mask & ~target_change & candidate_change).sum()),
            "missing_target_transition": int((mask & target_change & ~candidate_change).sum()),
            "wrong_target_pair": int((mask & ~candidate_correct).sum()),
        })
    return result


def add_metrics(row: dict) -> dict:
    corrected = row["incorrect_corrected"]
    corrupted = row["correct_corrupted"]
    total = max(row["total"], 1)
    row["net_useful"] = corrected - corrupted
    row["net_useful_rate"] = (corrected - corrupted) / total
    row["precision"] = corrected / max(row["changed"], 1)
    row["recall"] = corrected / max(row["teacher_incorrect"], 1)
    return row


def sum_rows(rows: list[dict], kind: str) -> dict:
    fields = CODE_FIELDS if kind == "code" else PAIR_FIELDS
    result = {field: sum(int(row[field]) for row in rows) for field in fields}
    result.update({"kind": kind, "scope": "all"})
    return add_metrics(result)
