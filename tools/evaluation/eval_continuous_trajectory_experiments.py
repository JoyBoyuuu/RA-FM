import argparse
import csv
import json
from pathlib import Path


KEYS = [
    "run_name",
    "method",
    "control",
    "lambda_ed",
    "step",
    "cfm_loss",
    "aux_loss",
    "trajectory_ed",
    "ed_to_target",
    "ed_pair",
    "endpoint_l1",
    "endpoint_cosine",
    "speed_mse",
    "curvature_mse",
    "velocity_treg",
    "velocity_d1_l1",
    "velocity_d2_l1",
    "velocity_d1_cos",
    "endpoint_smooth",
    "endpoint_smooth_d1_l1",
    "endpoint_smooth_d2_l1",
    "drift_loss",
    "trainable_params",
]


def flatten_summary(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    row = {}
    row.update(payload.get("final", {}))
    row["run_name"] = payload.get("run_name", row.get("run_name", path.parent.name))
    row["trainable_params"] = payload.get("trainable_params", "")
    row["summary_path"] = str(path)
    return row


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(KEYS)
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_markdown(path, rows):
    cols = ["run_name", "method", "control", "lambda_ed", "cfm_loss", "trajectory_ed", "endpoint_l1", "endpoint_cosine", "speed_mse"]
    lines = ["# Continuous Trajectory Experiment Summary\n\n"]
    lines.append("| " + " | ".join(cols) + " |\n")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |\n")
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |\n")
    lines.append("\n## Quick Interpretation\n\n")
    by_name = {r.get("run_name"): r for r in rows}
    base = by_name.get("baseline_wrapper_zero_guidance") or by_name.get("baseline_original")
    cfm = by_name.get("cfm_only_new_wrapper")
    if base and cfm:
        diff = float(cfm.get("cfm_loss", 0.0)) - float(base.get("cfm_loss", 0.0))
        lines.append(f"- CFM-only wrapper vs baseline CFM difference: `{diff:.6g}`.\n")
    correct = [r for r in rows if r.get("control") == "correct" and r.get("method") in {"traj_ed", "endpoint_ed"}]
    shuffle = [r for r in rows if r.get("control") == "shuffle"]
    if correct:
        best = min(correct, key=lambda r: float(r.get("trajectory_ed", 1e9)))
        lines.append(f"- Best correct distribution run by trajectory ED: `{best.get('run_name')}`.\n")
    if shuffle and correct:
        s = min(shuffle, key=lambda r: float(r.get("trajectory_ed", 1e9)))
        lines.append(f"- Best shuffle-control trajectory ED: `{s.get('run_name')}`. Compare this against correct runs; if shuffle is competitive, the loss is not yet sample-specific.\n")
    path.write_text("".join(lines), encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output_csv", default=None)
    p.add_argument("--output_md", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    root = Path(args.root)
    rows = [flatten_summary(p) for p in sorted(root.glob("*/summary_metrics.json"))]
    if not rows:
        raise RuntimeError(f"no summary_metrics.json found under {root}")
    output_csv = Path(args.output_csv) if args.output_csv else root / "summary_all.csv"
    output_md = Path(args.output_md) if args.output_md else root / "summary_all.md"
    write_csv(output_csv, rows)
    write_markdown(output_md, rows)
    print(json.dumps({"rows": len(rows), "summary_all": str(output_csv), "summary_md": str(output_md)}, indent=2))


if __name__ == "__main__":
    main()
