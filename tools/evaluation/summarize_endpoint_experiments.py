import argparse
import csv
import json
from pathlib import Path


def load_json(path):
    with open(path) as f:
        return json.load(f)


def latest_history(payload):
    hist = payload.get("history", [])
    return hist[-1] if hist else payload.get("best", {})


def flatten(prefix, payload):
    out = {}
    for key, value in payload.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            out[f"{prefix}{key}"] = value
    return out


def collect(result_dir):
    result_dir = Path(result_dir)
    rows = []
    for metrics_path in sorted(result_dir.glob("ssm_*/metrics.json")):
        payload = load_json(metrics_path)
        hist = payload.get("history", [])
        best = min(hist, key=lambda x: x.get("prior_nll", float("inf"))) if hist else {}
        row = {
            "kind": "ssm_prior",
            "name": metrics_path.parent.name,
            "path": str(metrics_path.parent),
            "best_valid_prior_nll": payload.get("best_valid_prior_nll"),
        }
        row.update(flatten("", best))
        rows.append(row)
    for summary_path in sorted(result_dir.glob("flowhead_*/summary.json")):
        payload = load_json(summary_path)
        last = latest_history(payload)
        row = {
            "kind": "flowhead",
            "name": summary_path.parent.name,
            "path": str(summary_path.parent),
            "variant": payload.get("variant"),
            "best_guided_mse": payload.get("best_guided_mse"),
            "best_endpoint_nll": payload.get("best_endpoint_nll"),
        }
        row.update(flatten("", last))
        rows.append(row)
    return rows


def write_csv(path, rows):
    keys = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                keys.append(key)
                seen.add(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_prefix", default=None)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    output_prefix = Path(args.output_prefix) if args.output_prefix else result_dir / "summary_all"
    rows = collect(result_dir)
    with open(output_prefix.with_suffix(".json"), "w") as f:
        json.dump(rows, f, indent=2, sort_keys=True)
    write_csv(output_prefix.with_suffix(".csv"), rows)
    print(f"wrote {output_prefix.with_suffix('.json')}")
    print(f"wrote {output_prefix.with_suffix('.csv')}")
    print(f"rows={len(rows)}")


if __name__ == "__main__":
    main()
