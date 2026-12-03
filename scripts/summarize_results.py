#!/usr/bin/env python3
"""Average FedVAR results over seeds.

Walks one or more result folders for run folders (those with config.json), groups the
runs by every run option except the seed, and prints the mean and standard deviation
over seeds of the final-round metrics (and of the best round, for reference).

Metrics follow the paper: AUC and mAUC on UCF-Crime and ShanghaiTech, AP and mAP on
XD-Violence (for cross-domain runs, those of the test dataset).

    python scripts/summarize_results.py out/ [more folders ...] [--csv summary.csv]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

HEADLINE = {
    "UCFCrime": ("auc_roc", "mean_mc_auroc"),
    "shanghaitech": ("auc_roc", "mean_mc_auroc"),
    "XD-Violence": ("auc_pr", "mean_mc_aupr"),
}
GROUP_KEYS = [
    "dataset",
    "test-dataset",
    "partition-scheme",
    "strategy",
    "prototype",
    "shared-context",
    "fraction-fit",
    "num-server-rounds",
    "local-epochs",
]


def load_runs(roots):
    rows = []
    for root in roots:
        for config_file in sorted(Path(root).rglob("config.json")):
            run_dir = config_file.parent
            rc = json.loads(config_file.read_text())["run_config"]
            rounds = {}
            for f in run_dir.glob("metrics_round_*.json"):
                rounds[int(f.stem.rsplit("_", 1)[1])] = json.loads(f.read_text())
            final_round = int(rc["num-server-rounds"])
            if final_round not in rounds:
                print(f"skipping unfinished run: {run_dir}")
                continue
            test_dataset = rc.get("test-dataset") or rc["dataset"]
            row = {k: rc.get(k, "") for k in GROUP_KEYS}
            row["test-dataset"] = test_dataset
            row["seed"] = rc["seed"]
            for metric in HEADLINE[test_dataset]:
                row[f"final_{metric}"] = rounds[final_round][metric] * 100
                row[f"best_{metric}"] = max(m[metric] for m in rounds.values()) * 100
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df):
    metric_cols = [c for c in df.columns if c.startswith(("final_", "best_"))]
    grouped = df.groupby(GROUP_KEYS, dropna=False)
    out = grouped[metric_cols].agg(["mean", "std"]).round(2)
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "seeds", grouped["seed"].apply(lambda s: ",".join(str(x) for x in sorted(s))))
    return out.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", help="result folders to search (e.g. out/)")
    parser.add_argument("--csv", default="", help="also write the summary to this CSV file")
    args = parser.parse_args()

    df = load_runs(args.roots)
    if df.empty:
        print("No finished runs found.")
        return
    summary = summarize(df)
    with pd.option_context("display.max_columns", None, "display.width", 200):
        print(summary.dropna(axis=1, how="all").to_string(index=False))
    if args.csv:
        summary.to_csv(args.csv, index=False)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
