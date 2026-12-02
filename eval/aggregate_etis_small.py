"""Print mean +/- std ETIS small/large/all Dice over seeds from size-split CSVs.

Usage (repo root):
  python eval/aggregate_etis_small.py
  python eval/aggregate_etis_small.py --csv eval/week5_size_split.csv eval/week7_oversample.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path


DEFAULT_CSVS = [
    "eval/week5_size_split.csv",
    "eval/week7_oversample.csv",
    "eval/week8_mean_teacher.csv",
    "eval/week9_mcd.csv",
    "eval/week9_indomain_mt.csv",
    "eval/week9_loss_reweight.csv",
]


def load_etis_rows(paths):
    by_model = defaultdict(list)
    for path in paths:
        p = Path(path)
        if not p.is_file():
            continue
        with p.open(newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "dice_small" not in reader.fieldnames:
                continue
            for row in reader:
                if row.get("dataset") != "ETIS-LaribPolypDB":
                    continue
                model = row["model"]
                by_model[model].append(
                    {
                        "seed": int(row["seed"]),
                        "all": float(row["dice_all"]),
                        "small": float(row["dice_small"]),
                        "large": float(row["dice_large"]),
                    }
                )
    return by_model


def mean_std(vals):
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(vals) / n
    # Population std (ddof=0), matching the report tables.
    var = sum((v - m) ** 2 for v in vals) / n
    return m, var ** 0.5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="*", default=DEFAULT_CSVS)
    args = parser.parse_args()

    by_model = load_etis_rows(args.csv)
    if not by_model:
        print("No ETIS rows found. Pass --csv paths to size-split metric files.")
        return

    print(f"{'model':<32} {'n':>3}  {'all':>14}  {'small':>14}  {'large':>14}")
    for model in sorted(by_model):
        rows = sorted(by_model[model], key=lambda r: r["seed"])
        # keep one row per seed (last wins if duplicates)
        uniq = {}
        for r in rows:
            uniq[r["seed"]] = r
        rows = [uniq[s] for s in sorted(uniq)]
        ma, sa = mean_std([r["all"] for r in rows])
        ms, ss = mean_std([r["small"] for r in rows])
        ml, sl = mean_std([r["large"] for r in rows])
        print(
            f"{model:<32} {len(rows):>3}  "
            f"{ma:.3f}+/-{sa:.3f}  {ms:.3f}+/-{ss:.3f}  {ml:.3f}+/-{sl:.3f}"
        )


if __name__ == "__main__":
    main()
