"""Reproduce the masked synthetic row of Table 11 on a CPU."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from paper_results.common import DEFAULT_OUT, PaperCheck, REPO, read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT / "masked_oracle")
    args = parser.parse_args()
    subprocess.run(
        [
            sys.executable, "-m", "bayes_oracle.bayes_oracle_synthetic",
            "--signal-amplitude", "6.0",
            "--receptive-fields", "65",
            "--n-seeds", "5",
            "--skip-mlp",
            "--device", "cpu",
            "--output-dir", str(args.out_dir),
        ],
        cwd=REPO,
        check=True,
    )
    rows = read_rows(args.out_dir / "bayes_oracle_rows.csv")
    oracle = [row for row in rows if row["row_type"] == "oracle"]
    span = [row for row in rows if row["row_type"] == "span_sweep" and row["receptive_field"] == "65"]
    if len(oracle) != 5 or len(span) != 5:
        raise SystemExit(f"Expected five oracle and five span-65 rows in {args.out_dir}")

    def mean(items: list[dict[str, str]], field: str) -> float:
        return sum(float(row[field]) for row in items) / len(items)

    reference = mean(oracle, "oracle_p_guess")
    predictor = mean(span, "holdout_success")
    check = PaperCheck("Table 11 masked synthetic oracle")
    check.number("reference success", reference, "0.926401")
    check.number("span-65 predictor success", predictor, "0.925720")
    check.number("oracle BI upper bound in bits", mean(oracle, "BI_plus_kl"), "0.910367")
    check.number("reference minus predictor success", reference - predictor, "0.00068")
    if not check.report():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
