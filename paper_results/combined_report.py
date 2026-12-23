"""Build one results PDF laid out like the repository guides.

Run on the host after a reproduction level has written results/paper_results/::

    python3 -m paper_results.combined_report

The PDF and its Markdown source go to results/. Pandoc and XeLaTeX are
required, as for rebuilding the guides.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
from pathlib import Path

from paper_results.common import DATASET_LABELS, DEFAULT_OUT, REPO

TOOLS_HINT = "On Debian or Ubuntu: sudo apt install pandoc texlive-xetex texlive-latex-extra texlive-fonts-recommended lmodern"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        result = list(csv.DictReader(stream))
    if not result:
        raise ValueError(f"No rows in {path}")
    return result


def number(value: str | float) -> str:
    if value == "" or value is None:
        return "—"
    return f"{float(value):.6g}"


def label(tag: str) -> str:
    return DATASET_LABELS.get(tag, tag.replace("_", " "))


def table(headers: list[str], body: list[list[str]]) -> str:
    def cell(value: str) -> str:
        return str(value).replace("|", "\\|")

    lines = ["| " + " | ".join(cell(value) for value in headers) + " |",
             "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |" for row in body)
    return "\n".join(lines) + "\n"


def report_text(out: Path, images: str) -> str:
    required = [
        "table7_bi_suite.csv", "table8_key_recovery.csv", "table9_biloc_full_suite.csv",
        "fullversion_four_byte.csv", "fullversion_epi_temperature.csv",
        "figure1_dimension_sweep.png", "figure2_biloc_selected_centers.png",
    ]
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise ValueError("Generate these results first: " + ", ".join(missing))

    parts = [
        '---\ntitle: "paper_results: tables and figures"\n---\n',
        "# Generated results\n",
        "These tables and figures come from `results/paper_results/`. The reproduction command checks numerical agreement with the paper. The CSV files retain all fields and full precision.\n",
    ]

    data = rows(out / "table7_bi_suite.csv")
    parts += ["# Table 7: finite suite certificates\n",
              "## Counts\n",
              table(["Trace set", "d", "M", "Correct / n", "Observed rate"],
                    [[label(row["dataset"]), row["d"], row["M"],
                      f'{row["successes"]} / {row["n_te"]}', number(row["p_obs"])] for row in data]),
              "## Bounds and comparison\n",
              table(["Trace set", "Upper rate", "BI upper (bits)", "EPI (bits)"],
                    [[label(row["dataset"]), number(row["p_plus"]), number(row["BI_plus"]),
                      number(row["EPI"])] for row in data]),
              "Source: `table7_bi_suite.csv`.\n"]

    data = rows(out / "table8_key_recovery.csv")
    parts += ["\\newpage\n", "# Table 8: key byte recovery\n",
              table(["Trace set", "100 traces", "500 traces", "1,000 traces", "2,000 traces"],
                    [[label(row["dataset"]), *(row[f"traces_{count}"] or "—" for count in (100, 500, 1000, 2000))]
                     for row in data]),
              "Source: `table8_key_recovery.csv`. Values are recovery counts across shuffled trace orders.\n"]

    data = rows(out / "table9_biloc_full_suite.csv")
    parts.append("# Table 9: local family certificates\n")
    for dataset in dict.fromkeys(row["dataset"] for row in data):
        subset = [row for row in data if row["dataset"] == dataset]
        parts += ["\\needspace{15\\baselineskip}\n", f"## {label(dataset)}\n",
                  table(["Radius", "Count", "Observed rate", "Upper rate", "BI upper (bits)"],
                        [[number(row["epsilon"]), row["S_loc"], number(row["p_hat_loc"]),
                          number(row["p_loc_plus"]), number(row["BI_loc_plus"])] for row in subset])]
    parts.append("Source: `table9_biloc_full_suite.csv`.\n")

    data = rows(out / "fullversion_four_byte.csv")
    has_rerun = any(row["rerun_rate"] for row in data)
    headers = ["Traces", "Printed successes", "Printed rate", "Archived rate"]
    if has_rerun:
        headers += ["Rerun rate", "Rerun median rank"]
    body = []
    for row in data:
        values = [row["traces"], row["printed_successes"], number(row["printed_rate"]),
                  number(row["archived_final_models_rate"])]
        if has_rerun:
            values += [number(row["rerun_rate"]), number(row["rerun_median_rank"])]
        body.append(values)
    parts += ["\\needspace{12\\baselineskip}\n", "# Four byte recovery\n", table(headers, body),
              "Source: `fullversion_four_byte.csv`.\n"]

    data = rows(out / "fullversion_epi_temperature.csv")
    parts += ["\\needspace{13\\baselineskip}\n", "# PI and EPI temperature sweep\n",
              table(["Trace set", "Raw PI variation", "EPI variation", "Labels preserved"],
                    [[label(row["dataset"]), number(row["raw_pi_variation"]), number(row["epi_variation"]),
                      row["argmax_preserved"]] for row in data]),
              "Source: `fullversion_epi_temperature.csv`. Variations are in bits.\n"]

    gaussian = out / "gaussian_oracle/gaussian_oracle_suite_summary.csv"
    masked = out / "masked_oracle/bayes_oracle_rows.csv"
    oracle_rows: list[list[str]] = []
    if gaussian.is_file():
        data = {row["model"]: row for row in rows(gaussian)}
        oracle_rows.append(["Gaussian byte", number(data["bayes_oracle_known_means"]["p_suite_mean"]),
                            number(data["learned_gaussian_template"]["p_suite_mean"]), "—"])
    if masked.is_file():
        data = rows(masked)
        oracle = [row for row in data if row["row_type"] == "oracle"]
        span = [row for row in data if row["row_type"] == "span_sweep" and row["receptive_field"] == "65"]
        if oracle and span:
            mean = lambda group, field: sum(float(row[field]) for row in group) / len(group)
            oracle_rows.append(["Masked locality", number(mean(oracle, "oracle_p_guess")),
                                number(mean(span, "holdout_success")), number(mean(oracle, "BI_plus_kl"))])
    if oracle_rows:
        parts += ["\\needspace{10\\baselineskip}\n", "# Table 11: synthetic oracle results\n",
                  table(["Setting", "Reference success", "Predictor success", "Oracle BI upper (bits)"], oracle_rows),
                  "The masked row's success gap compares the two success columns; the BI value is in bits. See `docs/TABLE11.md` for the settings.\n"]

    parts += ["\\newpage\n", "# Figure 1: dimension sweep\n",
              f"![Dimension sweep]({images}/figure1_dimension_sweep.png){{width=65%}}\n",
              "# Figure 2: local family curves\n",
              f"![Local family curves]({images}/figure2_biloc_selected_centers.png){{width=95%}}\n"]
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT, help="Folder with the generated tables and figures."
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=DEFAULT_OUT.parent / "combined_results.pdf",
        help="PDF to write; its Markdown source is saved next to it.",
    )
    args = parser.parse_args()
    out = args.out_dir.resolve()
    target = args.pdf.resolve()
    if target.suffix.lower() != ".pdf":
        parser.error("--pdf needs a file name that ends in .pdf")
    markdown = target.with_suffix(".md")
    try:
        source = report_text(out, os.path.relpath(out, target.parent))
    except ValueError as error:
        parser.error(str(error))
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(source, encoding="utf-8")
    except OSError as error:
        parser.error(f"Cannot write {markdown} ({error.strerror}); choose another location with --pdf")
    missing = [name for name in ("pandoc", "xelatex") if shutil.which(name) is None]
    if missing:
        parser.error(
            f"PDF build requires {' and '.join(missing)}; the Markdown report is at {markdown}. {TOOLS_HINT}"
        )
    build = REPO / "docs/guides/build"
    result = subprocess.run(
        ["bash", str(build / "tools/render_pdf.sh"), str(target),
         str(build / "metadata.yaml"), str(markdown)],
        cwd=target.parent,
    )
    if result.returncode:
        raise SystemExit(f"PDF build stopped (see the message above); the Markdown report is at {markdown}. {TOOLS_HINT}")
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
