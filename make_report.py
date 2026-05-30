"""
Make a report from the result CSVs.

Reads the CSV files from run_local.py or run_spark_aws.py and writes a
markdown and html report with tables and a plot.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results"))
REPORT_DIR = Path(os.getenv("REPORT_DIR", "report"))

def read_optional_csv(path: Path) -> pd.DataFrame | None:
    # read the csv if it is there
    if not path.exists():
        return None
    return pd.read_csv(path)

def format_float(x) -> str:
    # round numbers for the table
    if pd.isna(x):
        return ""
    try:
        return f"{float(x):.4f}"
    except Exception:
        return str(x)

def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    # build a markdown table from some columns
    if df is None or df.empty:
        return "_No data available._\n"
    existing = [c for c in columns if c in df.columns]
    tmp = df[existing].copy()
    for c in tmp.columns:
        if pd.api.types.is_numeric_dtype(tmp[c]):
            tmp[c] = tmp[c].map(format_float)
    header = "| " + " | ".join(existing) + " |"
    sep = "| " + " | ".join(["---"] * len(existing)) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in tmp.to_numpy()]
    return "\n".join([header, sep] + rows) + "\n"

def make_main_plot(main: pd.DataFrame, out_path: Path) -> None:
    # bar plot of the IV estimates
    if main is None or main.empty:
        return
    plot_df = main.copy()
    plot_df["label"] = plot_df["instrument_set"].astype(str) + " / " + plot_df["layer"].astype(str) + " / " + plot_df["learner"].astype(str)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(plot_df["label"], plot_df["theta_iv"].astype(float))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Classical IV and DML-IV estimates")
    ax.set_xlabel("Estimated return to schooling")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

def write_markdown(main: pd.DataFrame | None, comparison: pd.DataFrame | None, repeated: pd.DataFrame | None, bootstrap: pd.DataFrame | None) -> str:
    # write the report text in markdown
    lines = []
    lines.append("# Duflo DID/IV + DML-PLIV Results Report\n")
    lines.append("## Project summary\n")
    lines.append(
        "This project estimates a DML-PLIV version of the Duflo (2001) INPRES design. "
        "The classical layer runs Duflo-style DID/IV estimates. The DML layer cross-fits "
        "machine-learning predictions of log wages, schooling, and instruments from controls, "
        "then computes the residualized IV moment.\n"
    )
    lines.append("## Main estimates\n")
    lines.append(markdown_table(main, ["instrument_set", "layer", "learner", "theta_iv", "first_stage_F", "first_stage_pi", "reduced_form_rho", "n"]))
    lines.append("\n![IV estimates](main_iv_estimates.png)\n")
    lines.append("## DML learner comparison\n")
    lines.append("This table compares `theta_DML_IV` when the nuisance functions are estimated by different ML methods.\n")
    lines.append(markdown_table(comparison, ["instrument_set", "learner", "theta_iv", "first_stage_F", "first_stage_pi", "reduced_form_rho", "n"]))
    lines.append("## Repeated-split stability\n")
    lines.append(markdown_table(repeated, ["instrument_set", "learner", "runs", "theta_mean", "theta_median", "theta_sd", "first_stage_F_mean"]))
    lines.append("\n## Numba bootstrap summary\n")
    lines.append(markdown_table(bootstrap, ["residual_file", "backend", "reps", "theta_original", "theta_boot_sd", "theta_ci_025", "theta_ci_975", "first_stage_F"]))
    lines.append("\n## Interpretation checklist\n")
    lines.append("1. Check that the first-stage F-statistic is not close to zero.\n")
    lines.append("2. Compare classical IV and DML-IV estimates under the same instrument.\n")
    lines.append("3. Treat the simple instrument as the clearest DID/Wald design.\n")
    lines.append("4. Treat age-specific instruments as a richer Duflo-style robustness check.\n")
    lines.append("5. Use Ridge as the main DML learner; use Lasso/GBT/RF as programming robustness.\n")
    return "\n".join(lines)

def markdown_to_simple_html(markdown_text: str) -> str:
    # tiny markdown to html converter just for this report
    html_lines = ["<html><head><meta charset='utf-8'><title>Duflo DML Report</title>"]
    html_lines.append("<style>body{font-family:Arial;max-width:960px;margin:40px auto;line-height:1.5} table{border-collapse:collapse} td,th{border:1px solid #ccc;padding:5px 8px} code{background:#eee;padding:2px}</style>")
    html_lines.append("</head><body>")
    in_table = False
    for line in markdown_text.splitlines():
        if line.startswith("# "):
            html_lines.append(f"<h1>{line[2:]}</h1>")
        elif line.startswith("## "):
            html_lines.append(f"<h2>{line[3:]}</h2>")
        elif line.startswith("!["):
            start = line.find("](")
            end = line.find(")")
            src = line[start + 2:end]
            html_lines.append(f"<img src='{src}' style='max-width:100%;'>")
        elif line.startswith("| "):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= {"-", ":"} for c in cells):
                continue
            tag = "th" if not in_table else "td"
            if not in_table:
                html_lines.append("<table>")
                in_table = True
            html_lines.append("<tr>" + "".join([f"<{tag}>{c}</{tag}>" for c in cells]) + "</tr>")
        else:
            if in_table:
                html_lines.append("</table>")
                in_table = False
            if line.strip():
                html_lines.append(f"<p>{line}</p>")
    if in_table:
        html_lines.append("</table>")
    html_lines.append("</body></html>")
    return "\n".join(html_lines)

def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    main_results = read_optional_csv(RESULTS_DIR / "main_results.csv")
    comparison = read_optional_csv(RESULTS_DIR / "dml_ml_comparison.csv")
    repeated_summary = read_optional_csv(RESULTS_DIR / "repeated_splits_summary.csv")
    bootstrap_summary = read_optional_csv(RESULTS_DIR / "bootstrap_summary.csv")
    if main_results is not None:
        make_main_plot(main_results, REPORT_DIR / "main_iv_estimates.png")
    report_md = write_markdown(main_results, comparison, repeated_summary, bootstrap_summary)
    (REPORT_DIR / "report.md").write_text(report_md)
    (REPORT_DIR / "report.html").write_text(markdown_to_simple_html(report_md))
    print(f"Saved report files to {REPORT_DIR.resolve()}")

if __name__ == "__main__":
    main()
