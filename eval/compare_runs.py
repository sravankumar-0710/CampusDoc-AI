"""Compare two CampusDoc AI evaluation runs side-by-side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = [
    ("overall_accuracy", "Overall Accuracy", True),
    ("easy_accuracy", "Easy Accuracy", True),
    ("hard_accuracy", "Hard Accuracy", True),
    ("unanswerable_refusal_rate", "Unanswerable Refusal Rate", True),
    ("retrieval_hit_rate", "Retrieval Hit Rate @k", True),
    ("avg_keyword_recall", "Avg Keyword Recall", True),
    ("hallucination_rate", "Hallucination Rate", False),
    ("avg_total_time_sec", "Avg Latency (s)", False),
    ("peak_ram_mb", "Peak RAM (MB)", False),
]


def compare_summaries(summary_a_path: Path, summary_b_path: Path, out_md: Path | None = None) -> pd.DataFrame:
    a = json.loads(summary_a_path.read_text(encoding="utf-8"))
    b = json.loads(summary_b_path.read_text(encoding="utf-8"))

    rows = []
    for key, label, higher_is_better in METRICS:
        va = a.get(key)
        vb = b.get(key)
        delta = round(vb - va, 4) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
        direction = ""
        if delta is not None:
            if delta == 0:
                direction = "same"
            elif (delta > 0 and higher_is_better) or (delta < 0 and not higher_is_better):
                direction = "improved"
            else:
                direction = "regressed"
        rows.append(
            {
                "Metric": label,
                a["run_name"]: va,
                b["run_name"]: vb,
                "Delta (B - A)": delta,
                "Outcome": direction,
            }
        )

    df = pd.DataFrame(rows)
    if out_md:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        md_lines = [
            f"# Evaluation Comparison: `{a['run_name']}` vs `{b['run_name']}`",
            "",
            df.to_markdown(index=False),
            "",
            f"- **Run A config**: `{json.dumps(a['config'])}`",
            f"- **Run B config**: `{json.dumps(b['config'])}`",
        ]
        out_md.write_text("\n".join(md_lines), encoding="utf-8")
        print(f"Saved markdown comparison: {out_md}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evaluation summary JSON files.")
    parser.add_argument("summary_a", type=Path, help="Baseline *_summary.json")
    parser.add_argument("summary_b", type=Path, help="Improved *_summary.json")
    parser.add_argument("--out", type=Path, default=None, help="Optional markdown output path.")
    args = parser.parse_args()

    df = compare_summaries(args.summary_a, args.summary_b, out_md=args.out)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
