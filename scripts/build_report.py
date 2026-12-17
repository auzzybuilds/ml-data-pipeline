#!/usr/bin/env python3
"""Render docs/results.svg from the real metrics in reports/metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "reports" / "metrics.json"
OUT_PATH = ROOT / "docs" / "results.svg"


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def build_svg(metrics: dict) -> str:
    test = metrics["test"]
    validation = metrics["validation"]
    dataset = metrics["dataset"]
    model_name = metrics["selected_model"].replace("_", " ").title()

    cards = [
        ("Accuracy", test["accuracy"]),
        ("Precision", test["precision"]),
        ("Recall", test["recall"]),
        ("F1", test["f1"]),
        ("ROC AUC", test["roc_auc"]),
    ]
    card_parts: list[str] = []
    for index, (label, value) in enumerate(cards):
        x = 24 + index * 164
        card_parts.append(
            f'<rect x="{x}" y="86" width="148" height="82" rx="10" fill="#16233b" stroke="#263a5a"/>'
            f'<text x="{x + 16}" y="113" fill="#93a7c0" font-size="12">{label}</text>'
            f'<text x="{x + 16}" y="148" fill="#e6eef8" font-size="26" font-weight="700">{_format_metric(value)}</text>'
        )

    comparison = [
        ("ROC AUC", validation["logistic_regression"]["roc_auc"], validation["hist_gradient_boosting"]["roc_auc"]),
        ("F1", validation["logistic_regression"]["f1"], validation["hist_gradient_boosting"]["f1"]),
    ]
    bar_parts: list[str] = []
    for row, (label, lr_value, hgb_value) in enumerate(comparison):
        y = 224 + row * 64
        bar_parts.append(
            f'<text x="24" y="{y + 16}" fill="#e6eef8" font-size="13" font-weight="600">{label}</text>'
            f'<rect x="96" y="{y + 2}" width="{lr_value * 330:.1f}" height="16" rx="4" fill="#38bdf8"/>'
            f'<text x="{104 + lr_value * 330:.1f}" y="{y + 15}" fill="#cfe1f3" font-size="11">Logistic regression {lr_value:.4f}</text>'
            f'<rect x="96" y="{y + 24}" width="{hgb_value * 330:.1f}" height="16" rx="4" fill="#2dd4bf"/>'
            f'<text x="{104 + hgb_value * 330:.1f}" y="{y + 37}" fill="#cfe1f3" font-size="11">Gradient boosting {hgb_value:.4f}</text>'
        )

    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="860" height="360" viewBox="0 0 860 360" '
        'font-family="Segoe UI, Helvetica, Arial, sans-serif" role="img" '
        'aria-label="UCI Adult held-out test results and validation comparison">'
        '<rect width="860" height="360" rx="14" fill="#0f172a"/>'
        '<text x="24" y="38" fill="#f4f8ff" font-size="21" font-weight="700">'
        'UCI Adult income prediction - held-out test results</text>'
        f'<text x="24" y="62" fill="#93a7c0" font-size="12">{model_name} - '
        f'{dataset["test_rows"]:,} test rows - threshold {test["threshold"]}</text>'
        + "".join(card_parts)
        + '<text x="24" y="204" fill="#7dd3fc" font-size="13" font-weight="700">'
        'Validation comparison (selected by ROC AUC)</text>'
        + "".join(bar_parts)
        + '<text x="24" y="346" fill="#6b84a1" font-size="11">'
        'Source: reports/metrics.json - UCI Adult train 32,561 rows / test 16,281 rows</text>'
        '</svg>\n'
    )


def main() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_svg(metrics), encoding="utf-8")
    print(f"wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
