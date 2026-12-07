"""
Comparing the two uses of 'home' over time using the latest classifier run.
This uses accepted manual/weak labels first, then predictions for unresolved cases.
Weak labels and predictions remain provisional.
"""

import csv
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
RESULTS_DIR = DATA_DIR / "home_classifier"
LABELS = ["origin_family", "residence"]
DISPLAY_NAMES = ["Origin / family", "Residence / accommodation"]
COLORS = ["#356B9B", "#D89636"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    with (DATA_DIR / "home_occurrences.json").open(encoding="utf-8") as f:
        occurrences = {str(o["occurrence_id"]): o for o in json.load(f)}

    assigned = read_csv(RESULTS_DIR / "labels_used.csv")
    predictions = {r["occurrence_id"]: r
                   for r in read_csv(RESULTS_DIR / "remaining_predictions.csv")}

    rows = []
    excluded = 0
    for row in assigned:
        if row["label"] == "exclude":
            excluded += 1
            continue
        occurrence_id = row["occurrence_id"]
        if row["label"] in LABELS:
            label, source = row["label"], row["label_source"]
        elif occurrence_id in predictions:
            label = predictions[occurrence_id]["predicted_label"]
            source = "model_prediction"
        else:
            raise ValueError(f"No label or prediction for occurrence {occurrence_id}")
        if label not in LABELS:
            raise ValueError(f"Unrecognized category for occurrence {occurrence_id}")

        original = occurrences[occurrence_id]
        actual_date = date.fromisoformat(original["date"])
        quarter = (actual_date.month - 1) // 3 + 1
        rows.append({
            "occurrence_id": occurrence_id,
            "text_id": original["text_id"],
            "date": actual_date.isoformat(),
            "quarter": f"{actual_date.year} Q{quarter}",
            "category": label,
            "label_source": source,
        })

    if len({r["occurrence_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate occurrences in the classification results.")

    counts = defaultdict(Counter)
    sources = defaultdict(Counter)
    for row in rows:
        counts[row["quarter"]][row["category"]] += 1
        sources[row["quarter"]][row["label_source"]] += 1

    # Include any empty quarters between the first and last occurrences.
    first = date.fromisoformat(min(r["date"] for r in rows))
    last = date.fromisoformat(max(r["date"] for r in rows))
    first_index = first.year * 4 + (first.month - 1) // 3
    last_index = last.year * 4 + (last.month - 1) // 3
    quarters = [f"{i // 4} Q{i % 4 + 1}" for i in range(first_index, last_index + 1)]

    summary = []
    for quarter in quarters:
        total = sum(counts[quarter].values())
        summary.append({
            "quarter": quarter,
            "total_occurrences": total,
            "origin_family_count": counts[quarter]["origin_family"],
            "residence_count": counts[quarter]["residence"],
            "origin_family_percent": 100 * counts[quarter]["origin_family"] / total if total else "",
            "residence_percent": 100 * counts[quarter]["residence"] / total if total else "",
            "manual_labels": sources[quarter]["manual"],
            "weak_labels": sources[quarter]["weak"],
            "model_predictions": sources[quarter]["model_prediction"],
        })

    for name, table in [("home_meanings_over_time.csv", rows),
                        ("home_meanings_quarterly.csv", summary)]:
        with (RESULTS_DIR / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    fig, (ax_count, ax_share) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    x = list(range(len(quarters)))
    totals = [r["total_occurrences"] for r in summary]
    bottom_count = [0] * len(quarters)
    bottom_share = [0.0] * len(quarters)

    for label, display_name, color in zip(LABELS, DISPLAY_NAMES, COLORS):
        values = [counts[q][label] for q in quarters]
        shares = [100 * v / n if n else 0 for v, n in zip(values, totals)]
        ax_count.bar(x, values, bottom=bottom_count, label=display_name, color=color, width=0.65)
        ax_share.bar(x, shares, bottom=bottom_share, color=color, width=0.65)
        bottom_count = [a + b for a, b in zip(bottom_count, values)]
        bottom_share = [a + b for a, b in zip(bottom_share, shares)]

    for i, total in enumerate(totals):
        ax_count.text(i, total + 0.5, f"n={total}", ha="center", fontsize=9)
    ax_count.set_ylim(0, max(totals) * 1.22)
    ax_count.set_ylabel("Number of occurrences")
    ax_count.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax_count.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    ax_share.set_ylim(0, 100)
    ax_share.yaxis.set_major_formatter(PercentFormatter(100))
    ax_share.set_ylabel("Share of classified occurrences")
    ax_share.set_xlabel("Calendar quarter")
    ax_share.set_xticks(x, [q.replace(" ", "\n") for q in quarters])
    for ax in (ax_count, ax_share):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    provenance = Counter(r["label_source"] for r in rows)
    fig.suptitle("Uses of ‘home’ over time, 1955–1956", fontsize=16, y=0.97)
    fig.text(
        0.1, 0.025,
        f"{len(rows)} occurrences: {provenance['manual']} manual labels, "
        f"{provenance['weak']} weak labels, {provenance['model_prediction']} model predictions; "
        f"{excluded} out-of-scope uses excluded.\n"
        "Percentages are among classified ‘home’ occurrences, not all entries or words. "
        "Weak labels and predictions are provisional.\n"
        "The diary ends November 10, 1956, so the final quarter is incomplete.",
        fontsize=8,
    )
    fig.subplots_adjust(top=0.9, bottom=0.19, left=0.1, right=0.97, hspace=0.13)
    for suffix in ["png", "pdf"]:
        path = SCRIPT_DIR / f"home_meanings_over_time.{suffix}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)
    print("Quarterly counts:")
    for row in summary:
        print(f"{row['quarter']}: origin/family={row['origin_family_count']}, "
              f"residence={row['residence_count']}, total={row['total_occurrences']}")


if __name__ == "__main__":
    main()
