"""Export a reproducible paragraph sample for a manual NER audit.

This sample is for discovering errors and developing corrections, not for
measuring the accuracy of corrections developed from these same examples.
It includes one paragraph per selected diary entry and oversamples 'home'.
"""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def collect_paragraphs(records):
    paragraphs = []
    for record in records:
        text = record["text_body"]
        for entity in record["entities"]:
            if text[entity["start_char"]:entity["end_char"]] != entity["entity_text"]:
                raise ValueError(f"Entity positions do not match entry {record['text_id']}")

        # Blank lines separate paragraphs in the text exported from R.
        matches = re.finditer(r"\S[\s\S]*?(?=\n[ \t\r]*\n|\Z)", text)
        for number, match in enumerate(matches, start=1):
            predictions = []
            for entity in record["entities"]:
                start, end = entity["start_char"], entity["end_char"]
                if start < match.end() and end > match.start():
                    mention = " ".join(entity["entity_text"].split())
                    item = f"{len(predictions) + 1}. {mention} [{entity['entity_label']}]"
                    if start < match.start() or end > match.end():
                        item += " (spans a paragraph boundary)"
                    predictions.append(item)

            paragraphs.append({
                "entry_id": record["text_id"],
                "date": record["full_date"],
                "paragraph_number": number,
                "contains_home": bool(re.search(r"\bhome\b", match.group(), re.I)),
                "paragraph_text": match.group(),
                "predicted_entities": "\n".join(predictions) or "(none)",
                "corrections": "",
                "missed_entities": "",
                "notes": "",
                "review_status": "Not reviewed",
            })
    return paragraphs


def sample_entries(paragraphs, contains_home, excluded_ids, count, rng):
    candidates = defaultdict(list)
    for paragraph in paragraphs:
        if (paragraph["contains_home"] == contains_home
                and paragraph["entry_id"] not in excluded_ids):
            candidates[paragraph["entry_id"]].append(paragraph)
    selected_ids = rng.sample(sorted(candidates), min(count, len(candidates)))
    return [rng.choice(candidates[entry_id]) for entry_id in selected_ids]


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=script_dir / "ner_review_sample.csv")
    args = parser.parse_args()

    with (script_dir / "diary_ner_results.json").open(encoding="utf-8") as f:
        records = json.load(f)
    paragraphs = collect_paragraphs(records)
    rng = random.Random(42)
    home = sample_entries(paragraphs, True, set(), 20, rng)
    other = sample_entries(paragraphs, False, {p["entry_id"] for p in home}, 20, rng)
    sample = sorted(home + other, key=lambda p: (p["date"], p["paragraph_number"]))
    if not sample:
        raise ValueError("No paragraphs found.")

    # Exclusive creation protects any annotations already entered in this CSV.
    # To create another copy, pass --output with a different filename.
    with args.output.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sample[0]))
        writer.writeheader()
        writer.writerows(sample)
    print(f"Saved {len(home)} home paragraphs and {len(other)} other paragraphs.")
    print(f"Review file: {args.output.resolve()}")


if __name__ == "__main__":
    main()
