import csv
import json
import re
from collections import Counter
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
KEEP_LABELS = {"GPE", "PERSON", "LOC", "FAC", "ORG", "NORP"}
HOME = re.compile(r"\bhome\b", re.IGNORECASE)

PARAGRAPH = re.compile(r"\S[\s\S]*?(?=\n[ \t\r]*\n|\Z)")


def normalize_ent(text):
    return re.sub(r"\s+", " ", text).strip().lower()


def save_csv(filename, rows, fields):
    path = SCRIPT_DIR / filename
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {path}")


def main():
    with (SCRIPT_DIR / "diary_ner_results.json").open(encoding="utf-8") as f:
        records = json.load(f)

    home_counts = Counter()
    other_counts = Counter()
    home_contexts = []
    n_home = n_other = 0

    for record in records:
        text = record["text_body"]
        for number, paragraph in enumerate(PARAGRAPH.finditer(text), start=1):
            home_mentions = len(HOME.findall(paragraph.group()))
            entities = [
                e for e in record["entities"]
                if e["entity_label"] in KEEP_LABELS
                and paragraph.start() <= e["start_char"]
                and e["end_char"] <= paragraph.end()
            ]

            present = {
                (e["entity_label"], normalize_ent(e["entity_text"]))
                for e in entities
            }

            if home_mentions:
                n_home += 1
                home_counts.update(present)
                home_contexts.append({
                    "entry_id": record["text_id"],
                    "date": record["full_date"],
                    "paragraph_number": number,
                    "home_mentions": home_mentions,
                    "entity_label_pairs": "; ".join(
                        f"{entity} [{label}]" for label, entity in sorted(present)
                    ),
                    "predicted_entities": "; ".join(
                        f"{e['entity_text']} [{e['entity_label']}]" for e in entities
                    ),
                    "paragraph_text": paragraph.group(),
                })
            else:
                n_other += 1
                other_counts.update(present)

    rows = []
    for key in home_counts.keys() | other_counts.keys():
        label, entity = key
        rows.append({
            "entity": entity,
            "entity_label": label,
            "home_paragraphs": home_counts[key],
            "other_paragraphs": other_counts[key],
            "total_paragraphs": home_counts[key] + other_counts[key],
            "home_group_size": n_home,
            "other_group_size": n_other,
            "percent_of_home_paragraphs": 100 * home_counts[key] / n_home,
            "percent_of_other_paragraphs": 100 * other_counts[key] / n_other,
        })
    rows.sort(key=lambda r: (-r["home_paragraphs"], r["entity"], r["entity_label"]))

    print(f"Paragraphs: {n_home + n_other}; with home: {n_home}; without home: {n_other}")
    print(f"{'Entity':<28} {'NER label':<10} {'With home':>10} {'Home %':>9} {'Other %':>9}")
    for row in [r for r in rows if r["home_paragraphs"] > 0][:20]:
        print(f"{row['entity']:<28} {row['entity_label']:<10} {row['home_paragraphs']:>10} "
              f"{row['percent_of_home_paragraphs']:>9.2f} "
              f"{row['percent_of_other_paragraphs']:>9.2f}")

    save_csv("home_entity_cooccurrence_labeled.csv", rows, [
        "entity", "entity_label", "home_paragraphs", "other_paragraphs",
        "total_paragraphs", "home_group_size", "other_group_size",
        "percent_of_home_paragraphs", "percent_of_other_paragraphs",
    ])
    save_csv("home_entity_contexts_labeled.csv", home_contexts, [
        "entry_id", "date", "paragraph_number", "home_mentions",
        "entity_label_pairs", "predicted_entities", "paragraph_text",
    ])


if __name__ == "__main__":
    main()
