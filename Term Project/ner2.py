import json
import re
from pathlib import Path
from collections import Counter

# JSON saved alongside this Python file
script_dir = Path(__file__).resolve().parent
ENT_PATH = script_dir / "diary_ner_results.json"

with ENT_PATH.open("r", encoding="utf-8") as f:
    records = json.load(f)

# Extract entity mentions from all diary entries
all_entities = [
    entity
    for record in records
    for entity in record["entities"]
]

print("Loaded diary entries:", len(records))
print("Loaded entity mentions:", len(all_entities))


def normalize_ent(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text.lower()


entity_counts = Counter(
    (e["entity_label"], normalize_ent(e["entity_text"]))
    for e in all_entities
)

KEEP_LABELS = {"GPE", "PERSON", "LOC", "FAC", "ORG", "NORP"} #these are the labels I want

filtered = [                                        #filter for them
    e for e in all_entities
    if e["entity_label"] in KEEP_LABELS
]

print("Filtered entity mentions:", len(filtered))

# Count mentions of every entity type, from most to least frequent.
label_counts = Counter(e["entity_label"] for e in all_entities)

print("\nEntity type frequencies:")
print(f"{'Entity type':<12} {'Mentions':>8}")
for label, n in label_counts.most_common():
    print(f"{label:<12} {n:>8}")


## Count by label and separate counts by entity type

counts_by_label = {lab: Counter() for lab in KEEP_LABELS}

for e in filtered:
    lab = e["entity_label"]
    txt = normalize_ent(e["entity_text"])
    counts_by_label[lab][txt] += 1

for lab, _ in label_counts.most_common():
    if lab not in KEEP_LABELS:
        continue
    print(f"\nTop 15 {lab}:")
    for ent_text, n in counts_by_label[lab].most_common(15):
        print(f"{n:>7}  {ent_text}")
