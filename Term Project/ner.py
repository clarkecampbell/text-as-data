from pathlib import Path
import json
import spacy

# Folder containing this Python script
script_dir = Path(__file__).resolve().parent

# Go up two folders to find the exported JSON
json_path = (script_dir / ".." / ".." / "diary_entries.json").resolve()

with json_path.open(encoding="utf-8") as f:
    records = json.load(f)

nlp = spacy.load("en_core_web_sm")

for record in records:
    doc = nlp(record["text_body"])

    record["entities"] = [
        {
            "entity_text": ent.text,
            "entity_label": ent.label_,
            "start_char": ent.start_char,
            "end_char": ent.end_char
        }
        for ent in doc.ents
    ]

print(f"Processed {len(records)} entries.")

output_path = script_dir / "diary_ner_results.json"

with output_path.open("w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

print(f"Saved results to {output_path}")