import torch
import json
import numpy as np
from pathlib import Path
from transformers import BertTokenizer, BertModel

#Load the pretrained BERT model
MODEL_PATH = "bert-base-uncased"

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertModel.from_pretrained(MODEL_PATH)
print(f"Loaded pretrained model: {MODEL_PATH}")

model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Using device: {device}")

# Load texts
DATA_PATH = Path(__file__).resolve().parents[2] / "diary_entries.json"

with DATA_PATH.open("r", encoding="utf-8") as f:
    entries = json.load(f)

documents = [
    {
        "filename": f"entry_{entry['text_id']}",
        "text": entry["text_body"],
        "text_id": entry["text_id"],
        "date": entry["full_date"],
        "word_count": len(entry["text_body"].split()),
    }
    for entry in entries
]

print(f"Loaded {len(documents)} diary entries")
print(f"Total words: {sum(d['word_count'] for d in documents):,}")
print(f"Average document length: {np.mean([d['word_count'] for d in documents]):.0f} words")
print(f"Shortest: {min(d['word_count'] for d in documents)} words")
print(f"Longest: {max(d['word_count'] for d in documents)} words")

# --- Preview ---
print("\n=== Sample Documents ===\n")
for doc in documents[:3]:
    print(f"[{doc['filename']}] ({doc['word_count']} words)")
    print(f"  {doc['text'][:200]}...")
    print()

print(f"Setup complete. {len(documents)} documents ready for analysis.")

import re

# Output location for extracted occurrences
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = SCRIPT_DIR / "data" / "home_occurrences.json"

# Load diary entries
with DATA_PATH.open("r", encoding="utf-8") as f:
    entries = json.load(f)

# Match the whole word "home", including capitalized "Home"
home_pattern = re.compile(r"\bhome\b", re.IGNORECASE)

# Identify paragraphs separated by blank lines
paragraph_pattern = re.compile(r"\S[\s\S]*?(?=\n[ \t\r]*\n|\Z)")

home_occurrences = []

for entry in entries:
    paragraphs = paragraph_pattern.finditer(entry["text_body"])

    for paragraph_number, paragraph_match in enumerate(paragraphs, start=1):
        paragraph = paragraph_match.group(0)

        # Keep EVERY occurrence, including multiple matches in one paragraph
        for match in home_pattern.finditer(paragraph):
            home_occurrences.append({
                "occurrence_id": len(home_occurrences) + 1,
                "text_id": entry["text_id"],
                "date": entry["full_date"],
                "paragraph_number": paragraph_number,
                "paragraph": paragraph,
                "match": match.group(0),
                "start_char": match.start(),
                "end_char": match.end(),
            })

# Report counts
unique_entries = len({o["text_id"] for o in home_occurrences})
unique_paragraphs = len({
    (o["text_id"], o["paragraph_number"])
    for o in home_occurrences
})

print(f"Loaded {len(entries)} diary entries.")
print(f"Found {len(home_occurrences)} occurrences of 'home'.")
print(f"Across {unique_paragraphs} paragraphs in {unique_entries} entries.")

# Preview context around each target occurrence
print("\nSample occurrences:\n")

for occ in home_occurrences[:5]:
    paragraph = occ["paragraph"]
    start = occ["start_char"]
    end = occ["end_char"]

    preview = (
        paragraph[max(0, start - 100):start]
        + "[" + paragraph[start:end] + "]"
        + paragraph[end:end + 100]
    )

    print(f"Entry {occ['text_id']} | {occ['date']}")
    print(f"...{preview}...\n")

# Save the full paragraphs and occurrence positions for Step 5
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(home_occurrences, f, ensure_ascii=False, indent=2)

print(f"Saved to: {OUTPUT_PATH}")


def get_home_embedding(occ, tokenizer, model, device):
    paragraph = occ["paragraph"]
    start = occ["start_char"]
    end = occ["end_char"]

    # Confirm that the saved position identifies "home"
    if paragraph[start:end].lower() != "home":
        raise ValueError(f"Invalid target position: {occ['occurrence_id']}")

    # Tokenize the paragraph and retain each token's character positions
    encoded = tokenizer(
        paragraph,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )

    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    # Select tokens overlapping THIS occurrence of "home"
    target_indices = [
        i for i, (a, b) in enumerate(offsets)
        if a < end and b > start
    ]

    if not target_indices:
        raise ValueError(f"Could not locate occurrence {occ['occurrence_id']}")

    # Keep the full paragraph when it fits.
    # Otherwise, select a token window around the target occurrence.
    max_tokens = model.config.max_position_embeddings - 2
    target_width = target_indices[-1] - target_indices[0] + 1

    if target_width > max_tokens:
        raise ValueError("Target exceeds the BERT context limit.")

    left = max(0, target_indices[0] - (max_tokens - target_width) // 2)
    left = min(left, max(0, len(ids) - max_tokens))
    right = min(len(ids), left + max_tokens)

    # Add BERT's beginning and ending tokens
    window_ids = (
        [tokenizer.cls_token_id]
        + ids[left:right]
        + [tokenizer.sep_token_id]
    )

    input_ids = torch.tensor(
        [window_ids], dtype=torch.long, device=device
    )

    # Adjust target positions for the window and beginning token
    target_positions = [i - left + 1 for i in target_indices]

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
        )

    embedding = (
        outputs.last_hidden_state[0, target_positions]
        .mean(dim=0)
        .cpu()
        .numpy()
    )

    # Record which part of the paragraph BERT actually received
    context = {
        "context_start_char": offsets[left][0],
        "context_end_char": offsets[right - 1][1],
    }

    return embedding, context


# Extract one embedding per occurrence
print("\nExtracting contextual embeddings for 'home'...\n")

home_embeddings = []
home_metadata = []

for i, occ in enumerate(home_occurrences, start=1):
    embedding, context = get_home_embedding(
        occ, tokenizer, model, device
    )

    home_embeddings.append(embedding.tolist())
    home_metadata.append({**occ, **context})

    if i % 25 == 0 or i == len(home_occurrences):
        print(f"Processed {i}/{len(home_occurrences)} occurrences.")

# Save embeddings and matching metadata
output = {
    "embeddings": home_embeddings,
    "metadata": home_metadata,
}

EMBEDDING_PATH = SCRIPT_DIR / "data" / "home_embeddings.json"
EMBEDDING_PATH.parent.mkdir(parents=True, exist_ok=True)

with EMBEDDING_PATH.open("w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False)

print(f"\nExtracted {len(home_embeddings)} embeddings for 'home'.")
print(f"Saved to: {EMBEDDING_PATH}")