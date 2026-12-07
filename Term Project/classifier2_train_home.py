"""Train, evaluate, and apply a classifier for two uses of 'home'.

I ran classifier1_label_home.py first. I review its CSV and enter corrections
in manual_label before running this script. Blank manual labels use the weak
suggestions unless USE_WEAK_LABELS is set to False.

The evaluation uses held-out diary entries. When their labels come from rules,
the scores measure agreement with those rules, not independently verified meaning.
"""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Save figures without pausing at a plot window.
import matplotlib.pyplot as plt
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline


SCRIPT_DIR = Path(__file__).resolve().parent
INPUT_PATH = SCRIPT_DIR / "data" / "home_classification_labels.csv"
OUTPUT_DIR = SCRIPT_DIR / "data" / "home_classifier"
LABELS = ["origin_family", "residence"]
USE_WEAK_LABELS = True
MIN_PER_CATEGORY = 25
RANDOM_STATE = 42


def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_labels():
    with INPUT_PATH.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("The labeling table is empty.")

    seen = set()
    group_splits = defaultdict(set)
    allowed = {"", "origin_family", "residence", "exclude", "unsure"}
    for row in rows:
        occurrence_id = row["occurrence_id"]
        if occurrence_id in seen:
            raise ValueError(f"Duplicate occurrence_id: {occurrence_id}")
        seen.add(occurrence_id)

        manual = row["manual_label"].strip().lower()
        weak = row["weak_label"].strip().lower()
        if manual not in allowed or weak not in allowed:
            raise ValueError(f"Unrecognized label for occurrence {occurrence_id}")
        if row["split"] not in {"train", "test"}:
            raise ValueError(f"Invalid split for occurrence {occurrence_id}")
        group_splits[row["text_id"]].add(row["split"])

        if manual:
            row["label"] = manual
            row["label_source"] = "manual"
        elif USE_WEAK_LABELS or weak == "exclude":
            row["label"] = weak
            row["label_source"] = "weak" if weak else "unlabeled"
        else:
            row["label"] = ""
            row["label_source"] = "unlabeled"

        if not row["model_text"].strip():
            raise ValueError(f"Missing model_text for occurrence {occurrence_id}")

    if any(len(splits) > 1 for splits in group_splits.values()):
        raise ValueError("An entry appears in both train and test. Regenerate the labeling table.")
    return rows


def make_pipeline():
    # The pipeline learns the vocabulary and IDF weights from training data only.
    # I retain short words and phrases such as 'from TARGETHOME'.
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def main():
    rows = load_labels()
    labeled = [r for r in rows if r["label"] in LABELS]
    counts = Counter(r["label"] for r in labeled)

    train = [r for r in labeled if r["split"] == "train"]
    test = [r for r in labeled if r["split"] == "test"]

    X_train = [r["model_text"] for r in train]
    y_train = [r["label"] for r in train]
    X_test = [r["model_text"] for r in test]
    y_test = [r["label"] for r in test]

    # Fit and evaluate once on the fixed training/test split.
    model = make_pipeline()
    model.fit(X_train, y_train)
    predicted = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    classes = list(model.classes_)

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train), 1)), y_train)
    baseline_predicted = baseline.predict(np.zeros((len(test), 1)))

    manual_test_count = sum(r["label_source"] == "manual" for r in test)
    if manual_test_count == len(test):
        test_label_type = "manual labels"
        evaluation_note = "All test labels were entered manually."
    elif manual_test_count == 0:
        test_label_type = "weak labels"
        evaluation_note = (
            "All test labels came from weak rules. Scores measure agreement with "
            "those rules, not independently verified accuracy of meaning."
        )
    else:
        test_label_type = "mixed labels"
        evaluation_note = (
            f"Only {manual_test_count}/{len(test)} test labels were entered manually. "
            "Overall scores combine agreement with manual labels and weak rules."
        )

    report = classification_report(
        y_test, predicted, labels=LABELS, digits=3, zero_division=0
    )
    matrix = confusion_matrix(y_test, predicted, labels=LABELS)
    report_lines = [
        "HOME CLASSIFIER: HELD-OUT EVALUATION",
        "",
        evaluation_note,
        "Manual labels were assigned before examining test predictions.",
        "The weak rules were informed by prior close reading of this corpus.",
        "The small, selectively labeled test set may not represent ambiguous cases.",
        "",
        f"Total labeled occurrences: {len(labeled)}; categories: {dict(counts)}",
        f"Training: {len(train)} occurrences in {len({r['text_id'] for r in train})} entries",
        f"Test: {len(test)} occurrences in {len({r['text_id'] for r in test})} entries",
        f"Training labels: {dict(Counter(y_train))}",
        f"Test labels: {dict(Counter(y_test))}",
        "",
        f"Accuracy: {accuracy_score(y_test, predicted):.3f}",
        f"Macro F1: {f1_score(y_test, predicted, average='macro'):.3f}",
        f"Majority baseline accuracy: {accuracy_score(y_test, baseline_predicted):.3f}",
        f"Majority baseline macro F1: {f1_score(y_test, baseline_predicted, average='macro'):.3f}",
        "",
        report,
        "Rows = reference labels; columns = predictions.",
        f"Category order: {LABELS}",
        str(matrix),
        "",
        "Features: TF-IDF of words and two-word phrases in a target-marked context window.",
        "The target word was marked as TARGETHOME; no cluster labels, dates, or entry IDs were features.",
        "The vocabulary and TF-IDF weights were fit on training examples only.",
        "Diary entries were kept together across the train/test split.",
        "",
        "Instest_predictions.csv has mistakes and top_features.csv has feature weights.",
        "After evaluation, a separate final model was fit on all available labeled examples.",
        "The evaluation scores above belong to the training-only model, not that final refit.",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "evaluation.txt").write_text("\n".join(report_lines), encoding="utf-8")
    metrics = {
        "evaluation_note": evaluation_note,
        "train_counts": dict(Counter(y_train)),
        "test_counts": dict(Counter(y_test)),
        "manual_test_labels": manual_test_count,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "macro_f1": float(f1_score(y_test, predicted, average="macro")),
        "majority_baseline_accuracy": float(accuracy_score(y_test, baseline_predicted)),
        "classification_report": classification_report(
            y_test, predicted, labels=LABELS, output_dict=True, zero_division=0
        ),
        "label_order": LABELS,
        "confusion_matrix": matrix.tolist(),
        "train_entry_ids": sorted({r["text_id"] for r in train}),
        "test_entry_ids": sorted({r["text_id"] for r in test}),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    test_rows = []
    for i, row in enumerate(test):
        test_rows.append({
            "occurrence_id": row["occurrence_id"],
            "text_id": row["text_id"],
            "date": row["date"],
            "context": row["context"],
            "full_paragraph": row["full_paragraph"],
            "reference_label": row["label"],
            "label_source": row["label_source"],
            "weak_rule": row["weak_rule"],
            "predicted_label": predicted[i],
            "correct": bool(predicted[i] == row["label"]),
            "prob_origin_family": float(probabilities[i, classes.index("origin_family")]),
            "prob_residence": float(probabilities[i, classes.index("residence")]),
        })
    write_csv(OUTPUT_DIR / "test_predictions.csv", test_rows, list(test_rows[0]))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        matrix, display_labels=["Origin / family", "Residence"]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_ylabel("Reference label")
    ax.set_title(f"Home classifier: held-out {test_label_type}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Explain the model that produced the test predictions, before the final refit.
    names = model.named_steps["tfidf"].get_feature_names_out()
    coefficients = model.named_steps["classifier"].coef_[0]
    feature_rows = []
    for label, weights in [(classes[0], -coefficients), (classes[1], coefficients)]:
        strongest = [i for i in np.argsort(weights)[::-1] if weights[i] > 0][:15]
        for rank, i in enumerate(strongest, start=1):
            feature_rows.append({
                "favors_category": label,
                "rank": rank,
                "feature": names[i],
                "coefficient_toward_category": float(weights[i]),
            })
    write_csv(OUTPUT_DIR / "top_features.csv", feature_rows,
              ["favors_category", "rank", "feature", "coefficient_toward_category"])

    # Apply a final model to previously unlabeled cases after recording evaluation.
    final_model = make_pipeline()
    final_model.fit([r["model_text"] for r in labeled], [r["label"] for r in labeled])
    remaining = [r for r in rows if r["label"] not in LABELS and r["label"] != "exclude"]
    # Keep any notes I added while inspecting an earlier prediction export.
    previous_notes = {}
    prediction_path = OUTPUT_DIR / "remaining_predictions.csv"
    if prediction_path.exists():
        with prediction_path.open(encoding="utf-8-sig", newline="") as f:
            previous_notes = {r["occurrence_id"]: r.get("review_notes", "")
                              for r in csv.DictReader(f)}
    remaining_rows = []
    if remaining:
        remaining_predictions = final_model.predict([r["model_text"] for r in remaining])
        remaining_probabilities = final_model.predict_proba([r["model_text"] for r in remaining])
        final_classes = list(final_model.classes_)
        for i, row in enumerate(remaining):
            remaining_rows.append({
                "occurrence_id": row["occurrence_id"],
                "text_id": row["text_id"],
                "date": row["date"],
                "context": row["context"],
                "full_paragraph": row["full_paragraph"],
                "previous_status": row["label"] or "unlabeled",
                "weak_rule": row["weak_rule"],
                "predicted_label": remaining_predictions[i],
                "prob_origin_family": float(remaining_probabilities[i, final_classes.index("origin_family")]),
                "prob_residence": float(remaining_probabilities[i, final_classes.index("residence")]),
                "review_notes": previous_notes.get(row["occurrence_id"], ""),
            })
    write_csv(prediction_path, remaining_rows, [
        "occurrence_id", "text_id", "date", "context", "full_paragraph", "previous_status",
        "weak_rule", "predicted_label", "prob_origin_family", "prob_residence", "review_notes",
    ])

    # Preserve a record of all labels and exclusions used for this run.
    snapshot_rows = [{key: row[key] for key in [
        "occurrence_id", "text_id", "date", "split", "context", "weak_label",
        "weak_rule", "manual_label", "label", "label_source", "notes",
    ]} for row in rows]
    write_csv(OUTPUT_DIR / "labels_used.csv", snapshot_rows, list(snapshot_rows[0]))
    joblib.dump(model, OUTPUT_DIR / "evaluation_model.joblib")
    joblib.dump(final_model, OUTPUT_DIR / "final_model.joblib")

    print("\n".join(report_lines[:19]))
    print(f"Applied the final model to {len(remaining)} previously unlabeled/unsure occurrences.")
    print(f"Kept {sum(r['label'] == 'exclude' for r in rows)} out-of-scope occurrences separate.")
    print("Prediction probabilities are model estimates; ambiguous cases still need interpretation.")
    print(f"Saved reports, tables, figure, and models to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
