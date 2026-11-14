from pathlib import Path
import json

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from sklearn.feature_extraction.text import TfidfVectorizer

DATA_DIR = Path("data")

with open(DATA_DIR / "train_core_vs_neg.json", "r", encoding="utf-8") as f:
    train_data = json.load(f)

with open(DATA_DIR / "test_core_vs_neg.json", "r", encoding="utf-8") as f:
    test_data = json.load(f)

X_train_texts = [t for (t, y) in train_data]
y_train = [y for (t, y) in train_data]

X_test_texts = [t for (t, y) in test_data]
y_test = [y for (t, y) in test_data]

vectorizer = TfidfVectorizer(
    lowercase=True,
    min_df=5,
    max_df=0.9
)

X_train = vectorizer.fit_transform(X_train_texts)
X_test = vectorizer.transform(X_test_texts)

clf = LogisticRegression(
    l1_ratio=1,
    solver="liblinear",
    max_iter=2000
    )

clf.fit(X_train, y_train)

import numpy as np

#test set predictions
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix:")
print(cm)

print("\nClassification report:")
print(classification_report(y_test, y_pred))

###ROC AUC
auc = roc_auc_score(y_test, y_prob)
print("ROC AUC:", round(auc, 8))


from pathlib import Path
import joblib

MODEL_DIR = Path.cwd() / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer_l1.joblib")
joblib.dump(clf, MODEL_DIR / "merchant_logreg_l1.joblib")

print("Saved TF-IDF vectorizer and classifier to /models/")

n_nonzero = np.sum(clf.coef_ != 0)
print("Number of non-zero coefficients:", n_nonzero)



words_with_weights = sorted(
    zip(vectorizer.get_feature_names_out(), clf.coef_[0]),
    key=lambda x: x[1]
)

top_positive = [
    (word, weight)
    for word, weight in reversed(words_with_weights)
    if weight > 0
][:15]

top_negative = [
    (word, weight)
    for word, weight in words_with_weights
    if weight < 0
][:15]

print("Top 15 positive words — CORE:")
for word, weight in top_positive:
    print(word, weight)

print("Top 15 negative words — NEG:")
for word, weight in top_negative:
    print(word, weight)



for word, weight in words_with_weights:
    if word in ["ship", "ships", "shipping"]:
        print("Ship comparison\n", word, weight)


print("Examining chunks the model misclassified:")

false_positives = [
    text
    for text, actual, predicted in zip(X_test_texts, y_test, y_pred)
    if actual == 0 and predicted == 1
]

false_negatives = [
    text
    for text, actual, predicted in zip(X_test_texts, y_test, y_pred)
    if actual == 1 and predicted == 0
]

for category, examples in [
    ("FALSE POSITIVES: NEG predicted as CORE", false_positives),
    ("FALSE NEGATIVES: CORE predicted as NEG", false_negatives)
]:
    print("\n", category)
    print("Total:", len(examples))

    for i, text in enumerate(examples[:10], start=1):
        print("\nExample", i)
        print(text)