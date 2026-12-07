import json
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rcParams["figure.dpi"] = 150

#Load home embeddings:
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"

with (DATA_DIR / "home_embeddings.json").open(
    "r", encoding="utf-8"
) as f:
    data = json.load(f)

home_embeddings = np.array(data["embeddings"])
home_metadata = data["metadata"]

print(f"Loaded {len(home_embeddings)} 'home' embeddings.")
print(f"Embedding shape: {home_embeddings.shape}")

# Find optimal k using Silhouette score
if len(home_embeddings) >= 10:
    k_range = range(2, min(8, len(home_embeddings) // 2))
    sil_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(home_embeddings)
        sil_scores.append(silhouette_score(home_embeddings, labels))
        print(f"  k={k}: silhouette={sil_scores[-1]:.3f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), sil_scores, "ro-")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Optimal Clusters for 'Home' Embeddings")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("home_cluster_selection.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    #### SEE [1]

    best_k = list(k_range)[np.argmax(sil_scores)]
    print(f"\nBest k by silhouette: {best_k}")
else:
    best_k = 2
    print(f"Too few occurrences for silhouette analysis. Using k={best_k}.")

# Cluster with k=2 (social vs economic).
K_HOME = 2
km_home = KMeans(n_clusters=K_HOME, random_state=42, n_init=10)
home_cluster_labels = km_home.fit_predict(home_embeddings)

print(f"\nHome clusters (k={K_HOME}):")
for c in range(K_HOME):
    count = (home_cluster_labels == c).sum()
    print(f"  Cluster {c}: {count} occurrences")

# PCA visualization.
    #### SEE [2] below for the visualization
pca_home = PCA(n_components=2)
home_2d = pca_home.fit_transform(home_embeddings)

colors = ["#E74C3C", "#3498DB"]

fig, ax = plt.subplots(figsize=(10, 8))

for c in range(K_HOME):
    mask = home_cluster_labels == c
    ax.scatter(
        home_2d[mask, 0], home_2d[mask, 1],
        c=colors[c], s=50, alpha=0.6, label=f"Cluster {c}",
        edgecolors="black", linewidths=0.3,
    )

ax.set_xlabel(f"PC1 ({pca_home.explained_variance_ratio_[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({pca_home.explained_variance_ratio_[1]:.1%} variance)")
ax.set_title("Contextual Embeddings of 'Home': Two Clusters")
ax.legend()
ax.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("home_embeddings_pca.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("\nSaved plots to home_cluster_selection.png and home_embeddings_pca.png")

# --- Save cluster labels for later steps ---
output = {
    "home_cluster_labels": home_cluster_labels.tolist(),
    "K_HOME": K_HOME,
}
with (DATA_DIR / "home_cluster_labels.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(output, f, indent=2)


# Fit a separate five-cluster solution
km_home_5 = KMeans(n_clusters=5, random_state=42, n_init=10)
home_labels_5 = km_home_5.fit_predict(home_embeddings)

fig, ax = plt.subplots(figsize=(10, 8))
cmap = plt.get_cmap("tab10")

for c in range(5):
    mask = home_labels_5 == c

    ax.scatter(
        home_2d[mask, 0],
        home_2d[mask, 1],
        color=cmap(c),
        s=50,
        alpha=0.6,
        label=f"Cluster {c} (n={mask.sum()})",
        edgecolors="black",
        linewidths=0.3,
    )

ax.set_xlabel(
    f"PC1 ({pca_home.explained_variance_ratio_[0]:.1%} variance)"
)
ax.set_ylabel(
    f"PC2 ({pca_home.explained_variance_ratio_[1]:.1%} variance)"
)
ax.set_title("Contextual Embeddings of 'Home': Five Clusters")
ax.legend()
ax.grid(True, alpha=0.2)

plt.tight_layout()

FIGURE_PATH = (
    Path(__file__).resolve().parent / "home_embeddings_pca_k5.png"
)
fig.savefig(FIGURE_PATH, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Saved figure to: {FIGURE_PATH}")

# Elbow method: test 1 through 7 clusters
elbow_k_range = range(1, 8)
inertias = []

for k in elbow_k_range:
    km_elbow = KMeans(n_clusters=k, random_state=42, n_init=10)
    km_elbow.fit(home_embeddings)
    inertias.append(km_elbow.inertia_)

# Plot
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(list(elbow_k_range), inertias, "bo-")
ax.set_xticks(list(elbow_k_range))
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Inertia")
ax.set_title("Elbow Method for 'Home' Embeddings")
ax.grid(True, alpha=0.3)

plt.tight_layout()

ELBOW_PATH = (
    Path(__file__).resolve().parent / "home_elbow.png"
)
fig.savefig(ELBOW_PATH, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Saved elbow plot to: {ELBOW_PATH}")


import csv

# Choose the clustering solution to review
review_model = km_home_5
review_labels = home_labels_5

k = review_model.n_clusters

# Distances in the full embedding space, not the PCA plot
distances = review_model.transform(home_embeddings)

review_rows = []
example_rows = []

for cluster in range(k):
    indices = np.flatnonzero(review_labels == cluster)

    # Sort from closest to farthest from this cluster's center
    indices = indices[
        np.argsort(distances[indices, cluster])
    ]

    print(f"\nCLUSTER {cluster}: {len(indices)} occurrences\n")

    for rank, idx in enumerate(indices, start=1):
        meta = home_metadata[idx]
        paragraph = meta["paragraph"]
        start = meta["start_char"]
        end = meta["end_char"]

        # Highlight this specific occurrence
        snippet = (
            paragraph[max(0, start - 150):start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:end + 150]
        )

        highlighted_paragraph = (
            paragraph[:start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:]
        )

        row = {
            "cluster": cluster,
            "cluster_size": len(indices),
            "rank_from_center": rank,
            "distance_to_center": round(float(distances[idx, cluster]), 4),
            "occurrence_id": meta["occurrence_id"],
            "text_id": meta["text_id"],
            "date": meta["date"],
            "example": snippet,
            "full_paragraph": highlighted_paragraph,
            "interpretation": "",
            "notes": "",
        }

        review_rows.append(row)

        # Five central examples per cluster
        if rank <= 5:
            example_rows.append(row)
            print(f"{rank}. Entry {meta['text_id']} | {meta['date']}")
            print(f"   ...{snippet}...\n")

# Save tables
TABLE_DIR = Path(__file__).resolve().parent / "data"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

tables = {
    f"home_cluster_examples_k{k}.csv": example_rows,
    f"home_cluster_review_k{k}.csv": review_rows,
}

for filename, rows in tables.items():
    path = TABLE_DIR / filename

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# 2-cluster
review_model = km_home
review_labels = home_cluster_labels

k = review_model.n_clusters

# Distances in the full embedding space, not the PCA plot
distances = review_model.transform(home_embeddings)

review_rows = []
example_rows = []

for cluster in range(k):
    indices = np.flatnonzero(review_labels == cluster)

    # Sort from closest to farthest from this cluster's center
    indices = indices[
        np.argsort(distances[indices, cluster])
    ]

    print(f"\nCLUSTER {cluster}: {len(indices)} occurrences\n")

    for rank, idx in enumerate(indices, start=1):
        meta = home_metadata[idx]
        paragraph = meta["paragraph"]
        start = meta["start_char"]
        end = meta["end_char"]

        # Highlight this specific occurrence
        snippet = (
            paragraph[max(0, start - 150):start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:end + 150]
        )

        highlighted_paragraph = (
            paragraph[:start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:]
        )

        row = {
            "cluster": cluster,
            "cluster_size": len(indices),
            "rank_from_center": rank,
            "distance_to_center": round(float(distances[idx, cluster]), 4),
            "occurrence_id": meta["occurrence_id"],
            "text_id": meta["text_id"],
            "date": meta["date"],
            "example": snippet,
            "full_paragraph": highlighted_paragraph,
            "interpretation": "",
            "notes": "",
        }

        review_rows.append(row)

        # Five central examples per cluster
        if rank <= 5:
            example_rows.append(row)
            print(f"{rank}. Entry {meta['text_id']} | {meta['date']}")
            print(f"   ...{snippet}...\n")

# Save tables
TABLE_DIR = Path(__file__).resolve().parent / "data"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

tables = {
    f"home_cluster_examples_k{k}.csv": example_rows,
    f"home_cluster_review_k{k}.csv": review_rows,
}

for filename, rows in tables.items():
    path = TABLE_DIR / filename

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")

# 4 cluster (b/c of 5-cluster duplicate):

# Fit four clusters
km_home_4 = KMeans(n_clusters=4, random_state=42, n_init=10)
home_labels_4 = km_home_4.fit_predict(home_embeddings)

# Select this solution for the review tables
review_model = km_home_4
review_labels = home_labels_4
k = review_model.n_clusters

k = review_model.n_clusters

# Distances in the full embedding space, not the PCA plot
distances = review_model.transform(home_embeddings)

review_rows = []
example_rows = []

for cluster in range(k):
    indices = np.flatnonzero(review_labels == cluster)

    # Sort from closest to farthest from this cluster's center
    indices = indices[
        np.argsort(distances[indices, cluster])
    ]

    print(f"\nCLUSTER {cluster}: {len(indices)} occurrences\n")

    for rank, idx in enumerate(indices, start=1):
        meta = home_metadata[idx]
        paragraph = meta["paragraph"]
        start = meta["start_char"]
        end = meta["end_char"]

        # Highlight this specific occurrence
        snippet = (
            paragraph[max(0, start - 150):start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:end + 150]
        )

        highlighted_paragraph = (
            paragraph[:start]
            + "[" + paragraph[start:end] + "]"
            + paragraph[end:]
        )

        row = {
            "cluster": cluster,
            "cluster_size": len(indices),
            "rank_from_center": rank,
            "distance_to_center": round(float(distances[idx, cluster]), 4),
            "occurrence_id": meta["occurrence_id"],
            "text_id": meta["text_id"],
            "date": meta["date"],
            "example": snippet,
            "full_paragraph": highlighted_paragraph,
            "interpretation": "",
            "notes": "",
        }

        review_rows.append(row)

        # Five central examples per cluster
        if rank <= 5:
            example_rows.append(row)
            print(f"{rank}. Entry {meta['text_id']} | {meta['date']}")
            print(f"   ...{snippet}...\n")

# Save tables
TABLE_DIR = Path(__file__).resolve().parent / "data"
TABLE_DIR.mkdir(parents=True, exist_ok=True)

tables = {
    f"home_cluster_examples_k{k}.csv": example_rows,
    f"home_cluster_review_k{k}.csv": review_rows,
}

for filename, rows in tables.items():
    path = TABLE_DIR / filename

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# Plotting k4:

fig, ax = plt.subplots(figsize=(10, 8))
cmap = plt.get_cmap("tab10")

for c in range(4):
    mask = home_labels_4 == c

    ax.scatter(
        home_2d[mask, 0],
        home_2d[mask, 1],
        color=cmap(c),
        s=50,
        alpha=0.6,
        label=f"Cluster {c} (n={mask.sum()})",
        edgecolors="black",
        linewidths=0.3,
    )

ax.set_xlabel(
    f"PC1 ({pca_home.explained_variance_ratio_[0]:.1%} variance)"
)
ax.set_ylabel(
    f"PC2 ({pca_home.explained_variance_ratio_[1]:.1%} variance)"
)
ax.set_title("Contextual Embeddings of 'Home': Four Clusters")
ax.legend()
ax.grid(True, alpha=0.2)

plt.tight_layout()

FIGURE_PATH_K4 = (
    Path(__file__).resolve().parent / "home_embeddings_pca_k4.png"
)
fig.savefig(FIGURE_PATH_K4, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Saved figure to: {FIGURE_PATH_K4}")