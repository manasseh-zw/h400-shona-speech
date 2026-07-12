"""
CODE SNIPPET 5.4 — Runtime Speaker Classification & Clustering
Source: sna-data-pipeline/src/classify_speakers.py
"""

import pickle
from collections import defaultdict

import hdbscan
import numpy as np
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

# ═══════════════════ Configuration ═══════════════════

ECAPA_SR = 16_000                          # ECAPA-TDNN input sample rate
EMBED_DIM = 192                            # speaker embedding dimensionality
EMBED_BATCH_SIZE = 32                      # clips per GPU micro-batch
GENDER_UNKNOWN_THRESHOLD = 0.65            # below this confidence → "Unknown"

HDBSCAN_MIN_CLUSTER_SIZE = 50              # minimum members to form a cluster
HDBSCAN_MIN_SAMPLES = 10                   # core-point density parameter
HDBSCAN_METRIC = "euclidean"
HDBSCAN_CLUSTER_SELECTION_METHOD = "eom"   # Excess of Mass extraction

NOISE_RESCUE_THRESHOLD = 0.75              # cosine-sim floor for noise rescue

GENDER_LABEL_TO_CODE = {"Female": 0, "Male": 1, "Unknown": -1}

# ═══════════════════ Load Pre-Trained Gender Classifier ═══════════════════

with open("/data/models/gender_classifier_ecapa.pkl", "rb") as f:
    payload = pickle.load(f)

gender_clf = payload["model"]              # LogisticRegression trained on ECAPA embeddings

device = "cuda" if torch.cuda.is_available() else "cpu"
speaker_encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": device},
)
speaker_encoder.eval()

# ═══════════════════ Gender Prediction with Unknown Thresholding ═══════════════════

# After extracting and L2-normalising ECAPA embeddings for the batch:
emb_norm_batch = emb_batch / (np.linalg.norm(emb_batch, axis=1, keepdims=True) + 1e-10)
proba_batch = gender_clf.predict_proba(emb_norm_batch)

for i, idx in enumerate(valid_indices):
    female_p = float(proba_batch[i][female_col_idx])
    male_p   = float(proba_batch[i][male_col_idx])
    conf     = max(female_p, male_p)

    # Clips where the classifier is not confident enough are labelled Unknown
    # rather than forced into a binary category
    if conf < GENDER_UNKNOWN_THRESHOLD:
        pred_code = GENDER_LABEL_TO_CODE["Unknown"]
    elif female_p >= male_p:
        pred_code = GENDER_LABEL_TO_CODE["Female"]
    else:
        pred_code = GENDER_LABEL_TO_CODE["Male"]

    gender_code[idx]       = pred_code
    gender_confidence[idx] = conf

# ═══════════════════ Gender-Partitioned HDBSCAN Clustering ═══════════════════

def fit_hdbscan_partition(partition_indices, emb_by_index,
                          cluster_id_start, partition_name):
    """Cluster one gender partition independently via HDBSCAN."""
    if len(partition_indices) < HDBSCAN_MIN_CLUSTER_SIZE:
        return cluster_id_start, {}, {}

    matrix = np.stack([emb_by_index[i] for i in partition_indices], axis=0)

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric=HDBSCAN_METRIC,
        cluster_selection_method=HDBSCAN_CLUSTER_SELECTION_METHOD,
        core_dist_n_jobs=-1,
    )
    raw_labels = clusterer.fit_predict(matrix)

    # Re-number clusters by descending size for stable, interpretable IDs
    counts = defaultdict(int)
    for lbl in raw_labels:
        if lbl != -1:
            counts[int(lbl)] += 1

    sorted_raw = sorted(counts.keys(), key=lambda k: (-counts[k], k))
    raw_to_cluster = {raw: cluster_id_start + i for i, raw in enumerate(sorted_raw)}

    labels_by_index = {}
    for idx, raw_label in zip(partition_indices, raw_labels):
        labels_by_index[idx] = -1 if int(raw_label) == -1 else raw_to_cluster[int(raw_label)]

    return cluster_id_start + len(sorted_raw), labels_by_index, clusterer.probabilities_

# Cluster female and male embedding spaces separately to avoid
# cross-gender merging — each partition gets its own ID range
next_id = 0
next_id, female_labels, _ = fit_hdbscan_partition(
    female_indices, embeddings_matrix, next_id, "Female"
)
next_id, male_labels, _ = fit_hdbscan_partition(
    male_indices, embeddings_matrix, next_id, "Male"
)

# ═══════════════════ Noise-Point Rescue by Centroid Similarity ═══════════════════

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

# Build L2-normalised centroid for each discovered cluster
centroid_by_cluster = {}
for cid, members in cluster_member_indices.items():
    centroid = np.stack([embeddings_matrix[i] for i in members]).mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-10)
    centroid_by_cluster[cid] = centroid

# Points that HDBSCAN marked as noise (-1) are given a second chance:
# assign them to the nearest same-gender cluster if cosine similarity
# exceeds the rescue threshold
n_rescued = 0
for idx in range(n_total):
    if not embedding_ok[idx] or cluster_id[idx] != -1:
        continue

    g = gender_predicted[idx]
    candidates = (female_cluster_ids if g == "Female"
                  else male_cluster_ids if g == "Male"
                  else all_cluster_ids)

    vec = embeddings_matrix[idx]
    best_cluster, best_sim = -1, -1.0
    for cid in candidates:
        sim = cosine_similarity(vec, centroid_by_cluster[cid])
        if sim > best_sim:
            best_sim, best_cluster = sim, cid

    if best_sim >= NOISE_RESCUE_THRESHOLD:
        cluster_id[idx]    = best_cluster
        noise_rescued[idx] = True
        n_rescued += 1

# Result: 2535 noise points → 794 rescued, 1741 remain (10.25 % noise rate)
