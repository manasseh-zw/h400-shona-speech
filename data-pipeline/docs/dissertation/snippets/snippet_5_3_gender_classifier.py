"""
CODE SNIPPET 5.3 — Custom Logistic Regression Gender Classifier
Source: sna-data-pipeline/src/tests/audio/audit_speaker/train_gender_classifier.py
"""

import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from speechbrain.inference.speaker import EncoderClassifier

ECAPA_SR = 16_000
LABEL_MAP = {"female": 0, "male": 1}

# ═══════════════════ ECAPA-TDNN Embedding Extraction ═══════════════════

def load_wav_16k(wav_path):
    """Load any WAV file as mono float32 resampled to 16 kHz."""
    arr, sr = sf.read(str(wav_path), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != ECAPA_SR:
        t = torch.from_numpy(arr).unsqueeze(0)
        t = torchaudio.functional.resample(t, orig_freq=sr, new_freq=ECAPA_SR)
        arr = t.squeeze(0).numpy()
    return arr

def extract_embeddings(wav_paths, encoder, device):
    """Run each clip through ECAPA-TDNN and return L2-normalised 192-d vectors."""
    embeddings = []
    for path in wav_paths:
        arr = load_wav_16k(path)
        wav_t = torch.from_numpy(arr).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = encoder.encode_batch(wav_t)
        vec = emb.squeeze().cpu().numpy()
        vec = vec / (np.linalg.norm(vec) + 1e-10)
        embeddings.append(vec)
    return np.array(embeddings, dtype=np.float32)

# ═══════════════════ Model & Training Data Setup ═══════════════════

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
encoder = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    run_opts={"device": str(device)},
)
encoder.eval()

# Manually verified clips sorted into two directories
training_dir = Path("gender_training_data")
female_wavs = sorted((training_dir / "female").glob("*.wav"))  # 160 clips
male_wavs   = sorted((training_dir / "male").glob("*.wav"))    # 152 clips

female_embs = extract_embeddings(female_wavs, encoder, device)
male_embs   = extract_embeddings(male_wavs,   encoder, device)

X = np.concatenate([female_embs, male_embs], axis=0)
y = np.array([0] * len(female_embs) + [1] * len(male_embs))

# ═══════════════════ Stratified Cross-Validation ═══════════════════

n_splits = min(5, len(female_embs), len(male_embs))
cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

cv_scores = []
for train_idx, val_idx in cv.split(X, y):
    clf_cv = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    clf_cv.fit(X[train_idx], y[train_idx])
    cv_scores.append(clf_cv.score(X[val_idx], y[val_idx]))

print(f"CV accuracy: {np.mean(cv_scores):.3f}")  # 1.000 across all folds

# ═══════════════════ Final Model & Payload Export ═══════════════════

clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
clf.fit(X, y)

print(classification_report(y, clf.predict(X), target_names=["Female", "Male"]))

payload = {
    "model": clf,
    "metadata": {
        "n_female_clips": len(female_embs),
        "n_male_clips":   len(male_embs),
        "train_accuracy":  round(clf.score(X, y), 4),
        "cv_accuracy":     round(float(np.mean(cv_scores)), 4),
        "ecapa_hub_id":   "speechbrain/spkrec-ecapa-voxceleb",
        "trained_at":      datetime.now(timezone.utc).isoformat(),
    },
}

with open("gender_classifier_ecapa.pkl", "wb") as f:
    pickle.dump(payload, f)
