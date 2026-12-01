"""Cross-session drift on the Alljoined-1.6M test partition. PREDICTIONS.md defines the measures.

    python3 -I analyze.py [subject ...]     writes results/sub-XX.json, one per subject

The EEG file has one row for each metadata row where partition is "stim_test" and dropped is False.
Both are in the same order. Above-chance decoding confirms this match.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safeload  # noqa: E402

# Folder in the Hugging Face layout (see README).
DATA = Path(os.environ.get("ALLJOINED_DATA", Path(__file__).resolve().parent / "data"))
OUT = Path(__file__).resolve().parent / "results"
WINDOW = 150          # samples: 0–600 ms at 250 Hz
BIN = 5               # 20 ms bins → 30 bins × 32 channels = 960 features
HALF = 10             # trials per image per half-session
PSEUDO = 5            # trials averaged per test pseudo-trial
REPEATS = 3
PCS = 100
SESSIONS = (1, 2, 3, 4)


def load_subject(sub: int):
    folder = DATA / "preprocessed_eeg" / f"sub-{sub:02d}"
    meta = pd.read_parquet(folder / "experiment_metadata_categories.parquet")
    meta = meta[(meta.partition == "stim_test") & (~meta.dropped)].reset_index(drop=True)
    x = safeload.load(folder / "preprocessed_eeg_test_flat.npy")["preprocessed_eeg_data"]
    if len(x) != len(meta):
        raise ValueError(f"sub-{sub:02d}: {len(x)} trials vs {len(meta)} metadata rows")
    x = x[:, :, :WINDOW].astype(np.float32)
    return x, meta


def align(x: np.ndarray) -> np.ndarray:
    """Align one session without labels. Subtract the session's mean epoch, then whiten its spatial covariance."""
    x = x - x.mean(axis=0, keepdims=True)
    cov = np.einsum("nct,ndt->cd", x, x) / (x.shape[0] * x.shape[2])
    w, v = np.linalg.eigh(cov)
    inv_sqrt = (v / np.sqrt(np.maximum(w, 1e-8 * w.max()))) @ v.T
    return np.einsum("cd,ndt->nct", inv_sqrt, x)


def features(x: np.ndarray) -> np.ndarray:
    n, c, t = x.shape
    return x.reshape(n, c, t // BIN, BIN).mean(axis=3).reshape(n, -1)


def split_halves(meta, rng):
    """Split the trials of each session and image into two disjoint halves of HALF trials."""
    halves = {}
    for (s, img), idx in meta.groupby(["session", "image_path"]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        if len(idx) < 2 * HALF:
            continue
        halves[(s, img)] = (idx[:HALF], idx[HALF:2 * HALF])
    images = sorted({img for (_, img) in halves if all((s, img) in halves for s in SESSIONS)})
    return halves, images


def scores(s: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Return top-1 accuracy and pairwise identification.

    Pairwise is the share of wrong images ranked below the true one."""
    true = s[np.arange(len(truth)), truth][:, None]
    pairwise = ((s < true).sum(1) / (s.shape[1] - 1)).mean()
    return float((np.argmax(s, axis=1) == truth).mean()), float(pairwise)


def identification(f, halves, images, a, b):
    """200-way template matching. Templates come from half 0 of session a. Probes come from half 1 of session b."""
    t = np.stack([f[halves[(a, i)][0]].mean(0) for i in images])
    p = np.stack([f[halves[(b, i)][1]].mean(0) for i in images])
    t = (t - t.mean(1, keepdims=True)) / t.std(1, keepdims=True)
    p = (p - p.mean(1, keepdims=True)) / p.std(1, keepdims=True)
    return scores(p @ t.T, np.arange(len(images)))


def pseudo_trials(f, idx):
    return f[idx].reshape(-1, PSEUDO, f.shape[1]).mean(1)


def decoder(f, halves, images, train_sessions, b, rng, n_train=None):
    """Shrinkage LDA on PCA features. It trains on single trials from half 0 of the training sessions.
    It tests on 5-trial pseudo-trials from half 1 of session b. n_train keeps that many training trials at random."""
    xs, ys = [], []
    for k, i in enumerate(images):
        for s in train_sessions:
            xs.append(f[halves[(s, i)][0]])
            ys += [k] * HALF
    xtr, ytr = np.concatenate(xs), np.asarray(ys)
    if n_train is not None and n_train < len(ytr):
        keep = rng.choice(len(ytr), n_train, replace=False)
        xtr, ytr = xtr[keep], ytr[keep]
    xte = np.concatenate([pseudo_trials(f, halves[(b, i)][1]) for i in images])
    yte = np.repeat(np.arange(len(images)), HALF // PSEUDO)
    pca = PCA(PCS, random_state=0).fit(xtr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(pca.transform(xtr), ytr)
    return scores(lda.decision_function(pca.transform(xte)), yte)


def run(sub: int) -> dict:
    x, meta = load_subject(sub)
    variants = {"raw": x, "aligned": x.copy()}
    for s in SESSIONS:
        rows = (meta.session == s).to_numpy()
        variants["aligned"][rows] = align(x[rows])
    feats = {k: features(v) for k, v in variants.items()}
    out = {"subject": sub, "trials": int(len(meta)), "ident": {}, "lda": {}, "pooled": {}}
    for r in range(REPEATS):
        rng = np.random.default_rng(1000 * sub + r)
        halves, images = split_halves(meta, rng)
        out["images"] = len(images)
        for name, f in feats.items():
            for a in SESSIONS:
                for b in SESSIONS:
                    key = f"{name}|{a}|{b}"
                    out["ident"].setdefault(key, []).append(identification(f, halves, images, a, b))
                    out["lda"].setdefault(key, []).append(decoder(f, halves, images, (a,), b, rng))
            for b in SESSIONS:
                rest = tuple(s for s in SESSIONS if s != b)
                n_single = HALF * len(images)
                out["pooled"].setdefault(f"{name}|full|{b}", []).append(decoder(f, halves, images, rest, b, rng))
                out["pooled"].setdefault(f"{name}|matched|{b}", []).append(
                    decoder(f, halves, images, rest, b, rng, n_train=n_single))
        print(f"sub-{sub:02d} repeat {r + 1}/{REPEATS}", flush=True)
    for block in ("ident", "lda", "pooled"):
        out[block] = {k: {"top1": float(np.mean([v[0] for v in vs])), "pairwise": float(np.mean([v[1] for v in vs]))}
                      for k, vs in out[block].items()}
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    subs = [int(s) for s in sys.argv[1:]] or list(range(1, 21))
    for sub in subs:
        path = OUT / f"sub-{sub:02d}.json"
        if path.exists():
            continue
        path.write_text(json.dumps(run(sub), indent=1))
