"""Exploratory (not pre-registered): how many unlabeled trials the test session's alignment needs.

The training sessions are aligned on all their own trials. The test session is aligned with statistics from only
its first N trials, in recording order, and those statistics are then applied to every trial of that session.
The script reports the pooled decoder (three training sessions) and the single-session cross decoder.

    python3 -I trials_needed.py      writes results/trials_needed.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402

N_TRIALS = (0, 20, 50, 100, 200, 500, 1000, None)   # 0 = raw test session, None = all trials


def align_with(x_fit: np.ndarray, x_apply: np.ndarray) -> np.ndarray:
    mean = x_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mean
    cov = np.einsum("nct,ndt->cd", xc, xc) / (xc.shape[0] * xc.shape[2])
    w, v = np.linalg.eigh(cov)
    inv_sqrt = (v / np.sqrt(np.maximum(w, 1e-8 * w.max()))) @ v.T
    return np.einsum("cd,ndt->nct", inv_sqrt, x_apply - mean)


def main():
    out = {}
    for sub in range(1, 21):
        x, meta = A.load_subject(sub)
        rows = {s: (meta.session == s).to_numpy() for s in A.SESSIONS}
        full = x.copy()
        for s in A.SESSIONS:
            full[rows[s]] = A.align(x[rows[s]])
        rng = np.random.default_rng(1000 * sub)
        halves, images = A.split_halves(meta, rng)
        res = {}
        for n in N_TRIALS:
            pooled, single = [], []
            for b in A.SESSIONS:
                xb = full.copy()
                xs = x[rows[b]]
                if n == 0:
                    xb[rows[b]] = xs
                elif n is not None:
                    xb[rows[b]] = align_with(xs[:n], xs)
                f = A.features(xb)
                rest = tuple(s for s in A.SESSIONS if s != b)
                pooled.append(A.decoder(f, halves, images, rest, b, rng)[1])
                single.append(np.mean([A.decoder(f, halves, images, (a,), b, rng)[1] for a in rest]))
            res["all" if n is None else str(n)] = {"pooled": float(np.mean(pooled)), "single": float(np.mean(single))}
        out[sub] = res
        print(f"sub-{sub:02d}", {k: round(v["pooled"], 3) for k, v in res.items()}, flush=True)
    (A.OUT / "trials_needed.json").write_text(json.dumps(out, indent=1))
    keys = list(next(iter(out.values())))
    for k in keys:
        p = np.array([out[s][k]["pooled"] for s in out])
        q = np.array([out[s][k]["single"] for s in out])
        print(f"N={k:>5}  pooled {p.mean():.4f}  single-session cross {q.mean():.4f}")


if __name__ == "__main__":
    main()
