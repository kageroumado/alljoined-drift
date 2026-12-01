"""Verdicts for predictions P1–P5 (PREDICTIONS.md, amendment 1). Reads results/sub-XX.json.

    python3 -I summarize.py        prints the verdicts and writes results/summary.json

Accuracy is pairwise identification. Chance is 0.5. P2 compares accuracy above chance:
(cross − 0.5) / (within − 0.5). A ratio of raw accuracies would sit near 1 by construction.
Session dates come from the pre-session questionnaire.
"""
import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
QUESTIONNAIRE = Path(os.environ.get("ALLJOINED_DATA", HERE / "data")) / "pre-session questionnaire.xlsx"
S = (1, 2, 3, 4)
CROSS = [(a, b) for a, b in permutations(S, 2)]
BOOT = 5000
rng = np.random.default_rng(7)


def session_days():
    q = pd.read_excel(QUESTIONNAIRE, usecols=["AJ 1.6M subject #", "Date"])
    q.columns = ["subject", "date"]
    days = {}
    for sub, g in q.groupby("subject"):
        d = pd.to_datetime(g["date"]).sort_values().to_list()
        if len(d) == 4:
            days[int(sub)] = {s: (d[s - 1] - d[0]).days for s in S}
    return days


def acc(r, block, variant, a, b, metric="pairwise"):
    return r[block][f"{variant}|{a}|{b}"][metric]


def within(r, block, variant):
    return np.mean([acc(r, block, variant, s, s) for s in S])


def cross(r, block, variant):
    return np.mean([acc(r, block, variant, a, b) for a, b in CROSS])


def boot_mean(x):
    x = np.asarray(x)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(BOOT)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    rs = [json.loads(p.read_text()) for p in sorted((HERE / "results").glob("sub-*.json"))]
    days = session_days()
    out = {"subjects": len(rs)}
    for block in ("ident", "lda"):
        w = np.array([within(r, block, "raw") for r in rs])
        c = np.array([cross(r, block, "raw") for r in rs])
        wa = np.array([within(r, block, "aligned") for r in rs])
        ca = np.array([cross(r, block, "aligned") for r in rs])
        out[block] = {
            "within_raw": boot_mean(w), "cross_raw": boot_mean(c),
            "within_aligned": boot_mean(wa), "cross_aligned": boot_mean(ca),
            "P1_subjects_cross_below_within": int((c < w).sum()),
            "P2_above_chance_ratio": float((c.mean() - 0.5) / (w.mean() - 0.5)),
            "P4_recovery": float((ca.mean() - c.mean()) / (w.mean() - c.mean())),
            "P4_recovery_vs_aligned_within": float((ca.mean() - c.mean()) / (wa.mean() - c.mean())),
            "top1_within_raw": float(np.mean([np.mean([acc(r, block, "raw", s, s, "top1") for s in S]) for r in rs])),
            "top1_cross_raw": float(np.mean([np.mean([acc(r, block, "raw", a, b, "top1") for a, b in CROSS]) for r in rs])),
        }
        # P3: days between sessions vs cross-session accuracy. Both are centered within each subject.
        per_sub = []
        for r in rs:
            dd = days.get(r["subject"])
            if dd is None:
                continue
            x = np.array([abs(dd[a] - dd[b]) for a, b in CROSS], float)
            y = np.array([acc(r, block, "raw", a, b) for a, b in CROSS])
            per_sub.append((x - x.mean(), y - y.mean()))

        def rho(idx):
            xs = np.concatenate([per_sub[i][0] for i in idx])
            ys = np.concatenate([per_sub[i][1] for i in idx])
            return spearmanr(xs, ys).statistic

        boots = [rho(rng.integers(0, len(per_sub), len(per_sub))) for _ in range(2000)]
        out[block]["P3_rho"] = float(rho(range(len(per_sub))))
        out[block]["P3_ci"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        out[block]["P3_subjects_with_dates"] = len(per_sub)
    # P5: train on three sessions with one session's trial count, vs train on one session. Same test session.
    diff = []
    for r in rs:
        for b in S:
            single = np.mean([acc(r, "lda", "raw", a, b) for a in S if a != b])
            diff.append(r["pooled"][f"raw|matched|{b}"]["pairwise"] - single)
    full = [r["pooled"][f"raw|full|{b}"]["pairwise"] for r in rs for b in S]
    out["P5_matched_minus_single"] = boot_mean(diff)
    out["P5_pooled_full"] = boot_mean(full)
    out["P5_pooled_full_aligned"] = boot_mean([r["pooled"][f"aligned|full|{b}"]["pairwise"] for r in rs for b in S])
    out["days_between_sessions"] = {k: [v[s] for s in S] for k, v in days.items()}
    (HERE / "results" / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "days_between_sessions"}, indent=1))


if __name__ == "__main__":
    main()
