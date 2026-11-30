# Predictions — cross-session drift in Alljoined-1.6M

Written 2026-11-30, before any decoding was run. Committed to this folder's git history before the analysis code ran.

## Data

Alljoined-1.6M (Xu et al. 2025, arXiv 2508.18571; CC BY-NC-SA 4.0). This analysis uses the test partition only:
- 20 subjects, 4 sessions each, on separate days. The dates come from the pre-session questionnaire.
- 200 images, each shown about 20 times per session.
- Emotiv Flex 2, 32 channels, epochs from −200 to 1000 ms at 250 Hz.
- The released data are noise-normalized with a whitening matrix estimated on the training partition.

## Measures

- **Identification:** 200-way nearest-template accuracy. Chance is 0.5%. The template is the mean of 10 trials of each
  image from session A, and the probe is the mean of 10 trials of the same image from session B. Pearson correlation is
  taken over channels × time, 0–600 ms. Within-session (A = B) uses disjoint halves, so trial counts match the
  cross-session case.
- **Trained decoder:** a shrinkage LDA on PCA features for 200-way identification on 5-trial pseudo-trials. It is trained on
  one session and tested on held-out pseudo-trials from the same session, or on another session.
- **Label-free alignment:** each session is re-centered and re-whitened using only its own trials' statistics, with no
  image labels. The variants are mean removal per feature, then whitening of the spatial covariance (Euclidean alignment).

## Predictions

| | Prediction | Test |
|---|---|---|
| P1 | Cross-session identification is below within-session in at least 16 of 20 subjects | count of subjects, mean over the 12 ordered cross pairs vs the 4 within |
| P2 | Across subjects, cross-session accuracy is at most 80% of within-session accuracy, for both measures | ratio of group means |
| P3 | Accuracy falls as the days between sessions grow: a negative Spearman correlation over all cross pairs, pooled with a subject fixed effect | rho < 0 with a 95% bootstrap interval (by subject) excluding 0 |
| P4 | Label-free alignment recovers at least a third of the within-to-cross gap for the trained decoder | (aligned cross − raw cross) / (within − raw cross) ≥ 0.33 |
| P5 | Training on three sessions and testing on the fourth beats training on one session and testing on another by more than the trial count alone explains | pooled-3 accuracy vs single-session accuracy with the training trials subsampled to match |

Every verdict is reported, including the failures. Anything not listed here is reported as exploratory.

## Amendment 1 — 2026-11-30, after the subject-1 pilot, before any other subject

The registered measure is 200-way top-1 identification, and the subject-1 pilot put it at floor:
0.8–1.3% for every session pair and variant, against 0.5% chance. That is the expected level. The
paper's best model gets 6.0% top-1 on this task (ENIGMA, Table 1), trained on 66k trials and
probed with 80-trial averages, so 10-trial averages leave top-1 no room to move. P1–P5 cannot be tested
on it. Subject 1's pilot results are discarded and recomputed under the measure below.

**The primary measure becomes pairwise identification:** the share of distractor images that the probe
ranks below its true image. Chance is 50%. For template matching, the rank is by correlation; for the
decoder, by the LDA decision score. It uses the same templates, probes, splits and decoders as above,
and P1–P5 apply to it unchanged. Top-1 is still computed and reported.
