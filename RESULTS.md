# Results — cross-session drift in Alljoined-1.6M

Run 2026-11-30 on all 20 subjects, test partition: 200 images, about 20 presentations per session, 4 sessions
on separate days, 3–80 days apart (median span 9 days). Predictions and the one amendment were committed
before the group run (`git log`). The code is `analyze.py`, and `summarize.py` produces the verdicts. Group means are given with 95%
bootstrap intervals over subjects.

**The measure is pairwise identification, with chance at 50%.** For a probe averaged over 10 trials, it is the share of the
other 199 images that rank below its true image. Template matching ranks by correlation with 10-trial
templates. The trained decoder is a shrinkage LDA on 100 PCs, trained on single trials and tested on 5-trial pseudo-trials.

## Findings

1. **A decoder trained on one day loses a third of its signal on another day.** The LDA scores 58.2% within a session
   [55.9, 60.7] and 55.4% across sessions [53.7, 57.4]. Measured above chance, that is 8.2 points falling to 5.4.
   Template matching keeps 78% (55.5% → 54.2%). Cross falls below within in 19 of 20 subjects for the LDA and 17 of 20 for templates.
2. **The loss does not grow with time.** Across session pairs 0 to 80 days apart (median 5; subject 18 logged two
   sessions on one date), accuracy is unrelated to the gap
   (Spearman ρ = +0.10 [−0.03, 0.23] for the LDA, +0.05 [−0.10, 0.20] for templates). Each new session brings a fresh offset,
   most likely from re-fitting the headset, so the cost is paid at every session, the next day as much as two months later.
3. **Sessions differ in quality more than they drift.** Within one subject, the best and worst sessions' within-session accuracy
   differ by a median of 10.5 points. That is nearly four times the 2.8-point cross-session loss.
4. **Label-free alignment recovers about a third of the loss and lifts every session.** Each session is re-centered on its
   own mean epoch and its spatial covariance is whitened, with no labels. Cross-session LDA accuracy rises from 55.4% to 56.4%, recovering 35% of the gap.
   Within-session accuracy rises too (58.2% → 58.7%). For templates, alignment lifts cross-session accuracy to the raw within-session level.
5. **Align, then pool.** At an equal trial count, a decoder trained on three mixed sessions scores 1.4 points *below*
   one trained on a single other session ([−1.7, −1.1]; 75 of 80 subject×session cells). Mixing sessions adds variance.
   With all three sessions' trials it reaches 59.4%, and after alignment **62.0% [60.4, 63.8]**. That beats the
   single-session within-session decoder in 17 of 20 subjects, using no labels from the test day.

6. **Exploratory: most of the gain needs no calibration on the test day** (`trials_needed.py`, one split per subject).
   The pooled decoder is trained on three aligned sessions, and the new session's alignment comes from only its first N trials in recording order:

   | N trials (at 5 per second) | 0 | 20 | 50 | 100 | 200 (40 s) | 500 | 1000 (3.3 min) | all (~4,000) |
   |---|---|---|---|---|---|---|---|---|
   | pooled accuracy | 60.1% | 59.6% | 60.4% | 60.7% | 61.0% | 61.4% | 61.6% | 61.9% |

   Aligning the *training* sessions alone takes raw pooling from 59.4% to 60.1%. The new session's own alignment adds
   1.8 points: half of that after 200 trials, nearly all of it after 1,000. Twenty trials make it worse, because the covariance estimate is too noisy.

## Verdicts

| | Prediction | Result | Verdict |
|---|---|---|---|
| P1 | cross < within in ≥16/20 subjects | 19/20 LDA, 17/20 templates | holds |
| P2 | cross ≤ 80% of within (above chance) | 66% LDA, 78% templates | holds |
| P3 | accuracy falls with days between sessions | ρ +0.10 and +0.05, intervals include 0 | fails |
| P4 | alignment recovers ≥ ⅓ of the gap (LDA) | 0.35; 0.29 if measured against aligned within | holds, narrowly |
| P5 | pooled beats single-session at matched trial count | −1.4 points | fails: mixing raw sessions costs accuracy |

200-way top-1 stays at floor under every condition: LDA 1.6% within and 1.0% cross, against 0.5% chance (amendment 1).

## Limits

- Only the test partition is used (200 images, 10-trial averages), with linear decoders. Deep models trained on the
  66k-trial training partition may drift differently.
- Alignment uses the new session's own unlabeled trials. Finding 6 measures how many: about 200 trials for half the gain.
- Three random splits per subject. The dates come from the pre-session questionnaire, read by subject number only.
- Data are CC BY-NC-SA 4.0. Code and the numbers above can be shared. Derived EEG cannot.
