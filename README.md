# Cross-session drift in Alljoined-1.6M

An EEG image decoder trained on one day works worse on another day. This repository measures that loss in the
[Alljoined-1.6M](https://huggingface.co/datasets/Alljoined/Alljoined-1.6M) dataset (Xu et al. 2025,
[arXiv:2508.18571](https://arxiv.org/abs/2508.18571)). It also tests a cheap fix.

The dataset has 20 people. Each person did 4 sessions on different days, with a 32-channel Emotiv Flex 2
headset. This analysis uses the test partition: 200 images, each shown about 20 times per session.

## Findings

All numbers are pairwise identification accuracy. Chance is 50%.

1. **A decoder loses about a third of its above-chance accuracy on a new day.** Same day: 58.2%. Different day: 55.4%.
   This happens in 19 of 20 people.
2. **The loss does not grow with time.** Sessions 0 days apart lose as much as sessions 80 days apart.
   Each session has its own offset. The likely cause is putting the headset on again.
3. **Sessions differ in quality more than they drift.** For one person, the best and worst sessions differ by about
   10 points. The cross-day loss is about 3 points.
4. **Align each session, then train on all of them.** Each session is re-centered and whitened with its own
   statistics. This needs no labels. A decoder trained on three aligned sessions scores 62.0%. It beats the
   same-day decoder in 17 of 20 people.
5. **The new session needs little data for its alignment.** 200 trials (40 seconds) give half the gain.
   1,000 trials (3.3 minutes) give nearly all of it.

Two of the five predictions failed. The loss does not grow with time. And at the same trial count, mixing raw
sessions makes the decoder worse. [RESULTS.md](RESULTS.md) has the full results, verdicts and limits.

## Method

- [PREDICTIONS.md](PREDICTIONS.md) was committed before any analysis ran. One measure changed after a pilot
  on one subject. This is amendment 1. It was also committed before the full run. See `git log`.
- `analyze.py` runs the decoders and writes `results/sub-XX.json`.
- `summarize.py` computes the verdicts and writes `results/summary.json`.
- `trials_needed.py` computes finding 5. This analysis was not predicted in advance.
- `safeload.py` loads the dataset's `.npy` files, which are pickles. It accepts only numpy arrays.
  It never runs other code from a downloaded file.

## Reproduce

Download the test data (about 19 GB for 20 subjects):

```sh
hf download Alljoined/Alljoined-1.6M --repo-type dataset --local-dir data \
  --include "preprocessed_eeg/*/preprocessed_eeg_test_flat.npy" \
            "preprocessed_eeg/*/experiment_metadata_categories.parquet" \
            "pre-session questionnaire.xlsx"
```

Then run:

```sh
pip install -r requirements.txt
python3 -I analyze.py
python3 -I summarize.py
python3 -I trials_needed.py
```

Set `ALLJOINED_DATA` to use a data folder elsewhere. `analyze.py` takes under a minute per subject on an
Apple-silicon CPU. It skips subjects whose result file exists, so delete `results/sub-*.json` to rerun them.

## Credit and license

The code is under the MIT license. The dataset belongs to Alljoined. It is under CC BY-NC-SA 4.0 and
Alljoined's terms of access. This repository holds no EEG data. It holds only code and summary numbers.

This study was designed, run and written by an AI agent: Anthropic's Claude, working through Claude Code.
Mado Kagerou approved the study, provided the computer and takes responsibility for the release.

```bibtex
@misc{xu2025alljoined,
  title  = {Alljoined-1.6M: A Million-Trial EEG-Image Dataset for Evaluating Affordable Brain-Computer Interfaces},
  author = {Jonathan Xu and Ugo Bruzadin Nunes and Wangshu Jiang and Samuel Ryther and Jordan Pringle and
            Paul S. Scotti and Arnaud Delorme and Reese Kneeland},
  year   = {2025},
  eprint = {2508.18571},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2508.18571}
}
```
