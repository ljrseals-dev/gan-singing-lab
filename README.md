Copyright © 2026 Lewis James Seals Jr.
Author: Lewis James Seals Jr.
GitHub: "ljrseals-dev" (https://github.com/ljrseals-dev)

All rights reserved.

This work, including its documentation, source code, research notes, experimental methods, and associated project materials, is authored by Lewis James Seals Jr.

Copyright and authorship notice: DO NOT REMOVE.

No portion of this notice may be removed, obscured, or altered when this work is copied, redistributed, incorporated into another repository, or modified. Retain this attribution in derivative project documentation.

# gan-singing-lab

Research scaffold for evaluating GAN singing models on Black American vocal traditions
(gospel, blues, soul, R&B, jazz, melodic hip-hop). Technique-tagged, never race-tagged.

## Components

| File | Status |
|---|---|
| `search_space.py` | Search planner; prunes invalid combos. Cost/combo is a placeholder, not measured. |
| `metrics.py` | Technical pitch/glide/onset metrics with optional librosa and a coarse NumPy fallback. Thresholds are uncalibrated. |
| `cqt_discriminator.py`, `losses.py` | Experimental modules; not runtime-verified. |
| `baseline.py` | Minimal experimental waveform GAN trainer for fixed-length mono WAV segments. It is not a singing-specific model and makes no quality claims. |
| `data_ledger.csv` | Provenance/licensing ledger template. |

## Setup

Python 3.10+ recommended.

```bash
python -m pip install -r requirements.txt
python tests/test_all.py
```

## Baseline training

Use only licensed and consented recordings. The trainer expects WAV files under a directory
(recursively searched), averages channels to mono, resamples mismatched sample rates with
librosa, and randomly crops or zero-pads to a fixed segment.

```bash
python baseline.py --data ./licensed_wavs --output ./checkpoints --sr 16000 --seconds 1 --epochs 10 --batch-size 8
```

Checkpoints are written every epoch by default. This baseline is an experimental waveform
GAN; it does not condition on singer identity, technique, lyrics, pitch contours, or
musical context. Training is not evidence of useful singing synthesis.

## Evaluation limitations

- The metric thresholds are placeholders and need calibration against real held-out data.
- NumPy pitch tracking is coarse; octave errors are possible. Prefer librosa pYIN for evaluation.
- Glide comparison now excludes non-adjacent voiced frames rather than connecting across unvoiced gaps.
- Onset matching is one-to-one and penalizes unmatched events, but remains a simple heuristic.
- Cultural fidelity requires a compensated practitioner listening panel. Automated scores must not stand in for it.
- No dataset has been ingested or training run verified by this repository update.

## Data policy

Maintain per-recording source, license, consent documentation, compensation, credit line, and
quality tier. Do not ingest unlicensed or non-consented audio.
