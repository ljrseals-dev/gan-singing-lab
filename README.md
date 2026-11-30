# gan-singing-lab

Scaffold for evaluating GAN singing models on Black American vocal traditions
(gospel, blues, soul, R&B, jazz, melodic hip-hop). Technique-tagged, never race-tagged.

| File | Status |
|---|---|
| `search_space.py` | Built + tested. Prunes invalid combos, costs the plan, enforces ceiling. Cost-per-combo is a placeholder: measure it. |
| `metrics.py` | Built + tested on synthetic glides (numpy fallback). Use librosa pYIN for real audio. Score thresholds are placeholders: calibrate with the panel. |
| `cqt_discriminator.py`, `losses.py` | Written, NOT run (no torch in build sandbox). Check shapes first. |
| `data_ledger.csv` | Empty licensing/credit ledger header. |

Run tests: `python tests/test_all.py`

Not done: Brute Genius was not connected, so no search was run. Phase 1 (repos
`methods`, `books`) not ingested. Cultural fidelity needs a practitioner listening panel.
Use only licensed/consented audio.
