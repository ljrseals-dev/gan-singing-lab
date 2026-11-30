Copyright © 2026 Lewis James Seals Jr.
Author: Lewis James Seals Jr.
GitHub: "ljrseals-dev" (https://github.com/ljrseals-dev)

All rights reserved.

This work, including its documentation, source code, research notes, experimental methods, and associated project materials, is authored by Lewis James Seals Jr.

Copyright and authorship notice: DO NOT REMOVE.

No portion of this notice may be removed, obscured, or altered when this work is copied, redistributed, incorporated into another repository, or modified. Retain this attribution in derivative project documentation.

---

## Model status (read first)

The current generator is a **minimal waveform GAN baseline, not yet a singing synthesis model**. It has no technique
conditioning, singer conditioning, lyrics conditioning, or pitch-guided synthesis.

What that means here:
- Metrics (pitch, glide, vibrato, timing) give a **technical floor**, not a verdict.
- **No cultural-fidelity or singing-quality claim** may be made from this model.
- The H4 F0-contour adversary and the `f0_control` / `conditioning` / `extra_loss` search axes are **blocked** until F0 conditioning exists.
- Still valid on the baseline: CQT discriminator, hinge + feature-matching losses, metrics, data ledger, panel plan.

Staged path: S0 baseline floor -> S1 + F0 conditioning -> S2 + technique tags -> S3 + singer conditioning.
Re-run the metrics at every stage.
