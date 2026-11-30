# update/1 — H4 F0-contour and evaluation bundle

This folder's bundle is a proposal, not a verified patch. This integration keeps
the experiment separate from the minimal waveform GAN baseline.

## Implemented on this branch

- `losses.py`: differentiable soft F0 contour extraction from 360-bin pitch
  posteriors, soft voicing, and an experimental contour discriminator.
- `baseline.py`: finite-audio guard, minimum segment-length validation, and
  `drop_last=False` so datasets smaller than a batch still produce a training batch.
  Argument validation also rejects invalid checkpoint cadence and latent dimension.
- `tests/test_update1_smoke.py`: smoke tests for output shapes, small-dataset
  batch handling, and gradient propagation through the posterior helper.

## Deliberately not integrated

- `baseline.py` remains an **unconditional waveform GAN**. The F0 contour helper
  is not called by its training loop.
- No frozen CREPE/torchcrepe pitch-posterior model is loaded or connected.
- No H4 contour adversarial loss is included in the generator update.
- The patch's proposed `metrics.py` contour/vibrato additions were not applied:
  they collapse voiced frames across gaps, which can bridge unvoiced regions and
  create misleading contour comparisons. Existing metric behavior is preserved.
- `search_space.py` host restrictions remain assumptions and were not applied
  without validating actual generator implementations.
- London Fog JSON/Markdown files are hypothesis and measurement templates; they
  do not authorize model-weight edits.

## Run gates

Run the repository test script and the new smoke tests under CI or a local Python
environment with PyTorch and SoundFile installed. This integration is **written,
not run** here. The CI result is the next evidence gate. No audio data was
ingested and no model was trained.
