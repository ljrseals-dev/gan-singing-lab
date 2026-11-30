Copyright © 2026 Lewis James Seals Jr.
Author: Lewis James Seals Jr.
GitHub: "ljrseals-dev" (https://github.com/ljrseals-dev)

All rights reserved.
Copyright and authorship notice: DO NOT REMOVE.

Aura-G-Adapter update bundle (2026-11-30)

NOT RUN against the real repo modules (jowiphon_noise, the_order_aura, la2a_py not loaded here).
match_loudness logic was tested against a stand-in limiter/LUFS only. Run the gates before merging.

Apply from the Aura-G-Adapter repo root:
  git apply patches/aura_g_combined.patch
Then run:
  python guitar_gates.py
  python guitar_gates_extra.py

What changed
  guitar_chain.py        match_loudness hardened: returns (signal, gain_reduction, info); warns or
                         raises LoudnessNotReached (strict=True) instead of silently returning the
                         last attempt; NaN/Inf and silence guards; 60 dB gain cap; best-attempt result.
                         guitar_chain() now also returns 'loudness' (the info dict).
  guitar_gates_extra.py  NEW. Extra gates: silence, -60 dBFS, clipped input, DC, level invariance,
                         hold-out melody, 44.1 kHz input, chord (KNOWN-LIMIT: monophonic), convergence,
                         short input, plus gates for the new match_loudness behavior.

Breaking change: match_loudness now returns 3 values. Callers that unpack exactly two must use [:2].
Guess to check: gate 6 reads note pitch via getattr(n, 'midi', ...); adjust if notes differ.
Not covered: real recordings, polyphony, bends/palm mutes, listening tests.
