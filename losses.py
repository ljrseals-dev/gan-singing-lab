"""GAN losses and an experimental differentiable F0-contour helper.

The F0 helper expects posteriors from a frozen pitch estimator. It is not wired into
baseline.py training and is not evidence of singing synthesis quality.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Approximate CREPE 360-bin pitch centers in cents.
_CREPE_CENTS = torch.linspace(0, 7180, 360) + 1997.3794084376191


def d_hinge(real_logits, fake_logits):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean()
               for r, f in zip(real_logits, fake_logits))


def g_hinge(fake_logits):
    return sum((-f).mean() for f in fake_logits)


def feature_matching(real_feats, fake_feats):
    loss = 0.0
    for rb, fb in zip(real_feats, fake_feats):
        for r, f in zip(rb, fb):
            loss = loss + F.l1_loss(f, r.detach())
    return loss


def soft_f0_contour(probs, voiced_thresh=0.5, voiced_slope=20.0):
    """Return relative cents and soft voicing from (B,T,360) pitch posteriors.

    Posteriors are normalized directly; they are not re-softmaxed. The relative
    reference is a voicing-weighted mean (not a true median). This helper
    requires a frozen pitch estimator with differentiable input gradients.
    """
    if probs.ndim != 3 or probs.shape[-1] != 360:
        raise ValueError("probs must have shape (batch, frames, 360)")
    if not torch.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("probs must be finite and non-negative")
    totals = probs.sum(dim=-1, keepdim=True)
    if (totals <= 0).any():
        raise ValueError("each frame must have non-zero posterior mass")
    normalized = probs / totals
    cents_bins = _CREPE_CENTS.to(device=probs.device, dtype=probs.dtype)
    cents_abs = (normalized * cents_bins).sum(dim=-1)
    confidence = normalized.max(dim=-1).values
    voiced = torch.sigmoid((confidence - voiced_thresh) * voiced_slope)
    reference = (cents_abs * voiced).sum(dim=-1, keepdim=True) / (voiced.sum(dim=-1, keepdim=True) + 1e-6)
    return (cents_abs - reference) * voiced, voiced


def resample_for_f0(wav, sr_in, sr_out=16000):
    """Optional differentiable resampling; requires torchaudio when called."""
    try:
        import torchaudio
    except ImportError as exc:
        raise RuntimeError("torchaudio is required for F0 resampling") from exc
    return torchaudio.functional.resample(wav, sr_in, sr_out)


class F0ContourDiscriminator(nn.Module):
    """Experimental contour discriminator. Input cents/voicing have shape (B,T)."""
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, ch, 7, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, ch, 7, stride=2, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, ch, 7, stride=2, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, 1, 3, padding=1),
        )

    def forward(self, cents, voiced):
        if cents.ndim != 2 or voiced.shape != cents.shape:
            raise ValueError("cents and voiced must both have shape (batch, frames)")
        return [self.net(torch.stack([cents / 100.0, voiced.to(cents.dtype)], 1))]
