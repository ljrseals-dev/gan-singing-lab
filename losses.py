"""GAN losses + H4 F0-contour adversary scaffold. UNTESTED (needs torch)."""
import torch, torch.nn as nn, torch.nn.functional as F

def d_hinge(real_logits, fake_logits):
    return sum(F.relu(1 - r).mean() + F.relu(1 + f).mean() for r, f in zip(real_logits, fake_logits))

def g_hinge(fake_logits):
    return sum((-f).mean() for f in fake_logits)

def feature_matching(real_feats, fake_feats):
    loss = 0.0
    for rb, fb in zip(real_feats, fake_feats):
        for r, f in zip(rb, fb):
            loss = loss + F.l1_loss(f, r.detach())
    return loss

class F0ContourDiscriminator(nn.Module):
    """H4: judges the cents contour only, to penalise over-smoothed pitch.
    Input: (B, T) cents relative to utterance median, unvoiced frames zeroed,
    plus (B, T) voiced mask. Extract F0 with a differentiable or detached tracker."""
    def __init__(self, ch=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, ch, 7, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, ch, 7, stride=2, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, ch, 7, stride=2, padding=3), nn.LeakyReLU(0.1),
            nn.Conv1d(ch, 1, 3, padding=1))
    def forward(self, cents, voiced):
        return [self.net(torch.stack([cents / 100.0, voiced.float()], 1))]
