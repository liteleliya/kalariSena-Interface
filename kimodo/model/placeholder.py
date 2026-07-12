"""Placeholder model for UI testing without real weights.

Set PLACEHOLDER_MODE=1 to activate. The UI loads fully; clicking Generate
produces a static T-pose (all joints fixed) so every button, constraint, and
export feature can be exercised before real weights are available.

Replace PLACEHOLDER_MODEL_SKELETON with your actual skeleton name once your
weights are ready ("somaskel77" for SOMA, "g1skel34" for G1).
"""

import torch
import torch.nn as nn


class _MockTextEncoder(nn.Module):
    """Returns a zero embedding tensor for any list of prompts."""

    def __call__(self, texts, lengths=None, **kwargs):
        B = len(texts)
        # LLM2Vec produces 4096-dim embeddings; pad to safe max length.
        T_text = 77
        feat = torch.zeros(B, T_text, 4096)
        mask = torch.zeros(B, T_text, dtype=torch.bool)
        return feat, mask


class PlaceholderModel(nn.Module):
    """Thin stand-in for the real Kimodo model.

    Attributes mirror the ones that app.py / generation.py rely on:
      - motion_rep.skeleton
      - motion_rep.fps
      - text_encoder
    """

    def __init__(self, skeleton, fps: float = 30.0):
        super().__init__()
        self.fps = fps
        self.text_encoder = _MockTextEncoder()

        # Wrap skeleton in a minimal motion_rep-like object so existing
        # app.py code (motion_rep.skeleton, motion_rep.fps) works unchanged.
        self.motion_rep = _MockMotionRep(skeleton, fps)
        self.skeleton = skeleton
        # output_skeleton attribute expected by some paths in app.py
        self.output_skeleton = skeleton

    def __call__(
        self,
        prompts,
        num_frames,
        diffusion_steps=None,
        *,
        num_samples=1,
        multi_prompt=False,
        constraint_lst=None,
        cfg_weight=None,
        cfg_type=None,
        **kwargs,
    ):
        """Return a standing T-pose for every requested sample and frame."""
        T = sum(num_frames) if isinstance(num_frames, (list, tuple)) else int(num_frames)
        J = self.skeleton.nbjoints

        # neutral_joints: [J, 3] from the bundled skeleton asset
        neutral = self.skeleton.neutral_joints  # [J, 3]

        # tile across time and batch
        posed_joints = neutral.unsqueeze(0).unsqueeze(0).expand(num_samples, T, J, 3).clone()

        # identity rotation matrices [B, T, J, 3, 3]
        eye = torch.eye(3, device=neutral.device)
        global_rot_mats = eye.unsqueeze(0).unsqueeze(0).unsqueeze(0).expand(num_samples, T, J, 3, 3).clone()

        # zero foot contacts [B, T, 4]
        foot_contacts = torch.zeros(num_samples, T, 4, device=neutral.device)

        return {
            "posed_joints": posed_joints,
            "global_rot_mats": global_rot_mats,
            "foot_contacts": foot_contacts,
        }

    def to(self, device):
        super().to(device)
        self.skeleton = self.skeleton.to(device)
        self.motion_rep.skeleton = self.skeleton
        return self

    def eval(self):
        return self

    def train(self, mode=True):
        return self


class _MockMotionRep:
    def __init__(self, skeleton, fps):
        self.skeleton = skeleton
        self.fps = fps
