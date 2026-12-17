"""
ShweGrainNet v2.0: Hybrid CNN / Vision Transformer + 22-Dim Morpho-Optical Architecture
Supports both:
  - backbone_arch = "convnext_small" (Local micro-texture & dorsal striation inductive bias)
  - backbone_arch = "swin_small"     (Hierarchical shifted-window self-attention for global curvature & translucency)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Dict
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


ARCH_TIMM_NAMES = {
    "convnext_small": "convnext_small.fb_in22k_ft_in1k",
    "swin_small": "swin_small_patch4_window7_224",
}


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.08):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]
        if batch_size <= 2:
            return torch.tensor(0.0, device=device)

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        sim = torch.div(torch.matmul(features, features.T), self.temperature)
        logits_max, _ = torch.max(sim, dim=1, keepdim=True)
        logits = sim - logits_max.detach()

        logits_mask = torch.ones_like(mask) - torch.eye(batch_size, device=device)
        mask = mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-6)

        pos_per_row = mask.sum(1)
        valid = pos_per_row > 0
        if not torch.any(valid):
            return torch.tensor(0.0, device=device)

        mean_log_prob_pos = (mask[valid] * log_prob[valid]).sum(1) / pos_per_row[valid]
        return -mean_log_prob_pos.mean()


class ShweGrainNet(nn.Module):
    def __init__(
        self,
        num_varieties: int = 7,
        morph_dim: int = 22,
        backbone_arch: str = "convnext_small",
        pretrained_backbone_path: Optional[Path | str] = None,
        modality_dropout_p: float = 0.20,
    ):
        super().__init__()
        self.num_varieties = num_varieties
        self.backbone_arch = backbone_arch
        self.modality_dropout_p = modality_dropout_p

        timm_name = ARCH_TIMM_NAMES.get(backbone_arch, backbone_arch)
        self.backbone = timm.create_model(timm_name, pretrained=False, num_classes=0)
        if pretrained_backbone_path is not None and Path(pretrained_backbone_path).exists():
            state = torch.load(pretrained_backbone_path, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state, strict=True)

        self.vis_dim = self.backbone.num_features  # 768

        self.morph_net = nn.Sequential(
            nn.Linear(morph_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(96, 96),
            nn.LayerNorm(96),
            nn.GELU(),
        )

        fused_dim = self.vis_dim + 96  # 864

        self.variety_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.25),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_varieties),
        )
        self.broken_head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Dropout(0.20),
            nn.Linear(fused_dim, 1),
        )
        self.proj_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

    def forward(
        self,
        img: torch.Tensor,
        morph: torch.Tensor,
        return_spatial: bool = False,
    ) -> Dict[str, torch.Tensor]:
        raw_spatial = self.backbone.forward_features(img)
        vis_feat = self.backbone.forward_head(raw_spatial, pre_logits=True)  # [B, 768]

        # Standardize spatial map to NCHW [B, C, H, W] for Grad-CAM across both ConvNeXt & Swin
        if raw_spatial.ndim == 4 and raw_spatial.shape[1] != self.vis_dim and raw_spatial.shape[-1] == self.vis_dim:
            spatial_nchw = raw_spatial.permute(0, 3, 1, 2)
        else:
            spatial_nchw = raw_spatial

        if return_spatial and spatial_nchw.requires_grad:
            spatial_nchw.retain_grad()

        m_in = morph
        if self.training:
            m_in = m_in + 0.03 * torch.randn_like(m_in)
            keep_mask = (torch.rand((m_in.shape[0], 1), device=m_in.device) >= self.modality_dropout_p).float()
            m_feat = self.morph_net(m_in) * keep_mask
        else:
            m_feat = self.morph_net(m_in)

        fused = torch.cat([vis_feat, m_feat], dim=1)
        var_logits = self.variety_head(fused)
        brk_logit = self.broken_head(fused).squeeze(-1)
        proj = F.normalize(self.proj_head(fused), dim=1)

        out = {
            "variety_logits": var_logits,
            "broken_logit": brk_logit,
            "proj": proj,
        }
        if return_spatial:
            out["spatial"] = spatial_nchw
        return out


@torch.enable_grad()
def compute_gradcam_overlay(
    model: ShweGrainNet,
    img_tensor: torch.Tensor,
    morph_tensor: torch.Tensor,
    patch_bgr: np.ndarray,
    target_class: Optional[int] = None,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    x = img_tensor.clone().detach().requires_grad_(True)
    m = morph_tensor.clone().detach()

    model.zero_grad(set_to_none=True)
    out = model(x, m, return_spatial=True)
    logits = out["variety_logits"]
    if target_class is None:
        target_class = int(logits.argmax(dim=1).item())

    score = logits[0, target_class]
    score.backward()

    fmap = out["spatial"]
    grads = fmap.grad
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(patch_bgr.shape[0], patch_bgr.shape[1]), mode="bicubic", align_corners=False)
    cam_np = cam[0, 0].detach().cpu().numpy()
    cam_np = np.maximum(cam_np, 0.0)
    cam_np = cam_np / (cam_np.max() + 1e-6)

    fg_mask = (cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY) > 14).astype(np.float32)
    # Exclude center 2px divider line
    mid = patch_bgr.shape[1] // 2
    fg_mask[:, mid - 1 : mid + 1] = 0.0
    fg_mask = cv2.GaussianBlur(fg_mask, (5, 5), 0)
    cam_masked = np.clip(cam_np * fg_mask, 0.0, 1.0)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam_masked), cv2.COLORMAP_TURBO)
    alpha = (0.50 * fg_mask)[..., None]
    blended = np.uint8(np.clip(patch_bgr.astype(np.float32) * (1.0 - alpha) + heatmap.astype(np.float32) * alpha, 0, 255))

    if was_training:
        model.train()
    return blended
