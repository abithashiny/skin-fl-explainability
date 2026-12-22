"""MODULES 6 and 7: ResNet-18 classifier (optionally with a site embedding)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision


class SkinNet(nn.Module):
    """ResNet-18 backbone + linear head, 2 logits (0 = benign, 1 = malignant).

    n_sites > 0 turns it into the SITE-CONDITIONED model (Module 7): a learned embedding of the site index is
    concatenated to the image features before the head. Parameter names are stable because FedPer / FedBN select
    parameters by name: `head.*` = personal head, BatchNorm layers = personal norm."""

    def __init__(self, pretrained: bool = True, num_classes: int = 2, n_sites: int = 0, site_dim: int = 8, backbone: str = "resnet18"):
        super().__init__()
        self.backbone_name = backbone
        self.n_sites, self.site_dim = n_sites, site_dim
        self.site_emb = nn.Embedding(n_sites, site_dim) if n_sites > 0 else None
        if backbone == "convnext_tiny":
            weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.convnext_tiny(weights=weights)
            self._cn_features = m.features
            self._cn_pool = nn.Sequential(m.avgpool, m.classifier[0], nn.Flatten(1))
            feat_dim = 768
        else:
            weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
            r = torchvision.models.resnet18(weights=weights)
            self.conv1, self.bn1, self.relu, self.maxpool = r.conv1, r.bn1, r.relu, r.maxpool
            self.layer1, self.layer2, self.layer3, self.layer4 = r.layer1, r.layer2, r.layer3, r.layer4
            self.avgpool = nn.AdaptiveAvgPool2d(1)
            feat_dim = 512
        self.head = nn.Linear(feat_dim + (site_dim if n_sites > 0 else 0), num_classes)

    @property
    def target_layer(self) -> nn.Module:
        """Last convolutional block: the layer Grad-CAM looks at."""
        return self._cn_features[-1] if self.backbone_name == "convnext_tiny" else self.layer4[-1]

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "convnext_tiny":
            return self._cn_pool(self._cn_features(x))
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return torch.flatten(self.avgpool(x), 1)

    def forward_cam(self, x: torch.Tensor, site_idx: torch.Tensor = None):
        """(logits, cam). cam (B,h,w) is the un-normalized, un-rectified malignant-class Grad-CAM."""
        if self.backbone_name == "convnext_tiny":
            A = self._cn_features(x)
            f = self._cn_pool(A)
        else:
            A = self.layer4(self.layer3(self.layer2(self.layer1(self.maxpool(self.relu(self.bn1(self.conv1(x))))))))
            f = torch.flatten(self.avgpool(A), 1)
        if self.site_emb is not None:
            if site_idx is None:
                raise ValueError("this model is site-conditioned: pass site_idx")
            f = torch.cat([f, self.site_emb(site_idx.to(f.device))], dim=1)
        return self.head(f), torch.einsum("c,bchw->bhw", self.head.weight[1, :A.shape[1]], A)

    def forward(self, x: torch.Tensor, site_idx: torch.Tensor = None) -> torch.Tensor:
        f = self.features(x)
        if self.site_emb is not None:
            if site_idx is None:
                raise ValueError("this model is site-conditioned: pass site_idx")
            f = torch.cat([f, self.site_emb(site_idx.to(f.device))], dim=1)
        return self.head(f)


def build_model(cfg, n_sites: int = 0) -> SkinNet:
    m = cfg.get("model", {})
    return SkinNet(pretrained=bool(m.get("pretrained", True)), n_sites=n_sites, site_dim=int(m.get("site_dim", 8)), backbone=str(m.get("backbone", "resnet18")))
