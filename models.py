"""
OcuNet — Model Definitions (Single source of truth)
Imported by train.py, predict.py, app.py.

  Model A : OcuNetA  ShuffleNetV2 + Atrous (1x/2x/4x) + SE + U-Net decoder
  Model B : OcuNetB  EfficientNet-B3 + SE + seg projection head
  Model C : OcuNetC  ResNet50 + ASPP (dilation 6/12) + SE + seg head
"""

import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import (
    shufflenet_v2_x1_0,
    ShuffleNet_V2_X1_0_Weights,
    efficientnet_b3,
    EfficientNet_B3_Weights,
    resnet50,
    ResNet50_Weights,
)

IMG_SIZE = 224
NUM_CLS = 8
CLASS_NAMES = [
    "Normal",
    "Diabetic Retinopathy",
    "Glaucoma",
    "Cataract",
    "AMD",
    "Hypertension",
    "Myopia",
    "Other",
]
MODEL_LABELS = {
    "A": "ShuffleNetV2 · Adaptive Multiscale",
    "B": "EfficientNet-B3",
    "C": "ResNet50 + ASPP",
}


class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 8), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(ch // r, 8), ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.shape[0], -1, 1, 1)


# ── MODEL A ────────────────────────────────────────────────────────────────
class OcuNetA(nn.Module):
    def __init__(self, num_cls=NUM_CLS, pretrained=True):
        super().__init__()
        w = ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        base = shufflenet_v2_x1_0(weights=w)
        self.stage1 = nn.Sequential(base.conv1, base.maxpool)
        self.stage2 = base.stage2
        self.stage3 = base.stage3
        self.stage4 = base.stage4
        self.atrous = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(464, 128, 3, padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                )
                for d in [1, 2, 4]
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(384, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(256)
        self.cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_cls),
        )
        self.dec_up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec_c1 = nn.Sequential(
            nn.Conv2d(128 + 232, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.dec_up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec_c2 = nn.Sequential(
            nn.Conv2d(32 + 116, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.seg_head = nn.Conv2d(32, 6, 1)

    def forward(self, x):
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        ms = torch.cat([a(s4) for a in self.atrous], dim=1)
        feat = self.se(self.fuse(ms))
        cls = self.cls(feat)
        d1 = self.dec_up1(feat)
        d1 = F.interpolate(d1, size=s3.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec_c1(torch.cat([d1, s3], dim=1))
        d2 = self.dec_up2(d1)
        d2 = F.interpolate(d2, size=s2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec_c2(torch.cat([d2, s2], dim=1))
        seg = F.interpolate(
            self.seg_head(d2),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        return cls, seg


# ── MODEL B ────────────────────────────────────────────────────────────────
class OcuNetB(nn.Module):
    def __init__(self, num_cls=NUM_CLS, pretrained=True):
        super().__init__()
        w = EfficientNet_B3_Weights.DEFAULT if pretrained else None
        base = efficientnet_b3(weights=w)
        self.features = base.features
        self.pool = base.avgpool
        self.se = SEBlock(1536)
        self.cls = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(1536, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_cls),
        )
        self.seg_head = nn.Sequential(
            nn.Conv2d(1536, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 6, 1),
        )

    def forward(self, x):
        feat = self.se(self.features(x))
        cls = self.cls(self.pool(feat))
        seg = F.interpolate(
            self.seg_head(feat),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        return cls, seg


# ── MODEL C ────────────────────────────────────────────────────────────────
class OcuNetC(nn.Module):
    def __init__(self, num_cls=NUM_CLS, pretrained=True):
        super().__init__()
        w = ResNet50_Weights.DEFAULT if pretrained else None
        base = resnet50(weights=w)
        self.layer0 = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.aspp = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(2048, 256, 1, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(2048, 256, 3, padding=6, dilation=6, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(2048, 256, 3, padding=12, dilation=12, bias=False),
                    nn.BatchNorm2d(256),
                    nn.ReLU(inplace=True),
                ),
            ]
        )
        self.aspp_proj = nn.Sequential(
            nn.Conv2d(768, 256, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(256)
        self.cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_cls),
        )
        self.seg_head = nn.Sequential(
            nn.Conv2d(256, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 6, 1),
        )

    def forward(self, x):
        l0 = self.layer0(x)
        l1 = self.layer1(l0)
        l2 = self.layer2(l1)
        l3 = self.layer3(l2)
        l4 = self.layer4(l3)
        feat = self.se(self.aspp_proj(torch.cat([a(l4) for a in self.aspp], dim=1)))
        cls = self.cls(feat)
        seg = F.interpolate(
            self.seg_head(feat),
            size=(IMG_SIZE, IMG_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        return cls, seg


# ── Factory ────────────────────────────────────────────────────────────────
def build_model(model_id, pretrained=True):
    mid = str(model_id).upper()
    if mid == "A":
        return OcuNetA(pretrained=pretrained)
    if mid == "B":
        return OcuNetB(pretrained=pretrained)
    if mid == "C":
        return OcuNetC(pretrained=pretrained)
    raise ValueError(f"Unknown model '{model_id}'. Use A, B, or C.")
