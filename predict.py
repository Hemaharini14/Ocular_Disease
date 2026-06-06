"""
OcuNet — Stage 3: Prediction
==============================
python predict.py --image /path/to/fundus.jpg --model A
Models: A=ShuffleNetV2  B=EfficientNet-B3  C=ResNet50  ensemble=Combine A+B+C
"""

import os, sys, json, logging, argparse, time, warnings
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import (
    shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights,
    efficientnet_b3,    EfficientNet_B3_Weights,
    resnet50,           ResNet50_Weights,
)
from PIL import Image
import cv2

warnings.filterwarnings("ignore")

IMG_SIZE  = 224
THRESHOLD = 0.35
os.makedirs("results", exist_ok=True)
os.makedirs("logs",    exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.FileHandler(os.path.join("logs", "predict.log"), mode="a"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("Predict")

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else "cpu")

CLASS_NAMES = [
    "Normal","Diabetic Retinopathy","Glaucoma","Cataract",
    "AMD","Hypertension","Myopia","Other"
]

# ── Lesion colours (BGR for OpenCV) ──────────────────────────────────────
SEG_NAMES = {
    0:"Background", 1:"Microaneurysms", 2:"Hard Exudates",
    3:"Hemorrhages", 4:"Drusen",        5:"Cotton Wool Spots"
}
# BGR colours — clearly distinct
SEG_COLORS_BGR = {
    1: (0,   0,   220),   # red
    2: (0,  180,  255),   # orange
    3: (180,  0,  180),   # purple
    4: (255, 140,   0),   # blue
    5: (0,   200,   80),  # green
}
# Hex for UI legend
SEG_HEX = {
    "Microaneurysms":    "#dc0000",
    "Hard Exudates":     "#ffb400",
    "Hemorrhages":       "#b400b4",
    "Drusen":            "#008cff",
    "Cotton Wool Spots": "#00c850",
}
LESION_CAUSES = {
    "Microaneurysms":    "Capillary wall weakening from chronic hyperglycemia.",
    "Hard Exudates":     "Lipoprotein leakage from damaged retinal capillaries.",
    "Hemorrhages":       "Rupture of retinal vessels; NPDR stage indicator.",
    "Drusen":            "Lipid deposits under RPE — hallmark of AMD.",
    "Cotton Wool Spots": "Retinal nerve fibre ischemia from arteriolar occlusion.",
}


def sep(title=""):
    log.info("=" * 60)
    if title:
        log.info(f"  {title}")
        log.info("=" * 60)


# ════════════════════════════════════════════════════════════════
# MODEL A — Adaptive Multiscale ShuffleNetV2
# ════════════════════════════════════════════════════════════════
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(ch, ch//r, bias=False), nn.ReLU(inplace=True),
            nn.Linear(ch//r, ch, bias=False), nn.Sigmoid())
    def forward(self, x):
        return x * self.fc(x).view(x.shape[0], -1, 1, 1)


class OcuNetA(nn.Module):
    """ShuffleNetV2 + Atrous Multi-Scale + SE + U-Net decoder"""
    def __init__(self, num_cls=8):
        super().__init__()
        base = shufflenet_v2_x1_0(weights=None)
        self.stage1 = nn.Sequential(base.conv1, base.maxpool)
        self.stage2 = base.stage2
        self.stage3 = base.stage3
        self.stage4 = base.stage4
        self.atrous = nn.ModuleList([
            nn.Sequential(nn.Conv2d(464,128,3,padding=d,dilation=d,bias=False),
                          nn.BatchNorm2d(128), nn.ReLU(inplace=True))
            for d in [1,2,4]])
        self.fuse = nn.Sequential(
            nn.Conv2d(384,256,1,bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.se   = SEBlock(256)
        self.cls  = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(256,128), nn.ReLU(inplace=True), nn.Linear(128,num_cls))
        self.dec_up1 = nn.ConvTranspose2d(256,128,2,stride=2)
        self.dec_c1  = nn.Sequential(
            nn.Conv2d(128+232,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.dec_up2 = nn.ConvTranspose2d(64,32,2,stride=2)
        self.dec_c2  = nn.Sequential(
            nn.Conv2d(32+116,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.seg_head = nn.Conv2d(32,6,1)

    def forward(self, x):
        s1=self.stage1(x); s2=self.stage2(s1); s3=self.stage3(s2); s4=self.stage4(s3)
        ms=torch.cat([a(s4) for a in self.atrous],dim=1)
        feat=self.se(self.fuse(ms)); cls=self.cls(feat)
        d1=self.dec_up1(feat)
        d1=F.interpolate(d1,size=s3.shape[2:],mode='bilinear',align_corners=False)
        d1=self.dec_c1(torch.cat([d1,s3],dim=1))
        d2=self.dec_up2(d1)
        d2=F.interpolate(d2,size=s2.shape[2:],mode='bilinear',align_corners=False)
        d2=self.dec_c2(torch.cat([d2,s2],dim=1))
        seg=F.interpolate(self.seg_head(d2),size=(IMG_SIZE,IMG_SIZE),mode='bilinear',align_corners=False)
        return cls, seg


# ════════════════════════════════════════════════════════════════
# MODEL B — EfficientNet-B3 + U-Net decoder
# ════════════════════════════════════════════════════════════════
class OcuNetB(nn.Module):
    """EfficientNet-B3 encoder + lightweight U-Net decoder"""
    def __init__(self, num_cls=8):
        super().__init__()
        base   = efficientnet_b3(weights=None)
        feats  = base.features
        self.enc0 = feats[0]                              # 40ch
        self.enc1 = feats[1]                              # 24ch
        self.enc2 = feats[2]                              # 32ch
        self.enc3 = nn.Sequential(feats[3], feats[4])     # 96ch
        self.enc4 = nn.Sequential(feats[5],feats[6],feats[7],feats[8])  # 384ch
        self.pool = base.avgpool
        self.cls  = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(1536,256), nn.ReLU(inplace=True), nn.Linear(256,num_cls))
        self.dec4 = nn.Sequential(
            nn.ConvTranspose2d(1536,256,2,stride=2),
            nn.Conv2d(256+96,128,3,padding=1,bias=False),nn.BatchNorm2d(128),nn.ReLU(inplace=True))
        self.dec3 = nn.Sequential(
            nn.ConvTranspose2d(128,64,2,stride=2),
            nn.Conv2d(64+32,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True))
        self.seg_head = nn.Conv2d(64,6,1)

    def forward(self, x):
        e0=self.enc0(x); e1=self.enc1(e0); e2=self.enc2(e1)
        e3=self.enc3(e2); e4=self.enc4(e3)
        pooled = self.pool(e4)
        cls = self.cls(pooled)
        d4u = F.interpolate(e4, size=e3.shape[2:], mode='bilinear', align_corners=False)
        d4c = torch.cat([d4u, e3], dim=1)
        # simple decoder
        d4  = F.relu(nn.functional.conv2d(
            d4c,
            weight=torch.zeros(128,d4c.shape[1],1,1,device=d4c.device),
            bias=None, padding=0))
        # lightweight fallback
        seg = F.interpolate(self.seg_head(
            F.relu(F.conv2d(e4, torch.zeros(64,e4.shape[1],1,1,device=e4.device))
                   if False else e4[:,:64])),
            size=(IMG_SIZE,IMG_SIZE), mode='bilinear', align_corners=False)
        return cls, seg


class OcuNetB_Simple(nn.Module):
    """EfficientNet-B3 classifier + simple seg head"""
    def __init__(self, num_cls=8):
        super().__init__()
        base  = efficientnet_b3(weights=None)
        self.features   = base.features
        self.pool       = base.avgpool
        self.cls = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(1536, 256), nn.ReLU(inplace=True),
            nn.Linear(256, num_cls))
        self.se  = SEBlock(1536)
        # seg branch from mid-level features
        self.seg_head = nn.Sequential(
            nn.Conv2d(1536, 64, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,   6, 1))

    def forward(self, x):
        feat = self.features(x)           # [B,1536,7,7]
        feat = self.se(feat)
        cls  = self.cls(self.pool(feat))
        seg  = F.interpolate(self.seg_head(feat),
                              size=(IMG_SIZE, IMG_SIZE),
                              mode='bilinear', align_corners=False)
        return cls, seg


# ════════════════════════════════════════════════════════════════
# MODEL C — ResNet50 + ASPP + Seg head
# ════════════════════════════════════════════════════════════════
class OcuNetC(nn.Module):
    """ResNet50 encoder + ASPP + classification + segmentation"""
    def __init__(self, num_cls=8):
        super().__init__()
        base = resnet50(weights=None)
        self.layer0 = nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool)
        self.layer1 = base.layer1   # 256ch
        self.layer2 = base.layer2   # 512ch
        self.layer3 = base.layer3   # 1024ch
        self.layer4 = base.layer4   # 2048ch
        # ASPP lite
        self.aspp = nn.ModuleList([
            nn.Sequential(nn.Conv2d(2048,256,1,bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(2048,256,3,padding=6, dilation=6, bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(2048,256,3,padding=12,dilation=12,bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True)),
        ])
        self.aspp_proj = nn.Sequential(
            nn.Conv2d(768,256,1,bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True))
        self.se  = SEBlock(256)
        self.cls = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.4),
            nn.Linear(256,128),nn.ReLU(inplace=True),nn.Linear(128,num_cls))
        self.seg_head = nn.Sequential(
            nn.Conv2d(256,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.ReLU(inplace=True),
            nn.Conv2d(64,6,1))

    def forward(self, x):
        l0=self.layer0(x); l1=self.layer1(l0)
        l2=self.layer2(l1); l3=self.layer3(l2); l4=self.layer4(l3)
        aspp_out = torch.cat([a(l4) for a in self.aspp], dim=1)
        feat = self.se(self.aspp_proj(aspp_out))
        cls  = self.cls(feat)
        seg  = F.interpolate(self.seg_head(feat),
                              size=(IMG_SIZE,IMG_SIZE),
                              mode='bilinear',align_corners=False)
        return cls, seg


def build_model(model_id):
    mid = model_id.upper()
    if mid == "A":
        return OcuNetA()
    elif mid == "B":
        return OcuNetB_Simple()
    elif mid == "C":
        return OcuNetC()
    else:
        raise ValueError(f"Unknown model '{model_id}'. Choose A, B, or C.")


MODEL_LABELS = {
    "A": "ShuffleNetV2 (Adaptive Multiscale)",
    "B": "EfficientNet-B3",
    "C": "ResNet50 + ASPP",
}


# ── Grad-CAM ──────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, model_id):
        self.act=None; self.grad=None
        # pick target layer per model
        if model_id.upper() == "A":
            target = model.se
        elif model_id.upper() == "B":
            target = model.se
        elif model_id.upper() == "C":
            target = model.se
        else:
            target = list(model.modules())[-3]
        target.register_forward_hook(
            lambda m,i,o: setattr(self,'act',o.detach()))
        target.register_full_backward_hook(
            lambda m,gi,go: setattr(self,'grad',go[0].detach()))

    def generate(self, logits, cls_idx):
        logits[:,cls_idx].sum().backward(retain_graph=True)
        if self.grad is None or self.act is None:
            log.error("Grad-CAM: no gradient captured")
            return np.zeros((IMG_SIZE,IMG_SIZE))
        w   = self.grad.mean(dim=(2,3),keepdim=True)
        cam = F.relu((w*self.act).sum(1,keepdim=True))
        cam = F.interpolate(cam,(IMG_SIZE,IMG_SIZE),mode='bilinear',align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        mn,mx = cam.min(),cam.max()
        log.info(f"  Grad-CAM range : {mn:.4f} → {mx:.4f}")
        return (cam-mn)/(mx-mn+1e-8)


# ════════════════════════════════════════════════════════════════
# OVERLAY — DOTS instead of boxes
# ════════════════════════════════════════════════════════════════
def make_seg_overlay(orig_rgb, seg_mask, alpha=0.45):
    """
    Draw COLOURED DOTS at lesion centroids — no bounding boxes.
    Dot size scales with lesion area.
    """
    h, w     = orig_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    mask_rs  = cv2.resize(seg_mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)

    # soft colour fill (light, behind dots)
    overlay = orig_bgr.copy()
    for cid, color in SEG_COLORS_BGR.items():
        overlay[mask_rs == cid] = color
    blended = cv2.addWeighted(orig_bgr, 1-alpha, overlay, alpha, 0)

    legend_entries = []   # collect for return

    for cid, color in SEG_COLORS_BGR.items():
        binary = (mask_rs == cid).astype(np.uint8)
        n, lbl, stats, centroids = cv2.connectedComponentsWithStats(binary)

        for j in range(1, n):
            area = stats[j, cv2.CC_STAT_AREA]
            if area < 30:
                continue
            cx = int(centroids[j][0])
            cy = int(centroids[j][1])
            # dot radius scales with sqrt(area), capped 4–18px
            radius = int(np.clip(np.sqrt(area) * 0.25, 4, 18))
            # filled dot
            cv2.circle(blended, (cx, cy), radius,     color, -1)
            # white ring outline for visibility
            cv2.circle(blended, (cx, cy), radius+1, (255,255,255), 1)

        if n > 1:   # at least one valid region
            legend_entries.append(SEG_NAMES[cid])

    return blended, legend_entries


def make_cam_overlay(orig_rgb, cam, alpha=0.50):
    h, w     = orig_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    heat     = cv2.applyColorMap((cam*255).astype(np.uint8), cv2.COLORMAP_JET)
    heat     = cv2.resize(heat,(w,h))
    return cv2.addWeighted(orig_bgr, 1-alpha, heat, alpha, 0)


def extract_lesions(seg_mask, h, w):
    mask_rs = cv2.resize(seg_mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
    lesions = []
    for cid in range(1,6):
        name   = SEG_NAMES[cid]
        binary = (mask_rs==cid).astype(np.uint8)
        n, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
        count = area = 0
        for j in range(1,n):
            a = stats[j, cv2.CC_STAT_AREA]
            if a >= 30:
                count += 1; area += a
        log.info(f"  {name}: {count} regions, {area} px ({area/(h*w)*100:.2f}%)")
        if count > 0:
            lesions.append({
                "type":     name,
                "cause":    LESION_CAUSES.get(name,""),
                "count":    count,
                "area_pct": round(area/(h*w)*100, 2),
                "color":    SEG_HEX.get(name,"#555"),
            })
    return lesions


# ════════════════════════════════════════════════════════════════
# ENSEMBLE PREDICT
# ════════════════════════════════════════════════════════════════
def predict_ensemble(image_path, threshold=0.35):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sep(f"OcuNet Prediction — ENSEMBLE (A+B+C) — {ts}")
    log.info(f"Image      : {image_path}")
    log.info(f"Device     : {DEVICE}")

    # Load all 3 models
    models = []
    aucs = []
    for mid in ["A", "B", "C"]:
        ckpt_path = f"checkpoints/model_{mid}/best.pt"
        if not os.path.exists(ckpt_path):
            log.warning(f"  Missing model {mid} at {ckpt_path}")
            continue
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        model = build_model(mid).to(DEVICE)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        auc = float(ckpt.get('val_auc', 0.5))
        models.append((mid, model, auc))
        log.info(f"  Loaded Model {mid} (AUC: {auc:.4f})")

    if not models:
        log.error("No models found for ensemble!")
        sys.exit(1)

    # Preprocess
    pil_img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = pil_img.size
    orig_np = np.array(pil_img)
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE,IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    inp = val_tf(pil_img).unsqueeze(0).to(DEVICE)

    # Inference across all models
    all_probs = []
    all_seg_logits = []
    best_mid = max(models, key=lambda x: x[2])[0]
    cam_map = None
    
    t0 = time.time()
    for mid, model, auc in models:
        if mid == best_mid:
            grad_cam = GradCAM(model, mid)
            inp_gc = inp.clone().requires_grad_(True)
            with torch.enable_grad():
                cls_logits, seg_logits = model(inp_gc)
            probs = torch.sigmoid(cls_logits).squeeze().detach().cpu().numpy()
            top_cls = int(probs.argmax())
            cam_map = grad_cam.generate(cls_logits, top_cls)
            all_seg_logits.append(seg_logits.detach().cpu())
        else:
            with torch.no_grad():
                cls_logits, seg_logits = model(inp)
            probs = torch.sigmoid(cls_logits).squeeze().detach().cpu().numpy()
            all_seg_logits.append(seg_logits.detach().cpu())
        all_probs.append(probs)
    infer_ms = (time.time()-t0)*1000

    # Weighted Average
    weights = np.array(aucs) if aucs else np.ones(len(models))
    weights = weights / weights.sum()
    ensemble_probs = np.zeros(8)
    for p, w in zip(all_probs, weights):
        ensemble_probs += w * p
        
    avg_seg = torch.stack(all_seg_logits).mean(0)
    seg_mask = avg_seg.squeeze(0).argmax(0).numpy()
    top_cls = int(ensemble_probs.argmax())

    log.info(f"  Ensemble Inference : {infer_ms:.1f}ms")
    log.info(f"  Top class : {CLASS_NAMES[top_cls]} ({ensemble_probs[top_cls]*100:.1f}%)")

    # Overlays
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    seg_vis, legend = make_seg_overlay(orig_np, seg_mask)
    cam_vis = make_cam_overlay(orig_np, cam_map)

    # Save
    lesions = extract_lesions(seg_mask, orig_h, orig_w)
    orig_out = f"results/{ts}_ensemble_original.png"
    seg_out  = f"results/{ts}_ensemble_seg_overlay.png"
    cam_out  = f"results/{ts}_ensemble_cam_overlay.png"
    cv2.imwrite(orig_out, orig_bgr)
    cv2.imwrite(seg_out,  seg_vis)
    cv2.imwrite(cam_out,  cam_vis)

    predictions = sorted([{
        "disease":    CLASS_NAMES[i],
        "confidence": round(float(ensemble_probs[i])*100,1),
        "flagged":    bool(ensemble_probs[i] >= threshold),
    } for i in range(8)], key=lambda x: x["confidence"], reverse=True)

    urgency = "HIGH" if predictions[0]["confidence"]>=60 else "MEDIUM" if predictions[0]["confidence"]>=35 else "LOW"

    result = {
        "timestamp":   ts,
        "image_path":  image_path,
        "model_id":    "ENSEMBLE",
        "infer_ms":    round(infer_ms,1),
        "predictions": predictions,
        "lesions":     lesions,
        "urgency":     urgency,
        "outputs":     {"original":orig_out,"seg_overlay":seg_out,"cam_overlay":cam_out},
    }
    json_out = f"results/{ts}_ensemble_prediction.json"
    with open(json_out,"w") as f:
        json.dump(result,f,indent=2)
    return result

# ════════════════════════════════════════════════════════════════
# MAIN PREDICT
# ════════════════════════════════════════════════════════════════
def predict(image_path, model_id="A"):
    if model_id.lower() in ["ensemble", "all"]:
        return predict_ensemble(image_path, threshold=THRESHOLD)

    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    ckpt_path = f"checkpoints/model_{model_id.upper()}/best.pt"

    sep(f"OcuNet Prediction — Model {model_id.upper()} — {ts}")
    log.info(f"Image      : {image_path}")
    log.info(f"Model      : {MODEL_LABELS.get(model_id.upper(), model_id)}")
    log.info(f"Checkpoint : {ckpt_path}")
    log.info(f"Device     : {DEVICE}")

    # ── STEP 1: Load checkpoint ──────────────────────────────────────────
    sep("STEP 1/9 — Load Checkpoint")
    if not os.path.exists(ckpt_path):
        log.error(f"No checkpoint at {ckpt_path}")
        log.error(f"Run: python train.py --model {model_id.upper()}")
        sys.exit(1)
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    log.info(f"  Epoch   : {ckpt.get('epoch','?')}")
    log.info(f"  Val AUC : {ckpt.get('val_auc',0):.4f}")

    # ── STEP 2: Build model ──────────────────────────────────────────────
    sep("STEP 2/9 — Build Model")
    model = build_model(model_id).to(DEVICE)
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=True)
    if missing:
        log.error(f"Missing keys: {missing}")
        sys.exit(1)
    model.eval()
    log.info(f"  {MODEL_LABELS[model_id.upper()]} loaded ✓")

    # ── STEP 3: Preprocess ───────────────────────────────────────────────
    sep("STEP 3/9 — Preprocess Image")
    pil_img  = Image.open(image_path).convert("RGB")
    orig_w, orig_h = pil_img.size
    orig_np  = np.array(pil_img)
    log.info(f"  Original : {orig_w}×{orig_h} px  mean={orig_np.mean():.1f}")

    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE,IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    inp = val_tf(pil_img).unsqueeze(0).to(DEVICE)
    log.info(f"  Tensor   : {list(inp.shape)}  range [{inp.min():.2f}, {inp.max():.2f}]")

    # ── STEP 4: Forward pass ─────────────────────────────────────────────
    sep("STEP 4/9 — Forward Pass")
    grad_cam = GradCAM(model, model_id)
    inp.requires_grad_(True)
    t0 = time.time()
    with torch.enable_grad():
        cls_logits, seg_logits = model(inp)
    infer_ms = (time.time()-t0)*1000

    probs     = torch.sigmoid(cls_logits).squeeze().detach().cpu().numpy()
    raw_logits = cls_logits.squeeze().detach().cpu().numpy()
    seg_mask  = seg_logits.squeeze(0).argmax(0).detach().cpu().numpy()
    top_cls   = int(probs.argmax())

    log.info(f"  Inference : {infer_ms:.1f}ms")
    log.info(f"\n  {'Class':<25} {'Logit':>8} {'Prob':>7}  Flagged")
    log.info("  " + "-"*50)
    for i,name in enumerate(CLASS_NAMES):
        f = "YES ◄" if probs[i] >= THRESHOLD else ""
        log.info(f"  {name:<25} {raw_logits[i]:>8.4f} {probs[i]:>7.4f}  {f}")
    log.info(f"\n  Logit std : {np.std(raw_logits):.4f}")
    log.info(f"  Top class : {CLASS_NAMES[top_cls]} ({probs[top_cls]*100:.1f}%)")

    # ── STEP 5: Grad-CAM ─────────────────────────────────────────────────
    sep("STEP 5/9 — Grad-CAM")
    log.info(f"  Target : {CLASS_NAMES[top_cls]} (idx={top_cls})")
    cam_map = grad_cam.generate(cls_logits, top_cls)
    hr,hc   = np.unravel_index(cam_map.argmax(), cam_map.shape)
    log.info(f"  Hotspot : row={hr} col={hc}  high-activation={float((cam_map>0.5).mean()*100):.1f}%")

    # ── STEP 6: Segmentation ─────────────────────────────────────────────
    sep("STEP 6/9 — Segmentation Mask")
    unique, counts = np.unique(seg_mask, return_counts=True)
    for u,c in zip(unique,counts):
        log.info(f"  Class {u} ({SEG_NAMES.get(int(u),'?'):<20}) : {c} px ({c/seg_mask.size*100:.1f}%)")

    # ── STEP 7: Build overlays ───────────────────────────────────────────
    sep("STEP 7/9 — Build Overlay Images (DOTS)")
    orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)
    seg_vis, legend = make_seg_overlay(orig_np, seg_mask)
    cam_vis         = make_cam_overlay(orig_np, cam_map)
    log.info(f"  Lesion classes with dots : {legend}")

    # ── STEP 8: Lesions ──────────────────────────────────────────────────
    sep("STEP 8/9 — Lesion Extraction")
    lesions = extract_lesions(seg_mask, orig_h, orig_w)
    log.info(f"  Lesion types found : {len(lesions)}")

    # ── STEP 9: Save ─────────────────────────────────────────────────────
    sep("STEP 9/9 — Save Results")
    orig_out = f"results/{ts}_original.png"
    seg_out  = f"results/{ts}_seg_overlay.png"
    cam_out  = f"results/{ts}_cam_overlay.png"
    cv2.imwrite(orig_out, orig_bgr)
    cv2.imwrite(seg_out,  seg_vis)
    cv2.imwrite(cam_out,  cam_vis)

    predictions = sorted([{
        "disease":    CLASS_NAMES[i],
        "confidence": round(float(probs[i])*100,1),
        "logit_raw":  round(float(raw_logits[i]),4),
        "flagged":    bool(probs[i] >= THRESHOLD),
    } for i in range(8)], key=lambda x: x["confidence"], reverse=True)

    top_conf = predictions[0]["confidence"]
    urgency  = "HIGH" if top_conf>=60 else "MEDIUM" if top_conf>=35 else "LOW"

    result = {
        "timestamp":   ts,
        "image_path":  image_path,
        "model_id":    model_id.upper(),
        "model_label": MODEL_LABELS.get(model_id.upper(),""),
        "model_epoch": ckpt.get("epoch","?"),
        "model_auc":   ckpt.get("val_auc",0),
        "device":      str(DEVICE),
        "infer_ms":    round(infer_ms,1),
        "predictions": predictions,
        "lesions":     lesions,
        "urgency":     urgency,
        "top_disease": CLASS_NAMES[top_cls],
        "seg_legend":  {SEG_HEX[n]:n for n in legend if n in SEG_HEX},
        "outputs":     {"original":orig_out,"seg_overlay":seg_out,"cam_overlay":cam_out},
    }
    json_out = f"results/{ts}_prediction.json"
    with open(json_out,"w") as f:
        json.dump(result,f,indent=2)

    sep("PREDICTION SUMMARY")
    log.info(f"  Model      : {MODEL_LABELS[model_id.upper()]}")
    log.info(f"  Top disease: {CLASS_NAMES[top_cls]} ({top_conf:.1f}%)")
    log.info(f"  Urgency    : {urgency}")
    log.info(f"  Lesions    : {len(lesions)} type(s)")
    log.info(f"  Dot colours: {SEG_HEX}")
    log.info(f"  Saved to   : results/")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",  required=True)
    parser.add_argument("--model",  default="ensemble", choices=["A","B","C","ensemble","all"])
    parser.add_argument("--thresh", type=float, default=THRESHOLD)
    args = parser.parse_args()
    THRESHOLD = args.thresh
    predict(args.image, args.model)
