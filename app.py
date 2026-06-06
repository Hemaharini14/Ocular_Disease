"""
OcuNet Flask Web App — Ensemble Mode
  All 3 models (A+B+C) run on every image.
  Final prediction = weighted average of all available models.
  python app.py  →  http://localhost:5000
"""

import os, sys, base64, traceback, warnings
import numpy as np, cv2, torch
import torch.nn as nn, torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify, render_template

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import build_model, CLASS_NAMES, MODEL_LABELS, IMG_SIZE

CKPT_BASE = os.path.join(SCRIPT_DIR, "checkpoints")
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
print(f"[OcuNet] Device     : {DEVICE}")
print(f"[OcuNet] Script dir : {SCRIPT_DIR}")

app = Flask(__name__, template_folder=os.path.join(SCRIPT_DIR, "templates"))
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

# ── Constants ─────────────────────────────────────────────────────────────
SEG_NAMES = {
    0: "Background",
    1: "Microaneurysms",
    2: "Hard Exudates",
    3: "Hemorrhages",
    4: "Drusen",
    5: "Cotton Wool Spots",
}
SEG_BGR = {
    1: (0, 0, 220),
    2: (0, 180, 255),
    3: (180, 0, 180),
    4: (255, 140, 0),
    5: (0, 200, 80),
}
SEG_HEX = {
    "Microaneurysms": "#dc0000",
    "Hard Exudates": "#ffb400",
    "Hemorrhages": "#b400b4",
    "Drusen": "#008cff",
    "Cotton Wool Spots": "#00c850",
}
LESION_CAUSES = {
    "Microaneurysms": "Capillary wall weakening from chronic hyperglycemia.",
    "Hard Exudates": "Lipoprotein leakage from damaged retinal capillaries.",
    "Hemorrhages": "Rupture of retinal vessels — NPDR stage indicator.",
    "Drusen": "Lipid deposits under RPE — hallmark of AMD.",
    "Cotton Wool Spots": "Retinal nerve fibre ischaemia from arteriolar occlusion.",
}
NEXT_STEPS = {
    "Diabetic Retinopathy": "Refer to retinal specialist within 2 weeks. FFA and HbA1c review.",
    "AMD": "Macular evaluation with OCT. Anti-VEGF if wet AMD suspected.",
    "Glaucoma": "Visual field test and IOP monitoring. Optic nerve assessment.",
    "Cataract": "Slit-lamp grading. Surgical consultation if vision affected.",
    "Hypertension": "Blood pressure optimisation with physician.",
    "Myopia": "Cycloplegic refraction and fundus review for myopic degeneration.",
    "Other": "Comprehensive eye examination by licensed ophthalmologist.",
}

# ── Model cache ───────────────────────────────────────────────────────────
_MODELS = {}  # mid → (model, val_auc)


def load_all_models():
    """Load all trained models at startup. Cache them."""
    loaded = []
    for mid in ["A", "B", "C"]:
        ckpt_path = os.path.join(CKPT_BASE, f"model_{mid}", "best.pt")
        model = build_model(mid, pretrained=False).to(DEVICE)
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            model.load_state_dict(ckpt["model_state"])
            auc = float(ckpt.get("val_auc", 0.5))
            ep = ckpt.get("epoch", "?")
            model.eval()
            _MODELS[mid] = {"model": model, "auc": auc, "epoch": ep, "trained": True}
            print(
                f"[OcuNet] ✓ Model {mid} ({MODEL_LABELS[mid]}) — epoch={ep}  val_AUC={auc:.4f}"
            )
            loaded.append(mid)
        else:
            model.eval()
            _MODELS[mid] = {"model": model, "auc": 0.5, "epoch": None, "trained": False}
            print(
                f"[OcuNet] ⚠  Model {mid} — no checkpoint found, excluded from ensemble"
            )

    if not loaded:
        print("[OcuNet] ✗ No trained models found! Run python train.py first.")
    else:
        print(f"[OcuNet] Ensemble ready: {loaded} — weighted by val_AUC")
    return loaded


# ── Grad-CAM (runs on best model only) ───────────────────────────────────
class GradCAM:
    def __init__(self, model):
        self.act = self.grad = None
        model.se.register_forward_hook(lambda m, i, o: setattr(self, "act", o.detach()))
        model.se.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "grad", go[0].detach())
        )

    def generate(self, logits, cls_idx):
        logits[:, cls_idx].sum().backward(retain_graph=True)
        if self.grad is None:
            return np.zeros((IMG_SIZE, IMG_SIZE))
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(1, keepdim=True))
        cam = F.interpolate(
            cam, (IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        mn, mx = cam.min(), cam.max()
        return (cam - mn) / (mx - mn + 1e-8)


# ── Fundus circle detection ───────────────────────────────────────────────
def detect_fundus_circle(bgr):
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (9, 9), 2)
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) // 2,
        param1=100,
        param2=40,
        minRadius=int(min(h, w) * 0.25),
        maxRadius=int(min(h, w) * 0.55),
    )
    if circles is not None:
        c = np.round(circles[0][0]).astype(int)
        return int(c[0]), int(c[1]), int(c[2])
    return w // 2, h // 2, int(min(h, w) * 0.42)


# ── Overlays ──────────────────────────────────────────────────────────────
def make_seg_overlay(orig_rgb, seg_mask, alpha=0.40):
    h, w = orig_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    mask_rs = cv2.resize(
        seg_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )

    fx, fy, fr = detect_fundus_circle(orig_bgr)
    fundus_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fundus_mask, (fx, fy), int(fr * 0.93), 1, -1)

    seg_inside = mask_rs * fundus_mask
    overlay = orig_bgr.copy()
    for cid, color in SEG_BGR.items():
        overlay[seg_inside == cid] = color
    blended = cv2.addWeighted(orig_bgr, 1 - alpha, overlay, alpha, 0)

    legend = {}
    for cid, color in SEG_BGR.items():
        binary = ((seg_inside == cid) & (fundus_mask == 1)).astype(np.uint8)
        n, _, stats, centroids = cv2.connectedComponentsWithStats(binary)
        found = False
        for j in range(1, n):
            area = stats[j, cv2.CC_STAT_AREA]
            if area < 80:
                continue
            cx, cy = int(centroids[j][0]), int(centroids[j][1])
            if np.sqrt((cx - fx) ** 2 + (cy - fy) ** 2) > fr * 0.90:
                continue
            found = True
            radius = int(np.clip(np.sqrt(area) * 0.18, 4, 14))
            cv2.circle(blended, (cx, cy), radius, color, -1)
            cv2.circle(blended, (cx, cy), radius + 1, (255, 255, 255), 1)
        if found:
            name = SEG_NAMES[cid]
            legend[SEG_HEX.get(name, "#fff")] = name

    return blended, legend


def make_cam_overlay(orig_rgb, cam, alpha=0.50):
    h, w = orig_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.resize(heat, (w, h))
    return cv2.addWeighted(orig_bgr, 1 - alpha, heat, alpha, 0)


def extract_lesions(seg_mask, h, w, fx, fy, fr):
    mask_rs = cv2.resize(
        seg_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
    )
    fundus_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(fundus_mask, (fx, fy), int(fr * 0.93), 1, -1)
    seg_inside = mask_rs * fundus_mask
    fundus_area = max(int(fundus_mask.sum()), 1)
    lesions = []
    for cid in range(1, 6):
        name = SEG_NAMES[cid]
        binary = (seg_inside == cid).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(binary)
        count = area = 0
        for j in range(1, n):
            a = stats[j, cv2.CC_STAT_AREA]
            if a >= 80:
                count += 1
                area += a
        if count > 0:
            lesions.append(
                {
                    "type": name,
                    "cause": LESION_CAUSES.get(name, ""),
                    "count": count,
                    "area_pct": round(area / fundus_area * 100, 2),
                    "color": SEG_HEX.get(name, "#555"),
                }
            )
    return lesions


VAL_TF = transforms.Compose(
    [
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def to_b64(bgr):
    _, buf = cv2.imencode(".png", bgr)
    return base64.b64encode(buf).decode("utf-8")


# ── Routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    info = {"device": str(DEVICE), "models": {}}
    for mid, m in _MODELS.items():
        info["models"][mid] = {
            "trained": m["trained"],
            "epoch": m["epoch"],
            "val_auc": round(m["auc"], 4) if m["trained"] else None,
            "label": MODEL_LABELS[mid],
        }
    trained = [k for k, v in _MODELS.items() if v["trained"]]
    info["ensemble"] = trained
    info["ensemble_size"] = len(trained)
    return jsonify(info)


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        threshold = float(request.form.get("threshold", 0.35))

        pil_img = Image.open(file.stream).convert("RGB")
        orig_np = np.array(pil_img)
        h, w = orig_np.shape[:2]
        orig_bgr = cv2.cvtColor(orig_np, cv2.COLOR_RGB2BGR)

        inp = VAL_TF(pil_img).unsqueeze(0).to(DEVICE)

        # ── ENSEMBLE: run all trained models ─────────────────────────────
        trained_models = [(mid, m) for mid, m in _MODELS.items() if m["trained"]]
        if not trained_models:
            return (
                jsonify(
                    {"error": "No trained models found. Run python train.py first."}
                ),
                500,
            )

        all_probs = []  # list of [8] numpy arrays
        all_weights = []  # val_AUC of each model
        all_seg_logits = []  # list of [6,224,224] tensors
        model_aucs = {}

        best_auc_mid = max(trained_models, key=lambda x: x[1]["auc"])[0]

        for mid, minfo in trained_models:
            model = minfo["model"]
            auc = minfo["auc"]

            # Grad-CAM only on the best model to save time
            if mid == best_auc_mid:
                gc = GradCAM(model)
                inp_gc = inp.clone().requires_grad_(True)
                with torch.enable_grad():
                    cls_logits, seg_logits = model(inp_gc)
                probs_np = torch.sigmoid(cls_logits).squeeze().detach().cpu().numpy()
                top_cls = int(probs_np.argmax())
                cam_map = gc.generate(cls_logits, top_cls)
                seg_best = seg_logits.squeeze(0).argmax(0).detach().cpu().numpy()
            else:
                with torch.no_grad():
                    cls_logits, seg_logits = model(inp)
                probs_np = torch.sigmoid(cls_logits).squeeze().detach().cpu().numpy()

            all_probs.append(probs_np)
            all_weights.append(auc)
            all_seg_logits.append(seg_logits.detach().cpu())
            model_aucs[mid] = {"auc": round(auc, 4), "label": MODEL_LABELS[mid]}

        # ── Weighted average of probabilities ─────────────────────────────
        weights = np.array(all_weights)
        weights = weights / weights.sum()  # normalise to sum=1
        ensemble_probs = np.zeros(8)
        for p, w_i in zip(all_probs, weights):
            ensemble_probs += w_i * p

        # ── Average segmentation masks ────────────────────────────────────
        avg_seg = torch.stack(all_seg_logits).mean(0)  # mean over models
        seg_mask = avg_seg.squeeze(0).argmax(0).numpy()

        # ── Build overlays ────────────────────────────────────────────────
        fx, fy, fr = detect_fundus_circle(orig_bgr)
        seg_vis, legend = make_seg_overlay(orig_np, seg_mask)
        cam_vis = make_cam_overlay(orig_np, cam_map)

        # ── Predictions ───────────────────────────────────────────────────
        predictions = sorted(
            [
                {
                    "disease": CLASS_NAMES[i],
                    "confidence": round(float(ensemble_probs[i]) * 100, 1),
                    "flagged": bool(ensemble_probs[i] >= threshold),
                }
                for i in range(8)
            ],
            key=lambda x: x["confidence"],
            reverse=True,
        )

        top_conf = predictions[0]["confidence"]
        urgency = "HIGH" if top_conf >= 60 else "MEDIUM" if top_conf >= 35 else "LOW"
        lesions = extract_lesions(seg_mask, h, w, fx, fy, fr)

        flagged_steps = [
            NEXT_STEPS[p["disease"]]
            for p in predictions
            if p["flagged"] and p["disease"] in NEXT_STEPS
        ]
        if not flagged_steps:
            flagged_steps = [
                "No high-confidence disease detected. Annual screening recommended."
            ]

        # ── Per-model breakdown (for UI display) ─────────────────────────
        model_breakdown = []
        for i, (mid, minfo) in enumerate(trained_models):
            top_i = int(all_probs[i].argmax())
            model_breakdown.append(
                {
                    "model_id": mid,
                    "label": MODEL_LABELS[mid],
                    "auc": round(minfo["auc"], 4),
                    "weight": round(float(weights[i]), 3),
                    "top_disease": CLASS_NAMES[top_i],
                    "top_conf": round(float(all_probs[i][top_i]) * 100, 1),
                }
            )

        return jsonify(
            {
                "status": "ok",
                "mode": "ensemble",
                "models_used": [m[0] for m in trained_models],
                "model_breakdown": model_breakdown,
                "predictions": predictions,
                "lesions": lesions,
                "urgency": urgency,
                "top_disease": CLASS_NAMES[int(ensemble_probs.argmax())],
                "next_steps": flagged_steps,
                "seg_legend": legend,
                "original": to_b64(orig_bgr),
                "seg_overlay": to_b64(seg_vis),
                "cam_overlay": to_b64(cam_vis),
            }
        )

    except Exception:
        traceback.print_exc()
        return jsonify({"error": traceback.format_exc()}), 500


if __name__ == "__main__":
    load_all_models()
    print("\n" + "=" * 55)
    trained = [k for k, v in _MODELS.items() if v["trained"]]
    print(f"  OcuNet Ensemble — {len(trained)} models active")
    for mid in trained:
        m = _MODELS[mid]
        print(f"  Model {mid}: {MODEL_LABELS[mid]} — AUC {m['auc']:.4f}")
    print(f"\n  → http://localhost:5059")
    print("=" * 55 + "\n")
    app.run(debug=False, host="0.0.0.0", port=5059)
