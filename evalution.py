"""
OcuNet — Comprehensive Evaluation Metrics + Data Visualization
Run after training all 3 models:
    python evaluate.py
Generates:
  results/metrics_report.json   — all metrics
  results/plots/                — all charts
"""

import os, sys, json, warnings
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
)
import torch
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import build_model, CLASS_NAMES, MODEL_LABELS, IMG_SIZE

CKPT_BASE = os.path.join(SCRIPT_DIR, "checkpoints")
MANIFEST = os.path.join(SCRIPT_DIR, "data_engineering_output", "manifest.json")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
THRESHOLD = 0.40

# ── Colour palette ────────────────────────────────────────────────────────
COLORS = {"A": "#3a6ea5", "B": "#4e9d6d", "C": "#d87a30", "E": "#6b4fcf"}
CLASS_COLORS = [
    "#3a6ea5",
    "#4e9d6d",
    "#d87a30",
    "#6b4fcf",
    "#c9485b",
    "#1d9e75",
    "#ba7517",
    "#888780",
]
sns.set_style("whitegrid")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)


# ── Dataset ───────────────────────────────────────────────────────────────
class FundusDataset(Dataset):
    def __init__(self, records):
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        try:
            img = Image.open(r["path"]).convert("RGB")
        except:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), 128)
        lbl_key = "labels" if "labels" in r else "label"
        return self.tf(img), torch.tensor(r[lbl_key], dtype=torch.float32)


# ── Load models + run inference ───────────────────────────────────────────
def load_all_models():
    models = {}
    for mid in ["A", "B", "C"]:
        ckpt_path = os.path.join(CKPT_BASE, f"model_{mid}", "best.pt")
        m = build_model(mid, pretrained=False).to(DEVICE)
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=DEVICE)
            m.load_state_dict(ckpt["model_state"])
            auc_val = float(ckpt.get("val_auc", 0))
            m.eval()
            models[mid] = {"model": m, "auc": auc_val, "trained": True}
            print(f"  ✓ Model {mid} loaded — val_AUC={auc_val:.4f}")
        else:
            print(f"  ✗ Model {mid} checkpoint not found — skipping")
    return models


def run_inference(model, loader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs = imgs.to(DEVICE)
            logits, _ = model(imgs)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(lbls.numpy())
    return np.vstack(all_probs), np.vstack(all_labels)


# ── Compute all metrics ───────────────────────────────────────────────────
def compute_metrics(probs, labels, threshold=THRESHOLD):
    preds = (probs >= threshold).astype(int)
    n_cls = probs.shape[1]
    results = {}

    # Per-class metrics
    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        y_true = labels[:, i]
        y_prob = probs[:, i]
        y_pred = preds[:, i]
        try:
            auc_score = roc_auc_score(y_true, y_prob)
        except:
            auc_score = 0.5
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        sensitivity = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        precision = tp / max(tp + fp, 1)
        f1 = 2 * precision * sensitivity / max(precision + sensitivity, 1e-8)
        try:
            ap = average_precision_score(y_true, y_prob)
        except:
            ap = 0.0
        per_class[name] = {
            "auc": round(auc_score, 4),
            "sensitivity": round(sensitivity, 4),
            "specificity": round(specificity, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "ap": round(ap, 4),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "support": int(y_true.sum()),
        }

    # Overall metrics
    mean_auc = float(np.mean([per_class[n]["auc"] for n in CLASS_NAMES]))
    mean_f1 = float(np.mean([per_class[n]["f1"] for n in CLASS_NAMES]))
    mean_ap = float(np.mean([per_class[n]["ap"] for n in CLASS_NAMES]))

    # Hamming loss
    hamming = float(np.mean(preds != labels))

    # Exact match ratio
    exact = float(np.mean(np.all(preds == labels, axis=1)))

    results["per_class"] = per_class
    results["mean_auc"] = round(mean_auc, 4)
    results["mean_f1"] = round(mean_f1, 4)
    results["mean_ap"] = round(mean_ap, 4)
    results["hamming_loss"] = round(hamming, 4)
    results["exact_match"] = round(exact, 4)
    results["threshold"] = threshold

    # ROC curves data
    roc_data = {}
    for i, name in enumerate(CLASS_NAMES):
        try:
            fpr, tpr, _ = roc_curve(labels[:, i], probs[:, i])
            roc_data[name] = {
                "fpr": fpr.tolist(),
                "tpr": tpr.tolist(),
                "auc": per_class[name]["auc"],
            }
        except:
            pass
    results["roc_data"] = roc_data

    # PR curves data
    pr_data = {}
    for i, name in enumerate(CLASS_NAMES):
        try:
            prec, rec, _ = precision_recall_curve(labels[:, i], probs[:, i])
            pr_data[name] = {
                "precision": prec.tolist(),
                "recall": rec.tolist(),
                "ap": per_class[name]["ap"],
            }
        except:
            pass
    results["pr_data"] = pr_data

    return results


# ══════════════════════════════════════════════════════════════════════════
# VISUALIZATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════


def plot_roc_curves(results_dict):
    """ROC curve for each model overlay + ensemble"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for idx, cls_name in enumerate(CLASS_NAMES):
        ax = axes[idx]
        for mid, res in results_dict.items():
            if cls_name in res.get("roc_data", {}):
                rd = res["roc_data"][cls_name]
                color = COLORS.get(mid, "#888")
                label = f"{MODEL_LABELS.get(mid, mid)} (AUC={rd['auc']:.3f})"
                ax.plot(rd["fpr"], rd["tpr"], color=color, lw=2, label=label)
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_title(cls_name, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=7, loc="lower right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "ROC Curves — Per Class × Per Model", fontsize=16, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_roc_curves.png"))
    plt.close()
    print("  ✓ ROC curves saved")


def plot_confusion_matrices(probs_dict, labels):
    """Confusion matrix for each class (ensemble)"""
    if "E" not in probs_dict:
        return
    probs = probs_dict["E"]
    preds = (probs >= THRESHOLD).astype(int)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for idx, cls_name in enumerate(CLASS_NAMES):
        ax = axes[idx]
        cm = confusion_matrix(labels[:, idx], preds[:, idx])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Neg", "Pos"],
            yticklabels=["Neg", "Pos"],
            linewidths=0.5,
            linecolor="gray",
            annot_kws={"size": 14, "weight": "bold"},
        )
        ax.set_title(cls_name, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        total = cm.sum()
        acc = (cm[0, 0] + cm[1, 1]) / max(total, 1)
        ax.text(
            0.5,
            -0.18,
            f"Accuracy: {acc:.1%}",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
            color="#333",
        )
    fig.suptitle(
        "Confusion Matrices — Ensemble (All 3 Models)", fontsize=16, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_confusion_matrices.png"))
    plt.close()
    print("  ✓ Confusion matrices saved")


def plot_per_class_metrics(results_dict):
    """Bar chart comparing AUC, Sensitivity, Specificity, F1 per class"""
    metrics_list = ["auc", "sensitivity", "specificity", "f1"]
    metric_labels = ["AUC-ROC", "Sensitivity", "Specificity", "F1-Score"]
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()
    x = np.arange(len(CLASS_NAMES))
    width = 0.2
    for mi, (metric, mlabel) in enumerate(zip(metrics_list, metric_labels)):
        ax = axes[mi]
        for i, (mid, res) in enumerate(results_dict.items()):
            vals = [res["per_class"].get(c, {}).get(metric, 0) for c in CLASS_NAMES]
            offset = (i - len(results_dict) / 2 + 0.5) * width
            bars = ax.bar(
                x + offset,
                vals,
                width,
                label=MODEL_LABELS.get(mid, mid),
                color=COLORS.get(mid, "#888"),
                alpha=0.85,
                edgecolor="white",
                linewidth=0.5,
            )
            for bar, val in zip(bars, vals):
                if val > 0.05:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.2f}",
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        rotation=90,
                    )
        ax.set_title(mlabel, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
        ax.set_ylim([0, 1.12])
        ax.set_ylabel(mlabel)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="y", alpha=0.3)
        ax.axhline(
            y=0.8,
            color="red",
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
            label="0.8 threshold",
        )
    fig.suptitle(
        "Per-Class Metrics Comparison — All Models + Ensemble",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_per_class_metrics.png"))
    plt.close()
    print("  ✓ Per-class metrics saved")


def plot_pr_curves(results_dict):
    """Precision-Recall curves per class"""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for idx, cls_name in enumerate(CLASS_NAMES):
        ax = axes[idx]
        for mid, res in results_dict.items():
            if cls_name in res.get("pr_data", {}):
                pd = res["pr_data"][cls_name]
                color = COLORS.get(mid, "#888")
                label = f"{MODEL_LABELS.get(mid, mid)} (AP={pd['ap']:.3f})"
                ax.plot(pd["recall"], pd["precision"], color=color, lw=2, label=label)
        ax.set_title(cls_name, fontweight="bold")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "Precision-Recall Curves — Per Class × Per Model",
        fontsize=16,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_pr_curves.png"))
    plt.close()
    print("  ✓ PR curves saved")


def plot_radar_chart(results_dict):
    """Radar chart comparing models across all 8 classes (AUC)"""
    n = len(CLASS_NAMES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    for mid, res in results_dict.items():
        vals = [res["per_class"].get(c, {}).get("auc", 0) for c in CLASS_NAMES]
        vals += vals[:1]
        color = COLORS.get(mid, "#888")
        ax.plot(
            angles,
            vals,
            "o-",
            linewidth=2,
            color=color,
            label=f"{MODEL_LABELS.get(mid, mid)} (mean={res['mean_auc']:.4f})",
        )
        ax.fill(angles, vals, alpha=0.08, color=color)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(CLASS_NAMES, fontsize=11, fontweight="bold")
    ax.set_ylim([0.4, 1.0])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_yticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1.0"], fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
    ax.set_title(
        "AUC Radar Chart — All Models vs All Disease Classes",
        fontsize=14,
        fontweight="bold",
        pad=20,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_radar_chart.png"))
    plt.close()
    print("  ✓ Radar chart saved")


def plot_summary_heatmap(results_dict):
    """Heatmap: models × classes for each metric"""
    for metric, label in [
        ("auc", "AUC-ROC"),
        ("f1", "F1-Score"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
    ]:
        data = []
        model_names = []
        for mid, res in results_dict.items():
            row = [res["per_class"].get(c, {}).get(metric, 0) for c in CLASS_NAMES]
            data.append(row)
            model_names.append(MODEL_LABELS.get(mid, mid))
        data = np.array(data)
        fig, ax = plt.subplots(figsize=(14, len(model_names) * 1.4 + 2))
        im = ax.imshow(data, cmap="RdYlGn", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right", fontsize=11)
        ax.set_yticks(range(len(model_names)))
        ax.set_yticklabels(model_names, fontsize=11)
        for i in range(len(model_names)):
            for j in range(len(CLASS_NAMES)):
                val = data[i, j]
                color = "white" if val < 0.65 else "black"
                ax.text(
                    j,
                    i,
                    f"{val:.3f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color=color,
                )
        plt.colorbar(im, ax=ax, label=label, shrink=0.8)
        ax.set_title(
            f"{label} Heatmap — Models × Disease Classes",
            fontsize=14,
            fontweight="bold",
        )
        plt.tight_layout()
        fname = f"06_heatmap_{metric}.png"
        plt.savefig(os.path.join(PLOTS_DIR, fname))
        plt.close()
    print("  ✓ Heatmaps saved")


def plot_overall_comparison(results_dict):
    """Overall metrics bar chart — Mean AUC, F1, AP, Exact Match"""
    metrics_show = ["mean_auc", "mean_f1", "mean_ap", "exact_match"]
    labels_show = ["Mean AUC", "Mean F1", "Mean AP", "Exact Match"]
    mids = list(results_dict.keys())
    x = np.arange(len(metrics_show))
    width = 0.18
    fig, ax = plt.subplots(figsize=(14, 7))
    for i, mid in enumerate(mids):
        res = results_dict[mid]
        vals = [res.get(m, 0) for m in metrics_show]
        offset = (i - len(mids) / 2 + 0.5) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=MODEL_LABELS.get(mid, mid),
            color=COLORS.get(mid, "#888"),
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.003,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_show, fontsize=12)
    ax.set_ylim([0, 1.1])
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(
        "Overall Metric Comparison — All Models + Ensemble",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    ax.axhline(
        y=0.8, color="red", linestyle="--", linewidth=1, alpha=0.5, label="0.8 line"
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_overall_comparison.png"))
    plt.close()
    print("  ✓ Overall comparison saved")


def plot_class_distribution(manifest):
    """Class distribution in train/val/test splits"""
    split_counts = {
        "train": {c: 0 for c in CLASS_NAMES},
        "val": {c: 0 for c in CLASS_NAMES},
        "test": {c: 0 for c in CLASS_NAMES},
    }
    # Support both manifest formats
    if "records" in manifest:
        for r in manifest["records"]:
            split = r["split"]
            lbl_key = "labels" if "labels" in r else "label"
            for i, c in enumerate(CLASS_NAMES):
                if r[lbl_key][i] == 1:
                    split_counts[split][c] += 1
    else:
        for split in ["train", "val", "test"]:
            for r in manifest.get(split, []):
                lbl_key = "labels" if "labels" in r else "label"
                for i, c in enumerate(CLASS_NAMES):
                    if r[lbl_key][i] == 1:
                        split_counts[split][c] += 1
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (split, counts) in zip(axes, split_counts.items()):
        bars = ax.bar(
            CLASS_NAMES,
            list(counts.values()),
            color=CLASS_COLORS,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
        )
        for bar, val in zip(bars, counts.values()):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1,
                str(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(f"{split.upper()} Split", fontsize=13, fontweight="bold")
        ax.set_xlabel("Disease Class")
        ax.set_ylabel("Count")
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
        ax.grid(axis="y", alpha=0.3)
        total = sum(counts.values())
        ax.text(
            0.5,
            0.97,
            f"Total labels: {total}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color="#555",
        )
    fig.suptitle(
        "Class Distribution Across Train / Val / Test Splits",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_class_distribution.png"))
    plt.close()
    print("  ✓ Class distribution saved")


def plot_threshold_analysis(probs_dict, labels):
    """F1 vs Threshold for each class (ensemble)"""
    if "E" not in probs_dict:
        return
    probs = probs_dict["E"]
    thresholds = np.arange(0.1, 0.9, 0.05)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for idx, cls_name in enumerate(CLASS_NAMES):
        ax = axes[idx]
        f1s, precs, recs = [], [], []
        for t in thresholds:
            preds = (probs[:, idx] >= t).astype(int)
            y = labels[:, idx]
            tp = int(((preds == 1) & (y == 1)).sum())
            fp = int(((preds == 1) & (y == 0)).sum())
            fn = int(((preds == 0) & (y == 1)).sum())
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f = 2 * p * r / max(p + r, 1e-8)
            f1s.append(f)
            precs.append(p)
            recs.append(r)
        ax.plot(thresholds, f1s, label="F1", color="#3a6ea5", lw=2)
        ax.plot(
            thresholds, precs, label="Precision", color="#4e9d6d", lw=2, linestyle="--"
        )
        ax.plot(
            thresholds, recs, label="Recall/Sens", color="#d87a30", lw=2, linestyle="-."
        )
        best_t = thresholds[np.argmax(f1s)]
        ax.axvline(
            x=best_t, color="red", linestyle=":", lw=1.5, label=f"Best t={best_t:.2f}"
        )
        ax.axvline(
            x=THRESHOLD,
            color="gray",
            linestyle=":",
            lw=1,
            alpha=0.7,
            label=f"Used t={THRESHOLD}",
        )
        ax.set_title(cls_name, fontweight="bold")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_xlim([0.1, 0.9])
        ax.set_ylim([0, 1.05])
        ax.legend(fontsize=6)
        ax.grid(True, alpha=0.3)
    fig.suptitle(
        "Threshold Analysis — F1 / Precision / Recall vs Threshold (Ensemble)",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "09_threshold_analysis.png"))
    plt.close()
    print("  ✓ Threshold analysis saved")


def plot_ensemble_weights(models_dict):
    """Pie chart + bar of ensemble weights"""
    trained = {k: v for k, v in models_dict.items() if v["trained"]}
    if not trained:
        return
    aucs = {k: v["auc"] for k, v in trained.items()}
    total = sum(aucs.values())
    weights = {k: v / total for k, v in aucs.items()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    # Pie
    colors_pie = [COLORS.get(k, "#888") for k in weights]
    wedges, texts, autotexts = ax1.pie(
        list(weights.values()),
        labels=[f"Model {k}\n{MODEL_LABELS.get(k,k)}" for k in weights],
        colors=colors_pie,
        autopct="%1.2f%%",
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_fontweight("bold")
    ax1.set_title(
        "Ensemble Weight Distribution\n(proportional to val AUC)", fontweight="bold"
    )
    # Bar — AUC values
    mids = list(aucs.keys())
    vals = list(aucs.values())
    bars = ax2.bar(
        [MODEL_LABELS.get(k, k) for k in mids],
        vals,
        color=[COLORS.get(k, "#888") for k in mids],
        alpha=0.85,
        edgecolor="white",
        linewidth=1,
    )
    for bar, val in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.001,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax2.set_ylabel("Validation AUC")
    ax2.set_ylim([0.77, 0.85])
    ax2.set_title("Individual Model Validation AUC", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)
    fig.suptitle("Ensemble Weight & Model Performance", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "10_ensemble_weights.png"))
    plt.close()
    print("  ✓ Ensemble weights saved")


def print_metrics_table(results_dict):
    """Print formatted metrics table to console"""
    print("\n" + "=" * 90)
    print(f"{'Class':<22} " + " ".join([f"{'M'+k+' AUC':>9}" for k in results_dict]))
    print("=" * 90)
    for cls in CLASS_NAMES:
        row = f"{cls:<22} "
        for mid, res in results_dict.items():
            auc_val = res["per_class"].get(cls, {}).get("auc", 0)
            row += f"{auc_val:>9.4f} "
        print(row)
    print("-" * 90)
    row = f"{'MEAN AUC':<22} "
    for mid, res in results_dict.items():
        row += f"{res['mean_auc']:>9.4f} "
    print(row)
    print("=" * 90)
    print("\nOverall Summary:")
    for mid, res in results_dict.items():
        print(
            f"  {MODEL_LABELS.get(mid,mid):<30} "
            f"AUC={res['mean_auc']:.4f}  F1={res['mean_f1']:.4f}  "
            f"AP={res['mean_ap']:.4f}  Hamming={res['hamming_loss']:.4f}  "
            f"ExactMatch={res['exact_match']:.4f}"
        )


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "=" * 60)
    print("  OcuNet — Evaluation Metrics & Data Visualization")
    print("=" * 60)

    # Load manifest
    print("\n[1/5] Loading dataset manifest...")
    with open(MANIFEST) as f:
        manifest = json.load(f)
    test_records = (
        manifest["test"]
        if "test" in manifest
        else [r for r in manifest["records"] if r["split"] == "test"]
    )
    print(f"  Test set: {len(test_records)} images")

    test_ds = FundusDataset(test_records)
    test_dl = DataLoader(
        test_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=False
    )

    # Load models
    print("\n[2/5] Loading trained models...")
    models_dict = load_all_models()
    trained = {k: v for k, v in models_dict.items() if v["trained"]}
    if not trained:
        print("  No trained models found! Run python train.py first.")
        return

    # Run inference
    print("\n[3/5] Running inference on test set...")
    probs_dict = {}
    labels = None
    for mid, minfo in trained.items():
        probs, lbls = run_inference(minfo["model"], test_dl)
        probs_dict[mid] = probs
        if labels is None:
            labels = lbls
        print(f"  ✓ Model {mid} inference complete — shape {probs.shape}")

    # Ensemble
    if len(trained) > 1:
        aucs = np.array([trained[k]["auc"] for k in trained])
        weights = aucs / aucs.sum()
        ensemble_probs = np.zeros_like(list(probs_dict.values())[0])
        for i, mid in enumerate(trained):
            ensemble_probs += weights[i] * probs_dict[mid]
        probs_dict["E"] = ensemble_probs
        print(
            f"  ✓ Ensemble created with weights: "
            + " ".join([f"Model{k}={w:.3f}" for k, w in zip(trained, weights)])
        )

    # Compute metrics
    print("\n[4/5] Computing evaluation metrics...")
    results_all = {}
    model_display = {
        **{k: v for k, v in trained.items()},
        "E": {"auc": 0, "trained": True},
    }
    MODEL_LABELS_EXT = {**MODEL_LABELS, "E": "Ensemble (A+B+C)"}

    for mid, probs in probs_dict.items():
        res = compute_metrics(probs, labels)
        results_all[mid] = res
        print(
            f"  Model {mid}: mean_AUC={res['mean_auc']:.4f}  "
            f"mean_F1={res['mean_f1']:.4f}  "
            f"Hamming={res['hamming_loss']:.4f}"
        )

    print_metrics_table(results_all)

    # Save JSON report
    report = {
        mid: {k: v for k, v in res.items() if k not in ["roc_data", "pr_data"]}
        for mid, res in results_all.items()
    }
    with open(os.path.join(RESULTS_DIR, "metrics_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  ✓ Metrics saved → results/metrics_report.json")

    # Generate plots
    print("\n[5/5] Generating visualizations...")
    plot_roc_curves(results_all)
    plot_confusion_matrices(probs_dict, labels)
    plot_per_class_metrics(results_all)
    plot_pr_curves(results_all)
    plot_radar_chart(results_all)
    plot_summary_heatmap(results_all)
    plot_overall_comparison(results_all)
    plot_class_distribution(manifest)
    plot_threshold_analysis(probs_dict, labels)
    plot_ensemble_weights(models_dict)

    # Confusion matrix evaluation (per-model, per-class)
    try:
        from confusion_matrix import run_confusion_evaluation

        run_confusion_evaluation(
            labels,
            probs_dict,
            out_dir=RESULTS_DIR,
            class_names=CLASS_NAMES,
            threshold=THRESHOLD,
        )
    except Exception as e:
        print(f"  ! Confusion evaluation skipped — error: {e}")

    print("\n" + "=" * 60)
    print(f"  All plots saved → results/plots/")
    print(f"  Total: 10 visualization charts generated")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
