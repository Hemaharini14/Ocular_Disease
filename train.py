"""
OcuNet Training
  python train.py --model A   ShuffleNetV2   (default)
  python train.py --model B   EfficientNet-B3
  python train.py --model C   ResNet50 + ASPP
"""

import os, sys, json, argparse, logging, time, warnings
from datetime import datetime
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix

warnings.filterwarnings("ignore")

# All paths resolved from THIS file's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from models import build_model, CLASS_NAMES, MODEL_LABELS, IMG_SIZE

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="A", choices=["A", "B", "C"])
parser.add_argument("--epochs", type=int, default=30)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--early_stop", type=int, default=8)
args = parser.parse_args()

MODEL_ID = args.model.upper()
MANIFEST = os.path.join(SCRIPT_DIR, "data_engineering_output", "manifest.json")
CKPT_DIR = os.path.join(SCRIPT_DIR, "checkpoints", f"model_{MODEL_ID}")
LOG_DIR = os.path.join(SCRIPT_DIR, "logs")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, f"train_{MODEL_ID}.log"), mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("Train")
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)


def sep(t=""):
    log.info("=" * 62)
    if t:
        log.info(f"  {t}")
        log.info("=" * 62)


class ODIRDataset(Dataset):
    def __init__(self, rows, tf):
        self.rows = rows
        self.tf = tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            img = Image.open(r["path"]).convert("RGB")
        except:
            img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (128, 128, 128))
        return self.tf(img), torch.tensor(r["labels"], dtype=torch.float32)


def build_loaders(manifest):
    tr_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    vl_tf = transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    kw = dict(num_workers=2, pin_memory=True)
    tr = DataLoader(
        ODIRDataset(manifest["train"], tr_tf),
        batch_size=args.batch_size,
        shuffle=True,
        **kw,
    )
    vl = DataLoader(
        ODIRDataset(manifest["val"], vl_tf),
        batch_size=args.batch_size,
        shuffle=False,
        **kw,
    )
    ts = DataLoader(
        ODIRDataset(manifest["test"], vl_tf),
        batch_size=args.batch_size,
        shuffle=False,
        **kw,
    )
    pw = torch.tensor(manifest["pos_weight"], dtype=torch.float32).to(DEVICE)
    log.info(
        f"  train={manifest['stats']['train']}  val={manifest['stats']['val']}  test={manifest['stats']['test']}"
    )
    return tr, vl, ts, pw


class FocalBCE(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pw = pos_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.pw, reduction="none"
        )
        return (((1 - torch.exp(-bce)) ** self.gamma) * bce).mean()


def metrics(logits_list, labels_list):
    probs = torch.sigmoid(torch.cat(logits_list)).numpy()
    labels = torch.cat(labels_list).numpy()
    preds = (probs >= 0.40).astype(int)
    aucs = []
    log.info(f"\n  {'Class':<25}{'AUC':>7}{'Sens':>7}{'Spec':>7}{'N+':>7}")
    log.info("  " + "-" * 50)
    for i, name in enumerate(CLASS_NAMES):
        n = int(labels[:, i].sum())
        if n < 2 or n == len(labels):
            log.info(f"  {name:<25}{'N/A':>7}{'N/A':>7}{'N/A':>7}{n:>7}")
            continue
        try:
            auc = roc_auc_score(labels[:, i], probs[:, i])
            cm = confusion_matrix(labels[:, i], preds[:, i])
            tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
            aucs.append(auc)
            log.info(
                f"  {name:<25}{auc:>7.4f}{tp/max(tp+fn,1):>7.4f}{tn/max(tn+fp,1):>7.4f}{n:>7}"
            )
        except Exception as e:
            log.warning(f"  {name}: {e}")
    mean = float(np.mean(aucs)) if aucs else 0.5
    log.info(f"  {'MEAN':.<25}{mean:>7.4f}")
    return mean


def run_epoch(model, loader, crit, opt, scaler, training, epoch=0):
    model.train() if training else model.eval()
    total = 0.0
    logits_all = []
    labels_all = []
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for step, (imgs, labels) in enumerate(loader):
            imgs = imgs.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            if training:
                opt.zero_grad(set_to_none=True)
            with autocast():
                cls_logits, _ = model(imgs)
                loss = crit(cls_logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                if step % 20 == 0:
                    p = torch.sigmoid(cls_logits).detach().cpu().numpy()[0]
                    log.info(
                        f"  [E{epoch} step {step:3d}/{len(loader)}] loss={loss.item():.4f}  "
                        f"probs=[{' '.join(f'{v:.2f}' for v in p)}]"
                    )
            total += loss.item()
            logits_all.append(cls_logits.detach().cpu().float())
            labels_all.append(labels.cpu().float())
    return total / len(loader), metrics(logits_all, labels_all)


def main():
    sep(f"OcuNet Training — Model {MODEL_ID} — {MODEL_LABELS[MODEL_ID]}")
    log.info(f"Script dir : {SCRIPT_DIR}")
    log.info(f"Device     : {DEVICE}")
    log.info(f"Manifest   : {MANIFEST}")
    log.info(f"Checkpoint : {CKPT_DIR}")

    if not os.path.exists(MANIFEST):
        log.error(f"FATAL: {MANIFEST} not found — run python data_engineering.py first")
        sys.exit(1)

    with open(MANIFEST) as f:
        manifest = json.load(f)
    tr_dl, vl_dl, ts_dl, pw = build_loaders(manifest)

    sep(f"Model {MODEL_ID}")
    model = build_model(MODEL_ID, pretrained=True).to(DEVICE)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(
        f"  {MODEL_LABELS[MODEL_ID]}  —  {params/1e6:.2f}M params  —  pretrained ✓"
    )

    crit = FocalBCE(gamma=2.0, pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=1e-6
    )
    scaler = GradScaler()

    best_auc = 0.0
    patience = 0
    history = []
    best_path = os.path.join(CKPT_DIR, "best.pt")

    sep("Training Loop")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        log.info(
            f"\n── Epoch {ep}/{args.epochs}  LR={opt.param_groups[0]['lr']:.2e} {'─'*35}"
        )
        tr_loss, tr_auc = run_epoch(model, tr_dl, crit, opt, scaler, True, ep)
        log.info(f"  TRAIN → loss={tr_loss:.4f}  AUC={tr_auc:.4f}")
        vl_loss, vl_auc = run_epoch(model, vl_dl, crit, opt, scaler, False)
        sched.step()
        log.info(
            f"  VAL   → loss={vl_loss:.4f}  AUC={vl_auc:.4f}  [{time.time()-t0:.0f}s]"
        )
        history.append(
            {
                "epoch": ep,
                "tr_loss": tr_loss,
                "tr_auc": tr_auc,
                "vl_loss": vl_loss,
                "vl_auc": vl_auc,
            }
        )

        if vl_auc > best_auc:
            best_auc = vl_auc
            patience = 0
            torch.save(
                {
                    "epoch": ep,
                    "model_id": MODEL_ID,
                    "model_state": model.state_dict(),
                    "val_auc": best_auc,
                    "class_names": CLASS_NAMES,
                    "img_size": IMG_SIZE,
                    "pos_weight": manifest["pos_weight"],
                    "train_history": history,
                },
                best_path,
            )
            log.info(f"  ✓ NEW BEST  AUC={best_auc:.4f}  saved → {best_path}")
        else:
            patience += 1
            log.info(f"  No improvement ({patience}/{args.early_stop})")
            if patience >= args.early_stop:
                log.info(f"Early stopping at epoch {ep}")
                break

    sep("Final Test Evaluation")
    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    ts_loss, ts_auc = run_epoch(model, ts_dl, crit, opt, scaler, False)
    log.info(f"Test AUC={ts_auc:.4f}  loss={ts_loss:.4f}")

    rpt = os.path.join(CKPT_DIR, "eval_report.txt")
    with open(rpt, "w") as f:
        f.write(f"Model {MODEL_ID}  {MODEL_LABELS[MODEL_ID]}\n")
        f.write(
            f"Best epoch={ckpt['epoch']}  Val AUC={ckpt['val_auc']:.4f}  Test AUC={ts_auc:.4f}\n"
        )
    log.info(f"Report → {rpt}")

    sep("DONE")
    log.info(f"Checkpoint : {best_path}")
    log.info(f"Test AUC   : {ts_auc:.4f}")
    log.info(f"Next step  : python predict.py --image /path/img.jpg --model {MODEL_ID}")


if __name__ == "__main__":
    main()
