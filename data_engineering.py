"""
OcuNet — Stage 1: Data Engineering
=====================================
Handles eye_labels.csv with exactly 2 columns:

  filename   → image file name  e.g.  "0_left.jpg"
  target     → label list       e.g.  "[1, 0, 0, 0, 0, 0, 0, 0]"

Each position in the list maps to one disease class:
  Index 0 → Normal
  Index 1 → Diabetic Retinopathy
  Index 2 → Glaucoma
  Index 3 → Cataract
  Index 4 → AMD  (Age-related Macular Degeneration)
  Index 5 → Hypertension
  Index 6 → Myopia
  Index 7 → Other

Run:
  python data_engineering.py

Outputs (all inside data_engineering_output/):
  manifest.json               → consumed by train.py
  parsed_labels_sample.csv    → verify parsing is correct before training
  class_distribution.png      → bar chart of class counts
  low_quality_images.txt      → flagged dark / blurry images
  ../logs/data_engineering.log
"""

import os, sys, json, ast, re, logging, warnings, time
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
import cv2

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG  —  only change DATA_ROOT if your path differs
# ─────────────────────────────────────────────────────────────────────────────
DATA_ROOT = "/Users/hemaharini/Downloads/ocunet_final_Draft/odir"
IMG_DIR   = os.path.join(DATA_ROOT, "images")
LABEL_CSV = os.path.join(DATA_ROOT, "eye_labels.csv")
OUT_DIR   = "data_engineering_output"
LOG_DIR   = "logs"
SEED      = 42

# Exact column names from your eye_labels.csv
# Your CSV has: image_name, target
CSV_FILENAME_COL = "image_name"
CSV_TARGET_COL   = "target"

# ODIR class mapping — index in the list → disease name
CLASS_NAMES = [
    "Normal",                # index 0
    "Diabetic Retinopathy",  # index 1
    "Glaucoma",              # index 2
    "Cataract",              # index 3
    "AMD",                   # index 4
    "Hypertension",          # index 5
    "Myopia",                # index 6
    "Other",                 # index 7
]
NUM_CLASSES = len(CLASS_NAMES)   # must be 8

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
#  LOGGING  —  writes to both terminal and log file simultaneously
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s  [%(levelname)-8s]  %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(LOG_DIR, "data_engineering.log"), mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("DE")


def sep(title=""):
    log.info("=" * 65)
    if title:
        log.info(f"  {title}")
        log.info("=" * 65)


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1  —  Load CSV
# ─────────────────────────────────────────────────────────────────────────────
def step1_load_csv():
    sep("STEP 1 / 8  —  Load CSV")

    log.info(f"Path : {LABEL_CSV}")

    if not os.path.exists(LABEL_CSV):
        log.error(f"FATAL: file not found → {LABEL_CSV}")
        log.error("Check DATA_ROOT at the top of data_engineering.py")
        sys.exit(1)

    df = pd.read_csv(LABEL_CSV)

    # normalise column names: strip whitespace, lowercase
    df.columns = df.columns.str.strip().str.lower()

    log.info(f"Rows loaded   : {len(df)}")
    log.info(f"Columns found : {list(df.columns)}")

    # ── verify the two expected columns exist ──────────────────────────────
    missing_cols = []
    for col in [CSV_FILENAME_COL, CSV_TARGET_COL]:
        if col not in df.columns:
            missing_cols.append(col)

    if missing_cols:
        log.error(f"FATAL: expected column(s) not found: {missing_cols}")
        log.error(f"Columns in CSV              : {list(df.columns)}")
        log.error(f"Expected exactly            : ['{CSV_FILENAME_COL}', '{CSV_TARGET_COL}']")
        log.error("Rename your CSV columns to 'filename' and 'target' and retry.")
        sys.exit(1)

    log.info(f"'{CSV_FILENAME_COL}' column  : present ✓")
    log.info(f"'{CSV_TARGET_COL}' column    : present ✓")

    # ── show raw sample so user can spot format issues immediately ──────────
    log.info("\nRaw CSV sample (first 5 rows):")
    log.info(f"  {'Row':<5}  {CSV_FILENAME_COL:<30}  {CSV_TARGET_COL}")
    log.info("  " + "-" * 70)
    for i, row in df.head(5).iterrows():
        fname  = str(row[CSV_FILENAME_COL])
        target = str(row[CSV_TARGET_COL])
        log.info(f"  {i:<5}  {fname:<30}  {target}")

    # ── null check ──────────────────────────────────────────────────────────
    null_fn = df[CSV_FILENAME_COL].isnull().sum()
    null_tg = df[CSV_TARGET_COL].isnull().sum()
    log.info(f"\nNull values in '{CSV_FILENAME_COL}' : {null_fn}")
    log.info(f"Null values in '{CSV_TARGET_COL}'   : {null_tg}")
    if null_fn > 0 or null_tg > 0:
        log.warning("Dropping rows with null values")
        df = df.dropna(subset=[CSV_FILENAME_COL, CSV_TARGET_COL])
        log.warning(f"Rows remaining after drop : {len(df)}")

    log.info("STEP 1 COMPLETE\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2  —  Parse the target column
# ─────────────────────────────────────────────────────────────────────────────
def parse_target(raw) -> list:
    """
    Convert a single cell from the 'target' column into a Python list of
    8 floats (0.0 or 1.0).

    Handles all common representations:
      "[1, 0, 0, 0, 0, 0, 0, 0]"   string with brackets + commas
      "[1,0,0,0,0,0,0,0]"           string, no spaces
      "[1. 0. 0. 0. 0. 0. 0. 0.]"  numpy repr with trailing dots
      "1, 0, 0, 0, 0, 0, 0, 0"     no brackets
      "1 0 0 0 0 0 0 0"             space-separated
      [1, 0, 0, 0, 0, 0, 0, 0]     already a Python list (pandas auto-parsed)
    """
    # already a list / numpy array
    if isinstance(raw, (list, np.ndarray)):
        vals = [float(v) for v in raw]
        if len(vals) != NUM_CLASSES:
            raise ValueError(f"length {len(vals)} ≠ {NUM_CLASSES}")
        return vals

    s = str(raw).strip()

    # ── try ast.literal_eval first (safest, handles proper list strings) ───
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple)):
            vals = [float(v) for v in parsed]
            if len(vals) != NUM_CLASSES:
                raise ValueError(f"length {len(vals)} ≠ {NUM_CLASSES}")
            return vals
    except Exception:
        pass   # fall through to manual parsing

    # ── manual parsing ─────────────────────────────────────────────────────
    # remove brackets and parentheses
    s = s.replace("[", "").replace("]", "").replace("(", "").replace(")", "")
    # remove trailing dots from numpy float repr  "1. 0." → "1 0"
    s = re.sub(r"(\d)\.", r"\1", s)

    # split on commas or whitespace
    if "," in s:
        parts = [p.strip() for p in s.split(",")]
    else:
        parts = s.split()

    parts = [p for p in parts if p]   # remove empty strings

    vals = [float(p) for p in parts]
    if len(vals) != NUM_CLASSES:
        raise ValueError(
            f"parsed {len(vals)} values, expected {NUM_CLASSES}. "
            f"Raw cell: {repr(raw)}"
        )
    return vals


def step2_parse_target_column(df):
    sep("STEP 2 / 8  —  Parse 'target' Column Into 8 Class Labels")

    log.info(f"Parsing {len(df)} rows ...")
    log.info("Class index mapping:")
    for i, name in enumerate(CLASS_NAMES):
        log.info(f"  index {i}  →  {name}")
    log.info("")

    parsed_rows  = []
    parse_errors = []

    for idx, row in df.iterrows():
        raw_filename = str(row[CSV_FILENAME_COL]).strip()
        raw_target   = row[CSV_TARGET_COL]

        try:
            labels = parse_target(raw_target)

            # clamp to 0/1 in case of floats like 0.9999
            labels_clean = []
            for i, v in enumerate(labels):
                if v not in (0.0, 1.0):
                    clamped = 1.0 if v >= 0.5 else 0.0
                    log.debug(f"  Row {idx} index {i}: {v} → clamped to {clamped}")
                    labels_clean.append(clamped)
                else:
                    labels_clean.append(v)

            active = [CLASS_NAMES[i] for i, v in enumerate(labels_clean) if v == 1.0]

            parsed_rows.append({
                "csv_row":      idx,
                "filename":     raw_filename,
                "labels":       labels_clean,
                "active_classes": active,
                "patient_id":   raw_filename.split("_")[0],
            })

        except Exception as e:
            parse_errors.append({"row": idx, "raw_target": str(raw_target), "error": str(e)})
            log.error(f"  Row {idx}: PARSE FAILED  target={repr(raw_target)}  error={e}")

    log.info(f"Parsed OK     : {len(parsed_rows)}")
    log.info(f"Parse errors  : {len(parse_errors)}")

    if parse_errors:
        # save error details
        err_path = os.path.join(OUT_DIR, "parse_errors.json")
        with open(err_path, "w") as f:
            json.dump(parse_errors, f, indent=2)
        log.warning(f"Parse error details → {err_path}")

    if len(parse_errors) > len(df) * 0.1:
        log.error("FATAL: >10% of rows failed to parse.")
        log.error("Check that 'target' column values look like: [1, 0, 0, 0, 0, 0, 0, 0]")
        sys.exit(1)

    # ── detailed sample — most important output for debugging ──────────────
    log.info("")
    log.info("Parsed label sample (first 10 rows):")
    header = f"  {'Row':<5}  {'Filename':<25}  {'Labels (0=off 1=on)':<26}  Active Classes"
    log.info(header)
    log.info("  " + "-" * 90)
    for r in parsed_rows[:10]:
        label_str = "[" + ", ".join(str(int(v)) for v in r["labels"]) + "]"
        active_str = ", ".join(r["active_classes"]) if r["active_classes"] else "— none —"
        log.info(f"  {r['csv_row']:<5}  {r['filename']:<25}  {label_str:<26}  {active_str}")

    # ── save a human-readable CSV of parsed labels ─────────────────────────
    # This is critical for visual verification before training
    records = []
    for r in parsed_rows:
        rec = {"filename": r["filename"]}
        for i, name in enumerate(CLASS_NAMES):
            rec[name] = int(r["labels"][i])
        rec["active_classes"] = " | ".join(r["active_classes"]) if r["active_classes"] else "Normal"
        rec["label_count"]    = int(sum(r["labels"]))
        records.append(rec)

    parsed_csv_path = os.path.join(OUT_DIR, "parsed_labels_sample.csv")
    pd.DataFrame(records).to_csv(parsed_csv_path, index=False)

    log.info(f"\nParsed label CSV saved → {parsed_csv_path}")
    log.info("OPEN THIS FILE to verify every image has the correct disease flags.")
    log.info("Columns: filename | Normal | Diabetic Retinopathy | ... | active_classes")

    log.info("STEP 2 COMPLETE\n")
    return parsed_rows


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3  —  Match filenames to actual image files on disk
# ─────────────────────────────────────────────────────────────────────────────
def step3_match_images(parsed_rows):
    sep("STEP 3 / 8  —  Match CSV Filenames to Image Files on Disk")

    log.info(f"Image directory : {IMG_DIR}")

    if not os.path.exists(IMG_DIR):
        log.error(f"FATAL: images folder not found → {IMG_DIR}")
        sys.exit(1)

    all_files    = set(os.listdir(IMG_DIR))
    all_lower    = {f.lower(): f for f in all_files}   # for case-insensitive lookup
    log.info(f"Files in folder : {len(all_files)}")
    log.info(f"Sample files    : {list(all_files)[:5]}")

    valid_rows = []
    missing    = []
    corrupt    = []

    for r in parsed_rows:
        fname = r["filename"]
        fpath = os.path.join(IMG_DIR, fname)

        # ── 1. exact match ─────────────────────────────────────────────────
        if not os.path.exists(fpath):
            # ── 2. case-insensitive match ───────────────────────────────────
            actual = all_lower.get(fname.lower())
            if actual:
                fpath = os.path.join(IMG_DIR, actual)
                log.debug(f"  Case-corrected: {fname} → {actual}")
            else:
                missing.append(fname)
                log.warning(f"  MISSING : {fname}")
                continue

        # ── verify the file is a readable image ────────────────────────────
        try:
            img = Image.open(fpath)
            img.verify()   # raises if file is truncated / corrupt
        except Exception as e:
            corrupt.append({"file": fpath, "error": str(e)})
            log.warning(f"  CORRUPT : {fname} — {e}")
            continue

        valid_rows.append({
            "path":           fpath,
            "filename":       fname,
            "labels":         r["labels"],
            "active_classes": r["active_classes"],
            "patient_id":     r["patient_id"],
        })

    log.info(f"\nResults:")
    log.info(f"  Attempted  : {len(parsed_rows)}")
    log.info(f"  Valid      : {len(valid_rows)}")
    log.info(f"  Missing    : {len(missing)}")
    log.info(f"  Corrupt    : {len(corrupt)}")

    if missing:
        log.warning(f"\nFirst 10 missing filenames (from CSV but not on disk):")
        for f in missing[:10]:
            log.warning(f"  {f}")
        miss_path = os.path.join(OUT_DIR, "missing_files.txt")
        with open(miss_path, "w") as f:
            f.write("\n".join(missing))
        log.warning(f"Full missing list → {miss_path}")

    if corrupt:
        for c in corrupt:
            log.warning(f"  CORRUPT: {c['file']} — {c['error']}")

    match_pct = len(valid_rows) / max(len(parsed_rows), 1) * 100
    log.info(f"\nMatch rate : {match_pct:.1f}%")

    if len(valid_rows) == 0:
        log.error("FATAL: zero images matched!")
        log.error(f"  CSV filenames look like  : '{parsed_rows[0]['filename']}'")
        log.error(f"  Disk filenames look like : '{list(all_files)[:3]}'")
        log.error("  Fix filenames in CSV or rename image files.")
        sys.exit(1)

    if match_pct < 80:
        log.warning("⚠  Less than 80% of CSV rows matched — check filename format")

    log.info("STEP 3 COMPLETE\n")
    return valid_rows


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4  —  Class distribution analysis
# ─────────────────────────────────────────────────────────────────────────────
def step4_class_distribution(valid_rows):
    sep("STEP 4 / 8  —  Class Distribution Analysis")

    label_mat = np.array([r["labels"] for r in valid_rows])   # shape (N, 8)
    total     = len(label_mat)

    log.info(f"Total valid images : {total}")
    log.info("")
    log.info(f"  {'Idx':<4}  {'Class Name':<25}  {'Count':>6}  {'%':>6}  {'Pos-Weight':>10}  Note")
    log.info("  " + "─" * 70)

    pos_weight = []
    for i, name in enumerate(CLASS_NAMES):
        pos  = int(label_mat[:, i].sum())
        neg  = total - pos
        pct  = pos / total * 100
        pw   = round(neg / max(pos, 1), 4)
        pos_weight.append(pw)

        note = ""
        if pct == 0:    note = "  ← NO SAMPLES (model cannot learn this class)"
        elif pct < 2:   note = "  ← VERY RARE (high pos_weight needed)"
        elif pct < 5:   note = "  ← RARE"
        elif pct > 60:  note = "  ← DOMINANT"

        log.info(f"  {i:<4}  {name:<25}  {pos:>6}  {pct:>5.1f}%  {pw:>10.2f}{note}")

    log.info("")

    # per-image label count
    per_img = label_mat.sum(axis=1)
    log.info("Images by number of active labels:")
    for k in sorted(set(per_img.astype(int))):
        cnt = int((per_img == k).sum())
        pct = cnt / total * 100
        log.info(f"  {k} active label(s)  :  {cnt}  ({pct:.1f}%)")

    zero_label_count = int((per_img == 0).sum())
    if zero_label_count > 0:
        log.warning(f"\n⚠  {zero_label_count} images have ALL ZEROS in target list!")
        log.warning("   These images have no disease label and will confuse training.")
        log.warning("   Check whether they should be class 0 (Normal).")

    # co-occurrence
    pairs = []
    for i in range(NUM_CLASSES):
        for j in range(i+1, NUM_CLASSES):
            n = int((label_mat[:, i] * label_mat[:, j]).sum())
            if n > 0:
                pairs.append((n, CLASS_NAMES[i], CLASS_NAMES[j]))
    if pairs:
        pairs.sort(reverse=True)
        log.info("\nDisease co-occurrences (most common first):")
        for n, a, b in pairs[:10]:
            log.info(f"  {a}  +  {b}  :  {n} images")

    # chart
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = ["#2d6b3f","#8b1a1a","#6b4500","#4a2d7a",
                  "#7a3500","#005c49","#3a4a5c","#7a6500"]
        counts = label_mat.sum(axis=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        bars = ax1.bar(CLASS_NAMES, counts, color=colors)
        ax1.set_title("Class Distribution (ODIR)", fontsize=12)
        ax1.set_ylabel("Image count")
        ax1.set_xticklabels(CLASS_NAMES, rotation=35, ha="right", fontsize=8)
        for bar, cnt in zip(bars, counts):
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + max(counts)*0.01,
                     str(int(cnt)), ha="center", fontsize=8)

        k_vals, k_cnts = np.unique(per_img.astype(int), return_counts=True)
        ax2.bar([str(k) for k in k_vals], k_cnts, color="#2d6b3f")
        ax2.set_title("Number of Active Labels per Image")
        ax2.set_xlabel("Active classes per image")
        ax2.set_ylabel("Image count")
        for x, y in zip(range(len(k_vals)), k_cnts):
            ax2.text(x, y + max(k_cnts)*0.01, str(y), ha="center", fontsize=9)

        plt.tight_layout()
        chart_path = os.path.join(OUT_DIR, "class_distribution.png")
        plt.savefig(chart_path, dpi=120, bbox_inches="tight")
        plt.close()
        log.info(f"\nChart saved → {chart_path}")
    except ImportError:
        log.warning("matplotlib not installed — skipping chart")

    log.info("STEP 4 COMPLETE\n")
    return pos_weight, label_mat


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5  —  Image quality check (sampled)
# ─────────────────────────────────────────────────────────────────────────────
def step5_quality_check(valid_rows, sample_n=200):
    sep("STEP 5 / 8  —  Image Quality Check (sampled)")

    sample      = valid_rows[:min(sample_n, len(valid_rows))]
    low_quality = []

    for r in sample:
        try:
            img = cv2.imread(r["path"])
            if img is None:
                low_quality.append((r["path"], "cv2 could not read"))
                continue
            gray      = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            bright    = float(gray.mean())
            lap_var   = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            h, w      = img.shape[:2]
            reasons = []
            if bright < 20:   reasons.append(f"too dark (mean={bright:.1f})")
            if bright > 235:  reasons.append(f"overexposed (mean={bright:.1f})")
            if lap_var < 50:  reasons.append(f"blurry (laplacian={lap_var:.1f})")
            if min(h, w) < 100: reasons.append(f"very small ({w}×{h})")
            if reasons:
                low_quality.append((r["path"], "; ".join(reasons)))
        except Exception as e:
            low_quality.append((r["path"], str(e)))

    log.info(f"Sampled     : {len(sample)} images")
    log.info(f"Low quality : {len(low_quality)}  ({len(low_quality)/len(sample)*100:.1f}%)")

    lq_path = os.path.join(OUT_DIR, "low_quality_images.txt")
    with open(lq_path, "w") as f:
        for path, reason in low_quality:
            f.write(f"{path}  |  {reason}\n")
    log.info(f"Low quality list → {lq_path}")

    for path, reason in low_quality[:5]:
        log.warning(f"  LOW QUALITY: {os.path.basename(path)} — {reason}")

    log.info("STEP 5 COMPLETE\n")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6  —  Patient-level train / val / test split
# ─────────────────────────────────────────────────────────────────────────────
def step6_split(valid_rows):
    sep("STEP 6 / 8  —  Patient-Level Train / Val / Test Split")

    # patient_id is the numeric prefix of the filename, e.g. "0" from "0_left.jpg"
    patient_ids = list({r["patient_id"] for r in valid_rows})
    rng = np.random.default_rng(SEED)
    rng.shuffle(patient_ids)

    n_test = max(1, int(len(patient_ids) * 0.10))
    n_val  = max(1, int(len(patient_ids) * 0.10))

    test_pats  = set(patient_ids[:n_test])
    val_pats   = set(patient_ids[n_test : n_test + n_val])
    train_pats = set(patient_ids[n_test + n_val :])

    train_rows = [r for r in valid_rows if r["patient_id"] in train_pats]
    val_rows   = [r for r in valid_rows if r["patient_id"] in val_pats]
    test_rows  = [r for r in valid_rows if r["patient_id"] in test_pats]

    log.info(f"Total unique patients : {len(patient_ids)}")
    log.info(f"  Train  : {len(train_pats):5d} patients  →  {len(train_rows):6d} images (80%)")
    log.info(f"  Val    : {len(val_pats):5d} patients  →  {len(val_rows):6d} images (10%)")
    log.info(f"  Test   : {len(test_pats):5d} patients  →  {len(test_rows):6d} images (10%)")

    # Data leakage check — no patient should appear in two splits
    checks = [
        ("train ∩ val",  train_pats & val_pats),
        ("train ∩ test", train_pats & test_pats),
        ("val ∩ test",   val_pats   & test_pats),
    ]
    leakage = False
    for label, overlap in checks:
        if overlap:
            log.error(f"  DATA LEAKAGE: {label} = {len(overlap)} shared patients!")
            leakage = True
        else:
            log.info(f"  Overlap {label} : 0  ✓")
    if leakage:
        sys.exit(1)

    # Class distribution per split
    log.info("")
    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        if not rows:
            continue
        mat    = np.array([r["labels"] for r in rows])
        counts = mat.sum(axis=0).astype(int)
        pcts   = counts / max(len(rows), 1) * 100
        log.info(f"  {split_name.upper()} class distribution:")
        for i, (name, cnt, pct) in enumerate(zip(CLASS_NAMES, counts, pcts)):
            log.info(f"    [{i}] {name:<25}  {cnt:>5}  ({pct:.1f}%)")
        log.info("")

    log.info("STEP 6 COMPLETE\n")
    return train_rows, val_rows, test_rows


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7  —  Compute and log augmentation strategy
# ─────────────────────────────────────────────────────────────────────────────
def step7_augmentation_plan(train_rows, label_mat, pos_weight):
    sep("STEP 7 / 8  —  Augmentation & Class Weight Plan")

    total = len(train_rows)
    log.info("Training augmentations that will be applied in train.py:")
    log.info("  Geometric:")
    log.info("    RandomHorizontalFlip  p=0.5")
    log.info("    RandomVerticalFlip    p=0.2")
    log.info("    RandomRotation        ±15°")
    log.info("  Photometric:")
    log.info("    ColorJitter           brightness=0.2, contrast=0.2, saturation=0.2")
    log.info("  Normalization:")
    log.info("    Mean [0.485, 0.456, 0.406]  Std [0.229, 0.224, 0.225]  (ImageNet)")
    log.info("")
    log.info("Validation / Test — deterministic only:")
    log.info("    Resize 224×224  +  Normalize (same mean/std)")
    log.info("")
    log.info("Class weights for FocalBCE loss:")
    log.info(f"  {'Idx':<4}  {'Class':<25}  {'Pos-Weight':>10}  Meaning")
    log.info("  " + "─" * 55)
    for i, (name, pw) in enumerate(zip(CLASS_NAMES, pos_weight)):
        meaning = ("balanced" if 0.8 < pw < 1.2 else
                   "slightly upweighted" if pw < 3 else
                   "strongly upweighted (rare class)")
        log.info(f"  {i:<4}  {name:<25}  {pw:>10.2f}  {meaning}")

    log.info("\nSTEP 7 COMPLETE\n")


# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8  —  Save manifest and validate
# ─────────────────────────────────────────────────────────────────────────────
def step8_save_manifest(train_rows, val_rows, test_rows, pos_weight):
    sep("STEP 8 / 8  —  Save Manifest and Final Validation")

    manifest = {
        "created_at":  datetime.now().isoformat(),
        "data_root":   DATA_ROOT,
        "img_dir":     IMG_DIR,
        "label_csv":   LABEL_CSV,
        "class_names": CLASS_NAMES,
        "num_classes": NUM_CLASSES,
        "pos_weight":  pos_weight,
        "stats": {
            "total": len(train_rows) + len(val_rows) + len(test_rows),
            "train": len(train_rows),
            "val":   len(val_rows),
            "test":  len(test_rows),
        },
        "train": train_rows,
        "val":   val_rows,
        "test":  test_rows,
    }

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    size_mb = os.path.getsize(manifest_path) / 1024 / 1024
    log.info(f"Manifest saved → {manifest_path}  ({size_mb:.2f} MB)")

    # Validate every path
    errors = 0
    for split in ["train", "val", "test"]:
        for r in manifest[split]:
            if not os.path.exists(r["path"]):
                log.error(f"  MISSING PATH: {r['path']}")
                errors += 1
            if len(r["labels"]) != NUM_CLASSES:
                log.error(f"  WRONG LABEL LEN {len(r['labels'])} for {r['path']}")
                errors += 1

    if errors == 0:
        log.info(f"Validation: all {manifest['stats']['total']} paths and label lengths OK ✓")
    else:
        log.error(f"Validation: {errors} errors found!")

    log.info("\nSTEP 8 COMPLETE\n")
    return manifest_path, errors == 0


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    sep("OcuNet — Data Engineering Pipeline")
    log.info(f"Started    : {datetime.now().isoformat()}")
    log.info(f"DATA_ROOT  : {DATA_ROOT}")
    log.info(f"LABEL_CSV  : {LABEL_CSV}")
    log.info(f"IMG_DIR    : {IMG_DIR}")
    log.info(f"OUT_DIR    : {OUT_DIR}")
    log.info(f"Classes    : {NUM_CLASSES}  →  {CLASS_NAMES}")
    log.info(f"CSV cols   : '{CSV_FILENAME_COL}'  and  '{CSV_TARGET_COL}'")
    log.info("")

    df                              = step1_load_csv()
    parsed_rows                     = step2_parse_target_column(df)
    valid_rows                      = step3_match_images(parsed_rows)
    pos_weight, label_mat           = step4_class_distribution(valid_rows)
    step5_quality_check(valid_rows)
    train_rows, val_rows, test_rows = step6_split(valid_rows)
    step7_augmentation_plan(train_rows, label_mat, pos_weight)
    manifest_path, ok               = step8_save_manifest(
        train_rows, val_rows, test_rows, pos_weight)

    elapsed = time.time() - t0
    sep("PIPELINE COMPLETE — SUMMARY")
    log.info(f"Duration           : {elapsed:.1f}s")
    log.info(f"Valid images       : {len(valid_rows)}")
    log.info(f"Train/Val/Test     : {len(train_rows)} / {len(val_rows)} / {len(test_rows)}")
    log.info(f"Pos-weights        : {[round(w, 2) for w in pos_weight]}")
    log.info(f"Manifest           : {manifest_path}")
    log.info(f"Parsed CSV         : {OUT_DIR}/parsed_labels_sample.csv")
    log.info(f"Log file           : {LOG_DIR}/data_engineering.log")
    log.info(f"Validation         : {'PASSED ✓' if ok else 'FAILED ✗'}")
    log.info("")
    log.info("─── WHAT TO CHECK BEFORE RUNNING train.py ──────────────────────")
    log.info(f"  1. Open {OUT_DIR}/parsed_labels_sample.csv")
    log.info("     Confirm each row has the correct 1s and 0s for each disease.")
    log.info("  2. Check class distribution above — any class with 0 images")
    log.info("     cannot be learned and will always predict 0.")
    log.info("  3. If any class is very rare (<2%), training will be slow.")
    log.info("─────────────────────────────────────────────────────────────────")
    log.info("")
    log.info("Next step → run:  python train.py")
    log.info("")

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
