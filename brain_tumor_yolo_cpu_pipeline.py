import argparse
import os
import sys
import json
import math
import time
import random
import shutil
import logging
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import yaml
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

import torch
from ultralytics import YOLO


# ============================================================
# НАСТРОЙКИ
# ============================================================
CONFIG = {
    # Путь к распакованному датасету Kaggle
    "dataset_root": "./dataset",

    # Куда складывать все подготовленные данные и результаты
    "workspace": "./brain_tumor_workspace",

    # Классы
    "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
    "det_class_names": ["glioma", "meningioma", "pituitary"],

    # Разделение данных
    "val_size": 0.2,
    "random_seed": 42,

    # Классификация
    "cls_model": "yolo11n-cls.pt",
    "cls_imgsz": 224,
    "cls_epochs": 20,
    "cls_batch": 16,

    # Детекция
    "det_model": "yolo11n.pt",
    "det_imgsz": 640,
    "det_epochs": 20,
    "det_batch": 8,

    # CPU / многопоточность
    "device": "cpu",
    "workers": 16,
    "threads": 16,

    # Визуализация
    "preview_count": 5,
    "conf_threshold": 0.25,

    # Имена папок, которые часто встречаются в подобных датасетах
    "image_exts": [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"],
}


# ============================================================
# ЛОГИРОВАНИЕ
# ============================================================
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def log(msg: str):
    logging.info(msg)


# ============================================================
# БАЗОВЫЕ УТИЛИТЫ
# ============================================================
def set_reproducibility(seed: int = 42, threads: int = 16):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(max(1, min(threads, 8)))
    except Exception as e:
        log(f"Не удалось полностью настроить число потоков PyTorch: {e}")



def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)



def reset_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)



def is_image_file(path: Path, image_exts: List[str]) -> bool:
    return path.suffix.lower() in image_exts



def copy_file(src: Path, dst: Path):
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)



def read_image_size(path: Path) -> Tuple[int, int]:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    h, w = img.shape[:2]
    return w, h


# ============================================================
# ПОИСК СТРУКТУРЫ ДАТАСЕТА
# ============================================================
def normalize_class_name(name: str) -> str:
    x = name.lower().replace("-", "").replace("_", "").replace(" ", "")
    mapping = {
        "glioma": "glioma",
        "gliomatumor": "glioma",
        "meningioma": "meningioma",
        "meningiomatumor": "meningioma",
        "pituitary": "pituitary",
        "pituitarytumor": "pituitary",
        "notumor": "notumor",
        "no": "notumor",
        "normal": "notumor",
        "health": "notumor",
        "healthy": "notumor",
        "braintumornotpresent": "notumor",
    }
    return mapping.get(x, x)



def find_classification_source(dataset_root: Path, class_names: List[str], image_exts: List[str]) -> Dict[str, List[Path]]:
    """
    Ищет изображения по подпапкам классов.
    Поддерживает как структуру:
      root/class_name/*.jpg
    так и более глубокую:
      root/Training/class_name/*.jpg
      root/Testing/class_name/*.jpg
    """
    target = {c: [] for c in class_names}

    for p in dataset_root.rglob("*"):
        if not p.is_dir():
            continue
        cname = normalize_class_name(p.name)
        if cname in target:
            imgs = [x for x in p.iterdir() if x.is_file() and is_image_file(x, image_exts)]
            if imgs:
                target[cname].extend(imgs)

    target = {k: sorted(list(set(v))) for k, v in target.items()}
    return target



def build_classification_split(dataset_root: Path, workspace: Path, class_names: List[str], val_size: float, seed: int, image_exts: List[str]):
    log("Ищу изображения для классификации...")
    class_to_images = find_classification_source(dataset_root, class_names, image_exts)

    total = sum(len(v) for v in class_to_images.values())
    if total == 0:
        raise RuntimeError(
            "Не нашёл структуру с подпапками классов для классификации. "
            "Ожидались папки вроде glioma/ meningioma/ pituitary/ notumor."
        )

    for cls, imgs in class_to_images.items():
        log(f"Класс {cls}: {len(imgs)} изображений")

    cls_root = workspace / "classification_data"
    train_root = cls_root / "train"
    val_root = cls_root / "val"
    reset_dir(cls_root)

    for cls, imgs in class_to_images.items():
        if len(imgs) < 2:
            raise RuntimeError(f"Слишком мало изображений в классе {cls}: {len(imgs)}")

        train_imgs, val_imgs = train_test_split(
            imgs,
            test_size=val_size,
            random_state=seed,
            shuffle=True,
        )

        for src in train_imgs:
            dst = train_root / cls / src.name
            copy_file(src, dst)
        for src in val_imgs:
            dst = val_root / cls / src.name
            copy_file(src, dst)

        log(f"[CLS SPLIT] {cls}: train={len(train_imgs)}, val={len(val_imgs)}")

    return cls_root


# ============================================================
# ПОДГОТОВКА ДЕТЕКЦИИ
# ============================================================
def find_yolo_pairs(dataset_root: Path, class_names: List[str], image_exts: List[str]) -> List[Tuple[Path, Optional[Path], str]]:
    """
    Ищет пары image + label.txt.
    Класс пытается определить по имени родительской папки.
    Для no-tumor допустимо отсутствие txt-аннотации.
    """
    pairs = []
    for img_path in dataset_root.rglob("*"):
        if not img_path.is_file() or not is_image_file(img_path, image_exts):
            continue

        parent_class = normalize_class_name(img_path.parent.name)
        grand_parent_class = normalize_class_name(img_path.parent.parent.name) if img_path.parent.parent else ""
        cls_name = parent_class if parent_class in class_names else grand_parent_class
        if cls_name not in class_names:
            continue

        label_path = img_path.with_suffix(".txt")
        if not label_path.exists():
            alt1 = img_path.parent.parent / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
            alt2 = img_path.parent / "labels" / f"{img_path.stem}.txt"
            if alt1.exists():
                label_path = alt1
            elif alt2.exists():
                label_path = alt2
            else:
                label_path = None

        pairs.append((img_path, label_path, cls_name))
    return pairs



def validate_yolo_label(label_path: Path):
    if label_path is None or not label_path.exists():
        return
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Некорректная строка в {label_path}: {line}")
            _ = int(float(parts[0]))
            vals = list(map(float, parts[1:]))
            if not all(0.0 <= x <= 1.0 for x in vals):
                raise ValueError(f"YOLO bbox должен быть нормализован 0..1: {label_path} -> {line}")



def rewrite_yolo_label_class(label_path: Path, dst_txt: Path, class_id: int):
    ensure_dir(dst_txt.parent)
    with open(label_path, "r", encoding="utf-8") as src, open(dst_txt, "w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Некорректная строка в {label_path}: {line}")
            dst.write(f"{class_id} {' '.join(parts[1:])}\n")



def build_detection_split(
    dataset_root: Path,
    workspace: Path,
    class_names: List[str],
    det_class_names: List[str],
    val_size: float,
    seed: int,
    image_exts: List[str],
):
    log("Ищу изображения и аннотации для детекции...")
    pairs = find_yolo_pairs(dataset_root, class_names, image_exts)
    if not pairs:
        raise RuntimeError(
            "Не нашёл пары image+txt для детекции. Нужны YOLO bbox-метки. "
            "Если у тебя другой формат аннотаций, его надо сначала конвертировать."
        )

    det_class_to_id = {name: i for i, name in enumerate(det_class_names)}
    usable = []
    skipped = 0
    for img_path, label_path, cls_name in pairs:
        if cls_name == "notumor":
            usable.append((img_path, label_path, cls_name))
            continue
        if cls_name not in det_class_to_id:
            continue
        if label_path is None or not label_path.exists():
            skipped += 1
            continue
        validate_yolo_label(label_path)
        usable.append((img_path, label_path, cls_name))

    if skipped:
        log(f"Пропущено {skipped} изображений опухолей без bbox-разметки")

    if len(usable) < 10:
        raise RuntimeError("Слишком мало данных для детекции после фильтрации.")

    labels = [cls_name for _, _, cls_name in usable]
    idx = list(range(len(usable)))

    train_idx, val_idx = train_test_split(
        idx,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=labels if len(set(labels)) > 1 else None,
    )

    det_root = workspace / "detection_data"
    reset_dir(det_root)
    ensure_dir(det_root / "images" / "train")
    ensure_dir(det_root / "images" / "val")
    ensure_dir(det_root / "labels" / "train")
    ensure_dir(det_root / "labels" / "val")

    def write_empty_label(dst_txt: Path):
        ensure_dir(dst_txt.parent)
        with open(dst_txt, "w", encoding="utf-8") as f:
            f.write("")

    for split_name, split_indices in [("train", train_idx), ("val", val_idx)]:
        split_counter = Counter()
        for i in split_indices:
            img_path, label_path, cls_name = usable[i]
            dst_img = det_root / "images" / split_name / img_path.name
            dst_lbl = det_root / "labels" / split_name / f"{img_path.stem}.txt"
            copy_file(img_path, dst_img)
            if cls_name == "notumor":
                write_empty_label(dst_lbl)
            elif label_path is not None and label_path.exists():
                rewrite_yolo_label_class(label_path, dst_lbl, det_class_to_id[cls_name])
            else:
                write_empty_label(dst_lbl)
            split_counter[cls_name] += 1

        log(f"[DET SPLIT] {split_name}: {dict(split_counter)}")

    data_yaml = det_root / "brain_tumor_detect.yaml"
    data = {
        "path": str(det_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(det_class_names)},
        "nc": len(det_class_names),
    }
    with open(data_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

    return det_root, data_yaml


# ============================================================
# КЛАССИФИКАЦИЯ
# ============================================================
def train_classification(cls_root: Path, workspace: Path, cfg: Dict):
    log("=" * 70)
    log("СТАРТ ОБУЧЕНИЯ КЛАССИФИКАЦИИ")
    log("=" * 70)

    model = YOLO(cfg["cls_model"])
    results = model.train(
        data=str(cls_root),
        epochs=cfg["cls_epochs"],
        imgsz=cfg["cls_imgsz"],
        batch=cfg["cls_batch"],
        device=cfg["device"],
        workers=cfg["workers"],
        project=str((workspace / "runs_cls").resolve()),
        name="brain_tumor_cls",
        pretrained=True,
        verbose=True,
        seed=cfg["random_seed"],
        val=True,
        plots=True,
    )
    return model, results



def collect_classification_val_images(cls_root: Path, class_names: List[str], image_exts: List[str]):
    val_dir = cls_root / "val"
    data = []
    for class_id, cls in enumerate(class_names):
        cls_dir = val_dir / cls
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and is_image_file(p, image_exts):
                data.append((p, class_id, cls))
    return data



def evaluate_classification(model: YOLO, cls_root: Path, workspace: Path, class_names: List[str], image_exts: List[str]):
    log("Вычисляю метрики классификации на validation...")
    val_items = collect_classification_val_images(cls_root, class_names, image_exts)
    if not val_items:
        raise RuntimeError("Не найдены validation-изображения для классификации")

    y_true = []
    y_pred = []
    y_conf = []

    for img_path, gt_id, gt_name in val_items:
        result = model.predict(
            source=str(img_path),
            device=CONFIG["device"],
            verbose=False,
        )[0]

        probs = result.probs
        pred_id = int(probs.top1)
        conf = float(probs.top1conf.cpu().item()) if hasattr(probs.top1conf, "cpu") else float(probs.top1conf)

        y_true.append(gt_id)
        y_pred.append(pred_id)
        y_conf.append(conf)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)

    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    out_json = workspace / "classification_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    log("----- Классификация: ошибки и качество -----")
    log(f"Accuracy      : {acc:.4f}")
    log(f"PrecisionMacro: {prec:.4f}")
    log(f"RecallMacro   : {rec:.4f}")
    log(f"F1Macro       : {f1:.4f}")
    log("Confusion matrix:")
    print(cm)
    log("Classification report:")
    print(report)
    log(f"Метрики классификации сохранены: {out_json}")

    return metrics


# ============================================================
# ДЕТЕКЦИЯ
# ============================================================
def train_detection(data_yaml: Path, workspace: Path, cfg: Dict):
    log("=" * 70)
    log("СТАРТ ОБУЧЕНИЯ ДЕТЕКЦИИ")
    log("=" * 70)

    model = YOLO(cfg["det_model"])
    results = model.train(
        data=str(data_yaml),
        epochs=cfg["det_epochs"],
        imgsz=cfg["det_imgsz"],
        batch=cfg["det_batch"],
        device=cfg["device"],
        workers=cfg["workers"],
        project=str((workspace / "runs_det").resolve()),
        name="brain_tumor_det",
        pretrained=True,
        verbose=True,
        seed=cfg["random_seed"],
        val=True,
        plots=True,
    )
    return model, results



def evaluate_detection(model: YOLO, data_yaml: Path, workspace: Path):
    log("Вычисляю метрики детекции на validation...")
    metrics = model.val(
        data=str(data_yaml),
        device=CONFIG["device"],
        imgsz=CONFIG["det_imgsz"],
        split="val",
        workers=CONFIG["workers"],
        plots=True,
        verbose=True,
    )

    out = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
    }

    out_json = workspace / "detection_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    log("----- Детекция: ошибки и качество -----")
    log(f"Precision : {out['precision']:.4f}")
    log(f"Recall    : {out['recall']:.4f}")
    log(f"mAP50     : {out['mAP50']:.4f}")
    log(f"mAP50-95  : {out['mAP50_95']:.4f}")
    log(f"Метрики детекции сохранены: {out_json}")

    return out


# ============================================================
# ВИЗУАЛИЗАЦИЯ: ИСТИННАЯ РАЗМЕТКА СЛЕВА, ПРЕДСКАЗАНИЕ СПРАВА КРАСНЫМ
# ============================================================
def yolo_to_xyxy(line: str, w: int, h: int):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    cls_id = int(float(parts[0]))
    xc, yc, bw, bh = map(float, parts[1:])
    x1 = int((xc - bw / 2) * w)
    y1 = int((yc - bh / 2) * h)
    x2 = int((xc + bw / 2) * w)
    y2 = int((yc + bh / 2) * h)
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    return cls_id, x1, y1, x2, y2



def draw_boxes(img_bgr: np.ndarray, boxes: List[Tuple[int, int, int, int, int, float]], class_names: List[str], color=(0, 255, 0), title: str = ""):
    canvas = img_bgr.copy()
    if title:
        cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    for cls_id, x1, y1, x2, y2, conf in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = class_names[cls_id] if 0 <= cls_id < len(class_names) else str(cls_id)
        if conf >= 0:
            text += f" {conf:.2f}"
        cv2.putText(canvas, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return canvas



def save_detection_previews(model: YOLO, det_root: Path, workspace: Path, class_names: List[str], preview_count: int = 5, conf: float = 0.25):
    log(f"Сохраняю первые {preview_count} примеров: слева истина, справа предсказание красным...")

    img_dir = det_root / "images" / "val"
    lbl_dir = det_root / "labels" / "val"
    out_dir = workspace / "previews"
    reset_dir(out_dir)

    val_images = sorted([p for p in img_dir.iterdir() if p.is_file()])[:preview_count]
    saved = []

    for idx, img_path in enumerate(val_images, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            log(f"Пропуск preview, не читается: {img_path}")
            continue

        h, w = img.shape[:2]
        true_boxes = []
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parsed = yolo_to_xyxy(line, w, h)
                    if parsed is not None:
                        cls_id, x1, y1, x2, y2 = parsed
                        true_boxes.append((cls_id, x1, y1, x2, y2, -1.0))

        pred = model.predict(source=str(img_path), conf=conf, device=CONFIG["device"], verbose=False)[0]
        pred_boxes = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            xyxy = pred.boxes.xyxy.cpu().numpy()
            cls = pred.boxes.cls.cpu().numpy().astype(int)
            cf = pred.boxes.conf.cpu().numpy()
            for (x1, y1, x2, y2), c, cc in zip(xyxy, cls, cf):
                pred_boxes.append((int(c), int(x1), int(y1), int(x2), int(y2), float(cc)))

        left = draw_boxes(img, true_boxes, class_names, color=(0, 255, 0), title="TRUE")
        right = draw_boxes(img, pred_boxes, class_names, color=(0, 0, 255), title="PRED")
        combo = np.hstack([left, right])
        out_path = out_dir / f"preview_{idx}_{img_path.stem}.png"
        cv2.imwrite(str(out_path), combo)
        saved.append(out_path)
        log(f"Preview сохранён: {out_path}")

    return saved


# ============================================================
# ОСНОВНОЙ ПАЙПЛАЙН
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Train and evaluate YOLO classification and detection models for brain tumor MRI data."
    )
    parser.add_argument(
        "--mode",
        choices=["all", "classification", "detection"],
        default="all",
        help="Pipeline stage to run.",
    )
    parser.add_argument("--dataset-root", default=CONFIG["dataset_root"], help="Path to the local dataset folder.")
    parser.add_argument("--workspace", default=CONFIG["workspace"], help="Path for generated splits, metrics, runs, and previews.")
    parser.add_argument("--device", default=CONFIG["device"], help="Training device, for example cpu, cuda, or 0.")
    parser.add_argument("--workers", type=int, default=CONFIG["workers"], help="Number of data loading workers.")
    parser.add_argument("--threads", type=int, default=CONFIG["threads"], help="Number of CPU threads for PyTorch.")
    parser.add_argument("--val-size", type=float, default=CONFIG["val_size"], help="Validation split ratio.")
    parser.add_argument("--random-seed", type=int, default=CONFIG["random_seed"], help="Random seed.")
    parser.add_argument("--cls-model", default=CONFIG["cls_model"], help="YOLO classification model path or name.")
    parser.add_argument("--cls-imgsz", type=int, default=CONFIG["cls_imgsz"], help="Classification image size.")
    parser.add_argument("--cls-epochs", type=int, default=CONFIG["cls_epochs"], help="Classification training epochs.")
    parser.add_argument("--cls-batch", type=int, default=CONFIG["cls_batch"], help="Classification batch size.")
    parser.add_argument("--det-model", default=CONFIG["det_model"], help="YOLO detection model path or name.")
    parser.add_argument("--det-imgsz", type=int, default=CONFIG["det_imgsz"], help="Detection image size.")
    parser.add_argument("--det-epochs", type=int, default=CONFIG["det_epochs"], help="Detection training epochs.")
    parser.add_argument("--det-batch", type=int, default=CONFIG["det_batch"], help="Detection batch size.")
    parser.add_argument("--preview-count", type=int, default=CONFIG["preview_count"], help="Number of preview images to save.")
    parser.add_argument("--conf-threshold", type=float, default=CONFIG["conf_threshold"], help="Detection confidence threshold for previews.")
    return parser.parse_args()



def apply_cli_overrides(args):
    for key, value in vars(args).items():
        CONFIG[key] = value



def print_environment():
    log("Окружение:")
    log(f"Python        : {sys.version.split()[0]}")
    log(f"PyTorch       : {torch.__version__}")
    log(f"CUDA available: {torch.cuda.is_available()}")
    log(f"CPU threads   : {CONFIG['threads']}")
    log(f"Workers       : {CONFIG['workers']}")



def main():
    setup_logging()
    args = parse_args()
    apply_cli_overrides(args)
    set_reproducibility(CONFIG["random_seed"], CONFIG["threads"])
    print_environment()

    dataset_root = Path(CONFIG["dataset_root"]).resolve()
    workspace = Path(CONFIG["workspace"]).resolve()
    ensure_dir(workspace)

    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Папка dataset_root не существует: {dataset_root}\n"
            f"Сначала скачай и распакуй датасет, затем передай путь через --dataset-root."
        )

    log(f"Датасет: {dataset_root}")
    log(f"Рабочая папка: {workspace}")

    cls_metrics = None
    det_metrics = None
    previews = []

    if CONFIG["mode"] in {"all", "classification"}:
        # 1) Random split для классификации
        cls_root = build_classification_split(
            dataset_root=dataset_root,
            workspace=workspace,
            class_names=CONFIG["class_names"],
            val_size=CONFIG["val_size"],
            seed=CONFIG["random_seed"],
            image_exts=CONFIG["image_exts"],
        )

        # 2) Дообучение классификации
        cls_model, _ = train_classification(cls_root, workspace, CONFIG)
        cls_metrics = evaluate_classification(
            cls_model,
            cls_root,
            workspace,
            CONFIG["class_names"],
            CONFIG["image_exts"],
        )

    if CONFIG["mode"] in {"all", "detection"}:
        # 3) Random split для детекции
        det_root, data_yaml = build_detection_split(
            dataset_root=dataset_root,
            workspace=workspace,
            class_names=CONFIG["class_names"],
            det_class_names=CONFIG["det_class_names"],
            val_size=CONFIG["val_size"],
            seed=CONFIG["random_seed"],
            image_exts=CONFIG["image_exts"],
        )

        # 4) Дообучение детекции
        det_model, _ = train_detection(data_yaml, workspace, CONFIG)
        det_metrics = evaluate_detection(det_model, data_yaml, workspace)

        # 5) Визуализация первых изображений validation
        previews = save_detection_previews(
            det_model,
            det_root,
            workspace,
            CONFIG["det_class_names"],
            preview_count=CONFIG["preview_count"],
            conf=CONFIG["conf_threshold"],
        )

    # 6) Финальный итог в консоль
    log("=" * 70)
    log("ГОТОВО")
    log("=" * 70)
    if cls_metrics is not None:
        log("Итоговые метрики классификации:")
        print(json.dumps(cls_metrics, ensure_ascii=False, indent=2))
    if det_metrics is not None:
        log("Итоговые метрики детекции:")
        print(json.dumps(det_metrics, ensure_ascii=False, indent=2))
        log("Сохранённые preview-файлы:")
        for p in previews:
            print(str(p))

    log("Лучшие веса обычно лежат в папках runs_cls/.../weights/best.pt и runs_det/.../weights/best.pt")


if __name__ == "__main__":
    main()
