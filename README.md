# Brain Tumor YOLO Pipeline

Pipeline for training and evaluating YOLO models on labeled brain MRI data. The script prepares classification and detection splits, trains YOLO classification and detection models, saves metrics, and creates visual previews of ground-truth and predicted bounding boxes.

The project includes a CPU-friendly workflow for two tasks:

- MRI image classification into `glioma`, `meningioma`, `notumor`, and `pituitary`.
- Tumor detection for `glioma`, `meningioma`, and `pituitary`, with `notumor` images used as negative examples.

## Project Contents

- `brain_tumor_yolo_cpu_pipeline.py` - main training and evaluation pipeline.
- `DATASET.md` - expected local dataset structure and label format.
- `requirements.txt` - Python dependencies.
- `tests/` - lightweight dataset label checks.
- `CONTRIBUTING.md` - local checks and data policy.
- `docs/results/` - selected preview images for the GitHub README.

The following local paths are ignored by Git:

- `dataset/`
- `brain_tumor_workspace/`
- `runs/`
- `*.pt`
- `*.cache`

## Dataset

Keep the full dataset locally in `dataset/`, or pass another folder with `--dataset-root`.

Expected classes:

- `glioma`
- `meningioma`
- `notumor`
- `pituitary`

Classification uses all four classes. Detection uses three tumor classes:

- `0 = glioma`
- `1 = meningioma`
- `2 = pituitary`

`notumor` images are used as negative detection examples with empty YOLO label files.

Current local dataset summary:

| Class | Images |
| --- | ---: |
| glioma | 455 |
| meningioma | 550 |
| notumor | 550 |
| pituitary | 620 |

Total: 2,175 images.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Validate Dataset

Run the lightweight checks before training:

```bash
python3 -m unittest discover -s tests
```

The tests verify that expected class folders exist, each class has images, YOLO label coordinates are normalized to the `0..1` range, and prepared detection labels match the generated class mapping.

## Run

From the project root:

```bash
python3 brain_tumor_yolo_cpu_pipeline.py
```

Common options:

```bash
python3 brain_tumor_yolo_cpu_pipeline.py \
  --mode all \
  --dataset-root dataset \
  --workspace brain_tumor_workspace \
  --device cpu \
  --cls-epochs 20 \
  --det-epochs 20
```

Train only detection:

```bash
python3 brain_tumor_yolo_cpu_pipeline.py \
  --mode detection \
  --dataset-root dataset \
  --workspace brain_tumor_workspace \
  --device cpu \
  --det-epochs 30
```

Train only classification:

```bash
python3 brain_tumor_yolo_cpu_pipeline.py \
  --mode classification \
  --dataset-root dataset \
  --workspace brain_tumor_workspace \
  --device cpu \
  --cls-epochs 20
```

Show all options:

```bash
python3 brain_tumor_yolo_cpu_pipeline.py --help
```

## Current Local Results

Classification validation metrics:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.9793 |
| Precision macro | 0.9800 |
| Recall macro | 0.9782 |
| F1 macro | 0.9789 |

Detection validation metrics after class-id remapping:

| Metric | Value |
| --- | ---: |
| Precision | 0.8907 |
| Recall | 0.8256 |
| mAP50 | 0.8846 |
| mAP50-95 | 0.4967 |

## Training Curves

Classification training results:

![Classification training curves](docs/results/classification_results.png)

Detection training results:

![Detection training curves](docs/results/detection_results.png)

How to read the main values:

- `train/loss` and `val/loss` show model error during training and validation. A smooth downward trend means the model is learning steadily instead of jumping randomly between unstable states.
- `box_loss` measures bounding-box localization error. Lower values mean predicted boxes are closer to the labeled tumor regions.
- `cls_loss` measures class prediction error. Lower values mean the model is becoming better at assigning the right class.
- `dfl_loss` is an additional YOLO box quality loss. A downward trend usually means box boundaries are becoming more precise.
- `accuracy_top1` is the share of validation images where the classifier's first prediction is correct.
- `precision` shows how many predicted detections are correct. Higher precision means fewer false positives.
- `recall` shows how many true objects are found. Higher recall means fewer missed tumors.
- `mAP50` measures detection quality at an IoU threshold of 0.50. It is useful for checking whether the model finds objects in roughly the right place.
- `mAP50-95` averages stricter IoU thresholds from 0.50 to 0.95. It is harder to score high here, so it better reflects how accurately the boxes match the labels.

The classification curves show stable convergence and high validation accuracy. The detection curves also improve over training, but `mAP50-95` is lower than `mAP50`, which means the model often finds the tumor area but still has room to improve bounding-box precision.

Selected detection previews:

![Detection preview: glioma example 1](docs/results/detection_preview_glioma_1.png)

![Detection preview: glioma example 2](docs/results/detection_preview_glioma_2.png)

![Detection preview: glioma example 3](docs/results/detection_preview_glioma_3.png)

Generated metrics and full preview outputs are stored locally in `brain_tumor_workspace/`. They are intentionally excluded from Git so the repository stays focused on code and reproducible instructions. Only selected documentation images are kept in `docs/results/`.

## Medical Disclaimer

This project is for research and educational use only. It is not a medical device and must not be used for clinical diagnosis, treatment decisions, or patient care.

## Reproducibility

The pipeline uses a fixed random seed by default. Generated artifacts such as split folders, YOLO runs, model weights, caches, and previews are ignored by Git and can be recreated by rerunning the pipeline.
