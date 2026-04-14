# Dataset

The full dataset is not tracked in Git. Keep it locally in `dataset/` or pass another path with `--dataset-root`.

Expected structure:

```text
dataset/
  glioma/
    image.jpg
    image.txt
  meningioma/
    image.jpg
    image.txt
  notumor/
    image.jpg
    image.txt
  pituitary/
    image.jpg
    image.txt
```

Image files are grouped by class folder. YOLO detection labels use one normalized bounding box row per object:

```text
class_id x_center y_center width height
```

All coordinates must be normalized to the `0..1` range.

The pipeline rewrites detection class ids while preparing `brain_tumor_workspace/detection_data`:

```text
0 = glioma
1 = meningioma
2 = pituitary
```

Images from `notumor/` are copied as negative examples with empty label files.

Use the validation helper before training:

```bash
python -m unittest discover -s tests
```
