import os
import unittest
from pathlib import Path


CLASS_NAMES = {"glioma", "meningioma", "notumor", "pituitary"}
DETECTION_LABEL_IDS = {"glioma": "0", "meningioma": "1", "pituitary": "2"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class DatasetLabelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset_root = Path(os.environ.get("DATASET_ROOT", "dataset"))
        if not cls.dataset_root.exists():
            raise unittest.SkipTest(
                "Dataset folder is missing. Set DATASET_ROOT or place data in ./dataset."
            )

    def test_expected_class_folders_exist(self):
        found = {p.name for p in self.dataset_root.iterdir() if p.is_dir()}
        self.assertTrue(CLASS_NAMES.issubset(found), f"Missing class folders: {CLASS_NAMES - found}")

    def test_each_class_has_images(self):
        for class_name in CLASS_NAMES:
            class_dir = self.dataset_root / class_name
            images = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            self.assertGreater(len(images), 0, f"No images found in {class_dir}")

    def test_yolo_label_files_are_normalized(self):
        label_files = [
            p
            for p in self.dataset_root.rglob("*.txt")
            if p.name.lower() not in {"classes.txt", "class.txt"}
        ]
        self.assertGreater(len(label_files), 0, "No YOLO label files found.")

        for label_path in label_files:
            with self.subTest(label=str(label_path)):
                for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                    line = raw_line.strip()
                    if not line:
                        continue

                    parts = line.split()
                    self.assertEqual(
                        len(parts),
                        5,
                        f"{label_path}:{line_number} must contain class_id x_center y_center width height",
                    )

                    class_id = int(float(parts[0]))
                    self.assertGreaterEqual(class_id, 0, f"{label_path}:{line_number} class_id is negative")
                    self.assertLess(class_id, len(CLASS_NAMES), f"{label_path}:{line_number} class_id is out of range")

                    values = [float(value) for value in parts[1:]]
                    for value in values:
                        self.assertGreaterEqual(value, 0.0, f"{label_path}:{line_number} value is below 0")
                        self.assertLessEqual(value, 1.0, f"{label_path}:{line_number} value is above 1")


class PreparedDetectionDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.det_root = Path(os.environ.get("DETECTION_DATA_ROOT", "brain_tumor_workspace/detection_data"))
        if not cls.det_root.exists():
            raise unittest.SkipTest(
                "Prepared detection_data is missing. Run the pipeline split step before this check."
            )

    def test_prepared_labels_match_detection_class_mapping(self):
        for split in ("train", "val"):
            image_dir = self.det_root / "images" / split
            label_dir = self.det_root / "labels" / split
            self.assertTrue(image_dir.exists(), f"Missing image split folder: {image_dir}")
            self.assertTrue(label_dir.exists(), f"Missing label split folder: {label_dir}")

            for image_path in image_dir.iterdir():
                if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTS:
                    continue

                label_path = label_dir / f"{image_path.stem}.txt"
                self.assertTrue(label_path.exists(), f"Missing prepared label: {label_path}")

                prefix = image_path.name[:5]
                expected_id = None
                if prefix == "Tr-gl":
                    expected_id = DETECTION_LABEL_IDS["glioma"]
                elif prefix == "Tr-me":
                    expected_id = DETECTION_LABEL_IDS["meningioma"]
                elif prefix == "Tr-pi":
                    expected_id = DETECTION_LABEL_IDS["pituitary"]
                elif prefix == "Tr-no":
                    self.assertEqual(label_path.read_text(encoding="utf-8").strip(), "", f"{label_path} must be empty")
                    continue

                if expected_id is None:
                    continue

                for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    actual_id = line.split()[0]
                    self.assertEqual(
                        actual_id,
                        expected_id,
                        f"{label_path}:{line_number} has class_id {actual_id}, expected {expected_id}",
                    )
