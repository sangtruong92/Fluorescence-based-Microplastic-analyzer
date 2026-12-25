"""Helpers for locating image splits in benchmark datasets."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.analysis.detection_metrics import (
    parse_benchmark_ground_truth,
    parse_yolo_ground_truth_labels,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}


def _contains_images(folder: Path) -> bool:
    return folder.is_dir() and any(
        path.suffix.lower() in IMAGE_EXTENSIONS
        for path in folder.iterdir()
        if path.is_file()
    )


def resolve_benchmark_image_folder(folder: Path) -> Tuple[Optional[Path], bool]:
    """Resolve a selected dataset root to its test split when available.

    Returns the selected image directory and whether it is a test split.
    A ``None`` directory means the selected folder contains multiple datasets
    and needs a more specific choice.
    """
    folder = Path(folder)
    if _contains_images(folder):
        return folder, folder.name.lower() == "test"

    image_root = folder / "images"
    if image_root.is_dir():
        for split in ("test", "val", "train"):
            candidate = image_root / split
            if _contains_images(candidate):
                return candidate, split == "test"

    if folder.name.lower() == "images":
        for split in ("test", "val", "train"):
            candidate = folder / split
            if _contains_images(candidate):
                return candidate, split == "test"

    candidates = []
    for config_path in folder.rglob("microplastic.yaml"):
        dataset_root = config_path.parent
        candidate = dataset_root / "images" / "test"
        if _contains_images(candidate):
            candidates.append(candidate)

    candidates = sorted(set(candidates), key=lambda path: path.as_posix().lower())
    if len(candidates) == 1:
        return candidates[0], True
    if len(candidates) > 1:
        return None, False
    return folder, False


def load_yolo_class_names(dataset_root: Path) -> List[str]:
    """Load class names from a YOLO dataset configuration file."""
    for filename in ("microplastic.yaml", "data.yaml", "dataset.yaml"):
        config_path = Path(dataset_root) / filename
        if not config_path.is_file():
            continue
        with config_path.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file) or {}
        names = config.get("names")
        if isinstance(names, dict):
            names = [names[key] for key in sorted(names, key=lambda value: int(value))]
        if isinstance(names, list) and all(isinstance(name, str) for name in names):
            return names
        raise ValueError(f"{config_path} has an invalid YOLO class-name list")
    raise FileNotFoundError(f"No YOLO dataset configuration found in {dataset_root}")


def read_ground_truth_text(path: Path) -> str:
    """Read UTF-8 or legacy Windows-1252 ground-truth text."""
    try:
        return Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return Path(path).read_text(encoding="cp1252")


def list_benchmark_images(folder: Path) -> List[Path]:
    return sorted(
        (path for path in Path(folder).iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.as_posix().lower(),
    )


def find_ground_truth_file(image_path: Path) -> Optional[Path]:
    """Look next to the image, then in a YOLO dataset's ground_truth/<split> folder."""
    name = f"{image_path.stem}_groundtruth.txt"
    candidates = [image_path.parent / name]
    if image_path.parent.parent.name.lower() == "images":
        dataset_root = image_path.parent.parent.parent
        candidates.append(dataset_root / "ground_truth" / image_path.parent.name / name)
    return next((path for path in candidates if path.is_file()), None)


def load_ground_truth(
    image_path: Path, ground_truth_path: Path, image_size: Tuple[int, int]
) -> List[Dict[str, Any]]:
    """Parse ground truth, taking missing boxes from the matching YOLO label file."""
    content = read_ground_truth_text(ground_truth_path).strip()
    boxes = None
    if "Bounding Box:" not in content:
        dataset_root = image_path.parent.parent.parent
        label_path = dataset_root / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
        if label_path.is_file():
            boxes = parse_yolo_ground_truth_labels(
                label_path.read_text(encoding="utf-8-sig"),
                image_size=image_size,
                class_names=load_yolo_class_names(dataset_root),
            )
    return parse_benchmark_ground_truth(content, image_size=image_size, bbox_overrides=boxes)
