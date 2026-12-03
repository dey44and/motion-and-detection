"""An explicit scan-to-label manifest for Argoverse 2 semantic overlays."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..errors import DataUnavailableError, DatasetIOError, DatasetValidationError
from ..models import LidarSegmentation
from ..segmentation import read_label_file, validate_labels
from .identifiers import parse_frame_id


FORMAT = "argoverse_lidarseg"


def _read_manifest(path):
    try:
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream)
    except OSError as error:
        raise DatasetIOError(f"Cannot read Argoverse 2 LiDAR segmentation manifest {path}: {error}") from error
    except ValueError as error:
        raise DatasetValidationError(f"Invalid Argoverse 2 LiDAR segmentation manifest {path}: {error}") from error
    if not isinstance(document, dict):
        raise DatasetValidationError("Argoverse 2 LiDAR segmentation manifest must be a JSON object.")
    for key, value in (("format", FORMAT), ("schema_version", 1), ("point_order", "original_lidar_scan")):
        if type(document.get(key)) is not type(value) or document[key] != value:
            raise DatasetValidationError(f"Argoverse 2 LiDAR segmentation manifest requires {key}={value!r}.")
    return document


def _class_palette(records):
    if not isinstance(records, list) or not 1 <= len(records) <= 256:
        raise DatasetValidationError("LiDAR segmentation manifest requires 1–256 classes with IDs starting at 0.")
    palette = []
    for identifier, record in enumerate(records):
        if not isinstance(record, dict) or type(record.get("id")) is not int or record["id"] != identifier:
            raise DatasetValidationError(f"Expected contiguous LiDAR segmentation class ID {identifier}.")
        name, color = record.get("name"), record.get("color")
        if (not isinstance(name, str) or not name.strip() or not isinstance(color, list) or len(color) != 3
                or any(type(component) is not int or not 0 <= component <= 255 for component in color)):
            raise DatasetValidationError(f"LiDAR segmentation class {identifier} needs a name and a byte RGB color.")
        palette.append((name, tuple(color)))
    return tuple(palette)


def _frame_paths(path, entries):
    if not isinstance(entries, dict) or not entries:
        raise DatasetValidationError("LiDAR segmentation manifest needs a nonempty frames mapping.")
    frames = {}
    for token, label_path in entries.items():
        try:
            parse_frame_id(token)
        except ValueError as error:
            raise DatasetValidationError(f"Invalid LiDAR segmentation scan token {token!r}: {error}") from error
        if not isinstance(label_path, str) or not label_path.strip() or Path(label_path).suffix.lower() not in {".bin", ".npy"}:
            raise DatasetValidationError(f"LiDAR labels for {token} must refer to a .bin or .npy file.")
        frames[token] = path.parent / label_path
    return MappingProxyType(frames)


def read_labels(path: Path, point_count: int, class_count: int) -> np.ndarray:
    """Read raw bytes or a NumPy integer vector without changing point order."""
    try:
        if path.suffix.lower() == ".bin":
            values = read_label_file(path, point_count)
        else:
            with path.open("rb") as stream:
                values = np.load(stream, allow_pickle=False)
                if not isinstance(values, np.ndarray):
                    values.close()
                    raise DatasetValidationError(f"Expected a single NumPy array in {path}.")
    except FileNotFoundError as error:
        raise DataUnavailableError(f"LiDAR labels are missing for {path.name}.") from error
    except OSError as error:
        raise DatasetIOError(f"Cannot read LiDAR labels {path}: {error}") from error
    except DatasetValidationError:
        raise
    except (ValueError, EOFError) as error:
        raise DatasetValidationError(f"Invalid LiDAR labels {path}: {error}") from error
    return validate_labels(values, point_count, maximum=class_count - 1, context=f"LiDAR labels in {path.name}")


class LidarSegmentationSource:
    """Optional point labels keyed by the exact AV2 log and native scan time."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        manifest = _read_manifest(self.path)
        self.classes = _class_palette(manifest.get("classes"))
        self.frames = _frame_paths(self.path, manifest.get("frames"))
        optional_names = {}
        for key in ("name", "split", "dataset_version"):
            value = manifest.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise DatasetValidationError(f"LiDAR segmentation manifest {key} must be a nonempty string.")
            optional_names[key] = value
        self.name = optional_names["name"] or self.path.stem
        self.split = optional_names["split"]
        self.release = optional_names["dataset_version"]

    def load(self, scan_token: str, point_count: int) -> LidarSegmentation:
        path = self.frames.get(scan_token)
        if path is None:
            raise DataUnavailableError(f"This manifest has no LiDAR labels for scan {scan_token}.")
        labels = read_labels(path, point_count, len(self.classes))
        return LidarSegmentation(scan_token, labels, labels)
