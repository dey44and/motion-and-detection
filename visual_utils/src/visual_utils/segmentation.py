"""Shared validation and raw loading for row-aligned LiDAR labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .errors import DatasetValidationError


def validate_labels(values, point_count: int, *, context: str, minimum: int = 0, maximum: int) -> np.ndarray:
    labels = np.asarray(values)
    if labels.shape != (point_count,):
        raise DatasetValidationError(
            f"{context} has label shape {labels.shape}; expected one label for each of {point_count:,} original points."
        )
    if labels.dtype.kind not in "iu" or np.any((labels < minimum) | (labels > maximum)):
        raise DatasetValidationError(f"{context} requires integer class IDs in {minimum}–{maximum}.")
    return np.frombuffer(labels.astype(np.uint8, copy=False).tobytes(), dtype=np.uint8)


def read_label_file(path: Path, point_count: int) -> np.ndarray:
    if path.stat().st_size != point_count:
        raise DatasetValidationError(f"{path.name} must contain {point_count:,} uint8 labels in the original scan order.")
    with path.open("rb") as stream:
        return np.frombuffer(stream.read(point_count + 1), dtype=np.uint8)
