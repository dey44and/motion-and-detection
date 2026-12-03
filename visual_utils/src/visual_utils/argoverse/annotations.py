"""Argoverse 2 Sensor cuboids in the ego frame of their LiDAR sweep."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..errors import DatasetConfigurationError, DatasetIOError, DatasetValidationError
from ..models import AnnotationAlignment, AnnotationSet, AnnotationStatus, AnnotationTiming, Box3D, ClassInfo


# Native AV2 Sensor annotation categories, including the classes that are not
# included in the detection benchmark's evaluated subset.
_CLASS_NAMES = (
    "ANIMAL", "ARTICULATED_BUS", "BICYCLE", "BICYCLIST", "BOLLARD", "BOX_TRUCK", "BUS",
    "CONSTRUCTION_BARREL", "CONSTRUCTION_CONE", "DOG", "LARGE_VEHICLE", "MESSAGE_BOARD_TRAILER",
    "MOBILE_PEDESTRIAN_CROSSING_SIGN", "MOTORCYCLE", "MOTORCYCLIST", "OFFICIAL_SIGNALER", "PEDESTRIAN",
    "RAILED_VEHICLE", "REGULAR_VEHICLE", "SCHOOL_BUS", "SIGN", "STOP_SIGN", "STROLLER",
    "TRAFFIC_LIGHT_TRAILER", "TRUCK", "TRUCK_CAB", "VEHICULAR_TRAILER", "WHEELCHAIR",
    "WHEELED_DEVICE", "WHEELED_RIDER",
)
ARGO2_CLASSES = tuple(ClassInfo(name, name, name.replace("_", " ").title()) for name in _CLASS_NAMES)
_CLASS_IDS = frozenset(_CLASS_NAMES)

_CENTER = ("tx_m", "ty_m", "tz_m")
_SIZE = ("length_m", "width_m", "height_m")
_QUATERNION = ("qw", "qx", "qy", "qz")
_COLUMNS = ("timestamp_ns", "track_uuid", "category", *_CENTER, *_SIZE, *_QUATERNION)


def quaternion_rotation(values) -> np.ndarray:
    """Convert a finite scalar-first AV2 quaternion to a proper rotation."""
    q = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(q)
    if q.shape != (4,) or not np.isfinite(norm) or norm == 0:
        raise DatasetValidationError("Argoverse 2 requires a finite nonzero (w, x, y, z) quaternion.")
    w, x, y, z = q / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])


class AnnotationReader:
    """Load a log's cuboids on demand and index by exact nanosecond timestamp."""

    def __init__(self, log_path: Path):
        self.path = Path(log_path) / "annotations.feather"
        self._table = None

    def load(self, timestamp_ns: int, reference_frame_id: str, *, withheld: bool = False) -> AnnotationSet:
        if withheld:
            return AnnotationSet(reference_frame_id, AnnotationStatus.WITHHELD)
        if self._table is None and not self._read():
            return AnnotationSet(reference_frame_id)

        start = self._timestamps.searchsorted(timestamp_ns, side="left")
        stop = self._timestamps.searchsorted(timestamp_ns, side="right")
        rows = self._table.take(self._order[start:stop]).to_pylist()
        boxes = tuple(self._box(row, reference_frame_id) for row in rows)
        return AnnotationSet(
            reference_frame_id, AnnotationStatus.AVAILABLE, boxes,
            AnnotationTiming(timestamp_us=timestamp_ns // 1000, alignment=AnnotationAlignment.REFERENCE_TIME),
        )

    def _read(self) -> bool:
        try:
            from pyarrow.feather import read_table
        except ImportError as error:
            raise DatasetConfigurationError("Argoverse 2 Feather annotations require PyArrow.") from error
        try:
            table = read_table(self.path, columns=list(_COLUMNS), memory_map=True)
        except FileNotFoundError:
            return False
        except OSError as error:
            raise DatasetIOError(f"Cannot read Argoverse 2 annotations {self.path}: {error}") from error
        except (ValueError, KeyError) as error:
            raise DatasetValidationError(f"Invalid Argoverse 2 annotations {self.path}: {error}") from error

        timestamps = table["timestamp_ns"].to_numpy()
        if timestamps.dtype.kind not in "iu" or np.any(timestamps < 0):
            raise DatasetValidationError(f"Invalid Argoverse 2 annotation timestamps in {self.path}.")
        self._order = np.argsort(timestamps, kind="stable")
        self._timestamps = timestamps[self._order]
        self._table = table
        return True

    def _box(self, row, reference_frame_id: str) -> Box3D:
        track, category = row["track_uuid"], row["category"]
        if not isinstance(track, str) or not track or category not in _CLASS_IDS:
            raise DatasetValidationError(f"Invalid Argoverse 2 track or category in {self.path}: {track!r}, {category!r}.")
        return Box3D(
            annotation_id=f"{reference_frame_id}:{track}", class_id=category, instance_id=track,
            center=[row[key] for key in _CENTER], size=[row[key] for key in _SIZE],
            rotation=quaternion_rotation([row[key] for key in _QUATERNION]),
        )
