"""Exact scan identities for Argoverse 2 cuboids and per-point labels."""

import json

import numpy as np
import pytest

from visual_utils import AnnotationAlignment, AnnotationStatus, DataUnavailableError, DatasetValidationError
from visual_utils.argoverse.annotations import AnnotationReader
from visual_utils.argoverse.lidarseg import LidarSegmentationSource


def test_native_boxes_use_exact_nanosecond_and_full_quaternion(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    feather = pytest.importorskip("pyarrow.feather")
    timestamp = 315967376859506000
    rows = [
        {"timestamp_ns": time, "track_uuid": f"track-{index}", "category": "REGULAR_VEHICLE",
         "length_m": 5.0, "width_m": 2.0, "height_m": 1.8,
         "tx_m": index + 10, "ty_m": 2.0, "tz_m": 1.0,
         "qw": np.sqrt(0.5), "qx": np.sqrt(0.5), "qy": 0.0, "qz": 0.0}
        for index, time in enumerate((timestamp + 1, timestamp))
    ]
    feather.write_feather(arrow.Table.from_pylist(rows), tmp_path / "annotations.feather")
    reader = AnnotationReader(tmp_path)
    result = reader.load(timestamp, "ego")
    assert result.status == AnnotationStatus.AVAILABLE
    assert result.timing.alignment == AnnotationAlignment.REFERENCE_TIME
    assert result.timing.timestamp_us == timestamp // 1000
    (box,) = result.boxes
    assert (box.instance_id, box.class_id) == ("track-1", "REGULAR_VEHICLE")
    np.testing.assert_array_equal(box.center, [11.0, 2.0, 1.0])
    np.testing.assert_array_equal(box.size, [5.0, 2.0, 1.8])
    np.testing.assert_allclose(box.rotation @ [0, 1, 0], [0, 0, 1], atol=1e-12)
    assert reader.load(timestamp + 2, "ego").boxes == ()
    assert reader.load(timestamp, "ego", withheld=True).status == AnnotationStatus.WITHHELD
    assert AnnotationReader(tmp_path / "missing").load(timestamp, "ego").status == AnnotationStatus.NOT_PROVIDED


@pytest.mark.parametrize("suffix", [".bin", ".npy"])
def test_label_manifest_preserves_rows_and_validates_counts_and_classes(tmp_path, suffix):
    token = "argoverse:scene:315967376859506000"
    label_file = tmp_path / f"labels{suffix}"
    labels = [1, 0, 1]
    if suffix == ".bin":
        label_file.write_bytes(bytes(labels))
    else:
        np.save(label_file, np.array(labels, dtype=np.int16))
    manifest = tmp_path / "segments.json"
    manifest.write_text(json.dumps({
        "format": "argoverse_lidarseg", "schema_version": 1, "point_order": "original_lidar_scan",
        "classes": [{"id": 0, "name": "unlabeled", "color": [50, 50, 50]},
                    {"id": 1, "name": "road", "color": [100, 150, 200]}],
        "frames": {token: label_file.name},
    }))

    source = LidarSegmentationSource(manifest)
    result = source.load(token, len(labels))
    assert result.scan_token == token
    assert result.labels.dtype == np.uint8 and not result.labels.flags.writeable
    np.testing.assert_array_equal(result.labels, labels)
    with pytest.raises(DataUnavailableError, match="no LiDAR labels"):
        source.load("argoverse:scene:315967376859506001", len(labels))
    with pytest.raises(DatasetValidationError, match="4 uint8 labels|expected one label"):
        source.load(token, 4)
    if suffix == ".bin":
        label_file.write_bytes(bytes([1, 2, 1]))
    else:
        np.save(label_file, np.array([1, -1, 1]))
    with pytest.raises(DatasetValidationError, match="integer class IDs"):
        source.load(token, len(labels))
