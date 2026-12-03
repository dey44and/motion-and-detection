"""AV2 detections use complete timestamps and group globally ranked rows by sweep."""

from io import BytesIO
import pickle

import numpy as np
import pytest

from threedviz.detection.predictions import PredictionError, open_predictions
from visual_utils.numpy_pickle import RestrictedNumpyUnpickler


def write_predictions(path, rows):
    pa = pytest.importorskip("pyarrow")
    feather = pytest.importorskip("pyarrow.feather")
    feather.write_feather(pa.Table.from_pylist(rows), path)


def detection(timestamp, category, score, *, log_id="log-a"):
    return {
        "log_id": log_id, "timestamp_ns": timestamp, "category": category,
        "tx_m": 5., "ty_m": 1., "tz_m": 0.5,
        "length_m": 4., "width_m": 2., "height_m": 1.5,
        "qw": 2., "qx": 0., "qy": 0., "qz": 0., "score": score,
    }


def test_argoverse_feather_groups_rows_by_log_and_exact_timestamp(tmp_path):
    earlier = 315_968_867_659_956_000
    later = earlier + 1
    path = tmp_path / "detections.feather"
    write_predictions(path, [
        detection(later, "PEDESTRIAN", .9),
        detection(earlier, "REGULAR_VEHICLE", .8),
        detection(earlier, "BOLLARD", .7, log_id="log-b"),
        detection(later, "REGULAR_VEHICLE", .6),
    ])

    with open_predictions(path, cache_dir=tmp_path) as source:
        assert source.info.format == "argoverse_feather"
        assert source.info.coordinate_frame == "lidar"
        assert len(source.frame_tokens) == 3
        result = source.get_frame(f"argoverse:log-a:{later}")
        assert [row.box.class_id for row in result.detections] == ["PEDESTRIAN", "REGULAR_VEHICLE"]
        assert [row.score for row in result.detections] == [.9, .6]
        assert result.detections[0].box.center.tolist() == [5., 1., 0.5]
        assert result.detections[0].box.size.tolist() == [4., 2., 1.5]
        assert source.get_frame(f"argoverse:log-b:{earlier}").detections[0].box.class_id == "BOLLARD"


def test_argoverse_feather_rejects_an_invalid_timestamp_without_publishing(tmp_path):
    path = tmp_path / "detections.feather"
    write_predictions(path, [detection(10.5, "REGULAR_VEHICLE", .8)])
    with pytest.raises(PredictionError, match="integer in nanoseconds"):
        open_predictions(path, cache_dir=tmp_path)
    assert not list(tmp_path.glob("*.sqlite3*"))


def test_numpy_predictions_remain_readable_after_feather_import(tmp_path):
    path = tmp_path / "detections.feather"
    write_predictions(path, [detection(10, "REGULAR_VEHICLE", .8)])
    with open_predictions(path, cache_dir=tmp_path):
        points = np.arange(6).reshape(2, 3)
        saved = BytesIO(pickle.dumps(points, protocol=5))
        np.testing.assert_array_equal(RestrictedNumpyUnpickler(saved).load(), points)
