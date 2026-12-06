"""Persistent AV2 sensor file timelines and their source invalidation."""

from contextlib import closing
import sqlite3

from PIL import Image
import pytest

from visual_utils import DatasetConfig, DatasetConfigurationError, Modality, create_loader
from visual_utils.argoverse.identifiers import frame_id


FIRST = 315_967_376_859_506_000
SECOND = FIRST + 100_000_000
THIRD = FIRST + 200_000_000
CAPTURE = SECOND + 5_000_000
SENSOR = "ring_front_center"


def _new_log(root, split, identifier):
    log = root / split / identifier
    lidar = log / "sensors" / "lidar"
    lidar.mkdir(parents=True)
    for timestamp in (FIRST, SECOND):
        (lidar / f"{timestamp}.feather").touch()
    return log


def _image(log, timestamp, suffix, color):
    camera = log / "sensors" / "cameras" / SENSOR
    camera.mkdir(parents=True, exist_ok=True)
    path = camera / f"{timestamp}.{suffix}"
    Image.new("RGB", (6, 4), color).save(path)
    return path


@pytest.fixture
def sensor_root(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.feather")
    root = tmp_path / "av2 data" / "sensor"
    cache = tmp_path / "local cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    _image(_new_log(root, "train", "training-log"), CAPTURE, "jpg", (10, 20, 30))
    _image(_new_log(root, "val", "validation-log"), FIRST, "jpeg", (40, 50, 60))
    return root, cache


def _catalog(loader):
    observations = []
    for split in ("train", "val"):
        for scene in loader.list_scenes(split=split):
            observations.append((split, scene.scene_id, tuple(
                loader.list_frames(scene.scene_id, modality=mode) for mode in Modality
            )))
    return loader.metadata, observations


def test_default_cache_matches_uncached_timelines_and_is_reused(sensor_root, monkeypatch):
    from visual_utils.argoverse import loader as backend

    root, cache = sensor_root
    with create_loader("argoverse", DatasetConfig(root=root, options={"metadata_cache": False})) as uncached:
        expected = _catalog(uncached)
    assert not list(cache.rglob("*.sqlite3"))

    with create_loader("argoverse", DatasetConfig(root=root)) as cold:
        assert _catalog(cold) == expected
    assert list(cache.rglob("*.sqlite3"))

    def forbid(*args, **kwargs):
        pytest.fail("A warm loader must reuse cached sensor timelines.")

    monkeypatch.setattr(backend, "_timed_files", forbid)
    with create_loader("argoverse", DatasetConfig(root=root)) as warm:
        assert _catalog(warm) == expected


def test_opt_out_ignores_an_existing_cache(sensor_root, monkeypatch):
    from visual_utils.argoverse import loader as backend

    root, cache = sensor_root
    with create_loader("argoverse", DatasetConfig(root=root)) as cached:
        expected = _catalog(cached)
    previous = {path: path.stat().st_mtime_ns for path in cache.rglob("*.sqlite3")}
    scan, scanned = backend._timed_files, []

    def observe(directory, extensions):
        scanned.append(directory)
        return scan(directory, extensions)

    monkeypatch.setattr(backend, "_timed_files", observe)
    with create_loader("argoverse", DatasetConfig(root=root, options={"metadata_cache": False})) as uncached:
        assert _catalog(uncached) == expected
    assert scanned
    assert previous and {path: path.stat().st_mtime_ns for path in cache.rglob("*.sqlite3")} == previous


def test_metadata_cache_option_requires_boolean(sensor_root):
    root, _ = sensor_root
    with pytest.raises(DatasetConfigurationError, match="metadata_cache.*boolean"):
        create_loader("argoverse", DatasetConfig(root=root, options={"metadata_cache": "false"}))


def test_cache_refreshes_added_and_removed_sweeps(sensor_root):
    root, _ = sensor_root
    scene = "training-log"
    config = DatasetConfig(root=root)
    with create_loader("argoverse", config) as initial:
        assert [info.frame_id for info in initial.list_frames(scene, modality=Modality.POINT_CLOUD)] == [
            frame_id(scene, FIRST), frame_id(scene, SECOND),
        ]

    lidar = root / "train" / scene / "sensors" / "lidar"
    (lidar / f"{FIRST}.feather").unlink()
    (lidar / f"{THIRD}.feather").touch()
    with create_loader("argoverse", config) as refreshed:
        frames = refreshed.list_frames(scene, modality=Modality.POINT_CLOUD)
        assert [(info.frame_id, info.index, info.timestamp_us) for info in frames] == [
            (frame_id(scene, SECOND), 0, SECOND // 1000), (frame_id(scene, THIRD), 1, THIRD // 1000),
        ]


def test_cache_refreshes_a_camera_file_extension(sensor_root):
    root, _ = sensor_root
    scene = "training-log"
    identifier = frame_id(scene, SECOND)
    config = DatasetConfig(root=root)
    with create_loader("argoverse", config) as initial:
        camera, = initial.load_cameras(identifier).cameras
        assert camera.image.shape == (4, 6, 3)

    log = root / "train" / scene
    (log / "sensors" / "cameras" / SENSOR / f"{CAPTURE}.jpg").unlink()
    _image(log, CAPTURE, "png", (250, 11, 72))
    with create_loader("argoverse", config) as refreshed:
        camera, = refreshed.load_cameras(identifier).cameras
        assert tuple(camera.image[0, 0]) == (250, 11, 72)


def test_cache_refreshes_scene_membership(sensor_root):
    root, _ = sensor_root
    config = DatasetConfig(root=root)
    with create_loader("argoverse", config) as initial:
        assert [entry.scene_id for entry in initial.list_scenes(split="train")] == ["training-log"]

    _new_log(root, "train", "added-log")
    (root / "val" / "validation-log").rename(root / "val" / "renamed-log")
    with create_loader("argoverse", config) as refreshed:
        assert [entry.scene_id for entry in refreshed.list_scenes(split="train")] == ["added-log", "training-log"]
        assert [entry.scene_id for entry in refreshed.list_scenes(split="val")] == ["renamed-log"]


def test_corrupt_cache_is_rebuilt_from_sensor_directories(sensor_root):
    root, cache = sensor_root
    config = DatasetConfig(root=root)
    with create_loader("argoverse", config) as initial:
        expected = _catalog(initial)
    indexes = list(cache.rglob("*.sqlite3"))
    assert indexes
    for path in indexes:
        path.write_bytes(b"corrupt AV2 index")

    with create_loader("argoverse", config) as reopened:
        assert _catalog(reopened) == expected
    for path in indexes:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)


def test_unavailable_cache_location_falls_back_to_sensor_directories(sensor_root, monkeypatch):
    root, cache = sensor_root
    cache.touch()
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    with create_loader("argoverse", DatasetConfig(root=root)) as loader:
        frames = loader.list_frames("training-log", modality=Modality.POINT_CLOUD)
        assert [info.frame_id for info in frames] == [frame_id("training-log", FIRST), frame_id("training-log", SECOND)]
