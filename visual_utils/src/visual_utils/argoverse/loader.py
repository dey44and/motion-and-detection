"""Normalized Argoverse 2 Sensor Dataset loading from native Feather and JPEG."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import os
from pathlib import Path

import numpy as np

from ..dataset import DatasetLoader
from ..errors import (
    DataUnavailableError, DatasetConfigurationError, DatasetValidationError, UnknownIdentifierError,
)
from ..models import (
    CameraFrameSet, CameraObservation, CameraPose, Capability, DatasetMetadata,
    FrameInfo, Modality, PointCloudFrame, PointColors, PointTiming, ProcessingProvenance,
    SceneInfo, SensorInfo, TimingQuality,
)
from ..nuscenes.projection import CameraObservation as ColoringCamera, project_camera_rgb
from ..projection import PinholeProjection
from .annotations import ARGO2_CLASSES, AnnotationReader, quaternion_rotation
from .identifiers import frame_id as argoverse_frame_id, parse_frame_id
from .metadata import MetadataCache, directory_identity


_SOURCE = "argoverse:sensor:ego"
_SPLITS = ("train", "val", "test")
_CAMERAS = (
    ("ring_front_left", "Front left", "front_left"),
    ("ring_front_center", "Front center", "front"),
    ("ring_front_right", "Front right", "front_right"),
    ("ring_side_left", "Side left", "side_left"),
    ("ring_side_right", "Side right", "side_right"),
    ("ring_rear_left", "Rear left", "rear_left"),
    ("ring_rear_right", "Rear right", "rear_right"),
    ("stereo_front_left", "Stereo front left", "stereo_front_left"),
    ("stereo_front_right", "Stereo front right", "stereo_front_right"),
)
# A ring or stereo camera records at 20 Hz. Farther images are not synchronized.
_MAX_CAMERA_DELTA_US = 25_000
_MAX_CAMERA_DELTA_NS = _MAX_CAMERA_DELTA_US * 1000
_POINT_COLUMNS = ("x", "y", "z", "intensity", "laser_number", "offset_ns")
_POSE_COLUMNS = ("qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m")
_CAMERA_NAMES = tuple(sensor for sensor, _, _ in _CAMERAS)
_LIDAR_SUFFIXES = {".feather"}
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class _Log:
    directory: Path
    split: str
    camera_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Files:
    timestamps: tuple[int, ...]
    paths: dict[int, Path]
    cacheable: bool = True

    def nearest(self, timestamp: int) -> int | None:
        index = bisect_left(self.timestamps, timestamp)
        neighbors = self.timestamps[max(0, index - 1):index + 1]
        if not neighbors:
            return None
        closest = min(neighbors, key=lambda value: abs(value - timestamp))
        return closest if abs(closest - timestamp) <= _MAX_CAMERA_DELTA_NS else None

    def between(self, start: int, end: int) -> tuple[int, ...]:
        return self.timestamps[bisect_left(self.timestamps, start):bisect_right(self.timestamps, end)]


@dataclass(frozen=True)
class _CameraCalibration:
    intrinsics: np.ndarray
    T_ego_from_camera: np.ndarray
    width: int
    height: int


class _LogData:
    def __init__(self, log: _Log, files: dict[str, _Files]):
        self.log = log
        self.lidar = files["lidar"]
        self.cameras = {sensor: files[sensor] for sensor in log.camera_ids}
        self.frames: dict[Modality, dict[int, FrameInfo]] = {mode: {} for mode in Modality}
        self.poses: dict[int, np.ndarray] | None = None
        self.calibrations: dict[str, _CameraCalibration] | None = None
        self.annotations = AnnotationReader(log.directory)
        for timestamp in self.lidar.timestamps:
            token = argoverse_frame_id(log.directory.name, timestamp)
            modes = {Modality.POINT_CLOUD}
            if any(camera.nearest(timestamp) is not None for camera in self.cameras.values()):
                modes.add(Modality.CAMERAS)
            for mode in modes:
                listing = self.frames[mode]
                listing[timestamp] = FrameInfo(
                    frame_id=token, scene_id=log.directory.name, index=len(listing),
                    timestamp_us=timestamp // 1000, modalities=frozenset(modes),
                )


def _timed_files(directory: Path, extensions: set[str]) -> _Files:
    paths = {}
    cacheable = True
    with os.scandir(directory) as entries:
        for entry in entries:
            item = Path(entry.name)
            if item.suffix.lower() not in extensions:
                continue
            # A symlink's target can change without altering this directory.
            if entry.is_symlink():
                cacheable = False
            if not entry.is_file():
                continue
            path = directory / item
            try:
                timestamp = int(item.stem)
            except ValueError as error:
                raise DatasetValidationError(f"Invalid AV2 sensor timestamp in {path}.") from error
            if timestamp < 0 or timestamp in paths:
                raise DatasetValidationError(f"Invalid or duplicate AV2 sensor timestamp in {path}.")
            paths[timestamp] = path
    return _Files(tuple(sorted(paths)), paths, cacheable)


def _cached_files(directory, extensions, records):
    paths = {}
    for timestamp, name in records:
        item = Path(name)
        if (type(timestamp) is not int or timestamp < 0 or timestamp in paths or item.name != name
                or item.suffix.lower() not in extensions or int(item.stem) != timestamp):
            raise ValueError("Invalid cached AV2 filename.")
        paths[timestamp] = directory / item
    return _Files(tuple(sorted(paths)), paths)


def _catalog_entry(directory, previous):
    lidar = directory_identity(directory / "sensors" / "lidar")
    if lidar is None:
        return [None, None, []]
    camera_dir = directory / "sensors" / "cameras"
    cameras = directory_identity(camera_dir)
    if cameras is None:
        return [lidar, None, []]
    if (isinstance(previous, list) and len(previous) == 3 and previous[:2] == [lidar, cameras]
            and isinstance(previous[2], list)
            and previous[2] == [sensor for sensor in _CAMERA_NAMES if sensor in previous[2]]):
        return previous
    present = set()
    with os.scandir(camera_dir) as entries:
        for entry in entries:
            if entry.name in _CAMERA_NAMES:
                if entry.is_symlink():
                    # Check symlink targets on each future discovery.
                    cameras = None
                if entry.is_dir():
                    present.add(entry.name)
    return [lidar, cameras, [sensor for sensor in _CAMERA_NAMES if sensor in present]]


def _catalog_paths(splits, cached):
    if cached is not None:
        paths = {}
        for key in cached:
            split, _, name = key.partition("/")
            if split not in splits or name in {"", ".", ".."} or Path(name).name != name:
                break
            paths[key] = (split, splits[split] / name)
        else:
            return paths
    paths = {}
    for split, directory in splits.items():
        with os.scandir(directory) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False) or entry.is_symlink():
                    paths[f"{split}/{entry.name}"] = (split, Path(entry.path))
    return paths


def _catalog_signature(splits):
    return [[split, str(directory), directory_identity(directory)] for split, directory in splits.items()]


def _logs(root: Path, cache: MetadataCache | None) -> dict[str, _Log]:
    if (root / "sensor").is_dir():
        root = (root / "sensor").resolve()
    if (root / "sensors" / "lidar").is_dir():
        split = root.parent.name if root.parent.name in _SPLITS else "all"
        lidar, _, camera_ids = _catalog_entry(root, None)
        return {root.name: _Log(root, split, tuple(camera_ids))} if lidar is not None else {}
    splits = {split: root / split for split in _SPLITS if (root / split).is_dir()}
    if not splits:
        splits = {root.name if root.name in _SPLITS else "all": root}
    signature = _catalog_signature(splits) if cache is not None else None
    cached = cache.load("catalog", root, signature) if cache is not None else None
    candidates = _catalog_paths(splits, cached)
    previous = cached or {}

    def inspect(key):
        return key, _catalog_entry(candidates[key][1], previous.get(key))

    if len(candidates) < 2:
        records = dict(map(inspect, candidates))
    else:
        with ThreadPoolExecutor(max_workers=min(16, len(candidates))) as workers:
            records = dict(workers.map(inspect, candidates))
    logs = {}
    for key, (lidar, _, camera_ids) in records.items():
        if lidar is None:
            continue
        split, directory = candidates[key]
        if directory.name in logs:
            raise DatasetConfigurationError(f"Duplicate AV2 log {directory.name!r}.")
        logs[directory.name] = _Log(directory, split, tuple(camera_ids))
    if cache is not None and records != cached and signature == _catalog_signature(splits):
        cache.save("catalog", root, signature, records)
    return dict(sorted(logs.items()))


def _read_table(path: Path, columns: tuple[str, ...]):
    from pyarrow import ArrowException
    from pyarrow.feather import read_table

    try:
        table = read_table(path, columns=list(columns), memory_map=True)
    except ArrowException as error:
        raise DatasetValidationError(f"Cannot read AV2 Feather data at {path}: {error}") from error
    if any(table[column].null_count for column in columns):
        raise DatasetValidationError(f"AV2 Feather data contains null sensor fields: {path}.")
    return table


def _transform(row):
    transform = np.eye(4)
    transform[:3, :3] = quaternion_rotation(tuple(row[key] for key in _POSE_COLUMNS[:4]))
    transform[:3, 3] = tuple(row[key] for key in _POSE_COLUMNS[4:])
    if not np.isfinite(transform).all():
        raise DatasetValidationError("AV2 sensor pose contains nonfinite translation.")
    return transform


def _read_rgb(path):
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _reference(info):
    return f"{info.frame_id}:ego-reference"


def _world_arguments(info, pose):
    if pose is None:
        return {}
    return dict(
        T_world_from_reference=pose, reference_pose_timestamp_us=info.timestamp_us,
        world_frame_id=f"argoverse:{info.scene_id}:city",
    )


class ArgoverseLoader(DatasetLoader):
    """AV2 native sensor logs with synchronized camera navigation and point RGB."""

    def __init__(self, config):
        super().__init__(config)
        if config.storage_format not in {"auto", "native", "feather"}:
            raise DatasetConfigurationError("Argoverse supports native Feather sensor data.")
        if config.root is None or not config.root.is_dir():
            raise DatasetConfigurationError(f"Argoverse root is not a directory: {config.root}.")
        try:
            import pyarrow.feather  # noqa: F401
        except ImportError as error:
            raise DatasetConfigurationError(
                "Argoverse 2 requires pyarrow. Install visual-utils with the argoverse extra."
            ) from error
        metadata_cache = config.options.get("metadata_cache", True)
        if type(metadata_cache) is not bool:
            raise DatasetConfigurationError("Argoverse metadata_cache must be a boolean.")
        self._cache = MetadataCache() if metadata_cache else None
        self._logs = _logs(config.root, self._cache)
        if not self._logs:
            raise DatasetConfigurationError(f"No native AV2 sensor logs under {config.root}.")
        self._loaded: OrderedDict[str, _LogData] = OrderedDict()
        self._lidarseg = None
        if "lidarseg" in config.source_paths:
            from .lidarseg import LidarSegmentationSource

            self._lidarseg = LidarSegmentationSource(config.source_paths["lidarseg"])
        camera_ids = {sensor for log in self._logs.values() for sensor in log.camera_ids}
        capabilities = {Capability.POINT_CLOUD, Capability.BOXES_3D, Capability.POINT_TIMESTAMPS,
                        Capability.LIDAR_SEGMENTATION}
        if camera_ids:
            capabilities.update((Capability.CAMERAS, Capability.RGB_COLORING))
        sensors = [SensorInfo("lidar", Modality.POINT_CLOUD, "Combined LiDAR sweep")]
        sensors.extend(SensorInfo(sensor, Modality.CAMERAS, label, role)
                       for sensor, label, role in _CAMERAS if sensor in camera_ids)
        present = {log.split for log in self._logs.values()}
        feature_coverage = {Capability.LIDAR_SEGMENTATION: "varies"}
        if camera_ids:
            feature_coverage[Capability.RGB_COLORING] = "partial"
        self._metadata = DatasetMetadata(
            dataset_id="argoverse:av2-sensor", display_name="Argoverse 2 Sensor",
            capabilities=frozenset(capabilities), classes=ARGO2_CLASSES, sensors=tuple(sensors),
            splits=("all", *(split for split in _SPLITS if split in present)),
            release=config.release or "av2", clock_domain="av2_log_microseconds",
            feature_coverage=feature_coverage,
        )

    @property
    def metadata(self):
        return self._metadata

    @property
    def lidarseg_classes(self):
        return () if self._lidarseg is None else self._lidarseg.classes

    def _log_files(self, log):
        sensors = log.directory / "sensors"
        directories = {"lidar": (sensors / "lidar", _LIDAR_SUFFIXES)}
        directories.update({sensor: (sensors / "cameras" / sensor, _IMAGE_SUFFIXES) for sensor in log.camera_ids})
        if self._cache is None:
            return {sensor: _timed_files(path, suffixes) for sensor, (path, suffixes) in directories.items()}

        def snapshot():
            return [[sensor, directory_identity(path)] for sensor, (path, _) in directories.items()]

        source = log.directory.resolve()
        signature = snapshot()
        cached = self._cache.load("log", source, signature)
        if cached is not None and cached.keys() == directories.keys():
            try:
                return {sensor: _cached_files(path, suffixes, cached[sensor])
                        for sensor, (path, suffixes) in directories.items()}
            except (TypeError, ValueError):
                pass
        files = {sensor: _timed_files(path, suffixes) for sensor, (path, suffixes) in directories.items()}
        if all(item.cacheable for item in files.values()) and signature == snapshot():
            self._cache.save("log", source, signature, {
                sensor: [[timestamp, item.paths[timestamp].name] for timestamp in item.timestamps]
                for sensor, item in files.items()
            })
        return files

    def _index(self, scene_id):
        log = self._logs.get(scene_id)
        if log is None:
            raise UnknownIdentifierError(f"Unknown Argoverse log {scene_id!r}.")
        if scene_id not in self._loaded:
            self._loaded[scene_id] = _LogData(log, self._log_files(log))
            if len(self._loaded) > 3:
                self._loaded.popitem(last=False)
        self._loaded.move_to_end(scene_id)
        return self._loaded[scene_id]

    def _list_scenes(self, *, split):
        result = []
        for scene_id, log in self._logs.items():
            if split != "all" and log.split != split:
                continue
            data = self._loaded.get(scene_id)
            counts = {mode: len(data.frames[mode]) if data is not None else
                      None if mode == Modality.POINT_CLOUD or log.camera_ids else 0 for mode in Modality}
            result.append(SceneInfo(scene_id, scene_id, "Argoverse 2 Sensor log", counts))
        return tuple(result)

    def _list_frames(self, scene_id, *, modality):
        return tuple(self._index(scene_id).frames[modality].values())

    def _resolve(self, frame_id, modality):
        try:
            log_id, timestamp = parse_frame_id(frame_id)
            if log_id not in self._logs:
                raise ValueError
        except ValueError:
            raise UnknownIdentifierError(f"Unknown Argoverse frame {frame_id!r}.") from None
        data = self._index(log_id)
        info = data.frames[modality].get(timestamp)
        if info is None and timestamp in data.lidar.paths:
            raise DataUnavailableError(f"Argoverse frame {frame_id} has no {modality.value} observation.")
        if info is None:
            raise UnknownIdentifierError(f"Unknown Argoverse frame {frame_id!r}.")
        return data, timestamp, info

    def _poses(self, data):
        if data.poses is None:
            path = data.log.directory / "city_SE3_egovehicle.feather"
            rows = _read_table(path, ("timestamp_ns", *_POSE_COLUMNS)).to_pylist() if path.is_file() else ()
            data.poses = {row["timestamp_ns"]: _transform(row) for row in rows}
        return data.poses

    def _calibrations(self, data):
        if data.calibrations is None:
            directory = data.log.directory / "calibration"
            extrinsics_path = directory / "egovehicle_SE3_sensor.feather"
            intrinsics_path = directory / "intrinsics.feather"
            cameras = {}
            if extrinsics_path.is_file() and intrinsics_path.is_file():
                transforms = {
                    row["sensor_name"]: _transform(row)
                    for row in _read_table(extrinsics_path, ("sensor_name", *_POSE_COLUMNS)).to_pylist()
                }
                columns = ("sensor_name", "fx_px", "fy_px", "cx_px", "cy_px", "width_px", "height_px")
                for row in _read_table(intrinsics_path, columns).to_pylist():
                    sensor = row["sensor_name"]
                    if sensor in transforms:
                        intrinsics = np.array([[row["fx_px"], 0, row["cx_px"]],
                                               [0, row["fy_px"], row["cy_px"]], [0, 0, 1]])
                        cameras[sensor] = _CameraCalibration(intrinsics, transforms[sensor],
                                                             row["width_px"], row["height_px"])
            data.calibrations = cameras
        return data.calibrations

    def _annotations(self, data, timestamp, info):
        return data.annotations.load(timestamp, _reference(info), withheld=(data.log.split == "test"))

    def _load_point_cloud(self, frame_id):
        data, timestamp, info = self._resolve(frame_id, Modality.POINT_CLOUD)
        table = _read_table(data.lidar.paths[timestamp], _POINT_COLUMNS)
        values = {key: table[key].to_numpy(zero_copy_only=False) for key in _POINT_COLUMNS}
        points = np.column_stack([values.pop(key) for key in ("x", "y", "z")]).astype(np.float32)
        offsets = values["offset_ns"]
        end_ns = timestamp + (int(offsets.max()) if len(offsets) else 0)
        return PointCloudFrame(
            info, _SOURCE, _reference(info), points, self._annotations(data, timestamp, info),
            attributes=values, scan_start_us=timestamp // 1000, scan_end_us=end_ns // 1000,
            **_world_arguments(info, self._poses(data).get(timestamp)),
        )

    def _load_cameras(self, frame_id):
        data, timestamp, info = self._resolve(frame_id, Modality.CAMERAS)
        poses = self._poses(data)
        reference_pose = poses.get(timestamp)
        inverse_pose = None if reference_pose is None else np.linalg.inv(reference_pose)
        calibration = self._calibrations(data)
        cameras = []
        for sensor, timeline in data.cameras.items():
            capture = timeline.nearest(timestamp)
            if capture is None:
                continue
            image = _read_rgb(timeline.paths[capture])
            camera = calibration.get(sensor)
            mount = None
            has_pose = capture in poses
            if camera is not None:
                if image.shape[:2] != (camera.height, camera.width):
                    raise DatasetValidationError(f"AV2 image dimensions differ from calibration: {timeline.paths[capture]}.")
                if capture == timestamp:
                    mount = camera.T_ego_from_camera
                elif inverse_pose is not None and has_pose:
                    mount = inverse_pose @ poses[capture] @ camera.T_ego_from_camera
            cameras.append(CameraObservation(
                sensor, image, timestamp_us=capture // 1000, timestamp_kind="camera_capture",
                pose_timestamp_us=capture // 1000 if has_pose else None,
                intrinsics=None if camera is None else camera.intrinsics,
                T_reference_from_camera=mount,
                projection_model=None if mount is None else PinholeProjection(camera.intrinsics, mount),
            ))
        return CameraFrameSet(info, _SOURCE, _reference(info), tuple(cameras),
                              self._annotations(data, timestamp, info), **_world_arguments(info, reference_pose))

    def _camera_rig(self, frame):
        if frame.source_id != _SOURCE or frame.info.scene_id not in self._logs:
            return ()
        data = self._index(frame.info.scene_id)
        calibrations = self._calibrations(data)
        result = []
        for sensor in data.cameras:
            camera = calibrations.get(sensor)
            if camera is None:
                continue
            transform = camera.T_ego_from_camera
            corners = np.array([[0, 0, 1], [camera.width, 0, 1],
                                [camera.width, camera.height, 1], [0, camera.height, 1]])
            rays = corners @ np.linalg.inv(camera.intrinsics).T @ transform[:3, :3].T
            result.append(CameraPose(sensor, transform[:3, 3], transform[:3, 2], rays))
        return tuple(result)

    def _prepare_point_cloud(self, frame, *, request):
        data, timestamp, info = self._resolve(frame.info.frame_id, Modality.POINT_CLOUD)
        if frame.source_id != _SOURCE or frame.reference_frame_id != _reference(info) or "offset_ns" not in frame.attributes:
            raise DatasetValidationError("AV2 point preparation requires the native ego-frame rows.")
        times_ns = timestamp + frame.attributes["offset_ns"].astype(np.int64)
        times_us = times_ns // 1000
        changes = {}
        if request.timestamps and frame.timing is None:
            changes["timing"] = PointTiming(
                times_us, np.ones(len(times_us), dtype=bool), TimingQuality.RECORDED,
                ProcessingProvenance("argoverse.native_point_offsets", (_SOURCE,)),
            )
        if request.rgb and frame.rgb is None:
            changes["rgb"] = self._colorize(frame, data, timestamp, times_us)
        return replace(frame, **changes)

    def _colorize(self, frame, data, timestamp, times_us):
        poses = self._poses(data)
        pose = poses.get(timestamp)
        if pose is None:
            raise DataUnavailableError(f"AV2 LiDAR reference pose is unavailable for {frame.info.frame_id}.")
        calibration = self._calibrations(data)
        start = int(times_us.min()) * 1000 if len(times_us) else timestamp
        end = int(times_us.max()) * 1000 + 999 if len(times_us) else timestamp
        observations = []
        for sensor, timeline in data.cameras.items():
            camera = calibration.get(sensor)
            if camera is None:
                continue
            for capture in timeline.between(start - _MAX_CAMERA_DELTA_NS, end + _MAX_CAMERA_DELTA_NS):
                if capture in poses:
                    observations.append(ColoringCamera(sensor, capture // 1000, timeline.paths[capture],
                        camera.intrinsics, poses[capture] @ camera.T_ego_from_camera, camera.width, camera.height))
        if not observations:
            raise DataUnavailableError(f"No time-compatible calibrated AV2 camera images for {frame.info.frame_id}.")
        world_points = frame.points @ pose[:3, :3].T + pose[:3, 3]
        values, valid = project_camera_rgb(world_points, times_us, observations, max_time_delta_us=_MAX_CAMERA_DELTA_US)
        return PointColors(values.astype(np.float32), valid, ProcessingProvenance(
            "argoverse.calibrated_nearest_camera_rgb", (_SOURCE,),
            ("Sweep rows already use the LiDAR-reference ego pose.",
             "Nearest exposure uses the recorded point time; moving objects and sparse occlusion are approximate."),
        ))

    def _lidar_scan_token(self, frame_id):
        _, _, info = self._resolve(frame_id, Modality.POINT_CLOUD)
        return info.frame_id

    def _load_lidarseg_ground_truth(self, frame):
        if self._lidarseg is None:
            raise DataUnavailableError("Argoverse 2 Sensor does not include pointwise labels. Configure a lidarseg manifest.")
        if frame.source_id != _SOURCE:
            raise DatasetValidationError("AV2 segmentation labels require the original LiDAR rows.")
        return self._lidarseg.load(self._lidar_scan_token(frame.info.frame_id), len(frame.points))

    def _close(self):
        self._loaded.clear()
