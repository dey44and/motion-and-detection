import json

import numpy as np
import pytest
from PIL import Image

from visual_utils import DatasetConfig
from visual_utils.argoverse.identifiers import frame_id
from visual_utils.argoverse.loader import ArgoverseLoader
from visual_utils.errors import DataUnavailableError, UnknownIdentifierError
from visual_utils.models import AnnotationStatus, Capability, Modality, PointCloudPreparation, TimingQuality


@pytest.fixture
def sensor_log(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    feather = pytest.importorskip("pyarrow.feather")
    directory = tmp_path / "sensor" / "train" / "test-log"
    lidar_dir = directory / "sensors" / "lidar"
    camera_dir = directory / "sensors" / "cameras" / "ring_front_center"
    calibration = directory / "calibration"
    for path in (lidar_dir, camera_dir, calibration):
        path.mkdir(parents=True)

    def write(path, **columns):
        feather.write_feather(arrow.table(columns), path)

    start = 100_000_000_000
    expected_points = np.array([[-0.5, 0, 3], [0.5, 0, 3], [0, 0, -3]], dtype=np.float32)
    for timestamp in (start, start + 100_000_000):
        write(lidar_dir / f"{timestamp}.feather", x=expected_points[:, 0], y=expected_points[:, 1],
              z=expected_points[:, 2], intensity=[10, 20, 30], laser_number=[2, 4, 33],
              offset_ns=[0, 50_000_000, 55_000_000])
    for timestamp, color in ((start + 5_000_000, (255, 0, 0)), (start + 55_000_000, (0, 0, 255))):
        Image.new("RGB", (8, 8), color).save(camera_dir / f"{timestamp}.png")
    identity = dict(qw=[1.0], qx=[0.0], qy=[0.0], qz=[0.0], tx_m=[0.0], ty_m=[0.0], tz_m=[0.0])
    write(calibration / "egovehicle_SE3_sensor.feather", sensor_name=["ring_front_center"], **identity)
    write(calibration / "intrinsics.feather", sensor_name=["ring_front_center"], fx_px=[4.0],
          fy_px=[4.0], cx_px=[3.5], cy_px=[3.5], width_px=[8], height_px=[8])
    write(directory / "city_SE3_egovehicle.feather", timestamp_ns=[start, start + 5_000_000, start + 55_000_000],
          qw=[1.0] * 3, qx=[0.0] * 3, qy=[0.0] * 3, qz=[0.0] * 3,
          tx_m=[12.0, 12.5, 12.75], ty_m=[3.0] * 3, tz_m=[2.0] * 3)
    write(directory / "annotations.feather", timestamp_ns=[start], track_uuid=["track"],
          category=["REGULAR_VEHICLE"], length_m=[2.0], width_m=[1.5], height_m=[1.0],
          num_interior_pts=[2], **{**identity, "tz_m": [3.0]})
    return directory, start, expected_points


@pytest.mark.parametrize("parent_level", [0, 1, 2, 3])
def test_native_catalog_accepts_av2_sensor_split_and_log_roots(sensor_log, parent_level):
    directory, start, _ = sensor_log
    root = directory
    for _ in range(parent_level):
        root = root.parent
    with ArgoverseLoader(DatasetConfig(root=root)) as loader:
        assert loader.metadata.splits == ("all", "train")
        assert Capability.RGB_COLORING in loader.metadata.capabilities
        assert len(loader.list_scenes(split="train")) == 1
        scene = loader.list_scenes()[0]
        clouds = loader.list_frames(scene.scene_id, modality=Modality.POINT_CLOUD)
        cameras = loader.list_frames(scene.scene_id, modality=Modality.CAMERAS)
        assert [item.frame_id for item in clouds] == [frame_id("test-log", start),
                                                     frame_id("test-log", start + 100_000_000)]
        assert [item.frame_id for item in cameras] == [clouds[0].frame_id]
        assert cameras[0].index == 0
        with pytest.raises(DataUnavailableError, match="no cameras observation"):
            loader.load_cameras(clouds[1].frame_id)
        with pytest.raises(UnknownIdentifierError):
            loader.load_point_cloud(frame_id("test-log", start + 1))


def test_native_geometry_annotations_camera_pose_and_point_rgb(sensor_log):
    directory, start, expected_points = sensor_log
    identifier = frame_id("test-log", start)
    with ArgoverseLoader(DatasetConfig(root=directory)) as loader:
        cloud = loader.load_point_cloud(identifier)
        np.testing.assert_array_equal(cloud.points, expected_points)
        np.testing.assert_array_equal(cloud.attributes["intensity"], [10, 20, 30])
        assert cloud.annotations.status == AnnotationStatus.AVAILABLE
        assert cloud.annotations.boxes[0].instance_id == "track"
        assert cloud.annotations.boxes[0].class_id == "REGULAR_VEHICLE"
        assert cloud.annotations.timing.timestamp_us == start // 1000
        assert cloud.info.timestamp_us == start // 1000
        np.testing.assert_array_equal(cloud.T_world_from_reference[:3, 3], [12, 3, 2])
        cameras = loader.load_cameras(identifier)
        assert cameras.reference_frame_id == cloud.reference_frame_id
        assert cameras.annotations.boxes[0].annotation_id == cloud.annotations.boxes[0].annotation_id
        visible, = cameras.cameras
        assert visible.timestamp_us == (start + 5_000_000) // 1000
        np.testing.assert_array_equal(visible.T_reference_from_camera[:3, 3], [0.5, 0, 0])
        projection = visible.projection_model.project_reference(cloud.points)
        assert projection.valid_mask.tolist() == [True, True, False]
        rgb = loader.prepare_point_cloud(cloud, request=PointCloudPreparation(rgb=True, timestamps=True))
        np.testing.assert_array_equal(rgb.points, expected_points)
        np.testing.assert_array_equal(rgb.rgb.valid_mask, [True, True, False])
        np.testing.assert_array_equal(rgb.rgb.values[:2], [[1, 0, 0], [0, 0, 1]])
        assert rgb.timing.quality == TimingQuality.RECORDED
        np.testing.assert_array_equal(rgb.timing.timestamps_us, start // 1000 + np.array([0, 50_000, 55_000]))
        camera_marker, = loader.camera_rig(cloud)
        np.testing.assert_array_equal(camera_marker.forward, [0, 0, 1])
        assert loader.lidar_scan_token(identifier) == identifier
        with pytest.raises(DataUnavailableError, match="pointwise labels"):
            loader.load_lidarseg_ground_truth(cloud)


def test_native_segmentation_sidecar_uses_exact_scan_and_point_order(sensor_log, tmp_path):
    directory, start, _ = sensor_log
    identifier = frame_id("test-log", start)
    labels = [1, 0, 1]
    np.save(tmp_path / "labels.npy", np.array(labels, dtype=np.uint8))
    manifest = tmp_path / "segmentation.json"
    manifest.write_text(json.dumps({
        "format": "argoverse_lidarseg",
        "schema_version": 1,
        "point_order": "original_lidar_scan",
        "classes": [
            {"id": 0, "name": "Unlabeled", "color": [0, 0, 0]},
            {"id": 1, "name": "Vehicle", "color": [173, 101, 34]},
        ],
        "frames": {identifier: "labels.npy"},
    }))
    with ArgoverseLoader(DatasetConfig(root=directory, source_paths={"lidarseg": manifest})) as loader:
        cloud = loader.load_point_cloud(identifier)
        segmentation = loader.load_lidarseg_ground_truth(cloud)
        assert segmentation.scan_token == identifier
        assert loader.lidarseg_classes[1] == ("Vehicle", (173, 101, 34))
        np.testing.assert_array_equal(segmentation.labels, labels)
        another_scan = loader.load_point_cloud(frame_id("test-log", start + 100_000_000))
        with pytest.raises(DataUnavailableError, match="no LiDAR labels for scan"):
            loader.load_lidarseg_ground_truth(another_scan)
