# Visualization architecture

`visual_utils` adapts native datasets to shared sensor records. `3dviz` serves
those records to a local browser workspace for point clouds, detections, LiDAR
segmentation, and camera review. Detection and segmentation predictions attach
to the current frame through their own sources.

**[Viewer overview](../viz_tools/README.md)** ·
**[Dataset interface](../visual_utils/docs/loader_contract.md)** ·
**[Native dataset readers](../visual_utils/docs/dataset_readers.md)** ·
**[Custom dataset tutorial](../visual_utils/docs/custom_datasets.md)**

```text
Argoverse 2 Sensor / nuScenes / Waymo / custom storage
                         |
              visual_utils.DatasetLoader
                         |
               shared sensor records       prediction exports
                            \                /
                             threedviz.web
                                   |
                          TypeScript / WebGL
```

## Understand the code structure

| Component | Responsibility |
| --- | --- |
| `visual_utils.dataset`, `visual_utils.models` | Synchronous loader interface and validated records for scenes, clouds, cameras, cuboids, and pointwise labels. |
| `visual_utils.argoverse`, `visual_utils.nuscenes`, `visual_utils.waymo` | Native storage, frame identity, calibration, sensor pairing, ground truth, and optional point preparation. |
| `visual_utils.config`, `visual_utils.registry` | Dataset configuration and provider registration. |
| `visual_utils.projection`, `visual_utils.box_projection` | Pinhole projection, cuboid projection, and image clipping. |
| `threedviz.web` | Loopback HTTP server, per-tab jobs, frame and camera transport, and segmentation review. |
| `threedviz.detection` | Prediction readers, coordinate normalization, filters, and BEV NMS. |
| `threedviz.processing` | Shared box geometry and point color palettes. |
| `viz_tools/3dviz/web_frontend` | TypeScript and Three.js rendering, session client, interactive controls, and preset import and export. The Python package bundles the built assets. |

For detailed information about the dataset readers:
[Native dataset readers](../visual_utils/docs/dataset_readers.md)

## Follow a frame through the code

1. `3dviz` starts the local server. On connect, the session constructs a
   `DatasetLoader` from `DatasetConfig`, reads provider capabilities, and lists
   scenes and frames for the chosen split.
2. The session worker reads the selected `PointCloudFrame` and requests optional
   preparation when the active display needs it. Each tab has one worker that
   serializes loader access. A successful frame load commits a new revision. A
   failed load leaves the prior frame available.
3. The browser polls job status and fetches the committed frame packet. A JSON
   header describes the origin and ground-truth cuboids. Binary arrays carry
   rebased point positions, distances, and optional RGB values and validity
   masks. The browser checks the revision before using the results.
4. Detection and segmentation jobs update overlays against that frame revision.
   Detection filters update the retained boxes, including the predictions shown
   on camera images. LiDAR labels are transferred separately and matched to the
   original scan and point order. The frame packet and 3D viewpoint are reused.

`DatasetLoader` checks lifecycle, splits, and capabilities, and the data provider owns
catalog preparation, sensor reads, calibration, and scan identity. Display
groups supply labels and styles while the records retain their native class IDs.
[Loader contract](../visual_utils/docs/loader_contract.md) ·
[Prediction contract](../viz_tools/3dviz/docs/prediction_contract.md)

## Camera previews and overlays

`camera_rig(frame)` returns calibrated mounts and image corner rays in the
cloud's reference. After the frame loads, the browser requests thumbnails to
texture the clickable camera frusta. Clicking one opens the current frame's
camera review with that view selected.

The server projects camera-native ground truth and the retained predictions.
The browser fetches full-size JPEGs for the review. For optional LiDAR
overlays, the server aligns the baseline cloud to the camera set's declared
reference and projects it through each camera's model. Projected `(u, v)`
coordinates retain original point row IDs so the browser can apply the chosen
palette or semantic labels.
[Camera review guide](../viz_tools/3dviz/README.md#camera-images)

3D Camera RGB is a separate point preparation step. nuScenes and AV2 compute
image coordinates from calibration and time-specific poses. Native Waymo RGB
uses the dataset's per-return pixel associations, while its 2D overlay evaluates
the camera's distortion and rolling-shutter model. The popup's Camera RGB
palette reuses the color assigned to each point.
[Native reader details](../visual_utils/docs/dataset_readers.md)

The shared projector clips pinhole cuboids against the near plane and image
bounds. Nonlinear camera models approximate curved edges by sampling. Camera
exposure, pose, and annotation timestamps remain separate. Moving objects can
shift between those times, and projected points or edges can pass behind objects
visible in the image.

## Metadata and result caches

| Source | Cached metadata |
| --- | --- |
| Argoverse 2 Sensor | The default local SQLite cache stores the discovered log catalog and each log's LiDAR and camera file timeline. The loader revalidates source directories and builds a missing timeline on first access. |
| nuScenes | Local SQLite indexes sample data, ego poses, and annotations. The first build streams the native JSON tables. The index is enabled by default for `v1.0-trainval` and `v1.0-test`. |
| Detection exports | Result indexes are maintained separately and keyed by export identity. `3dviz --cache-dir` controls these indexes. |

The AV2 and nuScenes indexes live under `$XDG_CACHE_HOME/visual-utils` or
`~/.cache/visual-utils`. Set `options.metadata_cache` through `--dataset-config`
to override the provider default. Point clouds and images load from the dataset
as needed. Native Waymo indexes TFRecord headers to locate requested payloads.
[AV2 metadata cache](../visual_utils/docs/dataset_readers.md#cache-argoverse-metadata) ·
[nuScenes metadata cache](../visual_utils/docs/dataset_readers.md#cache-nuscenes-metadata) ·
[Native Waymo reader](../visual_utils/docs/dataset_readers.md#waymo)

## Keep checks tied to data correctness

Record constructors validate numerical shapes and rotations. Row-aligned masks,
source availability errors, and processed/native point correspondence checks
help prevent a plausible-looking but wrong visualization.

Waymo TFRecord CRC32C checks belong to its storage format. Prediction caches use
file metadata and small sidecar/schema identities, so opening a valid local
export does not reread the entire file just to hash it. Treat
exports as immutable while open and rebuild the cache after unusual external
storage changes that preserve all file identity metadata.

Provider and viewer tests check point order, calibration, cache reuse and
invalidation, projection, and rejection of stale frame assets.
[3dviz validation](../viz_tools/3dviz/README.md#validation)
