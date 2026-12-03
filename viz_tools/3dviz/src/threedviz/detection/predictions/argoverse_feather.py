"""Index Argoverse 2 detection exports by log ID and integer LiDAR timestamp."""

from itertools import groupby
from pathlib import Path
import sqlite3

from visual_utils.argoverse.identifiers import frame_id

from .models import PredictionError
from .store import (
    CacheWriter, SQLitePredictionSource, cache_path, canonical_row, check_cancelled,
    notify, open_cached, quaternion_rotation, read_sidecar, source_info,
)


_FRAME_COLUMNS = ("log_id", "timestamp_ns")
_CENTER_COLUMNS = ("tx_m", "ty_m", "tz_m")
_SIZE_COLUMNS = ("length_m", "width_m", "height_m")
_QUATERNION_COLUMNS = ("qw", "qx", "qy", "qz")
_COLUMNS = (*_FRAME_COLUMNS, *_CENTER_COLUMNS, *_SIZE_COLUMNS, *_QUATERNION_COLUMNS, "category", "score")


def _records(table, cancelled):
    for batch in table.to_batches(max_chunksize=4096):
        check_cancelled(cancelled)
        yield from batch.to_pylist()


def _frame_id(row):
    return frame_id(row["log_id"], row["timestamp_ns"])


def open_argoverse_feather(path, *, cache_dir=None, progress=None, cancelled=None):
    try:
        import pyarrow as pa
        import pyarrow.feather as feather
    except ImportError as exc:
        raise PredictionError("Argoverse Feather predictions require PyArrow. Install visual-utils[argoverse].") from exc

    path = Path(path).expanduser().resolve()
    writer = None
    try:
        sidecar, sidecar_path = read_sidecar(path)
        target = cache_path(path, "argoverse_feather", cache_dir, sidecar_path, cancelled)
        source = open_cached(path, target, progress, cancelled)
        if source is not None:
            return source

        check_cancelled(cancelled)
        notify(progress, 0, f"Reading Argoverse detections: {path.name}")
        table = feather.read_table(path, columns=list(_COLUMNS), memory_map=True)
        # OpenPCDet can export detections sorted by score across different sweeps.
        table = table.sort_by([(name, "ascending") for name in _FRAME_COLUMNS])
        writer = CacheWriter(target)
        processed = 0
        for token, group in groupby(_records(table, cancelled), key=_frame_id):
            rows = [canonical_row(
                token, index,
                center=[record[name] for name in _CENTER_COLUMNS],
                size=[record[name] for name in _SIZE_COLUMNS],
                rotation=quaternion_rotation([record[name] for name in _QUATERNION_COLUMNS]),
                class_name=record["category"], score=record["score"],
            ) for index, record in enumerate(group)]
            writer.add(token, rows)
            processed += len(rows)
            if writer.count % 16 == 0:
                notify(progress, min(processed / len(table), 0.99), f"Imported {writer.count:,} sweeps")
        check_cancelled(cancelled)
        writer.finish(source_info(path, "argoverse_feather", "lidar", {"dataset": "argoverse"}, sidecar))
        notify(progress, 1, f"Imported {writer.count:,} sweeps")
        return SQLitePredictionSource(target)
    except PredictionError:
        raise
    except (OSError, ValueError, TypeError, sqlite3.Error, pa.ArrowException) as exc:
        raise PredictionError(f"Cannot import Argoverse detections {path}: {exc}") from exc
    finally:
        if writer is not None:
            writer.close()
