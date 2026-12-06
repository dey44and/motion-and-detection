"""Local SQLite snapshots of the AV2 log and sensor filename catalogs."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import stat
import tempfile


_SCHEMA_VERSION = 1


def directory_identity(path: Path) -> list[int] | None:
    """Track replacement and changes to directory entries without opening payloads."""
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    if not stat.S_ISDIR(info.st_mode):
        return None
    return [info.st_dev, info.st_ino, info.st_mtime_ns, info.st_ctime_ns]


class MetadataCache:
    """Persist validated inventories with independent files for concurrent log scans."""

    def __init__(self):
        base = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")).expanduser()
        self.directory = (Path.cwd() / base / "visual-utils" / "argoverse")

    def _path(self, kind, source):
        key = hashlib.sha256(os.fsencode(source)).hexdigest()
        return self.directory / f"{kind}-{key}.sqlite3"

    def load(self, kind, source, signature):
        path = self._path(kind, source)
        expected = json.dumps(signature, separators=(",", ":"))
        try:
            if not path.is_file():
                return None
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                header = db.execute("SELECT version, signature FROM metadata").fetchone()
                if header != (_SCHEMA_VERSION, expected):
                    return None
                return {key: json.loads(value) for key, value in db.execute("SELECT name, value FROM records")}
        except (OSError, sqlite3.Error, ValueError, TypeError):
            return None

    def save(self, kind, source, signature, records):
        path = self._path(kind, source)
        temporary = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            # Use a private file for each build. Readers see a complete old or
            # new snapshot even when multiple processes index the same log.
            with tempfile.NamedTemporaryFile(dir=self.directory, prefix=f".{kind}-", suffix=".partial",
                                             delete=False) as handle:
                temporary = Path(handle.name)
            with closing(sqlite3.connect(temporary)) as db, db:
                db.execute("CREATE TABLE metadata (version INTEGER NOT NULL, signature TEXT NOT NULL)")
                db.execute("CREATE TABLE records (name TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID")
                db.execute("INSERT INTO metadata VALUES (?, ?)",
                           (_SCHEMA_VERSION, json.dumps(signature, separators=(",", ":"))))
                db.executemany("INSERT INTO records VALUES (?, ?)", (
                    (key, json.dumps(value, separators=(",", ":"))) for key, value in records.items()
                ))
            os.replace(temporary, path)
        except (OSError, sqlite3.Error):
            # An optional cache must never prevent access to the source dataset.
            pass
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
