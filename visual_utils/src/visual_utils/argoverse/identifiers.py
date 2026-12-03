"""Stable observation identifiers shared by the AV2 readers and importers."""

from numbers import Integral


def frame_id(log_id: str, timestamp_ns: int) -> str:
    if (not isinstance(log_id, str) or log_id in {"", ".", ".."}
            or any(char.isspace() or char in ":/\\\0" for char in log_id)):
        raise ValueError("An Argoverse log ID must be a nonempty directory name.")
    if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, Integral) or timestamp_ns < 0:
        raise ValueError("An Argoverse timestamp must be a nonnegative integer in nanoseconds.")
    return f"argoverse:{log_id}:{timestamp_ns}"


def parse_frame_id(value: str) -> tuple[str, int]:
    if not isinstance(value, str):
        raise ValueError("An Argoverse frame ID must be a string.")
    prefix, _, suffix = value.partition(":")
    log_id, _, timestamp = suffix.partition(":")
    if prefix != "argoverse" or not timestamp.isascii() or not timestamp.isdecimal():
        raise ValueError("Expected an Argoverse frame ID in the form argoverse:<log_id>:<timestamp_ns>.")
    timestamp_ns = int(timestamp)
    if frame_id(log_id, timestamp_ns) != value:
        raise ValueError(f"Invalid Argoverse frame ID {value!r}.")
    return log_id, timestamp_ns
