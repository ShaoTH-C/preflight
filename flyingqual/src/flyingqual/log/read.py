from __future__ import annotations

import csv as _csv
import os
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

from .synth import Channel, FlightLog

DEFAULT_MESSAGES: tuple[str, ...] = ("ATT", "IMU", "AETR", "CTUN")

# ArduPilot wrote TimeMS until 2015
_TIME_COLUMNS: dict[str, float] = {"TimeUS": 1e-6, "TimeMS": 1e-3, "TimeS": 1.0}

# boards with two IMUs write both into one message
_INSTANCE_FIELD = {"IMU": "I"}


class LogReadError(ValueError):
    pass


def _measured_rate(t: np.ndarray) -> float:
    if t.size < 2:
        return 0.0
    dt = float(np.median(np.diff(t)))
    return 1.0 / dt if dt > 0 else 0.0


def from_columns(channels: Mapping[str, tuple[Sequence[float], Mapping[str, Sequence[float]]]],
                 source: str = "columns") -> FlightLog:
    """channels is {name: (time_s, {field: values})}, each on its own clock."""
    if not channels:
        raise LogReadError("no channels given")
    parsed: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
    for name, (t_raw, fields) in channels.items():
        t = np.asarray(t_raw, float)
        if t.ndim != 1:
            raise LogReadError(f"{name}: time must be one-dimensional, got shape {t.shape}")
        cols = {}
        for k, v in fields.items():
            col = np.asarray(v, float)
            if col.shape != t.shape:
                raise LogReadError(
                    f"{name}.{k} has {col.shape[0] if col.ndim else 0} samples against "
                    f"{t.size} timestamps")
            cols[k] = col
        if t.size and np.any(np.diff(t) < 0):
            order = np.argsort(t, kind="stable")
            t = t[order]
            cols = {k: v[order] for k, v in cols.items()}
        parsed[name] = (t, cols)

    starts = [t[0] for t, _ in parsed.values() if t.size]
    if not starts:
        raise LogReadError("every channel is empty")
    t0 = min(starts)
    out = {name: Channel(name, t - t0, cols, _measured_rate(t))
           for name, (t, cols) in parsed.items()}
    return FlightLog(channels=out, source=source, truth=None)


def _assemble(rows: Mapping[str, tuple[list[str], list[list[float]]]], source: str,
              time_scale: Mapping[str, float]) -> FlightLog:
    channels: dict[str, tuple[list[float], dict[str, list[float]]]] = {}
    for name, (columns, data) in rows.items():
        if not data:
            continue
        i_time = next((i for i, c in enumerate(columns) if c in time_scale), None)
        if i_time is None:
            raise LogReadError(
                f"{name} has no recognised time column; saw {columns}. Expected one of "
                f"{sorted(time_scale)}")
        scale = time_scale[columns[i_time]]
        arr = np.asarray(data, float)
        if _INSTANCE_FIELD.get(name) in columns:
            which = arr[:, columns.index(_INSTANCE_FIELD[name])]
            arr = arr[which == which.min()]
        t = arr[:, i_time] * scale
        fields = {c: arr[:, i] for i, c in enumerate(columns) if i != i_time}
        channels[name] = (t, fields)
    if not channels:
        raise LogReadError(
            f"none of the requested messages appear in {source}. Check that the log was "
            "written with ATT, IMU and AETR enabled in LOG_BITMASK.")
    return from_columns(channels, source=source)


def read_dataflash_text(path: str | os.PathLike[str],
                        messages: Iterable[str] = DEFAULT_MESSAGES) -> FlightLog:
    wanted = {m.upper() for m in messages}
    schema: dict[str, list[str]] = {}
    rows: dict[str, tuple[list[str], list[list[float]]]] = {}
    malformed = 0

    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            tokens = [tok.strip() for tok in line.split(",")]
            head = tokens[0].upper()
            if head == "FMT":
                # FMT, Type, Length, Name, Format, <column names...>
                if len(tokens) < 6:
                    continue
                schema[tokens[3].upper()] = tokens[5:]
                continue
            if head not in wanted:
                continue
            columns = schema.get(head)
            if columns is None:
                continue
            values = tokens[1:]
            if len(values) != len(columns):
                malformed += 1
                continue
            try:
                numeric = [float(v) for v in values]
            except ValueError:
                malformed += 1          # a text field such as PARM.Name
                continue
            rows.setdefault(head, (columns, []))[1].append(numeric)

    missing = wanted - set(rows)
    log = _assemble(rows, str(path), _TIME_COLUMNS)
    if malformed:
        log.source = f"{path} ({malformed} unparseable row(s) dropped)"
    if missing:
        log.source = f"{log.source} [absent: {', '.join(sorted(missing))}]"
    return log


def read_dataflash_bin(path: str | os.PathLike[str],
                       messages: Iterable[str] = DEFAULT_MESSAGES) -> FlightLog:
    try:
        from pymavlink import mavutil
    except ImportError as exc:
        raise LogReadError(
            "reading a .bin dataflash log needs pymavlink: pip install 'flyingqual[ardupilot]'."
            " Or convert it first: mavlogdump.py --types ATT,IMU,AETR,CTUN log.bin > log.log"
        ) from exc

    wanted = [m.upper() for m in messages]
    mlog = mavutil.mavlink_connection(str(path))
    rows: dict[str, tuple[list[str], list[list[float]]]] = {}
    while True:
        msg = mlog.recv_match(type=wanted)
        if msg is None:
            break
        name = msg.get_type()
        record = msg.to_dict()
        record.pop("mavpackettype", None)
        numeric = {k: v for k, v in record.items() if isinstance(v, (int, float))}
        if not numeric:
            continue
        columns, data = rows.setdefault(name, (list(numeric), []))
        if list(numeric) != columns:
            continue
        data.append([float(numeric[c]) for c in columns])
    return _assemble(rows, str(path), _TIME_COLUMNS)


def read_csv(path: str | os.PathLike[str],
             channels: Mapping[str, Mapping[str, str]],
             time_column: str = "timestamp",
             time_scale: float = 1.0) -> FlightLog:
    """channels is {name: {field: csv column}}, e.g. {"IMU": {"GyrY": "q_rad_s"}}."""
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = _csv.DictReader(fh)
        if reader.fieldnames is None:
            raise LogReadError(f"{path} has no header row")
        header = set(reader.fieldnames)
        if time_column not in header:
            raise LogReadError(f"time column {time_column!r} not in {sorted(header)}")
        needed = {col for fields in channels.values() for col in fields.values()}
        absent = needed - header
        if absent:
            raise LogReadError(f"columns not in {path}: {sorted(absent)}")
        wanted = sorted(needed | {time_column})
        collected: dict[str, list[float]] = {c: [] for c in wanted}
        for row in reader:
            try:
                values = [float(row[c]) for c in wanted]
            except (TypeError, ValueError):
                continue
            for c, v in zip(wanted, values, strict=True):
                collected[c].append(v)

    if not collected[time_column]:
        raise LogReadError(f"{path} has no numeric rows")
    t = np.asarray(collected[time_column], float) * time_scale
    built = {name: (t, {field: np.asarray(collected[col], float)
                        for field, col in fields.items()})
             for name, fields in channels.items()}
    return from_columns(built, source=str(path))


def read_log(path: str | os.PathLike[str],
             messages: Iterable[str] = DEFAULT_MESSAGES, **kwargs) -> FlightLog:
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix == ".bin":
        return read_dataflash_bin(path, messages, **kwargs)
    if suffix == ".csv":
        raise LogReadError(
            "a CSV needs a column mapping that cannot be guessed; call read_csv() with one")
    return read_dataflash_text(path, messages, **kwargs)


__all__ = [
    "DEFAULT_MESSAGES", "LogReadError", "from_columns", "read_csv", "read_dataflash_bin",
    "read_dataflash_text", "read_log",
]
