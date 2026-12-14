"""Build tiny synthetic FIT activity files for the parser tests.

Only the ``record`` message and an optional ``session`` message are written.
This keeps the tests self-contained instead of committing a real activity
file.
"""

from __future__ import annotations

import struct
from datetime import datetime, timezone

_CRC_TABLE = []
for _index in range(256):
    _value = _index
    for _ in range(8):
        _value = (_value >> 1) ^ 0xA001 if _value & 1 else _value >> 1
    _CRC_TABLE.append(_value)

# name: (field number, size, FIT base type, invalid sentinel)
_FIELDS = (
    ("timestamp", 253, 4, 0x86, 0xFFFFFFFF),
    ("distance", 5, 4, 0x86, 0xFFFFFFFF),
    ("speed", 6, 2, 0x84, 0xFFFF),
    ("altitude", 2, 2, 0x84, 0xFFFF),
    ("heart_rate", 3, 1, 0x02, 0xFF),
    ("temperature", 13, 1, 0x01, 0x7F),
)

_SESSION_FIELDS = (
    ("sport", 5, 1, 0x00, 0xFF),
    ("sub_sport", 6, 1, 0x00, 0xFF),
    ("start_time", 2, 4, 0x86, 0xFFFFFFFF),
    ("total_elapsed_time", 7, 4, 0x86, 0xFFFFFFFF),
    ("total_timer_time", 8, 4, 0x86, 0xFFFFFFFF),
    ("avg_heart_rate", 16, 1, 0x02, 0xFF),
    ("max_heart_rate", 17, 1, 0x02, 0xFF),
)

_RECORD_MESSAGE_NUMBER = 20
_SESSION_MESSAGE_NUMBER = 18
_FIT_EPOCH = datetime(1989, 12, 31, tzinfo=timezone.utc)


def _crc16(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = (crc >> 8) ^ _CRC_TABLE[(crc ^ byte) & 0xFF]
    return crc


def _encode(name, value) -> bytes:
    raw_scale = {
        "timestamp": 1,
        "distance": 100,  # metres -> centimetres
        "speed": 1000,  # m/s -> mm/s
        "altitude": 5,
        "heart_rate": 1,
        "temperature": 1,
    }
    for field_name, _number, size, _base, invalid in _FIELDS:
        if field_name != name:
            continue
        if value is None:
            raw = invalid
        else:
            scale = raw_scale[name]
            offset = 500 if name == "altitude" else 0
            raw = int(round((value + offset) * scale))
        return raw.to_bytes(size, "little", signed=name == "temperature")
    raise KeyError(name)


def _session_raw(name, value):
    if name in ("sport", "sub_sport"):
        return int(value)
    if name == "start_time":
        moment = value
        if isinstance(moment, datetime):
            return int((moment - _FIT_EPOCH).total_seconds())
        return int(moment)
    if name in ("total_elapsed_time", "total_timer_time"):
        return int(round(float(value) * 1000.0))
    return int(value)


def _definition(local_type, global_number, fields):
    data = struct.pack(
        "<BBBHB",
        0x40 | local_type,
        0,
        0,
        global_number,
        len(fields),
    )
    for number, size, base, _invalid in fields:
        data += struct.pack("<BBB", number, size, base)
    return data


def build_fit(records, session=None) -> bytes:
    """Return a FIT file with one record message per dict in ``records``.

    Each record may contain ``timestamp`` (epoch seconds), ``distance`` (m),
    ``speed`` (m/s), ``altitude`` (m), ``heart_rate`` (bpm) and
    ``temperature`` (C).  Missing or ``None`` values are written as the FIT
    invalid sentinel.  ``session`` optionally carries ``sport``,
    ``sub_sport``, ``start_time`` (datetime or epoch seconds),
    ``total_elapsed_time`` and ``total_timer_time`` (seconds),
    ``avg_heart_rate`` and ``max_heart_rate``.
    """
    record_fields = [(number, size, base, invalid) for _name, number,
                     size, base, invalid in _FIELDS]
    data = bytearray()
    data += _definition(0, _RECORD_MESSAGE_NUMBER, record_fields)
    if session is not None:
        session_fields = [
            (number, size, base, invalid)
            for _name, number, size, base, invalid in _SESSION_FIELDS
        ]
        data += _definition(1, _SESSION_MESSAGE_NUMBER, session_fields)

    for record in records:
        data += b"\x00"
        for name, *_ in _FIELDS:
            data += _encode(name, record.get(name))

    if session is not None:
        data += b"\x01"
        for name, *_rest in _SESSION_FIELDS:
            raw = _session_raw(name, session.get(name))
            data += raw.to_bytes(
                _rest[1], "little", signed=_rest[2] == 0x01
            )

    header = struct.pack("<BBHI4s", 14, 0x10, 2100, len(data), b".FIT")
    header += struct.pack("<H", _crc16(header))
    body = header + bytes(data)
    return body + struct.pack("<H", _crc16(body))
