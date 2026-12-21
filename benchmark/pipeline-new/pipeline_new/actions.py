"""Encode ARC clicks as integer actions and store versioned binary paths."""
from pathlib import Path
import struct

ACTION_ENCODING = "uint8/discrete-1-6"
WIDE_ACTION_ENCODING = "uint16le/arc-actions-v1"
WIDE_ACTION_HEADER = b"\x00ARC3\x01"

_CLICK_FLAG = 0x1000
_COORD_MASK = 0x3F


def encode_click(x: int, y: int) -> int:
    if any(type(coordinate) is not int or not 0 <= coordinate <= _COORD_MASK for coordinate in (x, y)):
        raise ValueError("Click coordinates must be integers from 0 through 63")
    return _CLICK_FLAG | (y << 6) | x


def action_id(value) -> int:
    if type(value) is not int or not (1 <= value <= 7 or _CLICK_FLAG <= value < 2 * _CLICK_FLAG):
        raise ValueError("Expected an ARC action ID from 1 through 7 or an encoded 64x64 click")
    return value


def decode_click(action: int) -> tuple[int, int]:
    value = action_id(action)
    if value < _CLICK_FLAG:
        raise ValueError("Expected an encoded ARC click, including its coordinates")
    return value & _COORD_MASK, (value >> 6) & _COORD_MASK


def action_kind(action: int) -> int:
    value = action_id(action)
    return 6 if value >= _CLICK_FLAG else value


def _encoding(codes: tuple[int, ...], wide: bool) -> str:
    return WIDE_ACTION_ENCODING if wide or any(code > 6 for code in codes) else ACTION_ENCODING


def encoding_for(values, *, wide: bool = False) -> str:
    return _encoding(tuple(action_id(value) for value in values), wide)


def pack_actions(values, *, wide: bool = False) -> bytes:
    codes = tuple(action_id(value) for value in values)
    if _encoding(codes, wide) == WIDE_ACTION_ENCODING:
        return WIDE_ACTION_HEADER + struct.pack(f"<{len(codes)}H", *codes)
    return bytes(codes)


def write_actions(path: Path, values, *, wide: bool = False) -> bytes:
    if path.suffix != ".bin":
        raise ValueError("Action paths must use the .bin extension")
    data = pack_actions(values, wide=wide)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def read_actions(path: Path, expected_count: int | None = None) -> bytes | tuple[int, ...]:
    data = path.read_bytes()
    if data.startswith(WIDE_ACTION_HEADER):
        payload = data[len(WIDE_ACTION_HEADER):]
        if len(payload) % 2:
            raise ValueError("Wide action path contains an incomplete uint16 action")
        actions = tuple(action_id(code) for (code,) in struct.iter_unpack("<H", payload))
    else:
        if any(not 1 <= value <= 6 for value in data):
            raise ValueError("Invalid legacy action path or unknown wide action header")
        actions = data
    if expected_count is not None and len(actions) != expected_count:
        raise ValueError("Action path length does not match its declared action count")
    return actions
