from pathlib import Path
import tempfile
import unittest

from pipeline_new.actions import (
    ACTION_ENCODING, WIDE_ACTION_ENCODING, WIDE_ACTION_HEADER, action_id, action_kind,
    decode_click, encode_click, encoding_for, pack_actions, read_actions, write_actions,
)


class ActionStorageTests(unittest.TestCase):
    def test_exactly_one_byte_per_action_roundtrip(self):
        values = [1, 2, 3, 4, 5, 6] * 100
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "solution.bin"
            write_actions(path, values)
            self.assertEqual(path.stat().st_size, len(values))
            self.assertEqual(path.read_bytes()[:6], b"\x01\x02\x03\x04\x05\x06")
            self.assertEqual(read_actions(path, len(values)), bytes(values))
            with self.assertRaises(ValueError): read_actions(path, len(values) + 1)

    def test_invalid_ids_and_nonbyte_actions_are_rejected(self):
        for value in [0, 8, 256, 0x2000, 0x3001, -1, True, "left", {"id": 1}, 1.0]:
            with self.subTest(value=value), self.assertRaises(ValueError): pack_actions([value])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.bin"; path.write_bytes(b"\x07")
            with self.assertRaises(ValueError): read_actions(path)

    def test_coordinate_codec_and_action_kinds(self):
        for x, y in [(0, 0), (1, 37), (63, 63)]:
            encoded = encode_click(x, y)
            self.assertEqual(encoded, 0x1000 | (y << 6) | x)
            self.assertEqual(decode_click(encoded), (x, y))
            self.assertEqual(action_id(encoded), encoded)
            self.assertEqual(action_kind(encoded), 6)
        self.assertEqual([action_kind(value) for value in range(1, 8)], list(range(1, 8)))
        for x, y in [(64, 0), (0, -1), (1.0, 0), (0, True)]:
            with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                encode_click(x, y)
        with self.assertRaises(ValueError):
            decode_click(6)

    def test_wide_paths_store_little_endian_codes_and_preserve_empty_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.bin"
            values = (2, encode_click(63, 63), 7)
            self.assertEqual(encoding_for(iter(values)), WIDE_ACTION_ENCODING)
            self.assertEqual(encoding_for(iter([1, 6])), ACTION_ENCODING)
            self.assertEqual(encoding_for((), wide=True), WIDE_ACTION_ENCODING)
            write_actions(path, iter(values))
            self.assertEqual(path.read_bytes(), WIDE_ACTION_HEADER + b"\x02\x00\xff\x1f\x07\x00")
            self.assertEqual(read_actions(path, 3), values)
            with self.assertRaises(ValueError):
                read_actions(path, 6)
            write_actions(path, ())
            self.assertEqual(path.read_bytes(), b"")
            write_actions(path, (), wide=True)
            self.assertEqual(path.read_bytes(), WIDE_ACTION_HEADER)
            self.assertEqual(read_actions(path, 0), ())

    def test_malformed_wide_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.bin"
            for malformed in (WIDE_ACTION_HEADER[:-1], WIDE_ACTION_HEADER + b"\x01",
                              WIDE_ACTION_HEADER + b"\x08\x00", WIDE_ACTION_HEADER + b"\x00\x20"):
                with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                    path.write_bytes(malformed)
                    read_actions(path)
