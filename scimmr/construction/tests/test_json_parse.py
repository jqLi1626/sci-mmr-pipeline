from __future__ import annotations

import unittest

from scimmr.construction.shared.json_parse import extract_json_object


class JsonParseTests(unittest.TestCase):
    def test_extract_json_object_parses_direct_object(self) -> None:
        data = extract_json_object('{"a": 1, "b": "x"}')
        self.assertEqual(data, {"a": 1, "b": "x"})

    def test_extract_json_object_parses_fenced_object(self) -> None:
        data = extract_json_object("```json\n{\"a\": 1, \"b\": 2}\n```")
        self.assertEqual(data, {"a": 1, "b": 2})

    def test_extract_json_object_parses_first_balanced_object_from_mixed_text(self) -> None:
        raw = 'Here is the result:\n{"a": {"b": 2}, "c": "done"}\nThanks.'
        data = extract_json_object(raw)
        self.assertEqual(data, {"a": {"b": 2}, "c": "done"})

    def test_extract_json_object_ignores_braces_inside_strings(self) -> None:
        raw = 'prefix {"a": "value with { braces } inside", "ok": true} suffix'
        data = extract_json_object(raw)
        self.assertEqual(data, {"a": "value with { braces } inside", "ok": True})


if __name__ == "__main__":
    unittest.main()
