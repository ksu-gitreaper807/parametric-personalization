"""Verify deletion changes the external store independently of its source."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from personalization.memory_store import delete, inspect, materialize


class StoreTest(unittest.TestCase):
    def test_delete_one_record_and_keep_the_others(self) -> None:
        source = [{"id": "current-day", "text": "Thursday"}, {"id": "codename", "text": "Paper Heron"}]
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "memory"
            materialize(path, source)
            with self.assertRaises(ValueError):
                delete(path, "../memory")
            delete(path, "current-day")
            self.assertEqual(inspect(path), [source[1]])
            self.assertEqual(len(source), 2)
