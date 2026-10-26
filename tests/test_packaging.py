import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app_paths import data_directory
import engine
import main


class PackagingTests(unittest.TestCase):
    def test_source_keeps_existing_data_location(self):
        with TemporaryDirectory() as directory, patch.object(sys, "frozen", False, create=True):
            self.assertEqual(data_directory(Path(directory) / "main.py"), Path(directory).resolve())

    def test_frozen_cache_and_reports_survive_bundle_relocation(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"LOCALAPPDATA": directory}), \
                patch.object(sys, "frozen", True, create=True):
            first = data_directory(Path(directory) / "bundle-a" / "engine.py")
            cache = first / "brain_memory_v3.json"
            with patch.object(engine, "MEMORY_FILE", str(cache)), patch.object(engine, "memory_db", {"example": {"depth": 2}}):
                self.assertTrue(engine.save_memory())
                engine.memory_db = {}
                engine.load_memory()
                self.assertEqual(engine.memory_db["example"]["depth"], 2)
            report = Path(main.generate_report([], 0, 1))
            self.assertEqual(report.parent, first)
            self.assertIn("平局", report.read_text(encoding="utf-8"))
            second = data_directory(Path(directory) / "bundle-b" / "engine.py")
            self.assertEqual(first, second)
            self.assertEqual(json.loads((second / cache.name).read_text())["version"], engine.ENGINE_VERSION)


if __name__ == "__main__":
    unittest.main()
