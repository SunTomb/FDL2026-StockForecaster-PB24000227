"""Tests for the Bash-only remote sync helper."""

from __future__ import annotations

import unittest
from pathlib import Path


class SyncScriptTests(unittest.TestCase):
    def test_sync_script_targets_tang3_and_uses_rsync_without_powershell(self) -> None:
        script = Path("scripts/sync_to_server.sh").read_text(encoding="utf-8")

        self.assertIn("Tang-3-Wu", script)
        self.assertIn("/NAS/yesh/FDL", script)
        self.assertIn("rsync", script)
        self.assertNotIn("powershell", script.lower())
        self.assertIn("--exclude", script)


if __name__ == "__main__":
    unittest.main()
