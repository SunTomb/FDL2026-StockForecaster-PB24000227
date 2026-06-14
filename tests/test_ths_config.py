"""Tests for safe THS simulated trading config loading."""

import json
import tempfile
import unittest
from pathlib import Path

from trading.ths.config import ThsConfig, load_config


class ThsConfigTest(unittest.TestCase):
    def write_config(self, data: dict) -> Path:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "ths_config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def valid_config(self) -> dict:
        return {
            "base_url": "http://localhost:5000/",
            "cookie": "sessionid=secret-cookie",
            "user_agent": "Mozilla/5.0 THS Test",
            "shareholder_accounts": {
                "SZ": "0123456789",
                "SH": "A123456789",
            },
        }

    def test_load_config_loads_required_values_and_strips_trailing_slash(self) -> None:
        path = self.write_config(self.valid_config())

        config = load_config(path)

        self.assertEqual(config.base_url, "http://localhost:5000")
        self.assertEqual(config.cookie, "sessionid=secret-cookie")
        self.assertEqual(config.user_agent, "Mozilla/5.0 THS Test")
        self.assertEqual(
            config.shareholder_accounts,
            {"SZ": "0123456789", "SH": "A123456789"},
        )

    def test_repr_redacts_cookie(self) -> None:
        config = ThsConfig(
            base_url="http://localhost:5000",
            cookie="sessionid=secret-cookie",
            user_agent="Mozilla/5.0 THS Test",
            shareholder_accounts={"SZ": "0123456789", "SH": "A123456789"},
        )

        representation = repr(config)

        self.assertIn("cookie=<redacted>", representation)
        self.assertNotIn("secret-cookie", representation)

    def test_load_config_requires_top_level_fields(self) -> None:
        for field_name in ("base_url", "cookie", "user_agent", "shareholder_accounts"):
            data = self.valid_config()
            del data[field_name]
            path = self.write_config(data)

            with self.subTest(field_name=field_name):
                with self.assertRaisesRegex(ValueError, field_name):
                    load_config(path)

    def test_load_config_requires_both_shareholder_accounts(self) -> None:
        for market in ("SZ", "SH"):
            data = self.valid_config()
            del data["shareholder_accounts"][market]
            path = self.write_config(data)

            with self.subTest(market=market):
                with self.assertRaisesRegex(ValueError, market):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
