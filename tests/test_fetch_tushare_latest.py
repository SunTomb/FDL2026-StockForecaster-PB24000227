import json
import tempfile
import unittest
from pathlib import Path

from scripts.fetch_tushare_latest import chunk_codes, load_token


class TestFetchTuShareLatest(unittest.TestCase):
    def test_load_token_extracts_from_mcp_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "token.txt"
            path.write_text("abc123\n", encoding="utf-8")

            self.assertEqual(load_token(None, str(path)), "abc123")

    def test_chunk_codes_joins_codes_by_batch_size(self) -> None:
        chunks = list(chunk_codes(["000001.SZ", "600000.SH", "300001.SZ"], batch_size=2))

        self.assertEqual(chunks, ["000001.SZ,600000.SH", "300001.SZ"])

    def test_chunk_codes_rejects_empty_batch_size(self) -> None:
        with self.assertRaises(ValueError):
            list(chunk_codes(["000001.SZ"], batch_size=0))


if __name__ == "__main__":
    unittest.main()
