"""The web asset loader: UTF-8 text, size caps and missing-file degradation."""

from __future__ import annotations

import unittest
import shutil
from _testkit import approx, capture_output, dump_simple_yaml, make_tmp_path

from pathlib import Path
from singing_circle.world.web_assets import MAX_ASSET_BYTES, WebAssets, load_web_assets

class TestPortedWebAssetsPy(unittest.TestCase):
    def test_missing_dir_yields_empty_assets(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        assets = load_web_assets(tmp_path / "missing")
        assert assets == WebAssets(index=None, manifest=None, icon=None)
        assert assets.ready is False

    def test_loads_index_manifest_and_icon(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        (tmp_path / "index.html").write_text("<canvas></canvas>", encoding="utf-8")
        (tmp_path / "manifest.json").write_text('{"name": "x"}', encoding="utf-8")
        (tmp_path / "icon.svg").write_text("<svg></svg>", encoding="utf-8")

        assets = load_web_assets(tmp_path)

        assert assets.index == "<canvas></canvas>"
        assert assets.manifest == '{"name": "x"}'
        assert assets.icon == "<svg></svg>"
        assert assets.ready is True

    def test_oversized_asset_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        (tmp_path / "index.html").write_bytes(b"x" * (MAX_ASSET_BYTES + 1))
        assert load_web_assets(tmp_path).index is None

    def test_invalid_utf8_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        (tmp_path / "index.html").write_bytes(b"\xff\xfe\x00bad")
        assert load_web_assets(tmp_path).index is None

    def test_directory_named_index_is_refused(self) -> None:
        tmp_path = make_tmp_path()
        self.addCleanup(shutil.rmtree, tmp_path, True)
        (tmp_path / "index.html").mkdir()
        assert load_web_assets(tmp_path).index is None


if __name__ == "__main__":
    unittest.main()
