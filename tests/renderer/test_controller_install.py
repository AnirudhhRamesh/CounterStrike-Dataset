"""Check that the archived controller is bundled and validated before installation."""

import hashlib
import json
from importlib.resources import files

import pytest

from renderer.cs2 import install_controller


def make_game(tmp_path):
    game = tmp_path / "game"
    config = game / "csgo/gameinfo.gi"
    config.parent.mkdir(parents=True)
    config.write_text("SearchPaths\n{\n\t\t\tGame\tcsgo\n}\n")
    return game


def test_install_bundled_archived_controller(monkeypatch, tmp_path):
    assets = files("renderer").joinpath("csdm")
    source = assets.joinpath("libserver_14152.so")
    provenance = json.loads(assets.joinpath("provenance.json").read_text())
    monkeypatch.setenv("CS2_CSDM_PLUGIN_BINARY", str(source))
    game = make_game(tmp_path)
    install_controller(game)
    target = game / "csgo/csdm/bin/linuxsteamrt64/libserver.so"
    assert hashlib.sha256(target.read_bytes()).hexdigest() == provenance["sha256"]
    assert target.stat().st_size == provenance["size_bytes"]
    assert target.read_bytes().startswith(b"\x7fELF")
    assert "MIT" in assets.joinpath("LICENSE").read_text()
    original = (game / "csgo/gameinfo.gi").read_text()
    install_controller(game)
    assert (game / "csgo/gameinfo.gi").read_text() == original


def test_changed_archived_controller_is_rejected_before_install(monkeypatch, tmp_path):
    source = tmp_path / "libserver_14152.so"
    source.write_bytes(b"not the pinned controller")
    monkeypatch.setenv("CS2_CSDM_PLUGIN_BINARY", str(source))
    game = make_game(tmp_path)
    original = (game / "csgo/gameinfo.gi").read_text()
    with pytest.raises(ValueError, match="checksum differs"):
        install_controller(game)
    assert not (game / "csgo/csdm").exists()
    assert (game / "csgo/gameinfo.gi").read_text() == original


def test_missing_controller_has_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CS2_CSDM_PLUGIN_BINARY", str(tmp_path / "missing.so"))
    game = make_game(tmp_path)
    with pytest.raises(FileNotFoundError, match="Install the matching controller before rendering"):
        install_controller(game)
    assert not (game / "csgo/csdm").exists()
