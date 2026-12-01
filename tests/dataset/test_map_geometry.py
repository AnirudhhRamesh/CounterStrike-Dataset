"""Check locally generated map geometry and build matching."""

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from dataset.annotations.assets.export import export_assets
from dataset.annotations.assets.map_geometry import generate_map_geometry
from dataset.annotations.assets.tools import run_asset_tool


def test_generate_and_load_local_geometry(tmp_path, monkeypatch):
    game = tmp_path / "game"
    (game / "maps").mkdir(parents=True)
    (game / "steam.inf").write_text("ClientVersion=2000777\nPatchVersion=1.41.4.1\nSourceRevision=test\n")
    (game / "pak01_dir.vpk").write_bytes(b"game")
    (game / "maps/de_dust2.vpk").write_bytes(b"map")
    tools = tmp_path / "awpy/scripts"
    tools.mkdir(parents=True)
    for name in ("process_geometry.py", "lib.py"):
        (tools / name).write_text("# pinned test converter\n")
    calls = []

    def command(args, *, show_progress):
        assert not show_progress
        calls.append(args)
        if "-i" in args:
            output = Path(args[args.index("-o") + 1])
            (output / "world_physics.glb").write_bytes(b"empty render model")
            (output / "world_physics_physics.glb").write_bytes(b"physics")
        else:
            assert args[args.index("--input") + 1].endswith("world_physics_physics.glb")
            output = Path(args[args.index("--output") + 1])
            output.parent.mkdir()
            output.write_bytes(b"AWMH" + struct.pack("<III9f3I", 1, 3, 1, 0, 0, 0, 10, 0, 0, 0, 10, 0, 0, 1, 2))

    monkeypatch.setattr("dataset.annotations.assets.map_geometry.run_asset_tool", command)
    root = tmp_path / "geometry"
    cache = generate_map_geometry(game, root, ["de_dust2"], "Source2Viewer-CLI", tools.parent, show_progress=False)
    assert cache == root / "2000777"
    assert "--no-decimate" in calls[1]
    assert not (cache / "exports").exists()
    settings = tmp_path / "assets.yaml"
    settings.write_text(yaml.safe_dump(dict(client_version=2000777, map_geometry=str(root))))
    output = tmp_path / "assets"
    export_assets(None, game, output, settings, maps=["de_dust2"])
    assert (output / "maps/de_dust2.mesh").read_bytes() == (cache / "maps/de_dust2.mesh").read_bytes()

    (cache / "maps/de_dust2.mesh").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        export_assets(None, game, tmp_path / "bad-checksum", settings, maps=["de_dust2"])
    assert not (tmp_path / "bad-checksum").exists()

    details = json.loads((cache / "manifest.json").read_text())
    details["source_revision"] = "another-build"
    (cache / "manifest.json").write_text(json.dumps(details))
    with pytest.raises(ValueError, match="source_revision"):
        export_assets(None, game, tmp_path / "bad-build", settings, maps=["de_dust2"])
    assert not (tmp_path / "bad-build").exists()


def test_failed_export_does_not_publish_geometry(tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    (game / "steam.inf").write_text("ClientVersion=2000777\nPatchVersion=1.41.4.1\nSourceRevision=test\n")
    tools = tmp_path / "awpy/scripts"
    tools.mkdir(parents=True)
    (tools / "process_geometry.py").write_text("")
    monkeypatch.setattr("dataset.annotations.assets.map_geometry.run_asset_tool", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="world_physics.glb"):
        generate_map_geometry(game, tmp_path / "geometry", ["de_dust2"], "Source2Viewer-CLI", tools.parent)
    assert not (tmp_path / "geometry/2000777").exists()


def test_empty_geometry_is_not_published(tmp_path, monkeypatch):
    game = tmp_path / "game"
    game.mkdir()
    (game / "steam.inf").write_text("ClientVersion=2000777\nPatchVersion=1.41.4.1\nSourceRevision=test\n")
    tools = tmp_path / "awpy/scripts"
    tools.mkdir(parents=True)
    (tools / "process_geometry.py").write_text("")

    def command(args, **kwargs):
        if "-o" in args:
            output = Path(args[args.index("-o") + 1])
            (output / "world_physics.glb").write_bytes(b"empty render model")
        else:
            output = Path(args[args.index("--output") + 1])
            output.parent.mkdir()
            output.write_bytes(b"AWMH" + struct.pack("<III", 1, 0, 0))

    monkeypatch.setattr("dataset.annotations.assets.map_geometry.run_asset_tool", command)
    with pytest.raises(ValueError, match="No usable collision triangles"):
        generate_map_geometry(game, tmp_path / "geometry", ["de_dust2"], "Source2Viewer-CLI", tools.parent)
    assert not (tmp_path / "geometry/2000777").exists()


def test_asset_tool_keeps_terminal_quiet_and_reports_failures(capfd):
    command = [sys.executable, "-c", "import sys; print('details'); print('warning', file=sys.stderr)"]
    run_asset_tool(command, show_progress=False)
    assert capfd.readouterr() == ("", "")

    command[-1] += "; sys.exit(1)"
    with pytest.raises(subprocess.CalledProcessError) as failed:
        run_asset_tool(command, show_progress=False)
    assert "details" in failed.value.__notes__[0]
    assert "warning" in failed.value.__notes__[0]
    assert capfd.readouterr() == ("", "")
