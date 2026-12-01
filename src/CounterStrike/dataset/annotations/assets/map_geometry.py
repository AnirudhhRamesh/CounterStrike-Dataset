"""Generate map collision meshes from an installed CS2 build."""

import json
import shutil
import struct
import sys
import tempfile
from pathlib import Path

from awpy import VisibilityChecker

from dataset.annotations.assets.export import read_game_build
from dataset.utils import sha256
from dataset.annotations.assets.tools import run_asset_tool, tool_paths


def generate_map_geometry(game_path, output, maps, source2viewer=None, awpy_data=None, *, show_progress=True):
    """Export map physics and convert it with Awpy's geometry-building script."""
    default_cli, default_awpy = tool_paths()
    if source2viewer is None:
        source2viewer = default_cli
        if not source2viewer.is_file():
            raise FileNotFoundError(f"Source2Viewer is missing from the annotation tools cache: {source2viewer}")
    awpy_data = default_awpy if awpy_data is None else awpy_data

    game_path = Path(game_path).expanduser().resolve()
    build = read_game_build(game_path)
    target = Path(output).expanduser() / str(build["client_version"])
    converter = Path(awpy_data).expanduser().resolve() / "scripts/process_geometry.py"
    if not converter.is_file():
        raise FileNotFoundError(f"Awpy geometry converter not found: {converter}")

    if target.exists():
        raise FileExistsError(f"Geometry already exists: {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".map-geometry-", dir=target.parent) as temporary:
        staging = Path(temporary)
        sources = {}
        for name in maps:
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError(f"Invalid map name: {name}")

            vpk = game_path / "maps" / f"{name}.vpk"
            exported = staging / "exports" / name
            exported.mkdir(parents=True)
            run_asset_tool([str(source2viewer), "-i", str(vpk), "-f", f"maps/{name}/world_physics.vmdl_c", "-o", str(exported), "-d", "--gltf_export_format", "glb", "--gltf_export_materials"], show_progress=show_progress)
            # Source2Viewer exports collision shapes separately from the model's render meshes.
            models = list(exported.rglob("world_physics_physics.glb"))
            if not models:
                models = list(exported.rglob("world_physics.glb"))
            if len(models) != 1:
                raise ValueError(f"Expected one world_physics.glb for {name}, found {len(models)}")

            mesh = staging / "maps" / f"{name}.mesh"
            # Keep full collision detail; do not add geometric simplification here.
            run_asset_tool([sys.executable, str(converter), "--input", str(models[0]), "--output", str(mesh), "--no-decimate"], show_progress=show_progress)
            with mesh.open("rb") as stream:
                magic, version, vertices, triangles = struct.unpack("<4sIII", stream.read(16))
            if magic != b"AWMH" or version != 1 or vertices == 0 or triangles == 0:
                raise ValueError(f"No usable collision triangles exported for {name}")
            VisibilityChecker(mesh)
            sources[name] = dict(vpk_sha256=sha256(vpk), mesh_sha256=sha256(mesh))

        # Keep only the finished meshes and their source/build information.
        shutil.rmtree(staging / "exports")
        details = dict(**build, maps=sources, converter_sha256=sha256(converter),
                       converter_lib_sha256=sha256(converter.with_name("lib.py")), method="Source2Viewer world physics; Awpy occluder filtering; no decimation")
        (staging / "manifest.json").write_text(json.dumps(details, indent=2) + "\n")
        staging.rename(target)
    return target
