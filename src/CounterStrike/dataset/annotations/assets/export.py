"""Export captured game models and download matching map collision meshes."""

import json
import os
import shutil
import tempfile
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from awpy import VisibilityChecker
from awpy.data import manifest, mesh_path
from tqdm import tqdm

from dataset.utils import get_clip_path, get_match_path, sha256
from dataset.annotations.assets.tools import run_asset_tool, setup_tools
from dataset.annotations.masks.mask_models import load_model

DEFAULT_CONFIG = Path("configs/annotations/assets_config.yaml")
DEFAULT_ASSETS = Path.home() / ".cache/counterstrike/assets"
DEFAULT_EXPORTER = Path("tools/annotations/bin/Release/net10.0/AssetExporter.dll")
EXPORTER_VERSION = "20.1.7467"


def read_game_build(game_path):
    """Read the installed CS2 version before exporting its assets."""
    values = dict(line.split("=", 1) for line in (Path(game_path) / "steam.inf").read_text().splitlines() if "=" in line)
    return dict(client_version=int(values["ClientVersion"]), patch_version=values["PatchVersion"], source_revision=values["SourceRevision"])


def get_assets_path(game_build):
    """Return the local assets directory for the recorded game build."""
    return DEFAULT_ASSETS / f"{game_build['patch_version']}-{game_build['source_revision']}"


def captured_models(input_path, game_build, pose_paths=None, *, show_progress=True):
    """Find captured model names and require the same game build as the recordings."""
    if input_path is None:
        return [], []

    input_path = Path(input_path)
    if not input_path.is_dir():
        raise ValueError(f"Input directory does not exist: {input_path}")

    paths = sorted(input_path.rglob("poses.parquet") if pose_paths is None else pose_paths)
    models, maps = set(), set()
    for part in (*input_path.parts, *(part for path in paths for part in path.parts)):
        if part.startswith("map="):
            maps.add(part.removeprefix("map="))

    for path in tqdm(paths, desc="Reading captured models", unit="clip", leave=None, disable=not show_progress):
        metadata = json.loads((path.parent / "metadata.json").read_text())
        recorded = metadata["game_build"]
        for field in ("patch_version", "source_revision"):
            if str(recorded[field]) != str(game_build[field]):
                raise ValueError(f"Captured {field} differs from the installed game: {path}")

        for batch in pq.ParquetFile(path).iter_batches(columns=["model", "draw_enabled"]):
            models.update(row["model"] for row in batch.to_pylist() if row["draw_enabled"])

    # A verified dataset without captured poses can still supply map names for boxes.
    matches_path = input_path / "metadata/matches.parquet"
    if matches_path.exists():
        maps.update(pq.ParquetFile(matches_path).read(columns=["map"])["map"].to_pylist())

    for name in models:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not name.endswith(".vmdl"):
            raise ValueError(f"Invalid captured model path: {name}")

    return sorted(models), sorted(maps)


def export_assets(input_path, game_path, output, config=DEFAULT_CONFIG, maps=None, exporter=DEFAULT_EXPORTER, *, pose_paths=None, show_progress=True):
    """Prepare a new assets directory, leaving it absent if preparation fails."""
    settings = yaml.safe_load(Path(config).read_text())
    game_path, output, exporter = Path(game_path).expanduser(), Path(output), Path(exporter)
    game_build = read_game_build(game_path)
    if game_build["client_version"] != settings["client_version"]:
        raise ValueError("Installed CS2 ClientVersion differs from assets_config.yaml")

    if output.exists():
        raise ValueError(f"Use a new output directory: {output}")

    models, captured_maps = captured_models(input_path, game_build, pose_paths, show_progress=show_progress)
    maps = sorted(set(maps if maps is not None else captured_maps))
    if not models and not maps:
        raise ValueError("No captured models or map names found")

    if models and not exporter.is_file():
        if exporter != DEFAULT_EXPORTER:
            raise FileNotFoundError(f"Model exporter not found: {exporter}")

        run_asset_tool(["dotnet", "build", "AssetExporter.csproj", "-c", "Release", "-p:RestoreLockedMode=true"], cwd="tools/annotations", show_progress=show_progress)

    for name in maps:
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError(f"Invalid map name: {name}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".annotation-assets-", dir=output.parent) as temporary:
        directory = Path(temporary)
        model_list = directory / "model-list.json"
        model_list.write_text(json.dumps(models))
        tool = None
        if models:
            run_asset_tool(["dotnet", str(exporter.absolute()), str(game_path.absolute()), str(model_list.absolute()), str(directory.absolute())], show_progress=show_progress)
            tool = json.loads((directory / "exporter.json").read_text())
            if tool["valveresourceformat"].split("+", 1)[0] != EXPORTER_VERSION:
                raise ValueError(f"Expected ValveResourceFormat {EXPORTER_VERSION}")

            index = json.loads((directory / "models.json").read_text())
            if sorted(asset["source_path"] for asset in index) != models:
                raise ValueError("Exported model list differs from the captured models")

            for asset in index:
                if not load_model(directory, asset, (1 << 64) - 1):
                    raise ValueError(f"No skinned meshes exported: {asset['source_path']}")
        else:
            (directory / "models.json").write_text("[]\n")

        local_maps = Path(settings["map_geometry"]).expanduser() / str(settings["client_version"]) if settings.get("map_geometry") else None
        map_release = None
        if maps:
            map_release = json.loads((local_maps / "manifest.json").read_text()) if local_maps else manifest(version=settings["client_version"])
        if maps:
            if int(map_release["client_version"]) != game_build["client_version"]:
                raise ValueError("Awpy map release differs from the installed game")

            for field in ("patch_version", "source_revision"):
                if str(map_release[field]) != str(game_build[field]):
                    raise ValueError(f"Awpy map {field} differs from the installed game")

            (directory / "maps").mkdir()
            for name in tqdm(maps, desc="Preparing map meshes", unit="map", leave=None, disable=not show_progress):
                source = local_maps / "maps" / f"{name}.mesh" if local_maps else mesh_path(name, version=settings["client_version"])
                if local_maps and sha256(source) != map_release["maps"][name]["mesh_sha256"]:
                    raise ValueError(f"Local map geometry checksum differs: {name}")
                VisibilityChecker(source)
                shutil.copyfile(source, directory / "maps" / f"{name}.mesh")

        model_list.unlink()
        if tool is not None:
            (directory / "exporter.json").unlink()

        files = {str(path.relative_to(directory)): sha256(path) for path in sorted(directory.rglob("*")) if path.is_file()}
        details = dict(game_build=game_build, exporter=tool, awpy_map_release=map_release, files=files,
                       steam_inf_sha256=sha256(game_path / "steam.inf"), vpk_directory_sha256=sha256(game_path / "pak01_dir.vpk"))
        (directory / "assets.json").write_text(json.dumps(details, indent=2) + "\n")
        directory.rename(output)
    return output


def prepare_mask_assets(output_path, match_path, row, render_config, asset_paths, map_geometry, *, clips, show_progress=True):
    """Find or export assets that match the captured game build."""
    output_path = Path(output_path)
    dataset = output_path / "dataset"
    metadata = json.loads((match_path / "metadata.json").read_text())
    builds = metadata["game_builds"]
    if len(builds) != 1:
        raise ValueError("Mask generation requires one captured game build per match")

    supplied = asset_paths.get(builds[0]["patch_version"])
    assets = Path(supplied) if supplied else dataset / "annotations" / get_match_path(row["map"], row["match_id"]) / "assets"
    if not supplied and not assets.exists():
        steam = Path(os.environ.get("STEAM_ROOT", Path.home() / ".steam/debian-installation"))
        game = steam / "steamapps/common" / render_config["game"].get("install_name", "Counter-Strike Global Offensive") / "game/csgo"
        settings = output_path / "processing" / f"{row['match_id']}-assets.yaml"
        asset_settings = dict(client_version=read_game_build(game)["client_version"])
        if map_geometry:
            asset_settings["map_geometry"] = map_geometry
        else:
            # Build the collision mesh from the installed game if it is missing.
            from dataset.annotations.assets.map_geometry import generate_map_geometry
            geometry = output_path / "map-geometry" / row["map"]
            version = geometry / str(asset_settings["client_version"])
            if not (version / "manifest.json").is_file():
                setup_tools(show_progress=show_progress)
                generate_map_geometry(game, geometry, [row["map"]], show_progress=show_progress)
            asset_settings["map_geometry"] = str(geometry.resolve())
        settings.parent.mkdir(parents=True, exist_ok=True)
        settings.write_text(yaml.safe_dump(asset_settings))
        pose_paths = [match_path / get_clip_path(clip.round_idx, clip.pov_idx) / "poses.parquet" for clip in clips.itertuples()]
        export_assets(match_path, game, assets, settings, maps=[row["map"]], pose_paths=pose_paths, show_progress=show_progress)

    recorded = json.loads((assets / "assets.json").read_text())["game_build"]
    if any(str(recorded[key]) != str(builds[0][key]) for key in ("patch_version", "source_revision")):
        raise ValueError("Mask assets differ from the captured game build")
    return assets
