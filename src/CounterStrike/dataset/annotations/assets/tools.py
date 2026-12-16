"""Install and run the tools that prepare annotation assets."""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

SOURCE2VIEWER_VERSION = "20.1"
AWPY_DATA_COMMIT = "7c73907f74521d271f0eb40bcbe14a4912184e05"
SOURCE2VIEWER_SHA256 = "29d25a6d6b62377fc5386c3e5145b0a2180a401a50041afe9494b3f503deaef5"
AWPY_DATA_SHA256 = "3b88443332b2129b710ce999495aa700dfd3a33d8f5588748234f4b813afabdd"


def tools_path():
    """Keep downloaded tools outside the repository, under the user's cache directory."""
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser() / "counterstrike/tools"


def tool_paths(cache=None):
    """Return the pinned executable and Awpy source directories."""
    root = Path(cache).expanduser() if cache is not None else tools_path()
    return root / f"source2viewer-{SOURCE2VIEWER_VERSION}" / "Source2Viewer-CLI", root / f"awpy-data-{AWPY_DATA_COMMIT}"


def _download(url, output, checksum):
    """Download an archive and verify its pinned checksum before extracting it."""
    with urllib.request.urlopen(url, timeout=120) as source, output.open("wb") as target:
        shutil.copyfileobj(source, target)
    with output.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != checksum:
        raise ValueError(f"Tool archive checksum differs: {url}")


def setup_tools(cache=None, *, show_progress=True):
    """Download the Linux x86-64 tools once and reuse their completed installations."""
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise RuntimeError("The capture tools currently support Linux x86-64")

    cli, awpy_data = tool_paths(cache)
    root = cli.parent.parent
    root.mkdir(parents=True, exist_ok=True)
    releases = [
        (cli.parent, f"https://github.com/ValveResourceFormat/ValveResourceFormat/releases/download/{SOURCE2VIEWER_VERSION}/cli-linux-x64.zip", SOURCE2VIEWER_SHA256),
        (awpy_data, f"https://codeload.github.com/pnxenopoulos/awpy-data/tar.gz/{AWPY_DATA_COMMIT}", AWPY_DATA_SHA256),
    ]
    for destination, url, checksum in releases:
        if destination.exists():
            installed = json.loads((destination / "installation.json").read_text())
            if installed["archive_sha256"] != checksum:
                raise ValueError(f"Installed tool differs from the pinned release: {destination}")
            continue

        if show_progress:
            print(f"Installing {destination.name}", flush=True)

        with tempfile.TemporaryDirectory(prefix=".tool-download-", dir=root) as temporary:
            directory = Path(temporary)
            archive = directory / "archive"
            _download(url, archive, checksum)
            output = directory / "installed"
            output.mkdir()
            if destination == cli.parent:
                with zipfile.ZipFile(archive) as package:
                    for name in ("Source2Viewer-CLI", "libSkiaSharp.so", "libspirv-cross.so"):
                        (output / name).write_bytes(package.read(name))
                (output / "Source2Viewer-CLI").chmod(0o755)
            else:
                with tarfile.open(archive) as package:
                    package.extractall(directory / "source", filter="data")
                shutil.copytree(directory / "source" / f"awpy-data-{AWPY_DATA_COMMIT}", output, dirs_exist_ok=True)

            (output / "installation.json").write_text(json.dumps(dict(url=url, archive_sha256=checksum), indent=2) + "\n")
            output.rename(destination)
    return cli, awpy_data


def run_asset_tool(command, *, show_progress, cwd=None):
    """Keep tool output off the progress table and show recent output on failure."""
    if show_progress:
        subprocess.run(command, cwd=cwd, check=True)
        return

    try:
        subprocess.run(command, cwd=cwd, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except subprocess.CalledProcessError as error:
        if error.stdout:
            error.add_note(error.stdout[-4000:].strip())
        raise
