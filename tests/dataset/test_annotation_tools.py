"""Check pinned tool downloads and automatic cache discovery."""

import io
import tarfile
import zipfile

import pytest

from dataset.annotations.assets import tools


def test_setup_uses_cache_and_reuses_completed_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tools.platform, "machine", lambda: "x86_64")
    downloads = []

    def download(url, output, checksum):
        downloads.append(url)
        if url.endswith(".zip"):
            with zipfile.ZipFile(output, "w") as package:
                for name in ("Source2Viewer-CLI", "libSkiaSharp.so", "libspirv-cross.so"):
                    package.writestr(name, b"tool")
        else:
            with tarfile.open(output, "w:gz") as package:
                for name in ("process_geometry.py", "lib.py"):
                    body = b"# pinned converter"
                    entry = tarfile.TarInfo(f"awpy-data-{tools.AWPY_DATA_COMMIT}/scripts/{name}")
                    entry.size = len(body)
                    package.addfile(entry, io.BytesIO(body))

    monkeypatch.setattr(tools, "_download", download)
    cli, awpy_data = tools.setup_tools()
    assert cli.is_file() and cli.stat().st_mode & 0o111
    assert (awpy_data / "scripts/process_geometry.py").is_file()
    assert cli.parent.parent == tmp_path / "counterstrike/tools"
    assert tools.setup_tools() == (cli, awpy_data)
    assert len(downloads) == 2


def test_download_rejects_changed_archive(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"changed archive")
    with pytest.raises(ValueError, match="checksum"):
        tools._download(source.as_uri(), tmp_path / "download", "0" * 64)


def test_failed_download_leaves_no_finished_install(tmp_path, monkeypatch):
    monkeypatch.setattr(tools.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tools.platform, "machine", lambda: "x86_64")

    def fail(*args):
        raise OSError("download interrupted")

    monkeypatch.setattr(tools, "_download", fail)
    with pytest.raises(OSError, match="interrupted"):
        tools.setup_tools(tmp_path)
    cli, _ = tools.tool_paths(tmp_path)
    assert not cli.parent.exists()
    assert list(tmp_path.iterdir()) == []
