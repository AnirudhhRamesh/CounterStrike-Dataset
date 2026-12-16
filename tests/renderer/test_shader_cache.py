"""Check shader reuse and cleanup without starting a container or querying a real GPU."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from renderer.container import CaptureWorker, ContainerManager


class ShaderCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = {"shader_cache": str(self.root / "saved")}
        self.saved = self.root / "saved/NVIDIA_L40S-595.99.02/nvidiav1"
        gpu = patch("renderer.container.subprocess.check_output", return_value="NVIDIA L40S, 595.99.02\n")
        gpu.start()
        self.addCleanup(gpu.stop)

    def worker(self, name):
        worker = CaptureWorker.__new__(CaptureWorker)
        worker.folder = self.root / name
        worker.folder.mkdir()
        worker.shader_cache = None
        worker.has_captured = False
        return worker

    def test_missing_saved_cache_leaves_ami_cache_unchanged(self):
        ami = self.root / "steam/steamapps/shadercache/730/nvidiav1"
        ami.mkdir(parents=True)
        (ami / "compiled").write_bytes(b"AMI cache")
        worker = self.worker("worker")
        worker.steam = self.root / "steam"
        worker._restore_shader_cache(self.config)
        self.assertFalse((worker.folder / "upper/steamapps/shadercache/730/nvidiav1").exists())
        self.assertEqual((ami / "compiled").read_bytes(), b"AMI cache")

    def test_workers_get_independent_copies_of_the_saved_cache(self):
        self.saved.mkdir(parents=True)
        (self.saved / "compiled").write_bytes(b"saved cache")
        targets = []
        for name in ("first", "second"):
            worker = self.worker(name)
            worker._restore_shader_cache(self.config)
            targets.append(worker.folder / "upper/steamapps/shadercache/730/nvidiav1/compiled")
            self.assertEqual(targets[-1].read_bytes(), b"saved cache")
        targets[0].write_bytes(b"worker changes")
        self.assertEqual(targets[1].read_bytes(), b"saved cache")
        self.assertEqual((self.saved / "compiled").read_bytes(), b"saved cache")

    def test_different_gpu_or_driver_uses_a_separate_cache(self):
        self.saved.mkdir(parents=True)
        (self.saved / "compiled").write_bytes(b"L40S cache")
        for index, identity in enumerate(("NVIDIA L40S, 596.00", "NVIDIA RTX 4090, 595.99.02")):
            worker = self.worker(str(index))
            with patch("renderer.container.subprocess.check_output", return_value=identity):
                worker._restore_shader_cache(self.config)
            self.assertNotEqual(worker.shader_cache, self.saved)
            self.assertFalse((worker.folder / "upper/steamapps/shadercache/730/nvidiav1").exists())

    def test_successful_capture_replaces_the_saved_cache(self):
        worker = self.worker("worker")
        worker._restore_shader_cache(self.config)
        self.saved.mkdir()
        (self.saved / "compiled").write_bytes(b"old cache")
        source = worker.folder / "steam/steamapps/shadercache/730/nvidiav1"
        source.mkdir(parents=True)
        (source / "compiled").write_bytes(b"new cache")
        self.assertFalse(worker._save_shader_cache())
        self.assertEqual((self.saved / "compiled").read_bytes(), b"old cache")
        worker.has_captured = True
        self.assertTrue(worker._save_shader_cache())
        self.assertEqual((self.saved / "compiled").read_bytes(), b"new cache")
        self.assertFalse(list(self.saved.parent.glob(".shaders-*")))

    def test_copy_failure_keeps_the_previous_cache(self):
        worker = self.worker("worker")
        worker._restore_shader_cache(self.config)
        self.saved.mkdir()
        (self.saved / "compiled").write_bytes(b"old cache")
        (worker.folder / "steam/steamapps/shadercache/730/nvidiav1").mkdir(parents=True)
        worker.has_captured = True
        with patch("renderer.container.shutil.copytree", side_effect=OSError("copy failed")):
            with self.assertRaisesRegex(OSError, "copy failed"):
                worker._save_shader_cache()
        self.assertEqual((self.saved / "compiled").read_bytes(), b"old cache")

    def test_replacement_failure_restores_the_previous_cache(self):
        worker = self.worker("worker")
        worker._restore_shader_cache(self.config)
        self.saved.mkdir()
        (self.saved / "compiled").write_bytes(b"old cache")
        (worker.folder / "steam/steamapps/shadercache/730/nvidiav1").mkdir(parents=True)
        worker.has_captured = True
        rename = Path.rename

        def fail_replacement(source, target):
            if source.name == "nvidiav1" and source.parent.name.startswith(".shaders-"):
                raise OSError("replacement failed")
            return rename(source, target)

        with patch.object(Path, "rename", autospec=True, side_effect=fail_replacement):
            with self.assertRaisesRegex(OSError, "replacement failed"):
                worker._save_shader_cache()
        self.assertEqual((self.saved / "compiled").read_bytes(), b"old cache")

    def test_cache_save_failure_still_closes_every_worker(self):
        manager = ContainerManager({"containers": 2})
        first = Mock(container="first")
        first._save_shader_cache.side_effect = OSError("cache disk full")
        second = Mock(container="second")
        second._save_shader_cache.return_value = False
        manager.workers = [first, second]
        with self.assertLogs(level="ERROR"):
            manager._close()
        first.close.assert_called_once()
        second.close.assert_called_once()
        self.assertEqual(manager.workers, [])
