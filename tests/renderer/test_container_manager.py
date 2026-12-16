"""Check container limits, sequential clip groups and container reuse without starting Docker."""

import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from renderer.container import ContainerManager
from renderer.utils import CS2StartupError


class ContainerManagerTests(unittest.TestCase):
    def test_missing_worker_module_stops_before_starting_containers(self):
        manager = ContainerManager({"containers": 5})
        probe = SimpleNamespace(returncode=1, stdout="", stderr="No module named renderer.cs2")
        with (patch("renderer.container.subprocess.run", return_value=probe),
              patch("renderer.container.CaptureWorker") as factory):
            with self.assertRaisesRegex(RuntimeError, "No module named renderer.cs2"):
                manager.render_clips([Mock()], [Path("output")])
        factory.assert_not_called()

    def test_auto_count_respects_gpu_ram_and_cpu_limits(self):
        manager = ContainerManager({"containers": "auto"})
        for gpu, ram, cpus, expected in ((46080, 131072, 16, 5), (46080, 64000, 16, 5), (24576, 64000, 16, 4), (46080, 30000, 16, 2), (46080, 64000, 4, 1)):
            with (
                self.subTest(gpu=gpu, ram=ram, cpus=cpus),
                patch("renderer.container.subprocess.check_output", return_value=str(gpu)),
                patch.object(Path, "read_text", return_value=f"MemTotal: {ram * 1024} kB\n"),
                patch("renderer.container.os.sched_getaffinity", return_value=set(range(cpus))),
            ):
                self.assertEqual(manager._container_count(), expected)

        with (patch("renderer.container.subprocess.check_output", return_value="4096"),
              patch.object(Path, "read_text", return_value="MemTotal: 65536000 kB\n")):
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                manager._container_count()

    def test_explicit_count_needs_no_hardware_probe(self):
        with patch("renderer.container.subprocess.check_output", side_effect=AssertionError("hardware probe")):
            self.assertEqual(ContainerManager({"containers": 3})._container_count(), 3)
            for value in (0, -1, True, "5"):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    ContainerManager({"containers": value})._container_count()

    def test_reuses_workers_within_one_call_and_closes_them_before_the_next(self):
        manager = ContainerManager({"containers": 2, "capture_depth": True, "game": {"video_settings": {"setting.msaa_samples": "4"}}})
        barrier = threading.Barrier(2)
        assignments = []
        workers = []

        def make_worker():
            worker = Mock()
            worker_index = len(workers)
            workers.append(worker)

            def capture(demo, clips, outputs, config, *, on_complete=None):
                self.assertIs(config, manager.config)
                if clips[0].round_idx < 2:
                    self.assertEqual({clip.round_idx for clip in clips}, {0, 1})
                    self.assertEqual(len(clips), 6)
                else:
                    self.assertEqual(len(clips), 1)
                barrier.wait(timeout=5)
                assignments.append((worker_index, clips[0].round_idx, [clip.pov_idx for clip in clips]))
                results = list(zip(outputs, [dict(round_idx=clip.round_idx, pov_idx=clip.pov_idx) for clip in clips]))
                for result in results:
                    on_complete([result])
                return results

            worker.render_clips.side_effect = capture
            return worker

        completed = []
        def receive(results):
            for path, metadata in results:
                self.assertEqual(path, Path(f"{metadata['round_idx']}/{metadata['pov_idx']}"))
            completed.append(results[0][1]["round_idx"])

        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.tqdm.write") as report,
              patch("renderer.container.CaptureWorker", side_effect=make_worker) as factory):
            for call in range(2):
                clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=i, start_tick=0, end_tick=10) for r in (0, 1, 2) for i in range(6)]
                paths = [Path(f"{clip.round_idx}/{clip.pov_idx}") for clip in clips]
                results = manager.render_clips(clips, paths, on_complete=receive)
                self.assertEqual(len(results), 18)
                self.assertEqual(factory.call_count, (call + 1) * 2)
                self.assertEqual(report.call_count, call + 1)
                self.assertIsNone(manager.pool)
                self.assertEqual(manager.workers, [])

        self.assertEqual([completed.count(round_idx) for round_idx in (0, 1, 2)], [12, 12, 12])
        self.assertEqual({tuple(povs) for _, r, povs in assignments if r == 0}, {(0, 2, 4, 0, 2, 4), (1, 3, 5, 1, 3, 5)})
        self.assertEqual({tuple(povs) for _, r, povs in assignments if r == 2}, {(0,), (1,), (2,), (3,), (4,), (5,)})
        for worker in workers:
            self.assertEqual(worker.render_clips.call_count, 4)
            worker.close.assert_called_once()

    def test_separate_demo_calls_reset_workers_and_isolate_each_final_round(self):
        manager = ContainerManager({"containers": 1})
        workers = []
        def make_worker():
            worker = Mock()
            worker.render_clips.side_effect = lambda demo, clips, paths, config, **kwargs: [(path, {}) for path in paths]
            workers.append(worker)
            return worker

        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", side_effect=make_worker)):
            for demo, rounds in (("a.dem", (1, 4)), ("b.dem", (2, 3))):
                clips = [SimpleNamespace(demo_path=Path(demo), round_idx=r, pov_idx=i, start_tick=0, end_tick=10)
                         for r in rounds for i in range(2)]
                manager.render_clips(clips, [Path(str(i)) for i in range(len(clips))])

        calls = [(str(call.args[0]), call.args[1][0].round_idx, len(call.args[1]))
                 for worker in workers for call in worker.render_clips.call_args_list]
        self.assertEqual(calls, [("a.dem", 1, 2), ("a.dem", 4, 1), ("a.dem", 4, 1),
                                 ("b.dem", 2, 2), ("b.dem", 3, 1), ("b.dem", 3, 1)])
        self.assertEqual(len(workers), 2)
        for worker in workers:
            worker.close.assert_called_once()

    def test_balances_total_duration_across_rounds(self):
        manager = ContainerManager({"containers": 3})
        groups = []
        def make_worker():
            def capture(demo, clips, outputs, config, *, on_complete=None):
                groups.append(clips)
                return [(path, {}) for path in outputs]
            return Mock(render_clips=Mock(side_effect=capture))

        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=i // 3, pov_idx=i % 3, start_tick=i*1000, end_tick=i*1000+duration)
                 for i, duration in enumerate((100, 90, 80, 20, 10, 10, 1))]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", side_effect=make_worker)):
            manager.render_clips(clips, [Path(str(i)) for i in range(len(clips))])
        regular = [group for group in groups if group[0].round_idx != 2]
        self.assertEqual(len(regular), 3)
        durations = [sum(clip.end_tick-clip.start_tick for clip in group) for group in regular]
        self.assertLessEqual(max(durations)-min(durations), 10)
        for group in regular:
            self.assertEqual([(clip.round_idx, clip.pov_idx) for clip in group], sorted((clip.round_idx, clip.pov_idx) for clip in group))
        final = [group for group in groups if group[0].round_idx == 2]
        self.assertEqual([len(group) for group in final], [1])

    def test_reports_a_group_before_other_group_finishes(self):
        manager = ContainerManager({"containers": 2})
        uploaded = threading.Event()

        def make_worker():
            def capture(demo, clips, outputs, config, *, on_complete=None):
                if clips[0].pov_idx == 1:
                    self.assertTrue(uploaded.wait(timeout=5))
                results = [(outputs[0], {"pov_idx": clips[0].pov_idx})]
                on_complete(results)
                return results
            return Mock(render_clips=Mock(side_effect=capture))

        def receive(results):
            if results[0][1]["pov_idx"] == 0:
                uploaded.set()

        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=0, pov_idx=i, start_tick=0, end_tick=10) for i in range(2)]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", side_effect=make_worker)):
            manager.render_clips(clips, [Path("a"), Path("b")], on_complete=receive)
        self.assertTrue(uploaded.is_set())

    def test_reports_each_clip_before_its_sequence_finishes_on_the_calling_thread(self):
        manager = ContainerManager({"containers": 1})
        received = threading.Event()
        caller = threading.get_ident()
        notifications = []

        def capture(demo, clips, outputs, config, *, on_complete=None):
            results = []
            for clip, output in zip(clips, outputs):
                result = (output, {"round_idx": clip.round_idx})
                results.append(result)
                on_complete([result])
                self.assertTrue(received.wait(timeout=5))
            return results

        def receive(results):
            self.assertEqual(threading.get_ident(), caller)
            notifications.extend(results)
            received.set()

        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=0, start_tick=r*100, end_tick=r*100+10) for r in range(3)]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", return_value=Mock(render_clips=Mock(side_effect=capture)))):
            results = manager.render_clips(clips, [Path(str(i)) for i in range(3)], on_complete=receive)
        self.assertEqual(len(results), 3)
        self.assertEqual([row["round_idx"] for _, row in notifications], [0, 1, 2])

    def test_callback_failure_waits_for_captures_before_cleanup(self):
        manager = ContainerManager({"containers": 2})
        started = threading.Event()
        released = threading.Event()
        finished = threading.Event()
        workers = []

        def make_worker():
            worker = Mock()
            workers.append(worker)
            def capture(demo, clips, paths, config, *, on_complete=None):
                if clips[0].pov_idx == 0:
                    self.assertTrue(started.wait(timeout=5))
                else:
                    started.set()
                    self.assertTrue(released.wait(timeout=5))
                    finished.set()
                results = [(paths[0], {})]
                on_complete(results)
                return results
            worker.render_clips.side_effect = capture
            worker.close.side_effect = lambda: self.assertTrue(finished.is_set())
            return worker

        def receive(results):
            released.set()
            raise RuntimeError("upload failed")

        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=0, pov_idx=i, start_tick=0, end_tick=10) for i in range(2)]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", side_effect=make_worker)):
            with self.assertRaisesRegex(RuntimeError, "upload failed"):
                manager.render_clips(clips, [Path("a"), Path("b")], on_complete=receive)
        self.assertTrue(finished.is_set())
        for worker in workers:
            worker.close.assert_called_once()

    def test_free_worker_starts_longest_final_pov_before_other_regular_group_finishes(self):
        manager = ContainerManager({"containers": 2})
        slow_started = threading.Event()
        final_started = threading.Event()
        final_order = []
        caller = threading.get_ident()
        notifications = []

        def capture(demo, clips, outputs, config, *, on_complete=None):
            if clips[0].round_idx == 0:
                if clips[0].pov_idx == 1:
                    slow_started.set()
                    self.assertTrue(final_started.wait(timeout=5))
                else:
                    self.assertTrue(slow_started.wait(timeout=5))
            else:
                self.assertEqual(len(clips), 1)
                final_order.append(clips[0].pov_idx)
                final_started.set()
            results = [(path, {"pov_idx": clip.pov_idx}) for clip, path in zip(clips, outputs)]
            on_complete(results)
            return results

        def receive(results):
            self.assertEqual(threading.get_ident(), caller)
            notifications.extend(results)

        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=p, start_tick=0, end_tick=t)
                 for r, p, t in ((0, 0, 100), (0, 1, 90), (1, 0, 10), (1, 1, 30), (1, 2, 20))]
        paths = [Path(str(i)) for i in range(len(clips))]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", side_effect=lambda: Mock(render_clips=Mock(side_effect=capture)))):
            results = manager.render_clips(clips, paths, on_complete=receive)
        self.assertEqual(final_order[0], 1)
        self.assertCountEqual(final_order, [0, 1, 2])
        self.assertCountEqual(results, notifications)
        self.assertEqual({path for path, _ in results}, set(paths))

    def test_capture_failure_stops_assigning_final_povs_and_closes_workers(self):
        manager = ContainerManager({"containers": 1})
        worker = Mock()
        worker.render_clips.side_effect = RuntimeError("capture failed")
        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=0, start_tick=0, end_tick=10) for r in (0, 1)]
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", return_value=worker)):
            with self.assertRaisesRegex(RuntimeError, "capture failed"):
                manager.render_clips(clips, [Path("a"), Path("b")])
        worker.render_clips.assert_called_once()
        worker.close.assert_called_once()
        self.assertIsNone(manager.pool)
        self.assertEqual(manager.workers, [])

    def test_final_round_startup_failure_retries_once_in_a_fresh_worker(self):
        for retry_fails in (False, True):
            with self.subTest(retry_fails=retry_fails):
                manager = ContainerManager({"containers": 1})
                first, replacement = Mock(), Mock()
                clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=0, start_tick=0, end_tick=10) for r in (0, 1)]
                paths = [Path("regular"), Path("final")]
                reported = []

                def save(demo, clips, outputs, config, *, on_complete):
                    rows = [(outputs[0], {})]
                    on_complete(rows)
                    return rows

                def capture_final(*args, **kwargs):
                    first.close.assert_called_once()
                    if retry_fails:
                        raise CS2StartupError("startup timeout")
                    return save(*args, **kwargs)

                def capture_first(*args, **kwargs):
                    if args[1] == clips[:1]:
                        return save(*args, **kwargs)
                    raise CS2StartupError("VCon bind failed")

                first.render_clips.side_effect = capture_first
                replacement.render_clips.side_effect = capture_final
                with (patch.object(manager, "_check_renderer_image"),
                      patch("renderer.container.CaptureWorker", side_effect=[first, replacement]) as factory):
                    if retry_fails:
                        with self.assertRaisesRegex(RuntimeError, r"(?s)VCon bind failed.*startup timeout"):
                            manager.render_clips(clips, paths, on_complete=reported.extend)
                    else:
                        self.assertEqual(manager.render_clips(clips, paths, on_complete=reported.extend), [(path, {}) for path in paths])

                self.assertEqual(factory.call_count, 2)
                self.assertEqual(replacement.render_clips.call_args.args[1:3], (clips[1:], paths[1:]))
                self.assertEqual(reported, [(path, {}) for path in (paths[:1] if retry_fails else paths)])
                replacement.close.assert_called_once()

    def test_interrupt_wakes_active_worker_before_cleanup(self):
        manager = ContainerManager({"containers": 1})
        worker = Mock()
        clips = [SimpleNamespace(demo_path=Path("demo.dem"), round_idx=r, pov_idx=0, start_tick=0, end_tick=10) for r in (0, 1)]
        outputs = [Path("a"), Path("b")]
        stopped = threading.Event()

        def capture(demo, clips, outputs, config, *, on_complete):
            on_complete([(outputs[0], {})])
            if worker.interrupted.wait(timeout=2):
                stopped.set()
            return []

        def interrupt(_completed):
            raise KeyboardInterrupt

        worker.render_clips.side_effect = capture
        worker.close.side_effect = lambda: self.assertTrue(stopped.is_set())
        with (patch.object(manager, "_check_renderer_image"),
              patch("renderer.container.CaptureWorker", return_value=worker)):
            with self.assertRaises(KeyboardInterrupt):
                manager.render_clips(clips, outputs, on_complete=interrupt)
        self.assertTrue(stopped.is_set())
        worker.render_clips.assert_called_once()
        worker.close.assert_called_once()

    def test_cleanup_saves_shaders_then_closes_containers_together(self):
        manager = ContainerManager({"containers": 2})
        saved = threading.Event()
        closing = threading.Barrier(2)
        workers = [Mock(), Mock()]
        manager.workers = workers[:]

        def save():
            saved.set()
            return True

        def close():
            self.assertTrue(saved.is_set())
            closing.wait(timeout=5)

        workers[0]._save_shader_cache.side_effect = save
        for worker in workers:
            worker.close.side_effect = close
        with self.assertNoLogs(level="ERROR"):
            manager._close()
        workers[0]._save_shader_cache.assert_called_once()
        workers[1]._save_shader_cache.assert_not_called()
        for worker in workers:
            worker.close.assert_called_once()
        self.assertEqual(manager.workers, [])
