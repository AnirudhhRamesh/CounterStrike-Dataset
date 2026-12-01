"""Manage CS2 containers and share a demo's clips between them."""

import fcntl
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from importlib.resources import files
from pathlib import Path
from queue import Empty, Queue
from threading import Event

from tqdm import tqdm

from renderer.utils import CS2StartupError, get_clip_path, ticks_per_frame, ticks_to_seconds, write_json


class ContainerManager:
    """Share a demo's clips across reusable CS2 containers on this machine."""

    def __init__(self, config):
        self.config = config
        self.workers = []
        self.pool = None

    def _container_count(self):
        """Choose how many containers fit the machine, or use the configured count."""
        containers = self.config["containers"]
        if containers != "auto":
            if type(containers) is not int or containers < 1:
                raise ValueError("containers must be 'auto' or a positive integer")
            return containers

        gpu_mib = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).strip())
        memory = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        ram_mib = int(memory["MemTotal"].split()[0]) // 1024

        # Budget 5 GiB of GPU memory, 10 GiB of RAM and three vCPUs per container.
        # Three vCPUs gives five containers on G6e.4xlarge, the fastest count in our warm-render benchmark.
        count = min((gpu_mib - 4096) // 5120, (ram_mib - 8192) // 10240, len(os.sched_getaffinity(0)) // 3)
        if count < 1:
            raise RuntimeError("Insufficient GPU memory, RAM or CPUs for one capture container")
        return count

    def _check_renderer_image(self):
        """Check that the installed image contains the capture worker."""
        probe = subprocess.run(
            ["sudo", "-n", "docker", "run", "--rm", "--pull=never", "--network", "none",
             "--entrypoint", "python3", "counterstrike-nvenc", "-c", "import renderer.cs2"],
            capture_output=True, text=True,
        )
        if probe.returncode:
            raise RuntimeError(
                "The counterstrike-nvenc image could not start the capture worker. "
                "From the repository root, build it with:\n"
                "sudo docker build -t counterstrike-nvenc -f src/CounterStrike/renderer/docker/Dockerfile .\n"
                f"{probe.stderr.strip() or probe.stdout.strip()}"
            )

    def render_clips(self, clips, output_paths, *, on_complete=None, on_status=None):
        """Render one demo's clips and close its containers before returning the results."""
        if not clips:
            return []

        self._check_renderer_image()

        video_settings = self.config.get("game", {}).get("video_settings", {})
        if self.config.get("capture_depth", False) and str(video_settings.get("setting.msaa_samples")) != "0":
            tqdm.write("Depth capture disables MSAA to record one depth sample per pixel.", file=sys.stderr)

        demo = clips[0].demo_path
        entries = list(zip(clips, output_paths))
        results = []
        ready = Queue()
        stopping = Event()
        interrupted = Event()
        self.count = self._container_count()
        try:
            count = min(self.count, len(entries))
            self.pool = ThreadPoolExecutor(max_workers=count)
            for _ in range(count):
                worker = CaptureWorker()
                worker.interrupted = interrupted
                self.workers.append(worker)

            last_round = max(clip.round_idx for clip, _ in entries)
            regular = [entry for entry in entries if entry[0].round_idx != last_round]
            final = [entry for entry in entries if entry[0].round_idx == last_round]

            # Balance total clip duration, then render each container's clips in round order.
            groups = [[] for _ in range(count)]
            durations = [0] * count
            for clip, output in sorted(regular, key=lambda entry: entry[0].end_tick - entry[0].start_tick, reverse=True):
                index = min(range(count), key=lambda index: durations[index])
                groups[index].append((clip, output))
                durations[index] += clip.end_tick - clip.start_tick
            for group in groups:
                group.sort(key=lambda entry: (entry[0].round_idx, entry[0].pov_idx))

            # Give free containers the longest remaining final-round POV first.
            final_jobs = Queue()
            for entry in sorted(final, key=lambda entry: entry[0].end_tick - entry[0].start_tick, reverse=True):
                final_jobs.put(entry)

            def capture(index, group):
                worker = self.workers[index]
                completed = []
                try:
                    if group and not stopping.is_set():
                        selected = [clip for clip, _ in group]
                        paths = [path for _, path in group]
                        completed.extend(worker.render_clips(demo, selected, paths, self.config, on_complete=ready.put))

                    # A victory screen can survive a seek; each final-round POV needs a fresh CS2 process.
                    while not stopping.is_set():
                        try:
                            clip, path = final_jobs.get_nowait()
                        except Empty:
                            break
                        try:
                            saved = worker.render_clips(demo, [clip], [path], self.config, on_complete=ready.put)
                        except CS2StartupError as first_error:
                            if stopping.is_set():
                                raise
                            worker.close()
                            if interrupted.is_set():
                                raise CancelledError("Capture interrupted")
                            if stopping.is_set():
                                raise
                            worker = CaptureWorker()
                            worker.interrupted = interrupted
                            self.workers[index] = worker
                            try:
                                saved = worker.render_clips(demo, [clip], [path], self.config, on_complete=ready.put)
                            except CancelledError:
                                raise
                            except Exception as retry_error:
                                raise RuntimeError(f"Final-round startup retry failed for {path}\nFirst attempt: {first_error}\nRetry: {retry_error}") from retry_error
                        completed.extend(saved)
                except BaseException:
                    stopping.set()
                    raise
                return completed

            futures = [self.pool.submit(capture, index, group) for index, group in enumerate(groups)]
            first_clip_saved = False
            next_status_update = 0

            # Report clips on this thread while the containers continue rendering.
            while any(not future.done() for future in futures) or not ready.empty():
                if on_status is not None and time.monotonic() >= next_status_update:
                    workers_ready = sum(worker.is_ready for worker in self.workers)
                    if first_clip_saved:
                        on_status("rendering")
                    elif workers_ready < count:
                        on_status(f"launching containers ({workers_ready}/{count} ready)")
                    else:
                        on_status("waiting for first clip")
                    next_status_update = time.monotonic() + 1

                try:
                    completed = ready.get(timeout=0.1)
                except Empty:
                    continue
                first_clip_saved = True
                if on_complete is not None:
                    on_complete(completed)

            for future in as_completed(futures):
                results.extend(future.result())
        except KeyboardInterrupt:
            stopping.set()
            interrupted.set()
            raise
        finally:
            stopping.set()
            self._close()
        return results

    def _close(self):
        """Wait for captures, save shaders and remove this call's containers."""
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None

        workers, self.workers = self.workers, []
        for worker in workers:
            try:
                if worker._save_shader_cache():
                    break
            except Exception:
                logging.exception("Could not save shaders from container %s", worker.container)

        def close_worker(worker):
            try:
                worker.close()
            except Exception:
                # Try every container even if one cannot be removed.
                logging.exception("Could not close capture container %s", worker.container)

        # Remove independent containers together rather than waiting for each one in turn.
        if workers:
            with ThreadPoolExecutor(max_workers=len(workers)) as pool:
                list(pool.map(close_worker, workers))


class CaptureWorker:
    """Render clips one after another in one reusable CS2 container."""

    def __init__(self):
        """Prepare the folders used by this worker's container."""
        self.folder = Path(tempfile.mkdtemp(prefix="cs2-capture-", dir=os.environ.get("RENDER_SCRATCH"))).resolve()
        self.container = f"cs2-capture-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.display_process = None
        self.mounted = False
        self.display_lock = None
        self.config = None
        self.closed = False
        self.shader_cache = None
        self.has_captured = False
        self.is_ready = False
        self.interrupted = Event()

        # Use one installed game version; older demos may need a different game and CSDM controller.
        self.steam = Path(os.environ.get("STEAM_ROOT", Path.home() / ".steam/debian-installation")).resolve()

        for name in ("home/.steam/debian-installation", "upper", "overlay-work", "steam", "display", "artifacts", "runtime", "input"):
            (self.folder / name).mkdir(parents=True, exist_ok=True)
        (self.folder / "home").chmod(0o700)

        for source in (Path.home() / ".steam").iterdir():
            if source.is_symlink():
                (self.folder / "home/.steam" / source.name).symlink_to(os.readlink(source))

        for name in ("registry.vdf", "exportedsettings.json"):
            source = Path.home() / ".steam" / name
            if source.exists():
                shutil.copy2(source, self.folder / "home/.steam" / name)

    def _restore_shader_cache(self, config):
        """Give this worker a private copy of the saved shaders for its GPU and driver."""
        gpu, driver = subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip().split(",", 1)
        cache_root = Path(config["shader_cache"]).expanduser().resolve()
        self.shader_cache = cache_root / f"{gpu.strip().replace(' ', '_')}-{driver.strip()}" / "nvidiav1"
        self.shader_cache.parent.mkdir(parents=True, exist_ok=True)

        # Copy into the private files before mounting Steam; the shared installation stays unchanged.
        target = self.folder / "upper/steamapps/shadercache/730/nvidiav1"
        with (self.shader_cache.parent / "cache.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            if self.shader_cache.exists():
                shutil.copytree(self.shader_cache, target)

    def _save_shader_cache(self):
        """Save shaders after a successful capture so later workers can reuse them."""
        if not self.has_captured or self.shader_cache is None:
            return False

        source = self.folder / "steam/steamapps/shadercache/730/nvidiav1"
        if not source.exists():
            return False

        # Finish copying before replacing the saved cache, and keep readers out during replacement.
        with tempfile.TemporaryDirectory(prefix=".shaders-", dir=self.shader_cache.parent) as temp:
            copied = Path(temp) / "nvidiav1"
            previous = Path(temp) / "previous"
            shutil.copytree(source, copied)
            with (self.shader_cache.parent / "cache.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.shader_cache.exists():
                    self.shader_cache.rename(previous)
                try:
                    copied.rename(self.shader_cache)
                except Exception:
                    if previous.exists():
                        previous.rename(self.shader_cache)
                    raise
        return True

    def start(self, config):
        """Start a separate display and CS2 container for this worker."""
        self.config = config
        video = config["video"]
        ticks_per_frame(video["fps"])
        if config.get("capture_depth", False) and not config.get("capture_poses", False):
            raise ValueError("Enable capture_poses with capture_depth to keep depth and RGB synchronized")

        if any(type(video[name]) is not int or video[name] < 100 or video[name] % 2 for name in ("width", "height")):
            raise ValueError("Video width and height must be even integers of at least 100 pixels")

        if (video["preset"], video["tune"], video["rc"], video["pixel_format"]) != ("p5", "hq", "vbr", "yuv420p"):
            raise ValueError("GPU capture currently requires P5/HQ/VBR/yuv420p")

        self._restore_shader_cache(config)

        # Give this worker its own writable view of the shared Steam installation.
        # Keep file data in the shared installation when only its permissions or timestamps change.
        mount_options = f"lowerdir={self.steam},upperdir={self.folder}/upper,workdir={self.folder}/overlay-work,metacopy=on"
        subprocess.run(["sudo", "-n", "mount", "-t", "overlay", "overlay", "-o", mount_options, str(self.folder / "steam")], check=True)
        self.mounted = True

        display_env = self._start_display(video)

        # Pass the game paths, graphics settings and capture paths into the container.
        game = self.steam / "steamapps/common" / config["game"].get("install_name", "Counter-Strike Global Offensive")

        # The pose capture code reads demo ticks on game builds with a known interface.
        slot = None
        if video["fps"] == 32 and config.get("capture_poses", False):
            version = dict(line.split("=", 1) for line in (game / "game/csgo/steam.inf").read_text().splitlines() if "=" in line).get("PatchVersion")
            slot = {"1.41.4.1": 67, "1.41.8.1": 69, "1.41.9.0": 69}.get(version)

        capture_env = dict(
            HOME=str(Path.home()),
            STEAM_ROOT=str(self.steam),
            CS2_INSTALL=str(game),
            NVIDIA_DRIVER_CAPABILITIES="all",
            DISPLAY=display_env["DISPLAY"],
            XAUTHORITY=display_env["XAUTHORITY"],
            XDG_RUNTIME_DIR=str(self.folder / "runtime"),
            RENDER_JOB=str(self.folder),
            CS2_CSDM_PLUGIN_BINARY=config["game"].get("csdm_plugin", "/usr/local/lib/csdm/libserver.so"),
            CS2_STEAM_MANIFEST=config["game"].get("steam_manifest", str(self.steam / "steamapps/appmanifest_730.acf")),
            CS2_CAPTURE_GATE_LOG_FILE=str(game / "game/bin/linuxsteamrt64/csdm.log"),
            RGB_CAPTURE_TIMEOUT_S="900",
            RGB_CAPTURE_LOG_FILE=str(self.folder / "layer.log"),
            CS2_EXTRA_CVARS="; ".join(f"{key} {value}" for key, value in config["game"]["cvars"].items()),
            CS2_THREADS=str(config["game"]["threads"]),
            CAPTURE_WIDTH=str(video["width"]),
            CAPTURE_HEIGHT=str(video["height"]),
            CAPTURE_FPS=str(video["fps"]),
            CAPTURE_POSES="1" if config.get("capture_poses", False) else "0",
            CAPTURE_DEPTH="1" if config.get("capture_depth", False) else "0",
            NVENC_CQ=str(video["cq"]),
            FLAC_COMPRESSION=str(config["audio"]["compression_level"]),
        )
        if slot is not None:
            capture_env["CS2_DEMO_PLAYER_SLOT"] = str(slot)

        (self.folder / "capture.env").write_text("".join(f"{key}={value}\n" for key, value in capture_env.items()))

        compose_env = dict(
            CAPTURE_WORK=str(self.folder),
            RENDER_HOME=str(Path.home()),
            STEAM_ROOT=str(self.steam),
            CS2_GAME=str(game / "game"),
            CS2_XORG_SOCKET=f"/tmp/.X11-unix/X{display_env['DISPLAY'][1:]}",
            CS2_HOSTNAME=socket.gethostname(),
            CS2_UID=str(os.getuid()),
            CS2_GID=str(os.getgid()),
        )

        compose_file = str(files("renderer").joinpath("docker/compose.yaml"))
        self.compose = ["sudo", "-n", "docker", "compose", "--progress", "quiet", "--env-file", str(self.folder / "compose.env"), "-p", self.container, "-f", compose_file]
        (self.folder / "compose.env").write_text("".join(f"{key}={json.dumps(value)}\n" for key, value in compose_env.items()))

        subprocess.run(self.compose + ["run", "--detach", "--name", self.container, "renderer"], check=True, stdout=subprocess.DEVNULL)
        self.wait_for_file("ready", timeout=660)
        self.is_ready = True

    def _start_display(self, video):
        """Reserve a display and start it at the requested resolution."""
        for number in range(20, 100):
            lock = Path(f"/tmp/cs2-render-display-{number}")
            try:
                lock.mkdir()
            except FileExistsError:
                continue
            if Path(f"/tmp/.X11-unix/X{number}").exists():
                lock.rmdir()
                continue
            self.display_lock = lock
            break
        else:
            raise RuntimeError("No free renderer display")

        display = f":{number}"
        env = dict(
            os.environ,
            CS2_SESSION_DIR=str(self.folder / "display"),
            CS2_NONINTERACTIVE="1",
            DISPLAY=display,
            XAUTHORITY=str(self.folder / "display/Xauthority"),
        )
        with (self.folder / "display.log").open("w") as log:
            command = ["bash", str(files("renderer").joinpath("docker/start-display.sh")), display, str(video["width"]), str(video["height"])]
            # Keep access to the terminal's sudo credentials while giving Xorg its own process group.
            self.display_process = subprocess.Popen(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, process_group=0,
            )

        for _ in range(100):
            self._check_interrupted()
            if subprocess.run(["xdpyinfo"], env=env, capture_output=True).returncode == 0:
                break
            if self.display_process.poll() is not None:
                raise RuntimeError(f"Display failed: {self.folder}/display.log")
            time.sleep(0.2)
        else:
            raise RuntimeError("Display failed to become ready")

        return env

    def _check_interrupted(self):
        """Stop waiting when the main thread receives Ctrl+C."""
        if self.interrupted.is_set():
            raise CancelledError("Capture interrupted")

    def _check_container(self):
        """Raise an error if capture failed or the container stopped."""
        error_path = self.folder / "error.json"
        if error_path.exists():
            message = error_path.read_text()
            if json.loads(message).get("startup_failure"):
                raise CS2StartupError(message)
            raise RuntimeError(message)

        container_state = subprocess.run(["sudo", "-n", "docker", "inspect", "--format", "{{.State.Running}}", self.container], capture_output=True, text=True)
        if container_state.returncode or container_state.stdout.strip() != "true":
            # Keep the container until cleanup so its startup error is still available.
            logs = subprocess.run(["sudo", "-n", "docker", "logs", "--tail", "30", self.container], capture_output=True, text=True)
            details = "\n".join(part.strip() for part in (logs.stdout, logs.stderr) if part.strip())
            raise RuntimeError(f"Capture container exited: {self.container}\n{details}")

    def wait_for_file(self, filename, timeout):
        """Check once per second until the container writes the requested file."""
        file_path = self.folder / filename
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self._check_interrupted()
            if file_path.exists():
                return

            self._check_container()
            time.sleep(1)
        raise TimeoutError(f"Capture timed out; inspect docker logs {self.container}")

    def _prepare_capture(self, demo, config):
        """Prepare this worker's demo and graphics settings for capture."""
        if self.config is None:
            self.start(config)
        if self.config != config:
            raise ValueError("A worker uses one rendering configuration")

        # Edit the video settings in this worker's private Steam files.
        settings = dict(config.get("game", {}).get("video_settings", {}))
        settings.update({"setting.defaultres": str(config["video"]["width"]), "setting.defaultresheight": str(config["video"]["height"])})
        if config.get("capture_depth", False):
            settings["setting.msaa_samples"] = "0"

        userdata = self.folder / "steam/userdata"
        video_config = next(userdata.glob("*/730/local/cfg/cs2_video.txt"), None)
        if video_config is None:
            account = next(userdata.glob("*/config/localconfig.vdf")).parents[1]
            video_config = account / "730/local/cfg/cs2_video.txt"
            video_config.parent.mkdir(parents=True, exist_ok=True)
            pci_id = int(subprocess.check_output(["nvidia-smi", "--id=0", "--query-gpu=pci.device_id", "--format=csv,noheader,nounits"], text=True).strip(), 16)
            text = Path("configs/renderer/cs2_video.txt").read_text()
            text = text.replace("{vendor_id}", str(pci_id & 0xFFFF)).replace("{device_id}", str(pci_id >> 16))
        else:
            text = video_config.read_text()

        for key, value in settings.items():
            pattern = r'("' + re.escape(key) + r'"\s+")[^"]*(")'
            text, count = re.subn(pattern, lambda match: match[1] + str(value) + match[2], text)
            if count != 1:
                raise ValueError(f"Expected one {key} entry in {video_config}")
        video_config.write_text(text)

        # Reuse the copied demo across rounds handled by this worker.
        source = self.folder / "input/demo.dem"
        if not source.exists() or self.demo != demo:
            shutil.copyfile(demo, source)
            self.demo = demo

        # Remove files from this worker's previous capture sequence.
        for name in ("result.json", "error.json"):
            (self.folder / name).unlink(missing_ok=True)
        shutil.rmtree(self.folder / "artifacts")
        (self.folder / "artifacts").mkdir()

        configured = dict(re.findall(r'"(setting\.[^"]+)"\s+"([^"]*)"', video_config.read_text()))
        return source, configured

    @staticmethod
    def _clip_job(source, clip):
        """Build the capture request for one clip."""
        return dict(
            demo_path=str(source), sha256=clip.demo_sha256, round_idx=clip.round_idx + 1,
            pov_idx=str(clip.pov_idx), player_slot=clip.player_slot, start_tick=clip.start_tick,
            end_tick=clip.end_tick, frames=(clip.end_tick - clip.start_tick) // ticks_per_frame(clip.fps), fps=clip.fps,
        )

    def _send_capture_request(self, job):
        """Write the clip requests for the container to read."""
        # Rename the complete request into place so the container cannot read a partial file.
        pending = self.folder / "job.pending"
        pending.write_text(json.dumps(job))
        pending.replace(self.folder / "job.json")

    def render_clips(self, demo, clips, output_paths, config, *, on_complete=None):
        """Save and report each finished clip while the container keeps rendering."""
        self._check_interrupted()
        started = time.monotonic()
        source, settings = self._prepare_capture(demo, config)
        pending = list(zip(clips, output_paths))
        completed = []

        filenames = ["rgb.mp4", "audio.flac"]
        if config.get("capture_poses", False):
            filenames.extend(("cameras.parquet", "poses.parquet"))
        if config.get("capture_depth", False):
            filenames.append("depth.mkv")

        # Stop if no clip finishes within the playback duration plus 30 minutes.
        # Saving depth and joints can make the complete batch take longer than playback.
        timeout = 1800 + ticks_to_seconds(sum(clip.end_tick - clip.start_tick for clip in clips))
        request = dict(jobs=[self._clip_job(source, clip) for clip in clips], timeout=timeout)
        self._check_interrupted()
        self._send_capture_request(request)
        result_path = self.folder / "result.json"
        deadline = time.monotonic() + timeout + 300

        # Save each clip as soon as CSDM writes its timing file.
        while True:
            self._check_interrupted()
            result = json.loads(result_path.read_text()) if result_path.exists() else None
            for clip, output in pending[:]:
                captured = self.folder / "artifacts" / get_clip_path(clip.round_idx, clip.pov_idx)
                timing_path = captured / "timing.json"
                if not timing_path.exists():
                    continue

                self._check_interrupted()
                capture_metadata = json.loads(timing_path.read_text())
                output.mkdir(parents=True, exist_ok=True)
                for name in filenames:
                    shutil.copyfile(captured / name, output / name)
                capture_metadata["profiling"]["capture_elapsed_seconds"] = time.monotonic() - started
                capture_metadata["configured_video_settings"] = settings
                metadata = dict(
                    clip.to_dict(), status="complete", **capture_metadata, render_config=config,
                    width=config["video"]["width"], height=config["video"]["height"],
                    video_bytes=(output / "rgb.mp4").stat().st_size,
                    audio_bytes=(output / "audio.flac").stat().st_size,
                )
                write_json(output / "metadata.json", metadata)
                self.has_captured = True
                shutil.rmtree(captured)
                pending.remove((clip, output))
                completed.append((output, metadata))
                deadline = time.monotonic() + timeout + 300
                if on_complete is not None:
                    on_complete([(output, metadata)])

            self._check_interrupted()
            # CSDM writes result.json after every clip in the sequence has been saved.
            if result is not None:
                if len(result["clips"]) != len(clips):
                    raise ValueError("Capture returned the wrong number of clips")
                break

            self._check_container()
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Capture timed out; inspect docker logs {self.container}")
            time.sleep(1)

        if pending:
            raise ValueError("Capture did not save all requested clips")
        return completed

    def close(self):
        """Stop the container and display, then remove their temporary files."""
        if self.closed:
            return

        # Attempt the remaining cleanup even if one resource cannot be stopped.
        errors = []
        try:
            subprocess.run(["sudo", "-n", "docker", "rm", "-f", self.container], capture_output=True)
            if hasattr(self, "compose"):
                subprocess.run(self.compose + ["down"], capture_output=True)
        except Exception as error:
            errors.append(error)

        try:
            if self.display_process is not None and self.display_process.poll() is None:
                subprocess.run(["sudo", "-n", "kill", "-TERM", "--", f"-{self.display_process.pid}"], capture_output=True)
                try:
                    self.display_process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    subprocess.run(["sudo", "-n", "kill", "-KILL", "--", f"-{self.display_process.pid}"], capture_output=True)
                    self.display_process.wait(timeout=5)
            self.display_process = None
        except Exception as error:
            errors.append(error)

        try:
            if self.mounted:
                subprocess.run(["sudo", "-n", "umount", str(self.folder / "steam")], check=True)
                self.mounted = False
        except Exception as error:
            errors.append(error)

        try:
            if self.display_lock is not None and self.display_process is None:
                self.display_lock.rmdir()
                self.display_lock = None
        except Exception as error:
            errors.append(error)

        try:
            # Keep the files if Steam is still mounted or the display is still running.
            if not self.mounted and self.display_process is None:
                subprocess.run(["sudo", "-n", "rm", "-rf", "--", str(self.folder)], check=True)
        except Exception as error:
            errors.append(error)

        # Allow another close() call to retry cleanup if a step failed.
        if errors:
            raise errors[0]
        self.closed = True
