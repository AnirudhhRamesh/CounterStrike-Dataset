"""Play demo clips in CS2 and save their video and audio."""

import ctypes
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import uuid
import wave
from pathlib import Path
from importlib.resources import files

from renderer.capture.playback import playback_server
from renderer.depth import save_depth
from renderer.poses import save_poses
from renderer.utils import CS2StartupError, get_clip_path, ticks_per_frame, write_json

MUSIC_COMMANDS = ("snd_musicvolume 0", "snd_mvp_volume 0", "snd_roundend_volume 0")
CS2_STARTUP_TIMEOUT = 120
CS2_MAP_LOAD_TIMEOUT = 600
CS2_STARTUP_FAILURE = re.compile(r"VConComm failed to listen[^\n]*|(?:another|only one) instance of (?:CS2|Counter-Strike)[^\n]*", re.IGNORECASE)


def _probe_steam():
    """Check whether the Steam client is ready for CS2."""
    home = Path.home()
    os.environ.update(HOME=str(home), SteamAppId="730", SteamGameId="730")
    library = Path(os.environ["STEAM_ROOT"]) / "steamapps/common/Counter-Strike Global Offensive/game/bin/linuxsteamrt64/libsteam_api.so"
    api = ctypes.CDLL(str(library))

    # Valve's SDK 1.62 header recommends InitFlat for dynamic language bindings.
    api.SteamAPI_InitFlat.argtypes = [ctypes.c_void_p]
    api.SteamAPI_InitFlat.restype = ctypes.c_int
    error = ctypes.create_string_buffer(1024)
    result = api.SteamAPI_InitFlat(error)
    ready = result == 0

    print("STEAMWORKS_READY" if ready else "STEAMWORKS_NOT_READY", flush=True)
    if not ready:
        print(f"init_result={result}: " + error.value.decode(errors="replace"), flush=True)

    if ready:
        api.SteamAPI_Shutdown.argtypes = []
        api.SteamAPI_Shutdown.restype = None
        api.SteamAPI_Shutdown()

    return 0 if ready else 1


def install_controller(game):
    """Install the CSDM plugin in this worker's game directory."""
    source = Path(os.environ["CS2_CSDM_PLUGIN_BINARY"])
    if not source.is_file():
        raise FileNotFoundError(f"Configured CSDM controller is missing: {source}. Install the matching controller before rendering.")

    if source.name == "libserver_14152.so":
        provenance = json.loads(files("renderer").joinpath("csdm/provenance.json").read_text())
        with source.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != provenance["sha256"]:
            raise ValueError("Archived CSDM controller checksum differs from the bundled version")

    target = game / "csgo/csdm/bin/linuxsteamrt64/libserver.so"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)

    gameinfo = game / "csgo/gameinfo.gi"
    text = gameinfo.read_text()
    if "Game\tcsgo/csdm" not in text:
        game_search_path = "\t\t\tGame\tcsgo\n"
        if game_search_path not in text:
            raise RuntimeError(f"Cannot locate the game search path in {gameinfo}")
        gameinfo.write_text(text.replace(game_search_path, "\t\t\tGame\tcsgo/csdm\n" + game_search_path, 1))


def console_paths(game):
    """Return the possible CS2 console log paths."""
    return [game / "csgo/csdm/console.log", game / "csgo/console.log"]


def controller_log(game):
    """Return the path where CSDM records its commands."""
    return game / "bin/linuxsteamrt64/csdm.log"


def write_config(game, name):
    """Write the CS2 playback settings and recording key bindings."""
    commands = [
        "sv_cheats 1",
        "demo_allow_game_mismatch 1",  # Windows install paths can appear in demo headers.
        "snd_mute_losefocus 0",
        *MUSIC_COMMANDS,
        "voice_modenable 0",
        "demo_ui_mode 0",
        "cl_drawhud 0",
        "cl_drawhud_force_radar -1",
        "cl_drawhud_force_deathnotices -1",
        "cl_draw_only_deathnotices 0",
        "cl_show_observer_crosshair 0",
        "spec_show_xray 0",
        "r_drawviewmodel 1",
        "r_drawviewmodelafterdeath 0",
        "r_drawui 0",
        "r_drawpanorama 0",
        "demoui_hide 1",
        "cl_demoui_show 0",
        "cl_loadingscreen_show 0",
        "cl_loadingscreen_disable_for_unsupported 1",
        "r_loadingscreen 0",
        "r_drawloadingscreen 0",
        "loading_screen_force_close 1",
        "cl_round_start_screen 0",
        *[s.strip() for s in os.environ["CS2_EXTRA_CVARS"].split(";") if s.strip()],
    ]
    if os.environ.get("CS2_DEMO_PLAYER_SLOT"):
        commands.append("host_framerate 64")
    cfg = game / "csgo/cfg" / name
    commands.extend(["fps_max 0", "sv_lan 1", "volume 1", "demo_pauseafterinit 1"])
    # CS2 rejects long bindings. Reload the settings from disk before resuming.
    commands.extend([f'bind F8 "exec {cfg.name}; demo_resume"', 'bind F9 "endmovie"'])
    cfg.write_text("\n".join(commands) + "\n")
    return cfg


def launch(game, cfg, log_path):
    """Start CS2 with the capture layer and requested settings."""
    steam = Path(os.environ["STEAM_ROOT"])
    args = [
        str(game / "cs2.sh"),
        "-vulkan",
        "-fullscreen",
        "-w",
        os.environ["CAPTURE_WIDTH"],
        "-h",
        os.environ["CAPTURE_HEIGHT"],
        "-novid",
        "-nojoy",
        "-nointro",
        "-high",
        "-threads",
        os.environ["CS2_THREADS"],
        "-forcenovsync",
        "-preload",
        "-condebug",
        "-conclearlog",
        "-console",
        "-insecure",
        "+con_enable",
        "1",
        "+tickrate",
        "64",
        "+fps_max",
        "0",
        "+volume",
        "1",
        "+cl_drawhud",
        "0",
        "+r_drawviewmodel",
        "1",
        "+r_drawviewmodelafterdeath",
        "0",
        "+cl_show_observer_crosshair",
        "0",
        "+spec_show_xray",
        "0",
        "+cl_drawhud_force_radar",
        "-1",
        "+cl_drawhud_force_deathnotices",
        "-1",
        "+cl_draw_only_deathnotices",
        "0",
        "+demoui_hide",
        "1",
        "+cl_demoui_show",
        "0",
        "+r_drawui",
        "0",
        "+exec",
        cfg.stem,
        "+demo_pauseafterinit",
        "1",
        "+demo_pause",
        "+game_alias",
        "custom",
    ]

    runner = steam / "steamapps/common/SteamLinuxRuntime_sniper/run"
    if not runner.exists():
        raise FileNotFoundError("Steam Linux Runtime Sniper is not installed")
    args = [
        str(runner),
        "--share-home",
        f"--filesystem={os.environ['RENDER_JOB']}",
        f"--filesystem={os.environ['XDG_RUNTIME_DIR']}",
        f"--filesystem={Path(os.environ['XAUTHORITY']).parent}",
        "--filesystem=/usr/local/lib",
        "--filesystem=/usr/share/vulkan",
        "--",
        *args,
    ]

    env = dict(os.environ)
    env.update(
        SDL_AUDIODRIVER="dummy",
        QT_X11_NO_MITSHM="1",
        _MITSHM="0",
        SDL_VIDEO_DRIVER="x11",
        ENABLE_PATHMATCH="1",
        STEAM_RUNTIME_PREFER_HOST_LIBRARIES="1",
        GAMEOVERLAYRENDERER_DISABLE="1",
        STEAM_OVERLAY_DISABLE="1",
        SteamAppId="730",
        SteamGameId="730",
        ENABLE_RGB_CAPTURE="1",
        VK_INSTANCE_LAYERS="VK_LAYER_counterstrike_rgb_capture",
        PWD=str(game),
        OLDPWD=str(game),
    )

    env.pop("DISABLE_RGB_CAPTURE", None)
    preload = ":".join(p for p in env.get("LD_PRELOAD", "").split(":") if p and "gameoverlayrenderer" not in p)
    if preload:
        env["LD_PRELOAD"] = preload
    else:
        env.pop("LD_PRELOAD", None)

    env["LD_LIBRARY_PATH"] = ":".join(p for p in [str(game / "bin/linuxsteamrt64"), env.get("LD_LIBRARY_PATH", "")] if p)

    with log_path.open("w") as log:
        return subprocess.Popen(
            args,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=game,
            start_new_session=True,
        )


def stop(process):
    """Stop the process group and wait for its children to exit."""
    try:
        for signum, timeout in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            os.killpg(process.pid, signum)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(0.05)
    except ProcessLookupError:
        process.wait(timeout=5)
        return
    raise TimeoutError(f"Process group {process.pid} did not exit")


def build_csdm_sequence(job, arm_file, audio_prefix):
    """Build the CSDM commands and ticks to seek, select the player's POV and record a clip."""
    start_tick = job["start_tick"]
    end_tick = job["end_tick"]
    frame_tick_stride = ticks_per_frame(job["fps"])
    exact_start = bool(os.environ.get("CS2_DEMO_PLAYER_SLOT"))

    # Seek before the clip starts, then select the player before recording.
    setup_tick = max(96, start_tick - 64)
    goto_tick = max(96, setup_tick - 1)
    spec_tick = max(96, start_tick - 16)
    actions: list[dict[str, int | str]] = []

    def add(tick: int, command: str) -> None:
        """Schedule a command at its demo tick, no earlier than tick 96."""
        actions.append({"tick": max(96, tick), "cmd": command})

    for command in (
        "sv_cheats 1",
        "volume 1",
        "snd_mute_losefocus 0",
        *MUSIC_COMMANDS,
        "voice_modenable 0",
        "cl_drawhud 0",
        "cl_drawhud_force_radar -1",
        "cl_drawhud_force_deathnotices -1",
        "cl_show_observer_crosshair 0",
        "spec_show_xray 0",
        "r_drawui 0",
        "r_drawpanorama 0",
        "demoui_hide 1",
        "cl_demoui_show 0",
        f"host_framerate {64 if exact_start else 0}",
    ):
        add(1, command)
    add(1, f"demo_gototick {goto_tick}")
    add(setup_tick, "demo_timescale 1")
    add(setup_tick, f"host_framerate {64 if exact_start else job['fps']}")
    if exact_start:
        add(start_tick - 1, f"host_framerate {job['fps']}")
    for offset in range(8):
        tick = min(spec_tick + offset, start_tick - 1)
        add(tick, "spec_mode 1")
        add(tick, f"spec_player {job['player_slot']}")


    add(start_tick - int(exact_start), f"startmovie {audio_prefix} wav")

    add(start_tick - 8, f"cs2vulkan_arm_capture {arm_file}")

    # The game displays frames before CSDM runs its tick commands.
    # Capture extra leading frames here and discard them when saving the video.
    add(start_tick - (1 if exact_start else 6), "cs2vulkan_capture_gate_on 0")
    add(end_tick + frame_tick_stride, "cs2vulkan_capture_gate_off")

    # Record audio for half a second longer so delayed samples are written out.
    # Trim the saved FLAC to the video length.
    add(end_tick + 32, "endmovie")
    add(end_tick + 64, "demo_pause")

    actions.sort(key=lambda action: int(action["tick"]))
    return {"actions": actions}


def encode_audio(wav, output, frames, *, fps=32, recorded_ticks=None, allow_long_tail=False):
    """Trim the recorded audio to the video length and save it as FLAC."""
    if allow_long_tail:
        # At the end of a demo, CS2 can leave the WAV size fields blank.
        # Fill them in using the amount of audio already recorded.
        with wav.open("r+b") as source:
            header = source.read(44)
            if len(header) == 44 and header[4:8] == bytes(4) and header[40:44] == bytes(4):
                if (header[:4], header[8:16], header[16:20], header[20:22], header[36:40]) != (
                    b"RIFF", b"WAVEfmt ", (16).to_bytes(4, "little"), (1).to_bytes(2, "little"), b"data"
                ):
                    raise ValueError("Unrecognized unfinished engine WAV header")
                size = wav.stat().st_size
                alignment = int.from_bytes(header[32:34], "little")
                if not alignment or (size - 44) % alignment:
                    raise ValueError("Incomplete PCM sample in engine WAV")
                source.seek(4)
                source.write((size - 8).to_bytes(4, "little"))
                source.seek(40)
                source.write((size - 44).to_bytes(4, "little"))

    # Keep exactly the audio samples covered by the video frames.
    with wave.open(str(wav), "rb") as source:
        rate, channels, width = source.getframerate(), source.getnchannels(), source.getsampwidth()
        expected = round(frames * rate / fps)
        audio_offset = round(rate / 64) if os.environ.get("CS2_DEMO_PLAYER_SLOT") else 0
        count = source.getnframes()
        if channels != 2 or width not in (2, 3) or source.getcomptype() != "NONE":
            raise ValueError("Expected stereo 16/24-bit engine PCM")

        minimum = expected + audio_offset
        if recorded_ticks is not None:
            # Check the tail too. CS2 can start one movie frame late and flush a partial mixer block.
            minimum = max(minimum, round(rate * (recorded_ticks / 64 - 2 / fps)))
        if count < minimum:
            raise ValueError(f"Audio duration mismatch in {output.parent}: {count} samples, need at least {minimum} for {frames} video frames")

        if not allow_long_tail and count > expected + rate:
            raise ValueError(f"Audio duration mismatch in {output.parent}: {count} samples exceed the expected recording tail")

    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-i",
            str(wav),
            "-af",
            f"atrim=start_sample={audio_offset}:end_sample={audio_offset + expected},asetpts=PTS-STARTPTS",
            "-map_metadata",
            "-1",
            "-c:a",
            "flac",
            "-compression_level",
            os.environ["FLAC_COMPRESSION"],
            str(output),
        ],
        check=True,
        timeout=120,
    )

    return dict(sample_rate=rate, channels=channels, samples=expected, bits_per_sample=width * 8)


def read_text(path):
    """Read a log file, returning empty text if it does not exist."""
    return path.read_text(errors="replace") if path.exists() else ""


def select_frames(indices, count, fps=32):
    """Skip early recorded frames so the saved video contains only the requested clip."""
    # The gate opens six ticks early; allow two additional frames for command timing.
    frame_tick_stride = ticks_per_frame(fps)
    leading_frames = (6 + frame_tick_stride - 1) // frame_tick_stride + 2
    if not count <= len(indices) <= count + leading_frames:
        raise ValueError(f"Expected {count} frames plus at most {leading_frames} pre-roll frames, got {len(indices)}")

    # Keep the final frames and return how many the video writer should skip.
    selected = indices[-count:]
    if any(b != a + 1 for a, b in zip(selected, selected[1:])):
        raise ValueError("Nonconsecutive RGB capture frame IDs")
    return len(indices) - count, selected


def capture_timing(log, job):
    """Read actual capture ticks so each video frame gets labels from the correct demo tick."""

    def executed(command):
        """Find the tick when CSDM ran the requested command."""
        matches = re.findall(r"^\[(\d+)\] Executing: " + command + r"(?: |$)", log, re.M)
        if len(matches) != 1:
            raise ValueError(f"Expected one CSDM execution of {command}")
        return int(matches[0])

    # CSDM runs commands on rendered frames; the start can fall between frame ticks.
    frame_tick_stride = ticks_per_frame(job["fps"])
    start = executed("startmovie")
    end = executed("cs2vulkan_capture_gate_off")
    # The stop command includes one extra frame interval beyond the requested video.
    if os.environ.get("CS2_DEMO_PLAYER_SLOT"):
        valid = start == job["start_tick"] - 1 and end - start == (job["frames"] + 2) * frame_tick_stride
        frame0_tick = job["start_tick"]
    else:
        valid = 0 <= start - job["start_tick"] < frame_tick_stride and end - start == (job["frames"] + 1) * frame_tick_stride
        frame0_tick = start
    if not valid:
        raise ValueError("Recording start or stop tick differs from the requested clip")

    # Use CSDM's recorded ticks to align frames with their labels.
    return dict(frame0_tick=frame0_tick, capture_start_tick=start, capture_end_tick=end)


def game_build(game):
    """Read the installed CS2 version and Steam build information."""
    info = dict(line.split("=", 1) for line in (game / "csgo/steam.inf").read_text().splitlines() if "=" in line)

    manifest = Path(os.environ.get("CS2_STEAM_MANIFEST", str(Path(os.environ["STEAM_ROOT"]) / "steamapps/appmanifest_730.acf")))
    build = re.search(r'"buildid"\s+"([^"\n]+)"', manifest.read_text()) if manifest.exists() else None
    return dict(
        patch_version=info.get("PatchVersion"),
        steam_build_id=build.group(1) if build else None,
        source_revision=info.get("SourceRevision"),
    )


def _save_clip_media(job, log_text, output_path, game_path, *, allow_long_tail=False):
    """Save a finished clip's video, audio and capture timing."""
    save_started = time.monotonic()
    captured_video = Path(job["video_path"])
    frame_ids_path = Path(str(captured_video) + ".frames")
    encoder_stats_path = Path(str(captured_video) + ".json")
    frame_offsets_path = Path(str(captured_video) + ".json.offsets")
    frames = job["frames"]

    # Count the extra frames recorded before the clip starts.
    captured_frame_ids = [int(value) for value in frame_ids_path.read_text().splitlines()]
    if os.environ.get("CS2_DEMO_PLAYER_SLOT"):
        ticks_by_frame = {int(line.split()[0]): int(line.split()[2]) for line in Path(str(captured_video) + ".ticks").read_text().splitlines()}
        starts = [i for i, frame in enumerate(captured_frame_ids) if ticks_by_frame[frame] == job["start_tick"] + 3]
        if len(starts) != 1:
            raise ValueError(f"Expected engine tick {job['start_tick'] + 3}; found {len(starts)} frames; observed first ticks {list(ticks_by_frame.values())[:12]}")
        leading_frames = starts[0]
        selected_frame_ids = captured_frame_ids[leading_frames:leading_frames + frames]
        expected_ticks = list(range(job["start_tick"] + 3, job["start_tick"] + 3 + frames * 2, 2))
        if [ticks_by_frame[frame] for frame in selected_frame_ids] != expected_ticks:
            raise ValueError("Captured frames do not follow the requested tick grid")
    else:
        leading_frames, selected_frame_ids = select_frames(captured_frame_ids, frames, job["fps"])
    profiling = json.loads(encoder_stats_path.read_text())
    if profiling["frames"] != len(captured_frame_ids):
        raise ValueError("Frame count mismatch")

    # Read this clip's actual start and stop ticks from the CSDM log.
    recording_starts = list(re.finditer(r"^\[(\d+)\] Executing: startmovie " + job["audio_prefix"] + r" wav$", log_text, re.M))
    if len(recording_starts) != 1:
        raise ValueError("Expected one start for each clip")

    clip_log = log_text[recording_starts[0].start():]
    next_recording = re.search(r"^\[\d+\] Executing: startmovie ", clip_log[1:], re.M)
    if next_recording is not None:
        clip_log = clip_log[:next_recording.start() + 1]

    recording_end = re.search(r"^\[(\d+)\] Executing: endmovie", clip_log, re.M)
    if recording_end is not None:
        clip_log = clip_log[:recording_end.end()]
    timing = capture_timing(clip_log, job)
    if os.environ.get("CS2_DEMO_PLAYER_SLOT"):
        timing["measured_first_tick"] = ticks_by_frame[selected_frame_ids[0]]

    # The encoder records where each possible starting frame begins in the file.
    # Skip the early frames and copy the remaining video into MP4.
    clip_path = output_path / get_clip_path(job["round_idx"] - 1, int(job["pov_idx"]))
    clip_path.mkdir(parents=True)
    frame_byte_offsets = [int(value) for value in frame_offsets_path.read_text().splitlines()]
    video_command = [
        "ffmpeg", "-v", "error", "-y", "-r", str(job["fps"]),
        "-skip_initial_bytes", str(frame_byte_offsets[leading_frames]), "-i", str(captured_video),
        "-frames:v", str(frames), "-c:v", "copy", "-movflags", "+faststart", str(clip_path / "rgb.mp4"),
    ]
    subprocess.run(video_command, check=True)

    # Find the engine's audio recording and trim it to the video length.
    audio_files = [
        path for audio_folder in (game_path / "csgo/csdm/movie", game_path / "csgo/movie") if audio_folder.exists()
        for path in audio_folder.rglob(job["audio_prefix"] + "*.wav")
    ]
    if len(audio_files) != 1:
        raise ValueError("Missing engine audio")

    recorded_ticks = int(recording_end[1]) - int(recording_starts[0][1]) if recording_end else None
    audio_metadata = encode_audio(audio_files[0], clip_path / "audio.flac", frames, fps=job["fps"], recorded_ticks=recorded_ticks, allow_long_tail=allow_long_tail)
    audio_files[0].unlink()

    # Keep the capture timings and audio details with the saved clip.
    profiling.update(
        capture_seconds=profiling["gpu_capture_end_monotonic"] - profiling["gpu_capture_start_monotonic"],
        encode_audio_video_seconds=time.monotonic() - save_started,
        trimmed_prefix=leading_frames,
        encoded_frames=len(captured_frame_ids),
        raw_bytes=0,
    )
    profiling["audio"] = audio_metadata
    profiling["capture_fps"] = frames / profiling["capture_seconds"]
    capture_metadata = dict(
        **timing,
        capture_backend="vulkan_nvenc_sequential",
        audio_sample_rate=audio_metadata["sample_rate"],
        audio_samples=audio_metadata["samples"],
        audio_channels=audio_metadata["channels"],
        game_build=game_build(game_path),
        profiling=profiling,
    )

    if os.environ.get("CAPTURE_POSES") == "1":
        export_started = time.monotonic()
        poses_path = Path(str(captured_video) + ".poses")
        capture_metadata["poses"] = save_poses(poses_path, clip_path, selected_frame_ids, job["player_slot"], int(os.environ["CAPTURE_WIDTH"]), int(os.environ["CAPTURE_HEIGHT"]))
        poses_path.unlink()
        profiling["pose_export_seconds"] = time.monotonic() - export_started

    if os.environ.get("CAPTURE_DEPTH") == "1":
        export_started = time.monotonic()
        depth_path = Path(str(captured_video) + ".depth")
        capture_metadata["depth"] = save_depth(depth_path, clip_path / "depth.mkv", selected_frame_ids, job["fps"])
        depth_path.unlink()
        profiling["depth_encode_seconds"] = time.monotonic() - export_started

    # Delete temporary capture files, then let the host know the clip is ready.
    for path in (captured_video, frame_ids_path, encoder_stats_path, frame_offsets_path):
        path.unlink()
    write_json(clip_path / "timing.json", capture_metadata)
    return capture_metadata


def render_clips(jobs, *, timeout=1800):
    """Render the assigned clips from one demo in one CS2 process."""
    if not jobs or len({(job["demo_path"], job["sha256"]) for job in jobs}) != 1:
        raise ValueError("Expected clips from one demo")

    if len({(job["round_idx"], job["pov_idx"]) for job in jobs}) != len(jobs):
        raise ValueError("Duplicate round and player POV in clips")

    # Make the demo available inside the game directory.
    jobs = [dict(job) for job in jobs]
    directory = Path(os.environ["RENDER_JOB"])
    artifacts = directory / "artifacts"
    game = Path(os.environ["CS2_INSTALL"]) / "game"
    demo = game / "csgo/demos" / f"{jobs[0]['sha256']}_batch.dem"
    demo.parent.mkdir(parents=True, exist_ok=True)
    demo.unlink(missing_ok=True)
    demo.symlink_to(jobs[0]["demo_path"])
    cfg = write_config(game, "batch_capture.cfg")

    # Give each clip its own recording commands and output filenames.
    sequences = []
    for index, job in enumerate(jobs):
        job["audio_prefix"] = f"batch_{index}_{uuid.uuid4().hex}"
        job["video_path"] = str(directory / "runtime" / f"clip-{index}.h264")
        sequence = build_csdm_sequence(job, job["video_path"], job["audio_prefix"])
        sequence["actions"] = [a for a in sequence["actions"] if a["cmd"] != "demo_pause"]
        sequence["actions"].append(dict(tick=job["end_tick"] + 64, cmd="go_to_next_sequence" if index + 1 < len(jobs) else "demo_pause"))
        sequences.append(sequence)

    # Let CSDM rewind after tick 96 so CS2 loads a full snapshot before the first clip.
    sequences.insert(0, {"actions": [{"tick": 96, "cmd": "go_to_next_sequence"}]})

    demo.with_suffix(".dem.json").write_text(json.dumps(sequences))

    log = controller_log(game)
    for p in [log, *console_paths(game)]:
        p.unlink(missing_ok=True)
    install_controller(game)

    started = time.monotonic()
    deadline = started + timeout
    first_job = jobs[0]
    first_clip = f"round {first_job['round_idx']}, POV {first_job['pov_idx']}"
    game_log = artifacts / "cs2.log"
    process = None
    playback_started = False
    first_selected = False
    next_resume = 0
    eof_clips = None
    rows = []

    try:
        with playback_server(str(demo)) as acknowledged:
            process = launch(game, cfg, game_log)
            launched_at = time.monotonic()

            # Follow CSDM's log until all clips finish, or report the playback failure.
            while time.monotonic() < deadline:
                console = "\n".join(read_text(p) for p in console_paths(game))
                actions = read_text(log)
                if "[Demo] Requesting playback of" in console:
                    acknowledged.set()

                if "Cannot process snapshot tick" in console:
                    raise RuntimeError("CS2 lost demo snapshot state; discard this capture")

                for reason in (
                    "NETWORK_DISCONNECT_REPLAY_INCOMPATIBLE",
                    "NETWORK_DISCONNECT_MESSAGE_PARSE_ERROR",
                ):
                    if reason in console:
                        raise RuntimeError(f"CS2 rejected demo: {reason}")

                missing_map = re.search(r'Failed to get details for ugc map"(\d+)"', console)
                if missing_map:
                    raise RuntimeError(f"Missing Workshop map {missing_map[1]}")

                if "FATAL ERROR: Vulkan encountered unrecoverable error VK_ERROR_DEVICE_LOST" in console:
                    raise RuntimeError("VK_ERROR_DEVICE_LOST; recreate capture container")

                demo_active = "Host activate: Playing Demo" in console
                playback_started = playback_started or demo_active
                exit_status = process.poll()
                if not playback_started:
                    failure = CS2_STARTUP_FAILURE.search(console) or CS2_STARTUP_FAILURE.search(read_text(game_log))
                    if failure:
                        raise CS2StartupError(f"CS2 startup failed for {first_clip}: {failure[0]}")
                    if exit_status is not None:
                        raise CS2StartupError(f"CS2 exited before demo playback for {first_clip} (exit {exit_status})")
                    # A cold map can take several minutes to compile shaders after the playback request.
                    timeout_seconds = CS2_MAP_LOAD_TIMEOUT if acknowledged.is_set() else CS2_STARTUP_TIMEOUT
                    if time.monotonic() - launched_at >= timeout_seconds:
                        raise CS2StartupError(f"CS2 did not start demo playback for {first_clip} within {timeout_seconds} seconds")

                if exit_status is not None:
                    raise RuntimeError("CS2 exited before all clips finished")

                # Executed means endmovie has returned and the audio file can be saved.
                finished = len(re.findall(r"^\[\d+\] Executed: endmovie(?: |$)", actions, re.M))
                for job in jobs[len(rows):finished]:
                    rows.append(_save_clip_media(job, actions, artifacts, game))
                    deadline = time.monotonic() + timeout

                stopped = list(re.finditer(r"^\[\d+\] Demo playback stopped", actions, re.M))
                starts = list(re.finditer(r"^\[\d+\] Executing: startmovie ", actions, re.M))
                if stopped and starts and stopped[-1].start() > starts[-1].start():
                    gates = re.findall(r"^\[\d+\] Executing: cs2vulkan_capture_gate_off", actions, re.M)
                    if len(gates) != len(starts):
                        raise RuntimeError("Demo ended before the requested video boundary")

                    # Scheduled commands stop at the end of a demo. Press F9 to finish the audio.
                    subprocess.run(["xdotool", "key", "--clearmodifiers", "F9"], check=True, timeout=5)
                    time.sleep(0.5)
                    eof_clips = len(starts)
                    for index in range(len(rows), eof_clips):
                        rows.append(_save_clip_media(jobs[index], actions, artifacts, game, allow_long_tail=index == eof_clips - 1))
                    break

                first_selected = first_selected or f"Executing: spec_player {jobs[0]['player_slot']}" in actions
                if demo_active and not first_selected and time.monotonic() >= next_resume:
                    subprocess.run(["xdotool", "key", "--clearmodifiers", "F8"], check=True)
                    next_resume = time.monotonic() + 0.75

                if len(rows) == len(jobs):
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError(f"Sequential capture timed out: no clip finished for {timeout:.0f} seconds ({len(rows)}/{len(jobs)} saved)")
    finally:
        if process is not None:
            stop(process)
        if log.exists():
            shutil.copy2(log, artifacts / "csdm.log")

    captured = time.monotonic()
    remaining = jobs[eof_clips:] if eof_clips is not None else []

    capture_seconds = captured - started
    packing_seconds = time.monotonic() - captured
    if remaining:
        # If the demo ended before every POV was rendered, restart for the remaining clips.
        tail = render_clips(remaining, timeout=timeout)
        rows.extend(tail["clips"])
        capture_seconds += tail["batch_capture_seconds"]
        packing_seconds += tail["batch_packaging_seconds"]
    return dict(clips=rows, batch_capture_seconds=capture_seconds, batch_packaging_seconds=packing_seconds)


def main():
    """Start Steam and process capture requests from the host worker."""
    if sys.argv[1] == "--probe-steam":
        return _probe_steam()

    directory = Path(os.environ["RENDER_JOB"])
    steam_root = Path(os.environ["STEAM_ROOT"])
    gameinfo = Path(os.environ["CS2_INSTALL"]) / "game/csgo/gameinfo.gi"
    original = gameinfo.read_bytes()

    # Give Steam its own display and leave the NVIDIA display for CS2.
    # The host reserves display numbers 20 through 99 for CS2.
    steam_command = [
        "xvfb-run", "--server-num=100", "dbus-run-session", "--",
        str(steam_root / "steam.sh"), "-offline", "-cef-disable-gpu", "-silent",
    ]
    with (directory / "steam.log").open("w") as log:
        steam = subprocess.Popen(
            steam_command, env={**os.environ, "DISABLE_RGB_CAPTURE": "1"},
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )

    try:
        # A new worker image may need several minutes to load Steam the first time.
        for _ in range(120):
            with (directory / "steam-probes.log").open("a") as log:
                probe = subprocess.run([sys.executable, "-m", "renderer.cs2", "--probe-steam"], stdout=log, stderr=subprocess.STDOUT)
            if probe.returncode == 0:
                break
            time.sleep(5)
        else:
            raise RuntimeError("Steam did not become ready")

        (directory / "ready").touch()

        # The host process sends clips through job.json and waits for result.json.
        while True:
            request = directory / "job.json"
            if not request.exists():
                time.sleep(0.1)
                continue

            job = json.loads(request.read_text())
            try:
                result = render_clips(job["jobs"], timeout=job["timeout"])
                request.unlink()
                write_json(directory / "result.json", result)
            except Exception as error:
                request.unlink()
                # Keep the last game messages before the host removes the temporary files.
                details = dict(error=str(error), traceback=traceback.format_exc(),
                               startup_failure=isinstance(error, CS2StartupError),
                               csdm_log=read_text(directory / "artifacts/csdm.log")[-8000:],
                               game_log=read_text(directory / "artifacts/cs2.log")[-8000:],
                               capture_log=read_text(directory / "layer.log")[-8000:])
                write_json(directory / "error.json", details)
    finally:
        gameinfo.write_bytes(original)
        stop(steam)


if __name__ == "__main__":
    raise SystemExit(main())
