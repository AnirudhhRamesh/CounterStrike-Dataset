"""Inspect model inputs and export their frames to video."""

from contextlib import nullcontext
from fractions import Fraction
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from dataset.cs2_dataset import SAMPLE_MODALITIES
from dataset.labels.actions_states import BUTTONS
from visualizer.sample_hud import blend_hud, sample_hud


def _array(value):
    """Read a NumPy array or move a tensor to the CPU for display."""
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _select_modalities(sample, modalities):
    """Keep the selected layers and their shared sample metadata."""
    if modalities is None:
        return sample
    return {name: value for name, value in sample.items() if name not in SAMPLE_MODALITIES or name in modalities}


def _picture(sample, view, frame, *, masks=True, grouped=False):
    """Draw the available image layers, including masks and visibility boxes."""
    at = (view, frame) if grouped else frame
    if "rgb" in sample:
        rgb = _array(sample["rgb"][at]).transpose(1, 2, 0)
    elif "masks" in sample and masks:
        labels = _array(sample["masks"][at])
        palette = _array(sample["mask_palette"][view] if grouped else sample["mask_palette"])
        rgb = palette[labels]
    elif "depth" in sample:
        depth = _array(sample["depth"][at])
        intensity = (depth.astype(np.float32) * (255 / max(1, int(depth.max())))).astype(np.uint8)
        rgb = np.repeat(intensity[..., None], 3, axis=2)
    elif any(name in sample for name in ("visibility", "actions", "states")):
        # Released visibility bounds use 1280×720 pixel coordinates.
        rgb = np.zeros((720, 1280, 3), dtype=np.uint8)
    else:
        raise ValueError("Video export needs an image layer or HUD data")
    if grouped and not sample["valid_frames"][view, frame]:
        return np.zeros_like(rgb)
    if "rgb" in sample and masks and "masks" in sample:
        labels = _array(sample["masks"][at])
        palette = _array(sample["mask_palette"][view] if grouped else sample["mask_palette"])
        rgb = overlay_masks(rgb, labels, palette)
    if "visibility" in sample:
        rgb = rgb.copy()
        visibility = sample["visibility"]
        visible = _array(visibility["visible"][at]) & _array(visibility["box_valid"][at])
        height, width = rgb.shape[:2]
        for box in _array(visibility["boxes"][at])[visible]:
            x0, y0, x1, y1 = np.clip(box, 0, [width, height, width, height])
            if x1 > x0 and y1 > y0:
                rgb[y0:min(y0 + 2, y1), x0:x1] = (255, 220, 0)
                rgb[max(y0, y1 - 2):y1, x0:x1] = (255, 220, 0)
                rgb[y0:y1, x0:min(x0 + 2, x1)] = (255, 220, 0)
                rgb[y0:y1, max(x0, x1 - 2):x1] = (255, 220, 0)
    return rgb


def overlay_masks(rgb, labels, palette):
    """Blend the published label colors over RGB."""
    pixels = rgb.copy()
    foreground = labels != 0
    pixels[foreground] = (pixels[foreground].astype(np.uint16) * 133 + palette[labels[foreground]].astype(np.uint16) * 122) // 255
    return pixels


def _view_size(sample, frame, masks, grouped):
    """Use the same view dimensions for previews and exported videos."""
    height, width = _picture(sample, 0, frame, masks=masks, grouped=grouped).shape[:2]
    if grouped:
        return 320, round(320 * height / width / 2) * 2
    return width, height


def _render_frame(sample, frame, width, height, *, masks, grouped, render_hud):
    """Draw the video and website HUD for one POV or a round grid."""
    if grouped:
        image = np.empty((2 * height, 5 * width, 3), dtype=np.uint8)
        for view in range(10):
            pixels = _picture(sample, view, frame, masks=masks, grouped=True)
            pixels = av.VideoFrame.from_ndarray(pixels, format="rgb24").reformat(width=width, height=height).to_ndarray()
            row, column = divmod(view, 5)
            image[row * height:(row + 1) * height, column * width:(column + 1) * width] = pixels
    else:
        image = _picture(sample, 0, frame, masks=masks)

    if render_hud:
        image = blend_hud(image, render_hud(sample, frame, width, height))
    return image


def show_sample(sample, frame=0, *, annotations=None, masks=True, modalities=None):
    """Plot a single POV or a ten-view window from the same arrays sent to a model."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    sample = _select_modalities(sample, modalities)
    if "valid_frames" in sample:
        figure, axes = plt.subplots(2, 5, figsize=(16, 4.5), layout="constrained")
        width, height = _view_size(sample, frame, masks, grouped=True)
        with sample_hud(sample) as render_hud:
            grid = _render_frame(sample, frame, width, height, masks=masks, grouped=True, render_hud=render_hud)
        for view, axis in enumerate(axes.flat):
            row, column = divmod(view, 5)
            axis.imshow(grid[row * height:(row + 1) * height, column * width:(column + 1) * width])
            available = "" if sample["valid_frames"][view, frame] else " · no frame"
            axis.set_title(f"{sample['team_sides'][view]} · POV {int(sample['pov_ids'][view])}{available}")
            axis.set_axis_off()
        figure.suptitle(f"Demo tick {int(sample['ticks'][frame])}")
        return figure

    annotations = annotations or {}
    spatial = any(name in sample for name in ("rgb", "masks", "visibility"))
    has_hud = "actions" in sample or "states" in sample
    image = spatial or has_hud
    plots = () if spatial else ("actions", "states")
    panels = image + sum(name in sample for name in ("audio", "depth", *plots)) + sum(name in annotations for name in ("poses", "cameras"))
    if not panels:
        raise ValueError("No supported modalities to visualize")
    figure = plt.figure(figsize=(5 * panels, 4), layout="constrained")
    frame_idx = int(sample["frame_indices"][frame])
    panel = 1
    if image:
        axis = figure.add_subplot(1, panels, panel)
        width, height = _view_size(sample, frame, masks, grouped=False)
        with sample_hud(sample) as render_hud:
            pixels = _render_frame(sample, frame, width, height, masks=masks, grouped=False, render_hud=render_hud)
        axis.imshow(pixels)
        axis.set_title(f"Demo tick {int(sample['ticks'][frame])}")
        axis.set_axis_off()
        for row in annotations["boxes"].to_pylist() if "boxes" in annotations else ():
            if row["frame_idx"] == frame_idx:
                for player in row["players"]:
                    if player["visible"] and player["bbox"] is not None:
                        x0, y0, x1, y1 = player["bbox"]
                        axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="yellow"))
        panel += 1
    if "depth" in sample:
        axis = figure.add_subplot(1, panels, panel)
        axis.imshow(_array(sample["depth"][frame]), cmap="magma")
        axis.set_title("Encoded depth")
        axis.set_axis_off()
        panel += 1
    if "audio" in sample:
        axis = figure.add_subplot(1, panels, panel)
        time = np.arange(sample["audio"].shape[1]) / sample["audio_sample_rate"]
        for side, audio in zip(("Left", "Right"), _array(sample["audio"])):
            axis.plot(time, audio, label=side, alpha=0.7)
        axis.set(xlabel="Seconds in window", title="Stereo audio")
        axis.legend()
        panel += 1
    time = (_array(sample["frame_indices"]) - int(sample["frame_indices"][0])) / int(sample["fps"])
    if "actions" in plots and "actions" in sample:
        axis = figure.add_subplot(1, panels, panel)
        actions = sample["actions"]
        for field in ("delta_yaw", "delta_pitch"):
            axis.plot(time, _array(actions[field]), label=field)
        active = ", ".join(name for name, down in zip(BUTTONS, actions["buttons"][frame]) if down)
        axis.axvline(time[frame], color="0.5", linestyle=":")
        axis.set(xlabel="Seconds in window", title=f"Actions · {active or 'no active buttons'}")
        axis.legend()
        panel += 1
    if "states" in plots and "states" in sample:
        axis = figure.add_subplot(1, panels, panel)
        axis.step(time, _array(sample["states"]["health"]), where="post")
        axis.axvline(time[frame], color="0.5", linestyle=":")
        axis.set(xlabel="Seconds in window", ylabel="HP", title="Player health")
        panel += 1
    if "poses" in annotations:
        axis = figure.add_subplot(1, panels, panel, projection="3d")
        points = [bone["position"] for row in annotations["poses"].to_pylist() if row["frame_idx"] == frame_idx for bone in (row["bones"] or ())]
        if points:
            axis.scatter(*np.asarray(points).T, s=2)
        axis.set_title("Recorded bone positions")
        panel += 1
    if "cameras" in annotations:
        axis = figure.add_subplot(1, panels, panel)
        camera = next((row for row in annotations["cameras"].to_pylist() if row["frame_idx"] == frame_idx), None)
        if camera is not None:
            axis.imshow(np.asarray(camera["view_matrix"]).reshape(4, 4), cmap="coolwarm")
        axis.set_title("Recorded view matrix")
    return figure


def show_samples(samples, frame=0, *, modalities=None):
    """Yield a figure with the website HUD for each selected sample window."""
    for sample in samples:
        yield show_sample(sample, frame=frame, modalities=modalities)


def export_samples(samples, output_dir=None, *, modalities=None):
    """Write a video per selected window under the checkout's output folder."""
    directory = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parents[3] / "output"
    paths = []
    for sample in samples:
        grouped = "valid_frames" in sample
        key = f"match_{sample['match_id']}__r{sample['round_idx']:03d}" if grouped else sample["sample_key"]
        if not key or Path(key).name != key:
            raise ValueError("Invalid sample key for export")
        name = f"{key}_t{int(sample['ticks'][0]):06d}_grid.mp4" if grouped else f"{key}_f{int(sample['frame_indices'][0]):06d}.mp4"
        selection = tuple(name for name in SAMPLE_MODALITIES if name in sample) if modalities is None else modalities
        paths.append(write_video((sample,), directory / name, modalities=selection))
    return paths


def write_video(chunks, output, *, masks=True, audio_pov=0, modalities=None):
    """Export POV or round windows as an MP4, using one POV for the stereo track."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / "preview.mp4"
        _encode_video(chunks, pending, masks, audio_pov, modalities)
        pending.replace(output)
    return output


def _encode_video(chunks, output, masks, audio_pov, modalities):
    """Write video frames and audio from chunks without keeping the full clip in memory."""
    chunks = iter(chunks) if modalities is None else (_select_modalities(sample, modalities) for sample in chunks)
    first = next(chunks, None)
    if first is None:
        raise ValueError("Cannot export an empty clip")
    grouped = "valid_frames" in first
    rows, columns = (2, 5) if grouped else (1, 1)
    width, height = _view_size(first, 0, masks, grouped)
    hud = sample_hud(first) if modalities is not None else nullcontext(None)
    with hud as render_hud, av.open(str(output), "w", format="mp4", options={"movflags": "+faststart"}) as container:
        video = container.add_stream("libx264", rate=int(first["fps"]), options={"preset": "veryfast"})
        video.width, video.height, video.pix_fmt = columns * width, rows * height, "yuv420p"
        audio = container.add_stream("aac", rate=int(first["audio_sample_rate"])) if "audio" in first else None
        audio_pts = 0
        for sample in chain((first,), chunks):
            for index in range(len(sample["ticks"])):
                image = _render_frame(sample, index, width, height, masks=masks, grouped=grouped, render_hud=render_hud)
                for packet in video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            if audio is not None:
                values = np.ascontiguousarray(_array(sample["audio"][audio_pov] if grouped else sample["audio"]))
                frame = av.AudioFrame.from_ndarray(values, format="fltp", layout="stereo")
                frame.sample_rate = audio.rate
                frame.pts = audio_pts
                frame.time_base = Fraction(1, audio.rate)
                audio_pts += frame.samples
                for packet in audio.encode(frame):
                    container.mux(packet)
        for stream in container.streams:
            for packet in stream.encode():
                container.mux(packet)


def export_round(dataset, match_id, round_idx, output, *, chunk_frames=8, modalities=None):
    """Export the captured round on its demo-tick timeline."""
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    rows = dataset.clips[dataset.clips.match_id.eq(match_id) & dataset.clips.round_idx.eq(round_idx)]
    if rows.empty:
        raise ValueError(f"Unknown round {round_idx} in match {match_id}")
    start = int(rows.frame0_tick.min())
    stride = int(rows.frame_tick_stride.iloc[0])
    stop = int((rows.frame0_tick + rows.frames * stride).max())
    chunks = (dataset.read_round(match_id, round_idx, tick, min(chunk_frames, (stop - tick) // stride), modalities=modalities)
              for tick in range(start, stop, chunk_frames * stride))
    return write_video(chunks, output, modalities=modalities)
