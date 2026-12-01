"""Read round media and overlays from release shards for the local viewer."""

import gzip
import io
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from av.video.reformatter import Interpolation
from dataset.cs2_dataset import CounterStrikeDataset
from dataset.labels.masks import mask_palette
from visualizer.sample import overlay_masks

MASK_WIDTH, MASK_HEIGHT, MASK_FRAMES = 256, 144, 64
KEY_EVENTS = ("player_death", "bomb_planted", "bomb_defused", "bomb_exploded", "round_end")


class RoundReview:
    """Group the dataloader's clips by match and round."""

    def __init__(self, path):
        self.reader = CounterStrikeDataset(path)
        self.rows = list(self.reader.clips.itertuples())
        if not self.rows:
            raise ValueError("This dataset contains no released clips")

        self.groups = []
        self.catalog = []
        groups = self.reader.clips.groupby(["match_id", "round_idx"], sort=True)
        for (match, number), group in groups:
            order = group.sort_values(["team_side", "pov_idx"]).index.tolist()
            self.groups.append(order)
            self.catalog.append(dict(match=str(match), map=group.iloc[0]["map"], round=int(number)))

    @staticmethod
    @lru_cache(maxsize=4)
    def mask_reader(shard):
        """Open a mask companion only when a round uses that shard."""
        return CounterStrikeDataset(shard, modalities=("masks",))

    def mask_colors(self, row):
        """Read the display colors for a clip's mask IDs."""
        if not Path(row.shard).with_suffix(".masks.tar").is_file():
            return {}

        masks = self.mask_reader(row.shard).clips
        info = masks.loc[masks.sample_key == row.sample_key, "masks"].iloc[0]
        palette = mask_palette(info, row.pov_idx)
        return {label: palette[int(label)].tolist() for label in info["label_map"] if label != "0"}

    def write_masked_preview(self, row, path):
        """Combine each RGB frame and its mask into one browser video."""
        colors = self.mask_colors(row)
        if not colors:
            raise KeyError(row.sample_key)

        palette = np.zeros((256, 3), dtype=np.uint16)
        for label, color in colors.items():
            palette[int(label)] = color

        rgb_data = self.reader.read_file(row.sample_key, "rgb.mp4")
        mask_data = self.mask_reader(row.shard).read_file(row.sample_key, "masks.mkv")
        with av.open(io.BytesIO(rgb_data)) as rgb, av.open(io.BytesIO(mask_data)) as masks, av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as output:
            rgb_stream, mask_stream = rgb.streams.video[0], masks.streams.video[0]
            width = min(640, rgb_stream.width) // 2 * 2
            height = round(width * rgb_stream.height / rgb_stream.width / 2) * 2
            stream = output.add_stream("libx264", rate=row.fps, options={"preset": "ultrafast", "crf": "18"})
            stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
            stream.codec_context.thread_count = 1
            rgb_stream.codec_context.thread_count = 1
            mask_stream.codec_context.thread_count = 1

            count = 0
            for index, (picture, mask) in enumerate(zip_longest(rgb.decode(video=0), masks.decode(video=0))):
                if picture is None or mask is None or index >= row.frames:
                    raise ValueError("RGB and mask frame counts differ")
                for frame, source in ((picture, rgb_stream), (mask, mask_stream)):
                    if round((frame.pts - (source.start_time or 0)) * source.time_base * row.fps) != index:
                        raise ValueError("RGB and mask frame timestamps differ")

                pixels = picture.reformat(width=width, height=height, format="rgb24").to_ndarray()
                labels = mask.reformat(width=width, height=height, format="gray", interpolation=Interpolation.POINT).to_ndarray()
                pixels = overlay_masks(pixels, labels, palette)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = index
                for packet in stream.encode(frame):
                    output.mux(packet)
                count += 1

            if count != row.frames:
                raise ValueError("Preview frame count differs from clip metadata")
            for packet in stream.encode():
                output.mux(packet)

    def round(self, index):
        """Collect each player's clip and the key events on the round's demo timeline."""
        clips = []
        for i in self.groups[index]:
            row = self.rows[i]
            colors = self.mask_colors(row)
            clips.append(dict(
                id=i, pov=row.pov_idx, player=row.player_id, team=row.team_side,
                start=row.frame0_tick, frames=row.frames, fps=row.fps,
                stride=row.frame_tick_stride, colors=colors,
            ))

        start = min(c["start"] for c in clips)
        stop = max(c["start"] + c["frames"] * c["stride"] for c in clips)
        row = self.rows[self.groups[index][0]]
        labels = self.reader.dataset / "labels" / f"map={row.map}" / f"match={row.match_id}"
        events = []
        clock = {}
        if (labels / "events.parquet").is_file():
            columns = ["tick", "event", "player_id", "attacker_id", "headshot", "weapon_id", "winner", "reason", "dmg_health"]
            records = pq.read_table(labels / "events.parquet", columns=columns, filters=[("round_idx", "=", row.round_idx)]).to_pylist()
            records.sort(key=lambda item: item["tick"])
            for event in records:
                tick, kind = event["tick"], event["event"]
                if kind == "round_freeze_end" and tick <= start:
                    # Match the website's competitive clock when the release has no recorded time limit.
                    clock = dict(live_start_tick=tick, duration_seconds=115)
                elif kind == "bomb_planted":
                    clock["bomb_planted_tick"] = tick
                elif kind == "round_end" and tick >= clock.get("live_start_tick", start):
                    clock["round_end_tick"] = tick
                    if "live_start_tick" in clock and event["reason"] in ("target_saved", "time_ran_out"):
                        clock["duration_seconds"] = round((tick - clock["live_start_tick"]) / 64)

                if start <= tick < stop and kind not in ("round_start", "round_freeze_end", "cs_win_panel_match"):
                    events.append(event)

        return dict(start=start, stop=stop, clips=clips, events=[e for e in events if e["event"] in KEY_EVENTS],
                    hudEvents=events, number=row.round_idx, map=row.map, clock=clock,
                    maskWidth=MASK_WIDTH, maskHeight=MASK_HEIGHT, maskFrames=MASK_FRAMES)

    def hud(self, row):
        """Read the recorded inputs and player state shown by the website HUD."""
        actions, states = self.reader.read_actions(row), self.reader.read_states(row)
        fields = ("tick", "health", "armor_value", "player_alive", "has_helmet", "has_defuser", "has_bomb",
                  "active_weapon_id", "inventory_ids", "ammo_clip", "ammo_reserve", "team_num", "ct_score",
                  "t_score", "kills", "pos_x", "pos_y", "yaw")

        def columns(records, names):
            result = {}
            for name in names:
                values = records[name]
                if values.dtype.kind == "f":
                    values = np.where(np.isfinite(values), values, None)
                result[name] = values.tolist()
            return result

        return dict(actions=columns(actions, ("buttons", "weapon_select", "delta_pitch", "delta_yaw")), states=columns(states, fields))

    def wave(self, row):
        """Measure left and right peaks over the full clip in shared time bins."""
        bins = min(row.frames, 256)
        peaks = np.zeros((row.audio_channels, bins), dtype=np.float32)
        position = 0
        with av.open(io.BytesIO(self.reader.read_file(row.sample_key, "audio.flac"))) as audio:
            for frame in audio.decode(audio=0):
                values = frame.to_ndarray()
                if not frame.format.is_planar:
                    values = values.reshape(-1, len(frame.layout.channels)).T
                scale = float(-np.iinfo(values.dtype).min) if values.dtype.kind == "i" else 1.0
                absolute = np.abs(values.astype(np.float32)) / scale
                indexes = (position + np.arange(frame.samples)) * bins // row.num_audio_samples
                indexes = np.minimum(indexes, bins - 1)
                starts = np.r_[0, np.flatnonzero(np.diff(indexes)) + 1]
                columns = indexes[starts]
                maxima = np.maximum.reduceat(absolute, starts, axis=1)
                peaks[:, columns] = np.maximum(peaks[:, columns], maxima)
                position += frame.samples
        return peaks.round(4).tolist()

    def mask_chunk(self, row, chunk):
        """Read a small seekable block of label images, preserving discrete IDs."""
        first = chunk * MASK_FRAMES
        if first >= row.frames or not Path(row.shard).with_suffix(".masks.tar").is_file():
            raise KeyError(chunk)
        data = self.mask_reader(row.shard).read_file(row.sample_key, "masks.mkv")
        output = bytearray()
        count = min(MASK_FRAMES, row.frames - first)
        with av.open(io.BytesIO(data)) as video:
            stream = video.streams.video[0]
            origin = stream.start_time or 0
            video.seek(origin + int(first / (row.fps * stream.time_base)), stream=stream)
            for frame in video.decode(stream):
                idx = round((frame.pts - origin) * stream.time_base * row.fps)
                if idx < first:
                    continue
                if idx != first + len(output) // (MASK_WIDTH * MASK_HEIGHT):
                    raise ValueError("Mask frame timestamps differ from clip metadata")
                preview = frame.reformat(width=MASK_WIDTH, height=MASK_HEIGHT, format="gray",
                                         interpolation=Interpolation.POINT)
                output.extend(preview.to_ndarray().tobytes())
                if idx == first + count - 1:
                    break
        if len(output) != count * MASK_WIDTH * MASK_HEIGHT:
            raise ValueError("Mask video ended before the requested frames")
        return gzip.compress(output, compresslevel=1)
