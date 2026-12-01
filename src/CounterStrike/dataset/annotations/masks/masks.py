"""Save player, weapon and first-person masks together in one lossless video."""

import json
import multiprocessing
from collections import namedtuple
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import av
import moderngl
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from dataset.annotations.masks.mask_models import bone_matrices, joint_matrices, load_model
from dataset.labels.masks import MASK_ENCODING, mask_label_map

# The first five swatches belong to the starting T team and the last five to starting CT.
PLAYER_COLORS = np.frombuffer(bytes.fromhex("ff5f68 7ae79c 76bcff e7a4ff ffbf64 "
                                            "5cddd7 ee89c2 c7dd68 b3a1ff f4e5a3"), dtype=np.uint8).reshape(10, 3)
DROPPED_WEAPON_COLOR = np.array([110, 118, 130], dtype=np.uint8)


def mask_color_metadata(player_slots, starting_sides):
    """Give each POV a body and weapon color for the whole match."""
    colors = {}
    for side, offset in (("T", 0), ("CT", 5)):
        povs = sorted(pov for pov, starting_side in starting_sides.items() if starting_side == side)
        if len(povs) > 5:
            raise ValueError(f"More than five POVs have starting side {side}")
        for index, pov in enumerate(povs):
            colors[pov] = PLAYER_COLORS[offset + index]

    if colors.keys() != set(player_slots.values()):
        raise ValueError("Each mask POV needs a T or CT starting side")

    return dict(label_map=mask_label_map(player_slots, colors, DROPPED_WEAPON_COLOR),
                player_colors={str(slot): dict(pov_idx=int(pov), player_rgb=colors[pov].tolist(), weapon_rgb=(colors[pov] // 2).tolist())
                               for slot, pov in player_slots.items()}, dropped_weapon_rgb=DROPPED_WEAPON_COLOR.tolist())


Pose = namedtuple("Pose", "model mesh_group_mask player_slot bones")


class MaskRenderer:
    """Draw the visible parts of players, first-person models and weapons."""

    def __init__(self, assets_path, width, height, map_mesh=None, player_slots=None):
        """Load the models and prepare an image for drawing masks."""
        self.assets_path = Path(assets_path)
        self.assets = {asset["source_path"]: asset for asset in json.loads((self.assets_path / "models.json").read_text())}
        self.player_slots = {} if player_slots is None else player_slots

        # Look up each slot's body and weapon labels instead of scanning the image for every player.
        self.player_labels = np.full(256, 255, dtype=np.uint8)
        self.weapon_labels = np.full(256, 255, dtype=np.uint8)
        self.player_labels[0] = 0
        self.weapon_labels[0] = 22
        for slot, pov_idx in self.player_slots.items():
            if not 1 <= slot <= 255 or not 0 <= pov_idx < len(PLAYER_COLORS):
                raise ValueError("Mask IDs require player slots 1..255 and POV IDs 0..9")
            self.player_labels[slot] = 2 + pov_idx
            self.weapon_labels[slot] = 12 + pov_idx

        # Draw into an image without opening a window.
        self.identity = np.eye(4, dtype=np.float32)
        self.bone_buffer = np.broadcast_to(self.identity, (128, 4, 4)).copy()
        self.resources = []
        self.models = {}
        self.map_geometry = None
        self.context = moderngl.create_standalone_context(backend="egl")
        try:
            self.framebuffer = self.context.simple_framebuffer((width, height), components=1)
            self.resources.append(self.framebuffer)
            self.context.enable(moderngl.DEPTH_TEST)

            # Draw the final label ID at each pixel after applying the recorded bones.
            self.model_program = self.context.program(vertex_shader="""
                #version 330
                uniform mat4 camera;
                uniform mat4 bones[128];
                in vec3 position;
                in ivec4 joints;
                in vec4 weights;
                void main() {
                    mat4 skin = weights.x * bones[joints.x] + weights.y * bones[joints.y]
                              + weights.z * bones[joints.z] + weights.w * bones[joints.w];
                    gl_Position = camera * skin * vec4(position, 1);
                }
            """, fragment_shader="""
                #version 330
                uniform float label;
                out vec4 color;
                void main() { color = vec4(label, 0, 0, 1); }
            """)
            self.resources.append(self.model_program)

            if map_mesh is not None:
                self._load_map(map_mesh)
        except BaseException:
            self.close()
            raise

    def _load_map(self, path):
        """Load the Awpy map triangles used to hide players behind walls."""
        raw = Path(path).read_bytes()
        if raw[:4] != b"AWMH":
            raise ValueError("Use an Awpy .mesh file for map occlusion")
        _, vertex_count, triangle_count = np.frombuffer(raw, "<u4", count=3, offset=4)
        points = np.frombuffer(raw, "<f4", count=int(vertex_count) * 3, offset=16)
        indices = np.frombuffer(raw, "<u4", count=int(triangle_count) * 3, offset=16 + int(vertex_count) * 12)
        program = self.context.program(vertex_shader="""
            #version 330
            uniform mat4 camera;
            in vec3 position;
            void main() { gl_Position = camera * vec4(position, 1); }
        """, fragment_shader="""
            #version 330
            out vec4 color;
            void main() { color = vec4(0, 0, 0, 1); }
        """)
        self.resources.append(program)
        buffer = self.context.buffer(points.tobytes())
        elements = self.context.buffer(indices.tobytes())
        self.resources.extend([buffer, elements])
        triangles = self.context.vertex_array(program, [(buffer, "3f", "position")], elements)
        self.resources.append(triangles)
        self.map_geometry = program, triangles

    def _model_meshes(self, row):
        """Upload each model once and reuse it for the remaining frames."""
        key = row.model, int(row.mesh_group_mask)
        if key not in self.models:
            meshes = load_model(self.assets_path, self.assets[row.model], row.mesh_group_mask)
            for mesh in meshes:
                positions = self.context.buffer(mesh["positions"].tobytes())
                joints = self.context.buffer(mesh["joints"].tobytes())
                weights = self.context.buffer(mesh["weights"].tobytes())
                elements = self.context.buffer(mesh["indices"].tobytes())
                self.resources.extend([positions, joints, weights, elements])
                attributes = [(positions, "3f", "position"), (joints, "4i", "joints"), (weights, "4f", "weights")]
                mesh["triangles"] = self.context.vertex_array(self.model_program, attributes, elements)
                self.resources.append(mesh["triangles"])
            self.models[key] = meshes
        return self.models[key]

    def _draw(self, rows, camera, first_person):
        """Draw the mask labels for one camera."""
        matrix = np.array(camera.projection).reshape(4, 4) @ np.array(camera.view_matrix).reshape(4, 4)
        # Convert the camera depth range from CS2's 0..1 to OpenGL's -1..1.
        matrix[2] = 2 * matrix[2] - matrix[3]
        camera_bytes = matrix.T.astype("f4").tobytes()
        if not first_person:
            self.map_geometry[0]["camera"].write(camera_bytes)
            self.map_geometry[1].render()

        self.model_program["camera"].write(camera_bytes)
        for row in rows:
            is_weapon = row.model.startswith("weapons/")
            if first_person:
                if not is_weapon and not row.model.startswith("agents/"):
                    raise ValueError(f"Unclassified first-person model: {row.model}")
                label = 1
            else:
                slot = int(row.player_slot)
                if not 0 <= slot <= 255:
                    raise ValueError("Player-slot mask IDs must fit in an 8-bit image")
                label = (self.weapon_labels if is_weapon else self.player_labels)[slot]

            self.model_program["label"].value = int(label) / 255
            for mesh in self._model_meshes(row):
                indices = mesh["bone_indices"]
                count = len(indices)
                self.bone_buffer[:count] = (row.bones[indices] @ mesh["inverse_bind"]).transpose(0, 2, 1)
                self.model_program["bones"].write(self.bone_buffer)
                mesh["triangles"].render()
                self.bone_buffer[:count] = self.identity

    def render_frame(self, poses, cameras):
        """Return one label image for the visible models in this frame."""
        world, first_person = [], []
        for row in poses[poses.draw_enabled].itertuples():
            rows = first_person if row.viewmodel else world
            rows.append(Pose(row.model, row.mesh_group_mask, row.player_slot, bone_matrices(row.bones)))
        return self._render_labels(world, first_person, cameras)

    def _render_labels(self, world, first_person, cameras):
        self.framebuffer.use()
        self.framebuffer.clear(0, 0, 0, 1, depth=1)
        self._draw(world, cameras.loc["pov"], False)

        # Reset depth for the first-person camera while keeping the world labels.
        self.framebuffer.color_mask = (False, False, False, False)
        self.framebuffer.use()
        self.framebuffer.clear(depth=1)
        self.framebuffer.color_mask = (True, True, True, True)
        self.framebuffer.use()
        self._draw(first_person, cameras.loc["viewmodel"], True)

        width, height = self.framebuffer.size
        labels = np.frombuffer(self.framebuffer.read(components=1, alignment=1), np.uint8).reshape(height, width)[::-1]
        if labels.max() == 255:
            raise ValueError("Missing player-to-POV mapping for visible model")
        return labels

    def close(self):
        """Release the drawing buffers and GPU context."""
        for resource in reversed(self.resources):
            resource.release()
        self.context.release()


def _pose_frames(poses_file):
    """Read one group of pose frames and transform its visible joints together."""
    columns = ["frame_idx", "capture_frame_id", "draw_enabled", "viewmodel", "model", "mesh_group_mask", "player_slot", "bones"]
    for group in range(poses_file.num_row_groups):
        poses = poses_file.read_row_group(group, columns=columns)
        if not poses.num_rows:
            continue

        frame_ids = poses["frame_idx"].to_numpy()
        boundaries = np.r_[0, np.flatnonzero(frame_ids[1:] != frame_ids[:-1]) + 1]
        capture_ids = poses["capture_frame_id"].to_numpy()
        visible = poses.filter(poses["draw_enabled"]).combine_chunks()
        world, first_person = {}, {}
        if visible.num_rows:
            bones = visible["bones"].chunk(0)
            joints = bones.flatten()
            matrices = joint_matrices(joints.field("position").flatten().to_numpy(),
                                      joints.field("rotation").flatten().to_numpy(), joints.field("scale").to_numpy())
            offsets = bones.offsets.to_numpy()
            offsets = offsets - offsets[0]
            fields = ["frame_idx", "viewmodel", "model", "mesh_group_mask", "player_slot"]
            rows = zip(*(visible[name].to_pylist() for name in fields), offsets[:-1], offsets[1:], strict=True)
            for frame, viewmodel, model, mesh_group_mask, slot, start, end in rows:
                target = first_person if viewmodel else world
                target.setdefault(frame, []).append(Pose(model, mesh_group_mask, slot, matrices[start:end]))

        for start, end in zip(boundaries, np.r_[boundaries[1:], len(frame_ids)], strict=True):
            frame = int(frame_ids[start])
            yield frame, capture_ids[start:end], world.get(frame, ()), first_person.get(frame, ())


def render_masks(clip_path, assets_path, map_mesh, output_path=None):
    """Save one lossless masks.mkv from a clip's recorded poses and cameras."""
    if map_mesh is None:
        raise ValueError("map_mesh is required to hide models behind walls")

    clip_path = Path(clip_path)
    metadata = json.loads((clip_path / "metadata.json").read_text())
    width, height, fps = metadata["width"], metadata["height"], metadata["fps"]

    # Match the game's player slots to the anonymous POV numbers used by the dataset.
    clips_path = clip_path.parent.parent / "clips.parquet"
    clips = pq.ParquetFile(clips_path).read(columns=["player_slot", "pov_idx", "starting_side"]).to_pandas().drop_duplicates()
    if clips.player_slot.duplicated().any() or clips.pov_idx.duplicated().any():
        raise ValueError("clips.parquet must map each player slot to one POV ID")
    player_slots = {int(row.player_slot): int(row.pov_idx) for row in clips.itertuples()}
    colors = mask_color_metadata(player_slots, clips.set_index("pov_idx").starting_side.to_dict())

    output_path = Path(output_path) if output_path is not None else clip_path / "annotations"
    output_path.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path / ".masks.mkv"
    poses_file = pq.ParquetFile(clip_path / "poses.parquet")
    cameras = pq.ParquetFile(clip_path / "cameras.parquet").read().to_pandas().set_index(["frame_idx", "camera_kind"])

    renderer = MaskRenderer(assets_path, width, height, map_mesh, player_slots)
    frames = 0
    try:
        with av.open(str(temporary_path), "w", format="matroska") as video:
            stream = video.add_stream("ffv1", rate=fps)
            stream.width, stream.height = width, height
            stream.pix_fmt = "gray"
            stream.thread_count = 4

            for frame_idx, capture_ids, world, first_person in _pose_frames(poses_file):
                if frame_idx != frames:
                    raise ValueError(f"Missing or out-of-order pose frame {frames}")

                frame_cameras = cameras.loc[frame_idx]
                capture_id = capture_ids[0]
                if not ((capture_ids == capture_id).all() and (frame_cameras.capture_frame_id == capture_id).all()):
                    raise ValueError(f"Joint and camera capture IDs differ at frame {frames}")

                labels = renderer._render_labels(world, first_person, frame_cameras)
                frame = av.VideoFrame.from_ndarray(labels, format="gray")
                frame.pts = frames
                for packet in stream.encode(frame):
                    video.mux(packet)
                frames += 1

            if frames != metadata["frames"]:
                raise ValueError(f"Expected {metadata['frames']} pose frames, found {frames}")

            for packet in stream.encode():
                video.mux(packet)

        temporary_path.replace(output_path / "masks.mkv")
        result = dict(frames=frames, fps=fps, width=width, height=height, frame0_tick=metadata["frame0_tick"],
                      masks={"masks": dict(file="masks.mkv", labels="0 background; 1 first-person viewmodel; 2-11 player bodies; 12-21 owned world weapons; 22 dropped weapons")},
                      method="Exported models and captured poses with map collision geometry; smoke and transparent materials are not reproduced",
                      encoding=MASK_ENCODING, **colors)
        (output_path / "metadata.json").write_text(json.dumps(result, indent=2))
    finally:
        renderer.close()
        temporary_path.unlink(missing_ok=True)
    return output_path


def render_mask_clips(clip_paths, assets_path, map_mesh, output_paths=None, workers=6, *, on_status=None):
    """Save each clip's masks at the recorded resolution and frame rate."""
    if workers < 1:
        raise ValueError("Mask workers must be at least one")

    clip_paths = list(clip_paths)
    if not clip_paths:
        return []

    output_paths = [None] * len(clip_paths) if output_paths is None else list(output_paths)
    if len(output_paths) != len(clip_paths):
        raise ValueError("Provide one output path per clip")

    jobs = [(clip, assets_path, map_mesh, output) for clip, output in zip(clip_paths, output_paths)]
    if on_status is not None:
        on_status(f"Masks 0/{len(jobs)} clips")

    if workers == 1:
        results = []
        for job in tqdm(jobs, desc="Rendering masks", unit="clip", leave=None, disable=on_status is not None):
            results.append(render_masks(*job))
            if on_status is not None:
                on_status(f"Masks {len(results)}/{len(jobs)} clips")
        return results

    # Start fresh processes so each can create its own OpenGL drawing context.
    results = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = {pool.submit(render_masks, *job): index for index, job in enumerate(jobs)}
        try:
            progress = tqdm(as_completed(pending), total=len(pending), desc="Rendering masks", unit="clip", leave=None, disable=on_status is not None)
            for count, future in enumerate(progress, start=1):
                results[pending[future]] = future.result()
                if on_status is not None:
                    on_status(f"Masks {count}/{len(jobs)} clips")
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return results
