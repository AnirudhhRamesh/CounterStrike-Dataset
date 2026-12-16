"""Save captured player joints and cameras for the frames kept in each video."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Each raw frame is followed by its model headers and arrays of joint transforms.
FRAME_HEADER = np.dtype([
    ("capture_frame_id", "<u8"), ("camera_sequence", "<u8"), ("objects", "<u4"), ("reserved", "<u4"),
    ("camera", "<f4", (3, 4, 4)), ("viewmodel", "<f4", (3,)), ("padding", "<u4"),
])
OBJECT_HEADER = np.dtype([
    ("instance_id", "<u4"), ("parent_instance_id", "<u4"), ("player_slot", "<u4"), ("count", "<u4"),
    ("mesh_group_mask", "<u8"), ("effects", "<u4"), ("dormant", "<u4"), ("viewmodel", "<u4"),
    ("simulation_time", "<f4"), ("model", "S256"), ("render_enabled", "<u4"), ("padding", "<u4"),
])
# Keep world positions, scale and quaternion rotations in each model's joint order.
JOINT_SCHEMA = pa.struct([
    ("position", pa.list_(pa.float32(), 3)), ("rotation", pa.list_(pa.float32(), 4)), ("scale", pa.float32()),
])
POSE_SCHEMA = pa.schema([
    ("frame_idx", pa.uint32()), ("capture_frame_id", pa.uint64()), ("instance_id", pa.uint32()),
    ("parent_instance_id", pa.uint32()), ("player_slot", pa.uint16()), ("model", pa.string()),
    ("mesh_group_mask", pa.uint64()), ("viewmodel", pa.bool_()), ("render_enabled", pa.bool_()),
    ("effects", pa.uint32()), ("dormant", pa.bool_()), ("draw_enabled", pa.bool_()),
    ("simulation_time", pa.float32()), ("bones", pa.list_(JOINT_SCHEMA)),
])
# Store floats without lookup tables and group matching bytes before compression.
# This made poses about 46% smaller in two tested clips, preserving every float bit.
POSE_PARQUET_OPTIONS = dict(
    compression="zstd",
    use_dictionary=[field.name for field in POSE_SCHEMA if field.name not in ("bones", "simulation_time")],
    use_byte_stream_split=["simulation_time", "bones.list.element.position.list.element", "bones.list.element.rotation.list.element", "bones.list.element.scale"],
)
CAMERA_SCHEMA = pa.schema([
    ("frame_idx", pa.uint32()), ("capture_frame_id", pa.uint64()), ("camera_sequence", pa.uint64()),
    ("camera_kind", pa.string()), ("view_matrix", pa.list_(pa.float32(), 16)),
    ("projection", pa.list_(pa.float32(), 16)),
])


def read_poses(path):
    """Read each captured frame and its evaluated model transforms."""
    with Path(path).open("rb") as source:
        while raw := source.read(FRAME_HEADER.itemsize):
            if len(raw) != FRAME_HEADER.itemsize:
                raise ValueError("Truncated pose frame header")
            frame = np.frombuffer(raw, FRAME_HEADER)[0]
            if frame["objects"] > 256:
                raise ValueError("Unexpected pose object count")

            objects = []
            for _ in range(int(frame["objects"])):
                raw = source.read(OBJECT_HEADER.itemsize)
                if len(raw) != OBJECT_HEADER.itemsize:
                    raise ValueError("Truncated pose object header")
                header = np.frombuffer(raw, OBJECT_HEADER)[0]
                count = int(header["count"])
                if not 0 < count <= 256:
                    raise ValueError("Unexpected joint count")
                raw = source.read(count * 32)
                if len(raw) != count * 32:
                    raise ValueError("Truncated pose transforms")
                values = np.frombuffer(raw, "<f4").reshape(count, 8)
                objects.append((header, values))
            yield frame, objects


def save_poses(path, output_path, frame_ids, player_slot, width, height):
    """Write joints and cameras using exactly the frame IDs retained in RGB."""
    selected = {frame: index for index, frame in enumerate(frame_ids)}
    found = set()
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    metadata = {
        b"coordinates": b"Source world coordinates; source units; quaternion xyzw",
        b"timing": b"Evaluated skeletons read at Vulkan presentation entry; image alignment requires visual verification",
        b"joint_order": b"Engine model skeleton order; resolve names using the exact model asset",
    }
    pose_schema = POSE_SCHEMA.with_metadata(metadata)
    camera_schema = CAMERA_SCHEMA.with_metadata({b"matrix_layout": b"row major; column vectors; depth 0..1"})

    # Write in small groups so a long clip does not keep every skeleton in RAM.
    poses, cameras = [], []
    with pq.ParquetWriter(output_path / "poses.parquet", pose_schema, **POSE_PARQUET_OPTIONS) as pose_writer, pq.ParquetWriter(output_path / "cameras.parquet", camera_schema, compression="zstd") as camera_writer:
        for frame, objects in read_poses(path):
            frame_id = int(frame["capture_frame_id"])
            if frame_id not in selected:
                continue
            if frame_id in found:
                raise ValueError("Duplicate pose capture frame")
            found.add(frame_id)
            index = selected[frame_id]
            view, projection, _ = frame["camera"]
            if not np.isfinite(frame["camera"]).all() or not np.any(projection):
                raise ValueError("Missing pose capture camera")

            fov, near, far = frame["viewmodel"]
            if not (0 < fov < 180 and 0 < near < far):
                raise ValueError(f"Missing viewmodel projection: fov={fov}, near={near}, far={far}")
            viewmodel_projection = projection.copy()
            viewmodel_projection[0, 0] = 1 / np.tan(np.deg2rad(fov) / 2)
            viewmodel_projection[1, 1] = viewmodel_projection[0, 0] * width / height
            viewmodel_projection[2, 2] = -far / (far - near)
            viewmodel_projection[2, 3] = -near * far / (far - near)
            for kind, matrix in (("pov", projection), ("viewmodel", viewmodel_projection)):
                cameras.append(dict(frame_idx=index, capture_frame_id=frame_id, camera_sequence=int(frame["camera_sequence"]), camera_kind=kind, view_matrix=view.ravel().tolist(), projection=matrix.ravel().tolist()))

            for header, values in objects:
                instance = int(header["instance_id"])
                parent = int(header["parent_instance_id"])
                slot = int(header["player_slot"])
                is_viewmodel = bool(header["viewmodel"])
                model = bytes(header["model"]).split(b"\0", 1)[0].decode("utf-8")
                known = np.isfinite(values)

                # CS2 can show carried weapons even when their base entity has its hidden flag set.
                # Keep those world meshes when their joints have been computed.
                world_weapon = not is_viewmodel and model.startswith("weapons/") and known.all()
                entity_hidden = bool(int(header["effects"]) & 32)
                draw = bool(header["render_enabled"]) and not header["dormant"] and (world_weapon or not entity_hidden)
                draw = draw and ((slot == player_slot) if is_viewmodel else (slot != player_slot))

                # CS2 may leave joints uncomputed for hidden models. Keep those values as null.
                if not known.all():
                    if draw:
                        raise ValueError(f"Invalid joints in visible model {model}")
                    values = np.where(known, values, None)

                poses.append(dict(
                    frame_idx=index, capture_frame_id=frame_id, instance_id=instance, parent_instance_id=parent or None,
                    player_slot=slot, model=model, mesh_group_mask=int(header["mesh_group_mask"]),
                    viewmodel=is_viewmodel, render_enabled=bool(header["render_enabled"]),
                    effects=int(header["effects"]), dormant=bool(header["dormant"]), draw_enabled=bool(draw), simulation_time=float(header["simulation_time"]),
                    bones=[dict(position=bone[:3].tolist(), scale=bone[3], rotation=bone[4:].tolist()) for bone in values],
                ))
            if len(cameras) >= 64:
                pose_writer.write_table(pa.Table.from_pylist(poses, schema=pose_schema))
                camera_writer.write_table(pa.Table.from_pylist(cameras, schema=camera_schema))
                poses, cameras = [], []

        if poses:
            pose_writer.write_table(pa.Table.from_pylist(poses, schema=pose_schema))
        if cameras:
            camera_writer.write_table(pa.Table.from_pylist(cameras, schema=camera_schema))
        if found != set(selected):
            raise ValueError(f"Missing skeleton samples for {len(selected) - len(found)} RGB frames")
    return dict(frames=len(found), poses_bytes=(output_path / "poses.parquet").stat().st_size, cameras_bytes=(output_path / "cameras.parquet").stat().st_size, coordinates="Source world coordinates", frame_binding="capture_frame_id", alignment="experimental; visually verify", player_identity="controller slot; join to preprocessed player_slot")
