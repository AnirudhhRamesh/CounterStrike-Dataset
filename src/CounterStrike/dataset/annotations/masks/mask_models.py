"""Read exported model meshes and apply the joints captured by CS2."""

import json
from pathlib import Path

import numpy as np


def read_accessor(document, buffers, index):
    """Read a numeric array from an exported glTF model."""
    entry = document["accessors"][index]
    view = document["bufferViews"][entry["bufferView"]]
    dtype = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[entry["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[entry["type"]]
    offset = view.get("byteOffset", 0) + entry.get("byteOffset", 0)
    stride = view.get("byteStride", width * dtype.itemsize)
    values = np.ndarray((entry["count"], width), dtype=dtype, buffer=buffers[view["buffer"]], offset=offset, strides=(stride, dtype.itemsize)).copy()
    if entry.get("normalized") and dtype.kind == "u":
        values = values.astype(np.float32) / np.iinfo(dtype).max
    return values


def load_model(assets_path, asset, mesh_mask):
    """Load the model parts selected by the captured mesh flags."""
    path = Path(assets_path) / "assets" / asset["asset_file"]
    document = json.loads(path.read_text())
    buffers = [(path.parent / buffer["uri"]).read_bytes() for buffer in document["buffers"]]
    groups = {mesh["name"]: int(mesh["group_mask"]) for mesh in asset["meshes"]}
    joints = {name: index for index, name in enumerate(asset["bones"])}

    meshes = []
    for node in document["nodes"]:
        if "mesh" not in node or "skin" not in node:
            continue

        name = node.get("name", "").split(".vmdl_c.")[-1]
        group = groups.get(name, (1 << 64) - 1)
        if group and not group & int(mesh_mask):
            continue

        skin = document["skins"][node["skin"]]
        bone_indices = [joints[document["nodes"][index]["name"]] for index in skin["joints"]]
        if len(bone_indices) > 128:
            raise ValueError(f"Mask rendering supports at most 128 joints per mesh: {asset['source_path']}")
        inverse_bind = read_accessor(document, buffers, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)

        for primitive in document["meshes"][node["mesh"]]["primitives"]:
            fields = primitive["attributes"]
            meshes.append(dict(
                positions=read_accessor(document, buffers, fields["POSITION"]).astype("f4"),
                joints=read_accessor(document, buffers, fields["JOINTS_0"]).astype("i4"),
                weights=read_accessor(document, buffers, fields["WEIGHTS_0"]).astype("f4"),
                indices=read_accessor(document, buffers, primitive["indices"]).ravel().astype("u4"),
                bone_indices=bone_indices, inverse_bind=inverse_bind,
            ))
    return meshes


def bone_matrices(bones):
    """Convert captured joint positions, rotations and scales into mesh transforms."""
    return joint_matrices([bone["position"] for bone in bones], [bone["rotation"] for bone in bones],
                          [bone["scale"] for bone in bones])


def joint_matrices(positions, rotations, scales):
    """Build transforms for a batch of captured joints."""
    rotations = np.array(rotations, dtype=float).reshape(-1, 4)
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    x, y, z, w = rotations.T
    rotation = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], axis=-1).reshape(-1, 3, 3)

    # Exported meshes use metres; the captured joints use Source world units (inches).
    scales = np.asarray(scales, dtype=float) / 0.0254
    matrices = np.broadcast_to(np.eye(4), (len(rotations), 4, 4)).copy()
    matrices[:, :3, :3] = rotation * scales[:, None, None]
    matrices[:, :3, 3] = np.asarray(positions).reshape(-1, 3)
    return matrices
