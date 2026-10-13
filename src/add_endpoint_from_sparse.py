#!/usr/bin/env python3

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np


# ================================================================
# GLB / glTF constants
# ================================================================

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2

CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963

FLOAT = 5126
UNSIGNED_SHORT = 5123

TRIANGLES = 4


# ================================================================
# COLMAP pose
# ================================================================

def qvec_to_rotmat(qvec):
    """
    COLMAP quaternion:
        qvec = [qw, qx, qy, qz]

    返回：
        world -> camera 的旋转矩阵 R
    """

    qw, qx, qy, qz = qvec

    return np.array([
        [
            1.0 - 2.0 * (qy*qy + qz*qz),
            2.0 * (qx*qy - qw*qz),
            2.0 * (qx*qz + qw*qy)
        ],
        [
            2.0 * (qx*qy + qw*qz),
            1.0 - 2.0 * (qx*qx + qz*qz),
            2.0 * (qy*qz - qw*qx)
        ],
        [
            2.0 * (qx*qz - qw*qy),
            2.0 * (qy*qz + qw*qx),
            1.0 - 2.0 * (qx*qx + qy*qy)
        ]
    ], dtype=np.float64)


def camera_center_from_pose(qvec, tvec):
    """
    COLMAP 外参：

        X_cam = R * X_world + t

    相机光心：

        C = -R^T * t
    """

    R = qvec_to_rotmat(qvec)

    return -R.T @ tvec


# ================================================================
# 读取 COLMAP images.bin
# ================================================================

def read_null_terminated_string(f):

    data = bytearray()

    while True:

        ch = f.read(1)

        if len(ch) != 1:
            raise EOFError(
                "Unexpected EOF while reading image name "
                "from images.bin"
            )

        if ch == b"\x00":
            return data.decode("utf-8")

        data.extend(ch)


def read_images_bin(path):

    images = []

    with open(path, "rb") as f:

        raw = f.read(8)

        if len(raw) != 8:
            raise RuntimeError(
                f"Invalid COLMAP images.bin: {path}"
            )

        num_images = struct.unpack(
            "<Q",
            raw
        )[0]

        for _ in range(num_images):

            # ----------------------------------------------------
            # IMAGE_ID
            #
            # QW QX QY QZ
            #
            # TX TY TZ
            #
            # CAMERA_ID
            #
            # uint32 + 7 doubles + uint32
            # ----------------------------------------------------

            raw = f.read(64)

            if len(raw) != 64:
                raise RuntimeError(
                    f"Unexpected EOF in {path}"
                )

            values = struct.unpack(
                "<I7dI",
                raw
            )

            image_id = values[0]

            qvec = np.asarray(
                values[1:5],
                dtype=np.float64
            )

            tvec = np.asarray(
                values[5:8],
                dtype=np.float64
            )

            camera_id = values[8]

            # ----------------------------------------------------
            # Image name
            # ----------------------------------------------------

            name = read_null_terminated_string(
                f
            )

            # ----------------------------------------------------
            # POINTS2D
            # ----------------------------------------------------

            raw = f.read(8)

            if len(raw) != 8:
                raise RuntimeError(
                    f"Unexpected EOF in {path}"
                )

            num_points2d = struct.unpack(
                "<Q",
                raw
            )[0]

            # 每个 POINT2D：
            #
            # double x
            # double y
            # uint64 POINT3D_ID
            #
            # 共 24 bytes

            f.seek(
                num_points2d * 24,
                1
            )

            center = camera_center_from_pose(
                qvec,
                tvec
            )

            images.append({
                "image_id": image_id,
                "camera_id": camera_id,
                "name": name,
                "qvec": qvec,
                "tvec": tvec,
                "center": center,
            })

    return images


# ================================================================
# 读取 COLMAP images.txt
# ================================================================

def read_images_txt(path):

    images = []

    lines = Path(path).read_text(
        encoding="utf-8"
    ).splitlines()

    i = 0

    while i < len(lines):

        line = lines[i].strip()

        if not line or line.startswith("#"):
            i += 1
            continue

        parts = line.split(
            maxsplit=9
        )

        if len(parts) < 10:
            i += 1
            continue

        try:

            image_id = int(
                parts[0]
            )

            qvec = np.asarray(
                [
                    float(v)
                    for v in parts[1:5]
                ],
                dtype=np.float64
            )

            tvec = np.asarray(
                [
                    float(v)
                    for v in parts[5:8]
                ],
                dtype=np.float64
            )

            camera_id = int(
                parts[8]
            )

        except ValueError:

            i += 1
            continue

        name = parts[9]

        center = camera_center_from_pose(
            qvec,
            tvec
        )

        images.append({
            "image_id": image_id,
            "camera_id": camera_id,
            "name": name,
            "qvec": qvec,
            "tvec": tvec,
            "center": center,
        })

        # 下一行是 POINTS2D
        i += 2

    return images


# ================================================================
# sparse 路径
# ================================================================

def resolve_sparse_dir(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Sparse path does not exist: {path}"
        )

    # 用户直接传：
    #
    # sparse/0

    if (
        (path / "images.bin").is_file()
        or
        (path / "images.txt").is_file()
    ):
        return path


    raise FileNotFoundError(
        f"Could not find images.bin or images.txt "
    )


def load_colmap_images(sparse_path):

    sparse_dir = resolve_sparse_dir(
        sparse_path
    )

    images_bin = (
        sparse_dir
        /
        "images.bin"
    )

    images_txt = (
        sparse_dir
        /
        "images.txt"
    )

    if images_bin.is_file():

        print(
            f"[COLMAP] Reading {images_bin}"
        )

        images = read_images_bin(
            images_bin
        )

    else:

        print(
            f"[COLMAP] Reading {images_txt}"
        )

        images = read_images_txt(
            images_txt
        )

    if not images:
        raise RuntimeError(
            "No registered images found "
            "in the COLMAP sparse model"
        )

    return sparse_dir, images


# ================================================================
# 自然排序
# ================================================================

def natural_key(text):
    """
    让：

        image_8.jpg
        image_9.jpg
        image_10.jpg

    按真正数值顺序排列。
    """

    normalized = text.replace(
        "\\",
        "/"
    )

    parts = re.split(
        r"(\d+)",
        normalized
    )

    key = []

    for part in parts:

        if part.isdigit():

            key.append(
                (
                    0,
                    int(part)
                )
            )

        else:

            key.append(
                (
                    1,
                    part.lower()
                )
            )

    return tuple(key)


# ================================================================
# 选择最后一帧
# ================================================================


def select_last_image(images, explicit_name=None):
    if explicit_name:
        exact = [img for img in images if img["name"] == explicit_name]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise RuntimeError(f"Multiple exact matches for image name: {explicit_name}")
        basename_matches = [
            img for img in images if Path(img["name"]).name == explicit_name
        ]
        if len(basename_matches) == 1:
            return basename_matches[0]
        if len(basename_matches) > 1:
            raise RuntimeError(
                f"Multiple images have basename '{explicit_name}'. "
                "Please pass the full COLMAP image name."
            )
        raise RuntimeError(f"Image not found in COLMAP sparse model: {explicit_name}")

    ordered = sorted(images, key=lambda img: natural_key(img["name"]))
    print("\n[COLMAP] Last registered images by natural filename order:")
    for img in ordered[-min(5, len(ordered)):]:
        print(f"  IMAGE_ID={img['image_id']:6d}  {img['name']}")
    return ordered[-1]


# ================================================================
# 创建球体
# ================================================================

def create_uv_sphere(
    radius,
    lat_segments=16,
    lon_segments=24
):

    if radius <= 0:
        raise ValueError(
            "Sphere radius must be > 0"
        )

    if (
        lat_segments < 3
        or
        lon_segments < 3
    ):
        raise ValueError(
            "Sphere segment counts "
            "are too small"
        )

    vertices = []
    normals = []
    indices = []

    # ------------------------------------------------------------
    # Sphere vertices
    # ------------------------------------------------------------

    for i in range(
        lat_segments + 1
    ):

        phi = (
            math.pi
            *
            i
            /
            lat_segments
        )

        sin_phi = math.sin(
            phi
        )

        cos_phi = math.cos(
            phi
        )

        for j in range(
            lon_segments + 1
        ):

            theta = (
                2.0
                *
                math.pi
                *
                j
                /
                lon_segments
            )

            nx = (
                sin_phi
                *
                math.cos(theta)
            )

            ny = cos_phi

            nz = (
                sin_phi
                *
                math.sin(theta)
            )

            normals.append(
                (
                    nx,
                    ny,
                    nz
                )
            )

            vertices.append(
                (
                    radius * nx,
                    radius * ny,
                    radius * nz
                )
            )

    # ------------------------------------------------------------
    # Triangle indices
    # ------------------------------------------------------------

    row = (
        lon_segments + 1
    )

    for i in range(
        lat_segments
    ):

        for j in range(
            lon_segments
        ):

            a = (
                i
                *
                row
                +
                j
            )

            b = (
                (i + 1)
                *
                row
                +
                j
            )

            c = (
                (i + 1)
                *
                row
                +
                (j + 1)
            )

            d = (
                i
                *
                row
                +
                (j + 1)
            )

            indices.extend(
                (
                    a,
                    b,
                    c,

                    a,
                    c,
                    d
                )
            )

    vertices = np.asarray(
        vertices,
        dtype="<f4"
    )

    normals = np.asarray(
        normals,
        dtype="<f4"
    )

    if len(vertices) > 65535:

        raise RuntimeError(
            "Sphere has more than 65535 vertices; "
            "UNSIGNED_SHORT indices are insufficient"
        )

    indices = np.asarray(
        indices,
        dtype="<u2"
    )

    return (
        vertices,
        normals,
        indices
    )


# ================================================================
# binary alignment
# ================================================================

def append_aligned(
    blob,
    data,
    alignment=4
):

    padding = (
        -len(blob)
    ) % alignment

    if padding:

        blob += (
            b"\x00"
            *
            padding
        )

    offset = len(
        blob
    )

    blob += data

    return (
        blob,
        offset
    )


# ================================================================
# 读取 GLB
# ================================================================

def read_glb(path):

    data = Path(
        path
    ).read_bytes()

    if len(data) < 12:

        raise RuntimeError(
            f"File is too small to be "
            f"a valid GLB: {path}"
        )

    (
        magic,
        version,
        total_length
    ) = struct.unpack_from(
        "<III",
        data,
        0
    )

    if magic != GLB_MAGIC:

        raise RuntimeError(
            f"Not a GLB file: {path}"
        )

    if version != GLB_VERSION:

        raise RuntimeError(
            f"Only GLB 2.0 is supported, "
            f"got version {version}"
        )

    if total_length != len(data):

        raise RuntimeError(
            "GLB header length mismatch: "
            f"header={total_length}, "
            f"actual={len(data)}"
        )

    chunks = []

    offset = 12

    while offset < len(data):

        if offset + 8 > len(data):

            raise RuntimeError(
                "Invalid GLB chunk header"
            )

        (
            chunk_length,
            chunk_type
        ) = struct.unpack_from(
            "<II",
            data,
            offset
        )

        offset += 8

        end = (
            offset
            +
            chunk_length
        )

        if end > len(data):

            raise RuntimeError(
                "Invalid GLB chunk length"
            )

        chunks.append({
            "type":
                chunk_type,

            "data":
                bytes(
                    data[
                        offset:
                        end
                    ]
                )
        })

        offset = end

    # ------------------------------------------------------------
    # JSON 必须是第一个 chunk
    # ------------------------------------------------------------

    if (
        not chunks
        or
        chunks[0]["type"]
        !=
        CHUNK_JSON
    ):

        raise RuntimeError(
            "The first GLB chunk "
            "is not JSON"
        )

    json_bytes = (
        chunks[0]["data"]
        .rstrip(
            b" \t\r\n\x00"
        )
    )

    gltf = json.loads(
        json_bytes.decode(
            "utf-8"
        )
    )

    # ------------------------------------------------------------
    # 找 BIN chunk
    # ------------------------------------------------------------

    bin_indices = [
        i
        for i, c in enumerate(
            chunks
        )
        if c["type"]
        ==
        CHUNK_BIN
    ]

    if len(bin_indices) != 1:

        raise RuntimeError(
            "Expected exactly one BIN chunk "
            f"in the GLB, found "
            f"{len(bin_indices)}"
        )

    return (
        gltf,
        chunks,
        bin_indices[0]
    )


# ================================================================
# 保存 GLB
# ================================================================

def write_glb(
    path,
    gltf,
    chunks,
    bin_chunk_index,
    bin_blob
):

    # ------------------------------------------------------------
    # JSON chunk
    # ------------------------------------------------------------

    json_bytes = json.dumps(
        gltf,
        ensure_ascii=False,
        separators=(
            ",",
            ":"
        )
    ).encode(
        "utf-8"
    )

    json_padding = (
        -len(json_bytes)
    ) % 4

    json_bytes += (
        b" "
        *
        json_padding
    )

    # ------------------------------------------------------------
    # BIN chunk
    # ------------------------------------------------------------

    bin_chunk_data = bytes(
        bin_blob
    )

    bin_padding = (
        -len(
            bin_chunk_data
        )
    ) % 4

    bin_chunk_data += (
        b"\x00"
        *
        bin_padding
    )

    # ------------------------------------------------------------
    # 重建 chunks
    # ------------------------------------------------------------

    new_chunks = []

    for i, chunk in enumerate(
        chunks
    ):

        if i == 0:

            new_chunks.append({
                "type":
                    CHUNK_JSON,

                "data":
                    json_bytes
            })

        elif i == bin_chunk_index:

            new_chunks.append({
                "type":
                    CHUNK_BIN,

                "data":
                    bin_chunk_data
            })

        else:

            # 如果存在其他扩展 chunk，
            # 保持原始数据。

            chunk_data = (
                chunk["data"]
            )

            if (
                len(chunk_data)
                %
                4
                !=
                0
            ):

                chunk_data += (
                    b"\x00"
                    *
                    (
                        -len(
                            chunk_data
                        )
                    )
                    %
                    4
                )

            new_chunks.append({
                "type":
                    chunk["type"],

                "data":
                    chunk_data
            })

    # ------------------------------------------------------------
    # 总 GLB 长度
    # ------------------------------------------------------------

    total_length = (
        12
        +
        sum(
            8
            +
            len(
                c["data"]
            )
            for c
            in new_chunks
        )
    )

    output = bytearray()

    # Header

    output += struct.pack(
        "<III",
        GLB_MAGIC,
        GLB_VERSION,
        total_length
    )

    # Chunks

    for chunk in new_chunks:

        output += struct.pack(
            "<II",
            len(
                chunk["data"]
            ),
            chunk["type"]
        )

        output += (
            chunk["data"]
        )

    Path(
        path
    ).write_bytes(
        output
    )


# ================================================================
# 添加 endPoint
# ================================================================

def add_endpoint_to_gltf(
    gltf,
    original_bin_chunk,
    center,
    radius
):

    name = "endPoint"
    for node in gltf.get("nodes", []):
        if node.get("name") == name:
            raise RuntimeError(
                "The GLB already contains a node named 'endPoint'. "
                "Use the original OpenMVS GLB as input."
            )

    # ------------------------------------------------------------
    # 检查原 buffer
    # ------------------------------------------------------------

    buffers = gltf.get(
        "buffers"
    )

    if not buffers:

        raise RuntimeError(
            "GLB JSON contains no buffers"
        )

    # GLB 内部 buffer 不应有 URI

    if buffers[0].get(
        "uri"
    ) is not None:

        raise RuntimeError(
            "buffer[0] uses a URI. "
            "This script expects the "
            "primary buffer to be stored "
            "in the GLB BIN chunk."
        )

    old_buffer_length = int(
        buffers[0].get(
            "byteLength",
            0
        )
    )

    if old_buffer_length <= 0:

        raise RuntimeError(
            "Invalid buffers[0].byteLength"
        )

    if (
        old_buffer_length
        >
        len(
            original_bin_chunk
        )
    ):

        raise RuntimeError(
            "buffers[0].byteLength="
            f"{old_buffer_length} "
            "exceeds BIN chunk size "
            f"{len(original_bin_chunk)}"
        )

    # ------------------------------------------------------------
    # GLB BIN chunk 最后可能有 0~3 byte padding。
    #
    # 不把这些 padding 当作原始 buffer 数据。
    # ------------------------------------------------------------

    trailing_padding = (
        len(
            original_bin_chunk
        )
        -
        old_buffer_length
    )

    if trailing_padding > 3:

        raise RuntimeError(
            "Unexpected gap between "
            "buffers[0].byteLength and "
            "the BIN chunk size: "
            f"{trailing_padding} bytes"
        )

    blob = bytes(
        original_bin_chunk[
            :
            old_buffer_length
        ]
    )

    # ------------------------------------------------------------
    # 创建 endPoint 球
    # ------------------------------------------------------------

    (
        vertices,
        normals,
        indices
    ) = create_uv_sphere(
        radius
    )

    position_data = (
        vertices.tobytes()
    )

    normal_data = (
        normals.tobytes()
    )

    index_data = (
        indices.tobytes()
    )

    # ------------------------------------------------------------
    # 直接追加到原 GLB BIN buffer
    # ------------------------------------------------------------

    (
        blob,
        position_offset
    ) = append_aligned(
        blob,
        position_data
    )

    (
        blob,
        normal_offset
    ) = append_aligned(
        blob,
        normal_data
    )

    (
        blob,
        index_offset
    ) = append_aligned(
        blob,
        index_data
    )

    # ============================================================
    # BufferViews
    # ============================================================

    buffer_views = gltf.setdefault(
        "bufferViews",
        []
    )

    # POSITION

    position_bv = len(
        buffer_views
    )

    buffer_views.append({
        "name":
            "endPoint_positions",

        "buffer":
            0,

        "byteOffset":
            position_offset,

        "byteLength":
            len(
                position_data
            ),

        "target":
            ARRAY_BUFFER
    })

    # NORMAL

    normal_bv = len(
        buffer_views
    )

    buffer_views.append({
        "name":
            "endPoint_normals",

        "buffer":
            0,

        "byteOffset":
            normal_offset,

        "byteLength":
            len(
                normal_data
            ),

        "target":
            ARRAY_BUFFER
    })

    # INDICES

    index_bv = len(
        buffer_views
    )

    buffer_views.append({
        "name":
            "endPoint_indices",

        "buffer":
            0,

        "byteOffset":
            index_offset,

        "byteLength":
            len(
                index_data
            ),

        "target":
            ELEMENT_ARRAY_BUFFER
    })

    # ============================================================
    # Accessors
    # ============================================================

    accessors = gltf.setdefault(
        "accessors",
        []
    )

    # POSITION accessor

    position_accessor = len(
        accessors
    )

    accessors.append({
        "name":
            "endPoint_position_accessor",

        "bufferView":
            position_bv,

        "byteOffset":
            0,

        "componentType":
            FLOAT,

        "count":
            int(
                vertices.shape[0]
            ),

        "type":
            "VEC3",

        "min":
            [
                float(v)
                for v in
                vertices.min(
                    axis=0
                )
            ],

        "max":
            [
                float(v)
                for v in
                vertices.max(
                    axis=0
                )
            ]
    })

    # NORMAL accessor

    normal_accessor = len(
        accessors
    )

    accessors.append({
        "name":
            "endPoint_normal_accessor",

        "bufferView":
            normal_bv,

        "byteOffset":
            0,

        "componentType":
            FLOAT,

        "count":
            int(
                normals.shape[0]
            ),

        "type":
            "VEC3"
    })

    # INDEX accessor

    index_accessor = len(
        accessors
    )

    accessors.append({
        "name":
            "endPoint_index_accessor",

        "bufferView":
            index_bv,

        "byteOffset":
            0,

        "componentType":
            UNSIGNED_SHORT,

        "count":
            int(
                indices.shape[0]
            ),

        "type":
            "SCALAR",

        "min":
            [
                int(
                    indices.min()
                )
            ],

        "max":
            [
                int(
                    indices.max()
                )
            ]
    })

    # ============================================================
    # Material
    # ============================================================

    materials = gltf.setdefault(
        "materials",
        []
    )

    material_index = len(
        materials
    )

    materials.append({
        "name":
            "endPoint_material",

        "pbrMetallicRoughness": {

            # 红色
            "baseColorFactor":
                [
                    1.0,
                    0.0,
                    0.0,
                    1.0
                ],

            "metallicFactor":
                0.0,

            "roughnessFactor":
                0.5
        },

        "doubleSided":
            True
    })

    # ============================================================
    # Mesh
    # ============================================================

    meshes = gltf.setdefault(
        "meshes",
        []
    )

    mesh_index = len(
        meshes
    )

    meshes.append({

        # 用户要求的 name
        "name":
            name,

        "primitives": [
            {
                "attributes": {

                    "POSITION":
                        position_accessor,

                    "NORMAL":
                        normal_accessor
                },

                "indices":
                    index_accessor,

                "material":
                    material_index,

                "mode":
                    TRIANGLES
            }
        ]
    })

    # ============================================================
    # Node
    # ============================================================

    nodes = gltf.setdefault(
        "nodes",
        []
    )

    node_index = len(
        nodes
    )

    nodes.append({

        # 用户要求的 name
        "name":
            name,

        "mesh":
            mesh_index,

        # 球体在局部坐标系原点创建，
        # 然后整体移动到最后相机光心。

        "translation": [
            float(
                center[0]
            ),
            float(
                center[1]
            ),
            float(
                center[2]
            )
        ]
    })

    # ============================================================
    # 加入 GLB Scene
    # ============================================================

    scenes = gltf.setdefault(
        "scenes",
        []
    )

    if not scenes:

        scenes.append({
            "nodes":
                []
        })

        gltf["scene"] = 0

    scene_index = gltf.get(
        "scene",
        0
    )

    if (
        scene_index is None
        or
        not isinstance(
            scene_index,
            int
        )
    ):

        scene_index = 0

        gltf["scene"] = 0

    if (
        scene_index < 0
        or
        scene_index
        >=
        len(scenes)
    ):

        raise RuntimeError(
            f"Invalid default scene index: "
            f"{scene_index}"
        )

    scene_nodes = (
        scenes[
            scene_index
        ]
        .setdefault(
            "nodes",
            []
        )
    )

    scene_nodes.append(
        node_index
    )

    # ============================================================
    # 更新原 GLB buffer 长度
    # ============================================================

    buffers[0][
        "byteLength"
    ] = len(
        blob
    )

    return (
        gltf,
        blob,
        node_index,
        mesh_index
    )


# ================================================================
# main
# ================================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Read the last COLMAP camera center from sparse/0 and add a real "
            "sphere mesh named 'endPoint' into an OpenMVS GLB scene."
        )
    )
    parser.add_argument(
        "--sparse", required=True,
        help="COLMAP sparse model directory, e.g. ../sparse/0 or ../sparse"
    )
    parser.add_argument("-i", "--input", required=True, help="Input OpenMVS .glb")
    parser.add_argument("-o", "--output", required=True, help="Output .glb")
    parser.add_argument(
        "--radius", type=float, default=0.03,
        help="Sphere radius in model units. Default: 0.03"
    )
    parser.add_argument(
        "--last-image", default=None,
        help=(
            "Optional exact COLMAP image name or basename. "
            "If omitted, natural filename order is used."
        )
    )
    args = parser.parse_args()
    input_glb = Path(args.input)
    output_glb = Path(args.output)
    if not input_glb.is_file():
        raise FileNotFoundError(f"Input GLB does not exist: {input_glb}")
    if args.radius <= 0:
        raise ValueError("--radius must be > 0")

    sparse_dir, images = load_colmap_images(args.sparse)
    last = select_last_image(images, args.last_image)
    center = last["center"]
    print("\n" + "=" * 72)
    print("Selected last COLMAP camera")
    print("=" * 72)
    print(f"Sparse    : {sparse_dir}")
    print(f"IMAGE_ID  : {last['image_id']}")
    print(f"CAMERA_ID : {last['camera_id']}")
    print(f"NAME      : {last['name']}")
    print(f"qvec      : {last['qvec']}")
    print(f"tvec      : {last['tvec']}")
    print(f"Center C  : [{center[0]:.12f}, {center[1]:.12f}, {center[2]:.12f}]")

    gltf, chunks, bin_chunk_index = read_glb(input_glb)
    gltf, new_bin, node_index, mesh_index = add_endpoint_to_gltf(
        gltf=gltf,
        original_bin_chunk=chunks[bin_chunk_index]["data"],
        center=center,
        radius=args.radius,
    )
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    write_glb(output_glb, gltf, chunks, bin_chunk_index, new_bin)
    print("\n" + "=" * 72)
    print("Done")
    print("=" * 72)
    print(f"Output     : {output_glb}")
    print("Node name  : endPoint")
    print("Mesh name  : endPoint")
    print(f"Node index : {node_index}")
    print(f"Mesh index : {mesh_index}")
    print(f"Radius     : {args.radius}")
    print(f"Center     : [{center[0]:.12f}, {center[1]:.12f}, {center[2]:.12f}]")


if __name__ == "__main__":
    main()
