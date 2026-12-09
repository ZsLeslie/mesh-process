"""Reduce color discontinuities in a single textured mesh stored in a GLB."""

import argparse
from dataclasses import dataclass
import io
import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, spsolve


LUMA = np.array([0.2126, 0.7152, 0.0722])
COMPONENT_TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


@dataclass
class Glb:
    document: dict
    binary: memoryview

    @classmethod
    def read(cls, path):
        raw = memoryview(path.read_bytes())
        if len(raw) < 28 or struct.unpack_from("<4sII", raw) != (b"glTF", 2, len(raw)):
            raise ValueError("输入必须是有效的 GLB 2.0 文件。")
        json_size, json_type = struct.unpack_from("<I4s", raw, 12)
        bin_header = 20 + json_size
        if json_type != b"JSON" or bin_header + 8 > len(raw):
            raise ValueError("GLB 缺少 JSON 或 BIN 数据块。")
        bin_size, bin_type = struct.unpack_from("<I4s", raw, bin_header)
        if bin_type != b"BIN\x00" or bin_header + 8 + bin_size != len(raw):
            raise ValueError("此程序需要恰好一个内嵌的 BIN 数据块。")
        document = json.loads(bytes(raw[20:bin_header]))
        buffers = document["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0]:
            raise ValueError("此程序需要单个内嵌缓冲区。")
        buffer_length = buffers[0]["byteLength"]
        if not 0 <= bin_size - buffer_length <= 3:
            raise ValueError("GLB 声明的缓冲区长度不正确。")
        extensions = set(document.get("extensionsUsed", [])) - {"KHR_materials_unlit"}
        if extensions:
            raise ValueError(f"此程序不支持这些 glTF 扩展：{', '.join(sorted(extensions))}")
        return cls(document, raw[bin_header + 8:bin_header + 8 + buffer_length])

    def view(self, index):
        view = self.document["bufferViews"][index]
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        if view["buffer"] != 0 or not 0 <= start <= end <= len(self.binary):
            raise ValueError(f"bufferView {index} 超出内嵌缓冲区。")
        return self.binary[start:end]

    def accessor(self, index, shape, components):
        accessor = self.document["accessors"][index]
        component = accessor["componentType"]
        if ("sparse" in accessor or "bufferView" not in accessor
                or accessor["type"] != shape or component not in components):
            raise ValueError(f"不支持 accessor {index} 的数据布局。")
        view_index = accessor["bufferView"]
        view = self.document["bufferViews"][view_index]
        dtype = np.dtype(COMPONENT_TYPES[component])
        width = 1 if shape == "SCALAR" else int(shape[-1])
        stride = view.get("byteStride", width * dtype.itemsize)
        values = np.ndarray(
            (accessor["count"], width), dtype=dtype, buffer=self.view(view_index),
            offset=accessor.get("byteOffset", 0), strides=(stride, dtype.itemsize),
        )
        if accessor.get("normalized", False) and dtype.kind == "u":
            values = values.astype(np.float32) / np.iinfo(dtype).max
        return values

    def save(self, path, replacements):
        document = self.document
        views = document["bufferViews"]
        view_order = sorted(range(len(views)), key=lambda index: views[index].get("byteOffset", 0))
        cursor = 0
        binary = bytearray()
        for index in view_order:
            view = views[index]
            start = view.get("byteOffset", 0)
            size = view["byteLength"]
            if start < cursor:
                raise ValueError("此程序需要互不重叠的 bufferView。")
            data = self.view(index)
            binary.extend(self.binary[cursor:start])
            view["byteOffset"] = len(binary)
            if index in replacements:
                data = replacements[index]
                view["byteLength"] = len(data)
            binary.extend(data)
            # Keep the displacement of subsequent buffer views a multiple of four.
            binary.extend(b"\0" * ((size - len(data)) % 4))
            cursor = start + size
        binary.extend(self.binary[cursor:])
        document["buffers"][0]["byteLength"] = len(binary)
        binary.extend(b"\0" * (-len(binary) % 4))
        metadata = json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        metadata += b" " * (-len(metadata) % 4)
        with path.open("xb") as output:
            try:
                output.write(struct.pack("<4sII", b"glTF", 2, 28 + len(metadata) + len(binary)))
                output.write(struct.pack("<I4s", len(metadata), b"JSON"))
                output.write(metadata)
                output.write(struct.pack("<I4s", len(binary), b"BIN\x00"))
                output.write(binary)
                output.flush()
            except BaseException:
                output.close()
                path.unlink()
                raise


@dataclass
class Atlas:
    view: int
    image_format: str
    pixels: np.ndarray


@dataclass
class Surface:
    positions: np.ndarray
    faces: np.ndarray
    texels: np.ndarray
    pages: np.ndarray
    atlases: list


def decode_image(data, image_format):
    with Image.open(io.BytesIO(data), formats=(image_format,)) as image:
        has_alpha = "A" in image.getbands() or "transparency" in image.info
        return np.array(image.convert("RGBA" if has_alpha else "RGB"))


def load_surface(glb):
    doc = glb.document
    if len(doc["meshes"]) != 1:
        raise ValueError("此程序接受包含一个网格的 GLB，网格可以包含多个三角面图元。")

    positions, faces, texels, pages, atlases = [], [], [], [], []
    image_pages = {}
    position_count = 0
    mime_formats = {"image/jpeg": "JPEG", "image/png": "PNG"}
    for primitive in doc["meshes"][0]["primitives"]:
        if primitive.get("mode", 4) != 4 or "targets" in primitive:
            raise ValueError("此程序支持静态三角面网格。")
        attributes = primitive["attributes"]
        material = doc["materials"][primitive["material"]]["pbrMetallicRoughness"]
        if "COLOR_0" in attributes or material.get("baseColorFactor", [1, 1, 1, 1])[:3] != [1, 1, 1]:
            raise ValueError("此程序需要直接使用底色贴图的材质（无顶点色或 RGB 乘数）。")
        color_texture = material["baseColorTexture"]
        texture = doc["textures"][color_texture["index"]]
        image_index = texture["source"]
        if image_index not in image_pages:
            image = doc["images"][image_index]
            image_format = mime_formats.get(image.get("mimeType"))
            if "bufferView" not in image or image_format is None:
                raise ValueError("底色贴图必须是内嵌的 JPEG 或 PNG。")
            view = image["bufferView"]
            image_pages[image_index] = len(atlases)
            atlases.append(Atlas(view, image_format, decode_image(glb.view(view), image_format)))
        page = image_pages[image_index]

        verts = glb.accessor(attributes["POSITION"], "VEC3", (5126,))
        uv_name = f"TEXCOORD_{color_texture.get('texCoord', 0)}"
        uv = glb.accessor(attributes[uv_name], "VEC2", (5121, 5123, 5126)).astype(np.float32)
        if "indices" in primitive:
            indices = glb.accessor(primitive["indices"], "SCALAR", (5121, 5123, 5125)).ravel()
        else:
            indices = np.arange(len(verts), dtype=np.uint32)
        if (len(verts) != len(uv) or len(indices) % 3 or indices.dtype.kind != "u"
                or np.any(indices >= len(verts)) or not np.isfinite(verts).all()):
            raise ValueError("三角面索引或顶点数据无效。")
        if not np.isfinite(uv).all() or np.any((uv < -1e-6) | (uv > 1 + 1e-6)):
            raise ValueError("贴图 UV 必须位于 [0, 1]，此程序面向图集贴图。")
        if not len(indices):
            continue

        triangles = indices.reshape(-1, 3)
        height, width = atlases[page].pixels.shape[:2]
        positions.append(verts)
        faces.append(triangles.astype(np.int64) + position_count)
        texels.append(uv[triangles] * np.array([width, height], dtype=np.float32) - 0.5)
        pages.append(np.full(len(triangles), page, dtype=np.int32))
        position_count += len(verts)

    if not faces:
        raise ValueError("GLB 中没有可处理的三角面。")
    atlas_views = {atlas.view for atlas in atlases}
    if len(atlas_views) != len(atlases):
        raise ValueError("不同图像条目不能共用同一个图像 bufferView。")
    if any(accessor.get("bufferView") in atlas_views for accessor in doc["accessors"]):
        raise ValueError("图像和 accessor 不能共用同一个 bufferView。")
    # This position merge is only for finding shared edges. It is never written to the GLB.
    unique, inverse = np.unique(np.concatenate(positions), axis=0, return_inverse=True)
    welded_faces = inverse.reshape(-1)[np.concatenate(faces)].astype(np.int32)
    return Surface(unique, welded_faces, np.concatenate(texels), np.concatenate(pages), atlases)


@dataclass
class Seams:
    face_left: np.ndarray
    face_right: np.ndarray
    corners_left: np.ndarray
    corners_right: np.ndarray
    opposite_left: np.ndarray
    opposite_right: np.ndarray
    weights: np.ndarray
    chart_count: int
    charts: np.ndarray
    areas: np.ndarray
    valid_faces: np.ndarray


def cross_2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def find_seams(surface):
    faces, texels, pages = surface.faces, surface.texels, surface.pages
    start = faces.ravel()
    end = faces[:, [1, 2, 0]].ravel()
    edge_ids = np.minimum(start, end).astype(np.int64) * len(surface.positions) + np.maximum(start, end)
    order = np.argsort(edge_ids, kind="stable")
    _, first, counts = np.unique(edge_ids[order], return_index=True, return_counts=True)
    two_face = first[counts == 2]
    left, right = order[two_face], order[two_face + 1]
    fl, kl = left // 3, left % 3
    fr, kr = right // 3, right % 3
    aligned = start[left] == start[right]
    jl = np.column_stack((kl, (kl + 1) % 3))
    jr = np.column_stack((np.where(aligned, kr, (kr + 1) % 3),
                          np.where(aligned, (kr + 1) % 3, kr)))

    points = surface.positions[faces]
    normals = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0])
    twice_area = np.linalg.norm(normals, axis=1)
    uv_area = cross_2d(texels[:, 1] - texels[:, 0], texels[:, 2] - texels[:, 0])
    valid = (twice_area > 0) & (np.abs(uv_area) > 1e-7)
    valid_edges = valid[fl] & valid[fr]
    matching = (pages[fl] == pages[fr]) & (
        np.max(np.abs(texels[fl[:, None], jl] - texels[fr[:, None], jr]), axis=(1, 2)) < 0.02
    )
    connected = valid_edges & matching
    graph = coo_matrix((np.ones(np.count_nonzero(connected)), (fl[connected], fr[connected])),
                       shape=(len(faces), len(faces))).tocsr()
    count, charts = connected_components(graph, directed=False)

    split = valid_edges & ~matching
    fl, fr, jl, jr, kl, kr = (values[split] for values in (fl, fr, jl, jr, kl, kr))
    edge = points[fl, jl[:, 1]] - points[fl, jl[:, 0]]
    length = np.linalg.norm(edge, axis=1)
    weights = np.empty(0, dtype=np.float32)
    if len(length):
        normal_cos = np.einsum("ij,ij->i", normals[fl], normals[fr]) / (twice_area[fl] * twice_area[fr])
        weights = np.clip(length / np.median(length), 0.2, 3) * (0.28 + 0.72 * np.clip(normal_cos, 0, 1)**2)
    return Seams(fl, fr, jl, jr, (kl + 2) % 3, (kr + 2) % 3,
                 weights, count, charts, twice_area / 2, valid)


def bilinear_rgb(pixels, coords):
    height, width = pixels.shape[:2]
    x = np.clip(coords[..., 0], 0, width - 1)
    y = np.clip(coords[..., 1], 0, height - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    tx, ty = (x - x0)[..., None], (y - y0)[..., None]
    top = pixels[y0, x0, :3] * (1 - tx) + pixels[y0, x1, :3] * tx
    bottom = pixels[y1, x0, :3] * (1 - tx) + pixels[y1, x1, :3] * tx
    return top * (1 - ty) + bottom * ty


def sample_seams(surface, seams, fractions, inset=0.0):
    sides = ((seams.face_left, seams.corners_left, seams.opposite_left),
             (seams.face_right, seams.corners_right, seams.opposite_right))
    colors = []
    for faces, corners, opposite in sides:
        endpoints = surface.texels[faces[:, None], corners]
        edge = endpoints[:, 1] - endpoints[:, 0]
        coords = endpoints[:, :1] + edge[:, None] * fractions[None, :, None]
        if inset:
            inside = surface.texels[faces, opposite]
            height = np.abs(cross_2d(edge, inside - endpoints[:, 0])) / np.maximum(np.linalg.norm(edge, axis=1), 1e-9)
            portion = np.minimum(0.38, inset / np.maximum(height, 1e-9))
            coords += (inside[:, None] - coords) * portion[:, None, None]
        pixels = np.empty((*coords.shape[:-1], 3), dtype=np.float32)
        for page, atlas in enumerate(surface.atlases):
            on_page = surface.pages[faces] == page
            pixels[on_page] = bilinear_rgb(atlas.pixels, coords[on_page])
        colors.append(pixels)
    return colors[1] - colors[0]


def solve_chart_offsets(seams, differences):
    left, right = seams.charts[seams.face_left], seams.charts[seams.face_right]
    rows = np.arange(len(left))
    constraints = coo_matrix(
        (np.tile([1.0, -1.0], len(left)), (np.repeat(rows, 2), np.column_stack((left, right)).ravel())),
        shape=(len(left), seams.chart_count),
    ).tocsr()
    chart_areas = np.bincount(seams.charts, weights=seams.areas, minlength=seams.chart_count)
    anchor = diags(0.35 + 0.6 * np.sqrt(chart_areas / np.median(chart_areas[chart_areas > 0])))
    target = np.median(differences, axis=1)
    weights = seams.weights
    for _ in range(5):
        weighted = constraints.multiply(weights[:, None]).tocsr()
        offsets = spsolve((constraints.T @ weighted + anchor).tocsc(), weighted.T @ target)
        residual = np.linalg.norm(constraints @ offsets - target, axis=1) / np.sqrt(3)
        weights = seams.weights * np.minimum(1, 26 / np.maximum(residual, 1e-8))
    return offsets


def solve_vertex_offsets(surface, seams, chart_offsets, fractions, differences):
    vertex_charts = np.repeat(seams.charts, 3).astype(np.int64)
    node_keys = vertex_charts * len(surface.positions) + surface.faces.ravel()
    keys, inverse = np.unique(node_keys, return_inverse=True)
    corners = inverse.reshape(-1, 3).astype(np.int32)
    xyz = surface.positions[keys % len(surface.positions)]
    initial = chart_offsets[keys // len(surface.positions)]

    left = corners[seams.face_left[:, None], seams.corners_left]
    right = corners[seams.face_right[:, None], seams.corners_right]
    picked = [2, 6, 10]
    t = fractions[picked]
    coefficients = np.column_stack((1 - t, t, t - 1, -t)).astype(np.float64)
    sample_nodes = np.repeat(np.column_stack((left, right)), len(picked), axis=0)
    constraints = coo_matrix(
        (np.tile(coefficients.ravel(), len(left)),
         (np.repeat(np.arange(len(sample_nodes)), 4), sample_nodes.ravel())),
        shape=(len(sample_nodes), len(keys)),
    ).tocsr()
    target = np.stack([np.median(differences[:, i - 2:i + 3], axis=1) for i in picked], axis=1).reshape(-1, 3)

    # Penalize changes in the correction within a chart, preserving the source texture detail.
    ring = corners[:, [1, 2, 0]]
    a, b = corners.ravel(), ring.ravel()
    lengths = np.linalg.norm(xyz[a] - xyz[b], axis=1)
    smooth_weights = 1.02 * np.clip(np.median(lengths) / np.maximum(lengths, 1e-10), 0.25, 3)
    smooth = coo_matrix((np.tile(smooth_weights, 2), (np.r_[a, b], np.r_[b, a])),
                        shape=(len(keys), len(keys))).tocsr()
    anchor = 0.065
    regularizer = diags(np.asarray(smooth.sum(axis=1)).ravel() + anchor).tocsr() - smooth

    variation = differences - np.median(differences, axis=1)[:, None]
    variation = np.median(np.linalg.norm(variation, axis=-1), axis=1) / np.sqrt(3)
    base_weights = 4 * np.repeat(seams.weights * np.minimum(1, 25 / np.maximum(variation, 1e-8)), len(picked))
    weights = base_weights
    offsets = initial.copy()
    for _ in range(3):
        weighted = constraints.multiply(weights[:, None]).tocsr()
        system = (constraints.T @ weighted + regularizer).tocsr()
        rhs = weighted.T @ target + anchor * initial
        preconditioner = diags(1 / system.diagonal()).tocsr()
        for channel in range(3):
            offsets[:, channel], status = cg(system, rhs[:, channel], x0=offsets[:, channel],
                                              rtol=5e-5, maxiter=300, M=preconditioner)
            if status != 0:
                raise ValueError(f"贴图校色求解未收敛，求解器状态为 {status}。")
        residual = np.linalg.norm(constraints @ offsets - target, axis=1) / np.sqrt(3)
        weights = base_weights * np.minimum(1, 36 / np.maximum(residual, 1e-8))

    return np.clip(offsets[corners], -150, 150).astype(np.float32)


def paint_atlas(pixels, triangles, offsets, priority):
    height, width = pixels.shape[:2]
    fixed = np.rint(triangles * 256).astype(np.int32)
    labels = np.zeros((height, width), dtype=np.int32)
    # Prefer large charts when a small repaired triangle reuses an atlas region.
    for face in np.argsort(priority, kind="stable"):
        cv2.fillConvexPoly(labels, fixed[face], int(face) + 1, shift=8)

    origin = triangles[:, 0]
    side_b = triangles[:, 1] - origin
    side_c = triangles[:, 2] - origin
    area = cross_2d(side_b, side_c)
    result = pixels.copy()
    kernel = np.ones((5, 5), dtype=np.uint8)
    for top in range(0, height, 96):
        bottom = min(top + 96, height)
        halo_top = max(top - 2, 0)
        halo_bottom = min(bottom + 2, height)
        padded = cv2.dilate(labels[halo_top:halo_bottom].astype(np.float32), kernel)
        padded = padded[top - halo_top:bottom - halo_top]
        stripe = labels[top:bottom]
        # Extend the correction into two pixels of padding for bilinear sampling at chart edges.
        filled = np.where(stripe != 0, stripe, padded.astype(np.int32))
        y, x = np.nonzero(filled)
        triangle = filled[y, x] - 1
        y += top
        delta = np.column_stack((x, y)).astype(np.float32) - origin[triangle]
        b = cross_2d(delta, side_c[triangle]) / area[triangle]
        c = cross_2d(side_b[triangle], delta) / area[triangle]
        barycentric = np.maximum(0, np.column_stack((1 - b - c, b, c)))
        barycentric /= barycentric.sum(axis=1, keepdims=True)
        shift = np.einsum("ij,ijk->ik", barycentric, offsets[triangle])
        result[y, x, :3] = np.rint(np.clip(pixels[y, x, :3] + shift, 0, 255)).astype(np.uint8)
    return result


def encode_image(pixels, image_format):
    params = {"quality": 95, "subsampling": 0} if image_format == "JPEG" else {}
    with io.BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format=image_format, **params)
        return buffer.getvalue()


def seam_metrics(surface, seams):
    fractions = np.linspace(0.15, 0.85, 5, dtype=np.float32)
    differences = sample_seams(surface, seams, fractions)
    return np.percentile(np.abs(differences @ LUMA), [50, 95])


def optimize(input_path, output_path):
    if output_path.exists() or input_path.resolve() == output_path.resolve():
        raise FileExistsError(f"输出文件已存在，请使用新的输出路径：{output_path}")
    if not output_path.parent.is_dir():
        raise ValueError(f"输出目录不存在：{output_path.parent}")

    glb = Glb.read(input_path)
    surface = load_surface(glb)
    seams = find_seams(surface)
    print(f"三角面 {len(surface.faces):,}，可校色接缝 {len(seams.weights):,} 条。", flush=True)
    skipped = np.count_nonzero(~seams.valid_faces)
    if skipped:
        print(f"跳过 {skipped:,} 个三维面积或 UV 面积为零的三角面。", flush=True)

    replacements = {}
    if len(seams.weights):
        before = seam_metrics(surface, seams)
        fractions = np.linspace(0.04, 0.96, 13, dtype=np.float32)
        differences = sample_seams(surface, seams, fractions, inset=0.75)
        chart_offsets = solve_chart_offsets(seams, differences)
        offsets = solve_vertex_offsets(surface, seams, chart_offsets, fractions, differences)
        chart_sizes = np.bincount(seams.charts)
        priority = chart_sizes[seams.charts] + np.minimum(0.9, seams.areas)
        for page, atlas in enumerate(surface.atlases):
            selected = (surface.pages == page) & seams.valid_faces
            if not np.any(offsets[selected]):
                continue
            print(f"校色并编码贴图 {page + 1}/{len(surface.atlases)}。", flush=True)
            corrected = paint_atlas(atlas.pixels, surface.texels[selected], offsets[selected], priority[selected])
            encoded = encode_image(corrected, atlas.image_format)
            del corrected
            atlas.pixels = decode_image(encoded, atlas.image_format)
            replacements[atlas.view] = encoded
        after = seam_metrics(surface, seams)
        print(f"接缝亮度差（0–255）中位数 {before[0]:.2f} → {after[0]:.2f}，"
              f"第 95 百分位 {before[1]:.2f} → {after[1]:.2f}。")
    glb.save(output_path, replacements)
    print(f"已写入 {output_path}")


def main():
    parser = argparse.ArgumentParser(description="校正 GLB 底色贴图的接缝，保留原有几何和 UV。")
    parser.add_argument("input", type=Path, help="输入 GLB，单网格和内嵌 JPEG / PNG 贴图")
    parser.add_argument("-o", "--output", required=True, type=Path, help="输出 GLB 路径，必须是新文件")
    args = parser.parse_args()
    if args.input.suffix.lower() != ".glb" or args.output.suffix.lower() != ".glb":
        parser.error("输入和输出必须是 .glb 文件。")
    try:
        optimize(args.input, args.output)
    except (OSError, ValueError, KeyError, IndexError, cv2.error) as exc:
        print(f"处理失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
