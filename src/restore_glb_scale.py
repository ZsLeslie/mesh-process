"""Restore LEC GLB scale from cumulative meter readings and matching COLMAP poses.

Run with Python + numpy from this directory. Uses the local reconstruction helpers.
The output retains external texture references, so keep it beside LEC_*.jpg.
"""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from add_endpoint_from_sparse import load_colmap_images, read_glb, write_glb
from transformZ import estimate_metric_scale, read_distances


def position_view(gltf, blob, index):
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    if (accessor["componentType"] != 5126 or accessor["type"] != "VEC3"
            or "sparse" in accessor or accessor.get("normalized")
            or view.get("buffer", 0) != 0):
        raise ValueError("Expected nonsparse FLOAT VEC3 positions in buffer 0")
    return np.ndarray(
        (accessor["count"], 3), dtype="<f4", buffer=blob,
        offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
        strides=(view.get("byteStride", 12), 4),
    )


def main():
    base = Path(__file__).resolve().parent
    source = base / "LEC.glb"
    output = base / "LEC_metric.glb"
    report_path = base / "LEC_metric_scale_report.json"
    if output.exists() or report_path.exists():
        raise FileExistsError("Output already exists; move it before running again")
    _, images = load_colmap_images(base / "sparse_first_camera")
    poses = {pose["name"]: pose for pose in images}
    distances = read_distances(base / "distance.txt")
    scale, report = estimate_metric_scale(poses, distances)
    original, chunks, bin_index = read_glb(source)
    gltf = copy.deepcopy(original)
    if any(gltf.get(k) for k in ("animations", "skins", "cameras")):
        raise ValueError("This script supports static meshes only")
    if any(n.get("matrix") or n.get("rotation") or n.get("scale")
           or n.get("children") for n in gltf["nodes"]):
        raise ValueError("Expected the LEC flat scene with translation-only nodes")
    endpoint = [n for n in gltf["nodes"] if n.get("name") == "endPoint"]
    if len(endpoint) != 1 or not np.allclose(
        endpoint[0]["translation"], poses[report["last_image"]]["center"],
        rtol=0, atol=1e-8,
    ):
        raise ValueError("GLB endpoint does not match the last sparse camera")
    if np.linalg.norm(poses[report["first_image"]]["center"]) > 1e-8:
        raise ValueError("Expected the first matched camera at the origin")

    indices = set()
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            if primitive.get("targets") or primitive.get("extensions"):
                raise ValueError("Morph targets and compressed meshes unsupported")
            indices.add(primitive["attributes"]["POSITION"])
    original_blob = chunks[bin_index]["data"]
    blob = bytearray(original_blob)
    for index in sorted(indices):
        old = position_view(original, original_blob, index)
        new = position_view(gltf, blob, index)
        new[:] = old.astype(np.float64) * scale
        if not np.isfinite(new).all():
            raise ValueError("Nonfinite scaled coordinates")
        gltf["accessors"][index]["min"] = new.min(axis=0).tolist()
        gltf["accessors"][index]["max"] = new.max(axis=0).tolist()
    for node in gltf["nodes"]:
        if "translation" in node:
            node["translation"] = [float(x * scale) for x in node["translation"]]
    gltf["asset"].setdefault("extras", {})["metric_scale"] = {
        "unit": "meter", "applied_scale": scale,
        "method": "Cumulative camera-path least squares through origin",
        "source": "distance.txt and sparse_first_camera/images.bin",
    }
    write_glb(output, gltf, chunks, bin_index, bytes(blob))

    # Reload the actual output and verify coordinates and all untouched bytes.
    checked, checked_chunks, checked_bin = read_glb(output)
    assert checked == gltf, "Serialized scene changed unexpectedly"
    restored = bytearray(checked_chunks[checked_bin]["data"])
    max_rounding_error = 0.0
    for index in sorted(indices):
        old = position_view(original, original_blob, index)
        new = position_view(checked, checked_chunks[checked_bin]["data"], index)
        expected = old.astype(np.float64) * scale
        np.testing.assert_array_equal(new, expected.astype("<f4"))
        max_rounding_error = max(max_rounding_error, float(np.max(abs(new - expected))))
        position_view(checked, restored, index)[:] = old
    assert bytes(restored) == original_blob, "Non-position bytes changed"
    for before, after in zip(original["nodes"], checked["nodes"]):
        if "translation" in before:
            np.testing.assert_allclose(after["translation"], np.array(before["translation"]) * scale)
    textures = [i["uri"] for i in checked.get("images", []) if "uri" in i]
    assert all((base / uri).is_file() for uri in textures), "Missing external texture"
    scaled_poses = {name: {**pose, "tvec": pose["tvec"] * scale}
                    for name, pose in poses.items()}
    verification_scale, _ = estimate_metric_scale(scaled_poses, distances)
    assert np.isclose(verification_scale, 1.0, rtol=1e-10)
    report.update({
        "input": source.name, "output": output.name,
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "distance_semantics": "Cumulative travel distance, assumed meters as in transformZ.py",
        "method": "Fit s * cumulative camera-center chord length to reading minus first matched reading",
        "unused_images": sorted(set(distances) - set(poses)),
        "endpoint_matches_sparse": True,
        "external_textures": textures,
        "verified_non_position_binary_unchanged": True,
        "verified_scale_after_scaling": verification_scale,
        "max_vertex_float32_rounding_error_m": max_rounding_error,
        "scaled_camera_path_length_m": scale * report["model_path_length"],
        "limitations": [
            "Uniform scale estimate; does not correct local reconstruction drift.",
            "Camera-center chords approximate travel; pose noise and sparse sampling affect scale.",
            "Fit RMSE describes cumulative trajectory residuals, not mesh measurement accuracy.",
        ],
    })
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
