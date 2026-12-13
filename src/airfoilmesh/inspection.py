"""Reusable mesh measurements and JSON/text reports."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .quality import (
    aspect_ratios,
    dihedral_angles,
    measure_2d,
    measure_3d,
    read_su2,
    signed_areas,
    tet_volumes,
)
from .su2_file import NODES_OF_TYPE, parse_su2_mesh, scan_mesh


class MeshFormatError(ValueError):
    """An SU2 file has unreadable or inconsistent mesh connectivity."""


def _stats(values, ids=None):
    data = np.asarray(values, dtype=float).ravel()
    if not len(data):
        return None
    if not np.isfinite(data).all():
        raise MeshFormatError("non-finite mesh measurement")
    return {
        "min": float(data.min()),
        "max": float(data.max()),
        "p01": float(np.percentile(data, 1)),
        "median": float(np.median(data)),
        "p99": float(np.percentile(data, 99)),
        "min_element_id": int(
            ids[int(data.argmin())] if ids is not None else data.argmin()
        ),
        "max_element_id": int(
            ids[int(data.argmax())] if ids is not None else data.argmax()
        ),
    }


def inspect_mesh(
    path,
    *,
    wall_markers=("AIRFOIL",),
    symmetry_marker="SYMMETRY",
    farfield_marker="FARFIELD",
):
    """Measure a 2D or 3D SU2 mesh, flagging invalid geometry without thresholds."""
    path = str(path)
    try:
        ndim, npoin, _markers, cells = scan_mesh(path, want_elements=True)
        points, full_cells, _ = parse_su2_mesh(path)
    except (OSError, ValueError, IndexError, KeyError, StopIteration) as exc:
        raise MeshFormatError(f"{path}: unreadable mesh: {exc}") from exc
    if ndim not in (2, 3) or npoin < 1 or len(points) != npoin or not cells:
        raise MeshFormatError(f"{path}: inconsistent dimensions, points or elements")
    for kind, nodes in cells:
        if (
            kind not in NODES_OF_TYPE
            or len(nodes) != NODES_OF_TYPE[kind]
            or any(n not in points for n in nodes)
        ):
            raise MeshFormatError(f"{path}: invalid element type or point reference")
    coords = np.array([points[i] for i in sorted(points)], dtype=float)
    if coords.shape != (npoin, ndim) or not np.isfinite(coords).all():
        raise MeshFormatError(f"{path}: non-finite or inconsistent coordinates")
    if isinstance(wall_markers, str):
        wall_markers = (wall_markers,)
    repeated = [
        i
        for i, (kind, nodes) in enumerate(cells)
        if len(set(nodes)) < NODES_OF_TYPE[kind]
    ]
    try:
        if ndim == 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                measured = measure_2d(path, list(wall_markers))
            signed = signed_areas(
                coords, [(e[0], e[1 : 1 + NODES_OF_TYPE[e[0]]]) for e in full_cells]
            )
            ids = [
                int(e[1 + NODES_OF_TYPE[e[0]]])
                if len(e) > 1 + NODES_OF_TYPE[e[0]]
                else i
                for i, e in enumerate(full_cells)
            ]
            measured["signed_area"] = _stats(signed, ids)
            if "_skews" in measured:
                measured["skewness_stats"] = _stats(measured["_skews"], ids)
            measured["inverted_elements"] = [
                ids[i] for i, v in enumerate(signed) if v < 0
            ]
            measured["degenerate_elements"] = sorted(
                {ids[i] for i, v in enumerate(signed) if v == 0}
                | {ids[i] for i in repeated}
            )
            measured["invalid_geometry"] = bool(
                measured["inverted_elements"] or measured["degenerate_elements"]
            )
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                measured = measure_3d(
                    path, list(wall_markers), symmetry_marker, farfield_marker
                )
            xyz, volume, _ = read_su2(path)
            tets = volume.get(10, np.empty((0, 4), dtype=int))
            vols = tet_volumes(xyz, tets) if len(tets) else np.array([])
            tet_ids = [
                int(e[5]) if len(e) > 5 else i
                for i, e in enumerate(full_cells)
                if e[0] == 10
            ]
            measured["signed_tet_volume"] = _stats(vols, tet_ids)
            if len(tets):
                with np.errstate(divide="ignore", invalid="ignore"):
                    dihedral = dihedral_angles(xyz, tets)
                    aspect = aspect_ratios(xyz, tets)
                angles = dihedral.ravel()
                angle_ids = np.repeat(tet_ids, 6)
                measured["tet_dihedral_deg"] = _stats(
                    angles[np.isfinite(angles)], angle_ids[np.isfinite(angles)]
                )
                measured["tet_aspect_ratio"] = _stats(
                    aspect[np.isfinite(aspect)],
                    np.asarray(tet_ids)[np.isfinite(aspect)],
                )
            measured["inverted_elements"] = np.flatnonzero(vols < 0).tolist()
            measured["degenerate_elements"] = sorted(
                set(np.flatnonzero(vols == 0).tolist()) | set(repeated)
            )
            measured["invalid_geometry"] = bool(
                measured["inverted_elements"]
                or measured["degenerate_elements"]
                or measured.get("n_nonpositive", 0)
            )
    except (ValueError, IndexError, KeyError, ZeroDivisionError) as exc:
        raise MeshFormatError(f"{path}: measurements failed: {exc}") from exc
    measured.pop("_skews", None)
    measured = _json_finite(measured)
    measured["units"] = {
        "coordinates": "input mesh units",
        "areas": "input mesh units squared",
        "volumes": "input mesh units cubed",
        "angles": "degrees",
    }
    return measured


def _json_finite(value):
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_report(measured, output):
    """Write machine and human readable reports beside a mesh or chosen prefix."""
    prefix = Path(output)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(str(prefix) + ".json")
    text_path = Path(str(prefix) + ".txt")
    json_path.write_text(
        json.dumps(measured, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    lines = [
        f"Mesh: {measured['mesh_path']}",
        f"Dimensions: {measured.get('n_nodes', '?')} nodes",
        f"Invalid geometry: {measured['invalid_geometry']}",
    ]
    lines.extend(
        f"{key}: {value}"
        for key, value in measured.items()
        if key not in ("mesh_path", "units", "invalid_geometry")
    )
    text_path.write_text("\n".join(lines) + "\n")
    return json_path, text_path
