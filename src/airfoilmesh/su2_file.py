"""SU2 mesh intake and conversion for independent preparation."""

from collections import Counter

import numpy as np

NODES_OF_TYPE = {3: 2, 5: 3, 9: 4, 10: 4, 12: 8, 13: 6, 14: 5}
_VTK_NODES = NODES_OF_TYPE


def read_mesh_header(mesh_path):
    """Dimensionality, sizes and marker inventory via header-only streaming (no full parse)."""
    header = {"ndim": None, "npoin": None, "nelem": None, "markers": {}}
    with open(mesh_path) as fh:

        def skip(n):
            for _ in range(n):
                next(fh, None)

        for line in fh:
            line = line.strip()
            if line.startswith("NDIME="):
                header["ndim"] = int(line.split("=")[1])
            elif line.startswith("NPOIN="):
                # NPOIN can carry trailing tokens in some writers; take the first.
                header["npoin"] = int(line.split("=")[1].split()[0])
                skip(header["npoin"])
            elif line.startswith("NELEM="):
                header["nelem"] = int(line.split("=")[1].split()[0])
                skip(header["nelem"])
            elif line.startswith("MARKER_TAG="):
                # Names are transcribed EXACTLY -- ONERA M6 ships a marker
                # spelled YNORMAL_FACE while its siblings are plural, and the
                tag = line.split("=", 1)[1].strip()
                nxt = next(fh, "")
                n = int(nxt.split("=")[1]) if "MARKER_ELEMS" in nxt else 0
                header["markers"][tag] = n
                skip(n)
            elif line.startswith("FFD_NBOX="):
                break  # the FFD tail: nothing past here is mesh
    return header


def scan_mesh(path, want_elements=False):
    """Header and sections of a ``.su2`` mesh: ``(ndim, npoin, markers, elements)``.

    ``markers`` is ``{name: node ids}``. ``elements`` is ``[(type, nodes)]`` when
    ``want_elements``, else ``[]``. Raises ``ValueError`` for a multizone mesh or one
    without an ``NPOIN`` block.
    """
    ndim = npoin = None
    markers, elements = {}, []
    with open(path) as stream:
        line = stream.readline()
        while line:
            key, _, rest = line.partition("=")
            key = key.strip()
            if key in ("NZONE", "IZONE"):
                raise ValueError(f"{path}: multizone mesh (NZONE) is not supported")
            if key == "NDIME":
                ndim = int(rest.split()[0])
            elif key == "NELEM":
                for _ in range(int(rest.split()[0])):
                    tokens = stream.readline().split()
                    if want_elements:
                        kind = int(tokens[0])
                        elements.append(
                            (
                                kind,
                                [int(t) for t in tokens[1 : 1 + NODES_OF_TYPE[kind]]],
                            )
                        )
            elif key == "NPOIN":
                npoin = int(rest.split()[0])
                for _ in range(npoin):
                    stream.readline()
            elif key == "MARKER_TAG":
                name = rest.strip()
                count_key, _, count = stream.readline().partition("=")
                if count_key.strip() != "MARKER_ELEMS":
                    raise ValueError(f"{path}: MARKER_TAG {name} lacks MARKER_ELEMS")
                nodes = []
                for _ in range(int(count.split()[0])):
                    tokens = stream.readline().split()
                    nodes.extend(
                        int(t) for t in tokens[1 : 1 + NODES_OF_TYPE[int(tokens[0])]]
                    )
                markers[name] = nodes
            line = stream.readline()
    if npoin is None or ndim is None:
        raise ValueError(f"{path}: no NDIME or NPOIN block")
    return ndim, npoin, markers, elements


def read_point_rows(path, ndim, npoin):
    """The ``(npoin, ndim)`` coordinates of a ``.su2`` mesh's NPOIN block."""
    with open(path) as stream:
        for line in stream:
            if line.partition("=")[0].strip() == "NPOIN":
                return np.array(
                    [
                        [float(t) for t in stream.readline().split()[:ndim]]
                        for _ in range(npoin)
                    ]
                )
    raise ValueError(f"{path}: no NPOIN block")


def read_points(fh, npoin, ndim):
    """``(n, 3)`` coordinates of the next ``npoin`` rows of ``fh``, keyed by point ID.

    Each row's last token, the point ID, is its index (AP-33); a 2D row may
    carry a zero z column before it, and a row without an ID takes its row
    index. IDs a non-contiguous mesh skips stay NaN, and 2D rows get
    z = 0.
    """
    ids = np.empty(npoin, dtype=int)
    xyz = np.zeros((npoin, 3))
    for row in range(npoin):
        parts = next(fh).split()
        xyz[row, :ndim] = [float(v) for v in parts[:ndim]]
        ids[row] = int(parts[-1]) if len(parts) > ndim else row
    points = np.full((int(ids.max()) + 1 if npoin else 0, 3), np.nan)
    points[ids] = xyz
    return points


def read_wall_surface(mesh_path, wall_markers):
    """``(points (n,3), faces list[tuple[int]])`` for the named markers. Streamed, skips volume elements.

    Faces are 2D lines (VTK 3), triangles (5) or quadrilaterals (9).
    """
    wanted = set(wall_markers)
    ndim = 3
    points = None
    faces = []
    found = set()
    with open(mesh_path) as fh:

        def skip(n):
            for _ in range(n):
                next(fh, None)

        for line in fh:
            line = line.strip()
            if line.startswith("NDIME="):
                ndim = int(line.split("=")[1])
            elif line.startswith("NPOIN="):
                points = read_points(fh, int(line.split("=")[1].split()[0]), ndim)
            elif line.startswith("NELEM="):
                skip(int(line.split("=")[1].split()[0]))
            elif line.startswith("MARKER_TAG="):
                tag = line.split("=", 1)[1].strip()
                nxt = next(fh, "")
                n = int(nxt.split("=")[1]) if "MARKER_ELEMS" in nxt else 0
                if tag in wanted:
                    found.add(tag)
                    for _ in range(n):
                        parts = next(fh).split()
                        # col 0 is the VTK element type (5 tri, 9 quad); the
                        # node ids follow.  Trailing element-id columns exist in
                        etype = int(parts[0])
                        nn = {3: 2, 5: 3, 9: 4}.get(etype)
                        if nn is None:
                            raise ValueError(
                                f"{tag}: unsupported surface element type {etype}"
                            )
                        faces.append(tuple(int(p) for p in parts[1 : 1 + nn]))
                else:
                    skip(n)
            elif line.startswith("FFD_NBOX="):
                break
    missing = wanted - found
    if missing:
        raise KeyError(f"markers not in {mesh_path}: {sorted(missing)}")
    return points, faces


def triangulate_faces(points, faces):
    """``[p0, p1, p2]`` corner arrays for pyGeo ``surfFormat='point-point'``. Must be list, not tuple (DVCon constraint)."""
    p0, p1, p2 = [], [], []
    for face in faces:
        for t in range(1, len(face) - 1):
            p0.append(points[face[0]])
            p1.append(points[face[t]])
            p2.append(points[face[t + 1]])
    return [np.array(p0), np.array(p1), np.array(p2)]


def parse_su2_mesh(mesh_path):
    """Parse an SU2 mesh file. Returns (points, elements, markers).

    ``points`` is ``{gid: (x, y)}`` for 2D or ``{gid: (x, y, z)}`` for 3D.
    ``elements`` is ``[(vtk_type, node0, node1, ..., eid), ...]``.
    ``markers``  is ``{tag: [(vtk_type, node0, ..., eid), ...]}``.
    """
    with open(mesh_path) as f:
        lines = f.readlines()

    ndim = 2
    points = {}
    elements = []
    markers = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("NDIME="):
            ndim = int(line.split("=")[1])
            i += 1
        elif line.startswith("NPOIN="):
            npoin = int(line.split("=")[1].split()[0])
            for j in range(npoin):
                parts = lines[i + 1 + j].split()
                gid = int(parts[-1])
                if ndim == 3:
                    points[gid] = (float(parts[0]), float(parts[1]), float(parts[2]))
                else:
                    points[gid] = (float(parts[0]), float(parts[1]))
            i += 1 + npoin
        elif line.startswith("NELEM="):
            nelem = int(line.split("=")[1].split()[0])
            for j in range(nelem):
                parts = lines[i + 1 + j].split()
                elements.append(tuple(int(p) for p in parts))
            i += 1 + nelem
        elif line.startswith("MARKER_TAG="):
            tag = line.split("=")[1].strip()
            nme = int(lines[i + 1].split("=")[1])
            elems = []
            for j in range(nme):
                parts = lines[i + 2 + j].split()
                elems.append(tuple(int(p) for p in parts))
            markers[tag] = elems
            i += 2 + nme
        else:
            i += 1
    return points, elements, markers


def list_marker_names(marker_name):
    """``marker_name`` (one ``str`` or a sequence of names) as a list of names."""
    return [marker_name] if isinstance(marker_name, str) else list(marker_name)


def collect_line_elements(markers, marker_name):
    """Line elements of one marker or of several joined (``str`` or sequence)."""
    names = list_marker_names(marker_name)
    missing = [n for n in names if n not in markers]
    if missing:
        raise KeyError(f"marker(s) {missing} not in mesh; it has {sorted(markers)}")
    return [e for n in names for e in markers[n]]


def get_loop_order(mesh_path, marker_name):
    """Derive the airfoil loop traversal order. Returns (gid_sorted, loop_perm).

    ``marker_name`` is one marker or a sequence of markers that together form
    one closed loop (for example an upper and a lower surface); no marker is
    assumed (AP-23).
    """
    points, _, markers = parse_su2_mesh(mesh_path)
    elems = collect_line_elements(markers, marker_name)

    # build adjacency (line elements: type=3, node_a, node_b)
    nodes = set()
    adj = {}
    for e in elems:
        a, b = e[1], e[2]
        nodes.add(a)
        nodes.add(b)
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    gid_sorted = sorted(nodes)
    gid_to_pos = {g: i for i, g in enumerate(gid_sorted)}

    # walk the loop starting from the TE node (highest x)
    coords = {g: points[g] for g in nodes}
    start = max(nodes, key=lambda g: coords[g][0])
    visited = [start]
    prev = None
    current = start
    for _ in range(len(nodes)):
        nbrs = [n for n in adj[current] if n != prev]
        if not nbrs or nbrs[0] == start:
            break
        nxt = nbrs[0]
        visited.append(nxt)
        prev = current
        current = nxt

    # choose the direction that goes to upper surface first (positive y)
    if len(visited) > 1 and coords[visited[1]][1] < 0:
        nbrs0 = [n for n in adj[start] if n != visited[1]]
        if nbrs0:
            visited = [start]
            prev = None
            current = start
            nxt = nbrs0[0]
            visited.append(nxt)
            prev = current
            current = nxt
            for _ in range(len(nodes) - 2):
                nbrs = [n for n in adj[current] if n != prev]
                if not nbrs or nbrs[0] == start:
                    break
                nxt = nbrs[0]
                visited.append(nxt)
                prev = current
                current = nxt

    loop_perm = [gid_to_pos[g] for g in visited]
    return gid_sorted, loop_perm


def extract_baseline_surface(mesh_path, marker_name):
    """Extract baseline surface coordinates in gid-sorted order (x_aero layout).

    ``marker_name`` is one marker or a sequence of markers; none is assumed.
    """
    points, _, markers = parse_su2_mesh(mesh_path)
    nodes = set()
    for e in collect_line_elements(markers, marker_name):
        nodes.add(e[1])
        nodes.add(e[2])
    gid_sorted = sorted(nodes)
    return np.array([points[g] for g in gid_sorted])


def _vtk_cells(elements, index, what):
    """``(cells, cell_types)`` with node ids mapped through ``index``; an element type
    outside ``_VTK_NODES`` raises.
    """
    cells, cell_types = [], []
    for e in elements:
        nn = _VTK_NODES.get(e[0])
        if nn is None:
            raise ValueError(f"{what}: unsupported element type {e[0]}")
        cells.append(np.array([index[g] for g in e[1 : 1 + nn]], dtype=int))
        cell_types.append(e[0])
    return cells, np.array(cell_types, dtype=int)


def su2_mesh_to_vtu(
    su2_path, vtu_path, boundary_path=None, markers=None, merged_path=None
):
    """Convert an SU2 mesh to a mesh-only VTU (no flow field) for ParaView.

    Point ids are mapped to contiguous VTU indices in id order. With
    ``boundary_path`` a second VTU holds the marker elements of ``markers`` (every
    marker when ``None``) on the same point array. Each boundary cell carries an
    integer ``marker`` cell array, the marker's position in the header, and the
    legend is written as FieldData: one Int32 array per marker tag, named by the
    tag and holding that position. With ``merged_path`` one VTU holds the volume
    cells and the boundary cells of ``markers`` on the same point array, with the
    Int32 cell arrays ``marker`` (-1 for a volume cell) and ``kind`` (0 volume,
    1 boundary) and the same FieldData legend; ``vtu_path`` may then be ``None``.

    Returns ``{'ndim', 'n_points', 'cells': {vtk_type: n}, 'markers': [{'tag', 'index',
    'n_elements', 'written'}]}``.
    """
    from .vtu import write_unstructured

    points, elements, mesh_markers = parse_su2_mesh(su2_path)
    ids = sorted(points)
    index = {g: i for i, g in enumerate(ids)}
    pts = np.array([points[g] for g in ids])

    cells, cell_types = _vtk_cells(elements, index, su2_path)
    if vtu_path:
        write_unstructured(vtu_path, pts, cells, cell_types)

    tags = list(mesh_markers)  # header order
    wanted = tags if markers is None else list(markers)
    unknown = [t for t in wanted if t not in mesh_markers]
    if unknown:
        raise KeyError(f"markers {unknown} not in {su2_path}; it has {tags}")
    legend = {tag: np.array([i], dtype=np.int32) for i, tag in enumerate(tags)}
    if boundary_path or merged_path:
        b_cells, b_types, b_marker = [], [], []
        for tag in wanted:
            c, t = _vtk_cells(mesh_markers[tag], index, f"{su2_path} marker {tag}")
            b_cells += c
            b_types.append(t)
            b_marker += [tags.index(tag)] * len(c)
        b_types = np.concatenate(b_types) if b_types else np.zeros(0, dtype=int)
        if boundary_path:
            write_unstructured(
                boundary_path,
                pts,
                b_cells,
                b_types,
                cell_data={"marker": np.array(b_marker, dtype=np.int32)},
                field_data=legend,
            )
        if merged_path:
            n_vol, n_bnd = len(cells), len(b_cells)
            write_unstructured(
                merged_path,
                pts,
                cells + b_cells,
                np.concatenate([cell_types, b_types]),
                cell_data={
                    "marker": np.array([-1] * n_vol + b_marker, dtype=np.int32),
                    "kind": np.array([0] * n_vol + [1] * n_bnd, dtype=np.int32),
                },
                field_data=legend,
            )
    return {
        "ndim": len(next(iter(points.values()))),
        "n_points": len(ids),
        "cells": dict(sorted(Counter(cell_types.tolist()).items())),
        "markers": [
            {
                "tag": t,
                "index": i,
                "n_elements": len(mesh_markers[t]),
                "written": bool(boundary_path or merged_path) and t in wanted,
            }
            for i, t in enumerate(tags)
        ],
    }
