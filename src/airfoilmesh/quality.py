"""Mesh measurements without admission thresholds."""

import itertools

import numpy as np

from .su2_file import NODES_OF_TYPE, list_marker_names, parse_su2_mesh

TRI = 5
QUAD = 9
TET = 10
PRISM = 13


def _wall_nodes_and_edges(markers, wall_marker):
    """Nodes (shared nodes once) and edges of one wall marker or of several joined."""
    edges = [
        (e[1], e[2])
        for name in list_marker_names(wall_marker)
        for e in markers.get(name, ())
    ]
    nodes = {n for e in edges for n in e}
    return nodes, edges


def count_orientations(coords, elements):
    """``(n_positive, n_negative, n_zero)``: cells by sign of their signed area.

    A consistently oriented 2D mesh has every cell in one of the first two
    counts. A triangle or quad is measured by the shoelace sum of its corners.
    """
    areas = []
    for etype, width in ((TRI, 3), (QUAD, 4)):
        cells = [e[1 : 1 + width] for e in elements if e[0] == etype]
        if not cells:
            continue
        xy = coords[np.asarray(cells)]
        areas.append(
            0.5
            * (
                xy[:, :, 0] * np.roll(xy[:, :, 1], -1, axis=1)
                - xy[:, :, 1] * np.roll(xy[:, :, 0], -1, axis=1)
            ).sum(axis=1)
        )
    if not areas:
        return 0, 0, 0
    area = np.concatenate(areas)
    return int((area > 0.0).sum()), int((area < 0.0).sum()), int((area == 0.0).sum())


def signed_areas(coords, elements):
    """Signed area of each triangle or quad (2D), 0 for other types."""
    areas = np.zeros(len(elements))
    for k, (kind, nodes) in enumerate(elements):
        if kind in (5, 9):
            x, y = coords[nodes, 0], coords[nodes, 1]
            areas[k] = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return areas


def _edge_to_quads(elements):
    """``frozenset(edge) -> [quad, ...]``, for walking outward from the wall."""
    index = {}
    for e in elements:
        if e[0] != QUAD:
            continue
        nodes = e[1:5]
        for i in range(4):
            key = frozenset((nodes[i], nodes[(i + 1) % 4]))
            index.setdefault(key, []).append(nodes)
    return index


def _walk_column(edge, edge_quads, max_layers=500):
    """Layer heights for one wall segment, from the wall outward."""
    heights = []
    current = edge
    seen = set()
    for _ in range(max_layers):
        key = frozenset(current)
        candidates = [
            q for q in edge_quads.get(key, ()) if tuple(sorted(q)) not in seen
        ]
        if not candidates:
            break
        quad = candidates[0]
        seen.add(tuple(sorted(quad)))
        # The opposite edge of a quad (n0,n1,n2,n3) across edge (n0,n1) is
        # (n2,n3); find where `current` sits in the cyclic order first.
        try:
            i = next(
                k for k in range(4) if {quad[k], quad[(k + 1) % 4]} == set(current)
            )
        except StopIteration:  # pragma: no cover
            break
        outer = (quad[(k := (i + 2) % 4)], quad[(k + 1) % 4])
        heights.append((current, outer))
        current = outer
    return heights


def _midpoint_distances(columns, coords):
    """(n_columns, ) depths and a ragged list of per-layer heights."""
    per_column = []
    for pairs in columns:
        hs = []
        for inner, outer in pairs:
            a = 0.5 * (coords[inner[0]] + coords[inner[1]])
            b = 0.5 * (coords[outer[0]] + coords[outer[1]])
            hs.append(float(np.linalg.norm(b - a)))
        per_column.append(hs)
    return per_column


def _equiangle_skew(poly):
    """Equiangle skewness in [0, 1]: 0 is a perfect element, 1 is degenerate."""
    n = len(poly)
    ideal = 60.0 if n == 3 else 90.0
    angles = []
    for i in range(n):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % n]
        v1, v2 = a - b, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 == 0.0 or n2 == 0.0:
            return 1.0
        cos = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        angles.append(np.degrees(np.arccos(cos)))
    hi, lo = max(angles), min(angles)
    return float(max((hi - ideal) / (180.0 - ideal), (ideal - lo) / ideal))


def corner_jacobians(coords, elements):
    """``(min raw corner cross product, min corner sine)`` over every cell, orientation-consistent.

    The cross product of the two edges meeting at a corner, signed by the mesh's
    orientation (the sign of the majority of the cell areas); a folded or inverted
    corner is not positive even when the cell's shoelace area is.
    """
    n_pos, n_neg, _ = count_orientations(coords, elements)
    sign = 1.0 if n_pos >= n_neg else -1.0
    lo, lo_sine = np.inf, np.inf
    for etype, width in ((TRI, 3), (QUAD, 4)):
        cells = [e[1 : 1 + width] for e in elements if e[0] == etype]
        if not cells:
            continue
        xy = coords[np.asarray(cells)]
        nxt, prv = np.roll(xy, -1, axis=1) - xy, xy - np.roll(xy, 1, axis=1)
        cross = sign * (prv[:, :, 0] * nxt[:, :, 1] - prv[:, :, 1] * nxt[:, :, 0])
        norms = np.hypot(prv[:, :, 0], prv[:, :, 1]) * np.hypot(
            nxt[:, :, 0], nxt[:, :, 1]
        )
        lo = min(lo, float(cross.min()))
        with np.errstate(divide="ignore", invalid="ignore"):
            lo_sine = min(lo_sine, float(np.nanmin(cross / norms)))
    return lo, lo_sine


def _wall_normal_deviation(coords, elements, wall_edges):
    """Deviation (degrees) from the wall normal of each first off-wall grid line, at every wall node.

    A wall node's tangent is the chord between its two wall neighbours; a grid line runs from
    the node to each non-wall node of a cell that has the node as a corner. The deviation is
    ``90 deg`` minus the angle between line and tangent (0 for a wall-normal line).
    """
    nbr = {}
    for a, b in wall_edges:
        nbr.setdefault(a, set()).add(b)
        nbr.setdefault(b, set()).add(a)
    off = {n: set() for n in nbr}
    for e in elements:
        nodes = e[1:4] if e[0] == TRI else e[1:5] if e[0] == QUAD else ()
        for i, a in enumerate(nodes):
            if a in off:
                off[a].update(
                    b
                    for b in (nodes[i - 1], nodes[(i + 1) % len(nodes)])
                    if b not in nbr
                )
    dev = []
    for n, nb in nbr.items():
        if len(nb) != 2 or not off[n]:
            continue
        a, b = sorted(nb)
        t = coords[b] - coords[a]
        t = t / np.linalg.norm(t)
        for o in off[n]:
            r = coords[o] - coords[n]
            r = r / np.linalg.norm(r)
            dev.append(90.0 - np.degrees(np.arccos(min(1.0, abs(float(np.dot(t, r)))))))
    return np.asarray(dev)


def dual_orthogonality(coords, elements):
    """``(orthogonality_deg, midpoints, edges)`` of every edge of a 2D mesh, in SU2's sense.

    The dual face of an edge joins the centroids of its two cells (for a boundary edge, the edge
    midpoint to the one centroid). The value is the angle between the edge and that face:
    90 degrees is perfect, and small values are what SU2's dual control volumes dislike.
    ``edges`` holds the two node indices of each edge.
    """
    tails, heads, cents = [], [], []
    for etype, width in ((TRI, 3), (QUAD, 4)):
        cells = np.asarray(
            [e[1 : 1 + width] for e in elements if e[0] == etype], dtype=np.int64
        )
        if not len(cells):
            continue
        tails.append(cells.ravel())
        heads.append(np.roll(cells, -1, axis=1).ravel())
        cents.append(np.repeat(coords[cells].mean(axis=1), width, axis=0))
    a, b, c = np.concatenate(tails), np.concatenate(heads), np.concatenate(cents)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * (int(hi.max()) + 1) + hi
    order = np.argsort(key, kind="stable")
    ks = key[order]
    first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    count = np.diff(np.r_[first, len(ks)])
    i0 = order[first]
    i1 = order[np.minimum(first + 1, len(ks) - 1)]
    mid = 0.5 * (coords[lo[i0]] + coords[hi[i0]])
    face = np.where((count >= 2)[:, None], c[i1] - c[i0], c[i0] - mid)
    edge = coords[hi[i0]] - coords[lo[i0]]
    cos = np.abs(np.einsum("ij,ij->i", edge, face)) / (
        np.hypot(*edge.T) * np.hypot(*face.T) + 1e-300
    )
    return (
        np.degrees(np.arccos(np.minimum(1.0, cos))),
        mid,
        np.column_stack([lo[i0], hi[i0]]),
    )


def _conformity(coords, elements, markers, chord):
    """``(n_over, n_open, n_marked_interior, n_coincident)`` of the 2D cells.

    ``n_over``: edges with more than two cells. ``n_open``: one-cell edges on no
    marker. ``n_marked_interior``: marker edges not on exactly one cell. Coincident
    nodes are distinct IDs closer than ``1e-12 * chord`` (a wake cut written as a
    duplicate node line).
    """
    from scipy.spatial import KDTree

    count = {}
    for e in elements:
        nodes = e[1:4] if e[0] == TRI else e[1:5] if e[0] == QUAD else ()
        for i in range(len(nodes)):
            key = frozenset((nodes[i], nodes[(i + 1) % len(nodes)]))
            count[key] = count.get(key, 0) + 1
    marked = {frozenset((m[1], m[2])) for edges in markers.values() for m in edges}
    n_over = sum(1 for c in count.values() if c > 2)
    n_open = sum(1 for k, c in count.items() if c == 1 and k not in marked)
    n_marked_interior = sum(1 for k in marked if count.get(k, 0) != 1)
    n_dup = len(KDTree(coords).query_pairs(1e-12 * chord))
    return n_over, n_open, n_marked_interior, n_dup


def measure_2d(mesh_path, wall_marker="AIRFOIL"):
    """Measure 2D geometry, quality and boundary-layer columns for reporting."""
    points, elements, markers = parse_su2_mesh(mesh_path)
    n = len(points)
    coords = np.array([points[i] for i in range(n)])

    wall_nodes, wall_edges = _wall_nodes_and_edges(markers, wall_marker)
    n_positive, n_negative, n_zero_area = count_orientations(coords, elements)
    n_tri = sum(1 for e in elements if e[0] == TRI)
    n_quad = sum(1 for e in elements if e[0] == QUAD)

    out = {
        "mesh_path": mesh_path,
        "n_nodes": n,
        "n_tri": n_tri,
        "n_quad": n_quad,
        "n_elements": n_tri + n_quad,
        "markers": sorted(markers),
        "n_wall_nodes": len(wall_nodes),
        "n_wall_elements": len(wall_edges),
        "n_cells_positive_area": n_positive,
        "n_cells_negative_area": n_negative,
        "n_cells_zero_area": n_zero_area,
    }
    empty = [name for name in list_marker_names(wall_marker) if not markers.get(name)]
    if empty:
        out["error"] = (
            f"marker {empty[0]!r} is missing or empty"
            if len(empty) == 1
            else f"markers {empty!r} are missing or empty"
        )
        return out

    dev = _wall_normal_deviation(coords, elements, wall_edges)
    if dev.size:
        out.update(
            {
                "wall_normal_dev_median_deg": float(np.median(dev)),
                "wall_normal_dev_p90_deg": float(np.percentile(dev, 90)),
                "wall_normal_dev_max_deg": float(dev.max()),
            }
        )
    orth, orth_mid, _ = dual_orthogonality(coords, elements)
    worst = int(np.argmin(orth))
    out.update(
        {
            "dual_orth_min_deg": float(orth[worst]),
            "dual_orth_min_at": [float(orth_mid[worst, 0]), float(orth_mid[worst, 1])],
            "dual_orth_p01_deg": float(np.percentile(orth, 0.1)),
            "dual_orth_p1_deg": float(np.percentile(orth, 1)),
            "dual_orth_median_deg": float(np.median(orth)),
        }
    )
    jac, jac_sine = corner_jacobians(coords, elements)
    chord = float(np.ptp(coords[sorted(wall_nodes), 0])) if wall_nodes else 1.0
    n_over, n_open, n_marked_interior, n_dup = _conformity(
        coords, elements, markers, chord
    )
    out.update(
        {
            "min_corner_jacobian": jac,
            "min_corner_sine": jac_sine,
            "n_edges_over_two_cells": n_over,
            "n_unmarked_boundary_edges": n_open,
            "n_marked_interior_edges": n_marked_interior,
            "n_coincident_nodes": n_dup,
        }
    )
    edge_quads = _edge_to_quads(elements)
    columns = [_walk_column(e, edge_quads, 500) for e in wall_edges]
    per_column = _midpoint_distances(columns, coords)

    depths = np.array([len(hs) for hs in per_column])
    first = np.array([hs[0] for hs in per_column if hs])

    out.update(
        {
            # Per-column, so a BL that collapsed over part of the surface is visible.
            # min is the number that matters: one bare wall segment is enough to
            "bl_layers_min": int(depths.min()),
            "bl_layers_max": int(depths.max()),
            "bl_layers_median": int(np.median(depths)),
            "n_columns_short_of_max": int((depths < depths.max()).sum()),
        }
    )
    if first.size:
        out.update(
            {
                "first_cell_height_min": float(first.min()),
                "first_cell_height_max": float(first.max()),
                "first_cell_height_median": float(np.median(first)),
            }
        )

    # Growth ratio, measured: median over every consecutive layer pair in every
    # column.  The configured value is what gmsh was asked for; this is what the
    ratios = [b / a for hs in per_column for a, b in itertools.pairwise(hs) if a > 0.0]
    if ratios:
        out["growth_ratio_median"] = float(np.median(ratios))
        out["growth_ratio_max"] = float(np.max(ratios))
    if per_column:
        physical_depths = np.array([sum(hs) for hs in per_column], dtype=float)
        out["bl_thickness_min"] = float(physical_depths.min())
        out["bl_thickness_median"] = float(np.median(physical_depths))
        out["bl_thickness_max"] = float(physical_depths.max())

    # Skewness and degeneracy over every element.  A negative/zero area is not a
    # quality complaint, it is an invalid mesh.
    skews, areas, quad_skews, ratios_ar = [], [], [], []
    for e in elements:
        poly = coords[list(e[1:4])] if e[0] == TRI else coords[list(e[1:5])]
        areas.append(
            0.5
            * abs(
                np.dot(poly[:, 0], np.roll(poly[:, 1], -1))
                - np.dot(poly[:, 1], np.roll(poly[:, 0], -1))
            )
        )
        s = _equiangle_skew(poly)
        skews.append(s)
        if e[0] == QUAD:
            quad_skews.append(s)
        # Edge-length aspect ratio.  Measured because it is what stalls a solve:
        # the local time step is set by an element's SMALLEST dimension, so a
        edges = [
            np.linalg.norm(poly[(k + 1) % len(poly)] - poly[k])
            for k in range(len(poly))
        ]
        lo = min(edges)
        if lo > 0.0:
            ratios_ar.append(max(edges) / lo)
    skews = np.asarray(skews)
    areas = np.asarray(areas)
    aspect = np.asarray(ratios_ar) if ratios_ar else np.zeros(1)
    worst = int(np.argmax(skews))
    e = elements[worst]
    centroid = coords[list(e[1:4] if e[0] == TRI else e[1:5])].mean(axis=0)

    out.update(
        {
            "max_skewness": float(skews.max()),
            "max_skewness_quads": float(max(quad_skews)) if quad_skews else 0.0,
            "max_skewness_at": [float(centroid[0]), float(centroid[1])],
            "skew_p99": float(np.percentile(skews, 99)),
            "skew_p999": float(np.percentile(skews, 99.9)),
            "aspect_ratio_median": float(np.median(aspect)),
            "aspect_ratio_p99": float(np.percentile(aspect, 99)),
            "aspect_ratio_max": float(aspect.max()),
            "min_area": float(areas.min()),
            "degenerate_cells": int((areas <= 1e-20).sum()),
            "_skews": skews,  # for check(); dropped before JSON
        }
    )
    return out


def json_safe(measured):
    """The measurement without the raw per-element array, for a results file."""
    return {k: v for k, v in measured.items() if not k.startswith("_")}


def read_su2(path):
    """``(coords (N,3), volume {vtk: (M,k) int}, markers {name: {vtk: (M,k) int}})``.

    Point indices are the trailing IDs of the NPOIN block (AP-33).
    """
    with open(path) as fh:
        lines = fh.read().splitlines()
    i, ndim = 0, None
    coords, volume, markers = None, {}, {}
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("NDIME="):
            ndim = int(line.split("=")[1])
            if ndim != 3:
                raise ValueError(f"{path}: NDIME={ndim}; quality3d admits 3D meshes")
            i += 1
        elif line.startswith("NPOIN="):
            n = int(line.split("=")[1].split()[0])
            block = np.array(
                [ln.split() for ln in lines[i + 1 : i + 1 + n]], dtype=float
            )
            ids = block[:, -1].astype(np.int64)
            coords = np.zeros((n, 3))
            coords[ids, :ndim] = block[:, :ndim]
            i += 1 + n
        elif line.startswith("NELEM="):
            n = int(line.split("=")[1].split()[0])
            volume = _group(lines[i + 1 : i + 1 + n], with_id=True)
            i += 1 + n
        elif line.startswith("MARKER_TAG="):
            tag = line.split("=", 1)[1].strip()
            n = int(lines[i + 1].split("=")[1])
            markers[tag] = _group(lines[i + 2 : i + 2 + n], with_id=False)
            i += 2 + n
        else:
            i += 1
    if ndim != 3:
        raise ValueError(f"{path}: NDIME={ndim}; quality3d admits 3D meshes")
    return coords, volume, markers


def _group(rows, with_id):
    out = {}
    for ln in rows:
        parts = ln.split()
        vtk = int(parts[0])
        k = NODES_OF_TYPE[vtk]
        out.setdefault(vtk, []).append([int(p) for p in parts[1 : 1 + k]])
    return {vtk: np.array(v, dtype=np.int64) for vtk, v in out.items()}


def tet_volumes(coords, tets):
    p0, p1, p2, p3 = (coords[tets[:, j]] for j in range(4))
    return np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0


def prism_volumes(coords, prisms):
    """Wedge (0,1,2 | 3,4,5) as three tetrahedra in a consistent orientation."""
    split = ([0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5])
    return sum(tet_volumes(coords, prisms[:, s]) for s in split)


def dihedral_angles(coords, tets):
    """``(M, 6)`` interior dihedral angles in degrees (orientation-free).

    At edge (a, b) the angle is between the other two vertices projected onto
    the plane normal to the edge.
    """
    p = [coords[tets[:, j]] for j in range(4)]
    out = []
    for a, b, c, d in (
        (0, 1, 2, 3),
        (0, 2, 1, 3),
        (0, 3, 1, 2),
        (1, 2, 0, 3),
        (1, 3, 0, 2),
        (2, 3, 0, 1),
    ):
        e = p[b] - p[a]
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
        u, v = p[c] - p[a], p[d] - p[a]
        u = u - np.einsum("ij,ij->i", u, e)[:, None] * e
        v = v - np.einsum("ij,ij->i", v, e)[:, None] * e
        cos = np.einsum("ij,ij->i", u, v) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        )
        out.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.stack(out, axis=1)


def aspect_ratios(coords, tets):
    """Circumradius / (3 x inradius); 1 for a regular tetrahedron."""
    p0, p1, p2, p3 = (coords[tets[:, j]] for j in range(4))
    a, b, c = p1 - p0, p2 - p0, p3 - p0
    vol6 = np.abs(np.einsum("ij,ij->i", np.cross(a, b), c))
    area = sum(
        0.5 * np.linalg.norm(np.cross(q - p, r - p), axis=1)
        for p, q, r in ((p1, p2, p3), (p0, p2, p3), (p0, p1, p3), (p0, p1, p2))
    )
    inradius = vol6 / 2.0 / area
    num = (
        np.einsum("ij,ij->i", a, a)[:, None] * np.cross(b, c)
        + np.einsum("ij,ij->i", b, b)[:, None] * np.cross(c, a)
        + np.einsum("ij,ij->i", c, c)[:, None] * np.cross(a, b)
    )
    circum = np.linalg.norm(num, axis=1) / np.maximum(2.0 * vol6, 1e-300)
    return circum / (3.0 * np.maximum(inradius, 1e-300))


def _face_keys(tri, n_nodes):
    s = np.sort(tri, axis=1)
    return (s[:, 0] * n_nodes + s[:, 1]) * n_nodes + s[:, 2]


def boundary_orientation(coords, tets, faces):
    """``(n_into_fluid, n_away, n_orphan)`` for boundary triangles under SU2's rule."""
    n = len(coords)
    opposite = ((1, 2, 3, 0), (0, 2, 3, 1), (0, 1, 3, 2), (0, 1, 2, 3))
    keys, other = [], []
    for a, b, c, d in opposite:
        keys.append(_face_keys(tets[:, [a, b, c]], n))
        other.append(tets[:, d])
    keys, other = np.concatenate(keys), np.concatenate(other)
    order = np.argsort(keys)
    keys, other = keys[order], other[order]
    fk = _face_keys(faces, n)
    pos = np.searchsorted(keys, fk)
    pos = np.minimum(pos, len(keys) - 1)
    found = keys[pos] == fk
    domain = other[pos]
    p1, p2, p3, pd = (
        coords[faces[:, 0]],
        coords[faces[:, 1]],
        coords[faces[:, 2]],
        coords[domain],
    )
    vol = np.einsum("ij,ij->i", np.cross(p2 - p1, p3 - p1), pd - p1)
    good = found & (vol > 0.0)
    return int(good.sum()), int((found & ~(vol > 0.0)).sum()), int((~found).sum())


def edge_counts(tri):
    """``{(a, b): count}`` of undirected triangle edges, as arrays (edges, counts)."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.sort(e, axis=1)
    edges, counts = np.unique(e, axis=0, return_counts=True)
    return edges, counts


def measure_3d(
    path,
    wall_markers,
    symmetry_marker,
    farfield_marker,
    farfield_center=None,
    symmetry_tol=1e-12,
):
    """3D topology, geometry and boundary measurements for a report."""
    coords, volume, markers = read_su2(path)
    tets = volume.get(TET, np.zeros((0, 4), dtype=np.int64))
    prisms = volume.get(PRISM, np.zeros((0, 6), dtype=np.int64))
    out = {
        "mesh_path": path,
        "n_nodes": len(coords),
        "n_tets": len(tets),
        "n_prisms": len(prisms),
        "other_volume_types": sorted(int(k) for k in volume if k not in (TET, PRISM)),
        "n_cells": int(sum(len(v) for v in volume.values())),
        "markers": {
            k: int(sum(len(v) for v in m.values())) for k, m in markers.items()
        },
    }
    vt = tet_volumes(coords, tets) if len(tets) else np.zeros(0)
    vp = prism_volumes(coords, prisms) if len(prisms) else np.zeros(0)
    vols = np.concatenate([vt, vp])
    out.update(
        min_volume=float(vols.min()),
        n_nonpositive=int((vols <= 0).sum()),
        total_volume=float(vols.sum()),
    )
    if len(tets):
        dih = dihedral_angles(coords, tets)
        ar = aspect_ratios(coords, tets)
        out.update(
            min_dihedral_deg=float(dih.min()),
            max_dihedral_deg=float(dih.max()),
            aspect_ratio_median=float(np.median(ar)),
            aspect_ratio_p99=float(np.percentile(ar, 99)),
            aspect_ratio_max=float(ar.max()),
        )
    # boundary orientation: every triangle of every marker
    tris = [m[TRI] for m in markers.values() if TRI in m]
    if tris and len(tets):
        into, away, orphan = boundary_orientation(coords, tets, np.concatenate(tris))
        out.update(boundary_into_fluid=into, boundary_away=away, boundary_orphan=orphan)
    # closed wall
    wall = [markers[w][TRI] for w in wall_markers if w in markers and TRI in markers[w]]
    if wall:
        wall = np.concatenate(wall)
        edges, counts = edge_counts(wall)
        on_sym = np.all(np.abs(coords[edges][:, :, 1]) <= symmetry_tol, axis=1)
        out.update(
            wall_edges=len(edges),
            wall_edges_open=int(((counts != 2) & ~on_sym).sum()),
            wall_edges_on_symmetry=int(on_sym.sum()),
            wall_symmetry_edges_bad=int(((counts != 1) & on_sym).sum()),
            wall_nodes=len(np.unique(wall)),
        )
        wall_nodes = np.unique(wall)
        out.update(
            wall_y_max=float(coords[wall_nodes, 1].max()),
            wall_x_range=[
                float(coords[wall_nodes, 0].min()),
                float(coords[wall_nodes, 0].max()),
            ],
        )
    if symmetry_marker in markers:
        s = np.unique(
            np.concatenate([v.ravel() for v in markers[symmetry_marker].values()])
        )
        out["symmetry_max_abs_y"] = float(np.abs(coords[s, 1]).max())
    if farfield_marker in markers and farfield_center is not None:
        f = np.unique(
            np.concatenate([v.ravel() for v in markers[farfield_marker].values()])
        )
        out["farfield_bounds"] = [
            [float(coords[f, j].min()), float(coords[f, j].max())] for j in range(3)
        ]
    return out
