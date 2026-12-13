"""Hybrid boundary-layer mesh around a closed 2D section via gmsh.

Every size, marker name and the far-field centre is an argument; nothing names
a case. ``airfoilmesh generate`` is the command line; its
recipe keys are the argument names below (the 2D recipe plus
``wall_marker``, ``farfield_marker`` and ``farfield_center``).
"""

import itertools
import math
import os

import numpy as np

from .su2_file import parse_su2_mesh

#: A split vertex is reused when its x equals the split x within this tolerance.
SPLIT_X_TOLERANCE = 1e-12
#: A crossing's nearer end vertex moves onto the split point when the split lies
#: within this fraction of the crossed segment's length from it.
SPLIT_SNAP_FRACTION = 0.25


# ── wall split ─────────────────────────────────────────────────────────


def split_wall_loop(coords, x_split):
    """Give a closed wall polyline an exact vertex at ``x = x_split`` on each surface.

    ``coords`` is the ``(N, 2)`` loop (the last vertex joins the first); ``x`` is the
    mesh coordinate, which is x/c for the unit-chord surfaces this package meshes.
    The loop crosses ``x_split`` exactly twice (upper and lower surface). At each
    crossing a vertex is reused when its x equals the split within
    ``SPLIT_X_TOLERANCE``; else the nearer end vertex of the crossed segment is
    moved onto the split point when it lies within ``SPLIT_SNAP_FRACTION`` of the
    segment length from it; else the intersection point is inserted. The first and
    last vertices (the trailing-edge points) are never moved, and a vertex that two
    crossings would both claim (a sharp trailing edge) is not moved either; the
    intersections are inserted instead. A crossing of the closing segment appends
    its split vertex after the last vertex.

    Returns ``(new_coords, split_indices)``: the augmented loop and the two indices
    of its split vertices, in loop order. Raises ``ValueError`` when the loop does
    not cross ``x_split`` exactly twice, or has a segment lying on it (a trailing-edge
    base at the split).
    """
    xy = np.asarray(coords, dtype=float)
    n = len(xy)
    dx = xy[:, 0] - x_split
    exact = {k for k in range(n) if abs(dx[k]) <= SPLIT_X_TOLERANCE}
    for k in exact:
        if (k + 1) % n in exact:
            raise ValueError(
                f"wall split x = {x_split}: segment {k}-{(k + 1) % n} lies on the split "
                f"line (a trailing-edge base at the split?); choose another x"
            )
    crossings = []  # (k, point, vertex to snap or None)
    for k in range(n):
        j = (k + 1) % n
        if k in exact or j in exact or dx[k] * dx[j] > 0.0:
            continue
        t = (x_split - xy[k, 0]) / (xy[j, 0] - xy[k, 0])
        point = np.array([x_split, xy[k, 1] + t * (xy[j, 1] - xy[k, 1])])
        near = (
            k
            if t <= SPLIT_SNAP_FRACTION
            else j
            if 1.0 - t <= SPLIT_SNAP_FRACTION
            else None
        )
        # The loop's end vertices are the trailing-edge points: never moved.
        if near in (0, n - 1):
            near = None
        crossings.append((k, point, near))
    claims = [near for _, _, near in crossings if near is not None]
    replace, insert_after = {}, {}
    for k, point, near in crossings:
        if near is not None and claims.count(near) == 1:
            replace[near] = point  # a vertex claimed by two crossings is not moved
        else:
            insert_after[k] = point
    total = len(exact) + len(replace) + len(insert_after)
    if total != 2:
        raise ValueError(
            f"wall split x = {x_split}: the wall loop crosses it {total} time(s); "
            f"a split needs exactly 2 (upper and lower surface)"
        )
    out, split_indices = [], []
    for k in range(n):
        if k in replace:
            out.append(replace[k])
            split_indices.append(len(out) - 1)
        else:
            out.append(xy[k])
            if k in exact:
                split_indices.append(len(out) - 1)
        if k in insert_after:
            out.append(insert_after[k])
            split_indices.append(len(out) - 1)
    return np.array(out), split_indices


# ── gmsh mesh generation ───────────────────────────────────────────────


def remesh_airfoil(
    surface_coords,
    output_path,
    loop_order,
    *,
    first_cell_height,
    growth_ratio,
    n_bl_layers,
    fan_angle_deg,
    fan_elements,
    farfield_radius,
    farfield_meshsize,
    near_meshsize,
    far_growth_slope,
    wall_marker,
    farfield_marker,
    farfield_center,
    bl_thickness=None,
    wall_meshsize=None,
    wake_length=0.0,
    wake_angles_deg=None,
    wake_meshsize=None,
    wake_stream_slope=None,
    wake_guide=None,
    wall_split_xc=None,
    wall_aft_marker=None,
    sharp_te=False,
    viewable_formats=(),
    verbose=False,
):
    """Generate a hybrid mesh around a closed 2D wall loop.

    ``bl_thickness=None`` derives the depth from the layer count and
    ``wall_meshsize=None`` sizes the wall from the input spacing; both are
    stated by the mesh2d recipe.
    ``wake_length > 0`` adds the wake wedge to the size field
    (:func:`size_field_expression`); 0 leaves the field as the wall-distance law.

    Three wall modes. Neither ``wall_split_xc`` nor ``wall_aft_marker``: one wall
    group ``wall_marker``. ``wall_split_xc`` alone: :func:`split_wall_loop` gives
    each surface an exact vertex at ``x = wall_split_xc`` (x/c for a unit-chord
    surface) and every wall segment stays in the one group ``wall_marker``. Both:
    the same exact vertices, and two groups, ``wall_marker`` for the segments
    forward of the split (through the leading edge) and ``wall_aft_marker`` for the
    segments from the split through the trailing edge, sharing those two vertices.
    ``wall_aft_marker`` without ``wall_split_xc`` is an error.

    ``sharp_te=True`` states that the loop holds the single trailing-edge point once
    (the repeated closing row was dropped); the wake wedge then starts at that point. The boundary-layer
    and distance fields use every wall segment in all modes.
    """
    import gmsh

    if wall_aft_marker is not None and wall_split_xc is None:
        raise ValueError("wall_aft_marker requires wall_split_xc")

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("mesh2d")

    N = len(surface_coords)
    loop = np.asarray(loop_order)
    loop_coords = surface_coords[loop]
    # Wake apex of the unsplit loop: the TE point of a sharp TE (the loop holds it once),
    # the midpoint of the upper and lower TE points of a blunt TE.
    wake_apex = tuple(
        loop_coords[0] if sharp_te else 0.5 * (loop_coords[0] + loop_coords[-1])
    )
    if wall_split_xc is not None:
        loop_coords, _ = split_wall_loop(loop_coords, wall_split_xc)
        N = len(loop_coords)

    # Sharp-vertex detection on the SURFACE, before any meshing: the included
    # angle is a property of the geometry, so this is the one place that knows
    fan_idx = []
    if fan_angle_deg > 0.0:
        for k in range(N):
            a, b, c = loop_coords[k - 1], loop_coords[k], loop_coords[(k + 1) % N]
            v1, v2 = a - b, c - b
            d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if d1 == 0.0 or d2 == 0.0:
                continue
            angle = np.degrees(
                np.arccos(np.clip(np.dot(v1, v2) / (d1 * d2), -1.0, 1.0))
            )
            if angle < fan_angle_deg:
                fan_idx.append(k)

    if bl_thickness is None:
        bl_thickness = (
            first_cell_height * n_bl_layers
            if growth_ratio == 1.0
            else first_cell_height
            * (growth_ratio**n_bl_layers - 1)
            / (growth_ratio - 1)
        )
    thickness = float(bl_thickness)

    # ── airfoil geometry: line segments through input points ──
    #

    pt_tags = []
    for k in range(N):
        x, y = float(loop_coords[k, 0]), float(loop_coords[k, 1])
        ms = wall_meshsize
        if ms is None:
            # local spacing: distance to the next point in the loop
            k_next = (k + 1) % N
            ms = float(np.linalg.norm(loop_coords[k] - loop_coords[k_next]))
        tag = gmsh.model.geo.addPoint(x, y, 0.0, ms)
        pt_tags.append(tag)

    line_tags = []
    for k in range(N):
        lt = gmsh.model.geo.addLine(pt_tags[k], pt_tags[(k + 1) % N])
        line_tags.append(lt)

    airfoil_loop = gmsh.model.geo.addCurveLoop(line_tags)

    # ── far-field boundary: circle ──
    cx, cy = (float(v) for v in farfield_center)
    r = farfield_radius
    p_center = gmsh.model.geo.addPoint(cx, cy, 0.0, farfield_meshsize)
    p_right = gmsh.model.geo.addPoint(cx + r, cy, 0.0, farfield_meshsize)
    p_top = gmsh.model.geo.addPoint(cx, cy + r, 0.0, farfield_meshsize)
    p_left = gmsh.model.geo.addPoint(cx - r, cy, 0.0, farfield_meshsize)
    p_bottom = gmsh.model.geo.addPoint(cx, cy - r, 0.0, farfield_meshsize)

    arc1 = gmsh.model.geo.addCircleArc(p_right, p_center, p_top)
    arc2 = gmsh.model.geo.addCircleArc(p_top, p_center, p_left)
    arc3 = gmsh.model.geo.addCircleArc(p_left, p_center, p_bottom)
    arc4 = gmsh.model.geo.addCircleArc(p_bottom, p_center, p_right)
    ff_arcs = [arc1, arc2, arc3, arc4]
    ff_loop = gmsh.model.geo.addCurveLoop(ff_arcs)

    # ── fluid domain surface (hole = airfoil) ──
    fluid_surf = gmsh.model.geo.addPlaneSurface([ff_loop, airfoil_loop])

    gmsh.model.geo.synchronize()

    # ── retain every input vertex, optionally subdividing long segments ──
    # One element per input segment preserves the source discretisation.  An
    # explicit wall_meshsize may refine those straight segments without moving
    # their endpoints, which keeps the surface-node map valid.
    for k, lt in enumerate(line_tags):
        n_segments = 1
        if wall_meshsize is not None:
            k_next = (k + 1) % N
            length = float(np.linalg.norm(loop_coords[k] - loop_coords[k_next]))
            n_segments = max(1, int(np.ceil(length / wall_meshsize)))
        gmsh.model.mesh.setTransfiniteCurve(lt, n_segments + 1)

    # ── physical groups → SU2 markers ──
    if wall_aft_marker is None:
        gmsh.model.addPhysicalGroup(1, line_tags, name=wall_marker)
    else:
        mid_x = 0.5 * (loop_coords[:, 0] + np.roll(loop_coords[:, 0], -1))
        gmsh.model.addPhysicalGroup(
            1,
            [lt for lt, x in zip(line_tags, mid_x) if x < wall_split_xc],
            name=wall_marker,
        )
        gmsh.model.addPhysicalGroup(
            1,
            [lt for lt, x in zip(line_tags, mid_x) if x >= wall_split_xc],
            name=wall_aft_marker,
        )
    gmsh.model.addPhysicalGroup(1, ff_arcs, name=farfield_marker)
    gmsh.model.addPhysicalGroup(2, [fluid_surf], name="FLUID")

    # ── boundary-layer field (structured quad BL) ──
    bl_tag = gmsh.model.mesh.field.add("BoundaryLayer")
    gmsh.model.mesh.field.setNumbers(bl_tag, "CurvesList", line_tags)
    gmsh.model.mesh.field.setNumbers(bl_tag, "PointsList", pt_tags)
    gmsh.model.mesh.field.setNumber(bl_tag, "Size", first_cell_height)
    gmsh.model.mesh.field.setNumber(bl_tag, "Ratio", growth_ratio)
    gmsh.model.mesh.field.setNumber(bl_tag, "NbLayers", n_bl_layers)
    # Thickness terminates the extrusion; NbLayers sets the requested layer
    # count.  See the parameter docs above.
    gmsh.model.mesh.field.setNumber(bl_tag, "Thickness", thickness)
    gmsh.model.mesh.field.setNumber(bl_tag, "Quads", 1)
    if fan_idx:
        # A fan opens the cusp out into `fan_elements` wedges instead of forcing
        # the quads from both surfaces to meet at the vertex angle.
        gmsh.model.mesh.field.setNumbers(
            bl_tag, "FanPointsList", [float(pt_tags[k]) for k in fan_idx]
        )
        gmsh.model.mesh.field.setNumbers(
            bl_tag, "FanPointsSizesList", [float(fan_elements) for _ in fan_idx]
        )
        if verbose:
            print(
                f"[remesh] fanning {len(fan_idx)} sharp vertex/vertices "
                f"at {[tuple(np.round(loop_coords[k], 6)) for k in fan_idx]}"
            )
    gmsh.model.mesh.field.setAsBoundaryLayer(bl_tag)

    # ── mesh size field: proportional to wall distance, plus the wake wedge ──
    dist_tag = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist_tag, "CurvesList", line_tags)
    size_tag = gmsh.model.mesh.field.add("MathEval")
    wake = None
    if wake_length > 0.0:
        wake = {
            "apex": wake_apex,
            "length": wake_length,
            "angles_deg": tuple(wake_angles_deg),
            "meshsize": wake_meshsize,
            "stream_slope": wake_stream_slope,
        }
    gmsh.model.mesh.field.setString(
        size_tag,
        "F",
        size_field_expression(
            farfield_meshsize, near_meshsize, far_growth_slope, f"F{dist_tag}", wake
        ),
    )
    if wake_guide is not None:
        if not sharp_te:
            raise ValueError("[mesh.mesh2d.wake] requires a sharp trailing edge")
        path = wake_path(wake_apex, loop_coords[1], loop_coords[-1], wake_guide)
        print(
            f"mesh2d: wake TE half-width {wake_half_width(wake_guide):.6g} c "
            f"({'explicit' if wake_guide.get('b_te') is not None else '0.37 Re^-1/5 estimate'})"
        )
        wake_tag = add_wake_field(
            gmsh, path, wake_guide, near_meshsize, far_growth_slope
        )
        combined = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(combined, "FieldsList", [size_tag, wake_tag])
        size_tag = combined
    gmsh.model.mesh.field.setAsBackgroundMesh(size_tag)

    # ── mesh generation ──
    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
    gmsh.option.setNumber("Mesh.RecombineAll", 0)  # tri in far-field
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(2)

    # ── export ──
    gmsh.option.setNumber("Mesh.SaveAll", 0)  # only physical groups
    gmsh.write(output_path)
    write_viewable(gmsh, output_path, viewable_formats, verbose=verbose)

    # ── mesh statistics ──
    mesh_info = mesh_stats(gmsh)

    gmsh.finalize()
    return mesh_info


def size_field_expression(
    farfield_meshsize, near_meshsize, far_growth_slope, distance_field, wake=None
):
    """The gmsh ``MathEval`` background-size expression.

    Wall law: ``min(farfield_meshsize, max(near_meshsize, far_growth_slope * d))``
    with ``d`` the wall distance (``distance_field`` names the Distance field,
    e.g. ``"F1"``). A ``wake`` dict (``apex``, ``length``, ``angles_deg`` = the
    wedge's two ray angles from +x, ``meshsize``, ``stream_slope``) takes the
    minimum with ``h_wake = meshsize + stream_slope * t + far_growth_slope * d_w``,
    where ``t = max(0, e.q)`` runs along the wedge bisector ``e`` and
    ``d_w = max(0, n_lo.q, n_hi.q, e.q - length * cos(half_angle), -e.q)``,
    ``q = p - apex``, is the largest signed distance to the wedge's four bounding
    lines (outward ray normals ``n_lo``, ``n_hi``, the far edge, and the line
    through the apex normal to ``e``). ``d_w`` is a lower bound of the distance to
    the wedge, so the size is conservative (finer) off the wedge. Without a
    ``wake`` the string is the wall law alone.
    """
    wall = f"min({farfield_meshsize!r}, max({near_meshsize!r}, {far_growth_slope!r}*{distance_field}))"
    if wake is None:
        return wall
    lo, hi = (math.radians(a) for a in wake["angles_deg"])
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    x0, y0 = (float(v) for v in wake["apex"])
    dx, dy = f"(x-({x0!r}))", f"(y-({y0!r}))"

    def along(ux, uy):
        return f"(({ux!r})*{dx}+({uy!r})*{dy})"

    e = along(math.cos(mid), math.sin(mid))
    d_w = (
        f"max(max(max(0, {along(math.sin(lo), -math.cos(lo))}), "
        f"max({along(-math.sin(hi), math.cos(hi))}, "
        f"{e}-{wake['length'] * math.cos(half)!r})), 0-{e})"
    )
    h_wake = f"({wake['meshsize']!r}+{wake['stream_slope']!r}*max(0, {e})+{far_growth_slope!r}*{d_w})"
    return f"min({wall}, {h_wake})"


#: Formats a mesh can be written in for INSPECTION.  ``.su2`` is what the solver
#: reads and is not viewable: gmsh cannot open it back, and ParaView has no
VIEWABLE_FORMATS = ("msh", "vtk")


def write_viewable(gmsh, output_path, formats=(), verbose=False):
    """Write viewable twins of ``output_path`` beside it, one per format."""
    written = []
    for fmt in formats:
        fmt = fmt.lower().lstrip(".")
        if fmt not in VIEWABLE_FORMATS:
            raise ValueError(
                f"unsupported viewable mesh format {fmt!r}; expected one of {VIEWABLE_FORMATS}"
            )
        path = os.path.splitext(output_path)[0] + "." + fmt
        try:
            gmsh.write(path)
            written.append(path)
        except Exception as exc:  # noqa: BLE001
            print(f"[remesh] WARNING: could not write {path}: {exc}")
    if verbose and written:
        print(f"[remesh] viewable mesh: {', '.join(written)}")
    return written


def mesh_stats(gmsh):
    """Node and 2D element counts of the current gmsh model."""
    node_tags, _, _ = gmsh.model.mesh.getNodes()
    elem_types, _, _ = gmsh.model.mesh.getElements(dim=2)
    n_tri = 0
    n_quad = 0
    for et in elem_types:
        name, _, _, _, _, _ = gmsh.model.mesh.getElementProperties(et)
        if "Triangle" in name:
            tags, _ = gmsh.model.mesh.getElementsByType(et)
            n_tri += len(tags)
        elif "Quadrilateral" in name or "Quad" in name:
            tags, _ = gmsh.model.mesh.getElementsByType(et)
            n_quad += len(tags)

    return {
        "n_nodes": len(node_tags),
        "n_tri": n_tri,
        "n_quad": n_quad,
        "n_elements": n_tri + n_quad,
    }


# ── mesh quality verification ──────────────────────────────────────────


def wake_path(apex, upper, lower, wake):
    """Return sampled ``(s, x, y)`` along a turning wake guide."""
    a = np.asarray(apex, dtype=float)
    outgoing = [a - np.asarray(p, dtype=float) for p in (upper, lower)]
    direction = sum(v / np.linalg.norm(v) for v in outgoing)
    theta = math.atan2(direction[1], direction[0])
    target = math.radians(wake["alpha_deg"])
    turn = min(wake["turn_length"], wake["length"])
    stations = np.linspace(0.0, turn, 17)
    if wake["length"] > turn:
        stations = np.append(stations, wake["length"])
    path = [(0.0, *a)]
    for s0, s1 in itertools.pairwise(stations):
        mid = 0.5 * (s0 + s1)
        u = min(mid / turn, 1.0)
        angle = theta + (target - theta) * (3 * u * u - 2 * u * u * u)
        a = a + (s1 - s0) * np.array((math.cos(angle), math.sin(angle)))
        path.append((float(s1), *a))
    return np.asarray(path)


def wake_half_width(wake):
    """TE half-width: turbulent flat-plate thickness on each side."""
    return (
        wake["b_te"]
        if wake.get("b_te") is not None
        else 0.37 * wake["reynolds"] ** (-0.2)
    )


def add_wake_field(gmsh, path, wake, near_meshsize, far_growth_slope):
    """Build a continuous, Lipschitz wake-size field around the sampled guide."""
    b0 = wake_half_width(wake)
    fields = []
    for (s0, x0, y0), (s1, x1, y1) in itertools.pairwise(path):
        s0, x0, y0, s1, x1, y1 = (float(v) for v in (s0, x0, y0, s1, x1, y1))
        dx, dy = x1 - x0, y1 - y0
        length2 = dx * dx + dy * dy
        t = f"min(1,max(0,((x-({x0!r}))*({dx!r})+(y-({y0!r}))*({dy!r}))/{length2!r}))"
        distance = f"sqrt((x-({x0!r}+({dx!r})*{t}))^2+(y-({y0!r}+({dy!r})*{t}))^2)"
        s = f"({s0!r}+({(s1 - s0)!r})*{t})"
        b = f"({b0!r}+{wake['spread']!r}*{s})"
        h = f"max({near_meshsize!r},2*{b}/{wake['cells_across']!r})"
        expression = f"({h}+{far_growth_slope!r}*max(0,{distance}-{b}))"
        tag = gmsh.model.mesh.field.add("MathEval")
        gmsh.model.mesh.field.setString(tag, "F", expression)
        fields.append(tag)
    combined = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(combined, "FieldsList", fields)
    return combined


def wake_resolution(mesh_path, path, wake):
    """Count cells intersecting normal cuts through the estimated wake band."""
    points, elements, _ = parse_su2_mesh(mesh_path)
    coords = np.asarray([points[k] for k in sorted(points)])
    b0 = wake_half_width(wake)
    results = []
    for station in (0.1, 0.5, 1.0, 2.0, 5.0):
        if station > wake["length"]:
            continue
        index = min(
            np.searchsorted(path[:, 0], station, side="right") - 1, len(path) - 2
        )
        p, q = path[index], path[index + 1]
        center = p[1:] + (station - p[0]) / (q[0] - p[0]) * (q[1:] - p[1:])
        tangent = (q[1:] - p[1:]) / np.linalg.norm(q[1:] - p[1:])
        normal = np.array((-tangent[1], tangent[0]))
        width = b0 + wake["spread"] * station
        count = 0
        for element in elements:
            n = 3 if element[0] == 5 else 4 if element[0] == 9 else 0
            if not n:
                continue
            poly = coords[list(element[1 : n + 1])] - center
            along = poly @ tangent
            across = poly @ normal
            crossings = []
            for a, b, da, db in zip(
                along, np.roll(along, -1), across, np.roll(across, -1)
            ):
                if a * b <= 0 and a != b:
                    crossings.append(da + (db - da) * (-a) / (b - a))
            if crossings and min(crossings) <= width and max(crossings) >= -width:
                count += 1
        results.append((station, width, count))
    return results
