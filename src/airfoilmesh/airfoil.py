"""Airfoil intake: acquire, parse, repanel, report, and write 2D sections.

A section is held as an ``(n, 2)`` Selig loop without a closing repeat: TE
(upper) -> upper surface -> LE -> lower surface -> TE (lower). For a sharp TE
the first and last rows coincide; for an open TE they differ by the TE gap.
:func:`write_selig` adds the repeated TE row that ``prefoil`` needs on an open
TE (AP-29). Every airfoil datum comes from ``prefoil`` or from a closed-form
equation; there is no XFOIL (ADR 0020).

UIUC acquisition is an explicit ``airfoilmesh fetch`` action. It records the
raw response hash and never occurs during a run. No function names a case,
a path, or a marker by default.
"""

import hashlib
import os
import re
import urllib.error
import urllib.request
from datetime import UTC, datetime

import numpy as np

#: The x**4 coefficient of the NACA 4-digit thickness form. ``open`` is the
#: standard section (TE gap 0.00252 t/0.12); ``closed`` gives a zero-thickness
#: TE (benchmark-paper Eq. 8, p. 7).
NACA4_A4 = {"open": -0.1015, "closed": -0.1036}


def bigeometric_spacing(start, end, n, a1, b1, ra, rb):
    """``n`` parametric stations on ``[start, end]``: geometric growth ``ra`` from the
    start (first panel ``a1``), geometric growth ``rb`` from the end (last panel
    ``b1``), and a constant middle run; ``a1``, ``b1`` are fractions of the interval.

    The same distribution as ``prefoil.sampling.bigeometric``. The run lengths
    ``na`` (start side) and ``nb`` (end side) are the integers that make the middle
    panel closest to the last start-side panel; prefoil's own search brackets
    ``na`` up to ``0.49 n``, where the runs overlap, and fails for a few hundred
    points per side.
    """
    best = None
    for na in range(1, n - 3):
        a_na = a1 * ra**na
        nb = round(np.log(a_na / b1) / np.log(rb))
        nc = n - (2 + na + nb)
        if nb < 1 or nc < 1:
            continue
        da = a1 * (1.0 - ra**na) / (1.0 - ra)
        db = b1 * (1.0 - rb**nb) / (1.0 - rb)
        dc = (1.0 - db) - da
        if dc <= 0.0:
            continue
        score = abs(dc / (nc + 1) / a_na - 1.0)
        if best is None or score < best[0]:
            best = (score, na, nb, nc, dc / (nc + 1))
    if best is None:
        raise ValueError(
            f"bigeometric: {n} points cannot hold runs of ratio {ra} from "
            f"spacings {a1:.3g} and {b1:.3g} (fractions of the side); "
            f"lower the spacings or the ratio, or raise n_points"
        )
    _, na, nb, nc, deltac = best
    u = np.empty(n)
    u[0], u[-1] = 0.0, 1.0
    for i in range(1, n - 1):
        if i <= na:
            u[i] = u[i - 1] + a1 * ra ** (i - 1)
        elif i <= na + nc:
            u[i] = u[i - 1] + deltac
        else:
            u[i] = 1.0 - b1 * (1.0 - rb ** (n - i - 1)) / (1.0 - rb)
    return u * (end - start) + start


def _spacing_funcs():
    from prefoil import sampling

    return {
        "cosine": sampling.cosine,
        "conical": sampling.conical,
        "polynomial": sampling.polynomial,
        "bigeometric": sampling.bigeometric,
    }


SPACINGS = ("cosine", "conical", "polynomial", "bigeometric")
TE_FORMS = ("keep", "sharp", "blunt", "round", "close")


# ------------------------------------------------------------------ loops


def read_dat(path):
    """``(n, 2)`` loop from a two-column ``.dat``/``.csv``; non-numeric lines are skipped."""
    rows = []
    with open(path) as fh:
        for line in fh:
            pair = _two_numbers(line)
            if pair is not None:
                rows.append(pair)
    if len(rows) < 5:
        raise ValueError(f"{path}: fewer than 5 coordinate rows")
    c = np.array(rows)
    # A written Selig file repeats the TE row; the loop does not (module doc).
    if np.array_equal(c[-1], c[0]) and not np.array_equal(c[-2], c[0]):
        lower_te_gap = abs(c[-2, 1] - c[0, 1])
        if lower_te_gap > 0.0 and np.isclose(c[-2, 0], c[0, 0], rtol=0, atol=1e-9):
            c = c[:-1]  # open TE: drop the AP-29 repeat
    return c


def naca4(code, n, spacing, te):
    """NACA 4-digit section, ``n`` points per surface (LE and TE included).

    ``spacing``: ``cosine`` (x = (1 - cos t)/2) or ``uniform``. ``te``: ``open``
    or ``closed`` (:data:`NACA4_A4`). Returns the Selig loop (2n - 1 rows).
    """
    code = str(code)
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"naca4 code {code!r} must be four digits")
    if te not in NACA4_A4:
        raise ValueError(f"naca4 te={te!r} must be one of {sorted(NACA4_A4)}")
    if n < 3:
        raise ValueError("naca4 needs n >= 3 points per surface")
    m, p, t = int(code[0]) / 100.0, int(code[1]) / 10.0, int(code[2:]) / 100.0
    if spacing == "cosine":
        x = (1.0 - np.cos(np.linspace(0.0, np.pi, n))) / 2.0
    elif spacing == "uniform":
        x = np.linspace(0.0, 1.0, n)
    else:
        raise ValueError(f"naca4 spacing={spacing!r} must be cosine or uniform")
    yt = (
        5.0
        * t
        * (
            0.2969 * np.sqrt(x)
            - 0.1260 * x
            - 0.3516 * x**2
            + 0.2843 * x**3
            + NACA4_A4[te] * x**4
        )
    )
    if te == "closed":
        yt[-1] = 0.0  # the coefficients sum to 0; round-off leaves ~1e-17
    if m == 0.0 or p == 0.0:
        yc = np.zeros_like(x)
        theta = np.zeros_like(x)
    else:
        fwd = x < p
        yc = np.where(
            fwd,
            m / p**2 * (2 * p * x - x**2),
            m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
        )
        dyc = np.where(fwd, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
        theta = np.arctan(dyc)
    xu, yu = x - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, yl = x + yt * np.sin(theta), yc - yt * np.cos(theta)
    upper = np.c_[xu, yu][::-1]
    lower = np.c_[xl, yl][1:]
    return np.vstack([upper, lower])


def selig_from_mesh(mesh_path, markers):
    """Wall nodes of one or more 2D line markers as one Selig loop.

    Several markers (for example an upper and a lower surface) are joined at
    the nodes they share. The walk starts at the largest-x node and goes to the
    upper surface first (``mesh/su2_mesh_file.get_loop_order``).
    """
    from .su2_file import (
        collect_line_elements,
        extract_baseline_surface,
        get_loop_order,
        parse_su2_mesh,
    )

    markers = [markers] if isinstance(markers, str) else list(markers)
    if not markers:
        raise ValueError("selig_from_mesh needs at least one marker")
    coords = extract_baseline_surface(mesh_path, markers)
    _, loop = get_loop_order(mesh_path, markers)
    n_segments = len(collect_line_elements(parse_su2_mesh(mesh_path)[2], markers))
    if len(loop) != len(coords) or n_segments != len(coords):
        raise ValueError(
            f"markers {markers} in {mesh_path}: the loop walk visited {len(loop)} "
            f"of {len(coords)} nodes -- the wall is not one closed loop"
        )
    section = np.asarray(coords)[loop]

    # DVGeometryCST expects the closed loop orientation used by its internal
    # upper/lower split.  Mesh marker connectivity is allowed to use either
    # orientation, so normalize the walk before writing a Selig file.  Without
    # this, a valid clockwise mesh loop can make one CST slice empty.
    if len(section) >= 3:
        edge_prev = section[0] - section[-1]
        edge_next = section[1] - section[0]
        if np.cross(np.r_[edge_prev, 0.0], np.r_[edge_next, 0.0])[2] < 0.0:
            section = section[::-1]
        # Reversal changes the starting node.  Selig/DVGeometryCST expects the
        # walk to start at the trailing edge; choose the upper TE node on a
        # blunt edge so the split is deterministic for both orientations.
        x_max = np.max(section[:, 0])
        te = np.flatnonzero(np.isclose(section[:, 0], x_max, rtol=0.0, atol=1e-14))
        start = te[np.argmax(section[te, 1])]
        section = np.roll(section, -int(start), axis=0)
    return section


def read_surface(spec, base_dir=None):
    """A section from a source spec.

    - ``naca4:<code>:<open|closed>[:<n per surface>]`` -- closed form, cosine
      spacing; ``n`` defaults to nothing, so it must be given (2001 is enough to
      repanel from).
    - ``mesh:<path>:<marker>[,<marker>...]`` -- the wall of an SU2 mesh.
    - any other string -- a two-column ``.dat``/``.csv`` path.

    Relative paths resolve against ``base_dir`` when given.
    """

    def _path(p):
        return p if os.path.isabs(p) or base_dir is None else os.path.join(base_dir, p)

    if spec.startswith("naca4:"):
        parts = spec.split(":")
        if len(parts) != 4:
            raise ValueError(f"source {spec!r}: write naca4:<code>:<open|closed>:<n>")
        return naca4(parts[1], int(parts[3]), "cosine", parts[2])
    if spec.startswith("mesh:"):
        _, rest = spec.split(":", 1)
        path, _, names = rest.rpartition(":")
        if not path or not names:
            raise ValueError(f"source {spec!r}: write mesh:<path>:<marker>[,<marker>]")
        return selig_from_mesh(_path(path), [m for m in names.split(",") if m])
    return read_dat(_path(spec))


# ---------------------------------------------------------------- UIUC intake

UIUC_COORD_URL = "https://m-selig.ae.illinois.edu/ads/coord"
_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")
_USER_AGENT = "mdao-su2-fetch"
_TIMEOUT_S = 30
_MIN_POINTS = 10
_X_RANGE = (-0.01, 1.01)
_TE_TOL = 1e-12


def coordinate_url(airfoil):
    """The UIUC coordinate URL of ``airfoil``; rejects a name outside ``[A-Za-z0-9_.-]``."""
    if not _NAME_PATTERN.match(airfoil) or airfoil.startswith("."):
        raise ValueError(
            f"airfoil name {airfoil!r} must match [A-Za-z0-9_.-]+ and not start with a dot"
        )
    return f"{UIUC_COORD_URL}/{airfoil}.dat"


def download_coordinates(airfoil):
    """Raw bytes and URL of the UIUC coordinate file of ``airfoil``; ``OSError`` names the URL on failure."""
    url = coordinate_url(airfoil)
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_S) as response:
            return response.read(), url
    except urllib.error.HTTPError as exc:
        raise OSError(f"{url}: HTTP {exc.code} {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise OSError(f"{url}: {getattr(exc, 'reason', exc)}") from exc


def _two_numbers(line):
    """The first two floats of a line, or ``None`` when the line is not numeric."""
    parts = line.replace(",", " ").split()
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def _is_count_line(line):
    pair = _two_numbers(line)
    return pair is not None and all(v >= 2 and v == int(v) for v in pair)


def parse_coordinates(raw):
    """Parse a UIUC file; returns ``(name, rows, fmt)`` with ``rows`` an ``(n, 2)`` Selig loop.

    ``fmt`` is ``"selig"`` or ``"lednicer"``. A Lednicer file is reordered to Selig: the
    upper surface reversed (TE to LE), then the lower surface without its repeated LE.
    The TE is sharp when the first and last row coincide.
    """
    lines = raw.decode("utf-8", errors="replace").replace("\r", "").split("\n")
    if len(lines) < 3:
        raise ValueError("the file has fewer than 3 lines")
    name = lines[0].strip()
    body = lines[1:]
    if _is_count_line(body[0]):
        fmt = "lednicer"
        n_up, n_lo = (int(v) for v in _two_numbers(body[0]))
        rows = []
        for line in body[1:]:
            if not line.strip():
                continue
            pair = _two_numbers(line)
            if pair is None:
                raise ValueError(f"non-numeric coordinate row {line.strip()!r}")
            rows.append(pair)
        if len(rows) != n_up + n_lo:
            raise ValueError(
                f"Lednicer header states {n_up} + {n_lo} points but the file holds {len(rows)} rows"
            )
        upper, lower = np.array(rows[:n_up]), np.array(rows[n_up:])
        rows = np.vstack(
            [
                upper[::-1],
                lower[1:] if np.allclose(lower[0], upper[0], atol=1e-6) else lower,
            ]
        )
    else:
        fmt = "selig"
        rows = []
        for line in body:
            if not line.strip():
                continue
            pair = _two_numbers(line)
            if pair is None:
                raise ValueError(f"non-numeric coordinate row {line.strip()!r}")
            rows.append(pair)
        rows = np.array(rows)
    if len(rows) < _MIN_POINTS:
        raise ValueError(f"{len(rows)} points; at least {_MIN_POINTS} are needed")
    if rows[:, 0].min() < _X_RANGE[0] or rows[:, 0].max() > _X_RANGE[1]:
        raise ValueError(
            f"x spans {rows[:, 0].min():.4g}..{rows[:, 0].max():.4g}, outside {_X_RANGE}; not a unit-chord section"
        )
    return name, rows, fmt


def has_sharp_te(rows):
    """True when the loop's first and last rows coincide."""
    return bool(np.allclose(rows[0], rows[-1], rtol=0.0, atol=_TE_TOL))


def format_coordinates(name, rows):
    """The Selig text written to ``<airfoil>.dat``: a name line, then ``x  y`` with 12 decimals."""
    header = name if _two_numbers(name) is None else f"# {name}"
    return header + "\n" + _format_coordinate_rows(rows)


def _format_coordinate_rows(rows):
    return "".join(f"{x:.12f}  {y:.12f}\n" for x, y in rows)


def provenance_text(url, raw, fmt, rows, fetched_at=None):
    """The ``<airfoil>.provenance.txt`` body: URL, UTC time, raw sha256, format, points, TE kind."""
    fetched_at = fetched_at or datetime.now(UTC)
    return (
        f"url: {url}\n"
        f"fetched_utc: {fetched_at.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
        f"sha256_raw: {hashlib.sha256(raw).hexdigest()}\n"
        f"format: {fmt}\n"
        f"points: {len(rows)}\n"
        f"trailing_edge: {'sharp' if has_sharp_te(rows) else 'blunt'}\n"
    )


def write_starter_recipe(path, airfoil, url, fetched_on, rows, command):
    """Write a starter mesh recipe for the fetched section; refuses to overwrite ``path``.

    The recipe repanels ``<airfoil>.dat`` with bigeometric spacing at one level
    (566 wall nodes) and meshes it with the unstructured topology. Its values
    are a starting point to review, not a tuned setting.
    """
    sharp = has_sharp_te(rows)
    n_points = 567  # the closed loop repeats the TE row: 566 wall nodes
    text = f"""# Starter recipe for {airfoil} (UIUC airfoil database; review every value before use).
# Source: {url}, fetched {fetched_on}; provenance in {airfoil}.provenance.txt next to this file.
# Fetch: {command}
# Trailing edge: {"sharp" if sharp else "blunt"} as fetched; te = "close:0.05" closes it to one sharp point
# (a sharp input is unchanged), so every run sees a clean sharp TE.
# Regenerate: airfoilmesh generate --recipe {path} --level w566 --output-dir <dir>

[mesh]

[mesh.outputs]
airfoil = "{airfoil}"
surface = "{{airfoil}}_surface_{{level}}.dat"
mesh = "{{airfoil}}_{{topology}}_{{level}}_n{{nodes}}.su2"

[mesh.airfoil]
enabled = true
source = "{airfoil}.dat"
spacing = "bigeometric"
te = "close:0.05"

[mesh.airfoil.levels.w566]
n_points = {n_points}
le_spacing = 4.95e-4
te_spacing = 1.98e-3
spacing_ratio = 1.2

[mesh.mesh2d]
enabled = true
first_cell_height = 1.0e-5
growth_ratio = 1.15
bl_thickness = 0.03
fan_angle_deg = 60.0
fan_elements = 7
farfield_radius = 20.0
farfield_meshsize = 2.0
wall_meshsize = 0.0
wall_marker = "AIRFOIL"
farfield_marker = "FARFIELD"
farfield_center = [0.5, 0.0]
# reynolds = 1.0e6  # Set the case freestream Reynolds number before enabling wake refinement.

[mesh.mesh2d.wake]
enabled = false
mode = "isotropic"
alpha_deg = 0.0
length = 10.0
turn_length = 1.0
cells_across = 20
spread = 0.05

[mesh.mesh2d.levels.w566]
near_meshsize = 0.006
far_growth_slope = 0.1
"""
    with open(path, "x") as fh:  # "x": never overwrite an existing recipe
        fh.write(text)


# ---------------------------------------------------------------- prefoil


def _airfoil(coords):
    from prefoil import Airfoil

    return Airfoil(np.asarray(coords, dtype=float))


def parse_te(te):
    """``keep`` | ``sharp:<x_cut>`` | ``blunt:<x_cut>`` | ``round:<x_cut>`` |
    ``close:<blend>`` -> (form, value).

    ``x_cut`` is ``prefoil``'s own parameter: the chord station where the TE edit
    starts. ``blend`` is the closure distance of :func:`close_trailing_edge`, a
    chord fraction in [0.01, 1]. No value is assumed.
    """
    form, _, value = str(te).partition(":")
    if form not in TE_FORMS:
        raise ValueError(f"te={te!r}: form must be one of {list(TE_FORMS)}")
    if form == "keep":
        if value:
            raise ValueError(f"te={te!r}: keep takes no value")
        return form, None
    if not value:
        raise ValueError(
            f"te={te!r}: {form} needs a value ({form}:<number>); none is assumed"
        )
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"te={te!r}: {form} value {value!r} is not a number") from None
    if form == "close" and not 0.01 <= number <= 1.0:
        raise ValueError(f"te={te!r}: close blend must satisfy 0.01 <= blend <= 1")
    return form, number


def close_trailing_edge(coords, blend):
    """Close a finite-gap TE to one sharp point; the chord is unchanged.

    ``coords`` is a Selig loop (upper TE, LE, lower TE). With ``x_hat = (x - x_LE) /
    (x_TE - x_LE)``, ``y_m`` the mean of the end-point y, ``D_u = y_first - y_m`` and
    ``D_l = y_last - y_m``, every point moves in y by ``y -= D * f`` with
    ``f = x_hat * exp(-min((1 - x_hat) * (1/blend - 1), 15))``, using ``D_u`` up to
    and including the LE row and ``D_l`` after it. At the TE ``f = 1`` and at the LE
    ``f = 0``; the two end rows are then set exactly to ``(x_TE, y_m)``, so they are
    bit-identical. The largest y change is half the TE gap, at the TE. The shift
    decays as ``exp(-(1 - x_hat) * (1/blend - 1))``: an e-folding length
    ``blend / (1 - blend)`` of chord from the TE (0.0526 c for 0.05), so that at
    ``1 - x_hat`` equal to that length 37 % of the TE shift remains. The exponent is
    clamped at 15, which leaves ``e^-15`` (3e-7) of the shift at the LE side. ``blend``
    must satisfy ``0.01 <= blend <= 1``; a smaller value makes a kink at the TE. A
    closed input is returned unchanged. End points whose x differ by more than 1e-4 c
    raise ``ValueError`` (the closure assumes a TE normal to the chord); a smaller
    difference (a slightly inclined base, e.g. 6e-5 c in the UIUC ``naca23012`` file) is
    snapped to ``x_TE`` = the larger x.
    """
    if not 0.01 <= blend <= 1.0:
        raise ValueError(f"close blend={blend!r} must satisfy 0.01 <= blend <= 1")
    out = np.array(coords, dtype=float)
    i_le = int(np.argmin(out[:, 0]))
    x_le = out[i_le, 0]
    x_te = max(out[0, 0], out[-1, 0])
    chord = x_te - x_le
    if abs(out[0, 0] - out[-1, 0]) > 1e-4 * chord:
        raise ValueError(
            "close needs the two end points at the same x (a TE normal to the chord)"
        )
    if out[0, 1] == out[-1, 1]:
        out[0, 0] = out[-1, 0] = x_te
        return out
    y_m = 0.5 * (out[0, 1] + out[-1, 1])
    d_u, d_l = out[0, 1] - y_m, out[-1, 1] - y_m
    xh = (out[:, 0] - x_le) / chord
    f = xh * np.exp(-np.minimum((1.0 - xh) * (1.0 / blend - 1.0), 15.0))
    d = np.where(np.arange(len(out)) <= i_le, d_u, d_l)
    out[:, 1] -= d * f
    out[0] = out[-1] = (x_te, y_m)
    return out


def _with_te(coords, te):
    """A ``prefoil.Airfoil`` of ``coords`` with the TE edit applied."""
    form, value = parse_te(te)
    if form == "close":
        try:
            return _airfoil(close_trailing_edge(coords, value))
        except ValueError as exc:
            raise ValueError(f"te={te!r}: {exc}") from None
    af = _airfoil(coords)
    edit = {"sharp": af.sharpenTE, "round": af.roundTE, "blunt": af.makeBluntTE}.get(
        form
    )
    if edit is not None:
        try:
            edit(xCut=value)
        except RuntimeError as exc:
            raise ValueError(
                f"te={te!r}: prefoil could not apply it ({exc}); a "
                f'section whose TE is already closed takes te = "keep" '
                f'or "blunt:<x_cut>"'
            ) from None
    return af


def bigeometric_func_args(af, le_spacing, te_spacing, spacing_ratio):
    """Per-side ``func_args`` for ``prefoil.sampling.bigeometric`` from chord-unit spacings.

    ``bigeometric`` takes ``a1``/``b1`` as fractions of the side's parametric
    interval, and the side runs over ``[0, s_LE]`` (TE to LE) or ``[s_LE, 1]``
    (LE to TE). A chord-unit spacing becomes ``spacing / (|dX/ds| * interval)``,
    with the spline speed ``|dX/ds|`` taken at the end the spacing belongs to,
    so the first panel of each geometric run has the stated length.
    """
    s_le = float(af.s_LE)

    def speed(s):
        return float(np.linalg.norm(af.spline.getDerivative(s)))

    le_u = le_spacing / (speed(s_le))
    te_u = te_spacing / (speed(0.0))
    te_u_end = te_spacing / (speed(1.0))
    ratio = float(spacing_ratio)
    return [
        {"a1": te_u / s_le, "b1": le_u / s_le, "ra": ratio, "rb": ratio},
        {
            "a1": le_u / (1.0 - s_le),
            "b1": te_u_end / (1.0 - s_le),
            "ra": ratio,
            "rb": ratio,
        },
    ]


def repanel(
    coords, n, spacing, te, le_spacing=None, te_spacing=None, spacing_ratio=None
):
    """Resample a section to ``n`` points with a ``prefoil`` spacing and TE edit.

    ``le_spacing``, ``te_spacing`` (chord units) and ``spacing_ratio`` set the
    end spacings and growth of ``bigeometric``; they are stated together and
    belong to no other spacing, which has no such parameters.
    """
    funcs = _spacing_funcs()
    if spacing not in funcs:
        raise ValueError(f"spacing={spacing!r} must be one of {list(funcs)}")
    given = [v is not None for v in (le_spacing, te_spacing, spacing_ratio)]
    if any(given) and not all(given):
        raise ValueError("le_spacing, te_spacing and spacing_ratio are stated together")
    if any(given) and spacing != "bigeometric":
        raise ValueError(
            f"le_spacing/te_spacing/spacing_ratio apply to spacing = "
            f'"bigeometric" only; spacing={spacing!r} has no end-spacing '
            f"parameters"
        )
    af = _with_te(coords, te)
    func_args = (
        bigeometric_func_args(af, le_spacing, te_spacing, spacing_ratio)
        if all(given)
        else None
    )
    pts = af.getSampledPts(
        int(n),
        spacingFunc=bigeometric_spacing if all(given) else funcs[spacing],
        func_args=func_args,
    )
    if not af.closedCurve:
        pts = pts[:-1]  # prefoil appends the closing repeat
    return np.asarray(pts)


def geometry_report(coords):
    """``prefoil`` geometry data for a section, as plain floats."""
    af = _airfoil(coords)
    xa, ta = af.getMaxThickness("american")
    xb, tb = af.getMaxThickness("british")
    xc, cm = af.getMaxCamber()
    le = int(np.argmin(np.asarray(coords)[:, 0]))
    return {
        "n_points": len(coords),
        "chord": float(af.getChord()),
        "le": [float(v) for v in np.asarray(coords)[le]],
        "max_thickness": {"x": float(xa), "t": float(ta), "type": "american"},
        "max_thickness_british": {"x": float(xb), "t": float(tb)},
        "max_camber": {"x": float(xc), "c": float(cm)},
        "le_radius": float(af.getLERadius()),
        "te_angle_deg": float(af.getTEAngle()),
        "te_thickness": float(af.getTEThickness()),
        "prefoil_version": _prefoil_version(),
    }


def _prefoil_version():
    import prefoil

    return getattr(prefoil, "__version__", "unknown")


def polygon_area(coords):
    """Enclosed area of the closed polygon through ``coords`` (shoelace)."""
    x, y = np.asarray(coords, dtype=float).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


# ------------------------------------------------------------------ write


def selig_rows(coords):
    """The rows a Selig file holds: the loop, plus the TE row again on an open TE (AP-29)."""
    c = np.asarray(coords, dtype=float)
    if np.array_equal(c[-1], c[0]):
        return c  # sharp TE: the lower surface ends there
    return np.vstack([c, c[0]])


def format_selig(coords):
    """One ``x y`` pair per line, 12 decimals, no header (``DVGeoCST.readCoordFile``)."""
    return _format_coordinate_rows(selig_rows(coords))


def write_selig(path, coords):
    """Write the Selig file; returns the number of rows written."""
    rows = selig_rows(coords)
    with open(path, "w") as fh:
        fh.write(format_selig(coords))
    return len(rows)
