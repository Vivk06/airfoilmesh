"""Standalone mesh recipe resolution."""

import dataclasses
import hashlib
import math
import os
import tomllib
from dataclasses import dataclass, field
from typing import Any


class RecipeError(ValueError):
    """A recipe or CLI value is missing, unknown, or inconsistent."""


@dataclass(frozen=True)
class ExtractStepConfig:
    """``[mesh.extract]``: wall markers of an SU2 mesh (path relative to the recipe file)."""

    mesh: str
    markers: tuple[str, ...]


@dataclass(frozen=True)
class AirfoilStepConfig:
    source: str
    n_points: int
    spacing: str
    te: str
    #: ``bigeometric`` end spacings (chord units) and growth ratio, stated together.
    le_spacing: float | None = None
    te_spacing: float | None = None
    spacing_ratio: float | None = None


def estimate_skin_friction(reynolds):
    """Flat-plate skin friction ``C_f = 0.026 Re**(-1/7)``."""
    return 0.026 * reynolds ** (-1.0 / 7.0)


def first_height_from_yplus(reynolds, target_yplus):
    """First cell height (chord units) for ``target_yplus``: ``y+ / (Re sqrt(C_f / 2))``."""
    return target_yplus / (reynolds * math.sqrt(estimate_skin_friction(reynolds) / 2.0))


def estimate_yplus(reynolds, first_cell_height):
    """Wall y+ of a first cell height (the inverse of :func:`first_height_from_yplus`)."""
    return (
        first_cell_height * reynolds * math.sqrt(estimate_skin_friction(reynolds) / 2.0)
    )


@dataclass(frozen=True)
class Mesh2DStepConfig:
    """``[mesh.mesh2d]``: unstructured meshing values and markers."""

    farfield_radius: float
    wall_marker: str
    farfield_marker: str
    farfield_center: tuple[float, float]
    first_cell_height: float | None = None
    growth_ratio: float | None = None
    fan_angle_deg: float | None = None
    fan_elements: int | None = None
    farfield_meshsize: float | None = None
    near_meshsize: float | None = None
    far_growth_slope: float | None = None
    wall_meshsize: float | None = None
    n_bl_layers: int | None = None
    bl_thickness: float | None = None
    #: With ``target_yplus`` and no ``first_cell_height``, the height is derived
    #: from ``C_f = 0.026 Re^-1/7``; with ``reynolds`` alone the y+ of the height is printed.
    reynolds: float | None = None
    target_yplus: float | None = None
    #: Optional wake wedge in the size field (unstructured); ``wake_length`` > 0 needs the other three.
    wake_length: float | None = None
    wake_angles_deg: tuple[float, float] | None = None
    wake_meshsize: float | None = None
    wake_stream_slope: float | None = None
    wake: dict[str, Any] | None = None
    #: Optional wall split at x = ``wall_split_xc``: alone, the wall keeps exact nodes
    #: there and stays one marker ``wall_marker``; with ``wall_aft_marker`` it is two
    #: markers, ``wall_marker`` forward of the split and ``wall_aft_marker`` from
    #: there through the TE. ``wall_aft_marker`` requires ``wall_split_xc``.
    wall_split_xc: float | None = None
    wall_aft_marker: str | None = None

    @property
    def topology_token(self):
        """The fixed ``{topology}`` token in an unstructured mesh name."""
        return "unstr"

    def wall_markers(self):
        """The wall marker names, forward group first."""
        return (
            [self.wall_marker]
            if self.wall_aft_marker is None
            else [self.wall_marker, self.wall_aft_marker]
        )

    def gmsh_kwargs(self):
        height, ratio = self.first_cell_height, self.growth_ratio
        layers = self.n_bl_layers or 1
        if self.bl_thickness is not None:
            layers, depth = 1, height
            while depth < self.bl_thickness:
                layers += 1
                depth += height * ratio ** (layers - 1)
            thickness = depth
        else:
            thickness = (
                height * layers
                if ratio == 1
                else height * (ratio**layers - 1) / (ratio - 1)
            )
        values = {
            key: getattr(self, key)
            for key in (
                "first_cell_height",
                "growth_ratio",
                "fan_angle_deg",
                "fan_elements",
                "farfield_radius",
                "farfield_meshsize",
                "near_meshsize",
                "far_growth_slope",
                "wall_marker",
                "farfield_marker",
                "farfield_center",
                "wall_meshsize",
                "wake_length",
                "wake_angles_deg",
                "wake_meshsize",
                "wake_stream_slope",
                "wall_split_xc",
                "wall_aft_marker",
            )
        }
        values.update(
            n_bl_layers=layers,
            bl_thickness=thickness,
            wall_meshsize=self.wall_meshsize or None,
            wake_length=self.wake_length or 0.0,
        )
        if self.wake is not None and self.wake.get("enabled"):
            values["wake_guide"] = self.wake
        return values


@dataclass(frozen=True)
class Mesh3DStepConfig:
    """``[mesh.mesh3d]``: half-wing geometry, sizes at level scale 1 and markers."""

    span: float
    tip: str
    farfield_radius: float
    farfield_center: tuple[float, float, float]
    wall_size: float
    le_size: float
    te_size: float
    tip_size: float
    far_size: float
    size_growth: float
    edge_band: float
    te_band: float
    te_normal_scale: float
    edge_distance: str
    level_scale: dict[str, float]
    wing_marker: str
    tip_marker: str
    symmetry_marker: str
    farfield_marker: str

    TIPS = ("revolved",)

    @property
    def markers(self):
        return (
            self.wing_marker,
            self.tip_marker,
            self.symmetry_marker,
            self.farfield_marker,
        )

    def generate_kwargs(self, level):
        if level not in self.level_scale:
            raise RecipeError(
                f"--level {level!r} is not in [mesh.mesh3d] level_scale {sorted(self.level_scale)}"
            )
        kw = {
            k: getattr(self, k)
            for k in (
                "span",
                "farfield_radius",
                "farfield_center",
                "wall_size",
                "le_size",
                "te_size",
                "tip_size",
                "far_size",
                "size_growth",
                "edge_band",
                "te_band",
                "te_normal_scale",
                "edge_distance",
                "wing_marker",
                "tip_marker",
                "symmetry_marker",
                "farfield_marker",
            )
        }
        kw["level_scale"] = float(self.level_scale[level])
        return kw


STEPS = {
    "extract": ExtractStepConfig,
    "airfoil": AirfoilStepConfig,
    "mesh2d": Mesh2DStepConfig,
    "mesh3d": Mesh3DStepConfig,
}
_PAIRS = ("wake_angles_deg",)
_INTS = ("n_points", "n_bl_layers", "fan_elements")
_OUTPUT_FIELDS = ("airfoil", "topology")
SIDECAR_SUFFIXES = (".msh", ".vtu", "_markers.vtu")


@dataclass(frozen=True)
class Resolved:
    """One step's effective values and where each came from."""

    step: str
    values: Any  # one of the STEPS dataclasses
    sources: dict[str, str] = field(
        default_factory=dict
    )  # key -> 'cli' | 'recipe[:levels.<name>]'
    recipe: str | None = None


def flag(key):
    if key == "level_scale":
        return "--level-scale <level>=<value>"
    if "." in key:
        return "recipe only"
    return "--" + key.replace("_", "-")


def load_recipe(path):
    """The ``[mesh]`` table of the recipe file ``path`` (``{}`` for ``None``).

    The file holds ``[mesh]`` tables only; ``[case]``, ``include`` and every
    other top-level key are errors.
    """
    if path is None:
        return {}
    with open(path, "rb") as stream:
        data = tomllib.load(stream)
    other = sorted(set(data) - {"mesh"})
    if other:
        raise RecipeError(
            f"{path}: a recipe file holds only [mesh] tables; remove {other} (a recipe has no [case] and no include)"
        )
    mesh = data.get("mesh", {})
    unknown = sorted(set(mesh) - set(STEPS) - {"outputs", "ffd"})
    if unknown:
        if "wing3d" in unknown:
            raise RecipeError(f"{path}: [mesh.wing3d] was retired; use [mesh.mesh3d]")
        raise RecipeError(f"{path}: unknown recipe step(s) {unknown}")
    if "topology" in mesh.get("mesh2d", {}) or "cgrid" in mesh.get("mesh2d", {}):
        raise RecipeError(
            f"{path}: [mesh.mesh2d] C-grid and topology keys were retired; use unstructured mesh2d"
        )
    return mesh


def recipe_dir(path):
    """Directory that every relative path in the recipe file ``path`` resolves against."""
    return os.path.dirname(os.path.abspath(path))


def levels(recipe, steps=None):
    """Level names declared by ``[mesh.<step>.levels.*]`` tables, in recipe order."""
    names = []
    for step, table in recipe.items():
        if step in STEPS and (steps is None or step in steps):
            names += [n for n in table.get("levels", {}) if n not in names]
    return names


def _level_table(step, table, level, recipe_path):
    """``table`` with ``levels.<level>`` merged over it (nested tables merge per key)."""
    table = dict(table)
    tables = table.pop("levels", {})
    if level is None or not tables:
        return table
    if level not in tables:
        raise RecipeError(
            f"{recipe_path}: --level {level!r} is not in [mesh.{step}.levels] {sorted(tables)}"
        )
    for key, value in tables[level].items():
        if isinstance(value, dict) and isinstance(table.get(key), dict):
            table[key] = {**table[key], **value}
        else:
            table[key] = value
    return table


def output_path(recipe, recipe_path, kind, level=None, base_dir=None, topology=None):
    """The file ``[mesh.outputs] <kind>`` names, relative to ``base_dir`` (the recipe's directory).

    Patterns take ``{airfoil}`` and ``{topology}`` from ``[mesh.outputs]``,
    ``{level}`` from the run and ``{nodes}`` after the mesh is written. The mesh2d step names
    the topology (``topology`` = ``Mesh2DStepConfig.topology_token``), so ``[mesh.outputs]``
    holds no ``topology`` for a recipe that runs it; ``mesh3d`` keeps its own. E.g.
    ``mesh = "{airfoil}_{topology}_{level}_n{nodes}.su2"``. ``{nodes}`` and
    ``{wall}`` stay in the returned path; :func:`name_written_mesh` fills them.
    """
    outputs = recipe.get("outputs", {})
    if kind not in outputs:
        raise RecipeError(
            f"{recipe_path}: [mesh.outputs] {kind} names the file this step writes; the recipe owns the names"
        )
    fields = {k: v for k, v in outputs.items() if k in _OUTPUT_FIELDS}
    if recipe.get("mesh2d", {}).get("enabled") is True or topology is not None:
        if "topology" in outputs:
            raise RecipeError(
                f"{recipe_path}: [mesh.outputs] topology must go: the mesh2d step names the topology "
                f"(the unstructured token is fixed), and the mesh name takes its token"
            )
        if topology is not None:
            fields["topology"] = topology
    try:
        name = outputs[kind].format(
            level=level, nodes="{nodes}", wall="{wall}", **fields
        )
    except KeyError as exc:
        raise RecipeError(
            f"{recipe_path}: [mesh.outputs] {kind} uses {exc}, which is none of airfoil, topology, level, nodes, wall"
        ) from None
    if "{level}" in outputs[kind] and level is None:
        raise RecipeError(f"{recipe_path}: [mesh.outputs] {kind} needs --level")
    base = base_dir or recipe_dir(recipe_path)
    return os.path.normpath(os.path.join(base, name))


def nodes_token(npoin):
    """``NPOIN`` in thousands, rounded half up, with a ``k`` suffix (6549 -> ``7k``)."""
    return f"{int(npoin / 1000 + 0.5)}k"


def wall_token(n_wall):
    """Wall-node token: exact below 10000, else thousands rounded half up (16356 -> ``w16k``)."""
    return f"w{n_wall}" if n_wall < 10000 else f"w{int(n_wall / 1000 + 0.5)}k"


def pending_path(pattern):
    """``pattern`` with ``{nodes}`` and ``{wall}`` replaced by a placeholder: where a step writes first."""
    return pattern.replace("{nodes}", "pending").replace("{wall}", "pending")


def name_written_mesh(written, pattern, wall_markers, level=None):
    """Rename the mesh ``written`` (and its sidecars) to ``pattern`` filled from the file.

    ``pattern`` is an :func:`output_path` result that may contain ``{nodes}``
    (``NPOIN`` as ``<k>k``) and ``{wall}`` (the :func:`wall_token`); both are
    read from the written ``.su2``, counting the distinct nodes of
    ``wall_markers``. A given ``level`` must equal the measured wall token,
    because the level key is that token. Returns the final path.
    """
    from .su2_file import scan_mesh

    _, npoin, markers, _ = scan_mesh(written)
    missing = [m for m in wall_markers if m not in markers]
    if missing:
        raise RecipeError(
            f"{written}: wall marker(s) {missing} not in the mesh {sorted(markers)}"
        )
    wall = wall_token(len({n for m in wall_markers for n in markers[m]}))
    if level is not None and level != wall:
        raise RecipeError(
            f"level {level!r}: the written mesh has wall token {wall!r}; rename the level to {wall}"
        )
    final = pattern.replace("{nodes}", nodes_token(npoin)).replace("{wall}", wall)
    if final == written:
        return final
    stem, final_stem = os.path.splitext(written)[0], os.path.splitext(final)[0]
    os.replace(written, final)
    for suffix in SIDECAR_SUFFIXES:
        if os.path.isfile(stem + suffix):
            os.replace(stem + suffix, final_stem + suffix)
    return final


def resolve(step, recipe_path, cli, enable=False, level=None):
    """Merge ``cli`` (flag values; ``None`` = not given) over the recipe step.

    ``level`` selects ``[mesh.<step>.levels.<level>]``, which sits between
    the CLI and the step table. Raises :class:`RecipeError` when the step is
    off, a key or level is unknown, or an enabled step leaves a value it reads
    unset.
    """
    cls = STEPS[step]
    raw = load_recipe(recipe_path).get(step, {})
    level_keys = set(raw.get("levels", {}).get(level, {})) if level else set()
    table = _level_table(step, raw, level, recipe_path)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(table) - known - {"enabled", "quality", "attempts"})
    if unknown:
        if step == "mesh2d" and ("topology" in unknown or "cgrid" in unknown):
            raise RecipeError(
                "[mesh.mesh2d] C-grid and topology keys were retired; use the unstructured mesh2d step"
            )
        raise RecipeError(
            f"[mesh.{step}] unknown key(s) {unknown}; allowed: {sorted(known)}"
        )
    on = table.get("enabled") is True or enable
    if not on:
        raise RecipeError(
            f"[mesh.{step}] is not enabled: set enabled = true in the recipe"
        )
    merged, sources = {}, {}
    for key in known:
        if cli.get(key) is not None:
            merged[key], sources[key] = cli[key], "cli"
            if isinstance(cli[key], dict) and isinstance(table.get(key), dict):
                merged[key] = {**table[key], **cli[key]}  # CLI per key over the recipe
        elif key in table:
            merged[key] = table[key]
            sources[key] = f"recipe:levels.{level}" if key in level_keys else "recipe"
    if step == "mesh2d":
        _derive_first_height(merged, sources)
    required = {
        "extract": ("mesh", "markers"),
        "airfoil": ("source", "n_points", "spacing", "te"),
        "mesh2d": (
            "first_cell_height",
            "growth_ratio",
            "fan_angle_deg",
            "fan_elements",
            "farfield_radius",
            "farfield_meshsize",
            "near_meshsize",
            "far_growth_slope",
            "wall_meshsize",
            "wall_marker",
            "farfield_marker",
            "farfield_center",
        ),
        "mesh3d": (
            "span",
            "tip",
            "farfield_radius",
            "farfield_center",
            "wall_size",
            "le_size",
            "te_size",
            "tip_size",
            "far_size",
            "size_growth",
            "edge_band",
            "te_band",
            "te_normal_scale",
            "edge_distance",
            "level_scale",
            "wing_marker",
            "tip_marker",
            "symmetry_marker",
            "farfield_marker",
        ),
    }[step]
    gaps = [key for key in required if merged.get(key) is None]
    if (
        step == "mesh2d"
        and merged.get("bl_thickness") is None
        and merged.get("n_bl_layers") is None
    ):
        gaps.append("bl_thickness or n_bl_layers")
    if gaps:
        raise RecipeError(f"[mesh.{step}] missing values: {gaps}")
    for key in _PAIRS:
        if merged.get(key) is not None:
            pair = tuple(float(v) for v in merged[key])
            if len(pair) != 2 or not pair[0] < pair[1]:
                raise RecipeError(
                    f"[mesh.{step}] {key} must be [low, high] with low < high; got {merged[key]!r}"
                )
            merged[key] = pair
    for key in (
        "le_spacing",
        "te_spacing",
        "spacing_ratio",
        "wake_length",
        "wake_meshsize",
        "wake_stream_slope",
    ):
        if merged.get(key) is not None:
            merged[key] = float(merged[key])
    for key in _INTS:
        if merged.get(key) is not None:
            merged[key] = int(merged[key])
    if step == "extract":
        markers = merged["markers"]
        merged["markers"] = (markers,) if isinstance(markers, str) else tuple(markers)
    if step == "airfoil":
        given = [
            k
            for k in ("le_spacing", "te_spacing", "spacing_ratio")
            if merged.get(k) is not None
        ]
        if merged["spacing"] != "bigeometric" and given:
            raise RecipeError(
                f'[mesh.airfoil] {given} apply to spacing = "bigeometric" only: the '
                f"other spacings (cosine, conical, polynomial) have no end-spacing "
                f"or ratio parameters, so {merged['spacing']!r} would ignore them"
            )
        if merged["spacing"] == "bigeometric" and given:
            if len(given) < 3:
                raise RecipeError(
                    f"[mesh.airfoil] le_spacing, te_spacing and spacing_ratio are "
                    f"stated together; missing "
                    f"{sorted({'le_spacing', 'te_spacing', 'spacing_ratio'} - set(given))}"
                )
            if not (
                merged["le_spacing"] > 0
                and merged["te_spacing"] > 0
                and merged["spacing_ratio"] > 1
            ):
                raise RecipeError(
                    "[mesh.airfoil] le_spacing and te_spacing must be > 0 and spacing_ratio > 1"
                )
    if step == "mesh2d":
        if merged.get("wake") is not None:
            guide = dict(merged["wake"])
            if (merged.get("wake_length") or 0) > 0:
                raise RecipeError(
                    "[mesh.mesh2d.wake] cannot be combined with wake_length > 0"
                )
            allowed = {
                "enabled",
                "mode",
                "alpha_deg",
                "length",
                "turn_length",
                "cells_across",
                "spread",
                "b_te",
                "layers_length",
                "min_cells_across",
            }
            extra = sorted(set(guide) - allowed)
            if extra:
                raise RecipeError(f"[mesh.mesh2d.wake] unknown key(s) {extra}")
            if not isinstance(guide.get("enabled", False), bool):
                raise RecipeError("[mesh.mesh2d.wake] enabled must be a boolean")
            guide.setdefault("enabled", False)
            if guide["enabled"]:
                guide.setdefault("mode", "isotropic")
                guide.setdefault("turn_length", 1.0)
                guide.setdefault("cells_across", 20)
                guide.setdefault("spread", 0.05)
                if guide["mode"] != "isotropic":
                    raise RecipeError(
                        "[mesh.mesh2d.wake] only mode = 'isotropic' is supported"
                    )
                if "alpha_deg" not in guide or "length" not in guide:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] alpha_deg and length are required"
                    )
                if guide.get("b_te") is None and merged.get("reynolds") is None:
                    raise RecipeError("[mesh.mesh2d.wake] reynolds or b_te is required")
                guide["reynolds"] = merged.get("reynolds")
                for key in ("alpha_deg", "length", "turn_length", "spread", "b_te"):
                    if guide.get(key) is not None:
                        guide[key] = float(guide[key])
                if not math.isfinite(guide["alpha_deg"]):
                    raise RecipeError("[mesh.mesh2d.wake] alpha_deg must be finite")
                if any(
                    not math.isfinite(guide[k]) or guide[k] <= 0
                    for k in ("length", "turn_length")
                ):
                    raise RecipeError(
                        "[mesh.mesh2d.wake] length and turn_length must be finite and > 0"
                    )
                if guide["turn_length"] > guide["length"]:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] turn_length must be <= length"
                    )
                if not math.isfinite(guide["spread"]) or guide["spread"] < 0:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] spread must be finite and >= 0"
                    )
                if guide.get("b_te") is not None and (
                    not math.isfinite(guide["b_te"]) or guide["b_te"] <= 0
                ):
                    raise RecipeError("[mesh.mesh2d.wake] b_te must be finite and > 0")
                if type(guide["cells_across"]) is not int or guide["cells_across"] < 1:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] cells_across must be an integer >= 1"
                    )
                slope = (
                    merged["far_growth_slope"] * (1 + guide["spread"])
                    + 2 * guide["spread"] / guide["cells_across"]
                )
                if slope > 1:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] size gradient exceeds 1; reduce far_growth_slope or spread"
                    )
                if "layers_length" in guide or "min_cells_across" in guide:
                    raise RecipeError(
                        "[mesh.mesh2d.wake] layers_length and min_cells_across are not supported in isotropic mode"
                    )
            merged["wake"] = guide
        if (merged.get("wake_length") or 0) > 0:
            gaps = [
                k
                for k in ("wake_angles_deg", "wake_meshsize", "wake_stream_slope")
                if merged.get(k) is None
            ]
            if gaps:
                raise RecipeError(f"[mesh.mesh2d] wake_length > 0 also needs {gaps}")
        merged["farfield_center"] = tuple(float(v) for v in merged["farfield_center"])
        split_x, aft = merged.get("wall_split_xc"), merged.get("wall_aft_marker")
        if aft is not None and split_x is None:
            raise RecipeError("[mesh.mesh2d] wall_aft_marker requires wall_split_xc")
        if split_x is not None:
            try:
                split_x = float(split_x)
            except TypeError, ValueError:
                raise RecipeError(
                    f"[mesh.mesh2d] wall_split_xc = {split_x!r} is not a number"
                ) from None
            if not (math.isfinite(split_x) and 0.0 < split_x < 1.0):
                raise RecipeError(
                    f"[mesh.mesh2d] wall_split_xc = {split_x} must be finite and in (0, 1)"
                )
            if aft is not None:
                if not isinstance(aft, str) or not aft.strip():
                    raise RecipeError(
                        "[mesh.mesh2d] wall_aft_marker must be a nonempty name"
                    )
                if aft in (merged["wall_marker"], merged["farfield_marker"]):
                    raise RecipeError(
                        f"[mesh.mesh2d] wall_aft_marker = {aft!r} must differ from wall_marker and farfield_marker"
                    )
            merged["wall_split_xc"] = float(split_x)
        if merged["first_cell_height"] <= 0 or merged["growth_ratio"] < 1:
            raise RecipeError(
                "first_cell_height must be positive and growth_ratio >= 1"
            )
        return Resolved(step, cls(**merged), sources, recipe_path)
    if step == "mesh3d":
        merged["farfield_center"] = tuple(float(v) for v in merged["farfield_center"])
        if len(merged["farfield_center"]) != 3:
            raise RecipeError("[mesh.mesh3d] farfield_center is [x, y, z]")
        from .mesh3d import EDGE_DISTANCES

        if merged["edge_distance"] not in EDGE_DISTANCES:
            raise RecipeError(
                f"[mesh.mesh3d] edge_distance={merged['edge_distance']!r} must be one of {list(EDGE_DISTANCES)}"
            )
        if merged["tip"] not in Mesh3DStepConfig.TIPS:
            raise RecipeError(
                f"[mesh.mesh3d] tip={merged['tip']!r} must be one of {list(Mesh3DStepConfig.TIPS)}"
            )
        sizes = (
            "span",
            "farfield_radius",
            "wall_size",
            "le_size",
            "te_size",
            "tip_size",
            "far_size",
            "size_growth",
            "edge_band",
            "te_band",
            "te_normal_scale",
        )
        bad = [k for k in sizes if not float(merged[k]) > 0.0]
        bad += [
            f"level_scale.{k}"
            for k, v in merged["level_scale"].items()
            if not float(v) > 0.0
        ]
        if bad:
            raise RecipeError(f"[mesh.mesh3d] {bad} must be > 0")
        if not merged["wall_size"] <= merged["far_size"]:
            raise RecipeError("[mesh.mesh3d] wall_size must not exceed far_size")
        if merged["te_band"] < merged["edge_band"]:
            raise RecipeError("[mesh.mesh3d] te_band must be >= edge_band")
        return Resolved(step, cls(**merged), sources, recipe_path)
    return Resolved(step, cls(**merged), sources, recipe_path)


def _derive_first_height(merged, sources):
    """First cell height from ``reynolds`` and ``target_yplus`` when it is not stated (an explicit one wins)."""
    re, yp = merged.get("reynolds"), merged.get("target_yplus")
    for key, value in (("reynolds", re), ("target_yplus", yp)):
        if value is not None and not float(value) > 0.0:
            raise RecipeError(f"[mesh.mesh2d] {key} = {value} must be > 0")
    if re is not None:
        merged["reynolds"] = float(re)
    if yp is not None:
        merged["target_yplus"] = float(yp)
    if re is not None and yp is not None and merged.get("first_cell_height") is None:
        merged["first_cell_height"] = first_height_from_yplus(float(re), float(yp))
        sources["first_cell_height"] = "derived from reynolds and target_yplus"


def sha256(path):
    """Hex SHA-256 of a file; the run directory records it for its seed meshes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
