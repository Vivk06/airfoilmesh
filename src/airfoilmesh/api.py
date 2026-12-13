"""Standalone geometry preparation and mesh generation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .airfoil import (
    download_coordinates,
    format_coordinates,
    parse_coordinates,
    provenance_text,
    read_dat,
    read_surface,
    repanel,
    selig_from_mesh,
    write_selig,
    write_starter_recipe,
)
from .inspection import inspect_mesh, write_report
from .mesh2d import remesh_airfoil
from .mesh3d import generate as generate_wing
from .recipe import (
    load_recipe,
    name_written_mesh,
    output_path,
    pending_path,
    recipe_dir,
    resolve,
)


def prepare_airfoil(recipe, output, *, level=None, geometry=None):
    """Prepare one Selig section using the recipe's airfoil settings."""
    recipe = Path(recipe).resolve()
    settings = resolve("airfoil", str(recipe), {}, level=level).values
    source = str(geometry) if geometry is not None else settings.source
    base = Path.cwd() if geometry else recipe_dir(str(recipe))
    coords = repanel(
        read_surface(source, base_dir=str(base)),
        settings.n_points,
        settings.spacing,
        settings.te,
        le_spacing=settings.le_spacing,
        te_spacing=settings.te_spacing,
        spacing_ratio=settings.spacing_ratio,
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_selig(str(output), coords)
    return output


def generate_mesh(
    geometry=None, recipe=None, output_dir=None, *, level=None, threads=0
):
    """Generate one recipe level; return paths, settings and quality measurements."""
    if recipe is None or output_dir is None:
        raise ValueError("recipe and output_dir are required")
    recipe = Path(recipe).resolve()
    raw = load_recipe(str(recipe))
    levels = list(raw.get("airfoil", {}).get("levels", {}))
    if level is None:
        levels = levels or list(raw.get("mesh3d", {}).get("level_scale", {}))
        level = levels[0] if levels else None
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    surface = (
        output_dir / Path(output_path(raw, str(recipe), "surface", level)).name
        if "surface" in raw.get("outputs", {})
        else output_dir / f"surface_{level or 'base'}.dat"
    )
    if raw.get("extract", {}).get("enabled") and geometry is None:
        extract = resolve("extract", str(recipe), {}, level=level).values
        source = Path(recipe_dir(str(recipe))) / extract.mesh
        extracted = (
            output_dir / Path(output_path(raw, str(recipe), "extract", level)).name
            if "extract" in raw.get("outputs", {})
            else output_dir / "extracted.dat"
        )
        Path(extracted).parent.mkdir(parents=True, exist_ok=True)
        write_selig(extracted, selig_from_mesh(str(source), extract.markers))
        geometry = extracted
    if raw.get("airfoil", {}).get("enabled"):
        prepare_airfoil(recipe, surface, level=level, geometry=geometry)
    else:
        surface = (
            Path(geometry)
            if geometry is not None
            else Path(output_path(raw, str(recipe), "surface", level))
        )
        if not surface.is_file():
            raise FileNotFoundError(f"existing surface not found: {surface}")
    step_name = "mesh3d" if raw.get("mesh3d", {}).get("enabled") else "mesh2d"
    settings = resolve(
        step_name, str(recipe), {}, level=level if step_name == "mesh2d" else None
    ).values
    pattern = str(
        output_dir
        / Path(
            output_path(
                raw,
                str(recipe),
                "mesh",
                level,
                topology="unstr" if step_name == "mesh2d" else None,
            )
        ).name
    )
    pending = Path(pending_path(pattern))
    pending.parent.mkdir(parents=True, exist_ok=True)
    section = read_dat(surface)
    if step_name == "mesh2d":
        sharp = bool(np.array_equal(section[0], section[-1]))
        if sharp:
            section = section[:-1]
        remesh_airfoil(
            section,
            str(pending),
            np.arange(len(section)),
            sharp_te=sharp,
            **settings.gmsh_kwargs(),
        )
        walls = settings.wall_markers()
    else:
        generate_wing(
            section, str(pending), threads=threads, **settings.generate_kwargs(level)
        )
        walls = (settings.wing_marker, settings.tip_marker)
    mesh = Path(name_written_mesh(str(pending), pattern, walls))
    report = inspect_mesh(
        mesh,
        wall_markers=walls,
        symmetry_marker=getattr(settings, "symmetry_marker", "SYMMETRY"),
        farfield_marker=settings.farfield_marker,
    )
    report_paths = write_report(report, mesh.with_suffix(".quality"))
    return {
        "surface": str(surface),
        "mesh": str(mesh),
        "report_json": str(report_paths[0]),
        "report_text": str(report_paths[1]),
        "measurements": report,
        "level": level,
    }


def fetch_airfoil(name, output_dir, *, starter_recipe=False):
    """Intake one UIUC/Selig section with its raw-source provenance."""
    output_dir = Path(output_dir)
    data = output_dir / f"{name}.dat"
    provenance = output_dir / f"{name}.provenance.txt"
    recipe = output_dir / f"{name}_unstr_mesh_recipe.toml"
    paths = (data, provenance, recipe) if starter_recipe else (data, provenance)
    if any(path.exists() for path in paths):
        raise FileExistsError(
            f"refusing to overwrite {next(path for path in paths if path.exists())}"
        )
    raw, url = download_coordinates(name)
    title, rows, fmt = parse_coordinates(raw)
    now = datetime.now(UTC)
    output_dir.mkdir(parents=True, exist_ok=True)
    data.write_text(format_coordinates(title, rows))
    provenance.write_text(provenance_text(url, raw, fmt, rows, now))
    if starter_recipe:
        command = f"airfoilmesh airfoil --fetch {name} --output-dir {output_dir} --starter-recipe"
        write_starter_recipe(
            str(recipe), name, url, now.strftime("%Y-%m-%d"), rows, command
        )
    return {
        "surface": str(data),
        "provenance": str(provenance),
        "recipe": str(recipe) if starter_recipe else None,
    }
