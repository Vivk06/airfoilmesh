# Provenance

Scope: source and dependency provenance for independent airfoil and mesh preparation.
Status: current. Source of truth: this file and `pyproject.toml`.

The `airfoil.py`, `mesh2d.py`, `mesh3d.py`, `recipe.py`, `quality.py`, `su2_file.py`, and `vtu.py` modules adapt portions of `mdao-su2-dev` at parent revision `14bd33d9f1b2f440ff793976a6b34820bde43219`. The source paths are `src/mdao_su2/geometry/airfoil.py`, `src/mdao_su2/mesh/{mesh2d,mesh3d,mesh_recipe,mesh_quality,su2_mesh_file}.py`, and `src/mdao_su2/vtk_xml_io.py`. Runtime mesh deformation, solver coupling, FFD and threshold admission code remain in the parent. `api.py`, `cli.py` and `inspection.py` provide the standalone interface and reporting.

The parent has no root license. The owner confirmed on 2026-12-13 that they own the copied code and authorize redistribution under the included MIT license. `pyproject.toml` declares NumPy, SciPy, gmsh and preFoil as runtime dependencies. The package does not copy their code. preFoil is Apache-2.0 ([source](https://github.com/mdolab/prefoil/blob/main/LICENSE)); Gmsh is GPL-2.0-or-later with its stated exception ([source](https://gmsh.info/LICENSE.txt)). A private source release does not bundle the Gmsh binary. Review the Gmsh terms before any public or combined binary distribution. No SU2 source, parent case input, or external airfoil data is packaged.
