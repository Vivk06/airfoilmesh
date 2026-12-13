# airfoilmesh

Scope: airfoil intake, mesh generation, conversion and quality measurement.
Status: released. Source of truth: the Python interface and `airfoilmesh --help`.

We verified this release on Python 3.14. We have not tested older Python versions. Install with `python -m pip install .` in an isolated environment. For development use `python -m pip install -e .`.

```python
from airfoilmesh import generate_mesh

result = generate_mesh(
    geometry="naca0012.dat",
    recipe="naca0012_unstr_mesh_recipe.toml",
    output_dir="generated_mesh/",
)
print(result["mesh"], result["report_json"])
```

`generate_mesh` reads the recipe from its own directory and resolves relative source paths there. `output_dir` receives the generated surface, mesh and `.quality.json`/`.quality.txt` reports. `level` selects a named recipe level. Without `level`, the generator selects the first declared level. A recipe with `[mesh.mesh3d]` generates a half-wing and accepts its section, span, markers and symmetry settings from the recipe.

```text
airfoilmesh airfoil --recipe RECIPE --level LEVEL --output SURFACE
airfoilmesh generate --recipe RECIPE --level LEVEL --output-dir DIRECTORY
airfoilmesh inspect MESH --wall MARKER --report-prefix PREFIX
airfoilmesh convert MESH --output VIEW.vtu
airfoilmesh view MESH --output VIEW.vtu
```

`inspect` reports measurements and flags inverted or degenerate cells. The caller applies case limits when admitting a mesh; generation does not retry against those limits.

## Development checks

Run `ruff check --no-cache .`, `ruff format --check --no-cache .` and
`PYTHONPATH=src python -m unittest discover -s tests` from the checkout.
