# airfoilmesh

Scope: standalone airfoil intake, mesh generation, conversion and quality measurement. Status: Stage 5 candidate. The Python interface and CLI are the source of truth.

Python 3.14 is the minimum verified for this release; a lower standalone minimum has not been tested. Install with `python -m pip install .` in an isolated environment. For development use `python -m pip install -e .`.

```python
from airfoilmesh import generate_mesh

result = generate_mesh(
    geometry="naca0012.dat",
    recipe="naca0012_unstr_mesh_recipe.toml",
    output_dir="generated_mesh/",
)
print(result["mesh"], result["report_json"])
```

The recipe is read from its own directory; its relative source paths resolve there. `output_dir` receives the generated surface, mesh and `.quality.json`/`.quality.txt` reports. `level` selects a named recipe level. If omitted, the first declared level is used. A recipe with `[mesh.mesh3d]` generates a half-wing and accepts its section, span, markers and symmetry settings from the recipe.

```text
airfoilmesh airfoil --recipe RECIPE --level LEVEL --output SURFACE
airfoilmesh generate --recipe RECIPE --level LEVEL --output-dir DIRECTORY
airfoilmesh inspect MESH --wall MARKER --report-prefix PREFIX
airfoilmesh convert MESH --output VIEW.vtu
airfoilmesh view MESH --output VIEW.vtu
```

`inspect` reports measurements and flags inverted or degenerate geometry. It makes no quality admission decision and does not retry generation. Case limits and solver admission remain in the owning case until parent policy migration.
