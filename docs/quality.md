# Quality reports

Scope: measurements that `airfoilmesh` writes beside a generated `.su2` mesh. Status: current. Source of truth: `airfoilmesh.inspection::inspect_mesh`.

`*.quality.json` contains counts, markers, signed area or volume statistics, inversions, degeneracy, aspect ratio and skewness summaries, orientation and conformity, boundary-layer measurements when a 2D wall has quad columns, and symmetry deviation for a 3D half model. `*.quality.txt` contains the same values for reading at a terminal. Lengths use the input mesh units; areas and volumes use their squared and cubed units. Angles use degrees. The report sets `invalid_geometry` for inverted or degenerate cells. The calling case applies its own numeric limits.
