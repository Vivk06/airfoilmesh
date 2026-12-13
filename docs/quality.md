# Quality reports

Scope: measurements written beside a generated `.su2` mesh. Status: Stage 5 candidate. Source of truth: `airfoilmesh.inspection::inspect_mesh`.

`*.quality.json` contains counts, markers, signed area or volume statistics, inversions, degeneracy, aspect ratio and skewness summaries, orientation and conformity, boundary-layer measurements when a 2D wall has quad columns, and symmetry deviation for a 3D half model. `*.quality.txt` contains the same values for reading at a terminal. Lengths use the input mesh units; areas and volumes use their squared and cubed units. Angles use degrees. `invalid_geometry` is prominent, but no numeric quality threshold gates the output.
