# Examples

Use a recipe from a case as input without copying its case data into this package:

```sh
airfoilmesh generate --recipe /path/to/naca0012_unstr_mesh_recipe.toml --level w128 --output-dir /tmp/airfoilmesh-example
airfoilmesh inspect /tmp/airfoilmesh-example/naca0012_unstr_w128_n7k.su2 --wall airfoil
```
