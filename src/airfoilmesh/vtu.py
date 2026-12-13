"""Write mesh-only VTU views."""

from xml.sax.saxutils import quoteattr

import numpy as np


def _fmt_array(arr, nc):
    """Format array values for ASCII VTK XML output."""
    flat = arr.ravel()
    lines = []
    per_line = max(nc, 6)
    fmt = (
        (lambda v: str(int(v))) if flat.dtype.kind in "iu" else (lambda v: f"{v:.10g}")
    )
    for i in range(0, len(flat), per_line):
        chunk = flat[i : i + per_line]
        lines.append(" ".join(fmt(v) for v in chunk))
    return "\n".join(lines)


def _typed_array(name, arr):
    """``<DataArray>`` lines of one named array; integers stay Int32 so ParaView
    treats them as ids rather than a continuous field.
    """
    arr = np.asarray(arr)
    nc = arr.shape[1] if arr.ndim == 2 else 1
    kind = "Int32" if arr.dtype.kind in "iu" else "Float64"
    return [
        f'<DataArray type="{kind}" Name={quoteattr(str(name))} NumberOfComponents="{nc}" format="ascii">',
        _fmt_array(arr, nc),
        "</DataArray>",
    ]


def _write_vtk_xml(
    path,
    vtk_type,
    points,
    connectivity_block,
    point_data=None,
    n_cells=0,
    cell_data=None,
    field_data=None,
):
    """Write an ASCII VTK XML file.

    ``cell_data`` maps a name to one value per cell. ``field_data`` maps a name
    to a small array that belongs to the whole file (for example a legend).
    """
    npts = len(points)
    nc_pts = points.shape[1] if points.ndim == 2 else 3
    lines = [
        '<?xml version="1.0"?>',
        f'<VTKFile type="{vtk_type}" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        f"<{vtk_type}>",
    ]
    if field_data:
        lines.append("<FieldData>")
        for name, arr in field_data.items():
            lines.extend(_typed_array(name, np.atleast_1d(arr)))
        lines.append("</FieldData>")
    lines += [
        f'<Piece NumberOfPoints="{npts}" NumberOfCells="{n_cells}">',
        "<Points>",
        f'<DataArray type="Float64" NumberOfComponents="{nc_pts}" format="ascii">',
        _fmt_array(points, nc_pts),
        "</DataArray>",
        "</Points>",
    ]
    if point_data:
        lines.append("<PointData>")
        for name, arr in point_data.items():
            arr = np.asarray(arr)
            nc = arr.shape[1] if arr.ndim == 2 else 1
            lines.append(
                f'<DataArray type="Float64" Name="{name}" NumberOfComponents="{nc}" format="ascii">'
            )
            lines.append(_fmt_array(arr, nc))
            lines.append("</DataArray>")
        lines.append("</PointData>")
    if cell_data:
        lines.append("<CellData>")
        for name, arr in cell_data.items():
            lines.extend(_typed_array(name, arr))
        lines.append("</CellData>")

    lines.append(connectivity_block)

    lines.extend(
        [
            "</Piece>",
            f"</{vtk_type}>",
            "</VTKFile>",
        ]
    )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def write_unstructured(
    path, points, cells, cell_types, point_data=None, cell_data=None, field_data=None
):
    """Write an ASCII VTU (UnstructuredGrid) file."""
    points = np.asarray(points, dtype=float)
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    if points.shape[1] == 2:
        points = np.column_stack([points, np.zeros(len(points))])

    ncells = len(cells)
    conn_parts = []
    offsets = []
    running = 0
    for cell in cells:
        cell = np.asarray(cell)
        running += len(cell)
        offsets.append(running)
        conn_parts.append(" ".join(str(int(v)) for v in cell))

    cell_types = np.asarray(cell_types, dtype=int)
    block = [
        "<Cells>",
        '<DataArray type="Int64" Name="connectivity" format="ascii">',
        "\n".join(conn_parts),
        "</DataArray>",
        '<DataArray type="Int64" Name="offsets" format="ascii">',
        " ".join(str(o) for o in offsets),
        "</DataArray>",
        '<DataArray type="Int64" Name="types" format="ascii">',
        " ".join(str(int(t)) for t in cell_types),
        "</DataArray>",
        "</Cells>",
    ]

    _write_vtk_xml(
        path,
        "UnstructuredGrid",
        points,
        "\n".join(block),
        point_data,
        n_cells=ncells,
        cell_data=cell_data,
        field_data=field_data,
    )
