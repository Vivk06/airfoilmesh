"""Analytic signed geometry checks for reusable reports."""

import tempfile
import unittest
from pathlib import Path

from airfoilmesh.inspection import inspect_mesh


def write_triangle(path, nodes):
    path.write_text(
        "NDIME= 2\nNELEM= 1\n5 "
        + " ".join(str(v) for v in nodes)
        + " 0\nNPOIN= 3\n0 0 0\n1 0 1\n0 1 2\nNMARK= 1\n"
        "MARKER_TAG= AIRFOIL\nMARKER_ELEMS= 1\n3 0 1\n"
    )


def write_quad(path, nodes):
    path.write_text(
        "NDIME= 2\nNELEM= 1\n9 "
        + " ".join(str(v) for v in nodes)
        + " 0\nNPOIN= 4\n0 0 0\n1 0 1\n1 1 2\n0 1 3\nNMARK= 1\n"
        "MARKER_TAG= AIRFOIL\nMARKER_ELEMS= 1\n3 0 1\n"
    )


def write_tetrahedron(path, nodes):
    path.write_text(
        "NDIME= 3\nNELEM= 1\n10 "
        + " ".join(str(v) for v in nodes)
        + " 0\nNPOIN= 4\n0 0 0 0\n1 0 0 1\n0 1 0 2\n0 0 1 3\nNMARK= 1\n"
        "MARKER_TAG= WING\nMARKER_ELEMS= 1\n5 0 1 2\n"
    )


class InspectionTest(unittest.TestCase):
    def test_signed_triangle_orientation_and_collapse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.su2"
            for nodes, sign in (((0, 1, 2), 1), ((0, 2, 1), -1), ((0, 1, 1), 0)):
                write_triangle(path, nodes)
                report = inspect_mesh(path)
                area = report["signed_area"]["min"]
                self.assertEqual((area > 0) - (area < 0), sign)
                self.assertEqual(report["invalid_geometry"], sign <= 0)

    def test_signed_quad_orientation_and_collapse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.su2"
            for nodes, sign, invalid in (
                ((0, 1, 2, 3), 1, False),
                ((0, 3, 2, 1), -1, True),
                ((0, 1, 1, 3), 1, True),
                ((0, 1, 1, 0), 0, True),
            ):
                write_quad(path, nodes)
                report = inspect_mesh(path)
                area = report["signed_area"]["min"]
                self.assertEqual((area > 0) - (area < 0), sign)
                self.assertEqual(report["invalid_geometry"], invalid)

    def test_signed_tet_orientation_and_collapse(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mesh.su2"
            for nodes, sign in (
                ((0, 1, 2, 3), 1),
                ((0, 2, 1, 3), -1),
                ((0, 1, 2, 2), 0),
            ):
                write_tetrahedron(path, nodes)
                report = inspect_mesh(path, wall_markers="WING")
                volume = report["signed_tet_volume"]["min"]
                self.assertEqual((volume > 0) - (volume < 0), sign)
                self.assertEqual(report["invalid_geometry"], sign <= 0)


if __name__ == "__main__":
    unittest.main()
