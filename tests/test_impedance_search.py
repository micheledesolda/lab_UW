import unittest

from lab_uw.inversion.candidates import material_candidates


class ImpedanceSearchGridTests(unittest.TestCase):
    def test_cartesian_grid_contains_every_material_combination(self):
        candidates = material_candidates(
            [0.18, 0.20], [0.0004, 0.0008], [2.0, 2.5, 3.0]
        )
        self.assertEqual(len(candidates), 12)
        self.assertIn((0.18, 0.0004, 2.0), candidates)
        self.assertIn((0.20, 0.0008, 3.0), candidates)

    def test_negative_damping_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "damping"):
            material_candidates([0.19], [-0.001], [2.5])


if __name__ == "__main__":
    unittest.main()
