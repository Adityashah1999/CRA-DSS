import unittest

from cra_dss.evaluation.splits import split_for_target_year


class TargetYearSplitTests(unittest.TestCase):
    def test_train_years_include_both_boundaries(self):
        for year in range(1991, 2013):
            with self.subTest(year=year):
                self.assertEqual(split_for_target_year(year), "train")

    def test_validation_years_include_both_boundaries(self):
        for year in range(2014, 2019):
            with self.subTest(year=year):
                self.assertEqual(split_for_target_year(year), "validation")

    def test_held_out_years_include_both_boundaries(self):
        for year in range(2020, 2026):
            with self.subTest(year=year):
                self.assertEqual(split_for_target_year(year), "test")

    def test_release_buffer_years_are_excluded(self):
        for year in (2013, 2019):
            with self.subTest(year=year):
                self.assertIsNone(split_for_target_year(year))

    def test_years_outside_the_baseline_are_excluded(self):
        for year in (1989, 1990, 2026, 2027):
            with self.subTest(year=year):
                self.assertIsNone(split_for_target_year(year))
