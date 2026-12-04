"""Structural tests using small in-memory fixtures, independent of provider files."""

import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from cra_dss.data.ucdp import (
    ACD_ARCHIVE,
    ROSTER_ARCHIVE,
    UcdpDataError,
    load_ucdp,
    validate_conflicts,
    validate_roster,
)


class UcdpSchemaTests(unittest.TestCase):
    def test_roster_uses_the_published_csv_headers(self):
        source = pd.DataFrame(
            {"country_id": ["002"], "year": ["2000"], "country": ["Fixture"],
             "region": ["Fixture region"], "Version": ["26.1"], "sb_exist": ["1"]}
        )
        roster = validate_roster(source)
        self.assertEqual(roster.columns.tolist(), ["country_id", "year", "country_name", "region"])
        self.assertEqual(roster.loc[0, "country_id"], 2)
        self.assertEqual(roster.loc[0, "year"], 2000)

    def test_roster_rejects_duplicate_keys_after_parsing(self):
        source = pd.DataFrame(
            {"country_id": ["2", "002"], "year": ["2000", "2000"], "country": ["A", "A"],
             "region": ["R", "R"], "Version": ["26.1", "26.1"]}
        )
        with self.assertRaisesRegex(UcdpDataError, "duplicated country_id, year"):
            validate_roster(source)

    def test_conflict_requires_all_columns(self):
        source = pd.DataFrame({"conflict_id": ["1"], "year": ["2000"]})
        with self.assertRaisesRegex(UcdpDataError, "missing columns.*gwno_loc"):
            validate_conflicts(source)

    def test_conflict_rejects_duplicate_keys_and_invalid_years(self):
        source = pd.DataFrame(
            {"conflict_id": [1], "year": [2000], "type_of_conflict": [3],
             "gwno_loc": ["2"], "version": ["26.1"]}
        )
        with self.assertRaisesRegex(UcdpDataError, "duplicated conflict_id, year"):
            validate_conflicts(pd.concat([source, source], ignore_index=True))
        with self.assertRaisesRegex(UcdpDataError, "positive integer values in year"):
            validate_conflicts(source.assign(year=""))

    def test_conflict_uses_only_allowed_columns_and_checks_release(self):
        source = pd.DataFrame(
            {"conflict_id": [1], "year": [2000], "type_of_conflict": [3],
             "gwno_loc": [pd.NA], "version": ["26.1"], "ep_end": [1]}
        )
        clean = validate_conflicts(source)
        self.assertEqual(clean.columns.tolist(), ["conflict_id", "year", "type_of_conflict", "gwno_loc"])
        self.assertEqual(clean.loc[0, "gwno_loc"], "")
        with self.assertRaisesRegex(UcdpDataError, "requires UCDP version 26.1"):
            validate_conflicts(source.assign(version="25.1"))

    def test_loader_identifies_both_missing_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(UcdpDataError, f"{ACD_ARCHIVE}.*{ROSTER_ARCHIVE}"):
                load_ucdp(Path(temp))

    def test_loader_rejects_unverified_csv_even_with_expected_member_name(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp)
            with ZipFile(raw / ACD_ARCHIVE, "w") as archive:
                archive.writestr("UcdpPrioConflict_v26_1.csv", "changed\n")
            (raw / ROSTER_ARCHIVE).touch()
            with self.assertRaisesRegex(UcdpDataError, "unverified.*Expected SHA-256"):
                load_ucdp(raw)
