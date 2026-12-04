"""Load and verify the two public UCDP v26.1 CSV archives."""

import csv
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd

RELEASE = "26.1"
FIRST_ROSTER_YEAR = 1989
LAST_ROSTER_YEAR = 2025

ACD_ARCHIVE = "ucdp-prio-acd-261-csv.zip"
ROSTER_ARCHIVE = "organizedviolencecy-261-csv.zip"

_ACD_COLUMNS = ("conflict_id", "year", "type_of_conflict", "gwno_loc", "version")
_ROSTER_COLUMNS = ("country_id", "year", "country", "region", "Version")


class UcdpDataError(ValueError):
    """The prescribed inputs or conflict mapping failed validation."""


@dataclass(frozen=True)
class UcdpInputs:
    conflicts: pd.DataFrame
    roster: pd.DataFrame
    sources: dict[str, dict[str, str | int]]


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], source: str) -> None:
    absent = set(columns) - set(frame.columns)
    if absent:
        raise UcdpDataError(f"{source} is missing columns {', '.join(sorted(absent))}.")
    if frame.columns.has_duplicates:
        raise UcdpDataError(f"{source} contains duplicate column names.")


def _positive_integers(
    frame: pd.DataFrame, columns: tuple[str, ...], source: str
) -> pd.DataFrame:
    frame = frame.copy()
    for column in columns:
        values = frame[column].astype("string").str.strip()
        bad = ~values.str.fullmatch(r"[0-9]{1,9}", na=False) | values.str.fullmatch(
            r"0+", na=False
        )
        if bad.any():
            raise UcdpDataError(
                f"{source} has {int(bad.sum())} missing or invalid "
                f"positive integer values in {column}."
            )
        frame[column] = values.astype("int64")
    return frame


def _check_keys(frame: pd.DataFrame, keys: list[str], source: str) -> None:
    duplicate = frame.duplicated(keys, keep=False)
    if duplicate.any():
        examples = frame.loc[duplicate, keys].drop_duplicates().head(5)
        raise UcdpDataError(
            f"{source} has {int(duplicate.sum())} rows with duplicated "
            f"{', '.join(keys)} keys. Examples {examples.to_dict('records')}."
        )


def _check_version(values: pd.Series, source: str) -> None:
    found = sorted(values.astype("string").fillna("").str.strip().unique())
    if found != [RELEASE]:
        raise UcdpDataError(f"{source} requires UCDP version {RELEASE}. Found {found}.")


def validate_conflicts(raw: pd.DataFrame) -> pd.DataFrame:
    """Select the ACD fields for annual activity mapping."""
    source = "UCDP/PRIO Armed Conflict Dataset"
    _require_columns(raw, _ACD_COLUMNS, source)
    _check_version(raw["version"], source)
    numeric = ("conflict_id", "year", "type_of_conflict")
    frame = _positive_integers(raw.loc[:, list(_ACD_COLUMNS[:-1])], numeric, source)
    _check_keys(frame, ["conflict_id", "year"], source)
    if not frame["type_of_conflict"].isin([1, 2, 3, 4]).all():
        raise UcdpDataError(f"{source} contains a conflict type outside 1 through 4.")
    frame["gwno_loc"] = frame["gwno_loc"].astype("string").str.strip().fillna("")
    return frame


def validate_roster(raw: pd.DataFrame) -> pd.DataFrame:
    """Select the roster keys and descriptive fields from the published CSV."""
    source = "UCDP Organized Violence country-year roster"
    _require_columns(raw, _ROSTER_COLUMNS, source)
    _check_version(raw["Version"], source)
    frame = _positive_integers(
        raw.loc[:, list(_ROSTER_COLUMNS[:-1])], ("country_id", "year"), source
    )
    if not frame["country_id"].between(1, 999).all():
        raise UcdpDataError(f"{source} contains a code outside the Gleditsch and Ward range.")
    _check_keys(frame, ["country_id", "year"], source)
    return frame.rename(columns={"country": "country_name"})


def _check_coverage(frame: pd.DataFrame, first: int, last: int, source: str) -> None:
    expected = set(range(first, last + 1))
    observed = set(frame["year"])
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing or unexpected:
        raise UcdpDataError(
            f"{source} differs from the pinned release coverage. "
            f"Missing years {missing}. Unexpected years {unexpected}."
        )


def _read_archive(
    path: Path, *, member: str, payload_sha256: str, url: str, columns: tuple[str, ...]
) -> tuple[pd.DataFrame, dict[str, str | int]]:
    try:
        archive_bytes = path.read_bytes()
        # Read the named member in memory. The archive never extracts paths onto disk.
        with ZipFile(BytesIO(archive_bytes)) as archive:
            payload = archive.read(member)
        observed_sha256 = sha256(payload).hexdigest()
        if observed_sha256 != payload_sha256:
            raise UcdpDataError(
                f"{path.name} contains an unverified {member}. "
                f"Expected SHA-256 {payload_sha256}. Found {observed_sha256}."
            )
        decoded = payload.decode("utf-8-sig")
        header = next(csv.reader(StringIO(decoded)), [])
        if len(header) != len(set(header)):
            raise UcdpDataError(f"{member} contains duplicate column names.")
        missing = set(columns) - set(header)
        if missing:
            raise UcdpDataError(f"{member} is missing columns {', '.join(sorted(missing))}.")
        frame = pd.read_csv(
            StringIO(decoded), usecols=list(columns), dtype="string", keep_default_na=False
        )
    except (OSError, BadZipFile, KeyError, UnicodeError, pd.errors.ParserError) as error:
        raise UcdpDataError(f"Could not read {member} from {path.name}. {error}") from error
    return frame, {
        "version": RELEASE,
        "license": "CC BY 4.0",
        "url": url,
        "archive": path.name,
        "archive_sha256": sha256(archive_bytes).hexdigest(),
        "csv_member": member,
        "csv_sha256": observed_sha256,
        "rows": len(frame),
    }


def load_ucdp(raw_dir: Path) -> UcdpInputs:
    """Load the pinned release and record hashes and covered years."""
    absent = [name for name in (ACD_ARCHIVE, ROSTER_ARCHIVE) if not (raw_dir / name).is_file()]
    if absent:
        raise UcdpDataError(f"{raw_dir} is missing UCDP archives {', '.join(absent)}.")
    conflicts, acd_source = _read_archive(
        raw_dir / ACD_ARCHIVE,
        member="UcdpPrioConflict_v26_1.csv",
        payload_sha256="2aea044f1bcae7b050bb6c79fb796743e787edeed3b90e74e146cfc4e5b05447",
        url="https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-261-csv.zip",
        columns=_ACD_COLUMNS,
    )
    roster, roster_source = _read_archive(
        raw_dir / ROSTER_ARCHIVE,
        member="OrganizedViolenceCYDataSet26_1.csv",
        payload_sha256="6948afa53af83fe06339c8392866ff57797741aaeda66bec7ba875e146615982",
        url="https://ucdp.uu.se/downloads/organizedviolencecy/organizedviolencecy-261-csv.zip",
        columns=_ROSTER_COLUMNS,
    )
    conflicts = validate_conflicts(conflicts)
    roster = validate_roster(roster)
    _check_coverage(conflicts, 1946, LAST_ROSTER_YEAR, "Armed Conflict Dataset")
    _check_coverage(roster, FIRST_ROSTER_YEAR, LAST_ROSTER_YEAR, "country-year roster")
    acd_source.update(first_observed_year=1946, last_observed_year=LAST_ROSTER_YEAR)
    roster_source.update(
        first_observed_year=FIRST_ROSTER_YEAR, last_observed_year=LAST_ROSTER_YEAR
    )
    return UcdpInputs(conflicts, roster, {"armed_conflict": acd_source, "roster": roster_source})
