"""Audit one archived GDELT 1.0 event week per origin year for the Africa pilot."""

import argparse
from collections import Counter, defaultdict
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from cra_dss.baseline import _write_csv, _write_json
from cra_dss.dashboard.artifacts import DOCS
from cra_dss.features.phase3 import read_phase2_run

ORIGINS = tuple(range(2013, 2018))
DAYS = tuple(date(year, 11, day) for year in ORIGINS for day in range(1, 8))
MINIMUM_URLS = 5
REFERENCE = DOCS / "phase5-reference"
PUBLISHER = "https://data.gdeltproject.org/events/"


def before_origin(header: str | None, origin_year: int) -> bool:
    """Conservatively screen the current archive's reported modification date."""
    if header is None:
        return False
    try:
        modified = parsedate_to_datetime(header)
    except ValueError:
        return False
    return modified.tzinfo is not None and modified < datetime(origin_year + 1, 1, 1, tzinfo=UTC)


def scan_archive(lines, day: date, mapping: dict[bytes, str]) -> tuple[dict[str, set[bytes]], Counter]:
    """Collect representative URL support and count exclusions in filter order."""
    archive_day = day.strftime("%Y%m%d").encode("ascii")
    first_day = day.replace(day=1).strftime("%Y%m%d").encode("ascii")
    urls = defaultdict(set)
    counts = Counter(total_rows=0)
    for line in lines:
        counts["total_rows"] += 1
        columns = line.rstrip(b"\r\n").split(b"\t")
        if len(columns) != 58:
            counts["malformed_rows"] += 1
            continue
        event_date, ingestion = columns[1], columns[56]
        if ingestion != archive_day:
            counts["ingestion_day_mismatch"] += 1
            continue
        if len(event_date) != 8 or not event_date.isdigit() or not first_day <= event_date <= ingestion:
            counts["event_date_outside_window"] += 1
            continue
        geo_type, fips = columns[49], columns[51]
        if geo_type not in (b"1", b"2", b"3", b"4", b"5") or not fips:
            counts["missing_action_geocode"] += 1
            continue
        country_code = mapping.get(fips)
        if country_code is None:
            counts["action_country_outside_crosswalk"] += 1
            continue
        url = columns[57]
        if not url.startswith((b"https://", b"http://")):
            counts["missing_http_source_url"] += 1
            continue
        try:
            tone = float(columns[34])
        except ValueError:
            tone = math.nan
        if not math.isfinite(tone) or not -100 <= tone <= 100:
            counts["invalid_tone"] += 1
            continue
        urls[country_code].add(url)
        counts["qualifying_event_rows"] += 1
    return urls, counts


def _archives(directory: Path, *, download: bool) -> tuple[dict, list[dict]]:
    manifest = json.loads((REFERENCE / "gdelt-archives.json").read_bytes())
    files = manifest["files"]
    if [row["day"] for row in files] != [day.strftime("%Y%m%d") for day in DAYS]:
        raise ValueError("The pinned archive list must cover the five complete November weeks.")
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    for row in files:
        name = f"{row['day']}.export.CSV.zip"
        if row["file"] != name or row["url"] != PUBLISHER + name:
            raise ValueError("Unexpected archive path in the GDELT source record.")
        path = directory / name
        if download and not path.exists():
            with urlopen(row["url"], timeout=30) as response:
                contents = response.read()
            if sha256(contents).hexdigest() != row["sha256"]:
                raise ValueError(f"Publisher bytes differ from the pinned digest for {name}.")
            path.write_bytes(contents)
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Local bytes differ from the pinned digest for {name}.")
    return manifest, files


def coverage(rows: pd.DataFrame, url_counts: dict[tuple[int, str], int],
             crosswalk: set[str], supported_origins: dict[int, bool]) -> pd.DataFrame:
    """Count eligible, matched, date-aligned and publication-screened rows by target year."""
    africa = rows.loc[rows["region"].eq("Africa") & rows["origin_year"].isin(ORIGINS)]
    records = []
    for origin, sites in africa.groupby("origin_year"):
        matched = sites.loc[sites["matched"]]
        mapped = matched.loc[matched["wb_code"].isin(crosswalk)]
        if mapped["wb_code"].duplicated().any():
            raise ValueError("A GDELT action-country code would be shared by multiple study countries.")
        has_support = [url_counts.get((origin, code), 0) >= MINIMUM_URLS for code in mapped["wb_code"]]
        counted = mapped.loc[has_support]
        supported = supported_origins[origin]
        records.append({
            "origin_year": int(origin),
            "target_year": int(origin + 1),
            "eligible_rows": len(sites),
            "phase2_matched_rows": len(matched),
            "matched_rows_with_action_code": len(mapped),
            "matched_rows_with_five_urls": len(counted),
            "archive_window_passes_publication_screen": supported,
            "publication_screened_rows": len(counted) if supported else 0,
            "publication_screened_positives": int(counted["target"].sum()) if supported else 0,
        })
    return pd.DataFrame.from_records(records)


def run(phase2: Path, archive_dir: Path, output: Path, *, download: bool = False) -> None:
    panel, phase2_record = read_phase2_run(phase2)
    manifest, records = _archives(archive_dir, download=download)
    codes = pd.read_csv(REFERENCE / "gdelt-africa-crosswalk.csv", dtype=str)
    if codes[["fips", "wb_code"]].isna().any().any() or (
        codes["fips"].duplicated().any() or codes["wb_code"].duplicated().any()
    ):
        raise ValueError("Select a one-to-one FIPS to WDI crosswalk.")
    mapping = {fips.encode("ascii"): wb for fips, wb in zip(codes["fips"], codes["wb_code"], strict=True)}

    by_country = defaultdict(set)
    by_day = []
    screened = dict.fromkeys(ORIGINS, True)
    for day, entry in zip(DAYS, records, strict=True):
        with ZipFile(archive_dir / entry["file"]) as loaded, loaded.open(entry["zip_member"]) as lines:
            urls, counts = scan_archive(lines, day, mapping)
        for country, distinct in urls.items():
            by_country[(day.year, country)].update(distinct)
        timely = before_origin(entry["publisher_last_modified"], day.year)
        screened[day.year] &= timely
        by_day.append({
            "archive_day": entry["day"],
            "last_modified_by_origin": timely,
            **dict(counts),
        })

    counts = {key: len(urls) for key, urls in by_country.items()}
    support = coverage(panel, counts, set(mapping.values()), screened)
    output.mkdir(parents=True, exist_ok=False)
    _write_csv(output / "gdelt-coverage.csv", support)
    _write_csv(output / "gdelt-daily-audit.csv", pd.DataFrame(by_day).fillna(0))
    tuning = support.loc[support["target_year"].isin([2014, 2016])]
    tuning_ready = len(tuning) == 2 and (
        tuning["publication_screened_positives"].gt(0)
        & tuning["publication_screened_rows"].gt(tuning["publication_screened_positives"])
    ).all()
    _write_json(output / "gdelt-audit.json", {
        "pilot_tuning_fold_supported": bool(tuning_ready),
        "planned_tuning_fit_target": 2014,
        "planned_tuning_score_target": 2016,
        "planned_fit_targets": [2014, 2015, 2016],
        "planned_buffer_target": 2017,
        "planned_evaluation_target": 2018,
        "phase2_panel_sha256": phase2_record["feature_panel_sha256"],
        "archives_verified": len(records),
        "archive_bytes": sum(row["bytes"] for row in records),
        "archive_index_sha256": manifest["checksums_index_sha256"],
        "all_ingestion_screened_url_groups": sum(counts.values()),
        "matching_url_minimum": MINIMUM_URLS,
        "mode": "coverage and feasibility audit",
        "model_scores_generated": False,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase2-run", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned archives from GDELT.")
    args = parser.parse_args()
    run(args.phase2_run, args.archive_dir, args.output_dir, download=args.download)


if __name__ == "__main__":
    main()
