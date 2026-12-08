"""Load provider snapshots and check historical WDI publication evidence."""

from dataclasses import dataclass
from datetime import date
from hashlib import file_digest
from pathlib import Path
from urllib.request import Request, urlopen
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

WB_CODES = {"gdp": "NY.GDP.PCAP.KD", "population": "SP.POP.TOTL"}
WB_FEATURES = ("log_gdp_per_capita", "log_population")
VDEM_FEATURES = ("v2x_polyarchy", "v2x_jucon")
VDEM_RELEASE = date(2026, 3, 16)
VDEM_FIRST_PUBLIC = date(2016, 1, 4)
VDEM_ARCHIVE = "V-Dem-CY-Core-v16_csv.zip"
VDEM_SHA256 = "9055455c4adacd1ad9e78f1a7f3ac0768bdf26992e7651c0602a43ca7bdd4506"
ARCHIVE_ORIGINS = range(2013, 2018)
WB_ECONOMIES_URL = "https://api.worldbank.org/v2/country?format=json&per_page=400"
VDEM_URL = "https://www.v-dem.net/media/datasets/V-Dem-CY-Core-v16_csv.zip"


def wdi_url(code: str) -> str:
    return (
        f"https://api.worldbank.org/v2/country/all/indicator/{code}"
        "?source=2&format=json&date=1988:2015&per_page=10000"
    )


def wdi_archive_url(origin: int, code: str) -> str:
    time_code = f"yr{origin - 2}" if origin <= 2015 else f"YR{origin - 2}"
    page_size = 300 if origin <= 2015 else 400
    return (
        f"https://api.worldbank.org/v2/sources/57/country/all/series/{code}"
        f"/time/{time_code}/version/{origin}11/data?format=json&per_page={page_size}"
    )


@dataclass(frozen=True)
class IndicatorInputs:
    wdi: pd.DataFrame
    vdem: pd.DataFrame
    wdi_release: date
    archived_wdi: dict[tuple[int, str], frozenset[str]]
    sources: dict


def _hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def _file_record(path: Path, url: str) -> dict:
    return {"file": path.name, "sha256": _hash(path), "url": url}


def _single_page(path: Path) -> tuple[dict, list]:
    payload = json.loads(path.read_bytes())
    if not isinstance(payload, list) or len(payload) != 2:
        raise ValueError(f"{path.name} did not contain a complete World Bank response.")
    header, records = payload
    if int(header["pages"]) != 1 or not isinstance(records, list) or len(records) != int(header["total"]):
        raise ValueError(f"{path.name} has incomplete World Bank pagination.")
    return header, records


def _read_wdi(path: Path, code: str, economies: set[str], feature: str, *,
              years: range | tuple[int, ...] = range(1988, 2016)) -> tuple[pd.DataFrame, date]:
    header, records = _single_page(path)
    if str(header.get("sourceid")) != "2" or any(r["indicator"]["id"] != code for r in records):
        raise ValueError(f"{path.name} has an unexpected WDI source or indicator.")
    frame = pd.DataFrame.from_records(
        [(r["countryiso3code"], int(r["date"]), r["value"]) for r in records
         if r["countryiso3code"] in economies],
        columns=["wb_code", "indicator_year", feature],
    )
    if frame.empty or sorted(frame["indicator_year"].unique()) != list(years):
        raise ValueError(f"{path.name} lacks the required observation-year coverage.")
    if frame.duplicated(["wb_code", "indicator_year"]).any():
        raise ValueError(f"{path.name} has duplicate economy-year keys.")
    values = pd.to_numeric(frame[feature], errors="raise")
    measured = values.dropna()
    if not np.isfinite(measured).all() or (measured <= 0).any():
        raise ValueError(f"{path.name} has invalid positive indicator values.")
    frame[feature] = np.log(values)
    frame[feature+"_reported"] = True
    return frame, date.fromisoformat(header["lastupdated"])


def _read_archive_presence(path: Path, origin: int, code: str) -> frozenset[str]:
    payload = json.loads(path.read_bytes())
    source = payload["source"]
    rows = source["data"]
    if str(source["id"]) != "57" or int(payload["pages"]) != 1 or len(rows) != int(payload["total"]):
        raise ValueError(f"{path.name} has an unexpected or incomplete WDI archive response.")
    present = set()
    seen = set()
    for row in rows:
        dimensions = {entry["concept"]: entry["id"] for entry in row["variable"]}
        if (dimensions.get("Version"), dimensions.get("Series"), dimensions.get("Time")) != (
            f"{origin}11", code, f"YR{origin-2}"
        ):
            raise ValueError(f"{path.name} has an unexpected version, indicator or observation year.")
        economy = dimensions["Country"]
        if economy in seen:
            raise ValueError(f"{path.name} contains a repeated economy.")
        seen.add(economy)
        if row.get("value") is not None:
            present.add(economy)
    return frozenset(present)


def _read_vdem(path: Path) -> pd.DataFrame:
    if _hash(path) != VDEM_SHA256:
        raise ValueError(f"{path.name} does not match the verified V-Dem v16 Core archive.")
    with ZipFile(path) as archive, archive.open("V-Dem-CY-Core-v16.csv") as csv_file:
        frame = pd.read_csv(csv_file, usecols=["country_text_id", "year", *VDEM_FEATURES])
    frame = frame.rename(columns={"country_text_id": "vdem_code", "year": "indicator_year"})
    if frame[["vdem_code", "indicator_year"]].isna().any().any() or frame.duplicated(
        ["vdem_code", "indicator_year"]
    ).any():
        raise ValueError("V-Dem requires complete, unique coding-unit and year keys.")
    for indicator in VDEM_FEATURES:
        if not frame[indicator].dropna().between(0, 1).all():
            raise ValueError(f"V-Dem {indicator} contains estimates outside [0, 1].")
    return frame


def load_indicators(directory: Path) -> IndicatorInputs:
    economies_path = directory / "wdi-economies.json"
    _, economy_rows = _single_page(economies_path)
    economies = {r["id"] for r in economy_rows if r["region"]["value"] != "Aggregates"}
    if not economies:
        raise ValueError("The World Bank economy list contains no non-aggregate economies.")
    sources = {"wdi_economies": _file_record(economies_path, WB_ECONOMIES_URL)}
    wdi_frames = []
    releases = set()
    archive_presence = {}
    archive_records = {}
    for (name, code), feature in zip(WB_CODES.items(), WB_FEATURES, strict=True):
        path = directory / f"wdi-{name}.json"
        frame, release = _read_wdi(path, code, economies, feature)
        wdi_frames.append(frame)
        releases.add(release)
        sources[feature] = {
            **_file_record(path, wdi_url(code)), "release": release.isoformat(),
            "indicator": code, "license": "CC BY 4.0 with World Bank terms",
        }
        for origin in ARCHIVE_ORIGINS:
            path = directory / f"wdi-archive-{origin}-{name}.json"
            if path.is_file():
                archive_presence[(origin, feature)] = _read_archive_presence(path, origin, code)
                archive_records[f"{origin}_{name}"] = {
                    **_file_record(path, wdi_archive_url(origin, code)),
                    "archive_edition": f"{origin}-11", "indicator": code,
                }
    if len(releases) != 1:
        raise ValueError("Use WDI GDP and population extracts from the same data release.")
    wdi = wdi_frames[0].merge(wdi_frames[1], on=["wb_code", "indicator_year"],
                              how="outer", validate="one_to_one")
    vdem_path = directory / VDEM_ARCHIVE
    vdem = _read_vdem(vdem_path)
    sources["vdem"] = {**_file_record(vdem_path, VDEM_URL), "version": "16 Core",
                       "release_month": VDEM_RELEASE.strftime("%Y-%m"),
                       "first_public_release": VDEM_FIRST_PUBLIC.isoformat(),
                       "license": "CC BY-SA 4.0"}
    sources["wdi_publication_archives"] = archive_records
    return IndicatorInputs(wdi, vdem, releases.pop(), archive_presence, sources)


def download_indicators(directory: Path) -> list[str]:
    """Save absent source files. Older archive responses are optional evidence."""
    directory.mkdir(parents=True, exist_ok=True)
    urls = {"wdi-economies.json": WB_ECONOMIES_URL, VDEM_ARCHIVE: VDEM_URL}
    for name, code in WB_CODES.items():
        urls[f"wdi-{name}.json"] = wdi_url(code)
        for origin in ARCHIVE_ORIGINS:
            urls[f"wdi-archive-{origin}-{name}.json"] = wdi_archive_url(origin, code)
    errors = []
    for name, url in urls.items():
        path = directory/name
        if path.exists():
            continue
        try:
            request = Request(url, headers={"User-Agent": "CRA-DSS research input retrieval"})
            with urlopen(request, timeout=25) as response:
                payload = response.read()
            if name.startswith("wdi-archive-"):
                archive_payload = json.loads(payload)
                if not isinstance(archive_payload, dict) or not archive_payload.get("source"):
                    raise ValueError("No WDI archive data returned.")
            with path.open("xb") as handle:
                handle.write(payload)
        except FileExistsError:
            continue
        except (OSError, ValueError) as error:
            if not name.startswith("wdi-archive-"):
                raise ValueError(f"Could not download {name}. {error}") from error
            errors.append(f"{name}: {error}")
    return errors
