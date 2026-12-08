"""Acquire pinned providers and build the outcome-free 2027 feature panel."""

from dataclasses import dataclass
from datetime import UTC, date, datetime
from hashlib import file_digest, sha256
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from cra_dss.data.indicators import (
    VDEM_ARCHIVE, VDEM_RELEASE, VDEM_SHA256, VDEM_URL, WB_CODES, WB_ECONOMIES_URL, WB_FEATURES,
    IndicatorInputs, _read_vdem, _read_wdi, _single_page,
)
from cra_dss.data.panel import ActivityPanel, build_activity
from cra_dss.data.ucdp import ACD_ARCHIVE, RELEASE, ROSTER_ARCHIVE, load_ucdp
from cra_dss.features.historical import FEATURE, TARGET
from cra_dss.features.phase2 import CROSSWALK_PATH, join_indicators, read_crosswalk
from cra_dss.prospective.spec import AS_OF, FEATURE_ORDER, INDICATOR_YEAR, LAG_YEAR, YEAR_FIELDS

WDI_RELEASE = date(2026, 11, 11)
UCDP_DATA = "https://ucdp.uu.se/downloads/"
VDEM_DATA = "https://v-dem.net/data/the-v-dem-dataset/"
WDI_TERMS = "https://data.worldbank.org/summary-terms-of-use"
RETRIEVAL_FILE = "retrievals.json"


@dataclass(frozen=True)
class Source:
    file: str
    url: str
    sha256: str
    version: str
    available_by: date
    license: str
    citation: str


def _wdi_source(name: str, digest: str) -> Source:
    code = WB_CODES[name]
    return Source(
        f"wdi-{name}-2024.json",
        f"https://api.worldbank.org/v2/country/all/indicator/{code}"
        f"?source=2&date={INDICATOR_YEAR}&format=json&per_page=400",
        digest, f"WDI source 2, {WDI_RELEASE.isoformat()}", WDI_RELEASE,
        "CC BY 4.0 with World Bank dataset terms",
        f"https://data.worldbank.org/indicator/{code}",
    )


GDP = _wdi_source("gdp", "6a3c4a884efcd2328818036a7f278835228526e0d0e773047c79ca30fe499135")
POPULATION = _wdi_source("population", "f70bf8811b4292b5c416f1495578a3f2702df96f731efc2174f3b9ed755c161a")
ECONOMIES = Source(
    "wdi-economies.json", WB_ECONOMIES_URL,
    "c9acf3932785191a649cbc04c3056af4cf64a236e5c3b49d49be25ddb0440bce",
    "WDI economy metadata verified in the frozen Phase 2 run",
    date(2026, 12, 4), "CC BY 4.0 with World Bank dataset terms", WDI_TERMS,
)
SOURCES = {
    "ucdp_acd": Source(
        ACD_ARCHIVE, UCDP_DATA + f"ucdpprio/{ACD_ARCHIVE}",
        "5f951743222964674a446e32a5a871077b29bd13349588d85fc59953d89c878a",
        RELEASE, date(2026, 6, 9), "CC BY 4.0", UCDP_DATA,
    ),
    "ucdp_roster": Source(
        ROSTER_ARCHIVE, UCDP_DATA + f"organizedviolencecy/{ROSTER_ARCHIVE}",
        "66910888f5653af42776d2debc1d72fe527559e7f7fc82e69b7c8771467f2d34",
        RELEASE, date(2026, 6, 9), "CC BY 4.0", UCDP_DATA,
    ),
    "wdi_gdp": GDP, "wdi_population": POPULATION, "wdi_economies": ECONOMIES,
    "vdem": Source(VDEM_ARCHIVE, VDEM_URL, VDEM_SHA256, "16 Core", VDEM_RELEASE,
                   "CC BY-SA 4.0", VDEM_DATA),
}


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def require_source(source: Source, digest: str) -> None:
    if source.available_by > AS_OF:
        raise ValueError(f"{source.file} became available after the forecast cutoff.")
    if digest != source.sha256:
        raise ValueError(f"{source.file} differs from the pinned cutoff snapshot. "
                         "Use the archived bytes rather than a revised response.")


def retrieve_sources(directory: Path) -> None:
    """Download absent files and record provider HTTP metadata for each retrieval."""
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / RETRIEVAL_FILE
    retrieved = json.loads(metadata_path.read_bytes()) if metadata_path.exists() else {}
    for source in SOURCES.values():
        path = directory / source.file
        if path.exists():
            require_source(source, file_hash(path))
            continue
        request = Request(source.url, headers={"User-Agent": "CRA-DSS Phase 6 research input retrieval"})
        with urlopen(request, timeout=60) as response:
            body = response.read(32 * 1024 * 1024 + 1)
            record = {
                "retrieved_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "http_last_modified": response.headers.get("Last-Modified"),
                "http_date": response.headers.get("Date"),
            }
        if len(body) > 32 * 1024 * 1024:
            raise ValueError(f"{source.file} exceeded the forecast snapshot size limit.")
        require_source(source, sha256(body).hexdigest())
        with path.open("xb") as handle:
            handle.write(body)
        retrieved[source.file] = record
        write_json(metadata_path, retrieved)


def load_inputs(directory: Path) -> tuple[ActivityPanel, IndicatorInputs, dict]:
    metadata_path = directory / RETRIEVAL_FILE
    retrieved = json.loads(metadata_path.read_bytes()) if metadata_path.exists() else {}
    sources = {}
    for name, source in SOURCES.items():
        path = directory / source.file
        digest = file_hash(path)
        require_source(source, digest)
        sources[name] = {
            **retrieved.get(source.file, {"retrieved_at_utc": None}),
            "file": source.file, "url": source.url, "sha256": digest,
            "version": source.version, "available_by": source.available_by.isoformat(),
            "license": source.license, "citation": source.citation,
        }
    ucdp = load_ucdp(directory)
    membership = build_activity(ucdp.conflicts, ucdp.roster)
    for key, name in (("armed_conflict", "ucdp_acd"), ("roster", "ucdp_roster")):
        sources[name].update(ucdp.sources[key])
    _, metadata = _single_page(directory / ECONOMIES.file)
    economies = {r["id"] for r in metadata if r["region"]["value"] != "Aggregates"}
    wdi_frames = []
    for key, source, feature, code in zip(
        ("wdi_gdp", "wdi_population"), (GDP, POPULATION), WB_FEATURES, WB_CODES.values(), strict=True,
    ):
        frame, release = _read_wdi(directory / source.file, code, economies, feature, years=(INDICATOR_YEAR,))
        if release != WDI_RELEASE or release > AS_OF:
            raise ValueError("The WDI release header differs from the pinned pre-cutoff date.")
        sources[key].update(observation_year=INDICATOR_YEAR, economy_rows=len(frame),
                            missing_provider_values=int(frame[feature].isna().sum()))
        wdi_frames.append(frame)
    wdi = wdi_frames[0].merge(wdi_frames[1], on=["wb_code", "indicator_year"], how="outer", validate="one_to_one")
    vdem = _read_vdem(directory / VDEM_ARCHIVE)
    vdem = vdem.loc[vdem["indicator_year"].eq(INDICATOR_YEAR)]
    if vdem.empty:
        raise ValueError("The pinned V-Dem archive has no 2024 observations.")
    sources["vdem"].update(observation_year=INDICATOR_YEAR, coding_unit_rows=len(vdem))
    return membership, IndicatorInputs(wdi, vdem, WDI_RELEASE, {}, sources), sources


def require_features(panel: pd.DataFrame) -> None:
    if panel.empty or panel["country_id"].duplicated().any() or panel["country_name"].isna().any():
        raise ValueError("The forecast requires one named row per roster country.")
    if TARGET in panel or not all(panel[key].eq(year).all() for key, year in YEAR_FIELDS.items()):
        raise ValueError("Prospective features must use the fixed 2025 and 2024 inputs without outcomes.")
    if (not panel[FEATURE].dropna().isin([0, 1]).all()
        or np.isinf(panel[list(FEATURE_ORDER)].to_numpy(dtype=float, na_value=np.nan)).any()
        or not panel["complete"].eq(panel[list(FEATURE_ORDER)].notna().all(axis=1)).all()):
        raise ValueError("Forecast coverage must reflect the five observed, finite predictors.")


def build_features(membership: ActivityPanel, indicators: IndicatorInputs, crosswalk: pd.DataFrame) -> pd.DataFrame:
    for frame in (indicators.wdi, indicators.vdem):
        if frame.empty or not frame["indicator_year"].eq(INDICATOR_YEAR).all():
            raise ValueError("Forecast input tables must be restricted to indicator year 2024.")
    activity = membership.activity
    roster = activity.loc[activity["year"].le(LAG_YEAR)]
    rows = roster.loc[roster["year"].eq(LAG_YEAR), ["country_id", "country_name", "region", "active"]]
    panel = join_indicators(rows.rename(columns={"active": FEATURE}).assign(**YEAR_FIELDS),
                            roster, indicators, crosswalk)
    panel[f"{FEATURE}_status"] = np.where(panel[FEATURE].notna(), "observed", "unresolved_ucdp_mapping")
    panel["complete"] = panel[list(FEATURE_ORDER)].notna().all(axis=1)
    panel["missing_inputs"] = [
        "|".join(f"{name}={reason}" for name, reason in zip(FEATURE_ORDER, statuses, strict=True)
                 if reason != "observed")
        for statuses in panel[[f"{name}_status" for name in FEATURE_ORDER]].itertuples(index=False, name=None)
    ]
    require_features(panel)
    return panel.sort_values("country_id", ignore_index=True)


def prepare_features(directory: Path, crosswalk_hash: str) -> tuple[pd.DataFrame, dict, int]:
    if file_hash(CROSSWALK_PATH) != crosswalk_hash:
        raise ValueError("The country crosswalk differs from the verified Phase 3 input.")
    membership, indicators, sources = load_inputs(directory)
    panel = build_features(membership, indicators, read_crosswalk())
    unresolved = int(membership.unresolved_mappings["year"].eq(LAG_YEAR).sum())
    return panel, sources, unresolved
