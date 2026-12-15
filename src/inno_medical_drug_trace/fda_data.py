"""Load and normalize public FDA / openFDA drug-shortage records."""
from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from datetime import date, datetime
from pathlib import Path

OPENFDA_ZIP_URL = (
    "https://download.open.fda.gov/drug/shortages/drug-shortages-0001-of-0001.json.zip"
)
SHORTSUPPLY_RAW = "https://raw.githubusercontent.com/MrMushu/shortsupply/main/data"
SHORTSUPPLY_API = (
    "https://api.github.com/repos/MrMushu/shortsupply/contents/data/snapshots"
)
USER_AGENT = "inno-medical-drug-trace/0.5 (research reproducibility; contact via GitHub)"


def _fetch(url: str, dest: Path, timeout: int = 120) -> bytes:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    dest.write_bytes(data)
    return data


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_date(value) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    s = str(value).strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def normalize_availability(raw) -> str:
    if raw is None or str(raw).strip() == "":
        return "unknown"
    s = str(raw).strip().lower()
    if "unvailable" in s or "unavailable" in s:
        return "unavailable"
    if "limited" in s:
        return "limited"
    if s.startswith("available") or s == "available":
        return "available"
    return "other"


def normalize_status(raw) -> str:
    if raw is None:
        return "unknown"
    s = str(raw).strip().lower()
    if s == "current":
        return "current"
    if "discontinu" in s:
        return "to_be_discontinued"
    if "resolv" in s:
        return "resolved"
    return "other"


def first_therapeutic_category(raw) -> str:
    if raw is None:
        return "Unknown"
    if isinstance(raw, list):
        return str(raw[0]) if raw else "Unknown"
    s = str(raw).strip()
    return s if s else "Unknown"


def record_key(rec: dict) -> str:
    ndc = (rec.get("package_ndc") or "").strip()
    if ndc:
        return ndc
    # fallback identity when NDC missing
    return "|".join(
        [
            str(rec.get("generic_name") or ""),
            str(rec.get("presentation") or ""),
            str(rec.get("company_name") or ""),
            str(rec.get("initial_posting_date") or ""),
        ]
    )


def flatten_record(rec: dict, as_of: date | None = None) -> dict:
    posted = parse_date(rec.get("initial_posting_date"))
    updated = parse_date(rec.get("update_date"))
    age_days = None
    if posted and as_of:
        age_days = max((as_of - posted).days, 0)
    openfda = rec.get("openfda") or {}
    route = openfda.get("route") if isinstance(openfda, dict) else None
    if isinstance(route, list):
        route = route[0] if route else None
    return {
        "key": record_key(rec),
        "package_ndc": rec.get("package_ndc"),
        "generic_name": rec.get("generic_name"),
        "presentation": rec.get("presentation"),
        "company_name": rec.get("company_name"),
        "dosage_form": rec.get("dosage_form") or "Unknown",
        "therapeutic_category": first_therapeutic_category(rec.get("therapeutic_category")),
        "status": normalize_status(rec.get("status")),
        "availability": normalize_availability(rec.get("availability")),
        "update_type": (rec.get("update_type") or "unknown").strip() or "unknown",
        "initial_posting_date": posted.isoformat() if posted else None,
        "update_date": updated.isoformat() if updated else None,
        "age_days": age_days,
        "route": route or "Unknown",
    }


def ensure_openfda(raw_dir: Path) -> dict:
    """Download official openFDA bulk zip if missing; return SOURCE metadata."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    zpath = raw_dir / "drug-shortages-0001-of-0001.json.zip"
    jpath = raw_dir / "drug-shortages-0001-of-0001.json"
    if not zpath.exists():
        _fetch(OPENFDA_ZIP_URL, zpath)
    if not jpath.exists():
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(raw_dir)
    meta = {
        "source_name": "openFDA Drug Shortages bulk download",
        "source_url": OPENFDA_ZIP_URL,
        "api_docs": "https://open.fda.gov/apis/drug/drugshortages/",
        "license": "CC0 1.0 / U.S. Government work (https://open.fda.gov/license/)",
        "download_date_utc": date.today().isoformat(),
        "sha256": sha256_file(zpath),
        "bytes": zpath.stat().st_size,
        "extracted_file": str(jpath),
    }
    payload = json.loads(jpath.read_text(encoding="utf-8"))
    meta["records"] = len(payload.get("results", []))
    meta["openfda_last_updated"] = (payload.get("meta") or {}).get("last_updated")
    (raw_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_openfda_rows(raw_dir: Path) -> list[dict]:
    ensure_openfda(raw_dir)
    payload = json.loads(
        (Path(raw_dir) / "drug-shortages-0001-of-0001.json").read_text(encoding="utf-8")
    )
    as_of = parse_date((payload.get("meta") or {}).get("last_updated")) or date.today()
    return [flatten_record(r, as_of=as_of) for r in payload.get("results", [])]


def list_shortsupply_dates() -> list[str]:
    req = urllib.request.Request(SHORTSUPPLY_API, headers={"User-Agent": USER_AGENT})
    files = json.load(urllib.request.urlopen(req, timeout=60))
    return sorted(
        f["name"].replace(".json", "")
        for f in files
        if isinstance(f, dict) and str(f.get("name", "")).endswith(".json")
    )


def select_weekly_dates(dates: list[str], step_days: int = 7) -> list[str]:
    from datetime import date as date_cls

    parsed = [date_cls.fromisoformat(d) for d in dates]
    selected: list[str] = []
    last = None
    for d, name in zip(parsed, dates):
        if last is None or (d - last).days >= step_days:
            selected.append(name)
            last = d
    if dates and dates[-1] not in selected:
        selected.append(dates[-1])
    return selected


def ensure_shortsupply(raw_dir: Path, step_days: int = 7) -> dict:
    """Download ShortSupply changelog + weekly snapshots if missing."""
    raw_dir = Path(raw_dir)
    snap_dir = raw_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    changelog = raw_dir / "changelog.json"
    latest = raw_dir / "latest.json"
    if not changelog.exists():
        _fetch(f"{SHORTSUPPLY_RAW}/changelog.json", changelog)
    if not latest.exists():
        _fetch(f"{SHORTSUPPLY_RAW}/latest.json", latest)

    dates = list_shortsupply_dates()
    selected = select_weekly_dates(dates, step_days=step_days)
    manifest = []
    for name in selected:
        dest = snap_dir / f"{name}.json"
        url = f"{SHORTSUPPLY_RAW}/snapshots/{name}.json"
        if not dest.exists() or dest.stat().st_size < 1000:
            _fetch(url, dest)
        manifest.append(
            {
                "date": name,
                "url": url,
                "sha256": sha256_file(dest),
                "bytes": dest.stat().st_size,
            }
        )
    meta = {
        "source_name": "ShortSupply daily openFDA shortage archive (GitHub)",
        "source_repo": "https://github.com/MrMushu/shortsupply",
        "license_note": (
            "Underlying FDA/openFDA data is U.S. Government / CC0; "
            "ShortSupply archive layer CC BY 4.0 per project README"
        ),
        "download_date_utc": date.today().isoformat(),
        "snapshots_selected": manifest,
        "changelog_sha256": sha256_file(changelog),
        "latest_sha256": sha256_file(latest),
    }
    (raw_dir / "SOURCE.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_snapshot(path: Path) -> tuple[date, dict[str, dict]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    as_of = parse_date(payload.get("date")) or date.fromisoformat(Path(path).stem)
    out: dict[str, dict] = {}
    for rec in payload.get("records", []):
        flat = flatten_record(rec, as_of=as_of)
        out[flat["key"]] = flat
    return as_of, out


def load_shortsupply_snapshots(raw_dir: Path) -> list[tuple[date, dict[str, dict]]]:
    ensure_shortsupply(raw_dir)
    snap_dir = Path(raw_dir) / "snapshots"
    snaps = []
    for path in sorted(snap_dir.glob("*.json")):
        snaps.append(load_snapshot(path))
    return snaps


def availability_severity(avail: str) -> float:
    return {
        "unavailable": 1.0,
        "limited": 0.66,
        "other": 0.4,
        "unknown": 0.3,
        "available": 0.1,
    }.get(avail, 0.3)
