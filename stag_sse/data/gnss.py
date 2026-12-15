"""Reader for daily GNSS residual files: plain ``.neu`` or zip archives named ``*.neu.Z``.

Columns: DecYr, Yr, DayOfYr, N, E, U (mm) and their 1-sigma errors (mm); extra columns are ignored.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from dataclasses import dataclass

import pandas as pd

DATA_COLUMNS = ["DecYr", "Yr", "DayOfYr", "N", "E", "U", "N_sig", "E_sig", "U_sig"]


@dataclass
class StationRecord:
    code: str          # four-character lowercase station code
    lat: float         # degrees north
    lon: float         # degrees east as written in the header (may be < -180 for NZ)
    data: pd.DataFrame  # columns DATA_COLUMNS, sorted by DecYr


def station_code(path: str | os.PathLike) -> str:
    return os.path.basename(str(path))[:4].lower()


def _read_text(path: str) -> str:
    if path.endswith(".Z"):
        with zipfile.ZipFile(path) as zf:
            inner = os.path.splitext(os.path.basename(path))[0]
            name = inner if inner in zf.namelist() else zf.namelist()[0]
            with io.TextIOWrapper(zf.open(name), encoding="utf-8") as fh:
                return fh.read()
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _dms_to_deg(dms: str) -> float:
    d, m, s = dms.split()
    return float(d) + float(m) / 60.0 + float(s) / 3600.0


def parse_reference_position(header_lines: list[str]) -> tuple[float, float]:
    """Latitude and longitude (decimal degrees) from the ``# Reference position:`` header line."""
    for line in header_lines:
        if line.startswith("# Reference position:"):
            lat = _dms_to_deg(line[23:38])
            if line[22].lower() == "s":
                lat = -lat
            lon = _dms_to_deg(line[40:56])
            if line[39].lower() == "w":
                lon = -lon
            return lat, lon
    raise ValueError("reference position header not found")


def read_station(path: str | os.PathLike) -> StationRecord:
    path = str(path)
    text = _read_text(path)
    header = [ln for ln in text.splitlines() if ln.startswith("#")]
    lat, lon = parse_reference_position(header)
    data = pd.read_csv(io.StringIO(text), names=DATA_COLUMNS, comment="#", sep=r"\s+",
                       index_col=False, usecols=range(len(DATA_COLUMNS)))
    data = data.sort_values("DecYr", kind="stable").reset_index(drop=True)
    return StationRecord(station_code(path), lat, lon, data)


def read_station_list(path: str | os.PathLike) -> list[str]:
    """Station codes from a JSON file of the form ``{"sites": ["ahti", ...]}``."""
    with open(path) as fh:
        return [str(s).lower() for s in json.load(fh)["sites"]]
