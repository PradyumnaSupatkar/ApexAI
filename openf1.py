"""Small OpenF1 client: rate-limited (free tier is ~30 requests/minute), retries, JSON cache.

Small endpoints (sessions, drivers, laps, stints, pit) are cached as JSON under
cache/openf1/. Large per-driver streams (car_data, location) are fetched as CSV and
not cached by default, to keep disk use low.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

BASE = "https://api.openf1.org/v1/"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "openf1")
MIN_INTERVAL = 2.1  # seconds between requests (~28/min, under the free limit)
_last = [0.0]


def _get(endpoint: str, params: dict, as_csv: bool = False, retries: int = 6) -> bytes:
    q = dict(params)
    if as_csv:
        q["csv"] = "true"
    url = BASE + endpoint + "?" + urllib.parse.urlencode(q, safe="<>=:")
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ghost-laps-research/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b"[]" if not as_csv else b""
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(10 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"OpenF1 request failed after {retries} attempts: {url}")


def get_json(endpoint: str, **params) -> list:
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha1((endpoint + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:16]
    path = os.path.join(CACHE, f"{endpoint}-{key}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    data = json.loads(_get(endpoint, params) or b"[]")
    if isinstance(data, dict):  # {"detail": "No results found."}
        data = []
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def get_frame(endpoint: str, **params) -> pd.DataFrame:
    raw = _get(endpoint, params, as_csv=True)
    if not raw.strip():
        return pd.DataFrame()
    df = pd.read_csv(io.BytesIO(raw))
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True, format="ISO8601")
        df = df.sort_values("date").reset_index(drop=True)
    return df
