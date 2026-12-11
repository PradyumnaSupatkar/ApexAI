"""Historical F1 data from the Jolpica F1 API (the Ergast-compatible successor), cached on disk.

Since 11 Dec the bulk of the data comes from Jolpica's free (14-day delayed) database dump
(history.py reads it from data/jolpica_dump/); this client only tops up the rounds the dump does
not have yet, e.g. `get_all("2026/22/laps")`. Fetching everything through the API (below) takes
about 18 hours at the rate limit, mostly lap times.

Source: https://api.jolpi.ca/ergast/f1/ (docs: https://github.com/jolpica/jolpica-f1).
Terms (checked 2026-12-11): free for non-commercial use; the data is licensed CC BY-NC-SA 4.0;
a custom User-Agent with a version is required; unauthenticated limits are 4 requests/s burst and
500 requests/hour sustained. This fetcher stays under both (one request every DELAY seconds,
honours Retry-After on 429), sends a generic User-Agent and no personal details, needs no key.

Every response is cached as JSON under data/jolpica/ (gitignored); a rerun only fetches what is
missing, so it can be stopped and resumed at any time. Raw responses are never committed or
published; only derived results are.

Order of fetching (the cheap tables first, laps last because they are ~90% of the requests):
  seasons -> per season: races, qualifying, results -> per race: pit stops (2011+), laps (1996+)

  .venv\\Scripts\\python jolpica.py --from 1996 --to 2026            # everything
  .venv\\Scripts\\python jolpica.py --what races qualifying results  # the small tables only
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "jolpica")
BASE = "https://api.jolpi.ca/ergast/f1/"
UA = "ghost-laps-research/0.1"
DELAY = 7.5          # seconds between network requests: 480/hour, under the 500/hour limit
LIMIT = 100          # the API's maximum page size
_last = [0.0]


def _path(route: str, offset: int) -> str:
    return os.path.join(CACHE, route.strip("/").replace("/", os.sep), f"o{offset:05d}.json")


def get(route: str, offset: int = 0) -> dict:
    """One page of `route` (e.g. '2005/qualifying'), from the cache or the API."""
    p = _path(route, offset)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    url = f"{BASE}{route.strip('/')}.json?limit={LIMIT}&offset={offset}"
    for attempt in range(8):
        wait = DELAY - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ra = e.headers.get("Retry-After")
                time.sleep(max(float(ra) if ra else 60.0, DELAY))
                continue
            if e.code >= 500:
                time.sleep(30 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"giving up on {url}")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(body, f)
    os.replace(tmp, p)
    return body


def get_all(route: str) -> list[dict]:
    """All pages of `route`."""
    pages, off = [], 0
    while True:
        b = get(route, off)
        pages.append(b)
        total = int(b["MRData"]["total"])
        off += int(b["MRData"]["limit"])
        if off >= total:
            return pages


def rounds(season: int) -> list[int]:
    races = [r for b in get_all(f"{season}/races") for r in b["MRData"]["RaceTable"]["Races"]]
    return sorted(int(r["round"]) for r in races)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="y0", type=int, default=1996)
    ap.add_argument("--to", dest="y1", type=int, default=2026)
    ap.add_argument("--what", nargs="+", default=["races", "qualifying", "results", "pitstops", "laps"])
    a = ap.parse_args()
    years = list(range(a.y0, a.y1 + 1))
    t0 = time.time()
    for stage in a.what:            # stage by stage over all seasons, so the small tables finish first
        for y in years:
            if stage in ("races", "qualifying", "results"):
                get_all(f"{y}/{stage}")
            else:
                if stage == "pitstops" and y < 2011:
                    continue
                for rd in rounds(y):
                    get_all(f"{y}/{rd}/{stage}")
            print(f"{stage} {y} done ({(time.time() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
