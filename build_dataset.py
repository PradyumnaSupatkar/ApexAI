"""Extract every qualifying and race session for the given seasons (default 2023-2026).

Safe to stop and re-run: finished sessions are skipped. One failing session is logged and
skipped. Progress lines go to stdout; failures also to data/build_errors.log.

  .venv\\Scripts\\python build_dataset.py --years 2023 2024 2025 2026
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import time
import traceback

import openf1
from extract import OUT, extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025, 2026])
    ap.add_argument("--sessions", nargs="+", default=["Qualifying", "Race"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    err_log = os.path.join(os.path.dirname(OUT), "build_errors.log")
    now = dt.datetime.now(dt.timezone.utc)

    todo = []
    for y in a.years:
        for name in a.sessions:
            for s in openf1.get_json("sessions", year=y, session_name=name):
                end = dt.datetime.fromisoformat(s["date_end"])
                if s.get("is_cancelled") or end > now - dt.timedelta(days=1):
                    continue
                todo.append(s)
    todo.sort(key=lambda s: s["date_start"])
    print(f"{len(todo)} sessions to process", flush=True)

    t0 = time.time()
    for i, s in enumerate(todo, 1):
        label = f"{s['year']} {s['circuit_short_name']} {s['session_name']}"
        try:
            extract(s, verbose=False)
        except Exception as e:  # keep going; log and move on
            with open(err_log, "a", encoding="utf-8") as f:
                f.write(f"{label}: {e!r}\n{traceback.format_exc()}\n")
            print(f"FAILED {label}: {e!r}", flush=True)
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] {label}  elapsed {el/60:.0f} min, "
              f"eta {el/i*(len(todo)-i)/60:.0f} min", flush=True)
    print("DATASET DONE", flush=True)


if __name__ == "__main__":
    main()
