# Ghost-lap viewer

A static web page: a 3D track built from real x/y/z positions, up to four laps racing as
ghosts, a live leaderboard with gaps, and telemetry (speed, throttle, brake, gear, time delta)
synced to the cars. Click or drag on any chart to scrub. Space plays and pauses.

```powershell
.venv\Scripts\python export_viewer.py          # writes viewer/data/ (about 43 MB, not in git)
cd viewer
..\.venv\Scripts\python -m http.server 8791 --bind 127.0.0.1
```

Then open http://127.0.0.1:8791. three.js loads from the jsDelivr CDN, so the page needs
internet access.

## Data format

`data/sessions.json` lists the sessions: `tag`, `year`, `circuit`, `session`, `laps`.

`data/<tag>.json` holds one session:

```text
tag, year, circuit, session, lap_length_m
reference: {x, y, z}           the circuit's reference line, metres (500 points, closed loop)
laps: [ {
  id, source                   "real" or "generated"
  driver, team, team_season, lap_time, compound, tyre_age, lap_number
  x, y, z                      metres, 256 points evenly spaced in distance from the start line
  speed (km/h), throttle (%), brake (%), gear, rpm, drs (0/1)
  t                            seconds at each point, from 0 to lap_time
} ]
```

Generated laps from the model use the same lap record with `source: "generated"` and appear
in the lap list with a "generated" tag. `evaluate.py --viewer` writes them to
`data/generated/<tag>.json` (`{"laps": [...]}`); when that file exists, the viewer adds its laps
to the session. A generated lap has no absolute position: `export_viewer.generated_record()`
places it on the circuit's reference line, at the target lap's progress, shifted by the
generated lateral offset.

No team colours, logos or liveries: ghosts use a fixed neutral palette.
