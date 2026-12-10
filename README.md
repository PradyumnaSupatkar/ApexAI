# ApexAI

Machine learning on Formula 1 telemetry. The project has two versions.

Unofficial research project. Not associated with Formula 1, the FIA or any team.

## Timeline

| Version | When | What |
|---|---|---|
| v1 | May 2026 | Telemetry analytics dashboard (Streamlit), Random Forest pace model, K-Means driver clustering. Code in `v1/`, last state at tag `v1`. |
| v2 | December 2026 onwards | Generative ghost laps: a conditional generative model of whole laps. Work in progress, described below. |

v1 is kept as it was. Its files were moved into `v1/` without changes, and its commit
history is part of this repository's history.

## v2: Ghost laps

A conditional generative model of Formula 1 laps. Pick a driver, a car (team and
season), a track and tyres; the model generates the whole lap (speed, throttle, brake,
gear, RPM, DRS and racing line) and a 3D viewer races it against real laps.

### Research question

Can a generative model separate the driver from the car?

Driver transfers give real answers to "what would driver X do in car Y". Hold those
driver-car pairs out of training, generate them, and compare with what really happened:

| Driver | Move | Held-out pair |
|---|---|---|
| Hamilton | Mercedes → Ferrari (2025) | HAM × Ferrari 2025 |
| Sainz | Ferrari → Williams (2025) | SAI × Williams 2025 |
| Ocon | Alpine → Haas (2025) | OCO × Haas 2025 |
| Hülkenberg | Haas → Sauber (2025) | HUL × Sauber 2025 |
| Lawson / Tsunoda | RB ↔ Red Bull (2025) | swaps within 2025 |

### Data

FastF1's source (the F1 live-timing archive) has required an F1 account since
15 Oct 2026, so v2 uses [OpenF1](https://openf1.org), which is free for 2023 onwards.
Car data and position arrive at roughly 3.7 Hz.

Each timed lap is resampled to 256 points spaced evenly by distance (distance from
integrating speed), with 9 channels: speed, throttle, brake, gear, rpm, drs, x, y, z.
One session is about 1.3 MB on disk (qualifying, float32). Per-lap weather (rain, track
and air temperature) and speed-trap readings are stored too; race-control messages are
cached for flag filtering. The processed data and the API cache are not committed.

Sanity check, 2023 Bahrain qualifying: Verstappen's fastest extracted lap is 1:29.708,
matching his real pole time; integrated lap length 5,378 m vs. 5,412 m official (-0.6%).

### Files

| File | Purpose |
|---|---|
| `openf1.py` | Rate-limited OpenF1 client with JSON cache |
| `extract.py` | One session → `data/processed/<year>_<circuit>_<session>.{npz,csv}` |
| `build_dataset.py` | All qualifying and race sessions for 2023–2026 |
| `audit.py` | Dataset audit: sessions, laps per driver-team pair, failures, lap-length outliers → `reports/audit.txt` |
| `clean.py` | Lap filters, wet/dry split, normalisation, lateral offset from a per-circuit reference line → `data/clean/` |
| `test_clean.py` | CPU checks for `clean.py`, including real pole times for three 2023 sessions |
| `reports/` | Text reports from the audit and the cleaning run |
| `figures/` | Sanity-check plots |
| `v1/` | The v1 Streamlit app |

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install pandas matplotlib
.venv\Scripts\python build_dataset.py
```

### Plan

| Weeks | Work |
|---|---|
| 1 | Dataset for 2023–2026, cleaning, train/test split with transfer pairs held out |
| 2–4 | Conditional diffusion transformer over lap sequences; driver, team-season, circuit and tyre embeddings; classifier-free guidance |
| 4–5 | Evaluation: realism, lap-time error, driver-ID classifier fidelity, held-out transfers |
| 5–7 | Web app: 3D track from real position data, ghost-lap racing, telemetry overlays, driver style map |
| 7–8 | Write-up and demo video |
