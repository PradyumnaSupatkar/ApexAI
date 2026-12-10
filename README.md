# Ghost laps

A conditional generative model of Formula 1 laps. Pick a driver, a car (team and
season), a track and tyres; the model generates the whole lap (speed, throttle, brake,
gear, RPM, DRS and racing line) and a 3D viewer races it against real laps.

Unofficial research project. Not associated with Formula 1, the FIA or any team.

## Research question

**Can a generative model separate the driver from the car?**

Driver transfers give real answers to "what would driver X do in car Y". Hold those
driver-car pairs out of training, generate them, and compare with what really happened:

| Driver | Move | Held-out pair |
|---|---|---|
| Hamilton | Mercedes → Ferrari (2025) | HAM × Ferrari 2025 |
| Sainz | Ferrari → Williams (2025) | SAI × Williams 2025 |
| Ocon | Alpine → Haas (2025) | OCO × Haas 2025 |
| Hülkenberg | Haas → Sauber (2025) | HUL × Sauber 2025 |
| Lawson / Tsunoda | RB ↔ Red Bull (2025) | swaps within 2025 |

## Data

FastF1's source (the F1 live-timing archive) has required an F1 account since
15 Oct 2026, so this project uses [OpenF1](https://openf1.org), which is free for 2023
onwards. Car data and position arrive at roughly 3.7 Hz.

Each timed lap is resampled to 256 points spaced evenly by distance (distance from
integrating speed), with 9 channels: speed, throttle, brake, gear, rpm, drs, x, y, z.
One session is about 1.3 MB on disk (qualifying, float32). Per-lap weather (rain, track and air temperature) and speed-trap readings are stored too; race-control messages are cached for flag filtering.

Sanity check, 2023 Bahrain qualifying: Verstappen's fastest extracted lap is 1:29.708,
matching his real pole time; integrated lap length 5,378 m vs. 5,412 m official (-0.6%).

| File | Purpose |
|---|---|
| `openf1.py` | Rate-limited OpenF1 client with JSON cache |
| `extract.py` | One session → `data/processed/<year>_<circuit>_<session>.{npz,csv}` |
| `build_dataset.py` | All qualifying and race sessions for 2023–2026 |

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install pandas matplotlib
.venv\Scripts\python build_dataset.py
```

## Plan

| Weeks | Work |
|---|---|
| 1 | Dataset for 2023–2026, cleaning, train/test split with transfer pairs held out |
| 2–4 | Conditional diffusion transformer over lap sequences; driver, team-season, circuit and tyre embeddings; classifier-free guidance |
| 4–5 | Evaluation: realism, lap-time error, driver-ID classifier fidelity, held-out transfers |
| 5–7 | Web app: 3D track from real position data, ghost-lap racing, telemetry overlays, driver style map |
| 7–8 | Write-up and demo video |
