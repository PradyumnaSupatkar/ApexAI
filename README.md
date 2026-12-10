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
| Lawson / Tsunoda | RB ↔ Red Bull (2025) | not scored: only two races each, too few laps |

### Data

FastF1's source (the F1 live-timing archive) has required an F1 account since
15 Oct 2026, so v2 uses [OpenF1](https://openf1.org), which is free for 2023 onwards.
Car data and position arrive at roughly 3.7 Hz.

Each timed lap is resampled to 256 points spaced evenly by distance (distance from
integrating speed), with 9 channels: speed, throttle, brake, gear, rpm, drs, x, y, z.
Per-lap weather (rain, track and air temperature) and speed-trap readings are stored too;
race-control messages are cached for flag filtering. The processed data and the API cache
are not committed.

Sanity check, 2023 Bahrain qualifying: Verstappen's fastest extracted lap is 1:29.708,
matching his real pole time; integrated lap length 5,378 m vs. 5,412 m official (-0.6%).

**Dataset:** 185 of 186 qualifying and race sessions, 2023–2026 (2025 Baku qualifying has no
data in OpenF1), 128,857 laps extracted.

**Cleaning** (`clean.py`, report in `reports/clean_report.txt`) removes pit in/out laps, lap 1,
laps under yellow/SC/VSC/red flags (from race-control messages), slow laps, laps with a bad
length or position trace, and laps far off the racing line. Wet laps (rain or intermediate/wet
tyres) are kept apart. Result: **86,779 dry laps** and 4,091 wet laps. Channels are scaled by
fixed physical constants. x/y are replaced by a **lateral offset** (metres, signed) from a
per-circuit, per-season reference line, so the racing line has the same meaning on every
track. The model sees 7 channels: speed, throttle, brake, gear, rpm, drs, lateral.

### Splits

`splits.py` writes index files (no copies of the data); report in `reports/splits.txt`.

| Split | Laps | Sessions | What |
|---|---|---|---|
| train | 67,671 | 156 | everything else |
| validation | 10,989 | 24 | whole sessions, so no session is split between train and validation |
| test | 4,493 | 46 | every lap of the four held-out transfers in their 2025 car |
| quarantine | 3,626 | 45 | the same driver-car pairs in 2026, used nowhere |

A check asserts that no test driver-car pair appears in train. The 2026 seasons of the test
pairs are quarantined because they are the same driver in the same car one year later.
Vocabularies (driver, team-season, circuit, compound, session type) come from train only; each
has an unknown token used for classifier-free guidance dropout.

### Model

`diffusion.py`: a conditional diffusion transformer (DiT-style, 15.4M parameters).

- The 256-point lap is cut into 64 patches of 4 points.
- Driver, team-season, circuit, compound and session embeddings, a tyre-age MLP and the
  diffusion time are summed into one condition vector that modulates every block through
  adaLN-Zero (Peebles & Xie, 2023).
- v-prediction, cosine noise schedule in continuous time, DDIM sampling.
- Classifier-free guidance (Ho & Salimans, 2022): each label is dropped to the unknown token
  with probability 0.1 during training, all at once with probability 0.1.
- Training (`train.py`): AdamW, warmup then cosine decay, EMA weights, mixed precision, a
  validation loss on a fixed set of validation laps, atomic checkpoints and resume.
- Samples are post-processed to valid values (integer gear, DRS on/off, pedals 0–100%).

The car for a held-out pair is known to the model (Ferrari 2025 from Leclerc, Williams 2025
from Albon, and so on), and so is the driver (Hamilton from his Mercedes years). Only the
combination is new. That is the test.

Smoke test: trained on 8 laps, samples land 4.4 km/h (speed RMSE) from their own target and
44.6 km/h from the closest other lap; realism after post-processing 0.97–0.99, the same as
real laps (`reports/overfit_check.txt`, `figures/overfit_samples.png`).

### Evaluation

Every held-out pair is scored per circuit and session type (172 cases with all baselines).
Each method is reduced to one representative lap, the fastest in qualifying and the median
lap in the race, and compared with the driver's real representative lap (`metrics.py`):

- lap-time error (from the speed profile) and percentage;
- RMSE along the lap for speed, throttle, brake and lateral offset;
- braking-point error (metres) and apex-speed error (km/h) at the main corners;
- realism: share of points that are physically plausible (value ranges, integer gears,
  gear steps, no full throttle with full brake, RPM/speed ratio inside the band for the gear).

**Baselines without a neural network** (`baselines.py`, `reports/baselines.txt`), all
sessions, mean over 172 cases:

| Method | Lap time error (s) | Speed RMSE (km/h) | Throttle RMSE (%) | Brake RMSE (%) | Braking point (m) | Apex speed (km/h) |
|---|---|---|---|---|---|---|
| nearest real lap: the driver, old car | 1.27 | 9.38 | 12.90 | 18.66 | 23.4 | 5.30 |
| car only: the teammate, new car | 0.51 | 8.41 | 12.55 | 18.51 | 24.4 | 4.40 |
| blend of the two | 0.67 | 7.52 | 10.78 | 16.05 | 23.8 | 4.23 |
| *noise floor: another lap of the same driver and car* | *0.22* | *7.22* | *11.24* | *17.31* | *20.4* | *3.29* |

The car explains more lap time than the driver. Averaging laps lowers RMSE without being a
realistic lap (blend beats the noise floor on speed RMSE), so RMSE alone is not enough.

**Driver-ID judge** (`classifier.py`, reports in `reports/classifier*.txt`): a 1D CNN
(0.44M parameters) that names the driver of a lap from speed, throttle, brake and lateral
offset minus the session's mean lap. On unseen validation sessions it is right 48% of the
time (top-3 75%; about 20 drivers per session). On the held-out transfers, real laps in the
new car, it recognises Ocon (33%) and Hülkenberg (18%) but almost never Hamilton or Sainz:
it mistakes them for their new teammates, so part of what it learnt is the car. A variant
with an adversarial team head (gradient reversal) forgets more of the car: validation 41%,
transfers 19% top-1 (Hamilton 2%, Sainz 3%, Ocon 48%, Hülkenberg 21%). That variant is the
judge for generated laps, and its weakness on Hamilton and Sainz is reported, not hidden.

`evaluate.py` generates 16 ghost laps per case at the target lap's conditions and scores them
exactly like the baselines, plus the judge's rank of the intended driver.

### 3D viewer

`viewer/` is a static three.js page: the track built from real x/y/z, up to four laps racing as
ghosts, a leaderboard with gaps, and synced telemetry (speed, throttle, brake, gear, time
delta) with scrubbing. `export_viewer.py` writes the real laps; `evaluate.py --viewer` adds
generated laps in the same format, placed on the reference line by their generated lateral
offset. No F1 or team logos, colours or liveries. See `viewer/README.md`.

### Honest limits

- OpenF1 samples at about 3.7 Hz, so a 256-point lap is interpolated: braking points are
  resolved to roughly 20 m and short events (gear blips, lift-and-coast) are smoothed.
- Positions are noisy at the metre level; the lateral offset is good for the shape of the line,
  not for centimetre-level differences between drivers.
- Fuel load, tyre state beyond compound and age, setup and traffic are not in the conditions.
  Race laps vary because of them, and the model can only average over it.
- Four test pairs, 24 circuits each. That is enough to compare methods, not to make claims about
  drivers in general.
- The driver-ID judge does not recognise Hamilton or Sainz in their new cars even from real
  laps, so for those two it cannot confirm style transfer.
- Lap times come from the speed profile over the integrated lap length, not from timing.

### Files

| File | Purpose |
|---|---|
| `openf1.py` | Rate-limited OpenF1 client with JSON cache |
| `extract.py` | One session → `data/processed/<year>_<circuit>_<session>.{npz,csv}` |
| `build_dataset.py` | All qualifying and race sessions for 2023–2026 |
| `audit.py` | Dataset audit → `reports/audit.txt` |
| `clean.py` | Filters, wet/dry split, normalisation, lateral offset → `data/clean/` |
| `splits.py` | Train / validation / test / quarantine index files → `reports/splits.txt` |
| `data.py` | Dataset class, vocabularies, condition encoding, guidance dropout |
| `metrics.py` | Lap-time, channel, corner and realism metrics |
| `baselines.py` | No-NN baselines on the test pairs → `reports/baselines.txt` |
| `classifier.py` | Driver-ID judge → `reports/classifier*.txt` |
| `diffusion.py` | The conditional diffusion transformer, sampler, guidance |
| `train.py` | Training with EMA, validation loss, checkpoints, resume, clean stop |
| `overfit_check.py` | Smoke test on a handful of laps |
| `evaluate.py` | Ghost laps for the test pairs, scored against the baselines |
| `export_viewer.py`, `viewer/` | 3D viewer and its data export |
| `cpu_guard.py` | Keeps scripts on the CPU unless run with `--device cuda` |
| `test_*.py` | CPU tests |
| `v1/` | The v1 Streamlit app |

```powershell
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install pandas matplotlib
.venv\Scripts\python build_dataset.py
.venv\Scripts\python clean.py
.venv\Scripts\python splits.py
.venv\Scripts\python baselines.py
.venv\Scripts\python train.py --device cuda --steps 60000 --batch 128 --amp --every 1000 --out checkpoints/dit
.venv\Scripts\python evaluate.py --device cuda --ckpt checkpoints/dit/best.pt --guidance 1 2 3 --viewer
```

### Status

| Step | State |
|---|---|
| Dataset, cleaning, splits | done |
| Metrics, baselines, driver-ID judge | done |
| Diffusion model, overfit test | done |
| 3D viewer with real laps | done |
| Diffusion training | in progress (RTX 3050 Laptop, 4 GB) |
| Ghost laps for the test pairs, scored against the baselines | next |
| Driver style map in the viewer, write-up, demo video | later |
