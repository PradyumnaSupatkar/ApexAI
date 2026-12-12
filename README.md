# ApexAI

Machine learning on Formula 1 telemetry. The project has two versions.

Unofficial project, not affiliated with Formula 1, the FIA or any team. F1 trademarks belong to Formula One Licensing B.V.

## Timeline

| Version | When | What |
|---|---|---|
| v1 | May 2026 | Telemetry analytics dashboard (Streamlit), Random Forest pace model, K-Means driver clustering. Code in `v1/`, last state at tag `v1`. |
| v2 | December 2026 | Generative ghost laps: a conditional generative model of whole laps, tested on the 2025 driver transfers. Described below. |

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
| quarantine | 3,626 | 45 | the same driver-car pairs in 2026; used once, for run 5 (now spent) |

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
lap in the race, and compared with the driver's real representative lap (`metrics.py`).

**Headline metrics:** lap-time error (from the speed profile), and at the main corners the
braking-point error (metres) and apex-speed error (km/h). Each is a mean over cases with a
95% bootstrap interval (10,000 resamples of cases). Cases of one driver are correlated (same
car, same season), so the intervals are somewhat optimistic.

**Secondary:** RMSE along the lap for speed, throttle, brake and lateral offset, and realism
(the share of physically plausible points: value ranges, integer gears, gear steps, no full
throttle with full brake, RPM/speed ratio inside the band for the gear). Speed RMSE is not a
headline metric: the blend baseline is only 0.3 km/h from the noise floor, and RMSE rewards
averaged, smoothed laps over realistic ones.

**Baselines without a neural network** (`baselines.py`, `reports/baselines.txt`), all
sessions, mean [95% CI] over 172 cases:

| Method | Lap time error (s) | Braking point error (m) | Apex speed error (km/h) |
|---|---|---|---|
| nearest real lap: the driver, old car | 1.27 [1.10, 1.45] | 23.4 [20.2, 27.1] | 5.30 [4.81, 5.84] |
| car only: the new teammate, same car | 0.51 [0.44, 0.58] | 24.4 [20.8, 28.8] | 4.40 [3.76, 5.46] |
| blend of the two | 0.67 [0.57, 0.76] | 23.8 [19.4, 29.1] | 4.23 [3.56, 5.11] |
| *noise floor: another lap of the same driver and car* | *0.22 [0.17, 0.27]* | *20.4 [17.7, 23.7]* | *3.29 [2.88, 3.93]* |

The car explains more lap time than the driver. Corner errors barely separate the baselines:
their intervals overlap each other and sit close to the noise floor, so lap time is the metric
that separates methods, and the corner metrics mainly check that a method is no worse than
real laps.

Braking points and apexes are located between grid points (the linear crossing of the brake
threshold, a parabola through the minimum), so they are not limited to the grid spacing of
about 20 m. That moved the noise floor only from 20.4 to 21.0 m, so the grid was not the
limit. On same-driver lap pairs the median error per corner is 10 m and the mean 20 m: about 7%
of corners are off by more than 50 m because the braking zone is ambiguous (a dab of brake, a
different brake run). The source limits it too: at a typical braking speed of 264 km/h one raw
OpenF1 sample (3.7 Hz) covers 20 m. Medians over corners (in the reports as secondary metrics)
lower the levels but do not separate the baselines either: differences between drivers at
single corners are below what this data can measure.

**Main result: the model against car_only, pair by pair.** car_only is the new teammate's lap
in the same car: the right car with the wrong driver, and the strongest baseline on lap time.
A model that only learnt the car would at best tie it. `evaluate.py` compares the model with
car_only on the same cases (paired bootstrap of the difference in each headline metric, plus
the share of cases the model wins), for each of the four pairs and overall. The guidance value
for this result is fixed in advance (w = 1); other values are reported as a sensitivity check.

**Style judge: within-car teammate classifier** (`teammate_judge.py`,
`reports/teammate_judge.txt`). A judge that names one of 31 drivers can recognise the car
instead of the driver: the first version (`classifier.py`) called Hamilton's real Ferrari laps
"Leclerc" and Sainz's Williams laps "Albon". The judge therefore only ever chooses between
drivers of the same car in the same session (Hamilton vs Russell on Mercedes laps, Leclerc vs
Sainz on Ferrari laps, ...), so the car carries no signal. For the test it chooses Hamilton vs
Leclerc on Ferrari 2025 laps, Sainz vs Albon, Ocon vs Bearman and Hülkenberg vs Bortoleto.
Neither driver's laps in those cars were used to train it, and those pairs were never trained
directly.

Training is balanced (inside each car-session group every driver carries the same weight),
and each test pair is calibrated: an offset on the judge's log-odds puts half of the new
teammate's real 2025 laps on each side of 0.5. The calibration uses only the teammate's laps,
never the test driver's. Without it the judge leans heavily towards the test drivers (it called
65–88% of the teammates' laps theirs), probably because they are veterans with far more
training laps than their 2025 teammates.

| Pair | Balanced accuracy (calibrated) | AUC |
|---|---|---|
| Hamilton vs Leclerc, Ferrari 2025 | 0.62 | 0.69 |
| Sainz vs Albon, Williams 2025 | 0.64 | 0.72 |
| Ocon vs Bearman, Haas 2025 | 0.72 | 0.87 |
| Hülkenberg vs Bortoleto, Sauber 2025 | 0.56 | 0.61 |
| mean | 0.64 | 0.72 |

On validation sessions (teammates it was trained on) it is right 75% of the time (balanced;
chance 50%). With the threshold at the teammate's median, balanced accuracy cannot exceed 0.75,
so AUC is the threshold-free measure. The judge is useful but weak, so a generated lap is read
against real laps: it should score near the driver's real lap and above the teammate's real
lap (the car_only lap). `evaluate.py` judges all 16 samples per case.

### Results, model v1 (first trained model, 11 Dec 2026)

Model: 60,000 steps, batch 128, about 2 h on an RTX 3050 Laptop (best validation loss at step
59,000). 16 samples per case, 50 DDIM steps. Full report: `reports/model_eval.txt`.

**Main result: the model does not yet beat the teammate-in-new-car baseline.** Model (w = 1, fixed
in advance) minus car_only, same cases, negative = model better:

| Pair | Lap time error (s) | Model wins | Braking point (m) | Apex speed (km/h) |
|---|---|---|---|---|
| Hamilton, Ferrari | +0.32 [0.14, 0.54] | 31% | +3.9 [-1.3, 9.4] | +1.6 [0.9, 2.4] |
| Sainz, Williams | +0.33 [0.13, 0.52] | 27% | -1.6 [-4.8, 1.6] | +0.8 [0.2, 1.5] |
| Ocon, Haas | +0.30 [0.03, 0.57] | 43% | -7.0 [-20.9, 3.1] | -0.8 [-4.8, 1.5] |
| Hülkenberg, Sauber | +0.50 [0.28, 0.72] | 23% | -0.8 [-7.3, 5.4] | +1.3 [0.7, 1.8] |
| all four (172 cases) | +0.36 [0.25, 0.47] | 31% | -1.4 [-5.6, 2.1] | +0.7 [-0.4, 1.4] |

Lap-time error: model 0.87 s [0.76, 0.98], car_only 0.51 s, driver in the old car 1.27 s, noise
floor 0.22 s. So the model has learnt much of the new car (it is well ahead of the driver's
old-car laps), but its laps are further from the truth than simply taking the teammate's lap.
Corner errors are a tie, as they are for every method at this data resolution.

**Style: guidance moves the laps towards the driver's style, at a cost in lap time.** Mean
calibrated P(test driver) from the within-car judge:

| Pair | Driver's real lap | Teammate's real lap | Model w = 1 | Model w = 2 | Model w = 3 |
|---|---|---|---|---|---|
| Hamilton | 0.74 | 0.59 | 0.60 | 0.66 | 0.67 |
| Sainz | 0.82 | 0.64 | 0.75 | 0.84 | 0.86 |
| Ocon | 0.92 | 0.59 | 0.69 | 0.88 | 0.93 |
| Hülkenberg | 0.48 | 0.62 | 0.48 | 0.51 | 0.52 |
| all four | 0.75 [0.69, 0.80] | 0.61 [0.55, 0.66] | 0.63 [0.60, 0.67] | 0.73 [0.69, 0.76] | 0.75 [0.71, 0.79] |

At w = 2–3 the judge scores the generated laps like the driver's own real laps and above the
teammate's, for Sainz and Ocon clearly, for Hamilton partly. For Hülkenberg the judge cannot
tell him from Bortoleto even on real laps, so it says nothing there. But stronger guidance makes
lap time worse (1.00 s at w = 2, 1.10 s at w = 3). The other guidance values are a sensitivity
check, not the main result: they were not fixed in advance.

What this supports, honestly: the model transfers some of the driver's style into a car he
never drove for the model, as judged by a within-car classifier, and it gets most of the way
from the old car's pace to the new car's. It does not yet predict a held-out driver's laps more
accurately than his new teammate's laps do.

### Model v2: session anchor

Why v1 loses to car_only, from the signed lap-time errors (generated minus real):

- Qualifying: the generated laps are too fast on average (-0.53 s, std 0.81, 88 cases; both
  times from the speed profile). v1 kept the fastest of
  16 samples, the rule for real laps; the minimum of 16 random draws is an extreme value, so it
  is biased fast. That is an evaluation choice, not the model: `evaluate.py` now offers other
  reduction rules (nearest the median time, pointwise median or mean of the samples) and picks
  one on validation sessions, never on the test set.
- Race: little bias (+0.21 s) but a wide spread (std 1.27 s, 93 cases). v1 knows nothing about the session's pace
  (fuel, track evolution, wind, temperature), while car_only is a real lap from the same session.

The fix is also the research question: take the car's pace from data and the driver from the
embedding. The v2 model (`anchor.py`) gets a reference lap as an extra input: a real lap of the
other driver of the same car in the same session, plus that driver's identity, and optionally
predicts the difference from it. In training the reference is one of the teammate's three laps
nearest in lap number. **At test time the reference is the teammate's real lap, exactly the
information the car_only baseline uses, so the comparison stays fair.** Classifier-free guidance
acts on the driver label only; the reference and the car are never dropped. Guidance 0 is then
"the teammate's lap adjusted with no driver information", which tests directly whether the
driver embedding moves the teammate's lap towards the driver's real lap.

Overfit check: on a handful of laps, samples land 0.6 km/h from their targets and as far from
the reference as the real target is, so the model does not just copy the reference
(`reports/overfit_check_anchor.txt`).

Two variants were trained for 30,000 steps each (about 50–70 min on the RTX 3050 Laptop):

- **v2**: the residual session anchor described above.
- **v2b**: v2 plus where the target and the reference sit in the session (both lap numbers, their
  gap, the reference's tyre age and compound), trained with references drawn from anywhere in the
  session half the time. It was built for races, where the teammate's median lap often comes from
  another phase of the race and errors grow with the gap for every method (car_only: 0.32 s when
  the two laps are within 5 laps of each other, 1.07 s when more than 15 apart).

**Selection, on validation only** (200 cases; `reports/selection_v2.txt`, written before the test
run). v2b did not help races: v2b minus v2 was −0.008 s [−0.125, +0.107] on race lap time, better
in 50% of race cases, and −0.01 s overall. So v2 was kept. Its best setting was guidance 1 with
the pointwise median of 16 samples (lap-time error 0.629 s, car_only 0.617 s): a tie with
car_only on validation, better in qualifying (−0.08 s), worse in races (+0.11 s).

### Results, model v2 (test, 11 Dec 2026)

One test run, with the settings fixed on validation: v2, guidance 1, median of 16 samples, 50
DDIM steps. 174 cases (7 of the 181 have no teammate lap, so neither the model nor car_only can
run). Full report: `reports/model_eval_test_v2.txt`.

![Lap time: model vs the teammate in the same car](figures/lap_time_vs_baselines.png)

**Lap time: v2 halves v1's gap but still loses to the teammate's lap.** Model minus baseline,
paired, negative = model better:

| Pair | vs car_only (s) | Model wins | vs car_only_nearest (s) | Driver-label ablation (s) |
|---|---|---|---|---|
| Hamilton, Ferrari | +0.21 [0.07, 0.36] | 33% | +0.30 [0.14, 0.48] | +0.13 [0.06, 0.20] |
| Sainz, Williams | +0.21 [0.04, 0.40] | 32% | +0.13 [−0.10, 0.35] | +0.03 [−0.04, 0.10] |
| Ocon, Haas | +0.01 [−0.19, 0.19] | 42% | −0.05 [−0.29, 0.16] | −0.14 [−0.25, −0.03] |
| Hülkenberg, Sauber | +0.22 [0.09, 0.35] | 32% | +0.12 [−0.11, 0.32] | +0.13 [0.06, 0.20] |
| all four (174 cases) | **+0.16 [0.08, 0.24]** | **35%** | +0.13 [0.02, 0.23] | **+0.03 [−0.01, 0.08]** |

Lap-time error: model 0.67 s [0.59, 0.74], car_only 0.50 s, the driver in his old car 1.27 s,
noise floor 0.22 s. The model's laps are too fast on average (−0.27 s in qualifying, −0.42 s in
races), with or without the driver label; car_only has almost no bias (−0.08 s, −0.03 s).

**The driver label does not help on test.** The ablation column is the same model with the
driver label dropped (guidance 0). On validation, dropping it cost 0.06 s [0.02, 0.10]; on the
held-out transfers it is +0.03 s [−0.01, 0.08] overall: it helps Ocon (−0.14 s), makes no
difference for Sainz and hurts Hamilton and Hülkenberg (+0.13 s each).

![Braking points vs the teammate's lap](figures/braking_points.png)

**Braking points: no driver effect, and averaging explains the corner metrics.** Paired, minus
car_only: the model −1.1 m [−4.0, 1.9] (closer in 64% of cases), the model without the driver
label −1.2 m, and an average of 16 of the teammate's own laps −6.0 m. The averaged teammate lap
beats the model by 4.9 m [1.5, 8.9]. On validation the model's −3.2 m [−5.7, −0.6] looked like a
win; the same two controls showed then that half of it was averaging and none of it came from the
driver label, and the test confirms it. At OpenF1's sample rate, a smoother lap scores better on
corner metrics whoever drives it.

**Style judge.** Mean calibrated P(test driver): the driver's real laps 0.74, the teammate's real
laps 0.61, the model 0.49, the model without the driver label 0.44. The label moves the laps
slightly towards the driver, but the generated laps look less like the driver than the teammate's
own laps do (Ocon 0.24). v1 scored 0.63 here: the anchor buys lap time by staying close to the
teammate's lap, and gives up style.

**Why validation said "tie" and the test says "loss".** On validation the sessions are new, but
every driver had driven that car in training sessions; only the test pairs are new driver-car
combinations, which is the transfer the research question is about. The validation number is
also the best of 32 settings, so it is optimistic. Validation was right to rank v2 above v1 (the
test gap fell from +0.36 s to +0.16 s) and wrong about where it would land.

### Shrink rule and the quarantine run (runs 4 and 5, 11 Dec 2026)

**Why.** On test, v2's change to the teammate's lap pointed the right way but overshot: its
predicted lap-time change correlated with the real one, but with too much spread and a fast bias.
The shrink rule keeps only part of the change: teammate lap + alpha × (median of 16 samples −
teammate lap). alpha 0 is car_only, alpha 1 is v2 as tested. No retraining.

**Selection.** alpha chosen on validation only: 0.7 in qualifying, 0.2 in races
(`reports/selection_shrink.txt`). On validation it beat car_only by 0.09 s in qualifying and
0.04 s in races; with alpha re-chosen out of bag, −0.08 s [−0.16, +0.02] and −0.03 s
[−0.07, +0.03]. The rule was designed after run 3's results were seen, so the 2025 test rescored
with it (run 4) is after-the-fact. The clean check is run 5 on the quarantine set. Primary
result, extra comparisons and wording ("beats" only if the CI is entirely below 0, "matches" if
it contains 0, "loses" if it is entirely above 0) were committed before either run. Before run 5,
a 6-case smoke test with a 4-step sampler checked that the quarantine split ran; its numbers were
not used for anything.

**What the quarantine set tests.** 2026 is each driver's second season with the team (Sauber
became Audi), and 2026 brings new car rules. So run 5 tests driver-car pairs the model never saw,
one year after the move, not first-season transfers. No fitted part (normalisation, vocabularies,
bands, judge, alphas) used any 2026 lap of these pairs; the check is in the selection file.

| Lap-time error, minus car_only (s) | Run 4: 2025 test (after-the-fact) | Run 5: quarantine 2026 |
|---|---|---|
| **shrink**, qualifying | +0.04 [−0.02, 0.10] | +0.08 [−0.01, 0.16] |
| **shrink**, races | −0.02 [−0.06, 0.02] | −0.01 [−0.08, 0.05] |
| **shrink**, all | **+0.01 [−0.03, 0.05]**, wins 43% | **+0.03 [−0.02, 0.09]**, wins 42% |
| raw v2 (alpha 1), all | +0.16 [0.08, 0.24] | +0.30 [0.20, 0.40] |
| shrink without the driver label, all | −0.02 [−0.06, 0.02] | −0.00 [−0.06, 0.05] |
| driver ablation (shrink minus shrink without the label) | +0.03 [0.01, 0.05] | +0.04 [0.01, 0.06] |
| shrink minus car_only_nearest, all | −0.02 [−0.11, 0.06] | −0.06 [−0.17, 0.04] |
| shrink minus car_only_mean, all | −0.03 [−0.08, 0.03] | −0.06 [−0.12, 0.01] |

Lap-time error on the quarantine set: car_only 0.49 s, shrink 0.53 s, raw v2 0.79 s. Signed bias
(generated minus real): raw v2 −0.20 s in qualifying and −0.42 s in races, shrink −0.17 s and
−0.05 s, car_only +0.06 s and +0.10 s.

**Reading.** By the wording rule, the shrink rule **matches car_only** in both runs, in qualifying,
races and overall. Raw v2 **loses** again, by more on the 2026 laps (+0.30 s). The driver-label
ablation **loses** in both runs: the label makes the lap slightly worse (+0.03 s, +0.04 s). So the
shrink rule closes the gap by pulling the lap back towards the teammate's, not by adding driver
information. Braking points: shrink minus car_only −0.1 m [−2.6, 2.6], it matches. The judge on
2026 (with the 2025 calibration, so only the order is meaningful): the driver's real laps 0.53,
shrink 0.46, the teammate's laps 0.41.

**All test runs so far** (lap-time error of the model minus car_only, paired; every run is reported):

| Run | Model | Settings | Cases | Model − car_only (s) | Model wins |
|---|---|---|---|---|---|
| 1 | v1, 60k steps | guidance 1 (fixed in advance), fastest of 16 (qualifying) / median (race) | 172 | +0.36 [0.25, 0.47] | 31% |
| 1b | v1 | guidance 2 and 3 in the same run, as a sensitivity check | 172 | worse: model error 1.00 s and 1.10 s | – |
| 2 | v1 | the rule chosen on validation (the same rule as run 1) | 174 | +0.37 [0.26, 0.48] | 31% |
| 3 | v2, 30k steps | guidance 1, median of 16, chosen on validation | 174 | **+0.16 [0.08, 0.24]** | **35%** |
| 4 | v2, shrink rule | alpha 0.7 / 0.2 chosen on validation; 2025 test rescored from run 3's samples, **after-the-fact** | 174 | +0.01 [−0.03, 0.05] | 43% |
| 5 | v2, shrink rule | the same settings; quarantine (the four pairs in 2026), sampled once | 162 | **+0.03 [−0.02, 0.09]** | **42%** |

**Conclusion.** Giving the model the teammate's real lap from the same session took it from far
behind the strongest baseline to 0.16 s behind it, but not past it. Over these four transfers the
model does not separate the driver from the car well enough to predict a new driver's lap better
than his teammate's lap does: the driver label helps one pair of four, the judge rates the laps
less like the driver than the teammate's own laps, and the corner-level gains are explained by
averaging. The shrink rule (runs 4 and 5) brings the model level with car_only, but the driver
label still adds nothing. The next phase splits the problem: pace from decades of teammate
comparisons in lap-time data, style from telemetry.

## v3: separating the driver from the car (in progress)

Plan: pace (how fast a driver is, apart from the car) from decades of teammate comparisons in
lap-time data; style (braking, throttle) from the 2023+ telemetry. Held-out runs are
pre-registered in `reports/selection_*.txt` and all reported, as above.

### Phase A: historical data (11 Dec 2026)

**Source.** Jolpica F1 (https://github.com/jolpica/jolpica-f1), the community successor to the
Ergast API. Terms (checked 11 Dec 2026): free for non-commercial use; the data is licensed
CC BY-NC-SA 4.0; reselling or repackaging it is not allowed. The bulk comes from Jolpica's free
database dump (14 days delayed, CSV, SHA-256 checked); the two 2026 rounds it lacks come from the
API (limit 500 requests/hour, custom User-Agent, no key). Raw data stays in `data/` and is never
committed or published; only derived results are. Credit: historical results and lap times from
Jolpica F1, CC BY-NC-SA 4.0.

**Coverage.**
- Race results and lap times: every race 1996–2026 (591 races). Pit stops from 2011.
- Qualifying times: complete from 2003. In 1996–2002 the source has only 1–10 rounds per season.
- Qualifying formats differ: 1996–2002 one open hour on low fuel; 2003–2005 one lap on race fuel;
  2006–2009 knockout with Q3 on race fuel; 2010 onwards knockout on low fuel.

**Tables** (`history.py` → `data/history/`, summary in `reports/history.txt`):
- **Qualifying:** best time per segment. Teammates are compared in the latest segment both
  reached, never in Q3 in 2006–2009 (race fuel). Gaps above 5% are flagged (1% of pairs), not
  dropped.
- **Race pace:** median clean lap per driver and race. Dropped: lap 1, pit-in and pit-out laps
  (from 2011; earlier only the next rule catches them), laps over 107% of the driver's median, and
  drivers with fewer than 10 clean laps or a mechanical retirement.
- **Status:** finished, mechanical, other (accident, collision, ...) or did not start.
- **Probably wet:** the pole time against the same circuit two seasons either side, net of
  season-wide changes. 32 of 508 qualifying sessions are flagged; the top of the list matches
  known wet sessions (Istanbul 2020, Styria 2020, Interlagos 2013 and 2024). Layout changes can
  also trip it (Bahrain 2010).
- **Moves:** a stint is a run of races with one team, where team means the organisation, so
  renames such as Toro Rosso → AlphaTauri → RB are one team. A move is a new stint after the
  driver's first F1 race. That covers changes between seasons, mid-season swaps and returns to an
  old team (Hülkenberg to Sauber in 2025). Usable moves for a qualifying backtest (at least 3
  sessions against the new teammate, and earlier qualifying data):
  - 1996–2009: 63;
  - 2010–2024: 75;
  - 2025–2026: 13.

**ID map:** `reports/id_map_openf1.csv` maps the 96 OpenF1 driver-team-years of 2023–2026 to
Jolpica driver and constructor ids (`id_map.py`). Teams are mapped by hand, and every row is
confirmed by a race entry.

### Phase B: the teammate network (12 Dec 2026)

**Question.** Teams change drivers often enough that, over 30 years, almost every driver has been
compared with several teammates. Does that network of comparisons predict how a driver will fare
against a **new** teammate after a move, better than assuming they are equally fast? That
"zero gap" assumption is car_only's assumption in the ghost-lap work.

**Model** (`network.py`). For each qualifying session, the gap between two teammates in the
latest segment both reached, in percent. The car and the track state cancel within a team. The
gap is modelled as:
- the difference of the two drivers' pace, each a random walk across seasons;
- plus a **new-team penalty** that fades with races done in the new team;
- plus Student-t noise.

It is fitted by reweighted least squares. A Gibbs sampler draws the full posterior for the final
fit.

**Evaluation, fixed in advance** (`reports/selection_network.txt`, `selection_network_race.txt`).
A rolling backtest: to predict season Y, fit only on seasons before Y. The units are drivers who
moved team, paired with their new teammate; both need earlier data, and they need at least 3
sessions together. The score is the error of the predicted season-mean gap against zero-gap and a
one-step chain baseline. Settings were chosen on 1997–2009 (development: 2,304 settings, then one
pre-registered amendment). 2010–2024 (test) and 2025–2026 (telemetry era) were each run once.

| Network minus zero-gap (error in % of lap time) | Qualifying | Race pace |
|---|---|---|
| Development 1997–2009, nested estimate | +0.028 [−0.047, +0.103] (45 moves) | −0.027 [−0.090, +0.038] (48) |
| **Test 2010–2024** | **−0.013 [−0.056, +0.031]** (53) | **+0.008 [−0.039, +0.055]** (51) |
| Telemetry era 2025–2026 | −0.009 [−0.198, +0.156] (8) | −0.165 [−0.363, +0.023] (7) |
| Test, minus the one-step chain | −0.191 [−0.272, −0.113] | −0.235 [−0.377, −0.108] |

**Reading.**
- **Zero gap:** by the pre-registered wording, the network **matches zero-gap** everywhere. Its
  predictions carry real signal (correlation 0.33 with the actual gaps on test). But movers end
  up very close to their new teammates (mean absolute season gap 0.29%), and the predictable
  part is small next to that.
- **Chain baseline:** the network clearly **beats** the naive one-step chain. A careful network
  is better than a naive comparison, but not better than "equal".
- **Interval coverage:** the 80% intervals cover 70% (qualifying) and 78% (race) of test moves, and 50% and 71% in the
  small telemetry era: too narrow.

![New-team penalty](figures/new_team_penalty.png)

**The new-team penalty is real, small and short.** Over 1996–2026 a mover qualifies 0.125%
[0.052, 0.197] slower than his settled pace at his first race with a new team. That is about
0.11 s on a 90 s lap. It fades with an e-folding time of about 4 races; the free per-race
estimates above follow the same curve. Over a season it averages about 0.02 s, so it **does not
explain** v2's 0.27 s fast bias on the 2025 transfers (hypothesis 1 of the plan). The bias must
come from elsewhere, for example the driver embedding carrying the old car (hypothesis 2, which
the driver-label ablation supports).

![Driver effects](figures/driver_effects.png)

**Driver effects** for the 2026 grid, as model estimates of qualifying pace relative to the
average of these drivers, with intervals. They rank drivers plausibly. Most intervals overlap,
and the network test above shows how little they add when predicting a new pairing. They are
estimates, not verdicts. The teammate graph is one connected component for 1996–2009, and for
1996–2026 apart from one isolated pair (`reports/network_final.txt`).

### Phase C: pace from the network, shape from the ghost-lap model (12 Dec 2026)

**Idea.** v2 draws a lap's shape well but gets its pace wrong on transfers. The teammate network
predicts pace but has no shape. Phase C combines the two:
- **netscale:** v2's lap, with its speed trace scaled by one factor so that its lap time equals
  the network's prediction (the teammate's time × exp(predicted gap)).
- **net_mate:** the teammate's lap re-timed the same way. It has the same pace and the
  teammate's shape, so netscale minus net_mate isolates the shape.

**Setup.**
- The v2 recipe was retrained without two new held-out sets (`splits.py`): **valc**, 6 moves from
  2023/2025, for development, and **test2026**, 5 pairs of 2026 moves, run once.
- The style judge was retrained the same way.
- The method was fixed in `reports/selection_phase_c.txt` before the full valc run, and the valc
  outcome was recorded there before the test run. One design change came earlier, after a 6-case
  smoke test on valc whose output I had seen (see the correction in that file).

| netscale minus car_only (95% CI) | lap time (s) | braking point (m) | apex speed (km/h) |
|---|---|---|---|
| valc (development, 205 cases) | −0.11 [−0.14, −0.07] beats | −4.0 [−6.9, −1.1] beats | −0.39 [−0.60, −0.19] beats |
| **test2026 (once, 133 cases)** | **−0.00 [−0.07, +0.07] matches** | **−6.1 [−9.4, −3.1] beats** | **+0.37 [+0.14, +0.60] loses** |
| test2026, against car_only_mean (the averaging control) | −0.13 [−0.24, −0.02] | −2.5 [−5.6, +0.4] | −0.32 [−1.18, +0.33] |
| test2026, against the raw model (model_w1) | −0.88 [−1.08, −0.67] | −4.3 [−7.2, −1.5] | −1.68 [−1.99, −1.39] |

**Reading.**
- **Pace.** Re-timing with the network removes the generative model's pace error: 0.88 s better
  lap-time error than the raw model on 2026. It brings the model to car_only's level, not below
  it. That fits phase B: the network matches "equal pace" on new pairings. On valc it beat
  car_only, mostly through one large teammate gap (Tsunoda vs Verstappen, 2025); in 2026 the
  gaps were small.
- **Shape.** On braking points, netscale beats the teammate's real lap in both sets. But against
  car_only_mean, an average of the teammate's own laps, the gain is within the interval. That is
  consistent with averaging rather than driver-specific braking. Apex speeds are slightly worse
  than car_only on 2026.
- **Style.** The within-car judge gives netscale 0.52 [0.45, 0.59] on 2026, against 0.46 for the
  teammate's real lap and 0.61 for the driver's real lap. There is no clear sign of the driver's
  own style.

**Conclusion of v3.** Over 30 years of teammate data and two generative attempts, a driver's
pace with a new team is predicted about as well by "as fast as the new teammate" as by any model
here. The new-team penalty is real but small (about 0.1 s at the first race, down to about a third of that after 4 races and near zero by 10).
The best ghost lap combines the network's pace with the model's shape. It matches the teammate's
lap on time and beats it on braking points, but that braking gain is consistent with averaging,
not demonstrably the driver's own braking.

### 3D viewer

`viewer/` is a static three.js page: the track built from real x/y/z, up to four laps racing as
ghosts, a leaderboard with gaps, and synced telemetry (speed, throttle, brake, gear, time
delta) with scrubbing. `export_viewer.py` writes the real laps; `evaluate.py --viewer` adds
generated laps in the same format, placed on the reference line by their generated lateral
offset. No F1 or team logos, colours or liveries. See `viewer/README.md`.

**Showcase site** (`docs/`, for GitHub Pages): the same viewer in showcase mode, with 48 test
cases (each pair at six circuits, qualifying and race) from the v2 test run. Each case races four
laps: the driver's real lap, the teammate's real lap (car_only), the model's lap and the model
without the driver label, plus a results panel with the per-pair numbers above. All lap times on
the site are integrated from the speed trace, as in the evaluation. `build_showcase.py` rebuilds
it from a test run; serve `docs/` over http to view it locally. Laid out for desktop browsers.

### Honest limits

- OpenF1 samples at about 3.7 Hz, so a 256-point lap is interpolated: braking points are
  resolved to roughly 20 m and short events (gear blips, lift-and-coast) are smoothed.
- Positions are noisy at the metre level; the lateral offset is good for the shape of the line,
  not for centimetre-level differences between drivers.
- Fuel load, tyre state beyond compound and age, setup and traffic are not in the conditions.
  Race laps vary because of them, and the model can only average over it.
- Four test pairs, 24 circuits each. That is enough to compare methods, not to make claims about
  drivers in general.
- The style judge separates the test drivers from their new teammates only moderately on real
  laps (calibrated balanced accuracy 0.56–0.72, AUC 0.61–0.87), so it can support a style claim
  but not prove one. Corner-level metrics cannot separate drivers at this data resolution.
- Lap times come from the speed profile over the integrated lap length, not from timing.
- Validation sessions are new, but their driver-car pairs were seen in training; the test pairs
  were not. Validation ranked the models correctly but overstated v2 (a tie there, a 0.16 s loss
  on test). A validation set of held-out driver-car pairs would have been a better guide, and
  there are too few real transfers to build one.
- The model's test laps are biased fast (−0.27 s in qualifying, −0.42 s in races) even without
  the driver label, and again on the 2026 quarantine laps (−0.20 s, −0.42 s). The shrink rule
  removes most of the race bias by scaling the model's change down; it does not explain it.

### Licensing

Code and data are licensed separately.

- **Data:** only the showcase cases in `docs/data/` are published (48 cases of resampled real
  and generated laps; see `docs/data/LICENSE.md`). Lap data derived from OpenF1 (openf1.org),
  licensed CC BY-NC-SA 4.0; this data is shared under the same license, for non-commercial use.
  The raw dataset (`data/`), the cleaned laps and the OpenF1 downloads are not published.
- **Code:** the data license does not apply to the code. The repository has no code license
  file yet; choosing one is the owner's decision.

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
| `classifier.py` | 31-way driver-ID classifier (first judge; partly identifies the car) → `reports/classifier*.txt` |
| `teammate_judge.py` | Within-car teammate judge, the style judge → `reports/teammate_judge.txt` |
| `diffusion.py` | The conditional diffusion transformer, sampler, guidance |
| `train.py` | Training with EMA, validation loss, checkpoints, resume, clean stop |
| `overfit_check.py` | Smoke test on a handful of laps |
| `anchor.py` | Session anchor (v2): teammate reference laps, reference metadata (v2b) |
| `evaluate.py` | Ghost laps for the test pairs or validation, scored against the baselines and controls |
| `make_figures.py` | README figures from an evaluation's detail CSV → `figures/` |
| `build_showcase.py`, `docs/` | Static showcase site for GitHub Pages |
| `demo_script.md` | Script for a 1–2 minute demo video |
| `export_viewer.py`, `viewer/` | 3D viewer and its data export |
| `jolpica.py` | Rate-limited, cached Jolpica F1 API client (tops up rounds missing from the dump) |
| `history.py` | Phase A tables from the Jolpica dump: qualifying, race pace, status, wet flags, moves |
| `network.py` | Phase B teammate-network model (MAP + Gibbs) and rolling backtest |
| `network_grid.py` | Development-era grids in parallel, nested selection → `reports/network_dev*.txt` |
| `network_figures.py` | Final fit, `figures/driver_effects.png`, `figures/new_team_penalty.png` |
| `id_map.py` | Jolpica ↔ OpenF1 identifiers for 2023–2026 → `reports/id_map_openf1.csv` |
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
.venv\Scripts\python teammate_judge.py
.venv\Scripts\python train.py --device cuda --steps 60000 --batch 128 --amp --every 1000 --out checkpoints/dit
.venv\Scripts\python evaluate.py --device cuda --ckpt checkpoints/dit/best.pt --guidance 1 2 3 --viewer
```

Model v2, as reported (selection on validation, then one test run, figures and the showcase):

```powershell
.venv\Scripts\python train.py --anchor --residual --device cuda --steps 30000 --batch 128 --amp --every 1000 --out checkpoints/anchor_res
.venv\Scripts\python evaluate.py --split val --n-val 200 --guidance 0 1 2 3 --rules mean_profile nearest_median median_profile fastest --device cuda --ckpt checkpoints/anchor_res/best.pt --tag _val_anchor_res
.venv\Scripts\python evaluate.py --split test --guidance 1 0 --rules median_profile --device cuda --ckpt checkpoints/anchor_res/best.pt --tag _test_v2 --save-samples runs/samples_test_v2.npz --viewer
.venv\Scripts\python make_figures.py --detail reports/model_eval_test_v2_detail.csv --method model_w1 --title "v2, test"
.venv\Scripts\python build_showcase.py --samples runs/samples_test_v2.npz --detail reports/model_eval_test_v2_detail.csv --rule median_profile
```

Shrink rule (alpha on validation from the saved samples, then runs 4 and 5):

```powershell
.venv\Scripts\python evaluate.py --split val --n-val 200 --ckpt checkpoints/anchor_res/best.pt --guidance 1 0 --rules shrink median_profile --select-shrink --load-samples runs/samples_val_anchor_res.npz --tag _val_anchor_shrink
.venv\Scripts\python evaluate.py --split test --ckpt checkpoints/anchor_res/best.pt --guidance 1 0 --rules shrink median_profile --load-samples runs/samples_test_v2.npz --tag _test_v2_shrink
.venv\Scripts\python evaluate.py --split quarantine --ckpt checkpoints/anchor_res/best.pt --guidance 1 0 --rules shrink median_profile --device cuda --tag _quarantine_v2_shrink --save-samples runs/samples_quarantine_v2.npz
```

### Status

| Step | State |
|---|---|
| Dataset, cleaning, splits | done |
| Metrics with bootstrap intervals, baselines, controls, within-car style judge | done |
| Model v1 (labels only), trained and tested | done: +0.36 s behind car_only |
| Model v2 (session anchor), v2b (+ reference metadata), selection on validation | done: v2 kept |
| Model v2 tested once | done: +0.16 s behind car_only; no driver effect on test |
| Shrink rule (alpha from validation); run 4 (test, after-the-fact), run 5 (quarantine) | done: matches car_only in both; the driver label adds nothing; quarantine spent |
| 3D viewer, showcase site, figures, demo-video script | done |
| Phase A: historical data (Jolpica), tables, ID map | done |
| Phase B: teammate-network pace model, rolling backtest | done: matches zero-gap on test (qualifying and race); penalty +0.125% at the first race |
| Phase C: network pace + model shape (netscale) | done: test2026 matches car_only on lap time, beats it on braking (not beyond averaging), loses on apex speed |
