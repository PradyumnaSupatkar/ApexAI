# Demo video script (about 90 seconds)

Screen recording of the showcase site (`docs/`), with a voice-over. Numbers are from the v2
test run reported in the README (174 cases). No team logos, liveries or broadcast
footage: everything on screen is the showcase page and the README figures.

| Time | On screen | Voice-over |
|---|---|---|
| 0:00–0:10 | Title card: "Ghost laps: can a model separate the driver from the car?" Then the showcase opens on a qualifying lap, top camera. | In 2025 Hamilton moved to Ferrari, Sainz to Williams, Ocon to Haas and Hülkenberg to Sauber. Could a model have predicted how they'd drive their new cars, before they drove them? |
| 0:10–0:25 | Orbit camera. Press Play: four ghosts start together. Point at the lap list: real lap, teammate's lap, model, model without the driver. | This is a diffusion model of whole laps: speed, pedals, gears and racing line. It never saw these drivers in these cars. It gets the driver, the car, the circuit, the tyres, and one real lap by the new teammate in the same session. |
| 0:25–0:40 | Follow-leader camera through a braking zone. Telemetry charts below; the brake traces line up. | The pink ghost is the model's lap. The teal one is the driver's real lap, which the model never saw. The amber one is the teammate's lap, the honest baseline: the same car, the same day, a different driver. |
| 0:40–0:55 | Open the Results panel. Highlight the "All four pairs" row, then the README lap-time figure. | Across 174 held-out cases, the model's lap-time error is 0.16 seconds bigger than the teammate's lap: close, but short of the strongest baseline. A first model with labels only was 0.36 seconds behind; giving it the teammate's lap from the same session halved the gap. |
| 0:55–1:10 | The README braking-point figure. | On braking points the model edges the teammate's lap, but an average of the teammate's own laps does far better, and the model does just as well with the driver removed. At this data resolution, smoother laps win corner metrics whoever drives them. |
| 1:10–1:25 | Back to the site: toggle the "model, driver label dropped" ghost on and off on an Ocon lap, then on a Hamilton lap. | Does the driver label matter? For Ocon it does, by 0.14 seconds a lap. For Hamilton and Hülkenberg it makes the laps worse. So the honest answer to the question is: not yet. The model learns the car and the session; the driver is still mostly out of reach. |
| 1:25–1:35 | End card: repository link; "Lap data derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0. Unofficial project, not affiliated with Formula 1, the FIA or any team. F1 trademarks belong to Formula One Licensing B.V." | The model, the data pipeline, every test run including the bad ones, and this viewer are public in the repository. |

## Recording notes

- Record at 1920×1080 in a desktop browser; the page is laid out for desktop.
- Suggested cases: an Ocon lap where the model is closer than the teammate, and a Hamilton lap
  where it is not (pick from `docs/data/cases.json`), so the video doesn't cherry-pick.
- Keep the Results panel on screen for at least five seconds; it is the claim.
