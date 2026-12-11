# Demo video script (about 90 seconds)

Screen recording of the showcase site (`docs/`), with a voice-over. Numbers in [brackets] are
filled in from the test run reported in the README. No team logos, liveries or broadcast
footage: everything on screen is the showcase page and the README figures.

| Time | On screen | Voice-over |
|---|---|---|
| 0:00–0:10 | Title card: "Ghost laps: can a model separate the driver from the car?" Then the showcase opens on a qualifying lap, top camera. | In 2025 Hamilton moved to Ferrari, Sainz to Williams, Ocon to Haas and Hülkenberg to Sauber. Could a model have predicted how they'd drive their new cars, before they drove them? |
| 0:10–0:25 | Orbit camera. Press Play: four ghosts start together. Point at the lap list: real lap, teammate's lap, model, model without the driver. | This is a diffusion model of whole laps: speed, pedals, gears and racing line. It never saw these drivers in these cars. It gets the driver, the car, the circuit, the tyres, and one real lap by the new teammate in the same session. |
| 0:25–0:40 | Follow-leader camera through a braking zone. Telemetry charts below; the brake traces line up. | The pink ghost is the model's lap. The teal one is the driver's real lap, which the model never saw. The amber one is the teammate's lap, the honest baseline: the same car, the same day, a different driver. |
| 0:40–0:55 | Open the Results panel. Highlight the "All four pairs" row. | Across [N] held-out cases, the model's lap time is [+/−X s] from the teammate's lap: [a tie with / better than / short of] the strongest baseline. Getting this close took a reference lap; a model with labels only was [0.36 s] worse. |
| 0:55–1:10 | Switch to the README braking-point figure. | On braking points the model beats the teammate's lap in [70]% of cases. But an average of the teammate's own laps gets half of that, and the model gains it even with the driver removed. So that part is the car and the session, not the driver. |
| 1:10–1:25 | Back to the site: toggle the "model, driver label dropped" ghost on and off on a qualifying lap; the delta chart moves. | The driver signal is smaller and real: removing the driver label costs [0.06 s] a lap, mostly in qualifying, and an independent judge classifies the model's laps as the driver's as often as his real ones. |
| 1:25–1:35 | End card: repository link; "Lap data derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0. Unofficial project, not affiliated with Formula 1, the FIA or any team. F1 trademarks belong to Formula One Licensing B.V." | The model, the data pipeline, every test run including the bad ones, and this viewer are public in the repository. |

## Recording notes

- Record at 1920×1080 in a desktop browser; the page is laid out for desktop.
- Suggested cases: a qualifying lap where the model is closer than the teammate (pick from the
  case list after the test run), and one where it is not, so the video doesn't cherry-pick.
- Keep the Results panel on screen for at least five seconds; it is the claim.
