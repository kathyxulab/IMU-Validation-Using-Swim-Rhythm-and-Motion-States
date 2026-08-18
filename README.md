# IMU Data Validation from Personal Swim Training: Rhythm Changes and Motion State Reflection

A real-world validation of a wrist-worn IMU logging system, using a personal swim training session recorded while the author wore the device in a pool. Following up on the [fixed-rotation toy baseline experiment](https://kathyxulab.github.io/2026/08/14/Pre-Deployment-IMU-Validation-Experiment-Using-a-Fixed-Rotation-Swimming-Toy/), which confirmed the hardware/pipeline's waterproofing and measurement noise floor, this analysis checks whether the recorded signal can actually reflect real training structure: swim/rest blocks, stroke-rate and rhythm changes, fatigue, and turn/wall push-off events, cross-checked against the author's own memory of the session. See the write-up for the full motivation and findings.

## Contents

| File | Description |
|---|---|
| `IMU_Data_Validation_from_Personal_Swim_Training_Rhythm_Changes_and_Motion_State_Reflection.md` | Full write-up (English) |
| `real_swimmer_session_imu_data.csv` | Raw IMU log from the training session |
| `analyze_session_structure.py` | Script that computes sliding-window stroke rate / rhythm CV / body-roll range and detects turn/push-off events from the CSV; regenerates the three chart images below |
| `session_overview.png` | Full-session gyroscope magnitude with turn events, stroke rate, rhythm CV, and body-roll range |
| `block_a_interval_structure.png` | Block A (0-1650s): stroke rate/CV and body-roll range, showing the work/rest interval structure |
| `block_b_fade_and_turns.png` | Block B (3400-3970s): gyro + turn events, stroke rate, and rhythm CV, showing the repeated "fast start, then fade" pattern |
| `swimming_pool_comic_cover.png` | Comic-style cover image used in the full write-up |

## Dataset description

`real_swimmer_session_imu_data.csv` — 30,607 rows, spanning 3,959 seconds (~66 minutes).

| Column | Meaning | Unit |
|---|---|---|
| `Timestamp(ms)` | Device-side timestamp | milliseconds |
| `Acceleration X/Y/Z` | Linear acceleration, 3 axes | g |
| `Angular Velocity X/Y/Z` | Angular velocity, 3 axes | deg/s |
| `Angle X/Y/Z` | Fused orientation (roll/pitch/yaw) from the sensor's onboard algorithm | degrees |

Sampling interval: median ~129ms (**~7.75Hz**), consistent with the [toy baseline experiment](https://kathyxulab.github.io/2026/08/14/Pre-Deployment-IMU-Validation-Experiment-Using-a-Fixed-Rotation-Swimming-Toy/). Only about 35% of the session is active swimming; the rest is rest/idle time between and within sets. The recording was not trimmed, so the swim/rest structure itself could be analyzed.

## Hardware

Seeed Studio XIAO + JY901 9-axis IMU (UART) + SD card module, worn on the wrist. Same setup used in the [toy baseline experiment](https://kathyxulab.github.io/2026/08/14/Pre-Deployment-IMU-Validation-Experiment-Using-a-Fixed-Rotation-Swimming-Toy/) and the earlier [IMU Data Acquisition and Storage Experiment Based on Seeed XIAO and JY901](https://kathyxulab.github.io/2025/11/02/IMU_Data_Acquisition_and_Storage_Experiment_Seeed_XIAO_JY901_EN/) post.

## Reproducing the analysis

```bash
pip install pandas numpy scipy matplotlib
python analyze_session_structure.py
```

This reads `real_swimmer_session_imu_data.csv`, computes 60s sliding-window (20s stride) stroke rate / rhythm CV / body-roll range plus accel>3g turn/push-off events, and regenerates `session_overview.png`, `block_a_interval_structure.png`, and `block_b_fade_and_turns.png`.

## Key findings (see the full write-up for details)

- The session splits into two active blocks (0-1600s and 3450-3960s) separated by a ~29-minute fully idle gap — two separate training sets, not one continuous swim.
- Block A shows ~7 internal work/rest cycles (body-roll troughs line up with stroke-rate troughs) — consistent with interval training.
- Block B splits into two ~150s sub-repeats, each independently showing the same "fast/steady start (SR ~80-87/min, CV ~0.28-0.35) then fades within minutes (SR ~56-65/min, CV ~0.55-0.64)" pattern — a fatigue signature that recurs twice.
- Turn/push-off event count differs sharply between blocks: 2 in Block A's 27 minutes vs. 12 in Block B's 8 minutes.
- Overall, the IMU data can basically reflect the real motion state of the training session, cross-validated against the author's own memory of it.

## License

Not yet specified. If you plan to open-source this, add a `LICENSE` file (e.g. MIT for code, CC-BY for the data/images) before publishing.

## Note

Data-processing code, chart generation, and part of the text organization were completed with the assistance of AI (Claude). Experimental design, execution, comparison against training memory, and conclusion judgment were completed by the author.
