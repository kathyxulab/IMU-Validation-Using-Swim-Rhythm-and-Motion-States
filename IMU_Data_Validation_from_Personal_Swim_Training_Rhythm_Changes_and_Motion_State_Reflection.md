# IMU Data Validation from Personal Swim Training: Rhythm Changes and Motion State Reflection

![Clean comic-style indoor swimming pool cover](swimming_pool_comic_cover.png)

## 1. Background and Motivation

After completing the [baseline validation experiment with a fixed-rotation toy](https://kathyxulab.github.io/2026/08/14/Pre-Deployment-IMU-Validation-Experiment-Using-a-Fixed-Rotation-Swimming-Toy/), confirming the device's waterproofing, data integrity, and the baseline noise level of the "sensor + peak detection" pipeline itself (cycle CV baseline of about 0.22-0.46), it was finally time to work with the real target data: a real training record collected while I wore the IMU device in a swimming pool.

This article does not try to "compare against standard movements and identify flaws" because the previous article already showed that toy data is not suitable as a standard movement reference. Instead, it performs a validation that is more appropriate for the current stage: **comparing my own training experience with the rhythm, roll, pauses, and turn signals recorded by the IMU, and judging whether this device can basically reflect my real motion state**. This helps clarify the structure of this dataset itself and also lays the groundwork for later stroke-recognition algorithms and even stroke-style classification.

## 2. Objectives

1. Clarify the real structure of this recording: when I was swimming and when I was resting.
2. Quantify how stroke rate (SR) and rhythm consistency (CV) changed over time using a sliding-window approach, instead of only looking at a few isolated statistical values.
3. Compare the IMU analysis results with my own memory of the training session, and judge whether these signals can reflect actual exercise intensity, rhythm changes, and fatigue.
4. Identify specific findings that are clearly supported by the data and meaningful for training analysis, as a starting point for subsequent analysis and articles.

## 3. Methods

**Data**: `real_swimmer_session_imu_data.csv`, including 6-axis acceleration and angular velocity plus fused attitude angles. The median sampling interval is about 129 ms, or about 7.75 Hz, consistent with the result measured in the toy experiment.

**Sliding-window statistics**: A 60-second window with a 20-second stride was slid across the full session. Within each window:

- Peak detection was applied to the combined gyroscope angular velocity to obtain stroke cycles, which were then used to calculate stroke rate (SR = 60 / mean cycle period) and rhythm consistency (CV = cycle-period standard deviation / mean). Windows with fewer than 8 valid cycles were excluded to avoid false metrics caused by small samples.
- The 5th-to-95th percentile range of Angle X, the side-body roll angle, was also calculated within each window as an indicator of whether a complete body roll was being performed.

**Turn / wall push-off event detection**: Peaks above 3 g in the combined acceleration were used as markers for suspected turns or wall push-offs.

Core sliding-window statistics function:

```python
from scipy.signal import find_peaks
import numpy as np

def sliding_stroke_stats(t, gyro, angle_x, win_s=60.0, stride_s=20.0,
                          min_period_s=0.4, max_period_s=3.0, min_strokes=8):
    dt_med = np.median(np.diff(t))
    starts = np.arange(t[0], t[-1] - win_s, stride_s)
    rows = []
    for s in starts:
        e = s + win_s
        m = (t >= s) & (t < e)
        if m.sum() < 20:
            continue
        tw, sw, aw = t[m], gyro[m], angle_x[m]
        prominence = np.std(sw) * 0.5
        distance = max(1, int(round(0.4 / dt_med)))
        peaks, _ = find_peaks(sw, distance=distance, prominence=prominence)
        rec = dict(t_mid=s + win_s/2, roll_range=np.percentile(aw, 95) - np.percentile(aw, 5))
        if len(peaks) >= 5:
            pt = tw[peaks]
            periods = np.diff(pt)
            periods = periods[(periods >= min_period_s) & (periods <= max_period_s)]
            if len(periods) >= min_strokes:
                rec['sr'] = 60 / periods.mean()
                rec['cv'] = periods.std() / periods.mean()
        rows.append(rec)
    return pd.DataFrame(rows)
```

## 4. Results and Findings

![Full-session overview: gyroscope energy + turn events, stroke rate, rhythm CV, and side-body roll amplitude](session_overview.png)

*Figure 1: Full-session overview, about 66 minutes. From top to bottom: combined gyroscope angular velocity + suspected turn events (red dots), stroke rate, rhythm-consistency CV, and side-body roll amplitude.*

### Finding 1: The Training Session Was Split into Two Blocks, with an Approximately 29-Minute Completely Still Gap in Between

Activity was concentrated in only two periods: **0-1600 seconds** (about 27 minutes) and **3450-3950 seconds** (about 8 minutes). Between 1600 and 3450 seconds, both the gyroscope readings and the side-body roll angle were exactly 0. This shows that the recording was not one continuous swim, but **two separate training blocks / sets**, with the device either away from the body or the swimmer completely still in between. This structure can be compared with my memory of that day's training process: the IMU can distinguish not only "swimming" from "stopping", but also the time structure within a training session.

### Finding 2: Block A Had a Clear "Swim-Rest" Interval Structure

![Block A: stroke rate, rhythm CV, and side-body roll amplitude](block_a_interval_structure.png)

*Figure 2: Block A (0-1650 s), stroke rate and CV (top), side-body roll amplitude (bottom; dashed line indicates the stillness threshold).*

In Block A, the side-body roll angle repeatedly switched between "near full amplitude" (300-350 degrees, complete body roll) and "near 0" (stillness / treading water), for **7 back-and-forth cycles**. These low points also generally aligned with the low points in stroke rate. The two independent indicators corroborate each other, suggesting that Block A was very likely **a multi-set interval training segment**, rather than a single steady long swim.

### Finding 3: Block B Showed a Clear "Fast Start, Then Becomes Irregular" Pattern, and This Pattern Repeated Twice

![Block B: turn events, stroke rate, and rhythm CV](block_b_fade_and_turns.png)

*Figure 3: Block B (3400-3970 s), gyroscope + turn events (top), stroke rate (middle), and rhythm CV (bottom).*

Block B can actually be further divided into two smaller segments: 3450-3600 s and 3750-3960 s, with another pause of about 150 seconds in between. **What is interesting is that these two smaller segments showed almost the same pattern**: the stroke rate was very high at the beginning (81 -> 87 and 80 -> 87 strokes/min), and CV was very low (0.28-0.35, the most regular moments in the entire session). Within a few minutes, however, stroke rate dropped to 56-65 strokes/min and CV rose to 0.55-0.64. The same "fast start, then becomes irregular" pattern **repeated twice** over a short time scale, making it more convincing than a single observation. It was probably two higher-intensity short-distance repeats, such as sprint or timed training. This also matches a common subjective feeling during high-intensity repeat swimming: movements are faster and cleaner at the start, but as fatigue accumulates, stroke rate decreases and rhythm stability also worsens.

### Finding 4: Rhythm Suddenly Broke Down Near the End of Block A (1560-1600 s), with CV Reaching 0.64

In the last sliding window before the roughly 29-minute long rest near the end of Block A, CV jumped directly from around 0.4 to 0.64, the second-highest level in the whole session, lower only than the final faded state in Block B. This position was exactly the point where a long training segment was about to end. Viewed together with the "late-stage irregularity after short repeats" pattern in Block B, **the phenomenon of rhythm consistency worsening after physical exertion reaches a certain stage** appeared more than once in this dataset. It was not an isolated coincidence.

### Finding 5: The Number of Turn / Wall Push-Off Events Differed Greatly Between the Two Blocks

Using acceleration peaks above 3 g to count suspected turn / wall push-off events, **Block A had only 2 events in 27 minutes, while Block B had 12 events in 8 minutes**, with 10 of them concentrated within the 74-second span from 3750 to 3824 s. This contrast cannot currently be explained from the data alone. However, because this dataset came from my own training, these peak events can later be checked one by one against whether I did short-distance repeats, wall push-offs, sprints, or other training content that day. This part shows that the IMU may capture not only continuous rhythm, but also discrete movement events such as turns and wall push-offs.

## 5. Analysis and Discussion

Putting these five findings together creates a fairly coherent picture of the training session: this recording was not a steady long-distance swim, but **a training session containing at least two different structures**. Block A looks more like rhythmic interval sets, with swimming, short pauses, and more swimming. Block B looks more like two high-intensity short-distance repeats, both showing a typical fatigue curve: "fast and stable at the start, then slower and more irregular later." More importantly, these patterns were not interpreted out of thin air. They can be compared with my own training memory, subjective fatigue, and training plan.

From a methodological perspective, the 60-second sliding window with a 20-second stride is finer than the 7-8 large segments previously separated by an energy threshold. It can reveal within-segment structure, such as the fact that Block B actually contained two smaller repeats. This suggests that, for future automatic segmentation, **the window granularity itself will significantly affect what can be seen**: coarse windows may only show whether movement exists, while finer windows can reveal how the way of moving changes.

## 6. Conclusion

The most important conclusion from this analysis is not any single numerical value, but this: **the IMU data can basically reflect the real motion state of my swimming training session**. It can distinguish swimming from pauses, identify that training was divided into different blocks, reveal the "fast and stable start, then slower and more irregular later" change in high-intensity repeats, and capture suspected turn / wall push-off events.

In other words, even without an external standard movement template, IMU data can still establish a credible chain of interpretation by being compared with my own training experience. These findings are valuable training records in themselves, and they also provide concrete validation benchmarks for the next step: packaging this sliding-window + peak-detection process into a formal stroke-counting / rhythm-recognition algorithm.

## 7. Reflection

What surprised me most in this analysis was not any specific number, but the fact that "when the level of detail is chosen correctly, the same dataset can tell a completely different story." Previously, using large-block statistics could only support a statement like "the second half seems less regular." After switching to a 60-second sliding window, it became clear that the "fast start - fade" pattern in Block B actually repeated twice, almost like a fingerprint of training intensity. This made me realize that the issue I had worried about before, "not having standard movement data," may not be the problem most worth worrying about at the current stage. **First looking closely and thoroughly at the data I already have often produces more value than rushing to find an external reference.**

One issue remains unresolved: the large difference in turn counts between Block A and Block B. For now, I can only "record it" rather than give a definite explanation. I need to go back and check what I actually swam on that training day. This reminds me that, in future data collection, it would be best to keep a simple training log at the same time, even if it only records "what I swam from what time to what time." That way, the IMU data is not only a source for retrospective inference, but can also be cross-validated with the training record.

*Note: The data in this article comes from a swimming training record collected while the author personally wore the IMU device. Data-processing code, chart generation, and part of the text organization were completed with assistance from AI (Claude). Experimental design, execution, comparison against training memory, and conclusion judgment were completed by the author.*
