# Phased-Array Health Monitoring with ML

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://array-health-ml.streamlit.app) [![tests](https://github.com/every1320/array-health-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/every1320/array-health-ml/actions/workflows/tests.yml)

**Live demo:** <https://array-health-ml.streamlit.app>. Inject faults into an 8x8 array, let the neural network find them from amplitude-only measurements, see the beam impact and run the allowable-failure-rate Monte Carlo. No install needed. A sleeping app takes about 30 s to wake up.

> A simulation project that finds faulty elements of a phased array (8x8, 16x16) from amplitude-only far-field measurements (AI),
> calibrates phase errors (physics model + AI hybrid), and answers "how many elements can fail before the array is out of spec?"

**Key results (8x8 array, measurement SNR 40 dB)**
- Fault diagnosis from only 414 amplitude measurements, array-level exact match on the same 500 arrays: neural network **86.6%**, robust least squares (physics only) **91.8%**, greedy model-based search 79.0%
- What the network buys is **speed**: 0.004 ms per array in a batch, against 7.4 ms for robust least squares and 127 ms for the search. It is not the most accurate method
- Measurement design: without phase diversity the same AI reaches only **23.0%** exact match → the point-symmetric "twin ambiguity" is resolved with known phase codes
- Phase calibration: the hybrid (AI initial guess → physics-model optimization) cuts the failure rate in the hard case (initial error σ 45°, 276 measurements) from **35.0% to 2.7%** in a single optimization run. Restarting the physics model from 7 random points reaches 2.3%, so the AI start saves about 7x optimization effort, not accuracy
- Allowable failure rate (90% of arrays): the uniform array is limited by the −1 dB gain spec at **about 10%** (both 64 and 256 elements); the Taylor −30 dB array is limited by the −25 dB SLL spec at **0%** for 64 elements / **3.1%** for 256 elements

![diagnosis](figures/w4_comparison.png)

## Problem
Phased arrays for radar, satellite and 5G keep working when some of their tens to thousands of TRMs fail (no output, low output, stuck phase shifter), but performance degrades silently.
With 3% of 64 elements dead, a uniform array loses 0.28 dB of gain while its SLL barely moves (−13.4 → −13.0 dB),
whereas a −30 dB low-sidelobe array degrades sharply from −30.3 to −26.1 dB (worst 10%: −23.6 dB).
Near-field scanners that also measure phase are expensive and slow, so the goal is to find the faulty elements quickly **from cheap amplitude (power) measurements only**.

## Methods
| Step | Description |
|---|---|
| Forward model | 8x8 / 16x16, d = λ/2, cos θ element pattern, 6-bit phase shifters, 0.5 dB / 5° manufacturing spread |
| Operating pattern | Uniform amplitude (default) + Taylor −30 dB (comparison) |
| Measurement design | Uniform-amplitude mode, uv-grid directions x K phase-code states (state 0 = 0°, others = known random codes) |
| Diagnosis (AI) | Multi-label MLP; raw-amplitude input vs physics-informed (matched-filter) features |
| Diagnosis baselines | Complex back-projection (needs phase), model-based greedy search (65 fault hypotheses x every element), robust least squares for all element weights + threshold (s08) |
| Calibration baselines | REV (Mano & Katagi, 1982), nonlinear least squares on amplitude data (Gauss-Newton family), from one or several starting points (s08) |
| Calibration hybrid | MLP estimates per-element phase errors → used as the optimizer's starting point |
| Robustness | SNR 25–50 dB, fault counts outside the training range, diagnosis → compensation (weight recomputation) |
| Allowable failure rate | Monte Carlo over fault type, steering angle and taper; joint SLL and gain spec; checked against random-error theory |

## Is the AI really better? Stronger physics-only baselines (s08)
The greedy search and the single-start optimizer are easy to beat, so s08 repeats both comparisons with stronger methods on the same arrays.
Robust least squares estimates every element weight from the same amplitude data, with a prior that lets a few elements deviate strongly; the thresholds are tuned on the validation set.

| Diagnosis, exact match (8x8, same 500 arrays) | 138 meas. (K=1) | 276 meas. (K=2) | 414 meas. (K=3) | Time per array |
|---|---|---|---|---|
| Greedy model-based search | 14.8% | 67.0% | 79.0% | 127 ms (K=3) |
| Neural network | 23.0% | 67.6% | 86.6% | **0.004 ms** (batch, K=3) |
| Robust least squares, no training | 23.8% | **81.4%** | **91.8%** | 7.4 ms (K=3) |

| Calibration, hard case (σ 45°, 276 meas., 300 arrays) | Failure rate (> 10°) | RMS |
|---|---|---|
| Physics model, 1 start (rerun; 35.0% in s05) | 34.7% | 11.6° |
| Physics model, best of 4 starts | 11.0% | 7.3° |
| Physics model, best of 7 starts | 2.3% | 6.1° |
| AI start + physics model, 1 run | 2.7% | 6.1° |

- Where the array model is known, as it is in this simulation, a good physics-only estimator diagnoses more accurately than the network (also on 16x16: 40.7% vs 27.3%)
- The network is worth using when thousands of arrays must be screened quickly, or as a starting point that removes the need for restarts
- Both methods know the exact array model here. Which one copes better with model errors of a real range has not been tested

## Allowable failure rate (s07)
Spec: 90% of arrays must meet [SLL ≤ −11 dB uniform / −25 dB Taylor] AND [gain loss ≥ −1 dB] (adjustable from the command line)

| Case | 8x8 (64 elements) | 16x16 (256 elements) |
|---|---|---|
| Uniform, dead faults, broadside | 6 (9.4%), gain-limited | 26 (10.2%), gain-limited |
| Uniform, mixed faults, 30° steer | 0, SLL-limited | 26 (10.2%), gain-limited |
| Taylor −30 dB, dead faults, broadside | 0, SLL-limited | 8 (3.1%), SLL-limited |
| Taylor −30 dB, mixed faults, 30° steer | fails even with 0 faults | 2 (0.8%), SLL-limited |

- For a uniform array, gain (EIRP) rather than SLL sets the allowable failure rate. Gain loss ≈ 20·log(1−p), so it is about 10% regardless of array size
- For a low-sidelobe array, SLL sets it. On 8x8 the manufacturing spread alone (0.5 dB, 5°) uses up most of the margin; on 16x16 the mean error floor is about 6 dB lower at the same failure rate, allowing 3.1%
- Steering reduces the SLL margin because of the element pattern; the 8x8 uniform array becomes SLL-limited at 30°
- The theory (mean error-sidelobe floor) agrees with the simulation for both array sizes

![tolerance](figures/w7_tolerance.png)

![compare](figures_16x16/w7_compare_arrays.png)

## Scaling to 256 elements (16x16)
Run the same pipeline with the environment variable `ARRAY=16x16` (Windows: `set ARRAY=16x16`, macOS/Linux: `export ARRAY=16x16`; 549 measurement directions; outputs go to `results_16x16/` and `figures_16x16/`).
- **Diagnosis gets much harder:** exact match AI 27.3% / model-based search 26.7% / robust least squares 40.7% (8x8: 86.6% / 79.0% / 91.8%). A single element's signature (−48 dB) is below the measurement noise (−40 dB), and spatial frequencies outside the visible region cannot be observed in the far field
- **Physics-informed features help:** gathering the residual along each element's sensitivity direction (matched filter) raises exact match to about 30%, above the raw input (27%)
- **The speed gap widens:** model-based search 2.25 s and robust least squares 0.27 s per array vs AI 0.06 ms
- **REV calibration fails on the large array** (SNR 40 dB, RMS 60°): each element contributes only 1/256, so the power change is buried in noise. The hybrid reaches 6.9°
- **New limits:** in the hard case with fewer measurements (σ 45°, 1,098 measurements) both the physics model and the hybrid exceed the 10° threshold (more measurement states are needed). Also, the diagnoser trained at SNR 40 dB performs worse on cleaner data (45–50 dB), so training on mixed SNRs is needed
- The learning curve is still rising steeply at 50k training arrays, so more data should help

## Results
- [Summary 8x8](results/summary.md) · [Summary 16x16](results_16x16/summary.md) · figures in `figures/` and `figures_16x16/`
- Honest limits: diagnosis drops sharply at SNR 30 dB and below; with more faults than seen in training (8) exact match is 15%; AI-only phase estimation is less accurate than the physics model (4.5° vs 2.8°)

## Web demo
An interactive demo runs the real pipeline in the browser: inject faults into an 8x8 array, let the neural network find them
from amplitude-only measurements (and compare with the model-based search and robust least squares), see the effect on the beam, and run the
allowable-failure-rate Monte Carlo with your own spec.
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
The demo uses the s04 network trained by `demo/train_demo_model.py` and stored as plain arrays (`demo/diag_mlp_8x8.npz`),
so it needs no training at start-up. 16x16 results are shown from the saved study outputs.

## How to run
```
git clone https://github.com/every1320/array-health-ml.git
cd array-health-ml
python -m venv venv
venv\Scripts\activate          (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
python s00_check_env.py         (also estimates the run time on your machine)
python s01_forward_model.py     (then s02 to s08 in order)
python -m pytest -q             (quick checks, no dataset needed)
```
On a laptop CPU the full 8x8 run takes about 15–30 minutes and 16x16 a few hours. All data is generated by simulation.
Neural-network training is not bit-for-bit deterministic across machines and library versions, so a rerun can differ from
the saved results by about one percentage point (for example 23.0% vs 23.6% without phase diversity); the conclusions do not change.

## Scope and data sources
Only a frequency-independent (λ-normalized) textbook model and methods from public literature are used. No employer designs, data or equipment were used.

## How AI was used

The code and most of the text were written with an AI coding assistant (Claude). My part was:

- choosing the topic and setting the requirements and specifications
- setting the array and measurement conditions from my hands-on RF experience
- reviewing the results and deciding what to change
- running and testing the scripts and the demo

## License
Code is released under the [MIT License](LICENSE).
