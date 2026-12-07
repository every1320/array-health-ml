# -*- coding: utf-8 -*-
"""
config.py - shared settings for the whole project

Change values here and every script picks them up.
All lengths are normalized to the wavelength (λ) so the model is frequency-independent
(a deliberate choice: nothing here is tied to a specific product band or design).
"""
import os

# ---------------------------------------------------------------
# Array size: "8x8" (64 elements, default) or "16x16" (256 elements)
#   Option 1) edit ARRAY below
#   Option 2) in cmd:  set ARRAY=16x16   (reset: set ARRAY=)  -> takes precedence
# Each size writes to its own folders (8x8: data, figures ... / 16x16: data_16x16, figures_16x16 ...)
# ---------------------------------------------------------------
ARRAY = "8x8"
ARRAY = os.environ.get("ARRAY", "") or ARRAY

# Quick-check mode: FAST=1 shrinks all data sizes to smoke-test the whole pipeline
#   Windows cmd:  set FAST=1   (reset: set FAST=)
FAST = os.environ.get("FAST", "") == "1"

# Per-size settings. Larger arrays need finer angular sampling (their patterns are finer).
PRESETS = {
    "8x8": dict(
        NX=8, NY=8, UV_STEP=0.15, MAX_FAULTS_TRAIN=4,
        N_TRAIN_DIAG=40000, N_TEST_DIAG=2000, N_EVAL_GREEDY=500, N_TUNE_GREEDY=200,
        GREEDY_TAUS=(0.03, 0.05, 0.1, 0.2),
        N_TRAIN_CAL=30000, N_TEST_CAL=300, N_TEST_CAL_HARD=300,
        MLP_HIDDEN=(256, 256), LC_SIZES=(2000, 5000, 10000, 20000),
        N_TEST_ROBUST=1000, OOD_FAULTS=8, FINE_GRID=121),
    "16x16": dict(
        NX=16, NY=16, UV_STEP=0.075, MAX_FAULTS_TRAIN=8,
        N_TRAIN_DIAG=50000, N_TEST_DIAG=1000, N_EVAL_GREEDY=150, N_TUNE_GREEDY=60,
        GREEDY_TAUS=(0.03, 0.1, 0.2),
        N_TRAIN_CAL=30000, N_TEST_CAL=40, N_TEST_CAL_HARD=40,
        MLP_HIDDEN=(512, 256), LC_SIZES=(5000, 20000),
        N_TEST_ROBUST=500, OOD_FAULTS=14, FINE_GRID=241),
}
if ARRAY not in PRESETS:
    raise SystemExit(f"[config] ARRAY='{ARRAY}' is not supported. Use '8x8' or '16x16'.")
_P = PRESETS[ARRAY]

# ---------------- Array geometry ----------------
NX, NY = _P["NX"], _P["NY"]
D = 0.5                  # element spacing [λ]
ELEM_Q = 1.0             # element pattern E(θ) = cos(θ)^Q  (Q=1: typical patch approximation)
USE_EEP = True           # if data/eep.csv exists, use it instead of cos^Q (embedded element pattern from an EM solver)
# Operating pattern (amplitude distribution used to judge how faults/errors degrade performance)
#   "uniform": equal amplitude on all elements (default; typical for transmit arrays / comms AiP, SLL ≈ -13 dB)
#   "taylor" : Taylor -30 dB taper (low-sidelobe radar receive, etc.). With COMPARE_TAYLOR=True it is computed as a comparison
OP_TAPER = "uniform"
COMPARE_TAYLOR = True
TAPER_SLL_DB = 30        # Taylor taper design sidelobe level [dB]
TAPER_NBAR = 4
PHASE_BITS = 6           # phase-shifter bits (6 bits = 5.625° steps)

# ---------------- Element errors (manufacturing spread) ----------------
AMP_ERR_DB = 0.5         # amplitude error, standard deviation [dB]
PHASE_ERR_DIAG_DEG = 5   # diagnosis scenario: residual phase error of an already calibrated array [deg]
PHASE_ERR_CAL_DEG = 20   # calibration scenario: phase error before calibration [deg]

# ---------------- Fault model ----------------
MAX_FAULTS_TRAIN = _P["MAX_FAULTS_TRAIN"]   # training data contains 0 .. this many faulty elements
FAULT_TYPES = {          # fault types and their mix
    "dead": 0.6,         # complete failure (no output)
    "weak": 0.2,         # degraded output (-6 dB)
    "stuck": 0.2,        # stuck phase shifter (ignores commands, frozen at a random phase)
}
WEAK_DB = -6.0

# ---------------- Measurement ----------------
SNR_DB = 40              # measurement noise relative to the beam peak [dB]
UV_STEP = _P["UV_STEP"]  # far-field sampling grid step in (u, v)
UV_RMAX = 0.99           # max sin(θ) (up to θ ≈ 82°)
N_STATES_MAX = 8         # max number of phase-diversity states
N_STATES_DIAG = 3        # states stored in the diagnosis dataset (compare K = 1, 2, 3)
N_STATES_CAL = 4         # states used in the calibration study (compare K = 2, 4)
CODE_SEED = 2026         # random seed of the (known) phase-diversity codes

# ---------------- Data and training ----------------
def _f(full, fast):
    return fast if FAST else full


N_TRAIN_DIAG = _f(_P["N_TRAIN_DIAG"], 3000)
N_TEST_DIAG = _f(_P["N_TEST_DIAG"], 300)
N_EVAL_GREEDY = _f(_P["N_EVAL_GREEDY"], 40)
N_TUNE_GREEDY = _f(_P["N_TUNE_GREEDY"], 30)
GREEDY_TAUS = _P["GREEDY_TAUS"]
N_TRAIN_CAL = _f(_P["N_TRAIN_CAL"], 3000)
N_TEST_CAL = _f(_P["N_TEST_CAL"], 10)
N_TEST_CAL_HARD = _f(_P["N_TEST_CAL_HARD"], 10)
MLP_HIDDEN = _P["MLP_HIDDEN"]
MLP_MAX_ITER = _f(200, 30)
LC_SIZES = _f(_P["LC_SIZES"], (1000,))
N_TEST_ROBUST = _f(_P["N_TEST_ROBUST"], 100)
OOD_FAULTS = _P["OOD_FAULTS"]
FINE_GRID = _P["FINE_GRID"]
SEED = 0

# ---------------- Failure-tolerance analysis (s07) ----------------
# Spec = (SLL upper limit) AND (beam-peak gain-loss lower limit). An array passes only if both hold
TOL_SPEC_SLL_DB = {"uniform": -11.0, "taylor": -25.0}   # SLL spec per amplitude distribution [dB] (--sll-uniform, --sll-taylor)
TOL_SPEC_GAIN_DB = -1.0      # gain-loss spec [dB] (--gain). For uniform arrays this usually fails first
TOL_CONFIDENCE = 0.90        # fraction of arrays that must meet the spec (--conf)
TOL_TRIALS = 100 if FAST else 300
TOL_MAX_PCT = 12             # sweep failure rate up to this many percent
TOL_STEER_DEG = (0, 30)      # check broadside and a 30° steered beam

# ---------------- Folders ----------------
ROOT = os.path.dirname(os.path.abspath(__file__))
_sfx = "" if ARRAY == "8x8" else f"_{ARRAY}"
DATA_DIR = os.path.join(ROOT, "data" + _sfx)
FIG_DIR = os.path.join(ROOT, "figures" + _sfx)
RES_DIR = os.path.join(ROOT, "results" + _sfx)
MODEL_DIR = os.path.join(ROOT, "models" + _sfx)
EEP_CSV = os.path.join(ROOT, "data", "eep.csv")       # element pattern is shared by all array sizes
for _d in (DATA_DIR, FIG_DIR, RES_DIR, MODEL_DIR):
    os.makedirs(_d, exist_ok=True)
