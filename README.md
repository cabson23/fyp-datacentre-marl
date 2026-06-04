# Multi-Objective Optimisation of Cooling System Performance in AI Data Centres

**MEng Electrical and Electronic Engineering**
**Imperial College London, 2026**

Code repository for the FYP thesis. Trains and evaluates heterogeneous multi-agent HAPPO
(Heterogeneous-Agent Proximal Policy Optimisation) controllers on the SustainDC data centre
simulation across ten European electricity grids, then benchmarks a 31-parameter quantum DQN
against a classical DQN on the same environment.

---

## Repository structure

```
thesis-code-release/
├── harl/                        HARL framework (modified from Zhong et al. 2024)
├── envs/                        SustainDC environment code (modified from Naug et al. 2024)
│   ├── dc_gym.py                Cooling sub-environment
│   ├── carbon_ls.py             Load-shifting sub-environment
│   ├── bat_env_fwd_view.py      Battery sub-environment
│   └── battery_model.py        Battery physical model (Battery2 class)
├── utils/                       Shared utilities
│   ├── reward_creator.py        All reward functions (mo_ls_*, mo_dc_*, mo_bat_*)
│   ├── make_envs_pyenv.py       Environment factory with per-city chiller sizing
│   ├── managers.py              CI, weather, workload managers
│   ├── utils_cf.py              obtain_paths() city-to-file mapping
│   └── dc_config.json           Data centre physical parameters
├── configs/
│   ├── happo.yaml               HAPPO algorithm hyperparameters (used for all runs)
│   ├── sustaindc.yaml           Environment config template
│   ├── dc_config.json           DC hardware config (copy of utils/dc_config.json)
│   ├── phase_a/                 Phase A saved run configs (10 cities, default reward)
│   ├── phase_b/                 Phase B saved run configs (10 cities x 5 presets = 50)
│   └── battery_followups/      Battery experiment configs + modified reward_creator.py
├── data/
│   ├── carbon_intensity/        10 European ENTSO-E 2024 hourly CI CSVs
│   ├── weather/                 10 European EPW weather files (TMYx 2011-2025)
│   └── workload/                Alibaba CPU trace (Alibaba_CPU_Data_Hourly_1.csv)
├── pipeline/
│   ├── fetch_entsoe.py          Fetch hourly CI from ENTSO-E Transparency Platform
│   └── validate_ci.py           Sanity-check the downloaded CI files
├── scripts/
│   ├── run_phase_a_europe.sh    Train Phase A across all 10 cities
│   ├── run_phase_b_europe.sh    Train Phase B (5 presets) across all 10 cities
│   ├── run_madrid_sweep.sh      Madrid energy-water weight sweep
│   ├── run_phase_b_retrain.sh   Retrain individual Phase B runs
│   └── battery_followups/      Battery reward-shaping experiment scripts
├── evaluation/
│   ├── eval_phase_a_europe.py   Evaluate Phase A models
│   └── eval_phase_b_europe.py   Evaluate Phase B models
├── figures/
│   ├── generate_thesis_figures_v4.py  Reproduce all main thesis figures
│   ├── make_pareto_figures.py         Energy-water Pareto frontier figures
│   ├── gen_figs_battery_oldreward.py  Battery behaviour figures
│   └── plot_quantum_europe.py         Quantum experiment plots
├── quantum/
│   ├── dc_cooling_env_europe.py Simplified DC cooling Gymnasium env for quantum
│   ├── quantum_agent.py         4-qubit variational quantum circuit DQN (31 params)
│   ├── classical_agent.py       Classical DQN (1,315 params)
│   ├── train_quantum_europe.py  Train and compare across 10 European cities
│   └── plot_quantum_europe.py   Generate quantum comparison figures
├── sustaindc_env.py             Top-level multi-agent environment wrapper
├── train_sustaindc.py           Training entry point
├── LICENSE                      Apache 2.0 (upstream SustainDC / HARL)
└── README.md
```

---

## Setup

Two separate conda environments are required. They must not be merged because
`jaxlib` conflicts with the pinned NumPy version in `sustaindc`.

### sustaindc (main RL training)

```bash
conda create -n sustaindc python=3.10
conda activate sustaindc
pip install numpy==1.23.5
pip install torch torchvision
pip install gymnasium==0.28.1
pip install pettingzoo
pip install entsoe-py pandas matplotlib scipy
# Do NOT install jax or jaxlib in this environment
```

### qrl (quantum experiment)

```bash
conda create -n qrl python=3.10
conda activate qrl
pip install pennylane torch gymnasium pandas matplotlib numpy
```

---

## Fetching ENTSO-E carbon intensity data

1. Register at https://transparency.entsoe.eu and request a REST API key.
2. Set the environment variable:

```bash
export ENTSOE_API_KEY="YOUR_ENTSOE_API_KEY"
```

3. Run the fetch script (downloads 2024 hourly generation mix and computes average CI):

```bash
conda activate sustaindc
python pipeline/fetch_entsoe.py
```

4. Validate the output:

```bash
python pipeline/validate_ci.py
```

The 10 European CI files used in the thesis are already included in `data/carbon_intensity/`.

---

## Training

All scripts assume they are run from the `thesis-code-release/` root directory with the
`sustaindc` environment active.

### Phase A (default reward, 10 cities)

```bash
conda activate sustaindc
caffeinate -i bash scripts/run_phase_a_europe.sh
```

### Phase B (multi-objective presets, 10 cities x 5 presets)

```bash
caffeinate -i bash scripts/run_phase_b_europe.sh
```

### Madrid energy-water weight sweep

```bash
caffeinate -i bash scripts/run_madrid_sweep.sh
```

### Battery follow-up experiments (Madrid only)

```bash
# SoC curriculum init
caffeinate -i bash scripts/battery_followups/run_soc_init_madrid.sh

# Structural reward fix (remove CI-independent energy penalty)
caffeinate -i bash scripts/battery_followups/run_bat_arb_madrid.sh

# Per-step arbitrage shaping signal
caffeinate -i bash scripts/battery_followups/run_bat_arb_shaped_madrid.sh
```

Wrap all long runs with `caffeinate -i` on macOS to prevent sleep. Each 10M-step run
takes approximately 10-14 hours on an Apple M1.

---

## Evaluation

```bash
conda activate sustaindc

# Phase A: evaluate all 10 cities, produce per-city metrics CSV
python evaluation/eval_phase_a_europe.py

# Phase B: evaluate all 50 city/preset combinations
python evaluation/eval_phase_b_europe.py
```

---

## Reproducing thesis figures

```bash
conda activate sustaindc
python figures/generate_thesis_figures_v4.py   # main results figures
python figures/make_pareto_figures.py           # Pareto frontier plots

conda activate qrl
python quantum/train_quantum_europe.py          # trains quantum + classical (approx 19 hours)
python figures/plot_quantum_europe.py           # quantum comparison figures
```

---

## Reward presets (Phase B)

| Preset | ls weights (E/C/W) | dc weights (E/C/W) | bat weights (E/C/W) |
|---|---|---|---|
| balanced | 0.33/0.33/0.33 | 0.33/0.33/0.33 | 0.33/0.33/0.33 |
| energy | 0.60/0.20/0.20 | 0.60/0.20/0.20 | 0.60/0.20/0.20 |
| carbon | 0.20/0.60/0.20 | 0.20/0.60/0.20 | 0.20/0.60/0.20 |
| water | 0.20/0.20/0.60 | 0.20/0.20/0.60 | 0.20/0.20/0.60 |
| eco | 0.10/0.70/0.20 | 0.10/0.70/0.20 | 0.10/0.70/0.20 |

E = energy weight, C = carbon weight, W = water weight.

---

## Key implementation notes

- `utils/obtain_paths()`: the European city block must come before the US block to avoid
  substring collisions (IT_Milan vs Illinois, PL_Warsaw vs Washington).
- Battery SoC: Phase A/B reported runs use zero initial SoC. The battery follow-up
  experiments use a curriculum init of Uniform[0.30, 0.70] x capacity, implemented in
  `envs/battery_model.py`.
- NumPy must be pinned to 1.23.5 in the sustaindc environment. Do not install jax/jaxlib.
- EPW weather files are TMYx statistical composites (2011-2025), not a single calendar
  year. The CI data is real ENTSO-E 2024 hourly data.
- Chiller sizing: Nordic cities (Oslo, Stockholm, Copenhagen) use max_amb_temp=25C;
  Central/Western Europe uses 35C; Southern Europe (Madrid, Milan) uses 42C.

---

## Attribution

This work builds on:

- **SustainDC** (Naug et al., 2024): Naug, A., Guillen, G., Bhatt, G., Badrinath, V.,
  Luna, R., Markovitch, M., Bhattacharya, S., Schmidt, C., Chintala, S., & Marculescu, R.
  (2024). SustainDC: Benchmarking for Sustainable Data Center Control.
  arXiv:2408.07841. Licensed under Apache 2.0.

- **HARL** (Zhong et al., 2024): Zhong, Y., Kuba, J. G., Feng, X., Hu, S., Ji, J., &
  Yang, Y. (2024). Heterogeneous-Agent Reinforcement Learning. Journal of Machine
  Learning Research, 25(1). Licensed under Apache 2.0.

- **ENTSO-E Transparency Platform**: hourly generation mix data used to derive
  carbon intensity for 10 European bidding zones, 2024.
  https://transparency.entsoe.eu

Please cite the above works if you build on this code.
