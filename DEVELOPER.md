# Developer guide

How to set up the project, run experiments and reproduce the results reported in the README.

## 1. Setup

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple Silicon); Linux works the same way.

```shell
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest                 # ~15 s; all tests must pass
pre-commit install               # optional: autopep8 on commit (max line length 144, see autoproject.toml)
```

Pinned versions that matter:

| Pin | Why |
|---|---|
| `numpy==1.26.4` | torch 2.2 and gym 0.26 do not work with NumPy 2 |
| `setuptools==70.3.0` | TensorBoard 2.16 imports `pkg_resources`, which uv venvs do not include by default |
| `gymnasium[accept-rom-license]` | installs the Atari ROMs needed by `ALE/Boxing-v5` |

Devices: Boxing agents use CUDA if available, otherwise Apple MPS, otherwise CPU. CartPole and MountainCar agents use CPU,
because their small MLPs gain nothing from a GPU.

## 2. Project layout

```text
environments/<env>/              cart_pole, mountain_car, atari_games/boxing
    environment.py               env construction, train/evaluate loop, seeding
    experiments.py               AGENTS registry and get_curriculum (easy -> target ranges)
    metrics.py                   AAR / SES / adjustment factor
    runner.py                    CLI for a single run
    rl_methods/                  agents (DEFAULT_HYPERPARAMETERS on each class)
    cl_methods/                  curriculum schedules
environments/logging_config.py   logging through tqdm.write (log lines don't break progress bars)
environments/tensorboard_logging.py  one TensorBoard layout: runs/<env>/<agent>/<curriculum>/seed<k>, sections 1_eval..4_loss
scripts/run_experiments.py       YAML-driven sweeps -> datasets/
config/                          sweep configs; config/smoke/ for quick pipeline checks
analysis/                        statistics, figures and result tables used by the notebooks and README
notebooks/                       one comparison notebook per environment (read-only on datasets/)
tests/                           pytest suite
```

### Conventions

- **Evaluation always runs on the target task** (env default). Every curriculum must end on it, and the tests enforce this.
- `get_curriculum(agent, easy_*, target_*)`: schedules move from `easy_*` at evaluation 0 to `target_*` at the last
  evaluation. Ranges may decrease (CartPole: pole length 1.0 -> 0.5).
- Hyperparameters live in `DEFAULT_HYPERPARAMETERS`. Overrides go through the constructor
  (`get_agent(..., hyperparameters={...})`) and are applied before anything is built from them. Unknown keys raise.
- `evaluation_interval` is both the number of training episodes between evaluations and the number of evaluation episodes.
- Seeding: call `environment.seed_everything(seed)` **before** creating the agent (weights and Q-tables are initialised in the
  constructor), then pass `seed=` to `train_evaluate`, which seeds the envs.
- Use `logging`, not `print`. Progress goes through tqdm.

### Adding an agent or a curriculum

- **Agent:** subclass the environment's `rl_methods.Agent`, define `DEFAULT_HYPERPARAMETERS`, accept
  `(curriculum_name, use_pretrained=False, hyperparameters=None)`, call `self.apply_hyperparameter_overrides(hyperparameters)`
  right after copying the defaults, and register it in `experiments.AGENTS`. `train()` receives
  `(state, action, reward, next_state, done, log_prob, truncated)`, where `done` means *terminated*.
- **Curriculum:** add a factory in `cl_methods/` returning `curriculum(env, evaluation, total_evaluations, **metrics)`, then
  register it lazily in `get_curriculum` and in `CURRICULA` of `scripts/run_experiments.py`. `tests/test_curricula.py`
  checks bounds, monotonicity and that the schedule ends on the target.

## 3. Running experiments

### Single run (debugging, watching an agent)

```shell
python -m environments.cart_pole.runner -a dqn -c linear -s 0 -e 100 -v   # -v: log every evaluation
python -m environments.cart_pole.runner -a dqn -c linear -s 0 -e 100 -r   # -r: watch an episode every 10% of training
tensorboard --logdir runs/cart_pole                                       # live curves at http://localhost:6006
python -m scripts.rebuild_tensorboard                                     # recreate runs/ from datasets/ (standard layout)
```

### Sweeps (the datasets behind the results)

```shell
python -m scripts.run_experiments config/smoke/cart_pole.yaml --overwrite   # 1-minute pipeline check
python -m scripts.run_experiments config/cart_pole.yaml                     # full sweep
python -m scripts.run_experiments config/cart_pole.yaml --tensorboard       # ...with live TensorBoard
```

- Runs execute in parallel worker processes (`jobs` in the config). Each run's training output goes to
  `logs/<env>/<agent>/<curriculum>__seed<k>.log` at DEBUG level.
- Each finished run writes `datasets/<env>/runs/<agent>/<curriculum>__seed<k>.csv` and `.json` (exact hyperparameters).
  Re-running the same config skips finished runs, so an interrupted sweep resumes. A changed config is refused for existing
  runs unless you pass `--overwrite`, so results of different configs never mix.
- At the end, runs are merged into `datasets/<env>/<agent>.csv` and the config is copied to `datasets/<env>/config.yaml`.
- Slice a sweep with `--agents`, `--curricula`, `--seeds`. This is useful for splitting Boxing over several sessions.

Measured throughput on an M-series Mac (training + evaluation, one process): CartPole DQN ~2.8k env steps/s, Q-learning
~8.5k; MountainCar DQN ~1.9k, PPO ~7.7k, Q-learning ~10k; Boxing ~150 (MPS). Expected sweep times with the shipped configs:
CartPole ~30-40 min, MountainCar ~1-1.5 h, Boxing several hours.

## 4. Reproducing the results

The README results come from the shipped configs and seeds. To reproduce them from scratch:

```shell
# 1. Environment
uv venv --python 3.11 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
python -m pytest

# 2. Data (writes datasets/<env>/; add --overwrite to replace existing results)
python -m scripts.run_experiments config/cart_pole.yaml
python -m scripts.run_experiments config/mountain_car.yaml
python -m scripts.run_experiments config/boxing.yaml

# 3. Result tables (the README "Results" section)
python -m analysis.report

# 4. Figures: open and run notebooks/CartPole.ipynb, MountainCar.ipynb, Boxing.ipynb.
#    They also save PNGs to figures/<env>/comparison/.
```

Reproducibility notes:

- Every run is seeded (`seeds` in the config). On CPU, the same seed gives identical results; `tests/test_reproducibility.py`
  checks this for CartPole and MountainCar.
- Boxing on MPS/CUDA is **not bit-exact**: GPU kernels are not deterministic. Expect small differences between reruns;
  conclusions should rely on the seed-level intervals, not single numbers.
- `datasets/<env>/runs/*.json` record the exact hyperparameters of every run, and `datasets/<env>/config.yaml` the sweep that
  produced the merged CSVs.

## 5. Notebooks in VS Code / Jupyter

The `.venv` is registered as a Jupyter kernel named **aclarel (.venv)**, and the notebooks select it by default:

```shell
python -m ipykernel install --user --name aclarel --display-name "aclarel (.venv)"   # once per machine
```

In VS Code, open a notebook, click **Select Kernel** (top right), choose **Jupyter Kernel...**, then
**aclarel (.venv)**. Or choose **Python Environments...**, then `.venv/bin/python`. `.vscode/settings.json` points the
workspace interpreter at `.venv` and starts notebooks in the repository root. The notebooks' first cell also changes to
the root, so `datasets/` and `analysis` resolve either way. After `uv pip install` changes, restart the kernel.

Remove the kernel with `jupyter kernelspec uninstall aclarel`.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `A module that was compiled using NumPy 1.x cannot be run in NumPy 2.x` | `uv pip install "numpy==1.26.4"` |
| TensorBoard fails with `No module named 'pkg_resources'` | `uv pip install "setuptools==70.3.0"` |
| `ModuleNotFoundError: No module named 'environments'` | run from the repository root with `python -m ...` |
| `... was produced with different hyperparameters` | you changed the config; use `--overwrite` or a new datasets location |
| `datasets in the old format` in a notebook | regenerate with `python -m scripts.run_experiments config/<env>.yaml` |
| Kernel `aclarel (.venv)` not listed in VS Code | run the `ipykernel install` command above, then reload the window |
| Game window does not open with `--render` | rendering needs a desktop session; it runs one configuration at a time in the foreground |
