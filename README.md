# aclarel

aclarel is a Master's thesis project that analyses Curriculum Learning (CL) methods in Reinforcement Learning (RL).
Agents are trained on three environments with twelve curriculum strategies and compared on the same target task.

| Environment | Agents | Curriculum parameter (easy → target) |
|---|---|---|
| CartPole (`CartPole-v1`) | `dqn`, `q-learning` | pole half-length 1.0 → 0.5 |
| MountainCar (`MountainCar-v0`) | `dqn`, `ppo`, `q-learning` | gravity 0.00025 → 0.0025 |
| Boxing (`ALE/Boxing-v5`) | `dqn`, `ppo` | frameskip 1 → 4 |

Curricula: `baseline` (no curriculum), `one-pass`, `root-p`, `hard`, `linear`, `logarithmic`, `logistic`, `mixture`,
`polynomial`, `anti-curriculum` (target → easy), `transfer-learning`, `teacher-learning`.
Every curriculum ends on the target task, and agents are always evaluated on the target task (the env default).

## Setup

Python 3.11 with [uv](https://docs.astral.sh/uv/):

```shell
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m pytest            # ~10 s, checks agents, curricula, metrics and configs
```

Run every command below from the repository root. They use `python -m ...`, so the `environments` package is importable.

## Training a single agent

Each environment has a runner for one agent × curriculum × seed:

```shell
python -m environments.cart_pole.runner         -a dqn -c linear -s 0
python -m environments.mountain_car.runner      -a ppo -c teacher-learning -s 0
python -m environments.atari_games.boxing.runner -a dqn -c baseline -s 0
```

| Flag | Meaning |
|---|---|
| `-a` | agent (see the table above) |
| `-c` | curriculum |
| `-s` | random seed (default 0) |
| `-e` | override total training episodes, e.g. `-e 50` for a quick run |
| `-i` | override episodes between evaluations |
| `-r` | watch the agent: one greedy episode in a game window at the start and every 10% of training |
| `--render_every` | fraction of training between watched episodes (default `0.1`) |
| `--render_fps` | playback speed of watched episodes (default 60; `0` = as fast as possible) |
| `-p` | continue from a saved checkpoint in `agents/` |
| `-v` | verbose: log a summary of every evaluation |

### Watching progress

The runner shows a progress bar over training episodes with live metrics of the latest evaluation:

```text
dqn/linear/seed0:  42% 210/510 [00:35<00:51, 5.9episode/s, difficulty=0.79, eps=0.214, eval=22/51, reward=187.3]
```

Add `-v` to also log a full summary of every evaluation (stability, AAR, SES, mean/std reward, success rate).
Two more ways to watch an agent:

- **Game window:** add `-r` to watch the agent play one greedy episode at the start and after every 10% of training,
  e.g. `python -m environments.mountain_car.runner -a dqn -c linear -e 100 -r`. An overlay shows where training is
  (`30% of training (evaluation 6/20, episode 70/210)`), the step and the return. **Up/Down** double/halve the playback
  speed, **0** plays as fast as possible, `--render_fps 120` sets the start speed, `--render_every 0.25` shows fewer
  episodes. Watching uses a separate env, so it does not change training or metrics. Closing the window stops further
  episodes while training continues.
- **Live learning curves:** start TensorBoard in a second terminal and open http://localhost:6006:

  ```shell
  tensorboard --logdir runs/cart_pole              # or runs/mountain_car, runs/atari_games/boxing
  ```

## Running experiment sweeps (datasets for the notebooks)

A sweep runs every agent × curriculum × seed listed in a YAML config, in parallel, and writes the datasets the
notebooks read:

```shell
python -m scripts.run_experiments config/cart_pole.yaml       # ~30-40 min
python -m scripts.run_experiments config/mountain_car.yaml    # ~1-1.5 h
python -m scripts.run_experiments config/boxing.yaml          # several hours, see the note in the config
```

Times are rough estimates for an M-series Mac, based on measured throughput.

Check the pipeline first with the smoke configs (about a minute each, results not meaningful):

```shell
python -m scripts.run_experiments config/smoke/cart_pole.yaml --overwrite
```

Run part of a sweep, e.g. to split Boxing over several sessions:

```shell
python -m scripts.run_experiments config/boxing.yaml --agents dqn --curricula baseline linear --seeds 0
```

An interrupted sweep resumes where it stopped: re-run the same command. If you change a config, the runner refuses
to mix the new results with existing ones. Re-run with `--overwrite` to replace them.

### Watching a sweep

The `ui` section of the config (or the matching CLI flag) controls what you see:

```yaml
ui:
  progress: true      # one live line per running run: evaluation k/N, reward, curriculum difficulty
  tensorboard: false  # start TensorBoard on http://localhost:6006 with live curves   (CLI: --tensorboard)
  render: false       # watch the agent in a game window every render_every of training; one run at a time (CLI: --render)
  render_every: 0.1   # fraction of training between watched episodes
  render_fps: 60      # playback speed (0 = max); Up/Down change it live
```

For example, watch one configuration play: `python -m scripts.run_experiments config/cart_pole.yaml --agents dqn --curricula linear --seeds 0 --render`.
Full training output of each run is in `logs/<env>/<agent>/<curriculum>__seed<k>.log`, which you can follow with `tail -f`.

### Config format

```yaml
env: cart_pole            # cart_pole | mountain_car | boxing
seeds: [0, 1, 2]
jobs: 5                   # parallel processes
curricula: all            # or a list, e.g. [baseline, linear]
agents:                   # agent -> hyperparameter overrides (any key of the agent's DEFAULT_HYPERPARAMETERS)
  dqn:
    total_episodes: 500
    evaluation_interval: 10   # episodes between evaluations; also the number of evaluation episodes
```

Unknown keys fail before any run starts.

## Outputs

| Path | Content | In git |
|---|---|---|
| `datasets/<env>/<agent>.csv` | merged results: one row per agent × curriculum × seed × evaluation | yes |
| `datasets/<env>/runs/` | per-run CSV + exact hyperparameters (used for resuming) | yes |
| `datasets/<env>/config.yaml` | the config that produced the datasets | yes |
| `logs/` | per-run training output | no |
| `runs/` | TensorBoard logs | no |
| `figures/` | per-run metric plots | no |
| `agents/` | model checkpoints | no |

Dataset columns: `agent_name`, `curriculum_name`, `seed`, `evaluation`, `steps` (cumulative env steps),
`difficulty` (curriculum parameter during that block), `mean_reward`, `std_reward`, `total_reward`, `success_rate`
(evaluation on the target task), `learning_stability`, `aar`, `ses` (training metrics).

## Analysis

`notebooks/CartPole.ipynb`, `notebooks/MountainCar.ipynb` and `notebooks/Boxing.ipynb` load the datasets and compare
all curricula against the baseline: difference-to-baseline heatmaps across agents, rankings with confidence intervals,
learning curves of each curriculum vs the baseline, and the realised curriculum schedules. Figures are also saved to
`figures/<env>/comparison/`.

## Results

Produced by the configs in `config/` (budgets reduced to fit a local machine; see each config) and summarised with
`python -m analysis.report --readme`. All numbers are evaluation returns on the **target task**, given as mean ± 95% t
interval over seeds:

- **final return**: mean over the last 20% of evaluations (where training ended up);
- **AUC**: mean over all evaluations (speed and level combined; every curriculum gets the same episode budget);
- **Δ vs baseline**: Welch 95% interval; the verdict is *better*/*worse* only when that interval excludes zero;
- **seeds reaching threshold**: seeds whose evaluation return reached the threshold at least once.

With 2–3 seeds the intervals are wide. "No clear difference" means the data cannot separate a method from the
baseline, not that the two are equal.

<!-- results:start -->
<!-- results:end -->

## Contributing

See [DEVELOPER.md](./DEVELOPER.md) for pre-commit setup.

## License

[MIT](./LICENSE)
