# aclarel: curriculum learning for reinforcement learning

Does training a reinforcement-learning agent on easier versions of a task first help it learn the real task? This Master's
thesis project compares **12 curriculum strategies** across **3 environments** and **3 agent families** (DQN, PPO, tabular
Q-learning), with several seeds per configuration and 95% confidence intervals against a no-curriculum baseline.

![CartPole DQN: each curriculum (blue) vs the baseline (gray), mean and 95% CI over 3 seeds](docs/images/cart_pole_dqn_curves.png)

## At a glance

| Environment | Agents | Curriculum parameter (easy → target) |
|---|---|---|
| CartPole (`CartPole-v1`) | `dqn`, `q-learning` | pole half-length 1.0 → 0.5 |
| MountainCar (`MountainCar-v0`) | `dqn`, `ppo`, `q-learning` | gravity 0.00025 → 0.0025 |
| Boxing (`ALE/Boxing-v5`) | `dqn`, `ppo` | frameskip 1 → 4 |

Curricula: `baseline` (no curriculum), `one-pass`, `root-p`, `hard`, `linear`, `logarithmic`, `logistic`, `mixture`,
`polynomial`, `anti-curriculum` (target → easy), `transfer-learning`, `teacher-learning`.
Every curriculum ends on the target task, and agents are always evaluated on the target task (the env default).

**Findings.** At the budgets that fit on a laptop, no curriculum beats the baseline with statistical confidence on
CartPole. Seed-to-seed variance, especially vanilla DQN's instability, is larger than any curriculum effect.
Details, MountainCar and Boxing are in [Results](#results).

**What the code base shows:**

- **Correctness audit of the original thesis code.** The first version could not support its conclusions, so it was
  fixed bug by bug, each with a commit that explains the root cause:
  - the learning rate decayed to ~0 within the first updates (after one update on MountainCar);
  - "PPO" sampled stale transitions from a replay buffer and ran GAE over shuffled data; it is now an on-policy rollout
    PPO, checked against CartPole;
  - tabular Q-learning updated the wrong table cells (NumPy tuple fancy-indexing) and bootstrapped from terminal states;
  - curriculum bugs: `root-p` was constant, `mixture` reset to the easiest task halfway through, CartPole physics were
    only partially updated, and two environments trained on a different final task than the one they were evaluated on;
  - training metrics paired per-episode rewards with per-step factors.
- **Reproducible experiments.** YAML-configured sweeps run in parallel and resume after interruption. Every run is
  seeded and stores its exact hyperparameters, and results from different configs never mix.
- **Honest statistics.** Metrics are computed per run and then aggregated over seeds with t intervals. A method is
  called better or worse only when its Welch interval against the baseline excludes zero.
- **Tooling.** A live progress bar with metrics, TensorBoard, a game window that shows the agent every 10% of
  training with a progress overlay, and 130+ tests (pytest) covering agents, curricula, metrics and configs.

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

### Key findings

*Interpretation of the tables below; update it when the datasets change.*

**CartPole** (`config/cart_pole.yaml`: DQN 500 episodes, Q-learning 5000 episodes, 3 seeds):

- No curriculum separates from the baseline at the 95% level, for either agent and either metric.
- DQN: 10 of 11 curricula have a higher mean final return than the baseline (largest: teacher-learning +158), but the
  intervals span ±60 to ±360 and the AUC differences are within ±20. Vanilla DQN oscillates strongly between consecutive
  evaluations (50 to 350 return) for every curriculum, including the baseline, so this run-to-run noise dominates.
- Q-learning: every curriculum is within ±16 of the baseline in final return. No seed reaches the 475 threshold, and the
  curves are still rising at 5000 episodes, so the budget is too short to show a curriculum effect.
- Before concluding that curricula do not help here, the next steps are more seeds (5-10), longer budgets, and a more
  stable DQN (e.g. Double DQN, lower learning rate).

**MountainCar** and **Boxing**: sweeps not finished yet. Regenerate the tables with `python -m analysis.report --readme`.

![CartPole: final return of each curriculum minus the baseline, per agent](docs/images/cart_pole_delta_final_return.png)

<!-- results:start -->
### CartPole

**dqn** (500 training episodes, 3 seeds, threshold 475)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| teacher-learning | 218.8 ± 363.4 | +158.1 ± 350.6 | no clear difference | 133.7 ± 79.2 | +17.4 ± 74.8 | 3/3 |
| logistic | 156.8 ± 212.3 | +96.0 ± 193.2 | no clear difference | 105.6 ± 63.0 | -10.8 ± 70.3 | 3/3 |
| anti-curriculum | 131.8 ± 107.8 | +71.0 ± 88.9 | no clear difference | 123.8 ± 108.2 | +7.4 ± 90.8 | 2/3 |
| one-pass | 127.1 ± 262.4 | +66.3 ± 245.7 | no clear difference | 114.6 ± 136.0 | -1.7 ± 112.2 | 3/3 |
| transfer-learning | 120.9 ± 75.5 | +60.2 ± 66.2 | no clear difference | 109.5 ± 63.2 | -6.8 ± 70.3 | 3/3 |
| hard | 100.5 ± 148.4 | +39.7 ± 126.3 | no clear difference | 96.1 ± 29.5 | -20.3 ± 75.8 | 1/3 |
| logarithmic | 90.4 ± 213.5 | +29.6 ± 194.3 | no clear difference | 103.5 ± 131.0 | -12.8 ± 108.1 | 2/3 |
| root-p | 87.4 ± 187.1 | +26.6 ± 166.6 | no clear difference | 101.3 ± 84.8 | -15.0 ± 77.2 | 1/3 |
| linear | 85.1 ± 138.1 | +24.3 ± 115.8 | no clear difference | 105.4 ± 94.6 | -11.0 ± 82.3 | 3/3 |
| polynomial | 73.1 ± 127.4 | +12.4 ± 105.7 | no clear difference | 108.3 ± 30.7 | -8.0 ± 75.3 | 1/3 |
| **baseline** | 60.8 ± 68.9 | – | – | 116.3 ± 84.3 | – | 2/3 |
| mixture | 58.1 ± 54.2 | -2.7 ± 57.9 | no clear difference | 100.8 ± 92.4 | -15.6 ± 81.0 | 1/3 |

Final return clearly better than baseline: none; clearly worse: none.

**q_learning** (5000 training episodes, 3 seeds, threshold 475)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| one-pass | 166.7 ± 35.5 | +15.8 ± 59.9 | no clear difference | 122.2 ± 10.4 | -2.2 ± 17.8 | 0/3 |
| hard | 165.7 ± 16.5 | +14.8 ± 67.7 | no clear difference | 123.2 ± 30.7 | -1.2 ± 25.4 | 0/3 |
| transfer-learning | 165.5 ± 62.7 | +14.6 ± 61.7 | no clear difference | 131.8 ± 27.9 | +7.5 ± 23.3 | 0/3 |
| logistic | 159.1 ± 26.1 | +8.2 ± 63.6 | no clear difference | 118.9 ± 26.6 | -5.5 ± 22.4 | 0/3 |
| linear | 158.2 ± 73.3 | +7.2 ± 66.0 | no clear difference | 115.5 ± 24.5 | -8.9 ± 21.1 | 0/3 |
| mixture | 156.4 ± 59.2 | +5.4 ± 60.7 | no clear difference | 115.8 ± 28.8 | -8.6 ± 24.0 | 0/3 |
| polynomial | 154.1 ± 31.8 | +3.2 ± 61.3 | no clear difference | 118.1 ± 2.7 | -6.2 ± 20.9 | 0/3 |
| **baseline** | 150.9 ± 71.4 | – | – | 124.4 ± 21.2 | – | 0/3 |
| anti-curriculum | 149.0 ± 32.0 | -2.0 ± 61.2 | no clear difference | 116.6 ± 12.6 | -7.7 ± 17.5 | 0/3 |
| root-p | 140.7 ± 27.1 | -10.2 ± 63.2 | no clear difference | 120.4 ± 13.6 | -3.9 ± 17.5 | 0/3 |
| logarithmic | 139.3 ± 16.6 | -11.6 ± 67.7 | no clear difference | 121.4 ± 15.9 | -2.9 ± 17.7 | 0/3 |
| teacher-learning | 139.1 ± 56.4 | -11.8 ± 60.1 | no clear difference | 110.5 ± 18.2 | -13.9 ± 18.2 | 0/3 |

Final return clearly better than baseline: none; clearly worse: none.

### MountainCar

No results yet: run `python -m scripts.run_experiments config/mountain_car.yaml`, then `python -m analysis.report --readme`.

### Boxing

No results yet: run `python -m scripts.run_experiments config/boxing.yaml`, then `python -m analysis.report --readme`.

<!-- results:end -->

## Quickstart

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

## Contributing

See [DEVELOPER.md](./DEVELOPER.md) for pre-commit setup.

## License

[MIT](./LICENSE)
