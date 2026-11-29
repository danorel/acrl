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

**Findings.** Whether a curriculum helps depends on the agent and on what the easy tasks teach:

- **CartPole:** no difference in final return, but DQN likely finds a good policy sooner with a curriculum. All 11
  curricula reach a return of 200 earlier than the baseline (60–127 vs 143 episodes), and 5 of them solve the task (475)
  on every seed, against 2 of 3 seeds for the baseline. DQN's instability then erases the head start by the end of
  training.
- **MountainCar, Q-learning:** 4 of 11 curricula reach a significantly better final return (up to +29 over the
  baseline), but most learn more slowly on the target task while they train on easier ones.
- **MountainCar, PPO:** 8 of 11 curricula are significantly **worse**. At gravity ≤ 0.001, the easy first third of the
  curriculum, "always push right" already solves the task, so the easy tasks teach a strategy that fails on the target
  task. PPO commits to it, while ε-greedy agents keep exploring.

Details and Boxing are in [Results](#results).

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

- **Final return:** no curriculum separates from the baseline at the 95% level, for either agent. Vanilla DQN oscillates
  strongly between consecutive evaluations (50 to 350 return) for every curriculum, including the baseline, so where
  training ends up is mostly noise.
- **Speed (DQN):** curricula reach good policies sooner. Every curriculum reaches a return of 200 earlier than the
  baseline: 60–127 training episodes against 143 (transfer-learning 60, root-p 67, teacher-learning 73). Five curricula
  (linear, logistic, one-pass, teacher-learning, transfer-learning) reach the solved level 475 on all 3 seeds and peak at
  500, against 2 of 3 seeds and 425 episodes for the baseline (transfer-learning: 240 episodes). None of these
  differences is significant on its own with 3 seeds. Still, the direction is the same for all 11 curricula; the caveat
  is that they all share the same three baseline seeds.
- **Stability (DQN):** one-pass is the only significant CartPole result. Its training rewards vary less than the
  baseline's (std 20 vs 32 per evaluation block), and its evaluation return jumps least between evaluations (44 vs 56).
- **Q-learning:** final return is within ±16 of the baseline for every curriculum. No seed reaches 475, and the curves are
  still rising at 5000 episodes. Curricula make training significantly noisier for 9 of 11 schedules (partly mechanical:
  a longer pole gives longer, more variable episodes). Logarithmic, polynomial and teacher-learning also peak
  significantly lower (190–260 vs 355).
- **Next steps:** more seeds (5–10) to confirm the DQN speed-up, longer Q-learning budgets, and a more stable DQN
  (e.g. Double DQN, lower learning rate), so that an early lead is not lost to the agent's own instability.

**MountainCar** (`config/mountain_car.yaml`: DQN 200, PPO 250, Q-learning 1500 episodes, 3 seeds):

- **The easy end of the curriculum teaches the wrong skill.** The engine force is 0.001. With gravity ≤ 0.001 (the first
  third of the 0.00025 → 0.0025 range), always pushing right reaches the goal in under 70 steps. At the target gravity
  0.0025 it never does, and the car has to swing back and forth to build momentum.
- **PPO:** 8 of 11 curricula are significantly worse than the baseline. Most of them never leave −1000 on the target task.
  The three that cope (root-p, logarithmic, transfer-learning) move to hard gravity early. Anti-curriculum shows the
  mechanism directly: PPO reaches about −600 on the target task while training on it, then falls back to −1000 once the
  curriculum moves to the easy tasks.
- **Q-learning:** mixture (+29 ± 7), logarithmic, polynomial and hard have a significantly better final return than the
  baseline (−188). However, most curricula have a lower AUC because evaluation on the target task suffers while the
  agent trains on easier gravity: better final policy, slower learning on the target.
- **DQN:** no significant differences. Gradual schedules (one-pass, linear, mixture) have the highest means, but
  outcomes are bimodal per seed (solved or not), so 3 seeds cannot separate them.

![MountainCar PPO: most curricula never leave -1000 on the target task](docs/images/mountain_car_ppo_curves.png)

**Boxing**: sweep in progress (1 seed). Regenerate the tables with `python -m analysis.report --readme`.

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

**dqn** (200 training episodes, 3 seeds, threshold -110)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| one-pass | -216.2 ± 221.8 | +209.0 ± 907.1 | no clear difference | -403.7 ± 392.0 | +117.7 ± 392.3 | 1/3 |
| linear | -304.3 ± 406.8 | +120.8 ± 828.2 | no clear difference | -439.5 ± 405.5 | +81.9 ± 396.5 | 1/3 |
| mixture | -327.3 ± 216.3 | +97.9 ± 909.2 | no clear difference | -481.2 ± 406.4 | +40.2 ± 396.9 | 1/3 |
| teacher-learning | -369.7 ± 957.4 | +55.4 ± 872.9 | no clear difference | -483.2 ± 429.6 | +38.2 ± 405.3 | 0/3 |
| transfer-learning | -402.5 ± 640.2 | +22.7 ± 789.5 | no clear difference | -473.6 ± 96.6 | +47.8 ± 437.1 | 0/3 |
| polynomial | -405.3 ± 242.5 | +19.9 ± 898.7 | no clear difference | -611.1 ± 214.6 | -89.8 ± 388.0 | 1/3 |
| **baseline** | -425.2 ± 956.0 | – | – | -521.4 ± 456.9 | – | 0/3 |
| hard | -448.4 ± 346.5 | -23.2 ± 853.8 | no clear difference | -573.1 ± 260.2 | -51.7 ± 378.0 | 0/3 |
| logistic | -521.4 ± 674.8 | -96.2 ± 792.1 | no clear difference | -642.8 ± 330.0 | -121.4 ± 379.4 | 0/3 |
| anti-curriculum | -617.7 ± 1071.8 | -192.6 ± 931.8 | no clear difference | -578.2 ± 611.8 | -56.8 ± 510.0 | 0/3 |
| logarithmic | -628.5 ± 597.1 | -203.3 ± 788.6 | no clear difference | -577.1 ± 61.1 | -55.7 ± 448.6 | 0/3 |
| root-p | -777.4 ± 229.6 | -352.2 ± 904.0 | no clear difference | -621.6 ± 80.0 | -100.2 ± 443.0 | 0/3 |

Final return clearly better than baseline: none; clearly worse: none.

**ppo** (250 training episodes, 3 seeds, threshold -110)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| root-p | -207.3 ± 142.0 | +167.6 ± 581.7 | no clear difference | -652.7 ± 297.0 | +7.5 ± 340.8 | 0/3 |
| transfer-learning | -326.1 ± 527.7 | +48.8 ± 526.9 | no clear difference | -725.9 ± 363.8 | -65.8 ± 356.0 | 0/3 |
| logarithmic | -345.9 ± 408.4 | +29.0 ± 506.1 | no clear difference | -632.3 ± 269.1 | +27.8 ± 338.6 | 0/3 |
| **baseline** | -374.9 ± 613.0 | – | – | -660.2 ± 410.3 | – | 0/3 |
| one-pass | -956.2 ± 188.7 | -581.2 ± 562.1 | worse | -989.9 ± 43.5 | -329.7 ± 405.5 | 0/3 |
| hard | -967.0 ± 122.7 | -592.1 ± 589.0 | worse | -992.4 ± 28.3 | -332.2 ± 408.3 | 0/3 |
| anti-curriculum | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -944.1 ± 181.7 | -283.9 ± 352.6 | 0/3 |
| linear | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -1000.0 ± 0.0 | -339.8 ± 410.3 | 0/3 |
| logistic | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -1000.0 ± 0.0 | -339.8 ± 410.3 | 0/3 |
| mixture | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -1000.0 ± 0.0 | -339.8 ± 410.3 | 0/3 |
| polynomial | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -1000.0 ± 0.0 | -339.8 ± 410.3 | 0/3 |
| teacher-learning | -1000.0 ± 0.0 | -625.1 ± 613.0 | worse | -1000.0 ± 0.0 | -339.8 ± 410.3 | 0/3 |

Final return clearly better than baseline: none; clearly worse: one-pass, hard, anti-curriculum, linear, logistic, mixture, polynomial, teacher-learning.

**q_learning** (1500 training episodes, 3 seeds, threshold -110)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| mixture | -158.4 ± 8.0 | +29.1 ± 6.7 | better | -412.1 ± 61.7 | -198.2 ± 51.1 | 0/3 |
| teacher-learning | -162.6 ± 47.4 | +24.9 ± 46.7 | no clear difference | -204.9 ± 67.9 | +8.9 ± 56.8 | 0/3 |
| anti-curriculum | -168.1 ± 57.1 | +19.4 ± 56.5 | no clear difference | -198.0 ± 15.1 | +15.9 ± 29.5 | 0/3 |
| linear | -171.2 ± 20.3 | +16.3 ± 18.8 | no clear difference | -417.3 ± 67.4 | -203.5 ± 56.3 | 0/3 |
| logarithmic | -172.4 ± 8.8 | +15.1 ± 7.3 | better | -228.9 ± 12.2 | -15.0 ± 30.7 | 0/3 |
| polynomial | -172.7 ± 6.2 | +14.8 ± 5.5 | better | -620.2 ± 45.6 | -406.3 ± 38.1 | 0/3 |
| transfer-learning | -172.9 ± 18.6 | +14.6 ± 17.0 | no clear difference | -297.6 ± 18.4 | -83.8 ± 28.5 | 0/3 |
| one-pass | -173.2 ± 19.3 | +14.3 ± 17.7 | no clear difference | -415.9 ± 44.7 | -202.1 ± 37.4 | 0/3 |
| root-p | -176.8 ± 13.0 | +10.7 ± 11.1 | no clear difference | -250.0 ± 13.8 | -36.2 ± 30.1 | 0/3 |
| hard | -181.8 ± 5.8 | +5.7 ± 5.3 | better | -433.9 ± 73.2 | -220.0 ± 62.2 | 0/3 |
| **baseline** | -187.5 ± 5.9 | – | – | -213.9 ± 34.3 | – | 0/3 |
| logistic | -193.0 ± 24.5 | -5.5 ± 23.1 | no clear difference | -548.7 ± 42.7 | -334.8 ± 36.1 | 0/3 |

Final return clearly better than baseline: mixture, logarithmic, polynomial, hard; clearly worse: none.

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
