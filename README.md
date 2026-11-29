# acrl: curriculum learning for reinforcement learning

Does training a reinforcement-learning agent on easier versions of a task first help it learn the real task? This Master's
thesis project compares **12 curriculum strategies** across **3 environments** and **3 agent families** (DQN, PPO, tabular
Q-learning), with several seeds per configuration and 95% confidence intervals against a no-curriculum baseline.

## Status

**Finished (November 2026).** CartPole and MountainCar ran in full: all 12 curricula, 3 seeds each. Boxing ran for 3
curricula with 1 seed and was stopped on purpose, because a laptop budget is far too small for Atari (see
[Results](#boxing)). The project is no longer under active development. Open questions are listed in
[Future directions](#future-directions).

## At a glance

| Environment | Agents | Curriculum parameter (easy → target) |
|---|---|---|
| CartPole (`CartPole-v1`) | `dqn`, `q-learning` | pole half-length 1.0 → 0.5 |
| MountainCar (`MountainCar-v0`) | `dqn`, `ppo`, `q-learning` | gravity 0.00025 → 0.0025 |
| Boxing (`ALE/Boxing-v5`) | `dqn`, `ppo` | frameskip 1 → 4 |

Curricula: `baseline` (no curriculum), `one-pass`, `root-p`, `hard`, `linear`, `logarithmic`, `logistic`, `mixture`,
`polynomial`, `anti-curriculum` (target → easy), `transfer-learning`, `teacher-learning`.
Every curriculum ends on the target task, and agents are always evaluated on the target task (the env default).

**In short:** curricula rarely changed where training ended up. They changed how fast agents got there: for the
better when the easy version of a task needs the same skill as the real one (CartPole), for the worse when it can be
solved some other way (MountainCar). See [Results](#results).

**What's in the code base:**

- **A correctness audit of the original thesis code.** The first version had bugs that made its conclusions
  unreliable. Each one is fixed in its own commit that explains the cause. The main ones:
  - the learning rate shrank to almost zero after the first few updates;
  - "PPO" was not really PPO: it trained on stale data from a replay buffer. It is now a standard on-policy PPO,
    checked on CartPole;
  - Q-learning wrote its updates into the wrong cells of its table;
  - several curricula were broken: one never changed difficulty, one jumped back to the easiest task halfway through,
    and two environments trained on a different final task than the one used for evaluation.
- **Reproducible experiments.** Each sweep is a YAML file. Runs execute in parallel, resume after an interruption,
  are seeded, and record their exact settings.
- **Careful statistics.** Every configuration runs with several seeds. A curriculum is called better or worse only
  when its 95% confidence interval against the baseline excludes zero.
- **Tooling.** Live progress bars, TensorBoard, a window that shows the agent playing every 10% of training, and
  130+ tests.

## Results

Training budgets are cut down to fit a laptop (see `config/`). Each configuration ran with 3 seeds (Boxing: 1). All
numbers are evaluation returns on the target task.

### Summary

Curricula barely changed the final result. They changed how quickly agents got there, and whether they got there at
all. What decided it was one question: **does the easy version of the task need the same skill as the real one?**

- **CartPole: yes.** A longer pole falls more slowly but is balanced the same way. Curricula helped DQN find a good
  policy sooner.
- **MountainCar: no.** Under weak gravity the car reaches the flag by just driving right. Under real gravity it has to
  rock back and forth to build momentum. Curricula badly hurt PPO, which never recovered from the easy tasks,
  and helped Q-learning only a little.
- **Boxing:** the budget was far too small. Both agents ended up worse than random play, with or without a
  curriculum.

With 3 seeds most differences are not statistically significant, so read the speed-ups below as likely, not proven.

### CartPole

**Setup.** DQN for 500 episodes and Q-learning for 5000 episodes, 3 seeds each. The curriculum shortens the pole from
1.0 to 0.5, the target task.

**Main result.** Curricula did not change the final result, but DQN likely found a good policy sooner with one.

| Agent | Final return vs baseline | Learning speed vs baseline |
|---|---|---|
| DQN | No difference | Faster: first return of 200 after 60 to 127 episodes instead of 143, with all 11 curricula. Five curricula solved the task (return 475) on all 3 seeds; the baseline did on 2 |
| Q-learning | No difference (within 16 points) | No difference. Training was noisier with most curricula |

**Why.** A longer pole falls more slowly but is balanced the same way, so the easy tasks teach the skill the real task
needs. The DQN speed-up is not significant for any single curriculum with 3 seeds, but all 11 point the same way. They
share the same three baseline runs, though, so an unlucky baseline would look the same. The advantage is gone by the
end because DQN itself is unstable: its return swings between about 50 and 350 from one evaluation to the next, with
or without a curriculum. One-pass is the only significant result here: it made DQN's training noticeably smoother.
Q-learning was still improving after 5000 episodes, so its budget was too short to show any effect.

![CartPole DQN: each curriculum (blue) vs the baseline (gray), mean and 95% CI over 3 seeds](docs/images/cart_pole_dqn_curves.png)

### MountainCar

**Setup.** DQN for 200 episodes, PPO for 250 and Q-learning for 1500, 3 seeds each. The curriculum raises gravity from
0.00025 to 0.0025, the target task.

**Main result.** Curricula hurt PPO badly and helped Q-learning a little.

| Agent | Final return vs baseline | Learning speed vs baseline |
|---|---|---|
| DQN | No clear difference: results vary too much between seeds | No clear difference |
| PPO | Worse with 8 of 11 curricula; most never reach the flag (−1000 vs −375) | Slower or never |
| Q-learning | Better with 4 of 11 curricula; best is mixture (−158 vs −188) | Slower with most curricula while they train on easy tasks |

**Why.** The engine pushes with a force of 0.001. Over the first third of the curriculum (gravity up to 0.001),
driving right without stopping reaches the flag in under 70 steps. Under the real gravity that never works: the car
has to rock back and forth to build momentum. So the easy tasks reward a habit the real task punishes, and PPO does not
recover from it within the budget. The three curricula that move to strong gravity early (root-p, logarithmic,
transfer-learning) avoid the problem. Anti-curriculum shows the mechanism most clearly: it starts on the real task,
where PPO reaches about −600, then drops back to −1000 once the curriculum switches to the easy tasks. Q-learning
keeps taking random exploratory actions, which is the likely reason it recovers and ends up slightly ahead.

![MountainCar PPO: most curricula never leave -1000 on the target task](docs/images/mountain_car_ppo_curves.png)

### Boxing

**Setup.** DQN and PPO for 30 episodes, 1 seed. Only three curricula ran (baseline, one-pass and root-p) before the sweep
was stopped on purpose. The curriculum raises frameskip from 1 to 4, the target task.

**Main result.** Neither agent learned Boxing at this budget, with or without a curriculum. Both ended far below random
play, which scores about 0.

| Agent | Final return vs baseline | Learning speed vs baseline |
|---|---|---|
| DQN | No difference: about −43 to −49 with all three | No learning: from about −9 at the start to about −41 at the end |
| PPO | No difference: about −70 to −100 | No learning: ends at −88 to −100, losing almost every exchange |

**Why.** Each run saw 60,000 to 140,000 environment steps. Atari agents usually train for 10 million frames or more.
Both agents quickly settled on one fixed behaviour that the built-in opponent exploits. With 1 seed and almost no
learning, a comparison of curricula would only measure noise, so the sweep was stopped after these six runs.

### Full result tables

Generated from `datasets/` with `python -m analysis.report --readme`. Each row is mean ± 95% interval over seeds.

- **final return:** average over the last 20% of evaluations, i.e. where training ended up;
- **AUC:** average over all evaluations, i.e. how fast the agent got there;
- **Δ vs baseline:** the difference to the baseline. The verdict is *better* or *worse* only when the interval excludes
  zero; "no clear difference" means the data cannot tell the two apart, not that they are equal.

The notebooks (`notebooks/`) add learning curves, curriculum schedules, and speed and stability tables.

<!-- results:start -->
<details><summary><b>CartPole</b>: per-curriculum tables</summary>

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

**q-learning** (5000 training episodes, 3 seeds, threshold 475)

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

</details>

<details><summary><b>MountainCar</b>: per-curriculum tables</summary>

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

**q-learning** (1500 training episodes, 3 seeds, threshold -110)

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

</details>

<details><summary><b>Boxing</b>: per-curriculum tables</summary>

**dqn** (30 training episodes, 1 seeds, threshold 0)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| **baseline** | -42.6 | – | – | -18.1 | – | 0/1 |
| root-p | -43.3 | -0.7 | n/a (1 seed) | -41.0 | -23.0 | 0/1 |
| one-pass | -48.5 | -5.9 | n/a (1 seed) | -40.2 | -22.1 | 0/1 |

Final return clearly better than baseline: none; clearly worse: none.

**ppo** (30 training episodes, 1 seeds, threshold 0)

| curriculum | final return | Δ final vs baseline | final verdict | AUC | Δ AUC vs baseline | seeds reaching threshold |
|---|---|---|---|---|---|---|
| root-p | -70.5 | +23.7 | n/a (1 seed) | -58.6 | -6.7 | 0/1 |
| **baseline** | -94.2 | – | – | -51.9 | – | 0/1 |
| one-pass | -100.0 | -5.8 | n/a (1 seed) | -90.4 | -38.5 | 0/1 |

Final return clearly better than baseline: none; clearly worse: none.

</details>

<!-- results:end -->

## Future directions

The results suggest several directions worth exploring. Each one follows from a specific finding above.

1. **Choose what the curriculum varies, not just how fast.** MountainCar failed because weak gravity makes the task
   solvable in a different way. A curriculum that keeps the skill the same should behave differently, for example
   starting the car part-way up the hill or with some initial speed, then moving the start back down (the idea behind
   *Reverse Curriculum Generation*, Florensa et al., 2017). Comparing such a curriculum with the gravity one would test
   the main claim of this project directly.

2. **Confirm the CartPole speed-up.** Every curriculum helped DQN reach a good policy sooner, but none of the
   differences was significant with 3 seeds. Ten or more seeds, with time-to-threshold as the main metric, would show
   whether the effect is real.

3. **Let the teacher watch the target task.** Here the teacher curriculum adapted to the reward on the current, easy
   task. That is exactly the signal that misled PPO on MountainCar. Teachers driven by learning progress (Matiisen et
   al., 2017; ALP-GMM, Portelas et al., 2019), or a simple check of target-task return before raising difficulty, could
   catch a curriculum that teaches the wrong habit.

4. **Study how exploration interacts with curricula.** PPO, whose exploration fades as its policy becomes confident,
   was hurt the most, while ε-greedy agents recovered. Keeping exploration up when the task changes, for example by
   raising PPO's entropy bonus at each curriculum step, may be enough to fix it.

5. **Use stronger baselines and longer runs.** Vanilla DQN's instability hid most effects on CartPole. Double DQN,
   longer budgets and a tuned learning rate would show whether curricula still matter once the agent itself is stable.

6. **Scale the Atari experiment, or replace it.** Boxing needs millions of frames, which a laptop cannot provide.
   Either run it on a GPU with parallel environments, or use MinAtar (Young & Tian, 2019): small Atari-like games
   designed for exactly this kind of study on modest hardware.

7. **Use statistics built for few seeds.** The interquartile mean and performance profiles from *rliable* (Agarwal et
   al., 2021) are more robust than means with t intervals when only a handful of runs is affordable.

For a broader overview of curriculum learning in RL, see the survey by Narvekar et al. (2020).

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

  Every run has the same name format, `<agent>/<curriculum>/seed<k>` (e.g. `dqn/linear/seed0`), and the same sections,
  numbered in reading order. The x-axis is environment steps.

  | Section | What it shows |
  |---|---|
  | `1_eval` | return and success rate on the target task: **the thing to watch** |
  | `2_curriculum` | the difficulty the agent is currently training on |
  | `3_train` | training return, stability, AAR, SES, epsilon |
  | `4_loss` | optimisation losses |

  To compare runs, type a regex in the run filter on the left, e.g. `dqn/(baseline|linear)/`. The **HPARAMS** tab lists
  every run with its final return and AUC, so all curricula can be compared in one table. To rebuild the logs of
  finished experiments from `datasets/` (for example after deleting `runs/`), use
  `python -m scripts.rebuild_tensorboard`.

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
| `runs/` | TensorBoard logs (`python -m scripts.rebuild_tensorboard` recreates them from `datasets/`) | no |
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
