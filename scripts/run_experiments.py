"""Run an agent x curriculum x seed sweep described by a YAML config and write the datasets used by the notebooks.

Each run writes datasets/<env>/runs/<agent>/<curriculum>__seed<k>.csv plus a .json with the exact
hyperparameters. Existing runs are skipped only if their hyperparameters match the config, so an
interrupted sweep resumes where it stopped and results from different configs never mix. Finally all
runs of an agent are merged into datasets/<env>/<agent>.csv. Training output of each run goes to
logs/<env>/<agent>/<curriculum>__seed<k>.log.

Run from the repository root:
    python -m scripts.run_experiments config/cart_pole.yaml
    python -m scripts.run_experiments config/cart_pole.yaml --agents dqn --curricula baseline linear --seeds 0
    python -m scripts.run_experiments config/cart_pole.yaml --curricula linear --seeds 0 --render
"""
import argparse
import contextlib
import importlib
import json
import logging
import multiprocessing
import os
import pathlib
import queue as queue_module
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import pandas as pd
import yaml
from tqdm import tqdm

from environments.logging_config import configure_logging

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
logger = logging.getLogger("run_experiments")

ENVS = {
    "cart_pole": dict(package="environments.cart_pole", path="cart_pole"),
    "mountain_car": dict(package="environments.mountain_car", path="mountain_car"),
    "boxing": dict(package="environments.atari_games.boxing", path="atari_games/boxing"),
}
CURRICULA = ["baseline", "one-pass", "root-p", "hard", "linear", "logarithmic", "logistic", "mixture", "polynomial",
             "anti-curriculum", "transfer-learning", "teacher-learning"]
UI_DEFAULTS = {"progress": True, "tensorboard": False, "tensorboard_port": 6006, "render": False, "render_every": 0.1, "render_fps": 60}


def datasets_dir(env_name):
    return ROOT_DIR / "datasets" / ENVS[env_name]["path"]


def run_path(env_name, agent_name, curriculum_name, seed):
    return datasets_dir(env_name) / "runs" / agent_name / f"{curriculum_name}__seed{seed}.csv"


def log_path(env_name, agent_name, curriculum_name, seed):
    return ROOT_DIR / "logs" / env_name / agent_name / f"{curriculum_name}__seed{seed}.log"


def run_label(agent_name, curriculum_name, seed):
    return f"{agent_name}/{curriculum_name}/seed{seed}"


def load_config(path):
    config = yaml.safe_load(pathlib.Path(path).read_text())
    env_name = config.get("env")
    if env_name not in ENVS:
        raise SystemExit(f"{path}: 'env' must be one of {sorted(ENVS)}")
    # Silence gym's import-time deprecation banner so the progress display stays readable.
    with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
        registry = importlib.import_module(f"{ENVS[env_name]['package']}.experiments").AGENTS

    agents = {name: overrides or {} for name, overrides in (config.get("agents") or {}).items()}
    if not agents or set(agents) - set(registry):
        raise SystemExit(f"{path}: 'agents' must map some of {sorted(registry)} to hyperparameter overrides")
    for name, overrides in agents.items():
        # Validate up front so a typo fails before any run starts (agents also reject unknown keys).
        unknown = set(overrides) - set(registry[name].DEFAULT_HYPERPARAMETERS)
        if unknown:
            raise SystemExit(f"{path}: unknown hyperparameters for {name}: {sorted(unknown)}. "
                             f"Known: {sorted(registry[name].DEFAULT_HYPERPARAMETERS)}")

    curricula = config.get("curricula", "all")
    curricula = CURRICULA if curricula == "all" else curricula
    if set(curricula) - set(CURRICULA):
        raise SystemExit(f"{path}: unknown curricula {sorted(set(curricula) - set(CURRICULA))}")

    ui = {**UI_DEFAULTS, **(config.get("ui") or {})}
    if set(ui) - set(UI_DEFAULTS):
        raise SystemExit(f"{path}: unknown ui options {sorted(set(ui) - set(UI_DEFAULTS))}. Known: {sorted(UI_DEFAULTS)}")
    return dict(env=env_name, agents=agents, curricula=curricula, seeds=config.get("seeds", [0, 1, 2]),
                jobs=config.get("jobs"), ui=ui)


def run_one(env_name, agent_name, curriculum_name, seed, overrides, torch_threads, progress_queue=None, render=False, render_every=0.1, render_fps=60):
    """Train and evaluate one configuration; returns the run duration in seconds.

    In a worker process (render=False) all training output goes to the run's log file and per-evaluation
    progress is sent through progress_queue. With render=True it runs in the foreground: prints, tqdm and
    a game window for evaluation episodes.
    """
    import torch

    torch.set_num_threads(torch_threads)  # avoid CPU oversubscription when several workers run in parallel
    label = run_label(agent_name, curriculum_name, seed)

    log_file = log_path(env_name, agent_name, curriculum_name, seed)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with contextlib.ExitStack() as stack:
        if not render:
            # Line-buffered so `tail -f` on the run log shows progress live, not only when the run ends.
            log = stack.enter_context(open(log_file, "w", buffering=1))
            stack.enter_context(contextlib.redirect_stdout(log))
            stack.enter_context(contextlib.redirect_stderr(log))
            configure_logging(logging.DEBUG)
        # Imported inside the redirect so import-time banners (gym) land in the run log, not the terminal.
        package = ENVS[env_name]["package"]
        environment = importlib.import_module(f"{package}.environment")
        experiments = importlib.import_module(f"{package}.experiments")
        environment.seed_everything(seed)
        agent = experiments.get_agent(agent_name, curriculum_name, hyperparameters=overrides)
        if progress_queue is not None:
            total = agent.hyperparameters["total_episodes"] // agent.hyperparameters["evaluation_interval"] + 1
            track_measurements = agent.track_measurements

            def track_and_report(evaluation, difficulty, aar, ses, learning_stability, mean_reward, *rest, **kwargs):
                track_measurements(evaluation, difficulty, aar, ses, learning_stability, mean_reward, *rest, **kwargs)
                progress_queue.put((label, evaluation + 1, total, float(mean_reward), float(difficulty)))

            agent.track_measurements = track_and_report
        environment.train_evaluate(agent=agent, curriculum=experiments.get_curriculum(agent), use_render=render, seed=seed,
                                   render_every=render_every, render_fps=render_fps)

    out = run_path(env_name, agent_name, curriculum_name, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    agent.measurements.to_csv(out, index=False)
    out.with_suffix(".json").write_text(json.dumps({"overrides": overrides, "hyperparameters": agent.hyperparameters}, indent=2))
    return time.time() - start


def is_done(env_name, agent_name, curriculum_name, seed, overrides):
    csv = run_path(env_name, agent_name, curriculum_name, seed)
    meta = csv.with_suffix(".json")
    if not csv.exists() or not meta.exists():
        return False
    stored = json.loads(meta.read_text())["overrides"]
    if stored != overrides:
        raise SystemExit(f"{csv} was produced with different hyperparameters {stored} (config now: {overrides}). "
                         f"Re-run with --overwrite to replace it.")
    return True


def merge_runs(env_name, agent_name):
    runs = sorted((datasets_dir(env_name) / "runs" / agent_name).glob("*.csv"))
    if not runs:
        return None
    merged = pd.concat([pd.read_csv(path) for path in runs], ignore_index=True)
    merged = merged.sort_values(["curriculum_name", "seed", "evaluation"]).reset_index(drop=True)
    out = datasets_dir(env_name) / f"{agent_name}.csv"
    merged.to_csv(out, index=False)
    return out, len(runs)


def start_tensorboard(env_name, port):
    logdir = ROOT_DIR / "runs" / ENVS[env_name]["path"]
    logdir.mkdir(parents=True, exist_ok=True)
    tensorboard_log = ROOT_DIR / "logs" / "tensorboard.log"
    tensorboard_log.parent.mkdir(parents=True, exist_ok=True)
    with open(tensorboard_log, "w") as log:
        process = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", str(logdir), "--port", str(port)],
                                   stdout=log, stderr=subprocess.STDOUT)
    time.sleep(3)
    if process.poll() is not None:
        logger.warning("TensorBoard failed to start, see %s; continuing without it.", tensorboard_log.relative_to(ROOT_DIR))
        return None
    logger.info("TensorBoard: http://localhost:%d  (logdir %s)", port, logdir.relative_to(ROOT_DIR))
    return process


def run_parallel(env_name, pending, agents, jobs, torch_threads, show_progress):
    failures = []
    manager = multiprocessing.Manager() if show_progress else None
    progress_queue = manager.Queue() if manager else None
    run_bars, free_positions = {}, list(range(1, jobs + 1))

    def drain_progress():
        while progress_queue is not None:
            try:
                label, done, total, reward, difficulty = progress_queue.get_nowait()
            except queue_module.Empty:
                return
            if label not in run_bars:
                run_bars[label] = tqdm(total=total, desc=label, position=free_positions.pop(0), leave=False, unit="eval")
            bar = run_bars[label]
            bar.set_postfix_str(f"reward {reward:.1f}, difficulty {difficulty:.4g}")
            bar.update(done - bar.n)

    # spawn: forking a process that already initialised torch/MPS is unsafe on macOS.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_one, env_name, *cfg, agents[cfg[0]], torch_threads, progress_queue): cfg for cfg in pending}
        not_done = set(futures)
        with tqdm(total=len(futures), unit="run", desc="sweep", position=0) as overall:
            while not_done:
                finished, not_done = wait(not_done, timeout=0.5, return_when=FIRST_COMPLETED)
                drain_progress()
                for future in finished:
                    cfg = futures[future]
                    label = run_label(*cfg)
                    if label in run_bars:
                        free_positions.append(run_bars[label].pos)
                        run_bars.pop(label).close()
                    try:
                        overall.set_postfix_str(f"last: {label} {future.result():.0f}s")
                    except Exception as error:  # keep the sweep going; report at the end
                        failures.append(cfg)
                        logger.error("FAILED %s: %r (see %s)", label, error, log_path(env_name, *cfg).relative_to(ROOT_DIR))
                    overall.update()
    if manager:
        manager.shutdown()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="YAML sweep config, e.g. config/cart_pole.yaml")
    parser.add_argument("--agents", nargs="+", help="run only these agents from the config")
    parser.add_argument("--curricula", nargs="+", choices=CURRICULA, help="run only these curricula")
    parser.add_argument("--seeds", nargs="+", type=int, help="override seeds from the config")
    parser.add_argument("--jobs", type=int, help="parallel worker processes (default: config, else cpu_count // 2)")
    parser.add_argument("--overwrite", action="store_true", help="re-run configurations that already have results")
    parser.add_argument("--render", action="store_true", help="same as ui.render: true")
    parser.add_argument("--tensorboard", action="store_true", help="same as ui.tensorboard: true")
    parser.add_argument("-v", "--verbose", action="store_true", help="with --render: log a summary of every evaluation")
    args = parser.parse_args()

    configure_logging(logging.DEBUG if args.verbose else logging.INFO)
    sys.stdout.reconfigure(line_buffering=True)  # status lines show up immediately even when piped to a file
    # Treat `kill` like Ctrl+C so the finally block still stops TensorBoard.
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))

    config = load_config(args.config)
    env_name, ui = config["env"], config["ui"]
    ui["render"] |= args.render
    ui["tensorboard"] |= args.tensorboard
    agents = {name: config["agents"][name] for name in (args.agents or config["agents"])}
    curricula = args.curricula or config["curricula"]
    seeds = args.seeds or config["seeds"]
    jobs = 1 if ui["render"] else (args.jobs or config["jobs"] or max(1, multiprocessing.cpu_count() // 2))

    configs = [(a, c, s) for a in agents for c in curricula for s in seeds]
    pending = [cfg for cfg in configs if args.overwrite or not is_done(env_name, *cfg, agents[cfg[0]])]
    mode = "foreground with game window" if ui["render"] else f"{jobs} parallel jobs"
    logger.info("%s: %d runs (%d already done), %s", env_name, len(configs), len(configs) - len(pending), mode)
    if not ui["render"]:
        logger.info("per-run logs: logs/%s/<agent>/<curriculum>__seed<k>.log", env_name)
    datasets_dir(env_name).mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, datasets_dir(env_name) / "config.yaml")  # provenance: which config produced the datasets

    tensorboard = start_tensorboard(env_name, ui["tensorboard_port"]) if ui["tensorboard"] else None
    try:
        if ui["render"]:
            # Game windows must be opened by a foreground process, so run sequentially in this one.
            failures = []
            for cfg in pending:
                logger.info("=== %s ===", run_label(*cfg))
                run_one(env_name, *cfg, agents[cfg[0]], torch_threads=multiprocessing.cpu_count(), render=True, render_every=ui["render_every"],
                        render_fps=ui["render_fps"])
        else:
            torch_threads = max(1, multiprocessing.cpu_count() // jobs)
            failures = run_parallel(env_name, pending, agents, jobs, torch_threads, ui["progress"])

        for agent_name in agents:
            merged = merge_runs(env_name, agent_name)
            if merged:
                logger.info("wrote %s (%d runs)", merged[0].relative_to(ROOT_DIR), merged[1])
        if failures:
            raise SystemExit(f"{len(failures)} runs failed")
        if tensorboard:
            logger.info("Sweep finished. TensorBoard is still serving http://localhost:%d; Ctrl+C to stop.", ui['tensorboard_port'])
            tensorboard.wait()
    except KeyboardInterrupt:
        logger.warning("Interrupted. Finished runs are kept; re-run the same command to resume.")
    finally:
        if tensorboard:
            tensorboard.terminate()


if __name__ == "__main__":
    main()
