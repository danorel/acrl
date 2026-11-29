import argparse
import logging

import environments.mountain_car.environment as mountain_car
import environments.mountain_car.experiments as experiments

from environments.logging_config import configure_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        prog='Curriculum Learning method in MountainCar environment',
        description='Runs an agent via Curriculum Learning',
        epilog='Enjoy and experiment!'
    )
    parser.add_argument('-a', '--agent_name', choices=['dqn', 'q-learning', 'ppo'],
                        default='dqn', help='Choose the agent type: dqn or q-learning')
    parser.add_argument('-c', '--curriculum_name', choices=['baseline', 'one-pass', 'root-p', 'hard', 'linear', 'logarithmic', 'logistic', 'mixture',
                                                            'polynomial', 'anti-curriculum', 'transfer-learning', 'teacher-learning'], default='baseline', help='Select the curriculum method')
    parser.add_argument('-p', '--use_pretrained', action='store_true', help='Flag whether use a pre-trained agent or not')
    parser.add_argument('-r', '--use_render', action='store_true',
                        help='Watch one greedy episode in a game window at the start and every --render_every of training')
    parser.add_argument('--render_every', type=float, default=0.1,
                        help='Fraction of training between watched episodes (default 0.1 = every 10%%)')
    parser.add_argument('--render_fps', type=int, default=60,
                        help='Playback speed of watched episodes (0 = as fast as possible; Up/Down keys change it live)')
    parser.add_argument('-v', '--verbose', action='store_true', help='Log a summary of every evaluation (DEBUG level)')
    parser.add_argument('-s', '--seed', type=int, default=0, help='Random seed for agent and environments')
    parser.add_argument('-e', '--episodes', type=int, help='Override total training episodes (quick runs)')
    parser.add_argument('-i', '--evaluation_interval', type=int, help='Override episodes between evaluations')

    args = parser.parse_args()
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)

    logger.info("Configuring RL agent \'%s\' and CL method \'%s\'", args.agent_name, args.curriculum_name)
    mountain_car.seed_everything(args.seed)
    overrides = {}
    if args.episodes is not None:
        overrides['total_episodes'] = args.episodes
    if args.evaluation_interval is not None:
        overrides['evaluation_interval'] = args.evaluation_interval
    agent = experiments.get_agent(args.agent_name, args.curriculum_name, args.use_pretrained, overrides)
    # Built after overrides: the curriculum schedule depends on total_episodes / evaluation_interval.
    curriculum = experiments.get_curriculum(agent)

    logger.info("Running RL agent \'%s\' via CL method \'%s\'", args.agent_name, args.curriculum_name)
    mountain_car.train_evaluate(
        agent=agent,
        curriculum=curriculum,
        use_render=args.use_render,
        render_every=args.render_every,
        render_fps=args.render_fps,
        seed=args.seed
    )


if __name__ == "__main__":
    main()
