import environments.atari_games.boxing.cl_methods.pre_defined as pre_defined 
import environments.atari_games.boxing.cl_methods.self_paced as self_paced
import environments.atari_games.boxing.cl_methods.anti_curriculum as anti_curriculum
import environments.atari_games.boxing.cl_methods.teacher_learning as teacher_learning
import environments.atari_games.boxing.cl_methods.transfer_learning as transfer_learning
 
from environments.atari_games.boxing.rl_methods import Agent
from environments.atari_games.boxing.rl_methods.dqn import DQNAgent
from environments.atari_games.boxing.rl_methods.ppo import PPOAgent

AGENTS = {
    'dqn': DQNAgent,
    'ppo': PPOAgent,
}

def get_agent(agent_name, curriculum_name, pretrained: bool = False, hyperparameters: dict = None):
    """Factory function to create agent based on the agent_name."""
    return AGENTS[agent_name](curriculum_name, pretrained, hyperparameters)

def get_curriculum(agent: Agent, easy_frame_skip=1, target_frame_skip=4):
    """Build the agent's curriculum. Curricula start at the easy setting and end at the target task agents are evaluated on (env default)."""
    total_evaluations = agent.hyperparameters['total_episodes'] // agent.hyperparameters['evaluation_interval']
    curricula = {
        'baseline': lambda: None,
        'teacher-learning': lambda: teacher_learning.teacher_student_curriculum(easy_frame_skip, target_frame_skip, min_reward=-100, max_reward=100),
        'transfer-learning': lambda: transfer_learning.transfer_learning_curriculum(easy_frame_skip, target_frame_skip, source_frame_skip=1, target_frame_skip=target_frame_skip, source_evaluations=total_evaluations // 2, target_evaluations=total_evaluations),
        'root-p': lambda: pre_defined.root_p(easy_frame_skip, target_frame_skip, exponent=2),
        'one-pass': lambda: pre_defined.one_pass(easy_frame_skip, target_frame_skip, total_evaluations),
        'hard': lambda: self_paced.hard(easy_frame_skip, target_frame_skip, milestones=[0.25, 0.5, 0.75]),
        'linear': lambda: self_paced.linear(easy_frame_skip, target_frame_skip),
        'logarithmic': lambda: self_paced.logarithmic(easy_frame_skip, target_frame_skip),
        'logistic': lambda: self_paced.logistic(easy_frame_skip, target_frame_skip),
        'mixture': lambda: self_paced.mixture(easy_frame_skip, target_frame_skip, switch=0.5),
        'polynomial': lambda: self_paced.polynomial(easy_frame_skip, target_frame_skip),
        'anti-curriculum': lambda: anti_curriculum.anti_curriculum_learning(easy_frame_skip, target_frame_skip, total_evaluations)
    }
    # Lazy: build only the requested curriculum; an unknown name fails instead of silently running baseline.
    return curricula[agent.metadata['curriculum_name']]()