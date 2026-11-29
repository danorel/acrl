import environments.mountain_car.cl_methods.pre_defined as pre_defined 
import environments.mountain_car.cl_methods.self_paced as self_paced
import environments.mountain_car.cl_methods.anti_curriculum as anti_curriculum
import environments.mountain_car.cl_methods.teacher_learning as teacher_learning
import environments.mountain_car.cl_methods.transfer_learning as transfer_learning
 
from environments.mountain_car.rl_methods import Agent
from environments.mountain_car.rl_methods.q_learning import QLearningAgent
from environments.mountain_car.rl_methods.dqn import DQNAgent
from environments.mountain_car.rl_methods.ppo import PPOAgent

def get_agent(agent_name, curriculum_name, pretrained: bool = False, hyperparameters: dict = None):
    """Factory function to create agent based on the agent_name."""
    agents = {
        'dqn': DQNAgent,
        'ppo': PPOAgent,
        'q-learning': QLearningAgent
    }
    return agents[agent_name](curriculum_name, pretrained, hyperparameters)

def get_curriculum(agent: Agent, easy_gravity=0.00025, target_gravity=0.0025):
    """Curricula start at the easy setting and end at the target task that agents are evaluated on (env default)."""
    """Factory function to fetch the appropriate curriculum."""
    total_evaluations = agent.hyperparameters['total_episodes'] // agent.hyperparameters['evaluation_interval']
    curricula = {
        'baseline': None,
        'teacher-learning': teacher_learning.teacher_student_curriculum(easy_gravity, target_gravity, min_reward=-1000, max_reward=-110),
        'transfer-learning': transfer_learning.transfer_learning_curriculum(easy_gravity, target_gravity, source_evaluations=total_evaluations // 2, target_evaluations=total_evaluations),
        'root-p': pre_defined.root_p(easy_gravity, target_gravity, exponent=2),
        'one-pass': pre_defined.one_pass(easy_gravity, target_gravity, total_evaluations),
        'hard': self_paced.hard(easy_gravity, target_gravity, milestones=[0.25, 0.5, 0.75]),
        'linear': self_paced.linear(easy_gravity, target_gravity),
        'logarithmic': self_paced.logarithmic(easy_gravity, target_gravity),
        'logistic': self_paced.logistic(easy_gravity, target_gravity),
        'mixture': self_paced.mixture(easy_gravity, target_gravity, switch=0.5),
        'polynomial': self_paced.polynomial(easy_gravity, target_gravity),
        'anti-curriculum': anti_curriculum.anti_curriculum_learning(easy_gravity, target_gravity, total_evaluations)
    }
    return curricula.get(agent.metadata['curriculum_name'], None)