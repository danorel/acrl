import environments.cart_pole.cl_methods.pre_defined as pre_defined 
import environments.cart_pole.cl_methods.self_paced as self_paced
import environments.cart_pole.cl_methods.anti_curriculum as anti_curriculum
import environments.cart_pole.cl_methods.teacher_learning as teacher_learning
import environments.cart_pole.cl_methods.transfer_learning as transfer_learning
 
from environments.cart_pole.rl_methods import Agent
from environments.cart_pole.rl_methods.q_learning import QLearningAgent
from environments.cart_pole.rl_methods.dqn import DQNAgent

AGENTS = {
    'dqn': DQNAgent,
    'q-learning': QLearningAgent
}

def get_agent(agent_name, curriculum_name, pretrained: bool = False, hyperparameters: dict = None):
    """Factory function to create agent based on the agent_name."""
    return AGENTS[agent_name](curriculum_name, pretrained, hyperparameters)

def get_curriculum(agent: Agent, easy_length=1.0, target_length=0.5):
    """Build the agent's curriculum. Curricula start at the easy setting and end at the target task agents are evaluated on (env default)."""
    total_evaluations = agent.hyperparameters['total_episodes'] // agent.hyperparameters['evaluation_interval']
    curricula = {
        'baseline': lambda: None,
        'teacher-learning': lambda: teacher_learning.teacher_student_curriculum(easy_length, target_length, min_reward=0.0, max_reward=500.0),
        'transfer-learning': lambda: transfer_learning.transfer_learning_curriculum(easy_length, target_length, source_evaluations=total_evaluations // 2, target_evaluations=total_evaluations),
        'root-p': lambda: pre_defined.root_p(easy_length, target_length, exponent=2),
        'one-pass': lambda: pre_defined.one_pass(easy_length, target_length, total_evaluations),
        'hard': lambda: self_paced.hard(easy_length, target_length, milestones=[0.25, 0.5, 0.75]),
        'linear': lambda: self_paced.linear(easy_length, target_length),
        'logarithmic': lambda: self_paced.logarithmic(easy_length, target_length),
        'logistic': lambda: self_paced.logistic(easy_length, target_length),
        'mixture': lambda: self_paced.mixture(easy_length, target_length, switch=0.5),
        'polynomial': lambda: self_paced.polynomial(easy_length, target_length),
        'anti-curriculum': lambda: anti_curriculum.anti_curriculum_learning(easy_length, target_length, total_evaluations)
    }
    # Lazy: build only the requested curriculum; an unknown name fails instead of silently running baseline.
    return curricula[agent.metadata['curriculum_name']]()