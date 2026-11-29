import numpy as np

import environments.cart_pole.environment as cart_pole

def logarithmic(min_length=0.25, max_length=0.5):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        # Evaluations run 0..total_evaluations, so normalize by log(T + 1) to land exactly on 1 at the end.
        progress = min(np.log(evaluation + 1) / np.log(total_evaluations + 1), 1.0)
        new_length = min_length + (max_length - min_length) * progress
        cart_pole.update_env_parameters(env, length=new_length)
    return curriculum
