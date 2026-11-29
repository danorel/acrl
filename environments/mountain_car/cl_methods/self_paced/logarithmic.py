import numpy as np

import environments.mountain_car.environment as mountain_car

def logarithmic(min_gravity=0.00025, max_gravity=0.0025):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        # Evaluations run 0..total_evaluations, so normalize by log(T + 1) to land exactly on 1 at the end.
        progress = min(np.log(evaluation + 1) / np.log(total_evaluations + 1), 1.0)
        new_gravity = min_gravity + (max_gravity - min_gravity) * progress
        mountain_car.update_env_parameters(env, gravity=new_gravity)
    return curriculum
