import numpy as np

import environments.mountain_car.environment as mountain_car

def logistic(min_gravity=0.00025, max_gravity=0.0025, growth_rate=10):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def curriculum(env, evaluation, total_evaluations, **metrics):
        x = growth_rate * (min(evaluation / total_evaluations, 1.0) - 0.5)
        # Rescale so the S-curve starts exactly at 0 and ends exactly at 1.
        low, high = sigmoid(-growth_rate / 2), sigmoid(growth_rate / 2)
        progress = (sigmoid(x) - low) / (high - low)
        new_gravity = min_gravity + (max_gravity - min_gravity) * progress
        mountain_car.update_env_parameters(env, gravity=new_gravity)
    return curriculum
