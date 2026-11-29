import numpy as np
import environments.cart_pole.environment as cart_pole

def logistic(min_length=0.5, max_length=0.5, growth_rate=10):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def curriculum(env, evaluation, total_evaluations, **metrics):
        x = growth_rate * (min(evaluation / total_evaluations, 1.0) - 0.5)
        # Rescale so the S-curve starts exactly at 0 and ends exactly at 1.
        low, high = sigmoid(-growth_rate / 2), sigmoid(growth_rate / 2)
        progress = (sigmoid(x) - low) / (high - low)
        new_length = min_length + (max_length - min_length) * progress
        cart_pole.update_env_parameters(env, length=new_length)
    return curriculum
