import numpy as np

import environments.atari_games.boxing.environment as boxing

def logistic(min_frame_skip=1, max_frame_skip=10, growth_rate=10):
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def curriculum(env, evaluation, total_evaluations, **metrics):
        x = growth_rate * (min(evaluation / total_evaluations, 1.0) - 0.5)
        # Rescale so the S-curve starts exactly at 0 and ends exactly at 1.
        low, high = sigmoid(-growth_rate / 2), sigmoid(growth_rate / 2)
        progress = (sigmoid(x) - low) / (high - low)
        # round(..., 9) guards int() against float error like 9.999999999 -> 9 at progress == 1.
        new_frame_skip = min(max(int(round(min_frame_skip + (max_frame_skip - min_frame_skip) * progress, 9)), min_frame_skip), max_frame_skip)
        boxing.update_env_parameters(env, frame_skip=new_frame_skip)
    return curriculum
