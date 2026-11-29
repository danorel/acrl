import numpy as np

import environments.atari_games.boxing.environment as boxing

def logarithmic(min_frame_skip=1, max_frame_skip=10):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        # Evaluations run 0..total_evaluations, so normalize by log(T + 1) to land exactly on 1 at the end.
        progress = min(np.log(evaluation + 1) / np.log(total_evaluations + 1), 1.0)
        new_frame_skip = min(max(int(min_frame_skip + (max_frame_skip - min_frame_skip) * progress), min_frame_skip), max_frame_skip)
        boxing.update_env_parameters(env, frame_skip=new_frame_skip)
    return curriculum
