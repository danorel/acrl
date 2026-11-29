import math

import environments.atari_games.boxing.environment as boxing

def teacher_student_curriculum(min_frame_skip=1, max_frame_skip=10, min_reward = -100, max_reward = 100):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        current_frame_skip = env.unwrapped._frameskip

        mean_reward = metrics.get('mean_reward', 0.0)

        reward_ratio = (mean_reward - min_reward) / (max_reward - min_reward)
        target_frame_skip = int(round(min_frame_skip + reward_ratio * (max_frame_skip - min_frame_skip)))

        # Frameskip is an integer: a fractional step truncated by int() never moved it upwards,
        # so move by at least one frame towards the target.
        max_step = max(1, math.ceil((max_frame_skip - min_frame_skip) / total_evaluations))
        delta = max(-max_step, min(max_step, target_frame_skip - current_frame_skip))
        new_frame_skip = min(max(current_frame_skip + delta, min_frame_skip), max_frame_skip)

        boxing.update_env_parameters(env, frame_skip=new_frame_skip)

    return curriculum
