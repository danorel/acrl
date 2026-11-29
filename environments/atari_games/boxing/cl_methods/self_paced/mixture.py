import environments.atari_games.boxing.environment as boxing

def mixture(min_frame_skip=1, max_frame_skip=10, switch=0.5, exponent=2):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        t = min(evaluation / total_evaluations, 1.0)
        # Linear phase covers progress [0, switch], polynomial phase continues from there to 1 (no reset at the switch).
        if t < switch:
            progress = t
        else:
            progress = switch + (1 - switch) * ((t - switch) / (1 - switch)) ** exponent
        new_frame_skip = min(max(int(min_frame_skip + (max_frame_skip - min_frame_skip) * progress), min_frame_skip), max_frame_skip)
        boxing.update_env_parameters(env, frame_skip=new_frame_skip)
    return curriculum
