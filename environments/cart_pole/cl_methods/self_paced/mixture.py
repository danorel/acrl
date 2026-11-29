import environments.cart_pole.environment as cart_pole

def mixture(min_length=0.25, max_length=0.5, switch=0.5, exponent=2):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        t = min(evaluation / total_evaluations, 1.0)
        # Linear phase covers progress [0, switch], polynomial phase continues from there to 1 (no reset at the switch).
        if t < switch:
            progress = t
        else:
            progress = switch + (1 - switch) * ((t - switch) / (1 - switch)) ** exponent
        new_length = min_length + (max_length - min_length) * progress
        cart_pole.update_env_parameters(env, length=new_length)
    return curriculum
