import environments.mountain_car.environment as mountain_car

def mixture(min_gravity=0.00025, max_gravity=0.0025, switch=0.5, exponent=2):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        t = min(evaluation / total_evaluations, 1.0)
        # Linear phase covers progress [0, switch], polynomial phase continues from there to 1 (no reset at the switch).
        if t < switch:
            progress = t
        else:
            progress = switch + (1 - switch) * ((t - switch) / (1 - switch)) ** exponent
        new_gravity = min_gravity + (max_gravity - min_gravity) * progress
        mountain_car.update_env_parameters(env, gravity=new_gravity)
    return curriculum
