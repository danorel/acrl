import environments.mountain_car.environment as mountain_car

def root_p(min_gravity=0.00025, max_gravity=0.0025, exponent=2):
    def curriculum(env, evaluation, total_evaluations, **metrics):
        progress = min(evaluation / total_evaluations, 1.0) ** (1 / exponent)
        new_gravity = min_gravity + (max_gravity - min_gravity) * progress
        mountain_car.update_env_parameters(env, gravity=new_gravity)
    return curriculum
