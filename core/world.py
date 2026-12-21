import numpy as np

NOM = (1.0, 1.0, 1.0)
# ratio of actuator strength, damping and sliding friction (density and viscosity on Swimmer)
SPAN = np.array([0.2, 0.3, 0.3])


def sample(rng):
    return 1 + SPAN * rng.uniform(-1, 1, 3)


class SetWorld:
    def __init__(self, env, name):
        self.m = m = env.unwrapped.model
        self.gear = m.actuator_gear[:, 0].copy()
        self.swim = name == "Swimmer"
        self.a, self.b = (
            (m.opt.density, m.opt.viscosity)
            if self.swim
            else (m.dof_damping.copy(), m.geom_friction[:, 0].copy())
        )

    def __call__(self, values):
        gear, a, b = values
        m = self.m
        m.actuator_gear[:, 0] = self.gear * gear
        if self.swim:
            m.opt.density = self.a * a
            m.opt.viscosity = self.b * b
        else:
            m.dof_damping[:] = self.a * a
            m.geom_friction[:, 0] = self.b * b


class Randomize:
    def __init__(self, env, name, seed):
        self.rng = np.random.default_rng(seed)
        self.set = SetWorld(env, name)
        self.reset = env.reset
        env.reset = self.random_reset

    def random_reset(self, **kwargs):
        self.set(sample(self.rng))
        return self.reset(**kwargs)
