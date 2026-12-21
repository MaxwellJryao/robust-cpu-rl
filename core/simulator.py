"""HalfCheetah-v5. Only training uses the native batched integration path."""

import ctypes as c
from pathlib import Path
import numpy as np
import gymnasium as gym
from world import SetWorld


def make(name="HalfCheetah"):
    assert name == "HalfCheetah"
    return gym.make(name + "-v5")


lib = c.CDLL(str(Path(__file__).resolve().parents[1] / "build" / "sim.so"))


class Sim:
    def __init__(self, name):
        self.e = make(name)
        self.set = SetWorld(self.e, name)
        self.task = 0
        self.actions = np.empty((1000, 6))
        self.r = np.empty(1000)
        arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        self.control = lib.control
        self.control.argtypes = [
            c.c_void_p,
            c.c_void_p,
            c.c_int,
            c.c_int,
            c.c_int,
            arr,
            c.c_double,
            c.c_double,
            arr,
            arr,
        ]
        self.control.restype = c.c_int


class Vector:
    def __init__(self, name, n):
        self.envs = [make(name) for _ in range(n)]
        self.num_envs = n
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.reset_infos = [{} for _ in self.envs]
        self.seeds = [None] * n

    def close(self):
        for e in self.envs:
            e.close()

    def seed(self, seed):
        self.seeds = [seed + i for i in range(self.num_envs)]

    def reset(self):
        return np.stack([e.reset(seed=s)[0] for e, s in zip(self.envs, self.seeds)])

    def step(self, actions):
        self.actions = actions
        return self.step_wait()


class NativeVec(Vector):
    """Drop-in training interface. Only termination metadata is required by PPO."""

    def __init__(self, name, n):
        super().__init__(name, n)
        raw = [e.unwrapped for e in self.envs]
        self.modelptr = (c.c_void_p * n)(*[e.model._address for e in raw])
        self.dataptr = (c.c_void_p * n)(*[e.data._address for e in raw])
        self.task = ["HalfCheetah", "Hopper", "Swimmer"].index(name)
        self.skip = raw[0].frame_skip
        self.count = np.zeros(n, dtype="int32")
        self.batch = lib.batch
        self.batch.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_int] + [
            np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")
            for t in ("float32", "float64", "float32", "int32")
        ]
        self.batch.restype = None

    def reset(self):
        self.count.fill(0)
        return super().reset()

    def step_wait(self):
        assert self.actions.shape == (self.num_envs, *self.action_space.shape)
        obs = np.empty((self.num_envs, *self.observation_space.shape))
        rew = np.empty(self.num_envs, dtype="float32")
        self.batch(
            self.modelptr,
            self.dataptr,
            self.num_envs,
            self.task,
            self.skip,
            self.actions,
            obs,
            rew,
            self.count,
        )
        dones = (self.count < 0) | (self.count == 1000)
        infos = [{"TimeLimit.truncated": False} for _ in self.envs]
        for i in np.flatnonzero(dones):
            infos[i] = {
                "TimeLimit.truncated": bool(self.count[i] == 1000),
                "terminal_observation": obs[i].copy(),
            }
            obs[i], self.reset_infos[i] = self.envs[i].reset()
            self.count[i] = 0
        return obs, rew, dones, infos
