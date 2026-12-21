"""From-scratch HalfCheetah periodic torque search with fixed PD feedback.

Only training transitions, including the finalist tournament, enter search.
Action inference needs the public observation and the episode step only.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from simulator import Sim
from world import NOM


KP, KD = 0.8, 0.04
# 4 control steps per cycle (5 Hz). Include t=1000 for TD bootstrap.
_PHASE = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])[
    np.arange(1001) % 4
]


def base(teacher, obs, t):
    """Evaluate a batch of actions using the exact training arithmetic."""
    kp, kd = teacher["gains"]
    target = teacher["ctrl"][np.asarray(t, dtype=int)] / kp
    return np.clip(kp * (target - obs[:, 2:8]) - kd * obs[:, 11:17], -1.0, 1.0)


def _torque(x, cap):
    a, b, bias = np.split(x, 3, axis=1)
    phase = _PHASE[:cap]
    return np.ascontiguousarray(
        0.6 * (a[:, None] * phase[:, :1] + b[:, None] * phase[:, 1:])
        + 0.22 * bias[:, None]
    )


def _run(sim, target, domain, seed, cap):
    sim.set(domain)
    sim.e.reset(seed=seed)
    u = sim.e.unwrapped
    count = sim.control(
        u.model._address,
        u.data._address,
        sim.task,
        u.frame_skip,
        cap,
        target,
        KP,
        KD,
        sim.actions,
        sim.r,
    )
    assert count == cap
    return sim.r[:count].mean()


def search(seed, budget=32768):
    """Optimize sin/cos coefficients and offsets from a fresh random population.

    At 32,768 steps: 25 rounds of 8 x 3 x 48 transitions, then score four
    finalists on five longer training episodes each (3,968 transitions).
    """
    if budget < 4096:
        raise ValueError("teacher budget must be at least 4096 transitions")
    rounds = max(1, (budget - 3968) // (8 * 3 * 48))
    rng = np.random.default_rng(seed)
    sims = [Sim("HalfCheetah") for _ in range(4)]
    steps = 0
    elites = None

    def score(x, domains, horizons):
        nonlocal steps
        targets = _torque(x, max(horizons)) / KP
        returns = np.empty((len(domains), len(x)))
        for row, domain, cap in zip(returns, domains, horizons):
            # Common random numbers for all candidates, resampled per domain.
            initial = int(rng.integers(0, 2**31))
            for i in range(0, len(x), 4):
                jobs = [
                    pool.submit(_run, sim, target, domain, initial, cap)
                    for sim, target in zip(sims, targets[i : i + 4])
                ]
                row[i : i + 4] = [job.result() for job in jobs]
                steps += cap * len(jobs)
        return 0.6 * returns.min(axis=0) + 0.4 * returns.mean(axis=0)

    try:
        with ThreadPoolExecutor(4) as pool:
            for i in range(rounds):
                # Stratify the training box. Include low gear / high damping
                # on every round, and keep an explicit nominal reference.
                domains = [
                    (0.8, rng.uniform(0.97, 1.3), rng.uniform(0.7, 1.1)),
                    NOM,
                    (
                        rng.uniform(1.08, 1.2),
                        rng.uniform(0.7, 1.0),
                        rng.uniform(0.85, 1.3),
                    ),
                ]
                if i == 0:
                    population = rng.standard_normal((8, 18))
                else:
                    # Re-evaluate two champions and perturb all four elites.
                    sigma = max(0.08, 0.7 * 0.88**i)
                    widths = np.array([0.6, 1.0, 1.8, 1.0, 1.4, 2.4])[:, None]
                    children = elites[
                        [0, 0, 0, 1, 2, 3]
                    ] + sigma * widths * rng.standard_normal((6, 18))
                    population = np.vstack([elites[:2], children])
                values = score(population, domains, [48] * 3)
                elites = population[np.argsort(-values, kind="stable")[:4]]

            # Separate training-only tournament with fresh starts. Split the
            # remaining budget equally across candidates, varying horizons
            # by at most one transition between the five training conditions.
            domains = [
                (0.8, 1.25, 0.72),
                (0.8, 1.1, 1.15),
                NOM,
                (1.2, 0.82, 0.8),
                (1.15, 1.1, 1.2),
            ]
            cap, extra = divmod((budget - steps) // 4, len(domains))
            horizons = [cap + int(i < extra) for i in range(len(domains))]
            values = score(elites, domains, horizons)
            winner = elites[np.argmax(values)]
    finally:
        for sim in sims:
            sim.e.close()
    assert 0 <= budget - steps < 4
    return {
        "ctrl": _torque(winner[None], 1001)[0],
        "phase": _PHASE.copy(),
        "gains": np.array([KP, KD]),
    }, steps
