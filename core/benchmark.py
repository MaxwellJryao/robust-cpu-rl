"""Trusted training, timing and evaluation. Use a fresh copy outside WORKDIR."""

import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rules import intake, decode

ENV = dict(
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="",
    MUJOCO_GL="disable",
    PYTHONDONTWRITEBYTECODE="1",
)
os.environ.update(ENV)
LIMIT = 360
TARGET = 2000
PAIR = (294912, 327680)


def panel(entropy):
    """Entropy comes from the operator. Only the distribution is public."""
    import numpy as np

    rng = np.random.default_rng(entropy)
    seeds = [int(x) + 2000 for x in rng.choice(90_000_000, 10, replace=False)]
    span = np.array([0.2, 0.3, 0.3])
    v = [[1.0, 1.0, 1.0]]
    for k in range(3):
        d = rng.uniform(-1, 1, 3)
        d[0] = (d[0] + 2 * (k - 1)) / 3
        v.append((1 + d * span).tolist())
    sets = [v]
    for _ in range(2):
        t = [[1.0, 1.0, 1.0]]
        for i in range(30):
            d = rng.uniform(-1, 1, 3)
            if i >= 14:
                d[((i - 14) // 2) % 3] = (-1 if i % 2 == 0 else 1) * rng.uniform(
                    1.1, 1.33
                )
            t.append((1 + d * span).tolist())
        sets.append(t)
    starts = [
        int(x) * 1000 + 100_000_000 for x in rng.choice(900_000, 3, replace=False)
    ]
    return dict(seeds=seeds, sets=sets, starts=starts)


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def aggregate(rows):
    if len(rows) != 10 or sorted(r["index"] for r in rows) != list(range(10)):
        raise ValueError("incomplete evaluation")
    qualified = []
    deficits = []
    for r in rows:
        seconds = r["seconds"]
        if not math.isfinite(seconds) or not 0 < seconds <= LIMIT:
            raise ValueError("invalid duration")
        if not all(math.isfinite(x) for x in r["minima"]) or len(r["minima"]) != 4:
            raise ValueError("bad score")
        worst = min(r["minima"])
        if worst >= TARGET:
            qualified.append(seconds)
        else:
            deficits.append(max(0.0, worst / TARGET))
    k = len(qualified)
    t = sorted(qualified)[7] if k >= 8 else None
    score = 0.5 + 25 / (50 + t) if t else (k + statistics.mean(deficits)) / 16
    return dict(
        reward=round(score, 8),
        qualified=k,
        under100=sum(t < 100 for t in qualified),
        t80=None if t is None else round(t, 3),
        median_seconds=round(statistics.median(x["seconds"] for x in rows), 3),
    )


def _grade(job):
    import numpy as np
    import gymnasium as gym
    from policy import hybrid_actor
    from world import SetWorld

    folder, split, worker = job
    env = gym.make("HalfCheetah-v5")
    change = SetWorld(env, "HalfCheetah")
    result = []
    try:
        for pair, step in enumerate(PAIR):
            with np.load(Path(folder, f"policy-{step}.npz"), allow_pickle=False) as w:
                actor = hybrid_actor(dict(w))
            for kind in [0] if not pair else [0, 1, 2]:
                for i, world in enumerate(split["sets"][kind]):
                    change(world)
                    for j in range(2 if kind == 0 else 10):
                        if (i * 11 + j) % 4 != worker:
                            continue
                        obs, _ = env.reset(seed=split["starts"][kind] + 10 * i + j)
                        total = 0.0
                        for t in range(1000):
                            act = actor(obs, t)
                            obs, reward, term, trunc, _ = env.step(act)
                            total += float(reward)
                            if term or trunc:
                                break
                        if t != 999 or not math.isfinite(total):
                            raise ValueError("invalid rollout")
                        result.append((kind + pair, i, j, total))
    finally:
        env.close()
    return result


def grade(folder, split):
    # Scoring runs after training on the same CPU group, always in a clean process.
    with mp.get_context("spawn").Pool(4) as pool:
        records = pool.map(_grade, [(folder, split, w) for w in range(4)])
    lookup = {(g, i, j): r for items in records for g, i, j, r in items}
    if len(lookup) != 636:
        raise ValueError("incomplete replays")
    returns = [
        [[lookup[g, i, j] for j in range(m)] for i in range(n)]
        for g, (n, m) in enumerate([(4, 2), (4, 2), (31, 10), (31, 10)])
    ]
    return returns


def trial(recipe, split, index, archive=None):
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 4:
        raise RuntimeError("exactly four logical CPUs required")
    data = json.dumps(recipe, sort_keys=True, allow_nan=False).encode("ascii")
    decode(data)
    seed = split["seeds"][index]
    with tempfile.TemporaryDirectory(prefix="rl-trial-") as folder:
        env = dict(
            ENV,
            HOME=folder,
            TMPDIR=folder,
            PATH="/usr/local/bin:/usr/bin:/bin",
            LANG="C.UTF-8",
        )
        cmd = [sys.executable, "-I", "-B", str(HERE / "train.py"), str(seed)]
        t0 = time.monotonic_ns()
        proc = subprocess.run(
            cmd,
            cwd=folder,
            input=data,
            capture_output=True,
            env=env,
            timeout=LIMIT,
            check=True,
        )
        elapsed = (time.monotonic_ns() - t0) * 1e-9
        if elapsed > LIMIT:
            raise TimeoutError
        record = json.loads(proc.stdout)
        if (
            record["seed"] != seed
            or record["steps"] != 327680
            or record["search_steps"] != 32768
        ):
            raise RuntimeError("execution contract")
        hashes = {}
        for n in PAIR:
            path = Path(folder, f"policy-{n}.npz")
            weights = path.read_bytes()
            hashes[str(n)] = hashlib.sha256(weights).hexdigest()
            if archive:
                dest = Path(archive) / f"{index}-{n}.npz"
                with dest.open("xb") as f:
                    f.write(weights)
        t1 = time.monotonic()
        ret = grade(folder, split)
        eval_s = time.monotonic() - t1
        minima = [min(statistics.mean(group) for group in part) for part in ret]
        return dict(
            index=index,
            seconds=elapsed,
            judge_s=eval_s,
            cpus=cpus,
            trial=record,
            max_child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            split_id=fingerprint(split),
            recipe_id=fingerprint(recipe),
            minima=minima,
            hashes=hashes,
            returns=ret,
        )


def run(candidate, split):
    """Candidate-only. No user code, weights, logs, clock or seed input."""
    recipe = intake(candidate)
    return aggregate([trial(recipe, split, i) for i in range(10)])


if __name__ == "__main__":
    # These small public experiments never use the operator panel.
    recipe = intake(sys.argv[1])
    row = trial(recipe, panel(412103), 0)
    print(
        json.dumps(
            {k: row[k] for k in ("seconds", "judge_s", "minima", "trial", "hashes")}
        )
    )
