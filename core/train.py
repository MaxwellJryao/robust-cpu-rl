"""Off-policy residual policy optimization on CPU. The critic receives the applied action."""

import sys, time, copy, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collections import deque
from simulator import NativeVec
from rules import decode, evaluate, setting
from world import Randomize, sample
from per import PER
from policy import hybrid_actor, batch_features
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class Edge(Randomize):
    """Chosen subsets of sixteen training environments emphasize the endpoints of the gear axis."""

    def __init__(self, env, name, seed, index, settings):
        self.controls = settings
        self.index = (index + seed // 100) % 16
        super().__init__(env, name, seed)

    def random_reset(self, **kwargs):
        params = sample(self.rng)
        lo, hi, bias = self.controls
        if self.index < lo:
            params[0] = 0.8
            params[1] = (1 - bias) * params[1] + bias * 1.3
        elif self.index < lo + hi:
            params[0] = 1.2
            params[1] = (1 - bias) * params[1] + bias * 0.7
        self.index = (self.index + 5) % 16  # Rotate across exploration noise levels.
        self.set(params)
        return self.reset(**kwargs)


def net(inp, out, width):
    return nn.Sequential(
        nn.Linear(inp, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, out),
    )


def export(actor):
    return {
        key + str(i): getattr(actor[2 * i], param).detach().numpy()
        for i in range(3)
        for key, param in [("w", "weight"), ("b", "bias")]
    }


def train(p, seed):
    name = "HalfCheetah"
    limit, stride, num, warm = 327680, 32768, 16, 4096
    batch, horizon, gamma, tau = p["batch"], p["horizon"], 0.99, p["tau"]
    prioritized = p["replay"] == "priority"
    priorities = PER(limit, p["mixture"]) if prioritized else None
    schedule = []
    credit = 0
    history = dict(round=0, progress=0.0, low=0.0, median=0.0, spread=0.0, change=0.0)

    def control(key):
        return setting(p, key, history)

    def settings():
        return [control(k) for k in ("lo_slots", "hi_slots", "bias")]

    controls = settings()
    rate = control("updates")
    exploration = control("noise")
    returns = np.zeros(num)
    steps = updates = 0
    t0 = time.perf_counter()
    from teacher import search

    teacher, steps = search(seed, stride)
    assert steps == stride
    teacher = {k: np.asarray(teacher[k]) for k in ("ctrl", "phase", "gains")}
    assert teacher["ctrl"].shape == (1001, 6) and teacher["phase"].shape == (1001, 2)
    search_time = time.perf_counter() - t0
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = NativeVec(name, num)
    for i, e in enumerate(env.envs):
        Edge(e, name, seed * 100 + i, i, controls)
    env.seed(seed)
    obs = env.reset()
    pi = net(19, 6, p["width"])
    with torch.no_grad():
        pi[4].weight.mul_(0.1)
        pi[4].bias.zero_()
    q1 = net(25, 1, p["width"])
    q2 = net(25, 1, p["width"])
    actor = copy.deepcopy(pi).requires_grad_(False)
    c1 = copy.deepcopy(q1).requires_grad_(False)
    c2 = copy.deepcopy(q2).requires_grad_(False)
    live = list(pi.parameters()) + list(q1.parameters()) + list(q2.parameters())
    targets = list(actor.parameters()) + list(c1.parameters()) + list(c2.parameters())
    criticparams = list(q1.parameters()) + list(q2.parameters())
    opi = torch.optim.Adam(
        pi.parameters(),
        lr=p["policy_lr"],
        fused=(p["adam"] == "fused"),
        foreach=(p["adam"] != "fused"),
    )
    oq = torch.optim.Adam(
        criticparams,
        lr=p["q_lr"],
        fused=(p["adam"] == "fused"),
        foreach=(p["adam"] != "fused"),
    )
    # Replay layout: state, physical action, n-step reward, next state, two skips.
    replay = np.empty((limit, 57), dtype="float32")
    buf = 0
    pending = deque()
    episode_step = 0
    x, b = batch_features(teacher, obs, episode_step + env.count)
    rollout = update_s = 0.0
    start = time.perf_counter()
    setup = start - t0 - search_time
    with torch.no_grad():
        noise_sigma = torch.linspace(0.10, 0.24, num).reshape(-1, 1)
    discounts = np.array([gamma**i for i in range(horizon)], dtype=np.float32)

    def transition(state, skip, act, reward, nx, nb):
        nonlocal buf
        pending.append((state, skip, act, reward))
        if len(pending) < horizon:
            return
        y, offset, u, _ = pending[0]
        ret = sum(d * v[3] for d, v in zip(discounts, pending))
        replay[buf : buf + num] = np.concatenate(
            (y, u, ret[:, None] * 0.1, nx, offset, nb), axis=1
        )
        buf += num
        pending.popleft()

    def learn():
        nonlocal updates
        if prioritized:
            # Increasing importance correction. Correct both critic and policy losses.
            idx, weight = priorities.sample(
                buf,
                batch,
                rng,
                beta=p["beta0"]
                + (1 - p["beta0"]) * (steps - stride) / (limit - stride),
            )
            iw = torch.from_numpy(weight)
        else:
            idx = rng.integers(buf, size=batch)
        arr = torch.from_numpy(replay[idx])
        s, u, R, s2, add, add2 = arr.split((19, 6, 1, 19, 6, 6), dim=1)
        with torch.no_grad():
            eps = (torch.randn_like(u) * 0.18).clamp_(-0.45, 0.45)
            a = (torch.tanh(actor(s2) + add2) + eps).clamp_(-1, 1)
            xt = torch.cat((s2, a), dim=1)
            target = R + (gamma**horizon) * torch.minimum(c1(xt), c2(xt))
        pair = arr[:, :25]
        err1, err2 = q1(pair) - target, q2(pair) - target
        losses = err1.square() + err2.square()
        if p["loss"] == "huber":
            huber = nn.functional.smooth_l1_loss
            losses = huber(err1, torch.zeros_like(err1), reduction="none") + huber(
                err2, torch.zeros_like(err2), reduction="none"
            )
        if prioritized:
            td = (err1.detach().abs() + err2.detach().abs()) * 0.5
            if p["priority"] == "td":
                values = td.numpy().ravel()
            else:
                context = dict(
                    history,
                    td=td.numpy().ravel(),
                    disagree=(err1.detach() - err2.detach()).abs().numpy().ravel(),
                    gain=R.numpy().ravel(),
                    speed=s[:, 8].numpy(),
                    age=(buf - 1 - idx) / buf,
                )
                values = np.broadcast_to(
                    np.clip(evaluate(p["priority"], context), 0, 16), idx.shape
                )
            priorities.update(idx, values)
            loss = (iw * losses).mean()
        else:
            loss = losses.mean()
        oq.zero_grad(set_to_none=True)
        loss.backward()
        oq.step()
        updates += 1
        if updates % p["delay"] == 0:
            q1.requires_grad_(False)
            U = torch.tanh(pi(s) + add)
            qs = q1(torch.cat((s, U), dim=1))
            obj = -(qs * iw).mean() if prioritized else -qs.mean()
            opi.zero_grad(set_to_none=True)
            obj.backward()
            opi.step()
            q1.requires_grad_(True)
            with torch.no_grad():
                torch._foreach_lerp_(targets, live, tau)

    while steps < limit:
        tic = time.perf_counter()
        with torch.no_grad():
            eps = torch.randn(num, 6)
            u = torch.tanh(pi(torch.from_numpy(x)) + torch.from_numpy(b))
            if buf < warm:
                action = (u + eps * 0.32).clamp_(-1, 1).numpy()
            else:
                action = (u + eps * noise_sigma * exploration).clamp_(-1, 1).numpy()
        obs2, reward, dones, info = env.step(action)
        returns += reward
        episode_step += 1
        if dones.any():
            assert (
                dones.all()
                and episode_step == 1000
                and all(row["TimeLimit.truncated"] for row in info)
            )
            terminal = np.stack([row["terminal_observation"] for row in info])
            terminal_x, terminal_b = batch_features(
                teacher, terminal, np.full(num, 1000)
            )
            transition(x, b, action, reward, terminal_x, terminal_b)
            low = float(np.sort(returns)[:4].mean())
            schedule.append([steps + num, round(low, 3), rate])
            normalized = low / 1000
            history.update(
                round=len(schedule),
                progress=(steps + num - stride) / (limit - stride),
                low=normalized,
                change=normalized - history["low"],
                median=float(np.median(returns)) / 1000,
                spread=float(np.std(returns)) / 1000,
            )
            controls[:] = settings()
            rate = control("updates")
            exploration = control("noise")
            returns.fill(0.0)
            pending.clear()  # discard incomplete n-step tails and never cross episode resets
            episode_step = 0
            nx, nb = batch_features(teacher, obs2, env.count)
        else:
            nx, nb = batch_features(teacher, obs2, env.count)
            transition(x, b, action, reward, nx, nb)
        x, b, obs = nx, nb, obs2
        steps += num
        end = time.perf_counter()
        rollout += end - tic
        if buf >= warm:
            credit += rate
            if credit >= 6:
                learn()
                credit -= 6
        update_s += time.perf_counter() - end
        if steps % stride == 0:
            w = dict(teacher, **export(actor))
            with torch.no_grad():
                a = torch.tanh(actor(torch.from_numpy(x)) + torch.from_numpy(b)).numpy()
            act = hybrid_actor(w)
            err = np.abs(a - np.stack([act(v, episode_step) for v in obs])).max()
            assert err < 1e-4 and np.isfinite(a).all(), err
            if steps >= limit - stride:
                np.savez(f"policy-{steps}.npz", **w)
    env.close()

    print(
        json.dumps(
            dict(
                seed=seed,
                steps=steps,
                search_steps=stride,
                updates=updates,
                setup_s=setup,
                learn_s=update_s,
                rollout_s=rollout,
                search_s=search_time,
                buffer=buf,
                schedule=schedule,
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    train(decode(sys.stdin.buffer.read(8193)), int(sys.argv[1]))
