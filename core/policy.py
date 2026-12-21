"""Policy contract shared by exported actors and the independent judge."""

import numpy as np

# Static feature scales for height, pitch, six joint angles, root and joint velocities.
INV = np.array([6, 2] + [2] * 6 + [0.25, 0.6, 0.35] + [0.12] * 6, dtype=np.float32)


def batch_features(w, x, t):
    kp, kd = w["gains"]
    cmd = np.clip(w["ctrl"][t] - kp * x[:, 2:8] - kd * x[:, 11:17], -1.0, 1.0)
    inp = np.concatenate(
        (np.clip(x.astype("float32") * INV, -6, 6), w["phase"][t]), axis=1
    ).astype("float32")
    skip = np.arctanh(0.88 * cmd).astype("float32")
    return inp, skip


def hybrid_actor(w):
    ctrl, phase = w["ctrl"], w["phase"].astype("float32")
    kp, kd = w["gains"]
    if "w0" not in w:
        return lambda obs, t: np.clip(ctrl[t] - kp * obs[2:8] - kd * obs[11:17], -1, 1)
    W1, b1, W2, b2, W3, b3 = [w[k] for k in ("w0", "b0", "w1", "b1", "w2", "b2")]

    def step(obs, t):
        base = np.clip(ctrl[t] - kp * obs[2:8] - kd * obs[11:17], -1.0, 1.0)
        off = np.arctanh(0.88 * base).astype("float32")
        f = np.concatenate((np.clip(obs.astype("float32") * INV, -6, 6), phase[t]))
        h = np.maximum(0, W1 @ f + b1)
        h = np.maximum(0, W2 @ h + b2)
        return np.tanh(W3 @ h + b3 + off)

    return step
