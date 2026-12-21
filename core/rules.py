"""A bounded, data-only policy language. Nothing supplied by Work is imported."""

import json, stat, os

MAX_BYTES = 8192
NODE_BUDGET = 96
OPS = {
    "add": 2,
    "sub": 2,
    "mul": 2,
    "min": 2,
    "max": 2,
    "abs": 1,
    "relu": 1,
    "if_lt": 4,
}
HISTORY = {"round", "progress", "low", "median", "spread", "change"}
FEATURES = {"td", "disagree", "gain", "speed", "age"}
OUTPUTS = {
    "updates": (1, 6),
    "lo_slots": (0, 6),
    "hi_slots": (0, 6),
    "noise": (0.5, 1.5),
    "bias": (0, 1),
    "priority": (0, 16),
}
NUMERIC = {
    "width": (64, 160),
    "batch": (64, 256),
    "horizon": (1, 5),
    "delay": (2, 4),
    "policy_lr": (0.0001, 0.001),
    "q_lr": (0.0002, 0.002),
    "tau": (0.004, 0.03),
    "beta0": (0, 1),
    "mixture": (0, 0.95),
}
ENUM = {
    "adam": ("foreach", "fused"),
    "loss": ("square", "huber"),
    "replay": ("uniform", "priority"),
}


class Invalid(ValueError):
    pass


def unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise Invalid("duplicate")
    return d


def validate(program):
    if type(program) is not dict or set(program) != set(NUMERIC) | set(ENUM) | set(
        OUTPUTS
    ):
        raise Invalid("fields")
    for name, (lo, hi) in NUMERIC.items():
        x = program[name]
        if type(x) not in (int, float) or not lo <= x <= hi:
            raise Invalid(name)
        if name in ("width", "batch", "horizon", "delay") and type(x) != int:
            raise Invalid(name)
        if name in ("width", "batch") and x % 16:
            raise Invalid(name)
    for name, choices in ENUM.items():
        if program[name] not in choices:
            raise Invalid(name)
    remaining = NODE_BUDGET

    def visit(node, allowed, depth=1):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 9:
            raise Invalid("complexity")
        if type(node) in (int, float) and -32 <= node <= 32:
            return
        if type(node) == str and node in allowed:
            return
        if (
            type(node) != list
            or not node
            or type(node[0]) != str
            or OPS.get(node[0]) != len(node) - 1
        ):
            raise Invalid("expression")
        for child in node[1:]:
            visit(child, allowed, depth + 1)

    for key in OUTPUTS:
        visit(program[key], HISTORY | FEATURES if key == "priority" else HISTORY)
    return program


def decode(data):
    if not 0 < len(data) <= MAX_BYTES:
        raise Invalid("size")
    try:
        return validate(json.loads(data.decode("ascii"), object_pairs_hook=unique))
    except (TypeError, ValueError, RecursionError, OverflowError) as err:
        raise Invalid("invalid recipe") from err


def intake(dirname):
    # The parent is a fixed, harness-managed mount. Refuse links, FIFOs and extra artifacts.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        root = os.open(dirname, flags | os.O_DIRECTORY)
        try:
            if os.listdir(root) != ["recipe.json"]:
                raise Invalid("staging")
            fd = os.open("recipe.json", flags | os.O_NONBLOCK, dir_fd=root)
            try:
                st = os.fstat(fd)
                if (
                    not stat.S_ISREG(st.st_mode)
                    or st.st_nlink != 1
                    or st.st_size > MAX_BYTES
                ):
                    raise Invalid("file")
                data = os.read(fd, MAX_BYTES + 1)
                if len(data) != st.st_size:
                    raise Invalid("size")
                return decode(data)
            finally:
                os.close(fd)
        finally:
            os.close(root)
    except OSError as err:
        raise Invalid("staging") from err


def evaluate(node, context):
    import numpy as np

    if type(node) != list:
        return context[node] if type(node) == str else node
    args = [evaluate(n, context) for n in node[1:]]
    op = node[0]
    if op == "if_lt":
        value = np.where(args[0] < args[1], args[2], args[3])
    elif op == "abs":
        value = np.abs(args[0])
    elif op == "relu":
        value = np.maximum(args[0], 0.0)
    else:
        value = {
            "add": np.add,
            "sub": np.subtract,
            "mul": np.multiply,
            "min": np.minimum,
            "max": np.maximum,
        }[op](*args)
    return np.clip(value, -1e4, 1e4)


def setting(program, key, context):
    lo, hi = OUTPUTS[key]
    x = min(hi, max(lo, float(evaluate(program[key], context))))
    return round(x) if key in ("updates", "lo_slots", "hi_slots") else x
