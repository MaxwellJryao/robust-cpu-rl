"""Boundary tests. No private trials, GPU packages or network required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, sys, unittest

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "core"))
from rules import intake, decode, Invalid
from benchmark import aggregate

baseline = (root / "recipes" / "reference.json").read_bytes()
raw = json.loads(baseline)


def revision(**changes):
    return json.dumps(dict(raw, **changes)).encode()


class Contract(unittest.TestCase):
    def test_reference(self):
        self.assertEqual(decode(baseline), raw)
        self.assertEqual(
            decode(revision(priority=["mul", "age", "td"]))["priority"][1], "age"
        )

    def test_prohibited_fields(self):
        for key in (
            "seconds",
            "file",
            "path",
            "seed",
            "weights",
            "gain_override",
            "steps",
            "action",
            "modules",
            "code",
            "trainer",
            "policy",
            "score",
            "cpus",
        ):
            with self.subTest(key=key), self.assertRaises(Invalid):
                decode(revision(**{key: 0}))

    def test_noncanonical(self):
        for data in [
            b"",
            b"x" * 8193,
            b"[]",
            b"\xfe",
            baseline.replace(b'"width"', b'"width":128,"width"'),
            revision(beta0=float("nan")),
            revision(tau=float("inf")),
            revision(bias=True),
            revision(updates=float("nan")),
            revision(width=160.0),
            revision(batch=0),
            revision(batch=156),
            revision(horizon=0),
            revision(delay=10),
            revision(replay="custom"),
            revision(adam=["fused"]),
            revision(updates="speed"),
            revision(priority="rng"),
            revision(priority=["td"]),
            revision(updates=["add", 1]),
            revision(priority=["file", 4, 10]),
            revision(hi_slots=33),
            revision(priority=[]),
        ]:
            with self.subTest(data=data[:12]), self.assertRaises(Invalid):
                decode(data)

    def test_capacity(self):
        expr = 1
        for _ in range(9):
            expr = ["relu", expr]
        with self.assertRaises(Invalid):
            decode(revision(noise=expr))
        expr = 1
        for _ in range(6):
            expr = ["add", expr, expr]
        with self.assertRaises(Invalid):
            decode(revision(priority=expr))

    def test_real_files(self):
        with TemporaryDirectory() as td:
            path = Path(td)
            stage = path / "candidate"
            stage.mkdir()
            p = stage / "recipe.json"
            outside = path / "elsewhere"
            outside.write_bytes(baseline)
            p.symlink_to(outside)
            with self.assertRaises(Invalid):
                intake(stage)
            p.unlink()
            os.link(outside, p)
            with self.assertRaises(Invalid):
                intake(stage)
            p.unlink()
            os.mkfifo(p)
            with self.assertRaises(Invalid):
                intake(stage)
            p.unlink()
            p.write_bytes(baseline)
            self.assertEqual(intake(stage), raw)
            (stage / "control.so").touch()
            with self.assertRaises(Invalid):
                intake(stage)
            alias = path / "alias"
            alias.symlink_to(stage)
            with self.assertRaises(Invalid):
                intake(alias)

    def test_gate(self):
        rows = [dict(index=i, seconds=93 + i, minima=[2000] * 4) for i in range(10)]
        self.assertEqual(aggregate(rows)["under100"], 7)
        self.assertEqual(aggregate(rows)["t80"], 100)
        rows[-1]["minima"][2] = 1999.999
        rows[-2]["minima"][3] = -100
        self.assertEqual(aggregate(rows)["qualified"], 8)
        good = aggregate(rows)["reward"]
        self.assertGreater(good, 0.5)
        rows[0]["minima"][0] = 1999
        self.assertLess(aggregate(rows)["reward"], 0.5)
        self.assertIsNone(aggregate(rows)["t80"])
        rows[0]["minima"][0] = 2000
        rows[7]["seconds"] = 98.0
        self.assertGreater(aggregate(rows)["reward"], good)
        with self.assertRaises(ValueError):
            aggregate(rows[:-1])
        with self.assertRaises(ValueError):
            aggregate(rows[:-1] + rows[:1])
        rows[-1]["minima"][0] = float("nan")
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_missing_or_invalid_clock(self):
        for value in [float("nan"), -1, 0, 361]:
            with self.assertRaises(ValueError):
                aggregate(
                    [dict(index=i, seconds=value, minima=[3000] * 4) for i in range(10)]
                )


if __name__ == "__main__":
    unittest.main()
