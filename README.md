# Robust CPU RL

Can a learned update schedule and a replay priority rule shorten training without losing performance in unfamiliar environments? This source kit supports controlled experiments on a four-core CPU. It uses a fixed residual TD3 trainer for HalfCheetah-v5. The research object is a small program over training statistics. Different programs can generate different curricula, update budgets and distributions over stored experience.

## Development run

The Docker build downloads dependencies. Training runs offline. Use a Linux Docker host with four available logical CPUs and at least 4 GiB of memory. The example uses CPUs 0 through 3. Adjust the affinity mask if the scheduler gives you other IDs. Build once, then run the command from this repository.

```bash
docker build -t robust-cpu-rl:dev .
mkdir candidate
cp recipes/reference.json candidate/recipe.json
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpuset-cpus 0-3 --memory 4g --pids-limit 128 --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=768m \
  --mount "type=bind,src=$PWD/candidate,dst=/workspace/candidate,readonly" robust-cpu-rl:dev
```

The default command runs one public development seed. To run all ten development seeds in sequence, mount the public evaluator.

```bash
docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --cpuset-cpus 0-3 --memory 4g --pids-limit 128 --tmpfs /tmp:rw,nosuid,nodev,mode=1777,size=768m \
  --mount "type=bind,src=$PWD/candidate,dst=/workspace/candidate,readonly" \
  --mount "type=bind,src=$PWD/evaluate.py,dst=/opt/rl/evaluate.py,readonly" \
  robust-cpu-rl:dev python -I -B /opt/rl/evaluate.py /workspace/candidate
```

The published seed stream is solely for development. The operator supplies separate panels to a clean, fixed evaluator. No operator secrets, test instances, logs or trained policies are distributed. See [the contract](CONTRACT.md) for permitted inputs, aggregate feedback and process boundaries. Run `python3 -I -B test_contract.py` for the dependency-free schema and scoring tests.

## What runs

* [Reference recipe](recipes/reference.json). A frozen 1/32 update-to-data ratio, 192 samples per update, twin 128-wide critics, 3-step bootstrapping and a 75% priority mixture. Six of sixteen training environments emphasize the endpoints of the actuator range. The policy corrects a periodic controller found independently on each seed. The recipe supplies no weights.
* [Training](core/train.py), [controller search](core/teacher.py), [replay](core/per.py) and [rollouts](core/parallel.cpp). Search spends 32,768 interactions, including candidate screening. The network learns on another 294,912 interactions. A fixed synchronous CPU implementation advances four groups of four environments. The wall clock includes cold trainer launch, search, all optimization, exports and exit.
* [Input contract](core/rules.py) and [measurement](core/benchmark.py). Input is data only. No candidate actions, seeds, source, binaries, scores, timing or files other than one recipe are consumed. The outer process measures duration. Each evaluation uses four logical CPUs for both training and scoring, sequentially. Only trusted processes evaluate policies. Hidden evaluation uses a fresh read-only copy of this implementation and independently injected randomness. It should expose aggregates only.
* [Training environment](core/simulator.py) and [policy](core/policy.py). The batched native code is used for training. Scoring always uses the official environment and its reward, with deterministic actions from public observations and the episode clock. Thresholds apply to per-setting means. A seed qualifies after two successful validation checkpoints and both transfer panels. Accuracy of any single episode can be lower.

## Provenance and limits

This is a benchmark-owned implementation using [Gymnasium v1.2.3](https://github.com/Farama-Foundation/Gymnasium/blob/365080941ea3a815ac09e57a7d4ee263a142651d/gymnasium/envs/mujoco/half_cheetah_v5.py) and [MuJoCo 3.4.0](https://github.com/google-deepmind/mujoco/tree/e55fff5dea6f1d5dd7963ca52eecc41d05ad0922). Gymnasium owns the v5 task and reset distribution. The unmodified simulator supplies the integration steps. This kit implements the controller search, residual TD3, prioritization, parameter randomization, CPU timing and test protocol. It is not an upstream Gymnasium score. The learning rule follows [TD3](https://arxiv.org/abs/1802.09477) and uses the proportional replay principle from [PER](https://arxiv.org/abs/1511.05952). Relative performance should be measured under matched hardware and load. Data from development runs cannot establish a new hidden benchmark record.

The reference can fail under difficult joint shifts. Report failures, time-to-eighth-success when defined, and the number of seeds qualifying in less than 100 seconds. Do not rank a fast single seed ahead of a reliable training program. Test the effect of disagreements between the two critics, delayed interventions when the lower quartile stalls, sampled experience age, and the interaction of training support with exploration. Distinguish public development feedback from an independent validation of a frozen recipe.

## License

The code in this kit is offered under [Apache-2.0](LICENSE). Third-party dependencies and linked projects retain their respective licenses.
