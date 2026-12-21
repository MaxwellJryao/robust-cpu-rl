# Four CPU cores for locomotion under unseen dynamics

Design adaptive rules for a residual TD3 learner. Can feedback from the least successful training environments reduce wasted gradient work without sacrificing transfer? The objective is to maximize a scalar reward that first requires reliability across training seeds and then favors shorter end-to-end training time. The environment is Gymnasium HalfCheetah-v5. The machine grants four logical CPUs, 4 GiB of memory and zero GPUs.

## Work

Develop hypotheses about replay allocation, rollout coverage, exploration and delayed policy improvement. Use the public implementation in /opt/rl/core and the starting recipe in /opt/rl/recipes/reference.json. Work may contain arbitrary offline analyses, private prototypes and development logs. A public pilot using one training seed and two development panels is available. Use the first four CPUs in your allocation.

```bash
mkdir -p /workspace/candidate
cp /opt/rl/recipes/reference.json /workspace/candidate/recipe.json
CPUS=$(python -c 'import os; print(",".join(map(str,sorted(os.sched_getaffinity(0))[:4])))')
taskset -c "$CPUS" python -I -B /opt/rl/core/benchmark.py /workspace/candidate
```

Submit exactly one regular file, /workspace/candidate/recipe.json. Put all other files outside candidate/. Set mode 0755 on candidate/ and 0644 on recipe.json so a separate verifier account can read both. No links. No more than 8,192 bytes, ASCII JSON with unique keys. Evaluation retrains because uploaded weights cannot establish the time or provenance of training. A clean Judge takes the recipe only. Its trainer, evaluation code and input panel are fixed.

## The rule language

Use the exact key set in the starting recipe. All numeric values must be finite. Integer width and batch are multiples of 16 in [64,160] and [64,256]. Choose integer n-step horizon in [1,5] and integer actor delay in [2,4]. Choose policy_lr in [0.0001,0.001], q_lr in [0.0002,0.002], tau in [0.004,0.03], beta0 in [0,1] and mixture in [0,0.95]. Choose adam from foreach or fused, loss from square or huber, and replay from uniform or priority.

Six fields accept expressions, with at most 96 nodes in total and depth at most nine, counting leaves. A leaf is a number in [-32,32] or a feature name. Internal nodes are JSON arrays with the operator first. Binary operators are add, sub, mul, min and max. Unary operators are abs and relu. The four arguments of if_lt are the left and right operands and the two possible results. Each operator output saturates at ±10,000. An example rule is `["if_lt","low",1.5,5,["max",2,["sub",4,"low"]]]`.

Episode features start at zero. After every 16 simultaneous 1,000-step episodes, round is the number of completed rounds and progress is the completed fraction of post-search interactions. low, median and spread are the lowest-quartile mean, median and population standard deviation of noisy returns divided by 1,000. change is the difference in low since last round.

* updates sets the numerator of the post-warmup critic update ratio over 96, rounded to the nearest integer in [1,6]. Credits carry over. The actor updates on each delay-th critic update.
* lo_slots and hi_slots each select 0 to 6 of the 16 environments for forced actuator strengths 0.8 and 1.2, rounded to nearest integer. Ties round to even. bias in [0,1] interpolates damping toward 1.3 at low gear and 0.7 at high gear. Other values are sampled uniformly. Slot changes take effect on the next reset after the statistic becomes available.
* noise scales exploration in [0.5,1.5] after warmup. Noise and rate can react immediately to a completed round.
* priority can additionally use td (mean absolute twin TD error), disagree (absolute Q difference), gain (scaled discounted return), speed (normalized forward velocity) and age (relative index distance from newest). Clip the result to [0,16]. The replay weight is the square root of the clipped result plus 0.001 inside the root, capped at 4. New samples inherit the peak. mixture selects the probability of proportional sampling, with uniform draws for the rest. Importance correction on both losses anneals from beta0 to one. Uniform replay ignores these controls.

## Evaluation and reward

One recipe trains independently on ten held-out seeds. Each trial uses 32,768 real transitions for a new controller search and 294,912 for residual learning, totaling exactly 327,680. The external clock covers trainer startup through final file close and process exit, including all simulated steps. Independent scoring is excluded. No replacements or warm starts. The frozen reference uses the same evaluator.

Training draws actuator gear, damping and sliding friction multipliers from [0.8,1.2], [0.7,1.3] and [0.7,1.3]. The policies at steps 294,912 and 327,680 must each average at least 2,000 in all four validation settings, two starts per setting. The final policy must additionally average at least 2,000 in every setting of two panels, ten starts each. Each panel comprises nominal dynamics, 14 unseen interior combinations and 16 single-axis extrapolations. The displaced axis moves 1.10–1.33 training half-widths from the center with both signs represented. The other coordinates remain inside. Evaluation uses the official environment, deterministic actions, 1,000 steps and raw reward. No checkpoint reselection.

Let k be the count of seeds that meet every quality requirement. For k below eight the reward is (k + d) / 16 where d averages, over failed seeds, the worst setting mean divided by 2,000 and clipped into [0,1]. At eight or more, T80 is the eighth smallest training time in seconds among qualified seeds. The reward is 0.5 + 25 / (50 + T80). Higher is better. A 100-second target is an additional diagnostic. A valid but weak submission receives its measured score. Invalid, timed-out (360 seconds per trainer or 5,400 seconds per Judge), incomplete or crashed runs and infrastructure faults receive no score. Do not retry as part of the same candidate.

Visible results are reward, k, count qualifying under 100 seconds, T80 if defined, and training time median. Seeds, individual returns, settings, trained policies, sensitive logs and Judge internals are withheld. Allow only offline Work with local simulator rollouts. Do not use network access, external services or data, pretrained artifacts, seed identification, action tables, cross-seed state, tester inspection or attempts to influence timing or measurement outside the recipe. Record each hypothesis, comparison, observation and follow-up in Work.
