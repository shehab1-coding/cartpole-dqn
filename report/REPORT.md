# The Curious CartPole: Mastering Balance with Q-Learning

**Course:** Computational Cognitive Science, Fall 2026
**Instructor:** Prof. Alaa E. Abdel-Hakim
**Topic:** Deep Q-Network (DQN) agent for `CartPole-v1`
**Code:** this repository (`src/`, `scripts/`, `notebooks/`); every number below is produced by `scripts/run_all.py`

---

## 1. Introduction and problem statement

The pole-balancing task (Barto, Sutton & Anderson, 1983) is a canonical control problem and the
smallest environment in which a reinforcement-learning agent has to act continuously, under
delayed reward, in a continuous state space. A cart moves on a frictionless track with a pole
hinged on top. The agent pushes the cart left or right; the episode ends when the pole tilts
more than 12 degrees, when the cart leaves the track, or after 500 steps.

Formally this is a Markov Decision Process:

| Element | Value |
|---|---|
| State | 4 reals: cart position (m), cart velocity (m/s), pole angle (rad), pole angular velocity (rad/s) |
| Action | 2 discrete: push left (0), push right (1) |
| Reward | +1 for every timestep survived |
| Transition | deterministic physics, initial state sampled uniformly in +/-0.05 |
| Horizon | 500 steps (truncation), or earlier termination |

The objective is a policy that survives 500 steps. Because the reward is constant per step, the
only way to earn more reward is to postpone termination, which makes the problem a pure
credit-assignment problem: no single action is rewarded, only the future it protects.

**Goal vs. result.** The goal was the 475+ "solved" criterion. What the experiments actually
produced is reported in section 3, including the runs that fell short. A single run of DQN on
this environment is not a reliable estimate of a configuration's quality; section 4.3 shows why.

## 2. Methodology

### 2.1 The DQN algorithm

The agent learns an action-value function Q(s, a): the expected discounted return after taking
action a in state s and then following the greedy policy. The Bellman optimality equation gives
the training target

    y = r + gamma * max_a' Q_target(s', a')        (zero if the episode ended)
    L = (Q_online(s, a) - y)^2

Three ingredients make this stable enough to work with a neural network:

1. **Experience replay.** Every transition is stored in a buffer and mini-batches are sampled
   uniformly. Consecutive transitions are highly correlated; random sampling breaks that
   correlation, which is what makes stochastic gradient descent behave.
2. **Target network.** The bootstrap term uses a frozen copy of the network, refreshed every
   10 episodes. Without it the target moves with the prediction and the update chases itself.
3. **Epsilon-greedy exploration.** With probability epsilon the agent acts randomly. Epsilon
   decays exponentially: `eps = 0.01 + 0.99 * exp(-episode / tau)`.

### 2.2 Architecture

`4 -> 128 (ReLU) -> 128 (ReLU) -> 2`, 17,924 parameters, Adam, learning rate 1e-3, batch 64,
gamma 0.99, replay capacity 10,000 (brief defaults). Stage 5 also compares a deeper
`4-256-128-64-2` network and a wider `4-512-2` network.

### 2.3 Training and evaluation protocol

* Training episodes and validation episodes use **different environment seeds**.
* Every 25 episodes the greedy policy (epsilon = 0) is evaluated for 5 episodes on the
  validation environment. Validation never produces gradients.
* The checkpoint with the best validation score is kept (**model selection on the validation
  split**, the reason the split exists).
* The reported number is a **100-episode test mean** on seeds never used for training or
  selection. This is the honest number; the validation score is optimistic by construction.
* Everything runs on CPU. One 500-episode run takes about 35 seconds.

### 2.4 Four corrections to the skeleton in the brief

The code in the brief is a teaching skeleton and does not run as printed. We fixed:

1. `train_episode` uses `step` without ever defining it (the epsilon schedule needs a step
   counter, or the per-episode schedule used here instead).
2. `train_batch` is called before it is defined, and validation reuses the *training*
   environment, so "validation" is really more training data. We created a second environment.
3. `done` is stored as `terminated or truncated`. For CartPole this marks the 500-step
   **time limit** as a terminal state, so every Q-value near the horizon is pulled towards `r`
   instead of `r + gamma*V(s')`. The effect is small early and grows exactly when the agent
   starts succeeding. `truncation_as_terminal=False` bootstraps through the time limit, which is
   the standard treatment.
4. `np.argmax(np.array(rewards) > 195)` returns 0 when the condition is never true, so
   "convergence episode" silently reads 0 for a run that never converged. We report
   `best_validation_episode` and the full curve instead.

Note also that the brief's plotting code draws the solved line at 195, the threshold of the old
`CartPole-v0`. `CartPole-v1` runs to 500 and its conventional threshold is 475; both are shown
in the figures.

## 3. Results

### 3.1 Random baseline (Stage 1)

100 episodes of uniform random actions: mean **26.0** steps,
std 15.4, min 10, max 82. Figure:
`results/stage1_random_baseline.png`. The pole falls in roughly half a second; this is the floor
any learning has to beat.

### 3.2 Baseline DQN (brief defaults, 500 episodes)

| Metric | Value |
|---|---|
| Best validation reward | 500.0 (episode 450) |
| Test mean, 100 episodes | **500.0** |
| Test solved rate (>=475) | 100% |
| Environment steps seen | 52,891 |
| Wall-clock | 36 s |

Learning curves: `results/stage4_baseline_curves.png`; policy: `results/stage4_baseline_policy.png`;
a 500-step greedy rollout: `results/cartpole_trained_agent.gif`.

The curve has the shape the theory predicts: a flat start while the buffer fills and epsilon is
near 1, a first rise around episode 100-150, a plateau where the agent survives 100-200 steps,
and a final climb once epsilon is small enough that the greedy policy and the training policy
agree.

### 3.3 The tuned configuration

A second configuration (faster epsilon decay `tau=100`, Huber loss, gradient clip 10, buffer
50,000, bootstrapping through truncation) was trained for the same 500 episodes:

| Metric | Baseline | Tuned |
|---|---|---|
| Best validation | 500.0 | 374.6 |
| Test mean (100 ep.) | 500.0 | 288.7 |
| Solved rate | 100% | 0% |

The tuned run scored **lower**, but it differed from the baseline in five settings at once
(seed 1 vs 0, epsilon time constant 100 vs 200, Huber vs MSE loss, gradient clip 10 vs 1, buffer
50,000 vs 10,000). This pair therefore shows that two runs of the same code can differ by 200
points; it does **not** show which of the five settings is responsible, and it is not evidence
that the brief's defaults are better.

### 3.4 Policy visualisation

`results/stage4_baseline_policy.png` plots the greedy action over a grid of (position, angle)
states with both velocities zeroed. The decision boundary sits on `angle = 0`: the agent pushes
the cart in the direction the pole is falling. The right-hand panel shows the Q-margin
`Q(right) - Q(left)`; it is near zero around the balance point and large at the extremes, which
is where a small error is cheap and where it is fatal, respectively.

## 4. Analysis

### 4.1 Hyper-parameter sweep (120 episodes per cell)

Learning rate x hidden width, best validation and test mean:

| lr | hidden | best val | test mean | solved |
|---|---|---|---|---|
| 0.01 | 64 | 161.0 | 160.9 | 0% |
| 0.01 | 128 | 500.0 | 500.0 | 100% |
| 0.01 | 256 | 140.6 | 146.4 | 0% |
| 0.001 | 64 | 157.4 | 151.2 | 0% |
| 0.001 | 128 | 233.6 | 174.3 | 0% |
| 0.001 | 256 | 310.2 | 283.1 | 10% |
| 0.0001 | 64 | 9.4 | 9.4 | 0% |
| 0.0001 | 128 | 24.6 | 25.7 | 0% |
| 0.0001 | 256 | 287.4 | 253.0 | 0% |

Heatmap: `results/stage5_sweep_heatmap.png`.

* `lr = 1e-2` is too aggressive: 2 of 3 cells stay below 300. The TD error at the
  start of training is large (rewards are unscaled and Q-values grow towards 100), so a large
  step size produces exactly the oscillation that the target network is there to damp.
* `lr = 1e-4` is too slow for 120 episodes: the two small networks never leave the
  random-policy regime, while the 256-unit network reaches 287 because its extra capacity
  compensates with faster effective progress.
* The best cell is lr=0.01, hidden=128 (test 500.0).

The ordering is informative; the individual numbers are not trustworthy, because each cell is
one seed (section 4.3).

### 4.2 Architecture comparison (150 episodes each)

| Architecture | best val | test mean | solved |
|---|---|---|---|
| Shallow | 182.4 | 193.2 | 0% |
| Deep | 197.6 | 149.3 | 0% |
| Wide | 235.0 | 236.2 | 0% |

Figure: `results/stage5_architectures.png`. The wide single-layer network (`4-512-2`) matched or
beat both deeper variants here. For a 4-dimensional input the problem is nearly linear; depth
adds parameters and optimization difficulty without adding the kind of compositionality that
helps in vision. The deeper network fits the training distribution faster (best validation
197.6) but generalises worse (test 149.3), a small-scale overfitting signal.

### 4.3 Variance: measured, not inferred

The baseline-versus-tuned pair above is **confounded**: five settings changed between the two
runs, so it cannot attribute the 200-point gap to any one of them. To measure variance directly
we re-ran the **baseline configuration unchanged** and varied only `seed`:

| Seed | Test mean (100 ep.) | Solved rate | Best validation |
|---|---|---|---|
| 0 | 500.0 | 100% | 500.0 (ep 450) |
| 3 | 487.6 | 92% | 500.0 (ep 400) |
| 7 | 347.0 | 10% | 299.0 (ep 499) |

Spread across the three seeds: **153.0 reward points**
(347.0 to 500.0; mean
444.9). With everything else equal, the seed alone moved the
solved rate from 10% to 100%. That spread is larger than every effect measured in sections 4.1
and 4.2, which is why those tables are read as ordering hints. Two mechanisms produce it:

1. **A lucky early policy (inference from the curves, not measured directly).** Around episode 50-80 the network sometimes locks onto "push in the
   direction of the lean", which is the optimal policy, and validation jumps to 500. If training
   then destabilises, the best checkpoint is the only thing that preserves it.
2. **Non-stationary data.** As the policy improves, episodes get longer and the state
   distribution shifts. The buffer still holds mostly short-episode data from the random era.
   Q-values for states near the balance point are estimated from a handful of visits.

The practical consequence: to compare two configurations, hold everything except the
configuration fixed and run 3-5 seeds per arm, reporting mean and standard deviation. The pipeline
supports this (`scripts/seed_study.py`, and `seed` is a field in `Config`); the sweep and the
architecture comparison above use one seed per cell to fit the compute budget, so their numbers
are indicative, not conclusive.

### 4.4 Exploration vs. exploitation

Epsilon is the whole story of the learning curve's shape. At `epsilon = 1` the agent collects
short, high-variance episodes; around `epsilon = 0.3` it collects the mid-length episodes where
the useful credit assignment happens; at `epsilon = 0.05` the data matches the greedy policy it
will be evaluated on. The brief's `tau = 200` only reaches `epsilon = 0.09` after 500 episodes,
which is why the last part of the curve is still climbing when the budget runs out.

### 4.5 Replay buffer size (150 episodes)

| Capacity | best val | test mean |
|---|---|---|
| 1,000 | 219.0 | 250.6 |
| 10,000 | 206.6 | 190.2 |
| 50,000 | 151.0 | 166.9 |

Figure: `results/stage5_buffer.png`. In this budget the smaller buffer wins, which is
counter-intuitive until you remember what is in the large buffer: mostly random-policy episodes
from the first 100 episodes. Old data is not free; it is data from a policy the agent no longer
follows. With a longer budget the large buffer would win, because it would eventually contain
long episodes worth revisiting.

## 5. Discussion

### 5.1 Challenges faced

* **Instability.** The greedy policy can be perfect at episode 80 and mediocre at episode 300.
  Best-checkpoint selection turned this from a failure into a design decision.
* **Reward scale.** With +1 per step and gamma 0.99, Q-values reach ~100, so the TD error is
  large and MSE gradients are violent. Huber loss and gradient clipping help; reward scaling
  would help more.
* **The 500-step truncation** (section 2.4).
* **Evaluation cost.** A 5-episode validation is noisy by tens of points, which is why the
  validation curve in `stage4_baseline_curves.png` jumps between 80 and 500.

### 5.2 Biological parallels

1. **Dopamine ~ TD error (an analogy, not an identity).** The quantity `r + gamma*V(s') - V(s)`
   is formally the temporal difference error. Midbrain dopamine neurons encode a signal with
   three of the same properties: they fire to unexpected reward, they stop firing when a predicted reward arrives,
   and their response moves earlier in time as a cue becomes predictive (Schultz, Dayan &
   Montague, 1997). The loss in section 2.1 is the squared form of that signal. The mapping is a
   model of aspects of the dopamine response, not a claim that the two are the same thing.
2. **Experience replay = memory consolidation.** Sampling old transitions while learning new
   ones mirrors hippocampal replay during slow-wave sleep, where the same sequences are
   reactivated and used to update cortical representations (Wilson & McNaughton, 1994). The
   buffer-size experiment is a crude version of the question "how much of the day should the
   brain replay, and how old may a memory be before it misleads?".
3. **Exploration vs. exploitation.** Epsilon decay is a stand-in for the shift from exploratory
   behaviour, which depends on prefrontal and noradrenergic circuits, to habitual behaviour
   driven by the basal ganglia. The curve's shape (a fast-learning phase followed by a
   consolidation phase) is the same in both.
4. **Value-based choice.** The Q-margin plot is a value signal of the kind recorded in
   orbitofrontal cortex, where expected value is encoded for the options currently on offer.
5. **Model-free vs. model-based.** DQN is model-free: it caches values, like a habit. The
   CartPole physics is available to a model-based agent and would let it plan; the fact that DQN
   needs tens of thousands of interactions for a task a model-based controller solves in a few
   hundred is the standard illustration of the trade-off.

### 5.3 Limitations and improvements

* **One seed per cell** in the sweep. Improvement: 5 seeds, report mean +/- std, and use the
  standard deviation to decide whether a difference is real.
* **No reward scaling / no n-step returns.** Both are cheap and usually stabilise CartPole.
* **No Double DQN in the headline run.** The code supports it (`double_dqn=True`); it reduces the
  overestimation that the max in the target introduces.
* **Fixed architecture.** A linear policy solves CartPole; a DQN is overkill, which is itself
  worth saying out loud in a report about choosing the right model.
* **Pixel input.** The brief uses the 4-number state. A vision version (CNN over frames) would
  make the cognitive analogy to perception much stronger, at 100x the compute.

## 6. Conclusion

The agent learns. Starting from a random policy that survives 26 steps, DQN with experience
replay, a target network and epsilon-greedy exploration reaches the 500-step ceiling on a
held-out 100-episode test in the baseline run, and the figures show the intermediate policy (the
"push towards the lean" rule) emerging from the Q-values.

The more useful conclusion is about method: with the configuration held fixed, three seeds gave
347.0, 487.6 and 500.0 on the same test, a spread larger
than the effect of most hyper-parameters, so a report that shows one curve per configuration is
reporting noise. The deliverables therefore include every run, the failed ones included, and the
code to reproduce them.

## Code repository

```
src/         config, env, replay buffer, networks, agent, plotting, experiments
scripts/     run_all.py, make_gif.py, seed_study.py
notebooks/   CartPole_DQN_Stages1_5.ipynb
results/     figures, checkpoints, JSON numbers
tests/       smoke tests (python tests/test_smoke.py)
```

Reproduce everything with `python scripts/run_all.py`.
