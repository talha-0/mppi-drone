# MPPI drone: planning by sampling

A small MPPI (Model Predictive Path Integral) controller, written from scratch in Python, flying a simulated drone through a corridor of pillars toward a gate that is sliding shut.

Site with the video and a live in-browser version: https://talha-0.github.io/mppi-drone/

![A frame from the video: sampled rollouts fanning out from the drone, orange where they hit a pillar and teal where they stay clear](media/thumbnail.png)

## What MPPI is

MPPI is a way to steer something without ever solving for the best path directly. Twenty times a second the controller does this:

1. Take the current plan (the next 2 seconds of acceleration commands) and make K copies of it, each with random noise added.
2. Fly every copy forward in a model of the drone and add up a cost. Here the cost rewards getting closer to the gate, charges for flying within 0.6 m of anything, charges a little for hard acceleration, and charges 1000 for hitting a pillar, a wall or a gate door.
3. Give each copy a weight of `exp(-cost / lambda)` and normalise the weights so they sum to 1. Copies that hit something end up with a weight of almost zero.
4. Move the plan by the weighted sum of the noise.

Then the drone flies the first step of the new plan and the loop repeats from where it now is.

```
cost_k = fly(plan + noise_k)
w_k    = exp(-cost_k / lambda) / sum_j exp(-cost_j / lambda)
plan   = plan + sum_k w_k * noise_k
```

There is no path planner and no gradient. The cost can be anything you can compute from a rollout, which is why the same loop handles moving pillars: each rollout looks up where every pillar will be at each future step.

The whole controller is in [mppi/controller.py](mppi/controller.py) (about 135 lines). The course is in [mppi/scene.py](mppi/scene.py).

## Run it

Needs Python 3.9 or newer and, for the video, `ffmpeg` on the PATH.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Each of these is one command, run from the repo root:

| What | Command | Output |
|---|---|---|
| All experiments (about 3 minutes on a laptop) | `.venv/bin/python run_experiments.py` | `results/runs.csv`, `results/steps_*.csv`, `results/summary.json`, `results/capture/*.npz` |
| The tables below | `.venv/bin/python summarize.py` | `results/summary.md` |
| The video and thumbnail | `.venv/bin/python render_video.py` | `media/mppi_drone.mp4`, `media/thumbnail.png` |
| The web page | `.venv/bin/python build_site.py` | `docs/index.html` |
| Time one control step on your machine | `.venv/bin/python run_experiments.py --timing-only` | `results/timing_*.json` |

`run_experiments.py` uses seeds 0 to 49 for every condition, so it reproduces the logs in `results/` on the same Python and numpy versions. The video is drawn from `results/capture/`, which is not committed because it is large; `run_experiments.py` recreates it.

To run the rollouts on an NVIDIA GPU instead, install `cupy` and set `MPPI_BACKEND=cupy`. The noise is still drawn with numpy from the seed.

## What is measured

Per control step, `results/steps_<condition>.csv` records the drone state, the commanded acceleration, how many of the K rollouts hit something (`n_hit`), the time left before the gate is fully shut, the current gate opening, and the drone's clearance to the nearest obstacle. `results/runs.csv` has one row per run.

A run ends in one of three ways: the drone passes through the gate ("through"), the drone itself touches something ("crashed"), or 16 seconds pass ("shut out"; the gate is fully shut at 14 s).

## Results

50 runs per row, seeds 0 to 49, numpy on an Apple M4 Pro. Same drone, same cost and same settings in every row. From `results/summary.md`:

| Condition | Through gate | Crashed | Shut out | Time to gate, mean (min to max) | Smallest clearance, worst run | Rollouts that hit, mean | Mean change in commanded accel per step |
|---|---|---|---|---|---|---|---|
| Still pillars, K = 1000 | 49 / 50 | 0 | 1 | 8.92 s (8.85 to 9.05) | 0.43 m | 28.9 % | 1.39 m/s^2 |
| Still pillars, K = 20 | 0 / 50 | 0 | 50 | n/a | n/a | 21.6 % | 6.06 m/s^2 |
| Moving pillars, K = 1000 | 50 / 50 | 0 | 0 | 7.74 s (7.70 to 7.80) | 0.48 m | 14.4 % | 1.10 m/s^2 |
| Moving pillars, K = 20 | 9 / 50 | 0 | 41 | 8.91 s (8.40 to 9.40) | 0.41 m | 19.7 % | 5.91 m/s^2 |
| Moving pillars, K = 1000, rollouts assume pillars stand still | 0 / 50 | 50 | 0 | n/a | n/a | 30.4 % | 1.64 m/s^2 |
| Still pillars, K = 1000, gate held open | 50 / 50 | 0 | 0 | 9.07 s (8.95 to 9.40) | 0.43 m | 22.7 % | 1.25 m/s^2 |
| Still pillars, K = 20, gate held open | 50 / 50 | 0 | 0 | 11.03 s (9.85 to 12.50) | 0.37 m | 17.9 % | 6.02 m/s^2 |

Smallest clearance is over runs that got through the gate; n/a means none did.

What I take from this:

- **20 rollouts did not crash. It was slow.** In 150 runs with K = 20 the drone never touched anything. But on the still course it missed the gate in all 50 runs, and with the gate held open it needed 11.03 s on average against 9.07 s for K = 1000. I expected crashes and did not get them: with a large collision cost, even 20 samples are enough to steer away from pillars, and what suffers is progress.
- **The plan is much less steady with 20 rollouts.** The commanded acceleration changes by about 6 m/s^2 from one step to the next with K = 20 and about 1.4 m/s^2 with K = 1000.
- **1000 rollouts was not perfect either.** One of the 50 still-course runs (seed 30) arrived late and was shut out.
- **Prediction is what makes moving pillars work.** With every rollout predicting the pillar positions, K = 1000 got through in 50 of 50 runs. With the same rollouts assuming the pillars stay where they are right now, the drone crashed in 50 of 50.
- The moving course is faster than the still one (7.74 s against 8.92 s). The pillars start in the same places, but as they sway they open up a line that the still layout blocks. It is a property of this layout, not a general result.

### How the gate timing was chosen

The gate doors close linearly and meet at 14 s. I picked that number from the K = 1000 case only: of the round values I tried (12, 14, 16, 18 s), 14 s was the shortest that the K = 1000 drone beat on every test seed. It was not chosen by looking at K = 20, but the choice does decide how many K = 20 runs make it. In my test seeds, 18 s let most K = 20 runs through. That is why the gate-held-open rows are in the table: they compare flight time without any deadline.

Before that I also tuned the controller settings (temperature, noise size, horizon) on the K = 1000 still course, and changed the progress term from "distance along the corridor" to "distance to a point just past the gate" after the first version stalled in front of the gate. All conditions use the final settings.

### Does a GPU help?

The original MPPI work ran its rollouts on a GPU, so I timed one control step of this code on three machines (`results/timing_*.json`):

| Time per control step (median) | K = 20 | K = 1000 | K = 10000 | K = 100000 |
|---|---|---|---|---|
| cupy, Tesla T4 (Google Colab) | 63.4 ms | 68.5 ms | 59.5 ms | 437.7 ms |
| numpy, Apple M4 Pro CPU, 12 cores | 1.0 ms | 5.2 ms | 42.5 ms | 471.9 ms |
| numpy, Colab x86_64 CPU, 2 cores | 3.4 ms | 27.5 ms | 218.3 ms | 2450.1 ms |

The control period is 50 ms. At K = 1000 the laptop CPU takes 5.2 ms and the T4 takes 68.5 ms, because this GPU version pays a fixed overhead for every small array operation. The T4 only beats the Colab CPU from K = 10000 up, and it never clearly beats the laptop. Two caveats: this is a plain numpy-style port, not a GPU kernel written for the job, and the noise is drawn on the CPU and copied over, which is a large part of the K = 100000 time. So the experiments above were run on the laptop CPU.

## Where MPPI is used

- Georgia Tech's AutoRally, a 1:5 scale rally car, was driven aggressively on a dirt track by MPPI running on an onboard GPU. G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Aggressive Driving with Model Predictive Path Integral Control", ICRA 2016. https://doi.org/10.1109/ICRA.2016.7487277
- The follow-up used a neural network as the model and reports sampling 1200 trajectories of 2.5 seconds at 40 Hz on the same car. G. Williams et al., "Information Theoretic MPC for Model-Based Reinforcement Learning", ICRA 2017. https://doi.org/10.1109/ICRA.2017.7989202
- Theory and driving experiments: G. Williams, P. Drews, B. Goldfain, J. M. Rehg, E. A. Theodorou, "Information-Theoretic Model Predictive Control: Theory and Applications to Autonomous Driving", IEEE Transactions on Robotics, 2018. https://doi.org/10.1109/TRO.2018.2865891 (preprint https://arxiv.org/abs/1707.02342)
- The AutoRally platform and its MPPI code are open source. B. Goldfain et al., "AutoRally: An Open Platform for Aggressive Autonomous Driving", IEEE Control Systems Magazine, 2019 (preprint https://arxiv.org/abs/1806.00678). Code: https://github.com/AutoRally/autorally
- ROS 2 Nav2, an open-source navigation stack for mobile robots, ships an MPPI controller: https://github.com/ros-navigation/navigation2/tree/main/nav2_mppi_controller
- On real drones: M. Minařík, R. Pěnička, V. Vonásek, M. Saska, "Model Predictive Path Integral Control for Agile Unmanned Aerial Vehicles", IROS 2024 (preprint https://arxiv.org/abs/2407.09812), report real flights with MPPI running on an onboard GPU.

## Limits

- Simulation only, and a simple one. The drone is a point mass with linear drag and an acceleration limit, seen from above. It is not a quadrotor model: no attitude, no motors, no height.
- The simulated drone follows exactly the model the controller plans with. There is no wind, no sensor noise and no delay, so nothing here tests robustness to model error.
- The controller is told exactly how the pillars move. A real system would have to estimate that.
- One hand-made course. The numbers describe this layout and these settings, not MPPI in general. The gate deadline in particular shapes the K = 20 result, as described above.
- The cost uses a hard collision penalty with a soft margin. I did not implement the control-cost term from the papers' derivation, covariance tuning or smoothing of the control sequence.
- The video draws 250 of the 1000 rollouts each step. The counter on screen counts all 1000.

## Files

```
mppi/controller.py     the MPPI loop and the drone model
mppi/scene.py          corridor, pillars, closing gate
mppi/sim.py            closed-loop episode and per-step logging
run_experiments.py     all conditions, 50 seeds each, plus step timing
summarize.py           results/summary.json -> results/summary.md
render_video.py        video and thumbnail from the logged runs
build_site.py          docs/index.html from site/template.html and the logs
results/               committed logs behind every number above
```
