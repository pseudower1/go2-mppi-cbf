# Go2 MPPI-CBF — Autonomous A→B Obstacle Avoidance

Final goal: a Go2 EDU that **autonomously drives from point A to point B and avoids
obstacles**, using a sampling-based planner (MPPI) whose sampling distribution is
**biased by a Control Barrier Function (CBF)**. This folder is the self-contained
MPPI-CBF workstream — sibling to `~/Alex/go2_cbf/` (the reactive CBF *safety filter*
line). It does NOT depend on `go2_cbf/`.

The RL locomotion policy is the **low-level velocity tracker**; MPPI only plans the
velocity *command* `(v, ω)` it consumes. Obstacles are virtual circular keep-outs.

## What's here
| file | role |
|---|---|
| `mppi_cbf.py` | the planner: `MPPICBFPlanner` + `forward_speed_cap`. Pure numpy. Has a standalone kinematic self-test (no MuJoCo). |
| `mppi_cbf_sim.py` | MuJoCo + trained-policy closed loop; MPPI drives the robot A→B through 1..N obstacles. Plots + optional video. |
| `cbf_filter.py` | the barrier primitive `h(p)=‖p−c‖²−r²` (`CircularKeepOut`). Reference only — the planner reimplements the barrier inline for vectorized rollouts. |

### External assets (referenced by path, not copied)
- **policy**: `~/go2_deploy/models/May23_18-28-23_simple_rl_genesis_ite-1.pt`
  (override with `GO2_POLICY=/path/to.pt`)
- **scene**: `~/unitree_mujoco/unitree_robots/go2/scene_mppi.xml` (flat floor only;
  keep-out obstacles are virtual and drawn as scene overlays at runtime, so any
  `--obstacles`/`--preset` works without editing the XML). It `include`s go2.xml +
  meshes, so it lives in the unitree repo.
- **conda env** `go2_cbf`: python 3.10, numpy, mujoco 3.9, torch 2.x (cpu), matplotlib,
  imageio (for `--video`).

## Run
```bash
conda activate go2_cbf            # or prefix commands with: conda run -n go2_cbf

# planner-only sanity check (fast, no MuJoCo):
python mppi_cbf.py [--plot st.png]

# autonomous A->B in MuJoCo. --preset picks an obstacle scenario + goal:
python mppi_cbf_sim.py                        # default = single keep-out at (2,0) -> goal (4,0)
python mppi_cbf_sim.py --preset slalom        # 3-obstacle weave
python mppi_cbf_sim.py --preset clutter       # 4-obstacle field
python mppi_cbf_sim.py --preset maze          # 10-obstacle, 4-gate wall (can't go around), goal 11 m
python mppi_cbf_sim.py --preset gauntlet      # 13 obstacles, tight (~0.65 m) asymmetric corridors
python mppi_cbf_sim.py --preset maze --viewer          # watch live (real-time)
python mppi_cbf_sim.py --preset maze --video out.mp4    # render an mp4

# custom obstacle field ("x,y,r" triples) + goal:
python mppi_cbf_sim.py --obstacles "1.5,0.7,0.45 3,-0.7,0.45 4.5,0.7,0.45" --goal-x 6 --goal-y 0

python mppi_cbf_sim.py --preset clutter --mppi-debug   # per-tick command trace
python mppi_cbf_sim.py --preset single --smooth 0      # disable output smoothing (raw jitter)
```
**Validated result (pure defaults):** all three presets reach the goal with **min h(t) ≥ 0
(SAFE)** and the base upright — a smooth, *anticipatory* weave around the field (no
hand-tuned circulation term). Each run prints `min h(t)`, distance-to-goal, and a
`command jitter (mean |Δ| per step)` smoothness metric.

## How the CBF biases the sampling (the method)
MPPI samples `K` control sequences `(v, ω)` over a horizon, rolls each through a
**unicycle** model (this policy can't strafe / veers, so we plan forward-speed + yaw-
rate = exactly the `(s_cmd, 0, ω)` it tracks), costs them (goal + barrier + effort),
and takes the `exp(−cost/λ)`-weighted average. The CBF enters in three layers:

1. **sample-repair (the headline bias)** — inside each rollout, every sampled control's
   forward speed is clipped by the forward-speed CBF `v ≤ (−γh)/(∇h·d̂)` when approaching
   an obstacle. So every sample is per-step safe and the proposal mass lands in the safe
   set instead of being wasted on rollouts that plow into the zone.
2. **soft barrier cost** — near-boundary + huge inside-zone penalties.
3. **output-guard** — the executed command is re-capped by the same CBF using the
   robot's *measured* motion direction, so safety survives the policy's veer.

Multiple obstacles already work — the cost terms just sum, **no QP solver needed**.

## Smoothing (Phase B)
Two complementary knobs cut the sampling jitter that would otherwise show up as
hardware twitch (single-obstacle ω-jitter dropped ~36%, 0.045 → 0.029 mean |Δ|/step):
- `--mppi-w-smooth` — a control-rate penalty *inside the rollout* (anchored to the last
  committed command), so MPPI prefers smooth plans at the source, no output lag.
- `--smooth` — an EMA low-pass on the executed `(v, ω)`. Keep it modest: too much lag
  stops the robot from turning decisively and it deadlocks in front of an obstacle.

## Tuned defaults (validated in MuJoCo on single/slalom/clutter)
`K=1024, H=45, dt=0.15` (⇒ 4.05 m lookahead), `λ=8`, `σ=(0.3, 0.6)`, `γ=2`, `v_max=0.6`,
`v_deadzone=0.5`, `w_near=10`, `band=0.3`, `w_head=1.0`, `w_smooth=3`, `smooth=0.5`,
`replan_every=7` ticks (~7 Hz; policy runs 50 Hz). Runs ~3× faster than real time, so
`--viewer` paces to wall-clock.

Tuning lessons (why these values):
- **Horizon must reach past the obstacle** (`v_max·H·dt` ≳ its far side) or MPPI parks in
  front — the Euclidean goal cost punishes a detour it can't yet see.
- **Model the policy's <0.5 m/s deadzone** in the rollout (`v_deadzone`), else MPPI commands
  moderate speeds the real robot ignores → it crawls/stalls.
- **Low `λ`** (≈8) makes the weighting actually optimize toward `v_max` instead of returning
  the noise mean; **low `w_near`/`band`** tightens the path since sample-repair already
  guarantees safety.
- **Multi-obstacle robustness:** more samples (`K=1024`) escapes local minima and lowers
  command variance; a lower heading cost (`w_head=1`) lets the robot turn away from the
  goal to escape a deadlock between obstacles. Avoid tight gaps that stack both obstacles'
  soft near-costs — the planner won't thread them; offset obstacles so there's a clear side.

## Status & roadmap
- **Phase A ✅ (done 2026-06-17)** — autonomous A→B around one known obstacle in sim.
- **Phase B ✅ (done 2026-06-17)** — multi-obstacle (`--preset single/slalom/clutter`,
  `--obstacles`), command smoothing (`--mppi-w-smooth` + `--smooth`) + a jitter metric.
  All presets reach the goal, min h ≥ 0. Artifacts: `mppi_cbf_clutter.mp4/png`, etc.
- **Phase C** (next) — C++ port into `~/Alex/go2_deploy_cbf` (mirror the reactive Phase-3
  port), fed by dead-reckoning odometry; real Go2 autonomous A→B around known obstacles.
- **Phase D** — Go2 L1 LiDAR perception → cluster point cloud into `(center, radius)`
  circles → feed the planner. Avoids **real, unknown** obstacles. Same planner, real
  obstacle source.
