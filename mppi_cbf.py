"""MPPI-CBF planner: autonomous point-A -> point-B navigation with CBF-biased sampling.

Phase A of the MPPI-CBF workstream (see memory go2-mppi-cbf). Replaces the reactive
one-step CBF filter + hand-tuned circulation hack with a sampling-based planner that
*discovers* the go-around from a short horizon, and uses the CBF to BIAS the sampling
distribution so samples don't waste themselves driving into the keep-out.

Model
-----
State    s = (x, y, theta)              world pose
Control  u = (v, omega)                 forward speed + yaw rate (UNICYCLE)
Rollout  x+ = x + v cos(theta) dt
         y+ = y + v sin(theta) dt
         theta+ = theta + omega dt

We plan in unicycle (v, omega) -- NOT (vx, vy) -- because this Go2 policy can't
strafe and veers laterally (Phase 2 finding); (v, omega) is exactly the
(s_cmd, 0, omega) command the policy already consumes.

CBF biasing (the "bias the sampling distribution" mechanism), three layers:
  1. sample-repair (hard, the headline bias): inside each rollout, every sampled
     control has its forward speed clipped by the forward-speed CBF
     v <= (-gamma h) / (grad_h . d_hat)   when approaching an obstacle.
     => every sampled trajectory is per-step safe, so the proposal mass lands in
     the safe set instead of being wasted on rollouts that plow into the zone.
  2. soft barrier cost: a near-boundary penalty + a huge inside-the-zone penalty,
     so the weighted average also prefers paths that keep clearance.
  3. output-guard (applied by the caller): the executed command is passed through
     the same forward-speed CBF one more time, grounded in the robot's *measured*
     motion direction -- preserves the one-step safety guarantee even under model
     mismatch (veer). See forward_speed_cap().

A single circular keep-out is Phase A; the planner already takes a LIST of
obstacles (cost terms just sum, no QP) so Phase B multi-obstacle is a no-op.

Reuses the same h(p) = ||p - c||^2 - r_eff^2 barrier as cbf_filter.py, with
r_eff = r + margin (inflate by the robot bounding radius so the body clears the zone).
"""

import numpy as np


def forward_speed_cap(px, py, theta_or_dhat, obstacles, gamma, use_dhat=False):
    """Max forward speed allowed by the forward-speed CBF over all obstacles.

    Returns an array (same leading shape as px) of speed caps. For each obstacle
    with enforced center c and radius r_eff:
        h     = ||p - c||^2 - r_eff^2
        a     = grad_h . d_hat = 2 (p - c) . d_hat       (rate of h per unit speed)
        if a < 0 (approaching):  v <= (-gamma h) / a
    The cap is the min over obstacles (inf if none constrains).

    theta_or_dhat is a heading angle (use_dhat=False) or a unit motion direction
    (dcos, dsin) stacked on the last axis (use_dhat=True).
    """
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    if use_dhat:
        dcos = np.asarray(theta_or_dhat)[..., 0]
        dsin = np.asarray(theta_or_dhat)[..., 1]
    else:
        th = np.asarray(theta_or_dhat, dtype=float)
        dcos, dsin = np.cos(th), np.sin(th)

    cap = np.full(np.broadcast(px, dcos).shape, np.inf, dtype=float)
    for (cx, cy, r_eff) in obstacles:
        dx = px - cx
        dy = py - cy
        h = dx * dx + dy * dy - r_eff * r_eff
        a = 2.0 * dx * dcos + 2.0 * dy * dsin      # grad_h . d_hat
        approaching = a < 0.0
        safe_denom = np.where(approaching, a, -1.0)        # avoid /0 where unused
        capval = np.maximum(0.0, (-gamma * h) / safe_denom)
        cap = np.minimum(cap, np.where(approaching, capval, np.inf))
    return cap


class MPPICBFPlanner:
    """Model-Predictive Path Integral planner with CBF-biased sampling.

    Stateful: holds the nominal control sequence U (H, 2) across calls for warm
    starting. Call plan(x, y, theta, goal) once per replanning tick.
    """

    def __init__(self, obstacles, *, horizon=45, num_samples=384, dt=0.15,
                 v_max=0.6, v_min=0.0, w_max=1.0, lam=8.0,
                 sigma_v=0.3, sigma_w=0.6, gamma=2.0, v_deadzone=0.0,
                 w_goal=1.0, w_term=8.0, w_collide=1.0e4, w_near=10.0,
                 band=0.3, w_head=3.0, w_w=0.2, w_smooth=3.0, seed=0):
        # obstacles: list of (cx, cy, r_eff)  -- r_eff already includes the margin
        self.obs = [tuple(float(v) for v in o) for o in obstacles]
        self.H, self.K, self.dt = int(horizon), int(num_samples), float(dt)
        self.v_max, self.v_min, self.w_max = v_max, v_min, w_max
        # This Go2 policy ignores forward commands below ~v_deadzone m/s. Modeling
        # it makes the rollout match reality: low-v samples make no progress, get
        # down-weighted, so MPPI commands a real speed (>=deadzone) or a clean stop.
        self.v_deadzone = float(v_deadzone)
        self.lam = lam
        self.sigma = np.array([sigma_v, sigma_w], dtype=float)
        self.gamma = gamma
        self.w_goal, self.w_term = w_goal, w_term
        self.w_collide, self.w_near, self.band = w_collide, w_near, band
        self.w_head, self.w_w, self.w_smooth = w_head, w_w, w_smooth
        self.rng = np.random.default_rng(seed)
        self.U = np.zeros((self.H, 2), dtype=float)   # nominal (v, omega) sequence
        self.last_u = np.zeros(2, dtype=float)        # last committed command (smoothness anchor)

    def reset(self):
        self.U[:] = 0.0
        self.last_u[:] = 0.0

    def set_obstacles(self, obstacles):
        self.obs = [tuple(float(v) for v in o) for o in obstacles]

    def _clamp(self, U):
        U[..., 0] = np.clip(U[..., 0], self.v_min, self.v_max)
        U[..., 1] = np.clip(U[..., 1], -self.w_max, self.w_max)
        return U

    def plan(self, x, y, theta, goal):
        """Return (v, omega) for the current tick; warm-starts internally."""
        H, K, dt = self.H, self.K, self.dt
        gx, gy = float(goal[0]), float(goal[1])

        # --- sample K noisy control sequences around the nominal ---
        eps = self.rng.normal(0.0, 1.0, size=(K, H, 2)) * self.sigma
        V = self._clamp(self.U[None] + eps)            # (K, H, 2)

        # --- roll out the unicycle, repairing each control with the CBF ---
        px = np.full(K, float(x)); py = np.full(K, float(y)); th = np.full(K, float(theta))
        cost = np.zeros(K)
        prev_v = np.full(K, self.last_u[0])   # smoothness anchored to last committed cmd
        prev_w = np.full(K, self.last_u[1])
        for t in range(H):
            v = V[:, t, 0]; w = V[:, t, 1]

            # heading-to-goal alignment (encourage pointing at the goal)
            hx = gx - px; hy = gy - py
            dn = np.hypot(hx, hy) + 1e-9
            align = (np.cos(th) * hx + np.sin(th) * hy) / dn      # in [-1, 1]
            cost += self.w_head * (1.0 - align)

            # CBF sample-repair: clip forward speed so this step stays safe
            cap = forward_speed_cap(px, py, th, self.obs, self.gamma)
            v = np.minimum(v, cap)
            V[:, t, 0] = v                                        # write back (biases the update)

            # smoothness: penalize control-rate (jerky commands -> hardware jitter)
            cost += self.w_smooth * ((v - prev_v) ** 2 + (w - prev_w) ** 2)
            prev_v, prev_w = v, w

            # advance unicycle (deadzone-aware: sub-threshold speed -> no motion)
            v_eff = np.where(v < self.v_deadzone, 0.0, v) if self.v_deadzone > 0 else v
            px = px + v_eff * np.cos(th) * dt
            py = py + v_eff * np.sin(th) * dt
            th = th + w * dt

            # running costs
            cost += self.w_goal * ((px - gx) ** 2 + (py - gy) ** 2)
            cost += self.w_w * (w * w)
            for (cx, cy, r_eff) in self.obs:
                d = np.hypot(px - cx, py - cy) - r_eff           # signed dist to enforced boundary
                cost += self.w_collide * (d < 0.0)               # inside -> huge
                cost += self.w_near * np.maximum(0.0, self.band - d)   # near -> soft

        # terminal goal cost
        cost += self.w_term * ((px - gx) ** 2 + (py - gy) ** 2)

        # --- importance weights and nominal update ---
        beta = cost.min()
        weights = np.exp(-(cost - beta) / self.lam)
        weights /= weights.sum() + 1e-9
        self.U = self.U + np.einsum("k,khc->hc", weights, V - self.U[None])
        self._clamp(self.U)

        u0 = self.U[0].copy()
        self.last_u = u0.copy()                 # anchor next plan's smoothness to this
        # warm start: shift the nominal forward one step, repeat the last control
        self.U[:-1] = self.U[1:]
        return float(u0[0]), float(u0[1])


# --------------------------------------------------------------------------- #
# Kinematic self-test (no MuJoCo): closed-loop A->B around one keep-out.       #
#   conda run -n go2_cbf python mppi_cbf.py                                    #
# --------------------------------------------------------------------------- #
def _self_test():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs-x", type=float, default=2.0)
    ap.add_argument("--obs-y", type=float, default=0.0)
    ap.add_argument("--obs-r", type=float, default=0.5)
    ap.add_argument("--margin", type=float, default=0.35)
    ap.add_argument("--goal-x", type=float, default=4.0)
    ap.add_argument("--goal-y", type=float, default=0.0)
    ap.add_argument("--goal-tol", type=float, default=0.2)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--samples", type=int, default=384)
    ap.add_argument("--horizon", type=int, default=45)
    ap.add_argument("--dt", type=float, default=0.15)
    ap.add_argument("--vmax", type=float, default=0.6)
    ap.add_argument("--lam", type=float, default=8.0)
    ap.add_argument("--sigma-v", type=float, default=0.3)
    ap.add_argument("--sigma-w", type=float, default=0.6)
    ap.add_argument("--w-head", type=float, default=3.0)
    ap.add_argument("--w-near", type=float, default=10.0)
    ap.add_argument("--band", type=float, default=0.3)
    ap.add_argument("--w-term", type=float, default=8.0)
    ap.add_argument("--w-goal", type=float, default=1.0)
    ap.add_argument("--plot", type=str, default=None)
    a = ap.parse_args()

    r_eff = a.obs_r + a.margin
    obstacles = [(a.obs_x, a.obs_y, r_eff)]
    planner = MPPICBFPlanner(obstacles, horizon=a.horizon, num_samples=a.samples,
                             dt=a.dt, v_max=a.vmax, lam=a.lam,
                             sigma_v=a.sigma_v, sigma_w=a.sigma_w,
                             w_head=a.w_head, w_near=a.w_near, band=a.band,
                             w_term=a.w_term, w_goal=a.w_goal, seed=0)
    goal = (a.goal_x, a.goal_y)

    x = y = th = 0.0
    dt = planner.dt
    xs, ys, ds = [], [], []
    reached = False
    for i in range(a.steps):
        dist = np.hypot(x - goal[0], y - goal[1])
        if dist < a.goal_tol:
            reached = True
            break
        v, w = planner.plan(x, y, th, goal)
        # "true" model == unicycle (validates planner + tuning, not sim2sim gap)
        x += v * np.cos(th) * dt
        y += v * np.sin(th) * dt
        th += w * dt
        xs.append(x); ys.append(y)
        ds.append(np.hypot(x - a.obs_x, y - a.obs_y) - a.obs_r)   # signed dist to DRAWN zone

    min_clear = min(ds) if ds else float("nan")
    final = np.hypot(x - goal[0], y - goal[1])
    print(f"steps={len(xs)}  final dist to goal={final:.3f}  "
          f"{'REACHED' if reached else 'NOT reached'}")
    print(f"min clearance to drawn zone (r={a.obs_r}) = {min_clear:+.3f} m  "
          f"({'SAFE' if min_clear >= 0 else 'COLLIDED'})")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.add_patch(plt.Circle((a.obs_x, a.obs_y), a.obs_r, color="tomato", alpha=0.5))
        ax.add_patch(plt.Circle((a.obs_x, a.obs_y), r_eff, color="tomato", fill=False, ls="--"))
        ax.plot(xs, ys, "b-", lw=2, label="MPPI-CBF path")
        ax.plot(0, 0, "go", label="start"); ax.plot(goal[0], goal[1], "g*", ms=16, label="goal")
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend()
        ax.set_title("MPPI-CBF kinematic self-test")
        fig.savefig(a.plot, dpi=120); print(f"saved {a.plot}")


if __name__ == "__main__":
    _self_test()
