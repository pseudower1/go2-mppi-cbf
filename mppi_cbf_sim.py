"""MPPI-CBF: autonomous point-A -> point-B navigation in MuJoCo with the trained Go2 policy.

Self-contained demo (no DDS, in-process). The MPPI-CBF planner (mppi_cbf.py) drives the
robot from start to --goal AROUND a virtual circular keep-out; the trained RL locomotion
policy is the low-level velocity tracker. The control loop replicates the go2_deploy
SimpleRLController exactly: joint state from NAMED sensors -> SDK order (FR,FL,RR,RL),
the sim-bridge PD law, 45-dim observation, and the action_scale / stand_pos / gains from
simple_rl_config.yaml.

EXTERNAL ASSETS (referenced by path, NOT copied into this folder):
  - policy : ~/go2_deploy/models/May23_18-28-23_simple_rl_genesis_ite-1.pt
             (override with env GO2_POLICY=/path/to/policy.pt)
  - scene  : ~/unitree_mujoco/unitree_robots/go2/scene_cbf.xml
             (flat floor + a red visual-only keep-out cylinder at (2,0); the scene
              includes go2.xml + its meshes, which is why it stays in the unitree repo)
Needs the `go2_cbf` conda env (python 3.10, numpy, mujoco 3.9, torch 2.x cpu, matplotlib,
imageio for --video).

Run (headless, drives (0,0)->(4,0) around the zone, saves a plot):
    conda run -n go2_cbf python mppi_cbf_sim.py
Watch live (needs a display):
    conda run -n go2_cbf python mppi_cbf_sim.py --viewer
Render a video / trace the planner:
    conda run -n go2_cbf python mppi_cbf_sim.py --video mppi_cbf_AtoB.mp4
    conda run -n go2_cbf python mppi_cbf_sim.py --mppi-debug
"""

import argparse
import os
import time

import numpy as np
import mujoco
import torch

from mppi_cbf import MPPICBFPlanner, forward_speed_cap

SCENE = os.path.expanduser("~/unitree_mujoco/unitree_robots/go2/scene_mppi.xml")

# Named multi-obstacle scenarios: (list of drawn (x,y,r), default goal). The planner
# enforces r+margin per obstacle; obstacles are drawn as scene overlays (flat scene).
PRESETS = {
    "single":  ([(2.0, 0.0, 0.5)], (4.0, 0.0)),
    "slalom":  ([(1.5, 0.7, 0.45), (3.0, -0.7, 0.45), (4.5, 0.7, 0.45)], (6.0, 0.0)),
    # weaving field: each obstacle offset so there's always a clear side (no tight
    # gaps to thread, which would stack both soft near-costs and trap the planner).
    "clutter": ([(1.7, 0.55, 0.45), (3.0, -0.6, 0.45), (4.3, 0.6, 0.45), (5.4, -0.45, 0.4)],
                (6.6, 0.0)),
    # maze: 4 staggered rows spanning y=-2.2..2.2 (a ~6 m wall -> can't just go
    # around). Brick-stagger so each row blocks the previous row's gaps -> the robot
    # must thread offset gates (corridor ~0.7 m, just above what this policy can pass).
    "maze": ([(2.4, -2.2, 0.4), (2.4, 0.0, 0.4), (2.4, 2.2, 0.4),
              (4.6, -1.1, 0.4), (4.6, 1.1, 0.4),
              (6.8, -2.2, 0.4), (6.8, 0.0, 0.4), (6.8, 2.2, 0.4),
              (9.0, -1.1, 0.4), (9.0, 1.1, 0.4)], (11.0, 0.0)),
    # gauntlet: tighter + asymmetric. Rows ~1.5 m apart (vs maze's 2.2 -> less room
    # to reposition between gates), irregular gap positions (alternating low/high by
    # uneven amounts) and mixed radii. Corridors ~0.65 m.
    "gauntlet": ([(2.0, 0.5, 0.42), (2.0, -1.7, 0.4), (2.0, 2.5, 0.4),
                  (3.5, -0.7, 0.4), (3.5, 1.6, 0.45), (3.5, -2.6, 0.4),
                  (5.0, 0.6, 0.4), (5.0, -1.6, 0.42), (5.0, 2.6, 0.4),
                  (6.5, -0.6, 0.4), (6.5, 1.7, 0.4),
                  (8.0, 0.7, 0.45), (8.0, -1.5, 0.4)], (9.8, 0.0)),
}


def resolve_obstacles(args):
    """Return (drawn_obstacles, default_goal) from --obstacles | --preset | single --obs-*."""
    if args.obstacles:
        obs = []
        for trip in args.obstacles.split():
            cx, cy, r = (float(s) for s in trip.split(","))
            obs.append((cx, cy, r))
        return obs, (4.0, 0.0)
    if args.preset:
        return PRESETS[args.preset]
    return [(args.obs_x, args.obs_y, args.obs_r)], (4.0, 0.0)
POLICY = os.environ.get("GO2_POLICY", os.path.expanduser(
    "~/go2_deploy/models/May23_18-28-23_simple_rl_genesis_ite-1.pt"))

# ---- from simple_rl_config.yaml ----
CTRL_DT = 0.02
STAND_KP, STAND_KD = 60.0, 5.0
CTRL_KP, CTRL_KD = 20.0, 0.5
ACTION_SCALE = 0.25
LIN_VEL_SCALE, ANG_VEL_SCALE = 1.0, 0.25
DOF_POS_SCALE, DOF_VEL_SCALE = 1.0, 0.05
NUM_OBS = 45
STAND_POS = np.array([0.0, 0.8, -1.5] * 4, dtype=np.float64)  # per-leg (hip,thigh,calf)

# joint sensors in SDK order (matches actuator/ctrl order)
LEGS = ["FR", "FL", "RR", "RL"]
JOINTS = ["hip", "thigh", "calf"]
QPOS_SENSORS = [f"{l}_{j}_pos" for l in LEGS for j in JOINTS]
QVEL_SENSORS = [f"{l}_{j}_vel" for l in LEGS for j in JOINTS]


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rot_vec_by_quat(q, v):
    """Active rotation of v by quaternion q=[w,x,y,z]."""
    w, u = q[0], q[1:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def add_zone_geom(scene, center, radius, height=0.6, rgba=(1.0, 0.2, 0.2, 0.35)):
    """Draw a translucent cylinder (keep-out obstacle)."""
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([radius, height / 2, 0.0]),
        np.array([center[0], center[1], height / 2]),
        np.eye(3).flatten(),
        np.array(rgba, dtype=np.float32))
    scene.ngeom += 1


def add_goal_geom(scene, goal, r=0.12):
    """Draw the goal as a green sphere."""
    if goal is None or scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([r, r, r]),
        np.array([goal[0], goal[1], r]), np.eye(3).flatten(),
        np.array([0.1, 0.9, 0.2, 0.9], dtype=np.float32))
    scene.ngeom += 1


class Deployer:
    """In-process replica of the go2_deploy RL controller, on MuJoCo."""

    def __init__(self, scene_path=SCENE):
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.decim = max(1, round(CTRL_DT / self.model.opt.timestep))

        adr = lambda name: self.model.sensor(name).adr[0]
        self.qpos_adr = np.array([adr(n) for n in QPOS_SENSORS])
        self.qvel_adr = np.array([adr(n) for n in QVEL_SENSORS])
        self.quat_adr = adr("imu_quat")
        self.gyro_adr = adr("imu_gyro")
        self.fvel_adr = adr("frame_vel")

        self.policy = torch.jit.load(POLICY, map_location="cpu").eval()
        self.actions = np.zeros(12)

    # --- sensor reads (SDK order) ---
    def joint_pos(self):
        return self.data.sensordata[self.qpos_adr]

    def joint_vel(self):
        return self.data.sensordata[self.qvel_adr]

    def base_quat(self):
        return self.data.sensordata[self.quat_adr:self.quat_adr + 4].copy()

    def base_gyro(self):
        return self.data.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()

    def projected_gravity(self):
        return rot_vec_by_quat(quat_conj(self.base_quat()), np.array([0, 0, -1.0]))

    def base_xy(self):
        return self.data.qpos[0:2].copy()

    def world_vel_xy(self):
        return self.data.sensordata[self.fvel_adr:self.fvel_adr + 2].copy()

    def base_z(self):
        return float(self.data.qpos[2])

    def yaw(self):
        h = rot_vec_by_quat(self.base_quat(), np.array([1.0, 0, 0]))
        return np.arctan2(h[1], h[0])

    # --- low level ---
    def apply_pd(self, q_des, kp, kd):
        tau = kp * (q_des - self.joint_pos()) + kd * (0.0 - self.joint_vel())
        self.data.ctrl[:] = tau

    def step_physics(self):
        for _ in range(self.decim):
            mujoco.mj_step(self.model, self.data)

    def reset_to_stand(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)  # 'home'
        self.data.qpos[2] = 0.33
        self.data.qpos[7:19] = STAND_POS
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def policy_step(self, cmd):
        """cmd = (vx_body, vy_body, wz). Returns jpos_des, runs one control tick."""
        obs = np.zeros(NUM_OBS, dtype=np.float32)
        obs[0] = cmd[0] * LIN_VEL_SCALE
        obs[1] = cmd[1] * LIN_VEL_SCALE
        obs[2] = cmd[2] * ANG_VEL_SCALE
        obs[3:6] = self.projected_gravity()
        obs[6:9] = self.base_gyro() * ANG_VEL_SCALE
        obs[9:21] = (self.joint_pos() - STAND_POS) * DOF_POS_SCALE
        obs[21:33] = self.joint_vel() * DOF_VEL_SCALE
        obs[33:45] = self.actions
        with torch.no_grad():
            out = self.policy(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
        self.actions = out
        jpos_des = out * ACTION_SCALE + STAND_POS
        self.apply_pd(jpos_des, CTRL_KP, CTRL_KD)
        self.step_physics()
        return jpos_des


def run(args):
    scene_path = args.scene if args.scene else SCENE
    dep = Deployer(scene_path)
    print(f"timestep={dep.model.opt.timestep}  decimation={dep.decim}  "
          f"control={1/CTRL_DT:.0f} Hz   scene={os.path.basename(scene_path)}")

    # Obstacle set. CBF protects the base POINT, so each enforced radius is inflated
    # by the robot bounding radius (margin) to keep the whole body out of the drawn zone.
    obs_draw, default_goal = resolve_obstacles(args)
    obs_enf = [(cx, cy, r + args.margin) for (cx, cy, r) in obs_draw]
    if args.goal_x is not None and args.goal_y is not None:
        goal = np.array([args.goal_x, args.goal_y], dtype=float)
    else:
        goal = np.array(default_goal, dtype=float)

    planner = MPPICBFPlanner(
        obs_enf,
        horizon=args.mppi_horizon, num_samples=args.mppi_samples, dt=args.mppi_dt,
        v_max=args.vdes, w_max=args.wmax, lam=args.mppi_lambda,
        sigma_v=args.mppi_sigma_v, sigma_w=args.mppi_sigma_w, gamma=args.gamma,
        v_deadzone=args.mppi_deadzone, w_near=args.mppi_w_near, band=args.mppi_band,
        w_smooth=args.mppi_w_smooth, w_head=args.mppi_w_head, seed=0)
    print(f"MPPI: K={args.mppi_samples} H={args.mppi_horizon} dt={args.mppi_dt} "
          f"lookahead={args.vdes*args.mppi_horizon*args.mppi_dt:.2f}m "
          f"replan_every={args.mppi_replan_every} ticks  smooth={args.smooth}  "
          f"obstacles={len(obs_enf)}  goal={tuple(goal)}")
    mppi_cmd = [0.0, 0.0]
    cmd_filt = [0.0, 0.0]   # EMA-smoothed (v, omega) actually sent to the policy

    dep.reset_to_stand()
    for _ in range(args.settle_steps):       # settle: hold stand pose with stiff gains
        dep.apply_pd(STAND_POS, STAND_KP, STAND_KD)
        dep.step_physics()
    print(f"settled: base_z={dep.base_z():.3f}  xy={dep.base_xy()}")

    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(dep.model, dep.data)
        for (cx, cy, r) in obs_draw:
            add_zone_geom(viewer.user_scn, (cx, cy), r)
        add_goal_geom(viewer.user_scn, goal)

    renderer = cam = frames = None
    if args.video:
        renderer = mujoco.Renderer(dep.model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = dep.model.body("base_link").id
        cam.distance, cam.elevation, cam.azimuth = 3.6, -35, 90
        frames = []
        render_every = max(1, round((1 / CTRL_DT) / args.fps))

    log = {k: [] for k in
           ("t", "x", "y", "z", "h", "cmd_des", "cmd_safe", "w", "active", "yaw")}
    n = int(args.duration / CTRL_DT)
    # real-time pacing: sleep so each control tick takes CTRL_DT of wall-clock time
    # (absolute schedule -> no drift accumulation). Only when watching the viewer.
    wall_start = time.perf_counter() if (args.viewer and args.realtime) else None
    for i in range(n):
        p = dep.base_xy()
        theta = dep.yaw()

        v = dep.world_vel_xy()
        speed = np.linalg.norm(v)
        d_hat = v / speed if speed > 0.15 else np.array([np.cos(theta), np.sin(theta)])

        # MPPI-CBF: replan every mppi_replan_every ticks; hold the command between
        # replans (the RL policy tracks it). The CBF biases the sampling INSIDE
        # planner.plan(); here we add the OUTPUT GUARD -- re-cap forward speed by the
        # same forward-speed CBF using the robot's MEASURED motion direction, so
        # safety holds even under the policy's lateral veer (model mismatch).
        dist = float(np.hypot(p[0] - goal[0], p[1] - goal[1]))
        if i % args.mppi_replan_every == 0:
            mppi_cmd[0], mppi_cmd[1] = planner.plan(p[0], p[1], theta, goal)
        v_cmd, w_cmd = mppi_cmd

        # EMA output smoothing: ramp the held command instead of jumping at each
        # replan (cuts hardware jitter). Then the CBF output-guard caps the SMOOTHED
        # speed, so safety is preserved after smoothing.
        a = args.smooth
        cmd_filt[0] = a * cmd_filt[0] + (1.0 - a) * v_cmd
        cmd_filt[1] = a * cmd_filt[1] + (1.0 - a) * w_cmd
        v_sm, w_sm = cmd_filt

        cap = float(forward_speed_cap(
            np.array([p[0]]), np.array([p[1]]), np.array([[d_hat[0], d_hat[1]]]),
            obs_enf, args.gamma, use_dhat=True)[0]) if args.cbf else np.inf
        v_safe = min(v_sm, cap)
        if dist < args.goal_tol:
            v_safe, w_sm = 0.0, 0.0
        cmd = (v_safe, 0.0, w_sm)
        h = min((p[0] - cx) ** 2 + (p[1] - cy) ** 2 - re ** 2 for (cx, cy, re) in obs_enf)
        active = v_safe < v_sm - 1e-6
        if args.mppi_debug and i % 50 == 0:
            print(f"  t={i*CTRL_DT:5.1f} p=({p[0]:5.2f},{p[1]:5.2f}) th={theta:+.2f} "
                  f"dist={dist:.2f} v_cmd={v_cmd:.2f} v_safe={v_safe:.2f} w={w_sm:+.2f} "
                  f"actual_spd={speed:.2f}")

        dep.policy_step(cmd)

        log["t"].append(i * CTRL_DT)
        log["x"].append(p[0]); log["y"].append(p[1]); log["z"].append(dep.base_z())
        log["h"].append(h); log["yaw"].append(theta)
        log["cmd_des"].append(v_cmd)
        log["cmd_safe"].append(v_safe)
        log["w"].append(w_sm)
        log["active"].append(active)

        if dep.base_z() < 0.15:
            print(f"!! robot fell at t={i*CTRL_DT:.2f}s — policy/obs mismatch?")
            break
        if dist < args.goal_tol:
            print(f"reached goal at t={i*CTRL_DT:.2f}s")
            # keep stepping a few ticks to settle, then stop
            for _ in range(25):
                dep.policy_step((0.0, 0.0, 0.0))
            break
        if viewer is not None:
            viewer.sync()
        if renderer is not None and i % render_every == 0:
            renderer.update_scene(dep.data, cam)
            for (cx, cy, r) in obs_draw:
                add_zone_geom(renderer.scene, (cx, cy), r)
            add_goal_geom(renderer.scene, goal)
            frames.append(renderer.render())
        if wall_start is not None:
            dt_sleep = wall_start + (i + 1) * CTRL_DT - time.perf_counter()
            if dt_sleep > 0:
                time.sleep(dt_sleep)

    if viewer is not None:
        viewer.close()
    if renderer is not None:
        import imageio
        imageio.mimsave(args.video, frames, fps=args.fps)
        renderer.close()
        print(f"saved {args.video}  ({len(frames)} frames)")

    hs = np.array(log["h"])
    print(f"steps={len(log['t'])}  final xy=({log['x'][-1]:.2f},{log['y'][-1]:.2f})"
          f"  base_z_final={log['z'][-1]:.3f}")
    print(f"min h(t) = {hs.min():.4f}   ({'SAFE' if hs.min() >= 0 else 'VIOLATED'})")
    print(f"output guard active on {sum(log['active'])}/{len(log['active'])} steps")
    # command jitter = mean |Δcmd| per control step of the executed (v, omega).
    # Per-step (not per-second) so it doesn't depend on how long the run took.
    vexec = np.array(log["cmd_safe"]); wexec = np.array(log["w"])
    jit_v = float(np.abs(np.diff(vexec)).mean()) if len(vexec) > 1 else 0.0
    jit_w = float(np.abs(np.diff(wexec)).mean()) if len(wexec) > 1 else 0.0
    print(f"command jitter (mean |delta| per step): v={jit_v:.4f}  omega={jit_w:.4f}  (lower=smoother)")
    d_goal = np.hypot(log['x'][-1] - goal[0], log['y'][-1] - goal[1])
    print(f"distance to goal = {d_goal:.3f} m  "
          f"({'REACHED' if d_goal < args.goal_tol + 0.05 else 'not reached'})")
    plot(log, obs_draw, obs_enf, args, goal)


def plot(log, obs_draw, obs_enf, args, goal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array(log["t"])
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    a = ax[0, 0]
    for j, ((cx, cy, r), (_, _, re)) in enumerate(zip(obs_draw, obs_enf)):
        a.add_patch(plt.Circle((cx, cy), r, color="tomato", alpha=0.4,
                               label="keep-out" if j == 0 else None))
        a.add_patch(plt.Circle((cx, cy), re, color="tomato", fill=False, ls="--",
                               alpha=0.6, label="enforced (+margin)" if j == 0 else None))
    a.plot(goal[0], goal[1], "g*", ms=16, label="goal")
    a.plot(log["x"], log["y"], "b-", lw=2, label="body path")
    a.plot(log["x"][0], log["y"][0], "go", label="start")
    a.set_aspect("equal"); a.grid(alpha=0.3); a.legend(fontsize=8)
    a.set_title("MPPI-CBF top-down path (autonomous A->B)")
    a.set_xlabel("x [m]"); a.set_ylabel("y [m]")

    a = ax[0, 1]
    a.plot(t, log["h"], "b-", lw=2); a.axhline(0, color="r", ls="--")
    a.set_title("Barrier h(t)"); a.set_xlabel("t [s]"); a.set_ylabel("h"); a.grid(alpha=0.3)

    a = ax[1, 0]
    a.plot(t, log["cmd_des"], "k--", label="v planned (MPPI)")
    a.plot(t, log["cmd_safe"], "b-", lw=2, label="v executed (guard)")
    a.set_title("Forward-speed command"); a.set_xlabel("t [s]")
    a.set_ylabel("[m/s]"); a.legend(fontsize=8); a.grid(alpha=0.3)

    a = ax[1, 1]
    a.plot(t, log["z"], "b-"); a.axhline(0.15, color="r", ls="--", label="fall thresh")
    a.set_title("Base height (upright check)"); a.set_xlabel("t [s]")
    a.set_ylabel("z [m]"); a.legend(fontsize=8); a.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.plot, dpi=120)
    print(f"saved {args.plot}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--viewer", action="store_true")
    p.add_argument("--no-realtime", dest="realtime", action="store_false",
                   help="with --viewer, run as fast as possible instead of wall-clock real time")
    p.add_argument("--no-cbf", dest="cbf", action="store_false",
                   help="disable the output-guard CBF cap (planner sample-repair still on)")
    p.add_argument("--scene", type=str, default=None, help="override MuJoCo scene xml")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--vdes", type=float, default=0.6, help="planner v_max")
    p.add_argument("--wmax", type=float, default=1.0, help="planner yaw-rate max")
    # virtual keep-out(s): one of --obstacles / --preset / single --obs-*
    p.add_argument("--obstacles", type=str, default=None,
                   help='space-separated "x,y,r" triples, e.g. "1.5,0.7,0.45 3,-0.7,0.45"')
    p.add_argument("--preset", choices=sorted(PRESETS), default=None,
                   help="named multi-obstacle scenario (single/slalom/clutter)")
    p.add_argument("--obs-x", type=float, default=2.0)
    p.add_argument("--obs-y", type=float, default=0.0)
    p.add_argument("--obs-r", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.35,
                   help="robot bounding radius added to enforced keep-out")
    # start->goal (start comes from the scene 'home' keyframe, ~origin facing +x).
    # If goal not given, the preset's goal is used.
    p.add_argument("--goal-x", type=float, default=None)
    p.add_argument("--goal-y", type=float, default=None)
    p.add_argument("--goal-tol", type=float, default=0.30,
                   help="arrival radius; >= ~0.3 avoids the policy deadzone stalling the last creep")
    p.add_argument("--smooth", type=float, default=0.5,
                   help="EMA output smoothing factor in [0,1); higher=smoother (0=off)")
    p.add_argument("--duration", type=float, default=45.0)
    p.add_argument("--settle-steps", type=int, default=100)
    p.add_argument("--video", type=str, default=None, help="output mp4 path")
    p.add_argument("--plot", type=str, default="mppi_cbf.png", help="output plot png")
    p.add_argument("--fps", type=int, default=25)
    # MPPI hyperparameters (tuned + validated; see README)
    p.add_argument("--mppi-samples", type=int, default=1024)
    p.add_argument("--mppi-horizon", type=int, default=45)
    p.add_argument("--mppi-dt", type=float, default=0.15)
    p.add_argument("--mppi-lambda", type=float, default=8.0)
    p.add_argument("--mppi-sigma-v", type=float, default=0.3)
    p.add_argument("--mppi-sigma-w", type=float, default=0.6)
    p.add_argument("--mppi-replan-every", type=int, default=7)
    p.add_argument("--mppi-deadzone", type=float, default=0.5,
                   help="policy forward-speed deadzone modeled in the rollout")
    p.add_argument("--mppi-w-near", type=float, default=10.0)
    p.add_argument("--mppi-band", type=float, default=0.3)
    p.add_argument("--mppi-w-smooth", type=float, default=3.0,
                   help="control-rate penalty inside the rollout (smoother plans)")
    p.add_argument("--mppi-w-head", type=float, default=1.0,
                   help="heading-to-goal cost; lower lets it turn away to escape deadlocks")
    p.add_argument("--mppi-debug", action="store_true", help="print MPPI cmd trace")
    p.set_defaults(cbf=True, realtime=True)
    run(p.parse_args())
