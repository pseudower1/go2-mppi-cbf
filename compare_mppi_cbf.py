"""Side-by-side comparison video for the CBF-MPPI paper.

LEFT  = plain MPPI (the planner has NO barrier) -> drives straight THROUGH the
        keep-out (FAILS the safety constraint).
RIGHT = MPPI-CBF (ours) -> the CBF biases the sampling so it arcs AROUND the
        keep-out and reaches the goal (stays safe).

Same scenario, same trained policy, run in lockstep. Fixed overhead camera with a
trajectory trail so the through-vs-around difference is obvious. One mp4 out.

  conda run -n go2_cbf python compare_mppi_cbf.py [--video out.mp4] [--duration 18]
"""
import argparse
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

from mppi_cbf_sim import (Deployer, add_zone_geom, add_goal_geom,
                          STAND_POS, STAND_KP, STAND_KD, CTRL_DT, SCENE)
from mppi_cbf import MPPICBFPlanner, forward_speed_cap

# ---- scenario (obstacle squarely between start and goal) ----
OBS = (2.0, 0.2, 0.5)                 # drawn obstacle (x, y, radius)
MARGIN = 0.35
R_EFF = OBS[2] + MARGIN
GOAL = np.array([4.0, 0.0])
GOAL_TOL = 0.25
# ---- MPPI hyperparameters (validated defaults) ----
K, H, DT = 512, 45, 0.15
LAM, SV, SW, GAMMA, VDES, WMAX = 8.0, 0.3, 0.6, 2.0, 0.6, 1.0
DEADZONE, WNEAR, BAND, WHEAD, WSMOOTH = 0.5, 10.0, 0.3, 1.0, 3.0
SMOOTH, REPLAN = 0.5, 7
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


class Runner:
    """One robot: a Deployer + an MPPI planner. CBF on -> planner knows the obstacle
    and the output is guarded; CBF off -> planner gets NO obstacle (pure MPPI)."""

    def __init__(self, use_cbf):
        self.dep = Deployer(SCENE)
        self.use_cbf = use_cbf
        obstacles = [(OBS[0], OBS[1], R_EFF)] if use_cbf else []
        self.planner = MPPICBFPlanner(
            obstacles, horizon=H, num_samples=K, dt=DT, v_max=VDES, w_max=WMAX,
            lam=LAM, sigma_v=SV, sigma_w=SW, gamma=GAMMA, v_deadzone=DEADZONE,
            w_near=WNEAR, band=BAND, w_smooth=WSMOOTH, w_head=WHEAD, seed=0)
        self.mppi_cmd = [0.0, 0.0]
        self.filt = [0.0, 0.0]
        self.tick = 0
        self.trail = []
        self.dep.reset_to_stand()
        for _ in range(100):
            self.dep.apply_pd(STAND_POS, STAND_KP, STAND_KD)
            self.dep.step_physics()

    def step(self):
        d = self.dep
        p = d.base_xy(); th = d.yaw()
        v = d.world_vel_xy(); sp = np.linalg.norm(v)
        dh = v / sp if sp > 0.15 else np.array([np.cos(th), np.sin(th)])
        dist = float(np.hypot(p[0] - GOAL[0], p[1] - GOAL[1]))
        if self.tick % REPLAN == 0:
            self.mppi_cmd[0], self.mppi_cmd[1] = self.planner.plan(p[0], p[1], th, GOAL)
        self.tick += 1
        vc, wc = self.mppi_cmd
        self.filt[0] = SMOOTH * self.filt[0] + (1 - SMOOTH) * vc
        self.filt[1] = SMOOTH * self.filt[1] + (1 - SMOOTH) * wc
        vs, ws = self.filt
        if self.use_cbf:
            cap = float(forward_speed_cap(
                np.array([p[0]]), np.array([p[1]]), np.array([[dh[0], dh[1]]]),
                [(OBS[0], OBS[1], R_EFF)], GAMMA, use_dhat=True)[0])
            vs = min(vs, cap)
        if dist < GOAL_TOL:
            vs, ws = 0.0, 0.0
        d.policy_step((vs, 0.0, ws))
        self.trail.append((float(p[0]), float(p[1])))
        # signed distance of the body to the DRAWN keep-out surface (<0 = inside it)
        clear = float(np.hypot(p[0] - OBS[0], p[1] - OBS[1]) - OBS[2])
        return clear


def make_cam():
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [1.9, 0.0, 0.15]
    cam.distance, cam.elevation, cam.azimuth = 4.8, -42, 90
    return cam


def draw_trail(scene, trail, color):
    for (tx, ty) in trail[-450::4]:           # last ~450 pts, subsampled
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.045, 0, 0]),
                            np.array([tx, ty, 0.04]), np.eye(3).flatten(),
                            np.array(color, dtype=np.float32))
        scene.ngeom += 1


def render(runner, renderer, cam):
    renderer.update_scene(runner.dep.data, cam)
    s = renderer.scene
    add_zone_geom(s, (OBS[0], OBS[1]), OBS[2])        # red keep-out
    add_goal_geom(s, GOAL)                             # green goal
    color = [0.2, 0.85, 0.2, 1.0] if runner.use_cbf else [0.95, 0.2, 0.2, 1.0]
    draw_trail(s, runner.trail, color)
    return renderer.render()


def label(panel, title, status, status_ok):
    """Overlay a title + status bar on a panel (numpy HxWx3)."""
    img = Image.fromarray(panel)
    dr = ImageDraw.Draw(img)
    W = img.width
    f_big = ImageFont.truetype(FONT, 26)
    f_sm = ImageFont.truetype(FONT, 22)
    dr.rectangle([0, 0, W, 38], fill=(20, 20, 20))
    dr.text((10, 6), title, font=f_big, fill=(255, 255, 255))
    col = (90, 230, 90) if status_ok else (255, 80, 80)
    dr.rectangle([0, img.height - 34, W, img.height], fill=(20, 20, 20))
    dr.text((10, img.height - 30), status, font=f_sm, fill=col)
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="cbfmppi_sidebyside.mp4")
    ap.add_argument("--duration", type=float, default=18.0)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()

    plain = Runner(use_cbf=False)
    cbf = Runner(use_cbf=True)
    rend_a = mujoco.Renderer(plain.dep.model, 480, 600, max_geom=4000)
    rend_b = mujoco.Renderer(cbf.dep.model, 480, 600, max_geom=4000)
    cam = make_cam()

    n = int(args.duration / CTRL_DT)
    render_every = max(1, round((1 / CTRL_DT) / args.fps))
    frames = []
    print(f"running {n} ticks ({args.duration}s), obstacle {OBS}, goal {tuple(GOAL)}")
    for i in range(n):
        clr_a = plain.step()
        clr_b = cbf.step()
        if i % render_every == 0:
            fa = render(plain, rend_a, cam)
            fb = render(cbf, rend_b, cam)
            fa = label(fa, "Plain MPPI", f"body clear: {clr_a:+.2f} m"
                       + ("   <- ENTERED KEEP-OUT" if clr_a < 0 else ""), clr_a >= 0)
            fb = label(fb, "MPPI-CBF (ours)", f"body clear: {clr_b:+.2f} m", clr_b >= 0)
            combo = np.concatenate([fa, fb], axis=1)
            frames.append(combo)

    import imageio
    imageio.mimsave(args.video, frames, fps=args.fps)
    print(f"saved {args.video}  ({len(frames)} frames, {len(frames)/args.fps:.1f}s)")
    # report the headline numbers
    ca = min(np.hypot(np.array([t[0] for t in plain.trail]) - OBS[0],
                      np.array([t[1] for t in plain.trail]) - OBS[1]) - OBS[2])
    cb = min(np.hypot(np.array([t[0] for t in cbf.trail]) - OBS[0],
                      np.array([t[1] for t in cbf.trail]) - OBS[1]) - OBS[2])
    print(f"plain MPPI  min body-clearance to keep-out: {ca:+.3f} m  ({'VIOLATED' if ca < 0 else 'ok'})")
    print(f"MPPI-CBF    min body-clearance to keep-out: {cb:+.3f} m  ({'VIOLATED' if cb < 0 else 'SAFE'})")


if __name__ == "__main__":
    main()
