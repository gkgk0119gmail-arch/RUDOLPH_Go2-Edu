"""HiPAN low-level locomotion teacher (arXiv 2604.26504, Sec. IV-B, Tables I and III) on our Go2 + XT16 + D435i.

Command c = [vx, vy, wz, h, roll]: h = base height above the ground under the trunk, roll in the world frame.
Teacher input (privileged, PPO):
  * ``policy`` (1D): proprioception o_p = [q, qd, foot positions (body frame), foot contacts, roll/pitch, w, a_{t-1}],
    command c, motion state x_m = [v_B, h, roll], domain parameters (payload, CoM offset, friction, motor gain scale)
  * ``heightmap`` (2D, CNN encoder): terrain heights on x, y in [-2, 2] m at 0.1 m (41 x 41) around the robot
Student (scripts/distill_hipan_low.py) sees only the proprioceptive part (``student`` group, 50-step history).

Deviations from the paper (not specified there, or differences of our robot):
  * height range 0.12-0.36 m (paper 0.1-0.4 on a Go1); roll and velocity ranges grow from a small start to the paper's
    range with a simple grid-adaptive curriculum (Margolis et al.) driven by posture tracking
  * friction is sampled per shape (Isaac Lab buckets); the teacher sees the mean of its robot
  * motor torque scale is approximated by scaling PD stiffness and damping
  * total reward clipped at 0 per step (legged_gym convention), penalty weights ramp from 10 % to 100 % over the
    first 1,500 iterations, initial action std 0.5: without these the penalty-heavy Table III gives no learning signal
  * the payload is our measured sensor payload (1.025 kg) + random extra 0-3 kg (paper: payload 0-3 kg)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors.ray_caster import RayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply_inverse
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.core.velocity.config.go2.rough_env_cfg import UnitreeGo2RoughEnvCfg

from .crouch import GO2_XT16_USD, PAYLOAD, BodyHeightCommandCfg, body_height

HMAP = dict(size=4.0, res=0.1)  # x, y in [-2, 2] m
N_HMAP = int(round(HMAP["size"] / HMAP["res"])) + 1
FEET = ".*_foot"
KP_NOMINAL = 25.0  # UNITREE_GO2_CFG DC motor stiffness


# --------------------------------------------------------------------------------------------- helpers
def roll_world(env, asset_name: str = "robot") -> torch.Tensor:
    r, _, _ = euler_xyz_from_quat(env.scene[asset_name].data.root_quat_w.torch)
    return r


def roll_pitch(env, asset_name: str = "robot") -> torch.Tensor:
    r, p, _ = euler_xyz_from_quat(env.scene[asset_name].data.root_quat_w.torch)
    return torch.stack([r, p], 1)


def feet_pos_b(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    d = env.scene[asset_cfg.name].data
    rel = d.body_pos_w.torch[:, asset_cfg.body_ids] - d.root_pos_w.torch[:, None]
    q = d.root_quat_w.torch[:, None].expand(-1, rel.shape[1], -1)
    return quat_apply_inverse(q.reshape(-1, 4), rel.reshape(-1, 3)).reshape(rel.shape[0], -1)


def feet_contact(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    f = env.scene[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    return (f.norm(dim=-1) > 1.0).float()


def motion_state(env) -> torch.Tensor:
    """x_m = [v_B (3), h, roll]: privileged for the teacher, estimated by the student."""
    v = env.scene["robot"].data.root_lin_vel_b.torch
    return torch.cat([v, body_height(env)[:, None], roll_world(env)[:, None]], 1)


def domain_params(env) -> torch.Tensor:
    """[base mass, base CoM (3), friction, motor gain scale (12)] as seen by the simulator."""
    r = env.scene["robot"]
    b = r.body_names.index("base")
    from isaaclab.actuators.newton import read_group_parameter

    coll = r.actuators
    native = getattr(coll, "_native_group_names", set())
    k = torch.cat([(read_group_parameter(coll, n, "controller", "kp") if n in native else a.stiffness)
                   .reshape(env.num_envs, -1).to(env.device) for n, a in coll.items()], 1) / KP_NOMINAL
    fr = getattr(env, "_hipan_friction", torch.zeros(env.num_envs, device=env.device))
    return torch.cat([r.data.body_mass.torch[:, b:b + 1], r.data.body_com_pose_b.torch[:, b, :3], fr[:, None], k], 1)


def heightmap(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """[N, 1, 41, 41] terrain height relative to the base, clipped to [-1, 1] m."""
    s = env.scene.sensors[sensor_cfg.name]
    h = s.data.ray_hits_w.torch[..., 2] - env.scene["robot"].data.root_pos_w.torch[:, 2:3]
    h = torch.nan_to_num(h, nan=-1.0, posinf=-1.0, neginf=-1.0).clamp(-1.0, 1.0)
    return h.reshape(-1, 1, N_HMAP, N_HMAP)


# --------------------------------------------------------------------------------------------- commands
class RollCommand(CommandTerm):
    """World-frame roll target, uniform in [-r, r]; r is set by the curriculum."""

    cfg: RollCommandCfg

    def __init__(self, cfg: RollCommandCfg, env):
        super().__init__(cfg, env)
        self._env = env
        self.r = cfg.start
        self.target = torch.zeros(self.num_envs, 1, device=self.device)
        self.err = 1.0
        self.metrics["error_rad"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.target

    def _resample_command(self, env_ids):
        env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        t = torch.empty(len(env_ids), device=self.device).uniform_(-self.r, self.r)
        level = torch.rand(len(env_ids), device=self.device) < self.cfg.rel_level_envs
        self.target[env_ids, 0] = torch.where(level, torch.zeros_like(t), t)

    def _update_command(self):
        pass

    def _update_metrics(self):
        e = (roll_world(self._env) - self.target[:, 0]).abs()
        self.metrics["error_rad"] = e
        ok = self._env.episode_length_buf > 50
        if ok.any():
            m = float(e[ok].mean())
            self.err = m if self.err >= 1.0 else 0.99 * self.err + 0.01 * m


@configclass
class RollCommandCfg(CommandTermCfg):
    class_type: type = RollCommand
    start: float = 0.3
    full: float = 1.0
    rel_level_envs: float = 0.3


def grid_adaptive(env, env_ids, v_start, v_full, h_err: float, r_err: float, step: float, min_steps: int):
    """Grow velocity and roll ranges from ``start`` to ``full`` while height and roll are tracked well."""
    st = env.__dict__.setdefault("_hipan_cur", {"level": 0.0, "since": 0})
    st["since"] += 1
    h = env.command_manager.get_term("base_height")
    r = env.command_manager.get_term("base_roll")
    if st["since"] >= min_steps and h._err < h_err and r.err < r_err and st["level"] < 1.0:
        st["level"] = min(1.0, st["level"] + step)
        st["since"] = 0
        h._err = r.err = 1.0
    a = st["level"]
    v = env.command_manager.get_term("base_velocity").cfg.ranges
    v.lin_vel_x, v.lin_vel_y, v.ang_vel_z = (
        tuple(s + a * (f - s) for s, f in zip(v_start[i], v_full[i])) for i in range(3))
    r.r = r.cfg.start + a * (r.cfg.full - r.cfg.start)
    return torch.tensor(a)


def penalty_ramp(env, env_ids, start: float, steps: int):
    """Scale every negative reward weight from ``start`` to 1 over ``steps`` environment steps."""
    rm = env.reward_manager
    base = env.__dict__.setdefault("_hipan_w0", {n: rm.get_term_cfg(n).weight for n in rm.active_terms})
    f = min(1.0, start + (1.0 - start) * env.common_step_counter / steps)
    for n, w in base.items():
        if w < 0:
            rm.get_term_cfg(n).weight = w * f
    return torch.tensor(f)


# --------------------------------------------------------------------------------------------- events
def add_payload_random(env, env_ids, asset_cfg: SceneEntityCfg, mass, com, inertia, extra_range):
    """Exact sensor payload + a random extra point mass at the base CoM (paper: payload 0-3 kg)."""
    a = env.scene[asset_cfg.name]
    b = asset_cfg.body_ids
    ids = torch.arange(env.num_envs, device=env.device)
    m0 = a.data.body_mass.torch[:, b].clone()
    pose0 = a.data.body_com_pose_b.torch[:, b].clone()
    I0 = a.data.body_inertia.torch[:, b].clone().reshape(-1, 1, 3, 3)
    c0 = pose0[..., :3]
    cp = torch.tensor(com, device=m0.device, dtype=m0.dtype).expand_as(c0)
    me = torch.empty_like(m0).uniform_(*extra_range)
    ms = torch.full_like(m0, mass)
    m = m0 + ms + me
    c = (m0[..., None] * c0 + ms[..., None] * cp + me[..., None] * c0) / m[..., None]

    def shift(mm, d):
        eye = torch.eye(3, device=d.device)
        return mm[..., None, None] * ((d * d).sum(-1)[..., None, None] * eye - d[..., :, None] * d[..., None, :])

    Ip = torch.tensor(inertia, device=m0.device, dtype=m0.dtype)
    I = I0 + shift(m0, c0 - c) + Ip + shift(ms, cp - c) + shift(me, c0 - c)
    pose0[..., :3] = c
    a.set_masses_index(masses=m, body_ids=b, env_ids=ids)
    a.set_coms_index(coms=pose0, body_ids=b, env_ids=ids)
    a.set_inertias_index(inertias=I.reshape(-1, 1, 9), body_ids=b, env_ids=ids)


def record_friction(env, env_ids, asset_cfg: SceneEntityCfg):
    """Mean static friction of each robot's shapes after ``physics_material`` (PhysX tensor view), for the teacher."""
    a = env.scene[asset_cfg.name]
    try:
        import warp as wp

        m = wp.to_torch(a.root_view.get_material_properties())
        env._hipan_friction = m[..., 0].float().mean(1).to(env.device)
    except Exception as e:  # other backends: friction stays unobserved (zeros)
        print("record_friction: not available,", e)


# --------------------------------------------------------------------------------------------- rewards (Table III)
# Tracking terms use the squared error, exp(-e^2/s): Table III writes ||.||^2 for velocity; the other exponents are
# lost in the PDF text, and |e|/0.0025 m gave no height gradient (teacher 1 ignored the height command, 0.35 m always).
def _t(x):
    import warp as wp

    return x if torch.is_tensor(x) else (x.torch if hasattr(x, "torch") else wp.to_torch(x))


def feet_air_time_moving(env, command_name, sensor_cfg: SceneEntityCfg, threshold: float):
    """Gait term (not in HiPAN Table III): sum over feet of (air time - threshold) at touchdown, only while a
    velocity OR yaw command is given (Isaac Lab's version ignores yaw, so turning on the spot could still shuffle)."""
    cs = env.scene.sensors[sensor_cfg.name]
    first = _t(cs.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
    air = _t(cs.data.last_air_time)[:, sensor_cfg.body_ids]
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=1) > 0.1) | (cmd[:, 2].abs() > 0.2)
    return ((air - threshold) * first).sum(1) * moving.float()


def feet_air_time_pos(env, command_name, sensor_cfg: SceneEntityCfg, threshold: float, cap: float = 0.3):
    """Positive-only air-time reward at touchdown, clip(air - threshold, 0, cap), while moving / turning. (The signed
    version with 0.25 s punished every step of this policy's short stride and the fine-tune drifted to easier terrain.)"""
    cs = env.scene.sensors[sensor_cfg.name]
    first = _t(cs.compute_first_contact(env.step_dt))[:, sensor_cfg.body_ids].float()
    air = _t(cs.data.last_air_time)[:, sensor_cfg.body_ids]
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=1) > 0.1) | (cmd[:, 2].abs() > 0.2)
    return ((air - threshold).clamp(0.0, cap) * first).sum(1) * moving.float()


def stand_still_motion(env, command_name, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Joint speed (sum dq^2) while the velocity command is zero: the real robot swayed and shuffled standing still."""
    cmd = env.command_manager.get_command(command_name)
    still = (cmd[:, :2].norm(dim=1) < 0.05) & (cmd[:, 2].abs() < 0.05)
    dq = env.scene[asset_cfg.name].data.joint_vel.torch
    return dq.square().sum(1) * still.float()


def feet_slide_l1(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg):
    """Gait term: horizontal speed of feet that are in contact (dragging the feet instead of stepping)."""
    f = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w_history)[:, :, sensor_cfg.body_ids].norm(dim=-1)
    contact = f.amax(1) > 1.0
    v = env.scene[asset_cfg.name].data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2].norm(dim=-1)
    return (v * contact.float()).sum(1)


def track_lin_vel(env, command_name, scale):
    v = env.scene["robot"].data.root_lin_vel_b.torch[:, :2]
    return torch.exp(-(env.command_manager.get_command(command_name)[:, :2] - v).square().sum(1) / scale)


def track_yaw(env, command_name, scale):
    w = env.scene["robot"].data.root_ang_vel_b.torch[:, 2]
    return torch.exp(-(env.command_manager.get_command(command_name)[:, 2] - w).square() / scale)


def track_height(env, command_name, scale):
    return torch.exp(-(env.command_manager.get_command(command_name)[:, 0] - body_height(env)).square() / scale)


def track_roll(env, command_name, scale):
    return torch.exp(-(env.command_manager.get_command(command_name)[:, 0] - roll_world(env)).square() / scale)


def smooth_action(env):
    a = env.action_manager.action
    h = env.__dict__.setdefault("_hipan_a2", torch.zeros_like(a))
    out = (a - 2 * env.action_manager.prev_action + h).square().sum(1)
    env._hipan_a2 = env.action_manager.prev_action.clone()
    return out


def pitch_abs(env):
    _, p, _ = euler_xyz_from_quat(env.scene["robot"].data.root_quat_w.torch)
    return p.abs()


def joint_limit_any(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    return (mdp.joint_pos_limits(env, asset_cfg) > 0).float()


def collision_any(env, sensor_cfg: SceneEntityCfg, threshold: float = 1.0):
    f = env.scene[sensor_cfg.name].data.net_forces_w_history.torch[:, :, sensor_cfg.body_ids].norm(dim=-1)
    return (f.max(1)[0] > threshold).any(1).float()


# --------------------------------------------------------------------------------------------- task
@configclass
class TeacherObsCfg(ObsGroup):
    joint_pos = ObsTerm(func=mdp.joint_pos_rel)
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)
    feet_pos = ObsTerm(func=feet_pos_b, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
    feet_contact = ObsTerm(func=feet_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    roll_pitch = ObsTerm(func=roll_pitch)
    ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
    actions = ObsTerm(func=mdp.last_action)
    vel_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    height_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_height"})
    roll_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_roll"})
    motion = ObsTerm(func=motion_state)
    domain = ObsTerm(func=domain_params)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class StudentObsCfg(ObsGroup):
    """What the real robot has (same order as the first part of the teacher's group), with sensor noise."""

    joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
    feet_pos = ObsTerm(func=feet_pos_b, params={"asset_cfg": SceneEntityCfg("robot", body_names=FEET)},
                       noise=Unoise(n_min=-0.01, n_max=0.01))
    feet_contact = ObsTerm(func=feet_contact, params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
    roll_pitch = ObsTerm(func=roll_pitch, noise=Unoise(n_min=-0.05, n_max=0.05))
    ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2))
    actions = ObsTerm(func=mdp.last_action)
    vel_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
    height_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_height"})
    roll_cmd = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_roll"})

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class HeightmapObsCfg(ObsGroup):
    hmap = ObsTerm(func=heightmap, params={"sensor_cfg": SceneEntityCfg("height_scanner")})

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class HipanLowEnvCfg(UnitreeGo2RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.sim.physics.default = self.sim.physics.isaacsim_physx
        self.scene.robot.spawn.usd_path = GO2_XT16_USD
        # terrain: flat, stairs, holes, slopes (paper), sized for the Go2
        gen = self.scene.terrain.terrain_generator
        gen.sub_terrains = {
            "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
            "stairs": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.2, step_height_range=(0.02, 0.14),
                                                              step_width=0.3, platform_width=3.0, border_width=1.0),
            "stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
                proportion=0.2, step_height_range=(0.02, 0.14), step_width=0.3, platform_width=3.0, border_width=1.0),
            "holes": terrain_gen.MeshGapTerrainCfg(proportion=0.1, gap_width_range=(0.05, 0.2), platform_width=2.5),
            "slope": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.1, slope_range=(0.0, 0.4),
                                                           platform_width=2.0, border_width=0.25),
            "slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=0.1, slope_range=(0.0, 0.4),
                                                                       platform_width=2.0, border_width=0.25),
            "rough": terrain_gen.HfRandomUniformTerrainCfg(proportion=0.15, noise_range=(0.01, 0.06),
                                                           noise_step=0.01, border_width=0.25),
        }
        # sensors
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(resolution=HMAP["res"],
                                                                        size=[HMAP["size"], HMAP["size"]])
        self.scene.ground_scan = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base", offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
            ray_alignment="yaw", pattern_cfg=patterns.GridPatternCfg(resolution=0.15, size=[0.3, 0.15]),
            debug_vis=False, mesh_prim_paths=["/World/ground"])
        # commands
        v = self.commands.base_velocity
        v.heading_command, v.rel_heading_envs, v.rel_standing_envs = False, 0.0, 0.1
        v.ranges.lin_vel_x, v.ranges.lin_vel_y, v.ranges.ang_vel_z = (-0.5, 0.8), (-0.3, 0.3), (-1.0, 1.0)
        self.commands.base_height = BodyHeightCommandCfg(resampling_time_range=(4.0, 8.0), range=(0.12, 0.36),
                                                         curriculum=False, rel_edge=0.0)
        self.commands.base_roll = RollCommandCfg(resampling_time_range=(4.0, 8.0))
        self.curriculum.command_levels = CurrTerm(func=grid_adaptive, params={
            "v_start": ((-0.5, 0.8), (-0.3, 0.3), (-1.0, 1.0)), "v_full": ((-1.5, 1.5), (-1.0, 1.0), (-1.5, 1.5)),
            "h_err": 0.03, "r_err": 0.08, "step": 0.1, "min_steps": 480})
        self.curriculum.penalty_scale = CurrTerm(func=penalty_ramp, params={"start": 0.1, "steps": 24 * 1500})
        # observations
        self.observations.policy = TeacherObsCfg()
        self.observations.heightmap = HeightmapObsCfg()
        self.observations.student = StudentObsCfg()
        # domain randomisation (Table I, training distribution)
        ev = self.events
        f = ev.physics_material.params
        f["static_friction_range"], f["dynamic_friction_range"], f["restitution_range"] = (0.7, 1.2), (0.7, 1.2), (0.0, 0.1)
        ev.record_friction = EventTerm(func=record_friction, mode="startup",
                                       params={"asset_cfg": SceneEntityCfg("robot")})
        ev.add_base_mass = None
        ev.base_com.params["com_range"] = {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1)}
        ev.payload = EventTerm(func=add_payload_random, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"), "mass": PAYLOAD["mass"], "com": PAYLOAD["com"],
            "inertia": PAYLOAD["inertia_about_com"], "extra_range": (0.0, 3.0)})
        ev.motor = EventTerm(func=mdp.randomize_actuator_gains, mode="startup", params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stiffness_distribution_params": (0.9, 1.1),
            "damping_distribution_params": (0.9, 1.1), "operation": "scale"})
        ev.push_robot.interval_range_s = (10.0, 10.0)
        # rewards: Table III only
        self.rewards = HipanLowRewardsCfg()
        # terminations: trunk or head on anything
        self.terminations.base_contact.params["sensor_cfg"].body_names = ["base", "Head_.*"]


@configclass
class HipanLowRewardsCfg:
    track_vel = RewTerm(func=track_lin_vel, weight=0.4, params={"command_name": "base_velocity", "scale": 0.25})
    track_yaw = RewTerm(func=track_yaw, weight=0.2, params={"command_name": "base_velocity", "scale": 0.25})
    track_height = RewTerm(func=track_height, weight=0.2, params={"command_name": "base_height", "scale": 0.0025})
    track_roll = RewTerm(func=track_roll, weight=0.2, params={"command_name": "base_roll", "scale": 0.05})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-2)
    smooth = RewTerm(func=smooth_action, weight=-0.1)
    pitch = RewTerm(func=pitch_abs, weight=-0.5)
    vz = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.2)
    wxy = RewTerm(func=mdp.ang_vel_xy_l2, weight=-1e-3)
    qd = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4)
    qdd = RewTerm(func=mdp.joint_acc_l2, weight=-2e-7)
    torque = RewTerm(func=mdp.joint_torques_l2, weight=-1e-4)
    joint_limit = RewTerm(func=joint_limit_any, weight=-10.0)
    collision = RewTerm(func=collision_any, weight=-10.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", "Head_.*", ".*_hip", ".*_thigh", ".*_calf"])})


@configclass
class HipanLowFTEnvCfg(HipanLowEnvCfg):
    """Fine-tune from a trained teacher: penalties at full weight from the first step."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.penalty_scale.params["start"] = 1.0
        # teacher 1 + squared reward plateaued at 9 cm height error (crouching costs more in penalties than 0.2 pays):
        # lower the height range step by step (as in our crouch stage 2, which reached 0.12 m) and weigh height higher
        h = self.commands.base_height
        h.curriculum, h.start_low, h.step, h.advance_error, h.rel_edge = True, 0.30, 0.01, 0.025, 0.2
        self.rewards.track_height.weight = 0.6


@configclass
class HipanLowGaitEnvCfg(HipanLowFTEnvCfg):
    """Fine-tune from teacher_ft2 with gait terms. On the real Go2 the Table III policy turned and side-stepped by
    sliding its feet on the floor (Table III has no air-time / slip term; every penalty favours small joint motion)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.feet_air_time = RewTerm(func=feet_air_time_moving, weight=0.5, params={
            "command_name": "base_velocity", "threshold": 0.25,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})
        self.rewards.feet_slide = RewTerm(func=feet_slide_l1, weight=-0.25, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET),
            "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
        # real Go2 walked at ~0.70x the commanded vx / wz (sim ~0.87x at 0.4 m/s): exp(-e^2/0.25) pays 88 % of the
        # reward at 70 % tracking. A narrower kernel makes the last 30 % worth it.
        self.rewards.track_vel.params["scale"] = 0.1
        self.rewards.track_yaw.params["scale"] = 0.1


@configclass
class HipanLowV3EnvCfg(HipanLowFTEnvCfg):
    """Real-robot fixes, fine-tuned from teacher_ft2 (2026-11-26 real test: feet dragged when turning / side-stepping,
    swayed standing still, 0.7x speed; the gait fine-tune with a signed air-time term lost terrain levels).
    The student is distilled WITHOUT foot contacts (real foot_force zero drifts; scripts/distill_hipan_low.py --no_contact)."""

    def __post_init__(self):
        super().__post_init__()
        # fine-tune from a converged teacher: full command ranges from the start (the grid curriculum restarted at
        # level 0 in every fine-tune)
        self.curriculum.command_levels = None
        v = self.commands.base_velocity
        v.ranges.lin_vel_x, v.ranges.lin_vel_y, v.ranges.ang_vel_z = (-1.5, 1.5), (-1.0, 1.0), (-1.5, 1.5)
        v.rel_standing_envs = 0.2
        self.commands.base_roll.start = self.commands.base_roll.full
        feet_s = SceneEntityCfg("contact_forces", body_names=FEET)
        self.rewards.feet_air_time = RewTerm(func=feet_air_time_pos, weight=0.5, params={
            "command_name": "base_velocity", "threshold": 0.12, "sensor_cfg": feet_s})  # 0.2 s: never reached, no signal
        self.rewards.feet_slide = RewTerm(func=feet_slide_l1, weight=-0.2, params={
            "sensor_cfg": feet_s, "asset_cfg": SceneEntityCfg("robot", body_names=FEET)})
        self.rewards.stand_still = RewTerm(func=stand_still_motion, weight=-0.005, params={
            "command_name": "base_velocity"})
        self.rewards.track_vel.params["scale"] = 0.15
        self.rewards.track_yaw.params["scale"] = 0.15
        # actuator randomization: real thigh torques exceeded the sim saturation; PD gain scale +-25 % (was +-10 %)
        self.events.motor.params["stiffness_distribution_params"] = (0.75, 1.25)
        self.events.motor.params["damping_distribution_params"] = (0.75, 1.25)


def feet_air_time_pos_hgate(env, command_name, sensor_cfg: SceneEntityCfg, threshold: float, cap: float = 0.3,
                            h_zero: float = 0.12, h_full: float = 0.20):
    """feet_air_time_pos scaled by the commanded body height: 0 at h <= h_zero, 1 at h >= h_full (a crouched body has
    no room to lift the feet; v3 fell more than ft2 only at 0.12 m on stairs)."""
    h = env.command_manager.get_command("base_height")[:, 0]
    w = ((h - h_zero) / (h_full - h_zero)).clamp(0.0, 1.0)
    return feet_air_time_pos(env, command_name, sensor_cfg, threshold, cap) * w


@configclass
class HipanLowV4EnvCfg(HipanLowV3EnvCfg):
    """Fine-tune from teacher_v3 with ONE change: the air-time reward fades out below 0.20 m commanded height.
    Gait diagnosis 2026-11-27 (results/hipan_low/gait/big_*): v3 vs ft2 at 0.12 m on rough terrain 9.8 vs 6.3 %
    falls, all of it on stairs (13 vs 4 %) and inverted stairs (18 vs 8 %); flat / slope 0 %, holes / rough equal."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_height.curriculum = False  # range already learnt to 0.12 m (v3 reached it in ~400 it)
        self.rewards.feet_air_time.func = feet_air_time_pos_hgate


def feet_stance_long(env, command_name, sensor_cfg: SceneEntityCfg, max_s: float = 0.4, cap: float = 1.0,
                     tall_gain: float = 2.0):
    """Penalty: sum over feet of clip(contact time - max_s, 0, cap) while moving or turning. Real Go2 2026-11-27 (v3c)
    and sim: turning in place, the inner front foot stayed planted 80-88 % of the time (lifted 1.25/s vs 2-2.8/s for
    the rear feet) and the body nearly tipped over it. Air-time rewards long swings but nothing punished long stances."""
    cs = env.scene.sensors[sensor_cfg.name]
    ct = _t(cs.data.current_contact_time)[:, sensor_cfg.body_ids]
    cmd = env.command_manager.get_command(command_name)
    moving = (cmd[:, :2].norm(dim=1) > 0.1) | (cmd[:, 2].abs() > 0.2)
    # x1 up to 0.24 m, x(1 + tall_gain) at 0.36 m: real v3c turned fine crouched but nearly tipped standing tall
    # (high CoM, same late front-foot lift); sim v3c 0.36 m turn: FL contact 0.86 vs FR 0.66
    h = env.command_manager.get_command("base_height")[:, 0]
    tall = 1.0 + tall_gain * ((h - 0.24) / 0.12).clamp(0.0, 1.0)
    return (ct - max_s).clamp(0.0, cap).sum(1) * moving.float() * tall


@configclass
class HipanLowV5EnvCfg(HipanLowV4EnvCfg):
    """Fine-tune from teacher_v4 with ONE change: penalty on a foot planted > 0.4 s while moving / turning (x3 at 0.36 m)."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_long = RewTerm(func=feet_stance_long, weight=-0.3, params={
            "command_name": "base_velocity", "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})


@configclass
class HipanLowV6EnvCfg(HipanLowV5EnvCfg):
    """Fine-tune from teacher_v5 with ONE change: stance_long weight -0.3 -> -1.5. V5 (11-28) fixed the right turn's
    inner front foot at 0.36 m (FR planted > 0.4 s: 0.51 -> 0.20) but not the left turn's (FL 0.51 -> 0.45; FL is also
    the longest stance turning right), and the term only reached -0.005 per step in training."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.stance_long.weight = -1.5


def feet_load_balance(env, sensor_cfg: SceneEntityCfg, rear_min: float = 0.20, alpha: float = 0.02,
                      lr_weight: float = 0.5):
    """Penalty on a front-heavy / lopsided stance (real Go2 2026-11-29: two falls, both with RR lifted by a small left
    lean; v6c put 35 / 33 / 17 / 15 % of the normal force on FL / FR / RL / RR in sim AND on the robot, so a rear leg
    carried ~15 %). Per robot an EMA (~1 s at 50 Hz) of each foot's share of the total normal force;
    penalty = sum over rear feet of max(rear_min - share, 0) + lr_weight * (|FL - FR| + |RL - RR|).
    Feet order FL FR RL RR."""
    cs = env.scene.sensors[sensor_cfg.name]
    fz = _t(cs.data.net_forces_w)[:, sensor_cfg.body_ids, 2].abs()
    share = fz / fz.sum(1, keepdim=True).clamp(min=1.0)
    ema = getattr(env, "_load_ema", None)
    if ema is None or ema.shape != share.shape:
        ema = env._load_ema = torch.full_like(share, 0.25)
    fresh = env.episode_length_buf <= 1
    ema[fresh] = 0.25
    ema.mul_(1.0 - alpha).add_(alpha * share)
    rear = (rear_min - ema[:, 2:4]).clamp(min=0.0).sum(1)
    lr = (ema[:, 0] - ema[:, 1]).abs() + (ema[:, 2] - ema[:, 3]).abs()
    return rear + lr_weight * lr


@configclass
class HipanLowV7EnvCfg(HipanLowV6EnvCfg):
    """Fine-tune from teacher_v6 with ONE change: feet_load_balance (rear feet >= 20 % each of the normal force,
    left / right even), weight -2.0."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.load_balance = RewTerm(func=feet_load_balance, weight=-2.0, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})


# --------------------------------------------------------------------------------------------- V8: building stairs + ramps
PYRAMID_STAIRS = ("stairs_down", "stairs_up", "stairs_down_n", "stairs_up_n")
CORRIDOR_TERRAINS = ("corr_down", "corr_up")  # V14: straight flights between walls (go2_lab/stair_corridor.py)
STAIR_TERRAINS = PYRAMID_STAIRS + CORRIDOR_TERRAINS  # names absent from a config's terrain mix match nothing
SLOPE_TERRAINS = ("slope", "slope_inv")
# command shaping on stair / ramp columns: share of straight-walking commands, min body height, max |roll|
V8_CMD = dict(straight=0.7, stairs_h_min=0.25, slope_h_min=0.18, stairs_roll_max=0.1, slope_roll_max=0.2)


def terrain_kind_mask(env, names) -> torch.Tensor:
    """[N] bool: the robot's terrain column is one of the sub-terrains ``names`` (curriculum generator: columns are
    assigned to sub-terrains by cumulative proportion, as in TerrainGenerator._generate_curriculum_terrains)."""
    key = ("_hipan_kind", tuple(names))
    cache = env.__dict__.setdefault("_hipan_kind_cache", {})
    if key in cache:
        return cache[key]
    tg = env.cfg.scene.terrain.terrain_generator
    terr = env.scene.terrain
    if tg is None or getattr(terr, "terrain_types", None) is None:
        out = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        sub = list(tg.sub_terrains)
        prop = torch.tensor([c.proportion for c in tg.sub_terrains.values()], dtype=torch.float64).cumsum(0)
        prop = prop / prop[-1]
        col = terr.terrain_types.detach().cpu().double()
        tid = torch.searchsorted(prop, col / tg.num_cols + 0.001, right=True).clamp(max=len(sub) - 1)
        want = torch.tensor([n in names for n in sub])
        out = want[tid].to(env.device)
    cache[key] = out
    return out


class StairVelocityCommand(mdp.UniformVelocityCommand):
    """Uniform velocity command; on stair / ramp columns most commands walk straight (vx forward or backward, small
    vy / wz) so that flights are actually climbed and descended instead of wandered around."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        env = self._env
        m = terrain_kind_mask(env, STAIR_TERRAINS + SLOPE_TERRAINS)[ids]
        m &= torch.rand(len(ids), device=self.device) < V8_CMD["straight"]
        if not m.any():
            return
        ids = ids[m]
        k = len(ids)
        r = lambda a, b: torch.empty(k, device=self.device).uniform_(a, b)  # noqa: E731
        back = torch.rand(k, device=self.device) < 0.25
        vx = torch.where(back, r(-0.6, -0.2), r(0.2, 1.0))
        self.vel_command_b[ids, 0] = vx
        self.vel_command_b[ids, 1] = r(-0.15, 0.15)
        self.vel_command_b[ids, 2] = r(-0.3, 0.3)
        self.is_standing_env[ids] = False


def _clamp_on_terrain(term, env_ids, names, lo=None, absmax=None):
    ids = torch.arange(term.num_envs, device=term.device)[env_ids]
    m = terrain_kind_mask(term._env, names)[ids]
    if not m.any():
        return
    ids = ids[m]
    if lo is not None:
        term.target[ids, 0] = term.target[ids, 0].clamp(min=lo)
    if absmax is not None:
        term.target[ids, 0] = term.target[ids, 0].clamp(-absmax, absmax)


from .crouch import BodyHeightCommand  # noqa: E402


class StairHeightCommand(BodyHeightCommand):
    """Body height command; on stairs at least ``stairs_min`` (a crouched body has no room to lift the feet over a
    0.18 m riser), on ramps at least ``slope_min``."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        _clamp_on_terrain(self, env_ids, STAIR_TERRAINS, lo=V8_CMD["stairs_h_min"])
        _clamp_on_terrain(self, env_ids, SLOPE_TERRAINS, lo=V8_CMD["slope_h_min"])


class StairRollCommand(RollCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        _clamp_on_terrain(self, env_ids, STAIR_TERRAINS, absmax=V8_CMD["stairs_roll_max"])
        _clamp_on_terrain(self, env_ids, SLOPE_TERRAINS, absmax=V8_CMD["slope_roll_max"])


def feet_stumble(env, sensor_cfg: SceneEntityCfg, ratio: float = 4.0):
    """Penalty: number of feet whose horizontal contact force exceeds ``ratio`` x the vertical one (toe hitting a
    stair riser / nosing instead of stepping on the tread)."""
    f = _t(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
    return (f[..., :2].norm(dim=-1) > ratio * f[..., 2].abs().clamp(min=1.0)).float().sum(1)


def v8_sub_terrains():
    """Building stairs (riser 0.04 -> 0.20 m over the 10 curriculum rows, i.e. ~0.13 m at row 5, ~0.18 m at row 8),
    two treads (0.30 / 0.26 m), ~9-step flights between a 1.5 m landing and the flat border; ramps up to 0.6 (31 deg);
    the old flat / rough / holes mix for posture work."""
    st = dict(step_height_range=(0.04, 0.20), platform_width=1.5, border_width=0.5)
    return {
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.15),
        "rough": terrain_gen.HfRandomUniformTerrainCfg(proportion=0.10, noise_range=(0.01, 0.06), noise_step=0.01,
                                                       border_width=0.25),
        "holes": terrain_gen.MeshGapTerrainCfg(proportion=0.05, gap_width_range=(0.05, 0.2), platform_width=2.5),
        "slope": terrain_gen.HfPyramidSlopedTerrainCfg(proportion=0.10, slope_range=(0.0, 0.6), platform_width=2.0,
                                                       border_width=0.25),
        "slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(proportion=0.10, slope_range=(0.0, 0.6),
                                                                   platform_width=2.0, border_width=0.25),
        "stairs_down": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.15, step_width=0.30, **st),
        "stairs_up": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.15, step_width=0.30, **st),
        "stairs_down_n": terrain_gen.MeshPyramidStairsTerrainCfg(proportion=0.10, step_width=0.26, **st),
        "stairs_up_n": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(proportion=0.10, step_width=0.26, **st),
    }


@configclass
class HipanLowV8EnvCfg(HipanLowV7EnvCfg):
    """Fine-tune from teacher_v7: real building stairs (0.12-0.18 m risers, 0.26-0.30 m treads, 9-step flights) and
    ramps up to 31 deg. Stair / ramp columns get mostly straight walking commands, height >= 0.25 m on stairs
    (>= 0.18 on ramps), small roll; a toe-stumble penalty. All v7 reward terms unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.sub_terrains = v8_sub_terrains()
        self.scene.terrain.max_init_terrain_level = 3  # new, harder rows: start low and let the curriculum climb
        self.commands.base_velocity.class_type = StairVelocityCommand
        self.commands.base_height.class_type = StairHeightCommand
        self.commands.base_roll.class_type = StairRollCommand
        self.rewards.stumble = RewTerm(func=feet_stumble, weight=-0.5, params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FEET)})


def track_lin_vel_course(env, command_name, scale, gain: float = 2.0):
    """track_lin_vel, x ``gain`` on stair / ramp columns."""
    m = terrain_kind_mask(env, STAIR_TERRAINS + SLOPE_TERRAINS).float()
    return track_lin_vel(env, command_name, scale) * (1.0 + (gain - 1.0) * m)


def track_height_course(env, command_name, scale, course_scale: float = 0.01):
    """track_height with a wider kernel on stair / ramp columns (sigma 5 -> 10 cm)."""
    m = terrain_kind_mask(env, STAIR_TERRAINS + SLOPE_TERRAINS)
    s = torch.where(m, torch.full_like(m, course_scale, dtype=torch.float), torch.full_like(m, scale, dtype=torch.float))
    e = env.command_manager.get_command(command_name)[:, 0] - body_height(env)
    return torch.exp(-e.square() / s)


@configclass
class HipanLowV8bEnvCfg(HipanLowV8EnvCfg):
    """Fine-tune from teacher_v8: descend at the commanded speed. Teacher v8 went down 0.14 m stairs without falls but at
    ~0.15-0.2 m/s for a 0.5 m/s command (2026-12-18, results/hipan_low/stairs/v8_teacher.json) while holding the body
    height within 1 cm: the sharp height kernel (weight 0.6, sigma 5 cm) outweighed the velocity term (0.4). On stair /
    ramp columns only: velocity reward x2, height kernel sigma 10 cm. Flat / rough / holes rewards unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_vel.func = track_lin_vel_course
        self.rewards.track_height.func = track_height_course


@configclass
class HipanLowV8dEnvCfg(HipanLowV8bEnvCfg):
    """Fine-tune from teacher_v8b with ONE change: 0-40 ms control delay per robot and episode (the students always had
    it, the teacher never). Diagnosis 2026-12-19 (results/hipan_low/stairs/diag_*): 20 ms takes teacher v8b from 90 to
    48 % climbing 0.18 m risers; student v8p with a perfect map equals the delayed teacher, and at 0 ms reaches 83 %."""

    def __post_init__(self):
        super().__post_init__()
        from .crouch import delayed_action

        delayed_action(self, 0, 8)


# --------------------------------------------------------------------------------------------- V9: stopping on stairs
V9_CMD = dict(stop=0.35, stop_s=(0.5, 3.0), go_s=(0.6, 6.0))


class StopGoVelocityCommand(StairVelocityCommand):
    """StairVelocityCommand; on stair / ramp columns a share ``stop`` of the commands is 0 for ``stop_s`` and walking
    commands last ``go_s`` only, so the robot is stopped with its feet anywhere on a flight."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[terrain_kind_mask(self._env, STAIR_TERRAINS + SLOPE_TERRAINS)[ids]]
        if len(ids) == 0:
            return
        stop = torch.rand(len(ids), device=self.device) < V9_CMD["stop"]
        r = lambda ab: torch.empty(len(ids), device=self.device).uniform_(*ab)  # noqa: E731
        self.is_standing_env[ids] = stop
        self.time_left[ids] = torch.where(stop, r(V9_CMD["stop_s"]), r(V9_CMD["go_s"]))


def _still(env, command_name):
    cmd = env.command_manager.get_command(command_name)
    return (cmd[:, :2].norm(dim=1) < 0.05) & (cmd[:, 2].abs() < 0.05)


def stand_still_on_feet(env, command_name, sensor_cfg: SceneEntityCfg, settled_s: float = 0.2):
    """stand_still_motion, but only once all four feet have been down for ``settled_s``: putting a raised foot down
    after a stop must not cost anything."""
    ct = _t(env.scene.sensors[sensor_cfg.name].data.current_contact_time)[:, sensor_cfg.body_ids]
    return stand_still_motion(env, command_name) * (ct.amin(1) > settled_s).float()


def foot_held_up(env, command_name, sensor_cfg: SceneEntityCfg, max_s: float = 0.25, cap: float = 1.0):
    """Penalty: sum over feet of clip(air time - max_s, 0, cap) while the velocity command is 0."""
    air = _t(env.scene.sensors[sensor_cfg.name].data.current_air_time)[:, sensor_cfg.body_ids]
    return (air - max_s).clamp(0.0, cap).sum(1) * _still(env, command_name).float()


def course_tilt(env, limit: float = 0.8):
    """Termination on stair / ramp columns: |roll| or |pitch| beyond the limit at which the robot's node cuts the motors."""
    return (roll_pitch(env).abs().amax(1) > limit) & terrain_kind_mask(env, STAIR_TERRAINS + SLOPE_TERRAINS)


def uniform_levels(env, env_ids):
    """Curriculum term: a random terrain level at every reset. terrain_levels_vel demotes a robot that covers less than
    half of |command| x episode length, so stop-and-go commands pushed the stairs down (v9 teacher level 3.1, its first
    student 2.3 = ~0.08 m risers) and stops on 0.16 m steps were hardly practised."""
    t = env.scene.terrain
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    t.terrain_levels[ids] = torch.randint_like(t.terrain_levels[ids], t.max_terrain_level)
    t.env_origins[ids] = t.terrain_origins[t.terrain_levels[ids], t.terrain_types[ids]]
    return t.terrain_levels.float().mean()


@configclass
class HipanLowV9EnvCfg(HipanLowV8dEnvCfg):
    """Fine-tune from teacher_v8d: stop anywhere on a stair. Real Go2 2026-12-19 (v8dc): FL stood on a ~16 cm step as the
    stick was released, came off again and stayed up; the robot stood still on three feet for 0.7 s and rolled over.
    V8 hardly ever commanded a stop on stair columns and charged joint motion during a stop even with a foot in the air.
    Changes: stop-and-go commands on courses, no motion penalty until four feet are down, penalty on a foot held up while
    stopped, 0.8 rad tilt ends the episode on courses. Also yaw tracking weight x2: v8dc turned right at 74 % of the
    command on the robot (81 % in sim, 91 % left)."""

    def __post_init__(self):
        super().__post_init__()
        feet_s = SceneEntityCfg("contact_forces", body_names=FEET)
        self.commands.base_velocity.class_type = StopGoVelocityCommand
        self.rewards.stand_still.func = stand_still_on_feet
        self.rewards.stand_still.params = {"command_name": "base_velocity", "sensor_cfg": feet_s}
        self.rewards.foot_held_up = RewTerm(func=foot_held_up, weight=-2.0, params={
            "command_name": "base_velocity", "sensor_cfg": feet_s})
        self.rewards.track_yaw.weight = 0.4
        self.terminations.course_tilt = DoneTerm(func=course_tilt)


@configclass
class HipanLowV10EnvCfg(HipanLowV9EnvCfg):
    """V9 again from teacher_v8d with what its first run got wrong (2026-12-19, results/hipan_low/v9, stop/v9c.json):
    uniform terrain levels (stop-and-go had lowered the curriculum from 3.8 to 3.1, so 0.16 m steps were rare), penalty on
    a foot held up x3 (it stayed at ~-0.001 while 14 -> 29 % still froze going down 0.16 m), linear velocity weight
    0.4 -> 0.6 so that the doubled yaw weight does not eat side walking (v9c side 63 % of the command, v8dc 83 %)."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.terrain_levels.func = uniform_levels
        self.curriculum.terrain_levels.params = {}
        self.scene.terrain.max_init_terrain_level = None
        self.rewards.foot_held_up.weight = -6.0
        self.rewards.track_vel.weight = 0.6


@configclass
class HipanLowV11EnvCfg(HipanLowV10EnvCfg):
    """Short fine-tune from teacher_v10: give side walking back. v10c walks sideways at 69 % of the command (v8dc 83 %,
    before the yaw weight was doubled). Yaw weight 0.4 -> 0.3, linear velocity 0.6 -> 0.8; nothing else changes."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_yaw.weight = 0.3
        self.rewards.track_vel.weight = 0.8


def fine_tracking(env, command_name, scale, yaw: bool = False):
    """Second, narrow tracking kernel off the stair / ramp columns. With scale 0.15 a robot 20 % too slow sideways (0.06 m/s)
    still collects 98 % of track_vel, so nothing pulls it to the commanded speed."""
    f = track_yaw if yaw else track_lin_vel
    return f(env, command_name, scale) * (~terrain_kind_mask(env, STAIR_TERRAINS + SLOPE_TERRAINS)).float()


@configclass
class HipanLowV13EnvCfg(HipanLowV11EnvCfg):
    """Fine-tune from teacher_v12 (mirror loss kept). Teachers v11 / v12 already walk at 77 / 82 % sideways and turn at
    79-90 / 77-83 % of the command, their students the same: the missing speed is the teacher's. ONE change: narrow kernels
    (sigma ~0.14 m/s, ~0.24 rad/s) on flat, rough and hole columns."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.track_vel_fine = RewTerm(func=fine_tracking, weight=0.4, params={
            "command_name": "base_velocity", "scale": 0.02})
        self.rewards.track_yaw_fine = RewTerm(func=fine_tracking, weight=0.3, params={
            "command_name": "base_velocity", "scale": 0.06, "yaw": True})


# --------------------------------------------------------------------------------------------- V14: stairs head-on
V14_CMD = dict(straight=0.85, straight_corr=0.95, pure=0.7, corr_x=0.3, corr_y=0.1, corr_yaw=0.35)


def v14_sub_terrains():
    """v8 mix with fewer open pyramids and narrow walled flights (20 columns: 2 x corr_down, 2 x corr_up)."""
    from .stair_corridor import StairCorridorTerrainCfg

    t = v8_sub_terrains()
    for k, p in (("stairs_down", 0.10), ("stairs_up", 0.10), ("stairs_down_n", 0.05), ("stairs_up_n", 0.05)):
        t[k].proportion = p
    t["corr_down"] = StairCorridorTerrainCfg(proportion=0.10, step_height_range=(0.06, 0.20))
    t["corr_up"] = StairCorridorTerrainCfg(proportion=0.10, step_height_range=(0.06, 0.20), inverted=True)
    return t


class StraightStairCommand(StopGoVelocityCommand):
    """StopGoVelocityCommand; on stair columns most walking commands are along the body axis (pyramids 85 %, corridors
    95 %), and 70 % of those are exactly straight (vy = wz = 0) as given by the remote or the stair planner: that is
    when ``stair_heading`` pays for keeping the body on the flight's axis."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[terrain_kind_mask(self._env, STAIR_TERRAINS)[ids]]
        if len(ids) == 0:
            return
        corr = terrain_kind_mask(self._env, CORRIDOR_TERRAINS)[ids]
        p = V14_CMD["straight"] + (V14_CMD["straight_corr"] - V14_CMD["straight"]) * corr.float()
        ids = ids[torch.rand(len(ids), device=self.device) < p]
        k = len(ids)
        if k == 0:
            return
        r = lambda a, b: torch.empty(k, device=self.device).uniform_(a, b)  # noqa: E731
        back = torch.rand(k, device=self.device) < 0.25
        pure = torch.rand(k, device=self.device) < V14_CMD["pure"]
        self.vel_command_b[ids, 0] = torch.where(back, r(-0.6, -0.2), r(0.2, 1.0))
        self.vel_command_b[ids, 1] = torch.where(pure, torch.zeros(k, device=self.device), r(-0.15, 0.15))
        self.vel_command_b[ids, 2] = torch.where(pure, torch.zeros(k, device=self.device), r(-0.3, 0.3))


class ResetRootCorridor(mdp.reset_root_state_uniform):
    """reset_root_state_uniform; on corridor columns the robot starts in the middle of the landing (|dy| <= 0.1 m,
    |dx| <= 0.3 m) facing along the flight (+x or -x, +-20 deg), not inside a wall."""

    def __call__(self, env, env_ids, pose_range, velocity_range, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        from isaaclab.utils import math as math_utils

        asset = env.scene[asset_cfg.name]
        pose0 = asset.data.default_root_pose.torch[env_ids]
        vel0 = asset.data.default_root_vel.torch[env_ids]
        k = len(pose0)
        rs = math_utils.sample_uniform(self._pose_ranges[:, 0], self._pose_ranges[:, 1], (k, 6), device=asset.device)
        ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        c = terrain_kind_mask(env, CORRIDOR_TERRAINS)[ids]
        if c.any():
            m = int(c.sum())
            u = lambda a: torch.empty(m, device=asset.device).uniform_(-a, a)  # noqa: E731
            rs[c, 0], rs[c, 1] = u(V14_CMD["corr_x"]), u(V14_CMD["corr_y"])
            flip = (torch.rand(m, device=asset.device) < 0.5).float() * torch.pi
            rs[c, 5] = flip + u(V14_CMD["corr_yaw"])
        pos = pose0[:, 0:3] + env.scene.env_origins[env_ids] + rs[:, 0:3]
        quat = math_utils.quat_mul(pose0[:, 3:7], math_utils.quat_from_euler_xyz(rs[:, 3], rs[:, 4], rs[:, 5]))
        rv = math_utils.sample_uniform(self._velocity_ranges[:, 0], self._velocity_ranges[:, 1], (k, 6),
                                       device=asset.device)
        asset.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=-1), env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=vel0 + rv, env_ids=env_ids)


def stair_axis_error(env) -> tuple[torch.Tensor, torch.Tensor]:
    """(heading error to the flight's axis in [-pi/2, pi/2] (facing up or down the flight are both aligned), on a flight).
    Corridors: the axis is the tile's x axis. Pyramids: x or y, whichever face the robot stands on (|dx| vs |dy| from the
    tile centre); not on the central platform or outside the robot's own tile."""
    d = env.scene["robot"].data
    _, _, yaw = euler_xyz_from_quat(d.root_quat_w.torch)
    rel = d.root_pos_w.torch[:, :2] - env.scene.env_origins[:, :2]
    corr = terrain_kind_mask(env, CORRIDOR_TERRAINS)
    pyr = terrain_kind_mask(env, PYRAMID_STAIRS)
    axis = (~(corr | (rel[:, 0].abs() >= rel[:, 1].abs()))).float() * (torch.pi / 2)
    a = 2.0 * (yaw - axis)
    e = 0.5 * torch.atan2(torch.sin(a), torch.cos(a))
    r = rel.abs().amax(1)
    on = corr | (pyr & (r > 0.75) & (r < 4.0))
    return e, on


def stair_heading(env, command_name, scale: float = 0.1):
    """Reward exp(-e^2 / scale), e = heading error to the flight's axis, while the command walks exactly straight
    (vy = wz = 0, |v| > 0.1) on a stair column. scale 0.1: 10 deg -> 0.74, 20 deg -> 0.30, 45 deg -> 0."""
    cmd = env.command_manager.get_command(command_name)
    e, on = stair_axis_error(env)
    on = on & (cmd[:, 2].abs() < 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 0].abs() > 0.1)
    return torch.exp(-e.square() / scale) * on.float()


def stair_lateral(env, command_name):
    """Penalty: squared sideways speed error (body frame) on stair columns: crabbing into a side wall."""
    cmd = env.command_manager.get_command(command_name)
    vy = env.scene["robot"].data.root_lin_vel_b.torch[:, 1]
    return (vy - cmd[:, 1]).square() * terrain_kind_mask(env, STAIR_TERRAINS).float()


@configclass
class HipanLowV14EnvCfg(HipanLowV13EnvCfg):
    """Fine-tune from teacher_v13 (mirror loss kept): stairs head-on. Real Go2 2026-12-21: v13c walked up / down a narrow
    ~16.5 cm staircase diagonally and rolled over against the side wall; on open pyramid stairs a diagonal line costs
    nothing. Changes: 4 of 20 terrain columns are walled straight flights 0.75-1.4 m wide (risers 0.06-0.20 m, up and
    down), pyramid stairs 6 -> 4 columns; straight commands on stairs (70 % with vy = wz = 0); reward for keeping the
    heading on the flight's axis while commanded straight (weight 0.6); penalty on sideways speed on stairs (-2.0)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator.sub_terrains = v14_sub_terrains()
        self.commands.base_velocity.class_type = StraightStairCommand
        self.events.reset_base.func = ResetRootCorridor
        self.rewards.stair_heading = RewTerm(func=stair_heading, weight=0.6, params={
            "command_name": "base_velocity", "scale": 0.1})
        self.rewards.stair_lateral = RewTerm(func=stair_lateral, weight=-2.0, params={"command_name": "base_velocity"})


# --------------------------------------------------------------------------------------------- V15: turning back
V15_CMD = dict(turn=0.35, wz=(0.5, 1.5), vx=0.25)
FLAT_TERRAINS = ("flat", "rough", "holes")


class TurnPracticeCommand(StraightStairCommand):
    """StraightStairCommand; on flat / rough / hole columns a share ``turn`` of the commands is a turn in place or on
    the spot (|wz| 0.5-1.5 rad/s, either side, |vx| <= 0.25 m/s, vy = 0), at whatever body height is commanded."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        ids = ids[terrain_kind_mask(self._env, FLAT_TERRAINS)[ids]]
        ids = ids[torch.rand(len(ids), device=self.device) < V15_CMD["turn"]]
        k = len(ids)
        if k == 0:
            return
        r = lambda a, b: torch.empty(k, device=self.device).uniform_(a, b)  # noqa: E731
        sign = torch.where(torch.rand(k, device=self.device) < 0.5, -1.0, 1.0)
        self.vel_command_b[ids, 0] = r(-V15_CMD["vx"], V15_CMD["vx"])
        self.vel_command_b[ids, 1] = 0.0
        self.vel_command_b[ids, 2] = sign * r(*V15_CMD["wz"])
        self.is_standing_env[ids] = False


@configclass
class HipanLowV15EnvCfg(HipanLowV14EnvCfg):
    """Fine-tune from teacher_v14 (mirror loss kept): turning back. Teacher v14 learned stairs head-on (corridors
    down 61 -> 98 %, up 7 -> 93 %) but turned less on the flat: +-1 rad/s at body height 0.12 m 76-79 -> 51-55 % of
    the command, right turns at 0.28 / 0.36 m 93 / 83 -> 84 / 73 %; its student v14c the same. Changes: 35 % of the
    commands on flat / rough / hole columns are turns (TurnPracticeCommand), yaw tracking weights x1.5 (track_yaw
    0.3 -> 0.45, track_yaw_fine 0.3 -> 0.45). Stairs, corridors and the heading reward unchanged."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.base_velocity.class_type = TurnPracticeCommand
        self.rewards.track_yaw.weight = 0.45
        self.rewards.track_yaw_fine.weight = 0.45


@configclass
class HipanLowEnvCfg_PLAY(HipanLowEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.terrain.max_init_terrain_level = None
        self.events.push_robot = None


@configclass
class HipanLowPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 6000
    save_interval = 100
    experiment_name = "hipan_low"
    obs_groups = {"actor": ["policy", "heightmap"], "critic": ["policy", "heightmap"]}
    actor = RslRlCNNModelCfg(
        hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.5),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2],
                                        activation="elu", global_pool="none", flatten=True))
    critic = RslRlCNNModelCfg(
        hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True,
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(output_channels=[16, 32, 32], kernel_size=[5, 3, 3], stride=[2, 2, 2],
                                        activation="elu", global_pool="none", flatten=True))
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01, num_learning_epochs=5,
        num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01,
        max_grad_norm=1.0)


@configclass
class HipanLowSymPPORunnerCfg(HipanLowPPORunnerCfg):
    """+ left-right mirror loss (go2_lab/mirror.py); a loss rather than mirrored samples because the teachers it
    fine-tunes are not symmetric yet."""

    def __post_init__(self):
        from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

        from .mirror import augment

        self.algorithm.symmetry_cfg = RslRlSymmetryCfg(use_mirror_loss=True, mirror_loss_coeff=1.0, data_augmentation_func=augment)


class HipanEnv:
    """ManagerBasedRLEnv whose per-step total reward is clipped at 0 (legged_gym ``only_positive_rewards``).

    HiPAN's Table III is mostly penalties; without the clip an early policy maximises return by falling at once.
    The paper does not state the clip (Isaac Gym + legged_gym-style code is assumed)."""

    def __new__(cls, *args, **kwargs):
        from isaaclab.envs import ManagerBasedRLEnv

        class _Env(ManagerBasedRLEnv):
            def load_managers(self):
                super().load_managers()
                raw = self.reward_manager.compute
                self.reward_manager.compute = lambda dt: raw(dt).clamp(min=0.0)

        return _Env(*args, **kwargs)
