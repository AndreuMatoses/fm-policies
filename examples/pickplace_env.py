"""Pick-and-place with a Franka Panda in MuJoCo: the environment and a scripted expert.

The task: move the red block to the green goal marker. The block and the goal are at random
places on the floor at each reset.

    observation: tcp_pos (3), tcp_quat (4), gripper_width (1), block_pos (3), block_quat (4), goal_pos (3)
    action:      tcp_target_pos (3), tcp_target_quat (4), gripper_cmd (1; 0 = closed, 255 = open)

Quaternions are (w, x, y, z). The action is a pose target for the tool center point (TCP). A
differential inverse kinematics controller tracks it at each physics step.
"""

import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering without a display

import mujoco
import numpy as np

SCENE = Path(__file__).parent / "assets" / "panda" / "scene_pickplace.xml"
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0
BLOCK_Z = 0.02  # height of the block center on the floor


def down_quat(yaw: float) -> np.ndarray:
    """Tool orientation that points down, turned by `yaw` about the vertical axis."""
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), np.array([0.0, 1.0, 0.0, 0.0]))
    return quat


class PickPlaceEnv:
    control_dt = 0.05  # seconds between two actions (25 physics steps)

    def __init__(self, seed: int = 0):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        self.substeps = round(self.control_dt / self.model.opt.timestep)
        self.tcp = self.model.site("tcp").id
        self.block = self.model.body("block").id
        self.block_qpos = self.model.jnt_qposadr[self.model.body_jntadr[self.block]]
        self.home = self.model.key_qpos[0][:7].copy()
        self.joint_range = self.model.jnt_range[:7].T.copy()  # 2 7
        self.renderer = None

    def reset(self) -> dict:
        """New episode: arm at home, block and goal at random places 12 cm or more apart."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:9] = self.model.key_qpos[0][:9]
        self.data.ctrl[:] = self.model.key_ctrl[0]
        while True:
            block_xy, goal_xy = self.rng.uniform([0.45, -0.25], [0.72, 0.25], size=(2, 2))
            if np.linalg.norm(block_xy - goal_xy) > 0.12:
                break
        yaw = self.rng.uniform(-np.pi / 4, np.pi / 4)
        self.data.qpos[self.block_qpos : self.block_qpos + 7] = [
            *block_xy,
            BLOCK_Z,
            np.cos(yaw / 2),
            0,
            0,
            np.sin(yaw / 2),
        ]
        self.data.mocap_pos[0] = [*goal_xy, BLOCK_Z]
        mujoco.mj_forward(self.model, self.data)
        return self.obs()

    def obs(self) -> dict:
        tcp_quat, block_quat = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(tcp_quat, self.data.site_xmat[self.tcp])
        mujoco.mju_mat2Quat(block_quat, self.data.xmat[self.block])
        return {
            "tcp_pos": self.data.site_xpos[self.tcp].copy(),
            "tcp_quat": tcp_quat,
            "gripper_width": np.array([self.data.qpos[7] + self.data.qpos[8]]),
            "block_pos": self.data.xpos[self.block].copy(),
            "block_quat": block_quat,
            "goal_pos": self.data.mocap_pos[0].copy(),
        }

    def step(self, action: dict) -> dict:
        """Holds the action for one control step and returns the new observation."""
        pos, quat, gripper = (np.asarray(action[k], dtype=np.float64).reshape(-1) for k in
                              ("tcp_target_pos", "tcp_target_quat", "gripper_cmd"))  # fmt: skip
        for _ in range(self.substeps):
            self.data.ctrl[:7] = self._ik(pos, quat / np.linalg.norm(quat))
            self.data.ctrl[7] = np.clip(gripper[0], GRIPPER_CLOSED, GRIPPER_OPEN)
            mujoco.mj_step(self.model, self.data)
        return self.obs()

    def _ik(self, target_pos: np.ndarray, target_quat: np.ndarray, damping: float = 1e-3, max_dq: float = 0.1):
        """Joint targets (7,) one damped least-squares step closer to the TCP pose target.

        The null space of the 7-joint arm pulls the posture to the home posture.
        """
        data, q = self.data, self.data.qpos[:7]
        tcp_quat, tcp_inv, diff, error = np.empty(4), np.empty(4), np.empty(4), np.empty(6)
        mujoco.mju_mat2Quat(tcp_quat, data.site_xmat[self.tcp])
        mujoco.mju_negQuat(tcp_inv, tcp_quat)
        mujoco.mju_mulQuat(diff, target_quat, tcp_inv)
        error[:3] = target_pos - data.site_xpos[self.tcp]
        mujoco.mju_quat2Vel(error[3:], diff, 1.0)  # rotation vector from the current to the target orientation

        jac = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, data, jac[:3], jac[3:], self.tcp)
        jac = jac[:, :7]
        jac_pinv = jac.T @ np.linalg.inv(jac @ jac.T + damping * np.eye(6))  # 7 6
        dq = jac_pinv @ error + (np.eye(7) - jac_pinv @ jac) @ (self.home - q)
        dq *= min(1.0, max_dq / np.abs(dq).max())  # limit the step, keep its direction
        return np.clip(q + dq, *self.joint_range)

    def success(self, tolerance: float = 0.02) -> bool:
        """The block is on the floor at the goal, and the gripper is open."""
        error = self.data.xpos[self.block] - self.data.mocap_pos[0]
        return bool(
            np.linalg.norm(error[:2]) < tolerance and abs(error[2]) < 0.01 and self.obs()["gripper_width"] > 0.06
        )

    def render(self) -> np.ndarray:
        """Camera image (480, 640, 3) uint8."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 480, 640)
        self.renderer.update_scene(self.data, camera="front")
        return self.renderer.render().copy()


class Expert:
    """Scripted pick-and-place: moves the TCP target through a list of waypoints at a limited speed.

    Call it one time for each control step. It returns the action, in the format of the environment.
    """

    speed, yaw_speed = 0.3, 2.0  # of the TCP target: m/s and rad/s
    hover_z, grasp_z, place_z = 0.16, 0.012, 0.022  # TCP heights above the floor
    dwell = 12  # control steps to wait after a grip change

    def __init__(self, env: PickPlaceEnv):
        self.env = env
        obs = env.obs()
        block, goal = obs["block_pos"], obs["goal_pos"]
        w, z = obs["block_quat"][0], obs["block_quat"][3]
        yaw = (2 * np.arctan2(z, w) + np.pi / 4) % (np.pi / 2) - np.pi / 4  # a square block: grasp within 45 degrees
        self.waypoints = [  # (x, y, z, gripper)
            (*block[:2], self.hover_z, GRIPPER_OPEN),  # above the block
            (*block[:2], self.grasp_z, GRIPPER_OPEN),  # down
            (*block[:2], self.grasp_z, GRIPPER_CLOSED),  # grasp
            (*block[:2], self.hover_z, GRIPPER_CLOSED),  # lift
            (*goal[:2], self.hover_z, GRIPPER_CLOSED),  # carry
            (*goal[:2], self.place_z, GRIPPER_CLOSED),  # down
            (*goal[:2], self.place_z, GRIPPER_OPEN),  # release
            (*goal[:2], self.hover_z, GRIPPER_OPEN),  # up
        ]
        self.index, self.wait = 0, 0
        self.target_pos, self.target_yaw, self.yaw = obs["tcp_pos"].copy(), 0.0, yaw
        self.gripper = GRIPPER_OPEN

    @property
    def done(self) -> bool:
        return self.index >= len(self.waypoints)

    def __call__(self) -> dict:
        if not self.done:
            *goal_pos, gripper = self.waypoints[self.index]
            step = np.asarray(goal_pos) - self.target_pos
            distance = np.linalg.norm(step)
            max_step = self.speed * self.env.control_dt
            self.target_pos += step if distance <= max_step else step * max_step / distance
            max_turn = self.yaw_speed * self.env.control_dt
            self.target_yaw += np.clip(self.yaw - self.target_yaw, -max_turn, max_turn)
            arrived = distance <= max_step and np.linalg.norm(self.env.obs()["tcp_pos"] - goal_pos) < 0.01
            if gripper != self.gripper:  # a grip change: command it, then wait
                self.gripper, self.wait = gripper, self.dwell
            elif self.wait > 0:
                self.wait -= 1
            elif arrived:
                self.index += 1
        return {
            "tcp_target_pos": self.target_pos.copy(),
            "tcp_target_quat": down_quat(self.target_yaw),
            "gripper_cmd": np.array([self.gripper]),
        }
