#!/usr/bin/env python3
"""
Dual-arm tobacco leaf deboning demo in MuJoCo.

robot0 presses the leaf surface with a round rubber pad.
robot1 tracks the main vein with a thin needle/knife tip.
完整可运行的演示脚本（加载模型、检查场景、解 IK、生成轨迹、跑仿真循环）
"""

import argparse
import sys
import time

if sys.version_info[0] < 3:
    sys.stderr.write("This demo requires Python 3 and the mujoco Python package.\n")
    sys.stderr.write("The current 'python' command is Python {}.{}.\n".format(*sys.version_info[:2]))
    sys.exit(2)

import mujoco
import mujoco.viewer
import numpy as np


MODEL_PATH = "base_robot/scene.xml"

ROBOT0_JOINTS = [
    "robot0:ur5e:shoulder_pan_joint",
    "robot0:ur5e:shoulder_lift_joint",
    "robot0:ur5e:elbow_joint",
    "robot0:ur5e:wrist_1_joint",
    "robot0:ur5e:wrist_2_joint",
    "robot0:ur5e:wrist_3_joint",
]

ROBOT1_JOINTS = [
    "robot1:ur5e:shoulder_pan_joint",
    "robot1:ur5e:shoulder_lift_joint",
    "robot1:ur5e:elbow_joint",
    "robot1:ur5e:wrist_1_joint",
    "robot1:ur5e:wrist_2_joint",
    "robot1:ur5e:wrist_3_joint",
]

ROBOT0_ACTUATORS = [
    "robot0:ur5e:shoulder_pan",
    "robot0:ur5e:shoulder_lift",
    "robot0:ur5e:elbow",
    "robot0:ur5e:wrist_1",
    "robot0:ur5e:wrist_2",
    "robot0:ur5e:wrist_3",
]

ROBOT1_ACTUATORS = [
    "robot1:ur5e:shoulder_pan",
    "robot1:ur5e:shoulder_lift",
    "robot1:ur5e:elbow",
    "robot1:ur5e:wrist_1",
    "robot1:ur5e:wrist_2",
    "robot1:ur5e:wrist_3",
]

VEIN_SITES = ["vein_p{}".format(i) for i in range(9)] #对应于tobacco_leaf上9个叶脉点的site名称

#把一只手臂所有需要的索引打包在一起
class ArmSpec:
    def __init__(self, name, joints, actuators, site, qadr, dofadr, ctrladr, site_id):
        self.name = name
        self.joints = joints
        self.actuators = actuators
        self.site = site  #mujoco里位置和姿态的虚拟标记点
        self.qadr = qadr  #关节角在qpos数组中的起始索引
        self.dofadr = dofadr  #自由度在dof数组中的起始索引，通过data.qvel[dofadr]、data.qfrc_bias[dofadr]可以获取关节速度和关节力
        self.ctrladr = ctrladr #控制输入在ctrl数组中的起始索引
        self.site_id = site_id

#从名字找mujoco对象的索引也就是idx，如果找不到就报错
def obj_id(model, obj_type, name):
    idx = mujoco.mj_name2id(model, obj_type, name)
    if idx < 0:
        raise RuntimeError("Missing {}: {}".format(obj_type.name, name))
    return idx


def build_arm(
    model,
    name,
    joints,
    actuators,
    site,
):
    joint_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint) for joint in joints]
    actuator_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator) for actuator in actuators]

    return ArmSpec(
        name,
        joints,
        actuators,
        site,
        np.array([model.jnt_qposadr[jid] for jid in joint_ids], dtype=np.int32),
        np.array([model.jnt_dofadr[jid] for jid in joint_ids], dtype=np.int32),
        np.array(actuator_ids, dtype=np.int32),
        obj_id(model, mujoco.mjtObj.mjOBJ_SITE, site),
    )

#设置关节角
def set_arm_qpos(data, arm, q):
    data.qpos[arm.qadr] = q

#设置关节控制输入，也就是电机的目标位置或者力矩，取决于mujoco里actuator的类型，这里是位置控制，所以是目标位置
def set_arm_ctrl(data, arm, q):
    data.ctrl[arm.ctrladr] = q

#读取当前关节角度
def current_arm_q(data, arm):
    return data.qpos[arm.qadr].copy()

#把目标关节角裁到执行器限位
def clamp_to_ctrl_range(model, arm, q):
    q = q.copy()
    for i, ctrl_id in enumerate(arm.ctrladr):
        lo, hi = model.actuator_ctrlrange[ctrl_id]
        q[i] = np.clip(q[i], lo, hi)
    return q

#阻尼最小二乘法求解逆运动学
def solve_site_ik(
    model,
    data,
    arm,
    target_pos,
    seed_q,
    target_axis=None,
    local_axis_index=2,
    orient_weight=0.35,
    max_iters=120,
    damping=1e-3,
    step_limit=0.08,
    tol=1e-4,
    fixed_joint_indices=None,
    fixed_joint_values=None,
):
    """Damped least-squares IK for one arm site.

    target_axis aligns one local site axis to a world-frame direction.
    """
    q = seed_q.copy()
    if fixed_joint_indices is not None:
        fixed_joint_indices = np.asarray(fixed_joint_indices, dtype=np.int32)
        fixed_joint_values = np.asarray(fixed_joint_values, dtype=float)
        q[fixed_joint_indices] = fixed_joint_values
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    target_axis_norm = None
    if target_axis is not None:
        target_axis_norm = np.asarray(target_axis, dtype=float)
        target_axis_norm /= np.linalg.norm(target_axis_norm)

    for _ in range(max_iters):
        set_arm_qpos(data, arm, q)
        mujoco.mj_forward(model, data)
        pos_err = target_pos - data.site_xpos[arm.site_id]
        err_norm = float(np.linalg.norm(pos_err))

        axis_err = None
        if target_axis_norm is not None:
            site_mat = data.site_xmat[arm.site_id].reshape(3, 3)
            current_axis = site_mat[:, local_axis_index]
            axis_err = np.cross(current_axis, target_axis_norm)

        if err_norm < tol and (axis_err is None or np.linalg.norm(axis_err) < 0.015):
            break

        mujoco.mj_jacSite(model, data, jacp, jacr, arm.site_id)
        if axis_err is None:
            err = pos_err
            jac = jacp[:, arm.dofadr]
        else:
            err = np.concatenate([pos_err, orient_weight * axis_err])
            jac = np.vstack([jacp[:, arm.dofadr], orient_weight * jacr[:, arm.dofadr]])

        if axis_err is not None:
            lhs = np.dot(jac, jac.T) + damping * np.eye(6)
        else:
            lhs = np.dot(jac, jac.T) + damping * np.eye(3)
        dq = np.dot(jac.T, np.linalg.solve(lhs, err))
        step_norm = float(np.linalg.norm(dq))
        if step_norm > step_limit:
            dq *= step_limit / step_norm
        q = clamp_to_ctrl_range(model, arm, q + dq)
        if fixed_joint_indices is not None:
            q[fixed_joint_indices] = fixed_joint_values

    set_arm_qpos(data, arm, q)
    mujoco.mj_forward(model, data)
    residual = float(np.linalg.norm(target_pos - data.site_xpos[arm.site_id]))
    return q, residual

#把折线（9 个叶脉点）线性加密成更密的路径点。后续 IK 就在这些点上求解，得到关节空间路径。
def interpolate_polyline(points, samples_per_segment):
    samples = []
    for p0, p1 in zip(points[:-1], points[1:]):
        for s in range(samples_per_segment):
            alpha = s / float(samples_per_segment)
            samples.append((1.0 - alpha) * p0 + alpha * p1)
    samples.append(points[-1])
    return np.asarray(samples)

# 一阶、二阶、三阶导数在起终点都为零，运动最平滑，加速度冲击最小，是机器人轨迹规划里最常用的时间参数化
def minimum_jerk(alpha):
    alpha = np.clip(alpha, 0.0, 1.0)
    return alpha**3 * (10.0 - 15.0 * alpha + 6.0 * alpha**2)

# 读取传感器数据，这里主要是读取力传感器数据（末端力）
def sensor_vec(model, data, name):
    sid = obj_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    adr = model.sensor_adr[sid]
    dim = model.sensor_dim[sid]
    return data.sensordata[adr : adr + dim].copy()

# 计算两只手臂之间的碰撞次数
def count_inter_arm_collisions(model, data):
    collisions = 0
    for i in range(data.ncon):
        contact = data.contact[i]
        geom1 = model.geom(contact.geom1).name
        geom2 = model.geom(contact.geom2).name
        if ("robot0" in geom1 and "robot1" in geom2) or ("robot1" in geom1 and "robot0" in geom2):
            collisions += 1
    return collisions

# 读取刚体位置
def body_pos(model, data, name):
    body_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[body_id].copy()

# 读取自由关节的位姿和速度
def freejoint_state(model, data, joint_name):
    joint_id = obj_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    qadr = model.jnt_qposadr[joint_id]
    dadr = model.jnt_dofadr[joint_id]
    return qadr, dadr, data.qpos[qadr : qadr + 7].copy()

# 锁定自由关节的位姿和速度，防止在仿真中叶片漂移。真实的叶片是被夹在工作台和按压工具之间的，应该不会漂移。
def lock_freejoint_pose(model, data, joint_name, qpos_ref):
    joint_id = obj_id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    qadr = model.jnt_qposadr[joint_id]
    dadr = model.jnt_dofadr[joint_id]
    data.qpos[qadr : qadr + 7] = qpos_ref
    data.qvel[dadr : dadr + 6] = 0.0

# 检查模型中是否包含所需的刚体、site 和传感器
def check_required_elements(model):
    required_bodies = ["tobacco_leaf", "worktable", "robot0:press_tool", "robot1:knife_tool"]
    required_sites = ["robot0:press_site", "robot1:knife_tip"] + VEIN_SITES
    required_sensors = ["robot0:eef_force", "robot1:knife_tip_force", "leaf_position"]

    print("\nChecking key model elements:")
    for name in required_bodies:
        idx = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        print("  body   {:<26} id={}".format(name, idx))
    for name in required_sites:
        idx = obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name)
        print("  site   {:<26} id={}".format(name, idx))
    for name in required_sensors:
        idx = obj_id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        print("  sensor {:<26} id={}".format(name, idx))


def print_scene_summary(model, data, vein_points):
    leaf_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "tobacco_leaf")
    worktable_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "worktable")
    robot0_base_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "robot0:ur5e:base")
    robot1_base_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1:ur5e:base")

    print("\nConfirmed scene poses:")
    print("  robot0 base:     {}".format(data.xpos[robot0_base_id]))
    print("  robot1 base:     {}".format(data.xpos[robot1_base_id]))
    print("  worktable:       {}".format(data.xpos[worktable_id]))
    print("  tobacco leaf:    {}".format(data.xpos[leaf_id]))
    print("  main vein points in world frame:")
    for i, point in enumerate(vein_points):
        print("    p{}: {}".format(i, point))

'''
根据叶脉上的若干个 site 点，生成两只手臂的笛卡尔空间目标。返回值有 3 个：
press_above：压头先到的“悬停点”（叶面上方 10 cm）
press_on_leaf：压头真正压住叶子的接触点
刀尖完整路径（先到一个高点，再沿叶脉切割）
'''
def make_targets(vein_points, press_clearance=0.004, knife_contact_offset=0.001):
    leaf_surface_z = float(np.mean(vein_points[:, 2]))
    press_x_offset = 0.12  #x方向上压头偏离叶脉的距离，避免刀尖和压头碰撞
    vein_to_press_offset = 0.08 #压头在 y 方向上比叶脉最低点再往负方向偏 8 cm

    hold_point = np.array(
        [
            np.mean(vein_points[:, 0]) + press_x_offset,
            np.min(vein_points[:, 1]) - vein_to_press_offset,
            leaf_surface_z + press_clearance,
        ]
    )
    press_above = hold_point + np.array([0.0, 0.0, 0.10])
    press_on_leaf = hold_point.copy()

    cut_path = interpolate_polyline(vein_points, samples_per_segment=18)
    cut_path[:, 2] = leaf_surface_z + knife_contact_offset #让刀尖目标点略高于叶脉表面
    approach_path = cut_path.copy()
    approach_path[:, 2] += 0.07

    return press_above, press_on_leaf, np.vstack([approach_path[:1], cut_path])


def plan_ik_trajectory(
    model,
    data,
    arm,
    targets,
    seed_q,
    knife_axis_tilt=None,
):
    qs = []
    residuals = []
    q = seed_q.copy()

    for target in targets:
        q, residual = solve_site_ik(model, data, arm, target, q,target_axis=knife_axis_tilt,
            local_axis_index=2, # 对齐切刀工具自身的Z轴
            max_iters=180)
        qs.append(q.copy())
        residuals.append(residual)
    return np.asarray(qs), np.asarray(residuals)

'''
0–1000 robot0 从 home 最小加加速度走到压点上方再下压压叶
1000–1800 robot0 保持压住，robot1 走到路径起点上方准备切割
1800–5600 robot0 保持，robot1 沿路径插值前进真正切割
5600–结束 两臂同时最小加加速度回到 home收刀退场
'''
def run_demo(
    model,
    data,
    robot0,
    robot1,
    robot0_press_q,
    robot1_path_q,
    knife_targets,
    knife_contact_offset,
    viewer=None,
    max_steps=6500,
    lock_leaf=False,
):
    robot0_home = current_arm_q(data, robot0)
    robot1_home = current_arm_q(data, robot1)
    leaf_initial_pos = body_pos(model, data, "tobacco_leaf")
    vein_site_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in VEIN_SITES]
    _, _, leaf_qpos_ref = freejoint_state(model, data, "leaf_free")
    max_leaf_drift = 0.0

    for step in range(max_steps):
        step_start = time.time()

        if step < 1000:
            alpha = minimum_jerk(step / 1000.0) #限制每个step的最大关节角度变化，避免机器人动作过快
            set_arm_ctrl(data, robot0, (1.0 - alpha) * robot0_home + alpha * robot0_press_q)
            set_arm_ctrl(data, robot1, robot1_home)
            phase = "approach press point"
        elif step < 1800:
            set_arm_ctrl(data, robot0, robot0_press_q)
            set_arm_ctrl(data, robot1, robot1_path_q[0])
            phase = "press leaf"
        elif step < 5600:
            alpha = (step - 1800) / 3800.0
            path_index = int(np.clip(alpha * (len(robot1_path_q) - 1), 0, len(robot1_path_q) - 1))
            set_arm_ctrl(data, robot0, robot0_press_q)
            set_arm_ctrl(data, robot1, robot1_path_q[path_index])
            phase = "trace main vein"
        else:
            alpha = minimum_jerk((step - 5600) / max(1.0, max_steps - 5600))
            set_arm_ctrl(data, robot0, (1.0 - alpha) * robot0_press_q + alpha * robot0_home)
            set_arm_ctrl(data, robot1, (1.0 - alpha) * robot1_path_q[-1] + alpha * robot1_home)
            phase = "retract"

        mujoco.mj_step(model, data)
        if lock_leaf:
            lock_freejoint_pose(model, data, "leaf_free", leaf_qpos_ref)
            mujoco.mj_forward(model, data)
        leaf_drift = float(np.linalg.norm(body_pos(model, data, "tobacco_leaf")[:2] - leaf_initial_pos[:2]))
        max_leaf_drift = max(max_leaf_drift, leaf_drift)

        if step % 200 == 0:
            knife_force = sensor_vec(model, data, "robot1:knife_tip_force")
            press_force = sensor_vec(model, data, "robot0:eef_force")
            collisions = count_inter_arm_collisions(model, data)
            if step < 1800:
                path_index = 0
            elif step < 5600:
                alpha = (step - 1800) / 3800.0
                path_index = int(np.clip(alpha * (len(knife_targets) - 1), 0, len(knife_targets) - 1))
            else:
                path_index = len(knife_targets) - 1
            current_vein_points = np.asarray([data.site_xpos[idx].copy() for idx in vein_site_ids])
            current_cut_path = interpolate_polyline(current_vein_points, samples_per_segment=18)
            current_cut_path[:, 2] = float(np.mean(current_vein_points[:, 2])) + knife_contact_offset
            current_knife_targets = np.vstack([current_cut_path[:1] + np.array([0.0, 0.0, 0.07]), current_cut_path])
            knife_error = float(
                np.linalg.norm(data.site_xpos[robot1.site_id] - current_knife_targets[path_index])
            )
            sys.stdout.write(
                "\rstep={:5d} phase={:<18} knife_force={:6.3f}N "
                "press_force={:6.3f}N leaf_drift={:6.4f}m knife_err={:6.4f}m "
                "inter_arm_collisions={}".format(
                    step,
                    phase,
                    np.linalg.norm(knife_force),
                    np.linalg.norm(press_force),
                    leaf_drift,
                    knife_error,
                    collisions,
                )
            )
            sys.stdout.flush()

        if viewer is not None:
            viewer.sync()
            elapsed = time.time() - step_start
            wait = model.opt.timestep - elapsed
            if wait > 0:
                time.sleep(wait)

    final_leaf_drift = float(np.linalg.norm(body_pos(model, data, "tobacco_leaf")[:2] - leaf_initial_pos[:2]))
    print("\nLeaf drift: final={:.5f} m, max={:.5f} m".format(final_leaf_drift, max_leaf_drift))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", help="Run without opening the MuJoCo viewer.")
    parser.add_argument("--steps", type=int, default=6500, help="Number of simulation steps to run.")
    parser.add_argument(
        "--press-wrist3-offset",
        type=float,
        default=np.deg2rad(90.0),
        help="Extra robot0 wrist_3 rotation in radians to turn the press pad away from robot1.",
    )
    parser.add_argument(
        "--press-clearance",
        type=float,
        default=0.004,
        help="Robot0 press-site height above the vein sites while holding the leaf.",
    )
    parser.add_argument(
        "--knife-contact-offset",
        type=float,
        default=0.005,
        help="Knife path height above the mean vein-site surface.",
    )
    parser.add_argument(
        "--lock-leaf",
        action="store_true",
        help="Keep the tobacco leaf freejoint pose fixed for trajectory and collision debugging.",
    )
    args = parser.parse_args()

    print("Loading model: {}".format(MODEL_PATH))
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    print("Model loaded: nq={}, nv={}, nu={}, nbody={}".format(model.nq, model.nv, model.nu, model.nbody))

    check_required_elements(model)

    robot0 = build_arm(model, "robot0", ROBOT0_JOINTS, ROBOT0_ACTUATORS, "robot0:press_site")
    robot1 = build_arm(model, "robot1", ROBOT1_JOINTS, ROBOT1_ACTUATORS, "robot1:knife_tip")

    robot0_home = np.array([0.15, -1.70, 1.80, -1.35, -1.57, args.press_wrist3_offset])
    robot1_home = np.array([0.20, -1.70, 1.80, -1.35, -1.57, 0.0])
    set_arm_qpos(data, robot0, robot0_home)
    set_arm_qpos(data, robot1, robot1_home)
    set_arm_ctrl(data, robot0, robot0_home)
    set_arm_ctrl(data, robot1, robot1_home)
    mujoco.mj_forward(model, data)

    vein_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in VEIN_SITES]
    vein_points = np.asarray([data.site_xpos[idx].copy() for idx in vein_ids])
    print_scene_summary(model, data, vein_points)

    press_above, press_on_leaf, knife_targets = make_targets(
        vein_points,
        press_clearance=args.press_clearance,
        knife_contact_offset=args.knife_contact_offset,
    )
    print("\nTask targets:")
    print("  press approach:  {}".format(press_above))
    print("  press contact:   {}".format(press_on_leaf))
    print("  knife path size: {} points".format(len(knife_targets)))
    print("  knife start/end: {} -> {}".format(knife_targets[1], knife_targets[-1]))

    print("\nSolving IK targets...")
    press_axis_down = np.array([0.0, 0.0, -1.0])
    robot0_q_above, robot0_above_residual = solve_site_ik(
        model,
        data,
        robot0,
        press_above,
        robot0_home,
        target_axis=press_axis_down,
        local_axis_index=2,
        max_iters=180,
        fixed_joint_indices=[5],
        fixed_joint_values=[args.press_wrist3_offset],
    )
    robot0_press_q, robot0_press_residual = solve_site_ik(
        model,
        data,
        robot0,
        press_on_leaf,
        robot0_q_above,
        target_axis=press_axis_down,
        local_axis_index=2,
        max_iters=180,
        tol=2e-4,
        fixed_joint_indices=[5],
        fixed_joint_values=[args.press_wrist3_offset],
    )
    robot1_path_q, robot1_residuals = plan_ik_trajectory(model, data, robot1, knife_targets, robot1_home)

    set_arm_qpos(data, robot0, robot0_home)
    set_arm_qpos(data, robot1, robot1_home)
    set_arm_ctrl(data, robot0, robot0_home)
    set_arm_ctrl(data, robot1, robot1_home)
    mujoco.mj_forward(model, data)

    print("  robot0 press approach residual: {:.5f} m".format(robot0_above_residual))
    print("  robot0 press contact residual:  {:.5f} m".format(robot0_press_residual))
    print(
        "  robot1 knife residuals: "
        "mean={:.5f} m, max={:.5f} m".format(np.mean(robot1_residuals), np.max(robot1_residuals))
    )

    if args.headless:
        run_demo(
            model,
            data,
            robot0,
            robot1,
            robot0_press_q,
            robot1_path_q,
            knife_targets,
            args.knife_contact_offset,
            max_steps=args.steps,
            lock_leaf=args.lock_leaf,
        )
        return

    print("\nLaunching MuJoCo viewer. Press ESC to exit.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.azimuth = 150
        viewer.cam.elevation = -25
        viewer.cam.distance = 1.6
        viewer.cam.lookat[:] = [0.25, 0.35, 0.9]
        run_demo(
            model,
            data,
            robot0,
            robot1,
            robot0_press_q,
            robot1_path_q,
            knife_targets,
            args.knife_contact_offset,
            viewer=viewer,
            max_steps=args.steps,
            lock_leaf=args.lock_leaf,
        )


if __name__ == "__main__":
    main()
