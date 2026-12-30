#!/usr/bin/env python3
"""Collect no-image ACT-style demonstrations for tobacco deboning.

This script stores structured observations instead of camera images. The
demonstration policy is scripted, and each episode randomizes the leaf pose.
Targets come from the physical vein sites, without independent point noise.

HDF5 layout:

    /observations/qpos             (T, 12)
    /observations/qvel             (T, 12)
    /observations/leaf_pose        (T, 7)
    /observations/vein_points      (T, 9, 3)
    /observations/knife_targets    (T, N, 3)
    /observations/current_target   (T, 3)
    /observations/next_targets     (T, K, 3)
    /observations/progress         (T, 1)
    /observations/phase            (T, 1)
    /observations/force            (T, 6)
    /observations/contact_force    (T, 2)  pad/leaf and blade/leaf normal force
    /action                        (T, 12)
"""

import argparse
import os
import time

import h5py
import mujoco
import mujoco.viewer
import numpy as np

# from record_tobacco_episodes import (
#     TASK_NAME,
#     configure_viewer,
#     concat_arm_q,
#     concat_arm_qvel,
#     compensated_position_command,
#     blend,
#     quat_from_yaw,
#     quat_mul,
#     reset_scene,
#     scripted_action_for_step,
# )
from test_tobacco_model import (
    MODEL_PATH,
    VEIN_SITES,
    body_pos,
    freejoint_state,
    lock_freejoint_pose,
    interpolate_polyline,
    obj_id,
    plan_ik_trajectory,
    sensor_vec,
    set_arm_ctrl,
    set_arm_qpos,
    solve_site_ik,
    build_arm,
    minimum_jerk,
    ROBOT0_ACTUATORS,
    ROBOT0_JOINTS,
    ROBOT1_ACTUATORS,
    ROBOT1_JOINTS
)


TASK_NAME = "sim_tobacco_debone_scripted"

#设置相机角度、距离、观察中心点
def configure_viewer(viewer):
    viewer.cam.azimuth = 150
    viewer.cam.elevation = -25
    viewer.cam.distance = 1.6
    viewer.cam.lookat[:] = [0.25, 0.35, 0.9]

#工具函数，将两个机械臂各自6个关节角拼接成一个12维的关节角向量
def concat_arm_q(data, robot0, robot1):
    return np.concatenate([data.qpos[robot0.qadr], data.qpos[robot1.qadr]])

#工具函数，将两个机械臂各自6个关节速度拼接成一个12维的关节速度向量
def concat_arm_qvel(data, robot0, robot1):
    return np.concatenate([data.qvel[robot0.dofadr], data.qvel[robot1.dofadr]])

#这个函数把绕 Z 轴的旋转角度转换为四元数。
def quat_from_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_mul(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])

#场景初始化和烟叶随机化，定义了两个机械臂的初始关节角，每个 episode 开始时都会进行初始化。
def reset_scene(model, data, rng, leaf_xy_noise=0.0, leaf_yaw_noise=0.0,
                press_wrist3_offset=np.pi / 2):
    mujoco.mj_resetData(model, data)
    robot0 = build_arm(model, "robot0", ROBOT0_JOINTS, ROBOT0_ACTUATORS, "robot0:press_site")
    robot1 = build_arm(model, "robot1", ROBOT1_JOINTS, ROBOT1_ACTUATORS, "robot1:knife_tip")
    home0 = np.array([0.15, -1.70, 1.80, -1.35, -1.57, press_wrist3_offset])
    home1 = np.array([0.20, -1.70, 1.80, -1.35, -1.57, 0.0])
    for arm, home in [(robot0, home0), (robot1, home1)]:
        set_arm_qpos(data, arm, home)
        set_arm_ctrl(data, arm, home)
    qadr, dadr, pose = freejoint_state(model, data, "leaf_free") #拿到烟叶的自由关节在 qpos 和 qvel 中的索引，以及当前位姿
    if leaf_xy_noise > 0:
        pose[:2] += rng.uniform(-leaf_xy_noise, leaf_xy_noise, 2) #在 x 和 y 方向上随机扰动烟叶位置
    if leaf_yaw_noise > 0:
        pose[3:] = quat_mul(quat_from_yaw(rng.uniform(-leaf_yaw_noise, leaf_yaw_noise)), pose[3:])
    data.qpos[qadr:qadr + 7] = pose
    data.qvel[dadr:dadr + 6] = 0
    mujoco.mj_forward(model, data)
    return robot0, robot1, home0, home1, pose

# 先用 minimum_jerk 处理进度参数，再在两个关节角向量之间插值
def blend(a, b, alpha):
    alpha = minimum_jerk(alpha)
    return (1 - alpha) * a + alpha * b

# 根据仿真步数决定动作阶段：robot0 接近并压叶，robot1 接近叶脉并走刀，最后撤回
def scripted_action_for_step(step, max_steps, robot0_home, robot1_home,
                             robot0_press_q, robot1_path_q, robot0_above_q=None):
    """Approach, lower, trace continuously, then lift before returning home.

    Path element 0 is above the first vein point; elements 1: are the cut.
    """
    above0 = robot0_press_q if robot0_above_q is None else robot0_above_q
    if step < 600:
        return blend(robot0_home, above0, step / 600.0), robot1_home
    if step < 1000:
        return blend(above0, robot0_press_q, (step - 600) / 400.0), robot1_home
    if step < 1400:
        return robot0_press_q, blend(robot1_home, robot1_path_q[0], (step - 1000) / 400.0)
    if step < 1800:
        return robot0_press_q, blend(robot1_path_q[0], robot1_path_q[1], (step - 1400) / 400.0)
    if step < 5600:
        coordinate = 1 + np.clip((step - 1800) / 3799.0, 0, 1) * (len(robot1_path_q) - 2)
        index = min(int(coordinate), len(robot1_path_q) - 2)
        alpha = coordinate - index
        return robot0_press_q, (1 - alpha) * robot1_path_q[index] + alpha * robot1_path_q[index + 1]
    # The collector overrides withdrawal with a vertical lift before returning.
    alpha = (step - 5600) / max(1.0, max_steps - 5601)
    return blend(robot0_press_q, robot0_home, alpha), blend(robot1_path_q[-1], robot1_home, alpha)

#这里的重力补偿相当于微调目标位置。`return np.clip(command, limits[:, 0], limits[:, 1])` 返回的仍然是位置控制指令，单位是弧度，不是力矩。
#根据 qfrc_bias 估算重力等动力学作用，再提前补一部分，不必等关节先下垂、产生位置误差。
#代码把估算出的补偿力矩除以位置伺服的增益，换算成一个小的角度偏移
def compensated_position_command(model, data, arm, target, velocity=None):
    """Feed forward joint bias torque through the scene's position servos.

    The returned value is the actual actuator command and must be recorded as
    action. No unrecorded external forces are applied to either arm or leaf.
    """
    gain = model.actuator_gainprm[arm.ctrladr, 0]
    command = target + data.qfrc_bias[arm.dofadr] / gain
    if velocity is not None:
        command -= model.actuator_biasprm[arm.ctrladr, 2] * velocity / gain
    limits = model.actuator_ctrlrange[arm.ctrladr]
    return np.clip(command, limits[:, 0], limits[:, 1])


NOIMG_TASK_NAME = TASK_NAME + "_noimg"

# episode 阶段编号：后面会作为 phase 写入数据集，方便 ACT 训练时知道当前动作阶段。
PHASE_APPROACH_PRESS = 0
PHASE_PRESS_LEAF = 1
PHASE_TRACE_VEIN = 2
PHASE_RETRACT = 3


def get_leaf_pose(model, data):
    """读取烟叶 freejoint 的 7 维位姿：[x, y, z, qw, qx, qy, qz]。位置+四元数。"""
    qadr, _, pose = freejoint_state(model, data, "leaf_free")
    return data.qpos[qadr : qadr + 7].copy() if pose is not None else pose


def set_leaf_pose(model, data, leaf_pose):
    """直接写入烟叶位姿，并清零 freejoint 速度，避免随机化后残留运动。"""
    joint_id = obj_id(model, mujoco.mjtObj.mjOBJ_JOINT, "leaf_free")
    qadr = model.jnt_qposadr[joint_id]
    dadr = model.jnt_dofadr[joint_id]
    data.qpos[qadr : qadr + 7] = leaf_pose
    data.qvel[dadr : dadr + 6] = 0.0
    mujoco.mj_forward(model, data)


def randomize_leaf_pose(model, data, rng, xy_noise, yaw_noise):
    """对烟叶平面位置和 yaw 角做随机扰动，用于生成多样化 episode。"""
    leaf_pose = get_leaf_pose(model, data).copy()
    if xy_noise > 0.0:
        leaf_pose[:2] += rng.uniform(-xy_noise, xy_noise, size=2)
    if yaw_noise > 0.0:
        yaw_delta = rng.uniform(-yaw_noise, yaw_noise)
        leaf_pose[3:7] = quat_mul(quat_from_yaw(yaw_delta), leaf_pose[3:7])
    set_leaf_pose(model, data, leaf_pose)
    return leaf_pose

#随机化烟叶实体位姿，再从实体上读取主叶脉坐标，本函数只负责读取N*3的主叶脉坐标
def randomized_vein_points(model, data, rng, y_noise, z_noise):
    """Read the physical vein after leaf-pose randomization.

    Retain the old call signature, but reject noise that only moves labels.
    """
    if y_noise != 0 or z_noise != 0:
        raise ValueError("Vein point noise does not deform the physical vein. Use "
                         "--vein-y-noise 0 --vein-z-noise 0; randomize leaf pose instead.")
    vein_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in VEIN_SITES]
    base_points = np.asarray([data.site_xpos[idx].copy() for idx in vein_ids])
    return base_points

#生成压叶目标、压叶上方的接近目标、以及刀尖目标路径。它用叶片旋转矩阵把叶片局部坐标转换到世界坐标；再把 9 个叶脉点插值加密，并在路径起点前增加一个抬高的接近点。
def collection_targets(model, data, vein_points, press_clearance, knife_contact_offset):
    """Place the pad on the leaf and preserve the physical vein's 3D path."""
    leaf_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "tobacco_leaf")
    rotation = data.xmat[leaf_id].reshape(3, 3)
    normal = rotation[:, 2]  #获取烟叶的旋转矩阵，并把第三列作为法向量，因为矩阵第三列表示烟叶局部坐标系 Z 轴在世界坐标系中的方向
    # Keep the 6 cm pad clear of the vein; target its bottom face near the
    # ellipsoid surface, rather than above the elevated vein sites.
    press_on_leaf = data.xpos[leaf_id] + rotation.dot(
        np.array([0.065, -0.050, 0.0008 + press_clearance])) #先确定一个按压点在烟叶局部坐标系中的位置，然后通过旋转矩阵转换到世界坐标系下，得到按压点的世界坐标 P_world=R*P_local+T_leaf
    press_above = press_on_leaf + 0.10 * normal
    cut = interpolate_polyline(vein_points, samples_per_segment=18) #对烟叶主叶脉9个点插值成稠密的路径点
    cut += knife_contact_offset * normal  #刀尖目标点在烟叶表面法线上方偏移 knife_contact_offset 个单位，避免刀尖和烟叶发生碰撞
    return press_above, press_on_leaf, np.vstack([cut[:1] + 0.07 * normal, cut]) #在正式切割之前，先增加一个位于第一刀目标上方 7 cm 的接近点。

#遍历 MuJoCo 接触点，统计 robot0 和 robot1 之间的碰撞。
def count_inter_arm_collisions(model, data):
    """Use body names too: most arm collision geoms have no name."""
    count = 0
    for contact in data.contact[:data.ncon]:
        bodies = [model.body(int(model.geom_bodyid[g])).name or ""
                  for g in (contact.geom1, contact.geom2)]
        count += (bodies[0].startswith("robot0:") and bodies[1].startswith("robot1:")) or (
            bodies[0].startswith("robot1:") and bodies[1].startswith("robot0:"))
    return count

#从接触解算器读取 press pad/leaf 和 blade/leaf 的法向接触力。它统计的是接触力，不等于力传感器读数。
def leaf_contact_forces(model, data):
    """Sum actual normal contact forces, independent of wrist sensor loads."""
    totals = np.zeros(2)
    for index, contact in enumerate(data.contact[:data.ncon]):
        names = [model.geom(int(g)).name or "" for g in (contact.geom1, contact.geom2)]
        if not any(name == "leaf_body" or name.startswith("vein") for name in names):
            continue
        for tool, name in enumerate(("robot0:press_pad", "robot1:blade")):
            if name in names:
                force = np.zeros(6)
                mujoco.mj_contactForce(model, data, index, force)
                totals[tool] += max(0.0, force[0])
    return totals


def configure_collection_physics(model, contact_timeconst):
    """Use compliant leaf/pad/table contacts for the thin free rigid body.

    Runtime-only settings; scene.xml and the standalone demo stay unchanged.
    Set the time constant to zero to retain the XML contact parameters.
    """
    if contact_timeconst == 0:
        return
    if contact_timeconst < 2 * model.opt.timestep:
        raise ValueError("--contact-timeconst must be zero or at least twice the timestep")
    model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    model.opt.iterations = 100
    model.opt.tolerance = 1e-10
    for name in ("leaf_body", "robot0:press_pad", "worktable_top"):
        geom_id = obj_id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        model.geom_solref[geom_id] = [contact_timeconst, 1.0]
        model.geom_solimp[geom_id] = [0.9, 0.95, 0.001, 0.5, 2.0]

#为一条 episode 规划关节轨迹。robot0 对压叶位置求 IK，robot1 对每个刀尖路径点连续求 IK。规划过程中会暂时改写仿真关节状态，所以函数末尾把双臂恢复到 home。
def plan_scripted_episode_from_vein(
    model,
    data,
    robot0,
    robot1,
    robot0_home,
    robot1_home,
    vein_points,
    press_clearance,
    knife_contact_offset,
    press_wrist3_offset,
):
    """根据主脉点规划一次脚本示教所需的双臂目标轨迹。

    输入:
        model/data: MuJoCo 模型和当前仿真状态。
        robot0/robot1: 两个机械臂的 ArmSpec，robot0 负责按压，robot1 负责走刀。
        robot0_home/robot1_home: 双臂初始关节角。
        vein_points: 叶片位姿随机化后的实体主脉点，世界坐标系下形状为 (9, 3)。
        press_clearance: 按压点相对叶面的高度余量。
        knife_contact_offset: 刀尖目标相对主脉表面的高度偏置。
        press_wrist3_offset: robot0 wrist_3 固定角，用于稳定按压工具姿态。

    返回:
        robot0_press_q: robot0 按压叶片时的目标关节角。
        robot1_path_q: robot1 沿主脉走刀的关节角序列，每个点对应一个 knife target。
        plan_info: 规划元信息，包含 vein_points、knife_targets 和 IK 残差。

    算法流程:
        1. 由主脉点生成按压点、接近点和刀尖轨迹点。
        2. 对 robot0 的按压位姿求一次 IK。
        3. 对 robot1 的整条刀尖轨迹逐点求 IK，得到专家示教轨迹。
        4. 规划结束后恢复双臂到 home，保证后续采集从统一状态开始。
    """
    # 由主脉点生成按压位置和切刀接触轨迹：robot0 负责压叶，robot1 负责沿主脉走刀。
    press_above, press_on_leaf, knife_targets = collection_targets(
        model, data, vein_points,
        press_clearance=press_clearance,
        knife_contact_offset=knife_contact_offset,
    )

    # 先求 robot0 在叶面上方和压叶位置的 IK，末端 z 轴保持朝下。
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
        fixed_joint_values=[press_wrist3_offset],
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
        fixed_joint_values=[press_wrist3_offset],
    )
    # 切刀相对于垂直向下倾斜 15 度，可以降低与按压机械臂发生碰撞的概率。
    tilt_angle = np.deg2rad(-15.0)
    knife_axis_tilt = np.array([
        0.0,
        np.sin(tilt_angle),     # 向世界 Y 负方向倾斜。
        -np.cos(tilt_angle)     # 主方向依然向下。
    ])
    robot1_path_q, robot1_residuals = plan_ik_trajectory(model, data, robot1, knife_targets, robot1_home, knife_axis_tilt=knife_axis_tilt)

    # IK 规划会改动仿真状态；规划结束后把双臂恢复到 home，保证采集从统一初始状态开始。
    set_arm_qpos(data, robot0, robot0_home)
    set_arm_qpos(data, robot1, robot1_home)
    set_arm_ctrl(data, robot0, robot0_home)
    set_arm_ctrl(data, robot1, robot1_home)
    mujoco.mj_forward(model, data)

    return robot0_press_q, robot1_path_q, {
        "vein_points": vein_points,
        "robot0_above_q": robot0_q_above,
        "knife_targets": knife_targets,
        "robot0_above_residual": float(robot0_above_residual),
        "robot0_press_residual": float(robot0_press_residual),
        "robot1_residual_mean": float(np.mean(robot1_residuals)),
        "robot1_residual_max": float(np.max(robot1_residuals)),
    }


def phase_and_progress(step, max_steps):
    """将仿真步数映射为动作阶段和该阶段内的归一化进度。"""
    if step < 1000:
        return PHASE_APPROACH_PRESS, np.clip(step / 1000.0, 0.0, 1.0)
    if step < 1800:
        return PHASE_PRESS_LEAF, np.clip((step - 1000) / 800.0, 0.0, 1.0)
    if step < 5600:
        return PHASE_TRACE_VEIN, np.clip((step - 1800) / 3800.0, 0.0, 1.0)
    return PHASE_RETRACT, np.clip((step - 5600) / max(1.0, max_steps - 5600), 0.0, 1.0)


def target_index_for_step(step, knife_targets):
    """根据当前步数确定切刀此刻应该跟踪的轨迹点索引。"""
    if step < 1800:
        return 0 if step < 1400 else 1
    if step < 5600:
        alpha = (step - 1800) / 3799.0
        return 1 + int(np.clip(alpha * (len(knife_targets) - 2), 0, len(knife_targets) - 2))
    return len(knife_targets) - 1

#取当前点之后的一段刀尖目标序列，作为 ACT 的局部路径提示
def next_targets_for_index(knife_targets, target_idx, horizon):
    """取未来 horizon 个切刀目标点，作为无图像策略的局部轨迹提示。"""
    indices = np.clip(np.arange(target_idx, target_idx + horizon), 0, len(knife_targets) - 1)
    return knife_targets[indices]


def evaluate_success(
    episode_meta,
    max_leaf_drift,
    trace_errors,
    covered_indices,
    num_targets,
    args,
):
    """汇总轨迹误差、覆盖率、碰撞等指标，并判定该 episode 是否成功。

    输入:
        episode_meta: 当前 episode 的规划残差、碰撞数等元信息。
        max_leaf_drift: 采集过程中烟叶在桌面平面内的最大漂移。
        trace_errors: 走刀阶段 knife tip 到目标轨迹点的距离误差序列。
        covered_indices: 走刀阶段被访问过的目标点索引集合。
        num_targets: knife_targets 的总数，用于计算 coverage。
        args: 命令行阈值参数，例如 max_trace_error、max_leaf_drift、min_coverage。

    返回:
        success: bool，是否通过当前质量筛选。
        metrics: dict，包含 mean/max/p95 trace error 和 coverage。
    """
    trace_errors = np.asarray(trace_errors, dtype=float)
    if len(trace_errors) == 0:
        mean_trace_error = np.inf
        max_trace_error = np.inf
        p95_trace_error = np.inf
    else:
        mean_trace_error = float(np.mean(trace_errors))
        max_trace_error = float(np.max(trace_errors))
        p95_trace_error = float(np.percentile(trace_errors, 95))

    coverage = len(covered_indices) / float(max(1, num_targets))
    success = (
        episode_meta["inter_arm_collisions"] == 0
        and episode_meta["robot0_press_residual"] <= args.max_ik_residual
        and episode_meta["robot1_residual_max"] <= args.max_ik_residual
        and max_trace_error <= args.max_trace_error
        and max_leaf_drift <= args.max_leaf_drift
        and coverage >= args.min_coverage
        and episode_meta["press_contact_fraction"] >= args.min_press_contact
        and episode_meta["knife_contact_fraction"] >= args.min_knife_contact
        and episode_meta["max_press_contact_force"] <= args.max_press_force
    )
    return bool(success), {
        "mean_trace_error": mean_trace_error,
        "max_trace_error": max_trace_error,
        "p95_trace_error": p95_trace_error,
        "coverage": float(coverage),
    }

#采集核心函数，完成随机化、规划、逐步控制、观测记录和质量评价。`qpos`、`qvel` 等是观测；`action` 保存发送给位置 actuator 的控制量。
def collect_episode(model, data, args, rng, viewer=None):
    """采集一个 episode：随机化场景、运行脚本策略、记录观测和动作。

    输入:
        model/data: MuJoCo 模型和仿真状态。
        args: 采集参数，包含 steps、record_every、随机扰动幅度和成功阈值。
        rng: numpy 随机数生成器，用于叶片位姿扰动。
        viewer: 可选 MuJoCo viewer；为 None 时无界面采集。

    返回:
        records: dict，保存 ACT 训练所需的时间序列数据。
            /observations 下会写入 qpos、qvel、leaf_pose、vein_points、
            current_target、next_targets、progress、phase、force；
            /action 保存双臂 12 维关节位置专家命令。
        episode_meta: dict，保存 success、coverage、trace error、IK residual 等元信息。

    算法流程:
        1. 重置双臂和烟叶，随机化叶片位姿并读取实体主脉点。
        2. 用 IK 预先规划脚本专家轨迹，得到 robot0 按压关节角和 robot1 走刀关节序列。
        3. 仿真循环中按 step 查询脚本专家动作，并写入 actuator 控制。
        4. 每隔 record_every 个 MuJoCo step 记录一次观测和专家 action，形成低频 ACT 数据。
        5. 采集结束后统计轨迹误差、叶片漂移、碰撞和 coverage，判定样本质量。
    """
    configure_collection_physics(model, args.contact_timeconst)
    # reset_scene 先恢复机器人和烟叶基础状态；烟叶随机化在下面单独处理，方便记录参考位姿。
    robot0, robot1, robot0_home, robot1_home, leaf_qpos_ref = reset_scene(
        model,
        data,
        rng,
        leaf_xy_noise=0.0,
        leaf_yaw_noise=0.0,
        press_wrist3_offset=args.press_wrist3_offset,
    )
    # 每个 episode 随机扰动烟叶位姿，实体主脉随叶片一起移动。
    leaf_qpos_ref = randomize_leaf_pose(
        model,
        data,
        rng,
        xy_noise=args.leaf_xy_noise,
        yaw_noise=np.deg2rad(args.leaf_yaw_noise_deg),
    )
    # Let the leaf settle onto the table before planning. Compensate arm
    # gravity through the same position commands used during collection.
    for _ in range(200):
        for arm, home in ((robot0, robot0_home), (robot1, robot1_home)):
            set_arm_ctrl(data, arm, compensated_position_command(model, data, arm, home))
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    leaf_qpos_ref = get_leaf_pose(model, data)
    vein_points = randomized_vein_points(
        model,
        data,
        rng,
        y_noise=args.vein_y_noise,
        z_noise=args.vein_z_noise,
    )

    # 基于随机后的主脉规划脚本示教轨迹，后续每步只按时间索引取目标关节角。
    robot0_press_q, robot1_path_q, plan_info = plan_scripted_episode_from_vein(
        model,
        data,
        robot0,
        robot1,
        robot0_home,
        robot1_home,
        vein_points,
        args.press_clearance,
        args.knife_contact_offset,
        args.press_wrist3_offset,
    )
    knife_targets = plan_info["knife_targets"]
    leaf_initial_pos = body_pos(model, data, "tobacco_leaf")
    leaf_id = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, "tobacco_leaf")
    rotation = data.xmat[leaf_id].reshape(3, 3)
    local_knife_targets = (knife_targets - data.xpos[leaf_id]).dot(rotation)
    vein_ids = [obj_id(model, mujoco.mjtObj.mjOBJ_SITE, name) for name in VEIN_SITES]
    # Solve a vertical withdrawal before the return to home, keeping robot0
    # pressed until the blade clears the vein.
    lift_target = knife_targets[-1] + np.array([0.0, 0.0, 0.07])
    knife_lift_q, lift_residual = solve_site_ik(model, data, robot1, lift_target, robot1_path_q[-1],
                                              max_iters=180)
    set_arm_qpos(data, robot1, robot1_home)
    mujoco.mj_forward(model, data)

    #根据当前仿真步数，返回双臂此刻的目标关节角 (q0, q1)。
    #在基础动作计划的撤离段上加了一个“先抬刀，再回 home”的步骤，避免刀尖还贴着叶脉时就横向撤走。
    def desired_action(step):
        q0, q1 = scripted_action_for_step(
            step, args.steps, robot0_home, robot1_home, robot0_press_q, robot1_path_q,
            robot0_above_q=plan_info["robot0_above_q"])
        if step >= 5600:
            lift_end = 5600 + max(1, min(300, (args.steps - 5600) // 2))
            if step < lift_end:
                q0 = robot0_press_q
                q1 = blend(robot1_path_q[-1], knife_lift_q,
                           (step - 5600) / float(lift_end - 5600))
            else:
                alpha = (step - lift_end) / max(1.0, args.steps - lift_end - 1)
                q0 = blend(robot0_press_q, robot0_home, alpha)
                q1 = blend(knife_lift_q, robot1_home, alpha)
        return q0, q1

    # records 中的键名会直接写入 HDF5；这里不存图像，只存结构化状态和局部目标。
    records = {
        "qpos": [],
        "qvel": [],
        "leaf_pose": [],
        "vein_points": [],
        "knife_targets": [],
        "current_target": [],
        "next_targets": [],
        "progress": [],
        "phase": [],
        "force": [],
        "contact_force": [],
        "action": [],
    }

    trace_errors = []
    covered_indices = set()
    max_leaf_drift = 0.0
    collision_peak = 0
    press_contact_steps = knife_contact_steps = trace_steps = 0
    max_press_force = 0.0
    for step in range(args.steps):
        step_start = time.time()
        # 脚本策略输出双臂当前目标关节角，作为 ACT 训练时监督学习的专家 action。
        # robot0_target/robot1_target 均为 6 维关节位置，拼接后形成 12 维 action。
        robot0_target, robot1_target = desired_action(step)
        next0, next1 = desired_action(min(step + 1, args.steps - 1))
        robot0_target = compensated_position_command(
            model, data, robot0, robot0_target, (next0 - robot0_target) / model.opt.timestep)
        robot1_target = compensated_position_command(
            model, data, robot1, robot1_target, (next1 - robot1_target) / model.opt.timestep)
        # MuJoCo actuator 使用 joint position control；这里直接写入专家目标关节角。
        set_arm_ctrl(data, robot0, robot0_target)
        set_arm_ctrl(data, robot1, robot1_target)

        # target_idx/phase/progress 是无图像策略的重要任务提示：
        # current_target 告诉策略当前要走到哪，phase/progress 告诉策略处于按压/走刀/撤离的哪一段。
        target_idx = target_index_for_step(step, knife_targets)
        phase, progress = phase_and_progress(step, args.steps)
        current_rotation = data.xmat[leaf_id].reshape(3, 3)
        current_targets = local_knife_targets.dot(current_rotation.T) + data.xpos[leaf_id]
        current_vein_points = data.site_xpos[vein_ids].copy()

        # 按 record_every 降采样记录，避免每个 MuJoCo step 都写入导致数据过大。
        if step % args.record_every == 0:
            # 力传感器作为观测输入，帮助策略区分是否接触叶片、按压是否稳定。
            press_force = sensor_vec(model, data, "robot0:eef_force")
            knife_force = sensor_vec(model, data, "robot1:knife_tip_force")
            # qpos/qvel 是双臂本体状态；leaf_pose 和 vein_points 是任务/环境状态。
            records["qpos"].append(concat_arm_q(data, robot0, robot1))
            records["qvel"].append(concat_arm_qvel(data, robot0, robot1))
            records["leaf_pose"].append(get_leaf_pose(model, data))
            records["vein_points"].append(current_vein_points)
            # knife_targets 保存完整走刀轨迹；current/next targets 是给 ACT 的局部目标提示。
            records["knife_targets"].append(current_targets.copy())
            records["current_target"].append(current_targets[target_idx].copy())
            records["next_targets"].append(next_targets_for_index(current_targets, target_idx, args.next_target_horizon))
            records["progress"].append([progress])
            records["phase"].append([phase])
            records["force"].append(np.concatenate([press_force, knife_force]))
            records["contact_force"].append(leaf_contact_forces(model, data))
            # action 是监督信号：双臂当前时刻的目标关节位置，而不是实际 qpos。
            records["action"].append(np.concatenate([robot0_target, robot1_target]))

        # 推进一步物理仿真。注意记录发生在 mj_step 之前，因此 action 对应“当前观测下要执行的命令”。
        mujoco.mj_step(model, data)
        # 仅用于调试：锁定会强行覆盖物理运动，不能用于证明按压有效。
        if args.lock_leaf:
            lock_freejoint_pose(model, data, "leaf_free", leaf_qpos_ref)
            mujoco.mj_forward(model, data)
        else:
            # mj_step integrates qpos after computing site poses; refresh them
            # so errors, observations, and the viewer refer to the same state.
            mujoco.mj_forward(model, data)
        collision_peak = max(collision_peak, count_inter_arm_collisions(model, data))
        contacts = leaf_contact_forces(model, data)
        max_press_force = max(max_press_force, float(contacts[0]))

        # 只在走刀阶段统计切刀末端和目标轨迹点的距离误差。
        if phase == PHASE_TRACE_VEIN:
            current_rotation = data.xmat[leaf_id].reshape(3, 3)
            current_target = local_knife_targets[target_idx].dot(current_rotation.T) + data.xpos[leaf_id]
            err = np.linalg.norm(data.site_xpos[robot1.site_id] - current_target)
            trace_errors.append(float(err))
            trace_steps += 1
            press_contact_steps += contacts[0] > 0.05
            knife_contact_steps += contacts[1] > 0.01
            if err <= args.max_trace_error and contacts[1] > 0.01:
                covered_indices.add(target_idx)

        # 监控烟叶在平面内的漂移，避免采到叶片被明显推偏的失败样本。
        leaf_drift = float(np.linalg.norm(body_pos(model, data, "tobacco_leaf")[:2] - leaf_initial_pos[:2]))
        max_leaf_drift = max(max_leaf_drift, leaf_drift)

        if viewer is not None:
            viewer.sync()
            elapsed = time.time() - step_start
            wait = model.opt.timestep - elapsed
            if wait > 0:
                time.sleep(wait)

    # episode_meta 保存规划残差、碰撞、误差和成功标记，作为数据质量筛选依据。
    episode_meta = {
        "max_leaf_drift": float(max_leaf_drift),
        "inter_arm_collisions": int(collision_peak),
        "press_contact_fraction": float(press_contact_steps / max(1, trace_steps)),
        "knife_contact_fraction": float(knife_contact_steps / max(1, trace_steps)),
        "max_press_contact_force": max_press_force,
        "knife_lift_residual": float(lift_residual),
    }
    episode_meta.update(plan_info)
    success, success_metrics = evaluate_success(
        episode_meta,
        max_leaf_drift,
        trace_errors,
        covered_indices,
        len(knife_targets) - 1,
        args,
    )
    episode_meta["success"] = success
    episode_meta.update(success_metrics)
    return records, episode_meta


def save_episode(dataset_dir, episode_idx, records, episode_meta, args, model):
    """将一个 episode 的观测、动作和元信息写入 HDF5 文件。

    输入:
        dataset_dir: 数据集目录。
        episode_idx: 当前 episode 编号，文件名为 episode_{idx}.hdf5。
        records: collect_episode 返回的时序观测和 action。
        episode_meta: success/coverage/误差/规划残差等元信息。
        args/model: 用于写入采集参数和 MuJoCo 基本信息。

    返回:
        path: 保存后的 HDF5 文件路径。
    """
    os.makedirs(dataset_dir, exist_ok=True)
    path = os.path.join(dataset_dir, "episode_{}.hdf5".format(episode_idx))

    # 统一转成 numpy 数组；phase 是离散阶段编号，其他观测和动作使用浮点。
    arrays = {}
    for key, value in records.items():
        dtype = np.int32 if key == "phase" else np.float64
        arrays[key] = np.asarray(value, dtype=dtype)

    with h5py.File(path, "w", rdcc_nbytes=1024**2 * 2) as root:
        # attrs 存放全局元信息和成功判定阈值，便于训练或后处理时复现实验设置。
        root.attrs["sim"] = True
        root.attrs["task_name"] = NOIMG_TASK_NAME
        root.attrs["model_path"] = MODEL_PATH
        root.attrs["action_space"] = "joint_position"
        root.attrs["collector_version"] = 2
        root.attrs["controller"] = "position_servo_bias_and_velocity_feedforward_in_action"
        root.attrs["contact_timeconst"] = args.contact_timeconst
        root.attrs["solver_cone"] = int(model.opt.cone)
        root.attrs["solver_iterations"] = model.opt.iterations
        root.attrs["solver_tolerance"] = model.opt.tolerance
        root.attrs["lock_leaf"] = args.lock_leaf
        for key in ("press_contact_fraction", "knife_contact_fraction", "max_press_contact_force",
                    "knife_lift_residual"):
            root.attrs[key] = episode_meta[key]
        for key in ("press_clearance", "knife_contact_offset", "leaf_xy_noise", "leaf_yaw_noise_deg",
                    "vein_y_noise", "vein_z_noise", "seed", "min_press_contact", "min_knife_contact",
                    "max_press_force"):
            root.attrs[key] = getattr(args, key)
        root.attrs["state_dim"] = arrays["qpos"].shape[1]
        root.attrs["action_dim"] = arrays["action"].shape[1]
        root.attrs["mujoco_timestep"] = model.opt.timestep
        root.attrs["record_every"] = args.record_every
        root.attrs["dt"] = model.opt.timestep * args.record_every
        root.attrs["steps"] = args.steps
        root.attrs["success"] = episode_meta["success"]
        root.attrs["success_int"] = int(episode_meta["success"])
        root.attrs["max_leaf_drift"] = episode_meta["max_leaf_drift"]
        root.attrs["mean_trace_error"] = episode_meta["mean_trace_error"]
        root.attrs["max_trace_error"] = episode_meta["max_trace_error"]
        root.attrs["p95_trace_error"] = episode_meta["p95_trace_error"]
        root.attrs["coverage"] = episode_meta["coverage"]
        root.attrs["inter_arm_collisions"] = episode_meta["inter_arm_collisions"]
        root.attrs["robot0_press_residual"] = episode_meta["robot0_press_residual"]
        root.attrs["robot1_residual_mean"] = episode_meta["robot1_residual_mean"]
        root.attrs["robot1_residual_max"] = episode_meta["robot1_residual_max"]
        root.attrs["next_target_horizon"] = args.next_target_horizon
        root.attrs["success_max_ik_residual"] = args.max_ik_residual
        root.attrs["success_max_trace_error"] = args.max_trace_error
        root.attrs["success_max_leaf_drift"] = args.max_leaf_drift
        root.attrs["success_min_coverage"] = args.min_coverage

        # observations 下保存状态类输入；action 单独放在根节点，保持 ACT 数据格式。
        obs = root.create_group("observations")
        for key in [
            "qpos",
            "qvel",
            "leaf_pose",
            "vein_points",
            "knife_targets",
            "current_target",
            "next_targets",
            "progress",
            "phase",
            "force",
            "contact_force",
        ]:
            obs.create_dataset(key, data=arrays[key])
        root.create_dataset("action", data=arrays["action"])

    return path


def parse_args():
    """解析采集参数，包括随机扰动幅度、记录频率和成功判定阈值。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, default=os.path.join("act", "dataset", NOIMG_TASK_NAME))
    parser.add_argument("--num_episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=6500)
    parser.add_argument("--record-every", dest="record_every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--onscreen_render", action="store_true")
    parser.add_argument("--lock-leaf", action="store_true", help="Debug only: reset the leaf pose after each step.")
    parser.add_argument("--leaf-xy-noise", type=float, default=0.015)
    parser.add_argument("--leaf-yaw-noise-deg", type=float, default=8.0)
    parser.add_argument("--vein-y-noise", type=float, default=0.0, help="Must be zero: point noise does not deform the physical vein.")
    parser.add_argument("--vein-z-noise", type=float, default=0.0, help="Must be zero: point noise does not deform the physical vein.")
    parser.add_argument("--next-target-horizon", type=int, default=10)
    parser.add_argument("--press-clearance", type=float, default=-0.0005, help="Pad height adjustment from the leaf surface, metres.")
    parser.add_argument("--knife-contact-offset", type=float, default=0.0, help="Height above physical vein sites, metres.")
    parser.add_argument("--contact-timeconst", type=float, default=0.02,
                        help="Compliant leaf/pad/table contact time constant; zero retains XML settings.")
    parser.add_argument("--press-wrist3-offset", type=float, default=np.deg2rad(90.0))
    parser.add_argument("--max-ik-residual", type=float, default=0.001)
    parser.add_argument("--max-trace-error", type=float, default=0.005)
    parser.add_argument("--max-leaf-drift", type=float, default=0.005)
    parser.add_argument("--min-coverage", type=float, default=0.95)
    parser.add_argument("--min-press-contact", type=float, default=0.95)
    parser.add_argument("--min-knife-contact", type=float, default=0.70)
    parser.add_argument("--max-press-force", type=float, default=20.0)
    return parser.parse_args()


def main():
    """程序入口：加载 MuJoCo 模型，循环采集 episode，并打印成功率。"""
    args = parse_args()
    if args.steps <= 5600:
        raise ValueError("--steps must exceed 5600 to include the full trace and withdrawal")
    if args.record_every <= 0:
        raise ValueError("--record-every must be positive")
    if args.next_target_horizon <= 0:
        raise ValueError("--next-target-horizon must be positive")

    rng = np.random.default_rng(args.seed)
    print("Loading model: {}".format(MODEL_PATH))
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data = mujoco.MjData(model)
    print("Model loaded: nq={}, nv={}, nu={}".format(model.nq, model.nv, model.nu))
    print("Saving no-image ACT-style demos to: {}".format(args.dataset_dir))

    successes = []

    def run_collection(viewer=None):
        """按 num_episodes 连续采集，并把每条轨迹保存到 dataset_dir。"""
        for episode_idx in range(args.num_episodes):
            t0 = time.time()
            records, episode_meta = collect_episode(model, data, args, rng, viewer=viewer)
            path = save_episode(args.dataset_dir, episode_idx, records, episode_meta, args, model)
            successes.append(int(episode_meta["success"]))
            print(
                "episode_{} saved: {} timesteps, success={}, coverage={:.3f}, "
                "max_trace_error={:.5f} m, leaf_drift={:.5f} m, collisions={}, time={:.1f}s".format(
                    episode_idx,
                    len(records["action"]),
                    episode_meta["success"],
                    episode_meta["coverage"],
                    episode_meta["max_trace_error"],
                    episode_meta["max_leaf_drift"],
                    episode_meta["inter_arm_collisions"],
                    time.time() - t0,
                )
            )
            print("  {}".format(path))

    if args.onscreen_render:
        # 开启可视化时使用被动 viewer，并在循环中按仿真步长同步显示。
        print("Launching MuJoCo viewer for no-image data collection. Press ESC to exit.")
        with mujoco.viewer.launch_passive(model, data) as viewer:
            configure_viewer(viewer)
            run_collection(viewer=viewer)
    else:
        run_collection()

    print("Success: {} / {}".format(int(np.sum(successes)), len(successes)))


if __name__ == "__main__":
    main()
