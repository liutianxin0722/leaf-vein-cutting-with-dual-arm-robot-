import mujoco
m = mujoco.MjModel.from_xml_path('base_robot/scene.xml')
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print('LOADED OK')
print('nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'nbody', m.nbody, 'nsensor', m.nsensor)
for name in ['tobacco_leaf', 'robot1:knife_tool', 'robot1:knife_blade', 'worktable']:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    print('body', name, 'id', bid, 'pos', d.xpos[bid])
for name in ['robot1:knife_tip', 'vein_start', 'vein_mid', 'vein_end', 'vein_p0', 'vein_p5']:
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
    print('site', name, 'id', sid, 'pos', d.site_xpos[sid])
for name in ['robot1:knife_tip_force', 'leaf_position', 'leaf_orientation']:
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
    print('sensor', name, 'id', sid)
