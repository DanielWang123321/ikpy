"""验证 common.py 几何函数与 法兰/TCP 目标等价性的单元测试。"""
import math
import sys

import numpy as np

sys.path.insert(0, "/workspace/xarm6_ik_benchmark")
from common import (
    ReferenceKinematics,
    axis_angle_matrix,
    mm_rpy_to_se3,
    quat_wxyz_to_rot,
    rot_to_quat_wxyz,
    se3_from_xyz_rpy,
    se3_to_mm_rpy,
    so3_angle,
    so3_log,
    tcp_offset_matrix,
)

failures = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name} {detail}")
    if not cond:
        failures.append(name)


for theta in (1e-12, 1e-10, 1e-8, 1e-5, 0.5, math.pi - 1e-8, math.pi):
    R = axis_angle_matrix(np.array([0.3, -0.5, 0.8]), theta)
    a = so3_angle(np.eye(3), R)
    err = abs(a - theta)
    check(f"so3_angle theta={theta:.1e}", err < max(1e-14, theta * 1e-6), f"got={a:.6e} err={err:.2e}")

for theta in (1e-10, 1e-3, 0.7, 2.5, math.pi - 1e-4):
    ax = np.array([0.2, 0.5, -0.84])
    ax /= np.linalg.norm(ax)
    R = axis_angle_matrix(ax, theta)
    w = so3_log(R)
    R2 = axis_angle_matrix(w / np.linalg.norm(w), float(np.linalg.norm(w)))
    check(f"so3_log roundtrip theta={theta}", so3_angle(R, R2) < 1e-8, f"angle_err={so3_angle(R,R2):.2e}")

rng = np.random.default_rng(42)
max_q_err = 0.0
for _ in range(500):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    R = axis_angle_matrix(ax, float(rng.uniform(-math.pi, math.pi)))
    Rq = quat_wxyz_to_rot(rot_to_quat_wxyz(R))
    max_q_err = max(max_q_err, float(np.max(np.abs(R - Rq))))
check("rot_to_quat_wxyz roundtrip 500 random", max_q_err < 1e-14, f"max_err={max_q_err:.2e}")

max_t_err = 0.0
for _ in range(200):
    T = se3_from_xyz_rpy(rng.uniform(-500, 500, 3), rng.uniform(-3.0, 3.0, 3))
    T2 = mm_rpy_to_se3(se3_to_mm_rpy(T))
    max_t_err = max(max_t_err, float(np.max(np.abs(T - T2))))
check("se3_to_mm_rpy / mm_rpy_to_se3 roundtrip", max_t_err < 1e-12, f"max_err={max_t_err:.2e}")

ref = ReferenceKinematics("/tmp/ufactory_genesis/assets/urdf/robots/xarm6/xarm6_1305.urdf")
tcps = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 178.6, 0.0, 0.0, 0.0],
    [15.0, -25.0, 120.0, 0.15, -0.25, 0.4],
]
max_equiv_err = 0.0
for tcp in tcps:
    t_off = tcp_offset_matrix(tcp)
    for _ in range(50):
        q = rng.uniform(ref.lower * 0.5, ref.upper * 0.5)
        t_fl = ref.fk(q)
        t_tcp = t_fl @ t_off
        t_fl_from_tcp = t_tcp @ np.linalg.inv(t_off)
        max_equiv_err = max(max_equiv_err, float(np.max(np.abs(t_fl - t_fl_from_tcp))))
check("法兰目标与 TCP 目标代数等价 (3 TCP x 50 q)", max_equiv_err < 1e-15, f"max_err={max_equiv_err:.2e}")

s_zero = ref.sigma_min(np.zeros(6))
s_home = ref.sigma_min(np.array([0.0, -0.5, 0.0, 0.0, 0.5, 0.0]))
check("xArm6 q=0 为奇异点 (s_min < 1e-12)", s_zero < 1e-12, f"s_min_zero={s_zero:.2e}")
check("xArm6 home 非奇异 (s_min > 0.05)", s_home > 0.05, f"s_min_home={s_home:.4f}")

print("TOTAL FAILURES:", len(failures))
sys.exit(1 if failures else 0)
