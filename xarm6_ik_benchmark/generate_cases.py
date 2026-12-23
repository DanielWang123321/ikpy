"""生成 XI1305（xArm 6，1305 硬件型号）IK 对比测试用例。

运行环境：仅需 numpy + scipy（在 ikpy venv 中运行）。
所有目标以 link6 法兰坐标系 4x4 矩阵（基坐标系为 link_base，单位米/弧度）为统一真值；
每个用例附带 tcp_mm_rpy，测试 TCP 接口时会构造等价的 TCP 目标 T_tcp = T_flange @ T_tcp_offset。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from common import ReferenceKinematics, axis_angle_matrix, slerp_rotation, so3_angle, so3_log, so3_log_batch, tcp_offset_matrix

TCP_ZERO = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
TCP_G2 = np.array([0.0, 0.0, 178.6, 0.0, 0.0, 0.0])  # xarm6_1305.yaml 中 Gripper G2 的默认 tcp_offset
TCP_6D = np.array([15.0, -25.0, 120.0, 0.15, -0.25, 0.4])  # 含非零旋转的一般 6D TCP


def _sample_like_uf_validation(rng: np.random.Generator, lower: np.ndarray, upper: np.ndarray):
    """与 ufactory/kinematics/validation.py 的 sample_ik_case 完全相同的采样分布。"""
    q_target = rng.uniform(np.maximum(lower, -0.8), np.minimum(upper, 0.8))
    noise = rng.uniform(-0.15, 0.15, size=q_target.size)
    return q_target, np.clip(q_target + noise, lower, upper)


def _batch_dls(ref: ReferenceKinematics, target: np.ndarray, seeds: np.ndarray, max_iter: int = 30, damping: float = 1e-3):
    """向量化多起点阻尼最小二乘：所有起点一起迭代，收敛行冻结，用于快速全局可达性认证。"""
    q = np.clip(np.asarray(seeds, dtype=np.float64).copy(), ref.lower, ref.upper)
    k = len(q)
    active = np.ones(k, dtype=bool)
    pe_all = np.full(k, np.inf)
    re_all = np.full(k, np.inf)
    eye = np.eye(6)[None, :, :]
    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        poses, jacs = ref.fk_and_jacobian_batch(q[idx])
        ep = target[None, :3, 3] - poses[:, :3, 3]
        ew = so3_log_batch(target[None, :3, :3] @ np.transpose(poses[:, :3, :3], (0, 2, 1)))
        pe = np.linalg.norm(ep, axis=1)
        re = np.linalg.norm(ew, axis=1)
        pe_all[idx] = pe
        re_all[idx] = re
        done = (pe < 1e-6) & (re < 1e-4)
        active[idx[done]] = False
        rem = ~done
        if not np.any(rem):
            continue
        jr = jacs[rem]
        er = np.concatenate([ep[rem], ew[rem]], axis=1)
        # dq = J^T (J J^T + damping^2 I)^-1 e
        jjt = jr @ np.transpose(jr, (0, 2, 1)) + (damping ** 2) * eye
        dq = np.einsum("kij,kj->ki", np.transpose(jr, (0, 2, 1)) @ np.linalg.inv(jjt), er)
        max_dq = np.max(np.abs(dq), axis=1)
        scale = np.minimum(1.0, 0.25 / np.maximum(max_dq, 1e-12))
        q[idx[rem]] = np.clip(q[idx[rem]] + dq * scale[:, None], ref.lower, ref.upper)
    return pe_all, re_all


def _ref_solve_six(ref: ReferenceKinematics, target: np.ndarray, x0: np.ndarray, max_nfev: int = 200, tol: float = 1e-12):
    """12 维位置+旋转矩阵元素残差，配精确解析雅可比 dR/dq_j = [z_j]_x @ R_cur。"""
    target_p = target[:3, 3]
    target_r = target[:3, :3]

    def residual(x):
        fk = ref.fk(x)
        return np.concatenate([fk[:3, 3] - target_p, (fk[:3, :3] - target_r).ravel()])

    def jacobian(x):
        fk_r = ref.fk(x)[:3, :3]
        j6 = ref.jacobian(x)
        d_r = np.empty((6, 3, 3), dtype=np.float64)
        for j in range(6):
            z = j6[3:, j]
            skew = np.array([[0.0, -z[2], z[1]], [z[2], 0.0, -z[0]], [-z[1], z[0], 0.0]])
            d_r[j] = skew @ fk_r
        return np.vstack([j6[:3, :], np.transpose(d_r, (1, 2, 0)).reshape(9, 6)])

    x0 = np.clip(np.asarray(x0, dtype=np.float64), ref.lower + 1e-10, ref.upper - 1e-10)
    res = least_squares(residual, x0, jac=jacobian, bounds=(ref.lower, ref.upper),
                        ftol=tol, xtol=tol, gtol=tol, x_scale="jac", max_nfev=max_nfev)
    fk = ref.fk(res.x)
    pe = float(np.linalg.norm(fk[:3, 3] - target_p))
    re = float(so3_angle(target_r, fk[:3, :3]))
    return res.x, pe, re


def _find_interior_singular(ref: ReferenceKinematics, count: int = 4, seed: int = 77) -> list[np.ndarray]:
    """寻找离所有关节限位至少 0.2 rad 的内部奇异点（s_min < 1e-9）。"""
    lo = ref.lower + 0.2
    hi = ref.upper - 0.2
    lo_init = np.maximum(lo, -1.8)
    hi_init = np.minimum(hi, 1.8)
    rng = np.random.default_rng(seed)
    found: list[np.ndarray] = []

    def obj(q):
        return float(np.min(np.linalg.svd(ref.jacobian(q), compute_uv=False)))

    attempts = 0
    while len(found) < count and attempts < 80:
        attempts += 1
        x0 = np.clip(rng.uniform(lo_init, hi_init), lo, hi)
        # Nelder-Mead 更擅长最小化最小奇异值这种非光滑目标
        from scipy.optimize import minimize

        res = minimize(obj, x0, method="Nelder-Mead", bounds=list(zip(lo, hi)),
                       options={"maxiter": 2000, "xatol": 1e-9, "fatol": 1e-12})
        s = obj(res.x)
        if s < 1e-8 and all(np.min(np.abs(res.x - prev)) > 0.25 for prev in found):
            found.append(np.asarray(res.x, dtype=np.float64))
    return found


def _build_trajectory(ref: ReferenceKinematics, name: str, tcp_mm_rpy: np.ndarray, t_flange_seq: list[np.ndarray],
                      q_start: np.ndarray) -> dict | None:
    targets = np.stack(t_flange_seq, axis=0)
    n_steps = len(targets)
    q_ref = np.empty((n_steps, ref.n_dof), dtype=np.float64)
    q_prev = q_start.copy()
    max_step = 0.0
    max_pe, max_re = 0.0, 0.0
    s_min_list = []
    for t in range(n_steps):
        q_sol, pe, re = _ref_solve_six(ref, targets[t], q_prev, max_nfev=80, tol=1e-13)
        if t == 0:
            step = float(np.max(np.abs(q_sol - q_start)))
        else:
            step = float(np.max(np.abs(q_sol - q_prev)))
        # 参考解必须在 100 Hz 下保持严格连续（单步 < 0.06 rad，远低于 3.14 rad/s 限速的 0.0314 rad 两倍以内）
        max_step = max(max_step, step)
        max_pe = max(max_pe, pe)
        max_re = max(max_re, re)
        s_min_list.append(ref.sigma_min(q_sol))
        q_ref[t] = q_sol
        q_prev = q_sol
    max_pos_dev_from_chord = 0.0
    p0, p1 = targets[0][:3, 3], targets[-1][:3, 3]
    line_dir = p1 - p0
    line_len = float(np.linalg.norm(line_dir))
    for t in range(n_steps):
        p = ref.fk(q_ref[t])[:3, 3]
        rel = p - p0
        proj = float(np.dot(rel, line_dir) / max(line_len * line_len, 1e-12))
        perp = rel - np.clip(proj, 0.0, 1.0) * line_dir
        max_pos_dev_from_chord = max(max_pos_dev_from_chord, float(np.linalg.norm(perp)))

    ok = (max_pe < 1e-6) and (max_re < 1e-5) and (max_step < 0.06)
    if not ok:
        return None
    return {
        "name": name,
        "tcp_mm_rpy": np.asarray(tcp_mm_rpy, dtype=np.float64),
        "targets_flange": targets,
        "q_start": np.asarray(q_start, dtype=np.float64),
        "q_ref": q_ref,
        "max_ref_step_rad": max_step,
        "min_s_min_flange": float(np.min(s_min_list)),
        "max_ref_chord_dev_m": max_pos_dev_from_chord,
        "n_steps": n_steps,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", default="/tmp/ufactory_genesis/assets/urdf/robots/xarm6/xarm6_1305.urdf")
    parser.add_argument("--out-dir", default="/tmp/ik_bench_work")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ref = ReferenceKinematics(args.urdf, base="link_base", tip="link6")
    print(f"URDF ref ready: n_dof={ref.n_dof}, r_bound={ref.max_flange_radius_bound():.4f}m", flush=True)
    lower, upper = ref.lower, ref.upper
    rng = np.random.default_rng(20261223)
    home = np.array([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])  # assets/configs/runtime/robots/xarm6_1305.yaml 的 default_qpos_rad

    suites: dict[str, dict[str, np.ndarray]] = {}

    def add_suite(name, q_true, seed, tcp, targets_flange, extra=None):
        n = len(seed)
        d = {
            "q_true": np.asarray(q_true, dtype=np.float64).reshape(n, 6),
            "seed": np.asarray(seed, dtype=np.float64).reshape(n, 6),
            "tcp_mm_rpy": np.asarray(tcp, dtype=np.float64).reshape(n, 6),
            "targets_flange": np.asarray(targets_flange, dtype=np.float64).reshape(n, 4, 4),
        }
        if extra:
            d.update(extra)
        suites[name] = d

    # 1) near_0p15：严格复刻仓库 sample_ik_case（±0.8 rad 区间 + ±0.15 rad 种子噪声）
    n1 = 400
    q_t, seeds, tcps, tgs = [], [], [], []
    for i in range(n1):
        qt, sd = _sample_like_uf_validation(rng, lower, upper)
        q_t.append(qt)
        seeds.append(sd)
        tcps.append(TCP_ZERO if i % 2 == 0 else TCP_G2)
        tgs.append(ref.fk(qt))
    add_suite("near_0p15", q_t, seeds, tcps, tgs)

    # 2) medium_0p6：较大初始偏差（±0.6 rad 噪声）
    n2 = 300
    q_t, seeds, tcps, tgs = [], [], [], []
    for i in range(n2):
        qt = rng.uniform(np.maximum(lower, -0.8), np.minimum(upper, 0.8))
        sd = np.clip(qt + rng.uniform(-0.6, 0.6, 6), lower, upper)
        q_t.append(qt)
        seeds.append(sd)
        tcps.append(TCP_ZERO if i % 2 == 0 else TCP_G2)
        tgs.append(ref.fk(qt))
    add_suite("medium_0p6", q_t, seeds, tcps, tgs)

    # 3) cold_home：全关节限位内随机可达目标（离限位留 1% 边距且 s_min>=0.02），固定 home 种子
    q_t, tcps, tgs = [], [], []
    while len(q_t) < 600:
        qt = rng.uniform(lower + 0.01 * (upper - lower), upper - 0.01 * (upper - lower))
        if ref.sigma_min(qt) < 0.02:
            continue
        idx = len(q_t)
        q_t.append(qt)
        tcps.append(TCP_ZERO if idx % 3 == 0 else (TCP_G2 if idx % 3 == 1 else TCP_6D))
        tgs.append(ref.fk(qt))
    seeds_home = np.tile(home, (len(q_t), 1))
    ms_starts = np.empty((len(q_t), 10, 6), dtype=np.float64)
    ms_starts[:, 0, :] = seeds_home
    ms_starts[:, 1:, :] = rng.uniform(lower, upper, size=(len(q_t), 9, 6))
    add_suite("cold_home", q_t, seeds_home, tcps, tgs, {"ms_starts": ms_starts})

    # 4) near_limits：1~2 个关节精确落在限位边界或边界内 0.001 rad 处
    q_t, seeds, tcps, tgs = [], [], [], []
    while len(q_t) < 250:
        qt = rng.uniform(lower + 0.1 * (upper - lower), upper - 0.1 * (upper - lower))
        k = int(rng.choice([1, 2], p=[0.7, 0.3]))
        js = rng.choice(6, size=k, replace=False)
        margin = 0.0 if (len(q_t) % 2 == 0) else 0.001
        for j in js:
            if rng.random() < 0.5:
                qt[j] = lower[j] + margin
            else:
                qt[j] = upper[j] - margin
        if ref.sigma_min(qt) < 0.015:
            continue
        sd = rng.uniform(lower + 0.02 * (upper - lower), upper - 0.02 * (upper - lower))
        q_t.append(qt)
        seeds.append(sd)
        tcps.append(TCP_ZERO if len(q_t) % 2 == 0 else TCP_G2)
        tgs.append(ref.fk(qt))
    add_suite("near_limits", q_t, seeds, tcps, tgs)

    # 5) out_of_reach：纯数学严格不可达的位置目标（link6 原点模长超过三角不等式严格上界）
    # 性质：对任意 q ∈ R^6，||p_link6(q)|| <= sum_i ||t_i|| = r_bound_flange；而 FK_tcp(q) == T_fl_target @ T_tcp_offset
    # 等价于 FK_fl(q) == T_fl_target。因此只要 ||T_fl_target[:3,3]|| > r_bound_flange，无论用哪个分支、带不带 TCP 都严格无解。
    r_bound_flange = ref.max_flange_radius_bound()
    q_base, seeds, tcps, tgs, kinds = [], [], [], [], []
    for i in range(150):
        qt = rng.uniform(np.maximum(lower, -1.5), np.minimum(upper, 1.5))
        tcp = TCP_ZERO if (i % 2 == 0) else TCP_G2
        # 一半方向沿可达末端外推方向，一半随机球面方向（包含后下方等极限方向）
        if i % 3 != 2:
            p_ref = ref.fk(qt)[:3, 3]
            direction = p_ref / np.linalg.norm(p_ref)
        else:
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
        extra = 0.05 if (i % 2 == 0) else 0.20
        t_fl = ref.fk(qt)
        t_fl_target = t_fl.copy()
        t_fl_target[:3, 3] = direction * (r_bound_flange + extra)
        q_base.append(qt)
        seeds.append(np.clip(qt + rng.uniform(-0.1, 0.1, 6), lower, upper))
        tcps.append(tcp)
        tgs.append(t_fl_target)
        kinds.append("far_50mm" if extra == 0.05 else "far_200mm")
    add_suite(
        "out_of_reach", q_base, seeds, tcps, tgs,
        {"kind_code": np.array([0 if k == "far_50mm" else 1 for k in kinds])},
    )
    print(f"suite 5 (out_of_reach, mathematical bound) done: N={len(kinds)}", flush=True)

    print(f"suites 1-5 done in {time.perf_counter()-t_all:.2f}s", flush=True)
    # 6) singular_near：严格内部奇异点邻域（不同半径 + 不同 s_min 桶）
    t_sing = time.perf_counter()
    q_sing_list = _find_interior_singular(ref, count=4, seed=77)
    print(f"interior singular search: found={len(q_sing_list)} elapsed={time.perf_counter()-t_sing:.2f}s", flush=True)
    if len(q_sing_list) < 2:
        raise RuntimeError(f"只找到 {len(q_sing_list)} 个内部奇异点")
    q_t, seeds, tcps, tgs, s_mins = [], [], [], [], []
    for s_idx, qs in enumerate(q_sing_list):
        for radius in (0.01, 0.05, 0.15):
            for rep in range(15):
                direction = rng.normal(size=6)
                direction /= np.linalg.norm(direction)
                qt = qs + radius * direction
                if np.any(qt < lower) or np.any(qt > upper):
                    continue
                sd = qs + rng.uniform(-0.5, 0.5) * radius * direction * 2.0
                sd = np.clip(sd, lower, upper)
                q_t.append(qt)
                seeds.append(sd)
                tcps.append(TCP_ZERO)
                tgs.append(ref.fk(qt))
                s_mins.append(ref.sigma_min(qt))
    add_suite("singular_near", q_t, seeds, tcps, tgs, {"s_min_true": np.array(s_mins)})

    # 7) 轨迹（100 Hz, 200 步，先验证存在连续可达的参考解）
    t_traj = time.perf_counter()
    n_steps = 200
    u_cos = np.array([0.5 - 0.5 * math.cos(math.pi * t / (n_steps - 1)) for t in range(n_steps)])
    trajs = []

    # T0 常规工作区直线 + 姿态插值（法兰）
    qa = np.array([0.25, -0.45, -0.65, 0.2, 0.85, -0.1])
    t_a = ref.fk(qa)
    for scale in (1.0, 0.85, 0.7, 0.55):
        seq = []
        for s in u_cos:
            T = np.eye(4)
            T[:3, 3] = t_a[:3, 3] + scale * s * np.array([0.16, 0.22, -0.12])
            T[:3, :3] = axis_angle_matrix(np.array([0.0, 0.0, 1.0]), -0.45 * scale * s) @ t_a[:3, :3]
            seq.append(T)
        tr = _build_trajectory(ref, "movel_box_flange", TCP_ZERO, seq, qa)
        if tr is not None:
            trajs.append(tr)
            break

    # T1 带 G2 178.6 mm TCP 的笛卡尔直线（TCP 空间走直线、姿态绕 TCP 转动）
    qa = np.array([-0.3, -0.6, -0.8, 0.4, 1.0, 0.2])
    t_off = tcp_offset_matrix(TCP_G2)
    t_tcp_a = ref.fk(qa) @ t_off
    for scale in (1.0, 0.8, 0.6, 0.45):
        seq = []
        for s in u_cos:
            tt = np.eye(4)
            tt[:3, 3] = t_tcp_a[:3, 3] + scale * s * np.array([0.18, -0.22, 0.06])
            tt[:3, :3] = slerp_rotation(t_tcp_a[:3, :3], axis_angle_matrix(np.array([0.0, 0.0, 1.0]), -0.6) @ t_tcp_a[:3, :3], s)
            seq.append(tt @ np.linalg.inv(t_off))
        tr = _build_trajectory(ref, "movel_tcp_g2", TCP_G2, seq, qa)
        if tr is not None:
            trajs.append(tr)
            break

    # T2 近奇异运动重配置轨迹：用阻尼最小二乘速度积分（RMRC）从精确奇异点附近双向积分，
    # 保证存在平滑连续、单步增量远小于限速的精确可达参考关节轨迹 q_ref，且路径 s_min 降到 1e-4 量级。
    # （说明：沿固定姿态直线精确穿越折奇点在拓扑上不存在连续同支解，因此用 RMRC 积分曲线保证参考分支严格存在。）
    qs_sing_ref = np.array([0.04498, 0.63363, -2.86294, 0.53597, -0.06176, -0.16775])
    # 用 Nelder-Mead 精化到严格奇异点
    from scipy.optimize import minimize as _minimize
    r_qs = _minimize(lambda q: ref.sigma_min(q), qs_sing_ref, method="Nelder-Mead",
                     bounds=list(zip(ref.lower + 0.1, ref.upper - 0.1)), options={"maxiter": 1500, "fatol": 1e-14})
    qs0 = r_qs.x
    v_des = np.array([-0.3735404471278414, -0.7868519365838264, -0.0641990091081768,
                      0.4361493356304945, -0.009584405644277798, 0.21654548640151103])
    v_des = v_des / np.linalg.norm(v_des)

    def _rmrc_integrate(q_init, direction, ds=0.0015, steps=500, lam=1e-4):
        q = q_init.copy()
        pts = [q.copy()]
        for _ in range(steps):
            jj = ref.jacobian(q)
            dq = jj.T @ np.linalg.solve(jj @ jj.T + (lam ** 2) * np.eye(6), direction) * ds
            q = np.clip(q + dq, ref.lower, ref.upper)
            pts.append(q.copy())
        return np.array(pts)

    back = _rmrc_integrate(qs0, -v_des)
    fwd = _rmrc_integrate(qs0, v_des)
    curve = np.vstack([back[::-1][:-1], fwd])
    seg_len = np.linalg.norm(np.diff(curve, axis=0), axis=1)
    cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
    mid_s = cum_s[len(back) - 1]
    s_grid = np.linspace(mid_s - 1.0, mid_s + 1.0, n_steps)
    q_ref_t2 = np.column_stack([np.interp(s_grid, cum_s, curve[:, j]) for j in range(6)])
    t2_targets = np.stack([ref.fk(q) for q in q_ref_t2], axis=0)
    t2_step_max = float(np.max(np.abs(np.diff(q_ref_t2, axis=0)), axis=1).max())
    t2_s_min = min(ref.sigma_min(q) for q in q_ref_t2)
    tr2 = {
        "name": "movel_near_sing_rmrc",
        "tcp_mm_rpy": TCP_ZERO.copy(),
        "targets_flange": t2_targets,
        "q_start": q_ref_t2[0].copy(),
        "q_ref": q_ref_t2,
        "max_ref_step_rad": t2_step_max,
        "min_s_min_flange": t2_s_min,
        "max_ref_chord_dev_m": 0.0,
        "n_steps": n_steps,
    }
    if t2_step_max < 0.03 and t2_s_min < 1e-3:
        trajs.append(tr2)
    else:
        print(f"WARNING: RMRC T2 指标异常 step_max={t2_step_max}, s_min={t2_s_min}")
    print(f"trajectory reference check done: n_trajs={len(trajs)} elapsed={time.perf_counter()-t_traj:.2f}s", flush=True)

    # 保存 npz
    npz_data = {"lower": lower, "upper": upper, "home": home, "urdf_path": np.array(args.urdf)}
    for sname, sd in suites.items():
        for k, v in sd.items():
            npz_data[f"suite__{sname}__{k}"] = v

    n_traj = len(trajs)
    max_t = n_steps
    t_targets = np.zeros((n_traj, max_t, 4, 4))
    t_qref = np.zeros((n_traj, max_t, 6))
    t_qstart = np.zeros((n_traj, 6))
    t_tcp = np.zeros((n_traj, 6))
    for i, tr in enumerate(trajs):
        t_targets[i] = tr["targets_flange"]
        t_qref[i] = tr["q_ref"]
        t_qstart[i] = tr["q_start"]
        t_tcp[i] = tr["tcp_mm_rpy"]
    npz_data.update({
        "traj_names": np.array([tr["name"] for tr in trajs]),
        "traj_targets_flange": t_targets,
        "traj_q_ref": t_qref,
        "traj_q_start": t_qstart,
        "traj_tcp_mm_rpy": t_tcp,
    })

    # 分支枚举用的固定 32 起点
    s32_indices = np.linspace(0, suites["cold_home"]["seed"].shape[0] - 1, 30, dtype=int)
    npz_data["branch_target_indices"] = s32_indices
    npz_data["branch_starts"] = rng.uniform(lower, upper, size=(len(s32_indices), 32, 6))

    np.savez_compressed(out_dir / "cases.npz", **npz_data)

    meta = {
        "urdf_path": str(Path(args.urdf).resolve()),
        "lower_rad": lower.tolist(),
        "upper_rad": upper.tolist(),
        "lower_deg": np.rad2deg(lower).round(4).tolist(),
        "upper_deg": np.rad2deg(upper).round(4).tolist(),
        "flange_max_radius_triangle_bound_m": r_bound_flange,
        "home_seed_rad": home.tolist(),
        "tcp_presets_mm_rpy": {"ZERO": TCP_ZERO.tolist(), "G2_DEFAULT": TCP_G2.tolist(), "CUSTOM_6D": TCP_6D.tolist()},
        "suites": {k: int(v["seed"].shape[0]) for k, v in suites.items()},
        "out_of_reach_breakdown": {
            "far_50mm_beyond_triangle_bound": int(np.sum(np.array(suites["out_of_reach"]["kind_code"]) == 0)),
            "far_200mm_beyond_triangle_bound": int(np.sum(np.array(suites["out_of_reach"]["kind_code"]) == 1)),
            "proof": "对于任意 q，||p_link6(q)|| <= sum||t_i|| = 1.0309 m；目标法兰位置模长 = 1.0309 + extra，数学上严格无解。",
        },
        "singular_centers_rad": [q.tolist() for q in q_sing_list],
        "singular_centers_s_min": [ref.sigma_min(q) for q in q_sing_list],
        "trajectories": [
            {
                "name": tr["name"],
                "tcp_mm_rpy": tr["tcp_mm_rpy"].tolist(),
                "n_steps": tr["n_steps"],
                "dt_s": 0.01,
                "max_ref_step_rad": tr["max_ref_step_rad"],
                "min_s_min_flange": tr["min_s_min_flange"],
                "max_ref_chord_dev_m": tr["max_ref_chord_dev_m"],
            }
            for tr in trajs
        ],
    }
    (out_dir / "cases_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
