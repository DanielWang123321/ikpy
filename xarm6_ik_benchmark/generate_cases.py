"""生成 XI1305（xArm 6，1305 硬件型号）IK 对比测试用例（需 numpy + scipy，在 ikpy venv 运行）。

所有目标以 link6 法兰坐标系 4x4 矩阵（基坐标系 link_base，米/弧度）为统一真值；
每个用例附带 tcp_mm_rpy，测试 TCP 接口时构造等价 TCP 目标 T_tcp = T_flange @ T_tcp_offset。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

from common import ReferenceKinematics, axis_angle_matrix, slerp_rotation, so3_angle, tcp_offset_matrix

TCP_ZERO = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
TCP_G2 = np.array([0.0, 0.0, 178.6, 0.0, 0.0, 0.0])      # xarm6_1305.yaml 中 Gripper G2 的默认 tcp_offset
TCP_6D = np.array([15.0, -25.0, 120.0, 0.15, -0.25, 0.4])  # 含非零旋转的一般 6D TCP

N_STEPS = 150  # 轨迹步数（100 Hz -> 1.5 s）


def _sample_like_uf_validation(rng, lower, upper):
    """与 ufactory/kinematics/validation.py 的 sample_ik_case 完全相同的采样分布。"""
    q_target = rng.uniform(np.maximum(lower, -0.8), np.minimum(upper, 0.8))
    noise = rng.uniform(-0.15, 0.15, size=q_target.size)
    return q_target, np.clip(q_target + noise, lower, upper)


def _ref_solve_six(ref, target, x0, max_nfev=200, tol=1e-12):
    """12 维位置+旋转矩阵元素残差，配精确解析雅可比 dR/dq_j = [z_j]_x @ R_cur。"""
    target_p, target_r = target[:3, 3], target[:3, :3]

    def residual(x):
        fk = ref.fk(x)
        return np.concatenate([fk[:3, 3] - target_p, (fk[:3, :3] - target_r).ravel()])

    def jacobian(x):
        fk_r = ref.fk(x)[:3, :3]
        j6 = ref.jacobian(x)
        d_r = np.empty((6, 3, 3))
        for j in range(6):
            z = j6[3:, j]
            skew = np.array([[0.0, -z[2], z[1]], [z[2], 0.0, -z[0]], [-z[1], z[0], 0.0]])
            d_r[j] = skew @ fk_r
        return np.vstack([j6[:3, :], np.transpose(d_r, (1, 2, 0)).reshape(9, 6)])

    x0 = np.clip(np.asarray(x0, dtype=np.float64), ref.lower + 1e-10, ref.upper - 1e-10)
    res = least_squares(residual, x0, jac=jacobian, bounds=(ref.lower, ref.upper),
                        ftol=tol, xtol=tol, gtol=tol, x_scale="jac", max_nfev=max_nfev)
    fk = ref.fk(res.x)
    return res.x, float(np.linalg.norm(fk[:3, 3] - target_p)), float(so3_angle(target_r, fk[:3, :3]))


def _find_interior_singular(ref, count=4, seed=77):
    lo, hi = ref.lower + 0.2, ref.upper - 0.2
    lo_init, hi_init = np.maximum(lo, -1.8), np.minimum(hi, 1.8)
    rng = np.random.default_rng(seed)
    found = []
    obj = lambda q: float(np.min(np.linalg.svd(ref.jacobian(q), compute_uv=False)))  # noqa: E731
    attempts = 0
    while len(found) < count and attempts < 80:
        attempts += 1
        x0 = np.clip(rng.uniform(lo_init, hi_init), lo, hi)
        res = minimize(obj, x0, method="Nelder-Mead", bounds=list(zip(lo, hi)),
                       options={"maxiter": 2000, "xatol": 1e-9, "fatol": 1e-12})
        if obj(res.x) < 1e-8 and all(np.min(np.abs(res.x - prev)) > 0.25 for prev in found):
            found.append(np.asarray(res.x, dtype=np.float64))
    return found


def _build_trajectory(ref, name, tcp_mm_rpy, t_flange_seq, q_start):
    targets = np.stack(t_flange_seq, axis=0)
    n = len(targets)
    q_ref = np.empty((n, ref.n_dof))
    q_prev = np.asarray(q_start, dtype=np.float64).copy()
    max_step, max_pe, max_re = 0.0, 0.0, 0.0
    s_mins = []
    for t in range(n):
        q_sol, pe, re = _ref_solve_six(ref, targets[t], q_prev, max_nfev=80, tol=1e-13)
        max_step = max(max_step, float(np.max(np.abs(q_sol - q_prev))))
        max_pe, max_re = max(max_pe, pe), max(max_re, re)
        s_mins.append(ref.sigma_min(q_sol))
        q_ref[t] = q_sol
        q_prev = q_sol
    if max_pe > 1e-6 or max_re > 1e-5 or max_step > 0.06:
        return None
    return {"name": name, "tcp_mm_rpy": np.asarray(tcp_mm_rpy), "targets_flange": targets,
            "q_start": np.asarray(q_start), "q_ref": q_ref, "max_ref_step_rad": max_step,
            "min_s_min_flange": float(np.min(s_mins)), "n_steps": n}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", default="/tmp/ufactory_genesis/assets/urdf/robots/xarm6/xarm6_1305.urdf")
    parser.add_argument("--out-dir", default="/workspace/xarm6_ik_benchmark/work")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    ref = ReferenceKinematics(args.urdf, base="link_base", tip="link6")
    lower, upper = ref.lower, ref.upper
    rng = np.random.default_rng(20261223)
    home = np.array([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    r_bound_flange = ref.max_flange_radius_bound()

    suites = {}

    def add_suite(name, q_true, seed, tcp, targets, extra=None):
        n = len(seed)
        d = {"q_true": np.asarray(q_true).reshape(n, 6), "seed": np.asarray(seed).reshape(n, 6),
             "tcp_mm_rpy": np.asarray(tcp).reshape(n, 6), "targets_flange": np.asarray(targets).reshape(n, 4, 4)}
        if extra:
            d.update(extra)
        suites[name] = d

    # 1) near_0p15：复刻仓库 sample_ik_case 分布
    q_t, seeds, tcps, tgs = [], [], [], []
    for i in range(300):
        qt, sd = _sample_like_uf_validation(rng, lower, upper)
        q_t.append(qt); seeds.append(sd)
        tcps.append(TCP_ZERO if i % 2 == 0 else TCP_G2); tgs.append(ref.fk(qt))
    add_suite("near_0p15", q_t, seeds, tcps, tgs)

    # 2) medium_0p6：±0.6 rad 种子噪声
    q_t, seeds, tcps, tgs = [], [], [], []
    for i in range(200):
        qt = rng.uniform(np.maximum(lower, -0.8), np.minimum(upper, 0.8))
        sd = np.clip(qt + rng.uniform(-0.6, 0.6, 6), lower, upper)
        q_t.append(qt); seeds.append(sd)
        tcps.append(TCP_ZERO if i % 2 == 0 else TCP_G2); tgs.append(ref.fk(qt))
    add_suite("medium_0p6", q_t, seeds, tcps, tgs)

    # 3) cold_home：全限位随机可达目标（留 1% 边距且 s_min>=0.02），固定 home 种子
    q_t, tcps, tgs = [], [], []
    while len(q_t) < 300:
        qt = rng.uniform(lower + 0.01 * (upper - lower), upper - 0.01 * (upper - lower))
        if ref.sigma_min(qt) < 0.02:
            continue
        idx = len(q_t)
        q_t.append(qt)
        tcps.append(TCP_ZERO if idx % 3 == 0 else (TCP_G2 if idx % 3 == 1 else TCP_6D))
        tgs.append(ref.fk(qt))
    seeds_home = np.tile(home, (300, 1))
    n_ms = 120
    ms_starts = np.empty((n_ms, 10, 6))
    ms_starts[:, 0, :] = seeds_home[:n_ms]
    ms_starts[:, 1:, :] = rng.uniform(lower, upper, size=(n_ms, 9, 6))
    add_suite("cold_home", q_t, seeds_home, tcps, tgs, {"ms_starts": ms_starts})

    # 4) near_limits：1~2 个关节落在限位边界或边界内 0.001 rad
    q_t, seeds, tcps, tgs = [], [], [], []
    while len(q_t) < 150:
        qt = rng.uniform(lower + 0.1 * (upper - lower), upper - 0.1 * (upper - lower))
        k = int(rng.choice([1, 2], p=[0.7, 0.3]))
        margin = 0.0 if (len(q_t) % 2 == 0) else 0.001
        for j in rng.choice(6, size=k, replace=False):
            qt[j] = (lower[j] + margin) if rng.random() < 0.5 else (upper[j] - margin)
        if ref.sigma_min(qt) < 0.015:
            continue
        q_t.append(qt)
        seeds.append(rng.uniform(lower + 0.02 * (upper - lower), upper - 0.02 * (upper - lower)))
        tcps.append(TCP_ZERO if len(q_t) % 2 == 0 else TCP_G2)
        tgs.append(ref.fk(qt))
    add_suite("near_limits", q_t, seeds, tcps, tgs)

    # 5) out_of_reach：法兰模长严格超过三角不等式臂展上界（数学上严格无解）
    q_base, seeds, tcps, tgs, kinds = [], [], [], [], []
    for i in range(80):
        qt = rng.uniform(np.maximum(lower, -1.5), np.minimum(upper, 1.5))
        tcp = TCP_ZERO if (i % 2 == 0) else TCP_G2
        if i % 3 != 2:
            p_ref = ref.fk(qt)[:3, 3]
            direction = p_ref / np.linalg.norm(p_ref)
        else:
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
        extra = 0.05 if (i % 2 == 0) else 0.20
        t_fl_target = ref.fk(qt).copy()
        t_fl_target[:3, 3] = direction * (r_bound_flange + extra)
        q_base.append(qt)
        seeds.append(np.clip(qt + rng.uniform(-0.1, 0.1, 6), lower, upper))
        tcps.append(tcp); tgs.append(t_fl_target)
        kinds.append(0 if extra == 0.05 else 1)
    add_suite("out_of_reach", q_base, seeds, tcps, tgs, {"kind_code": np.array(kinds)})

    # 6) singular_near：严格内部奇异点邻域
    q_sing_list = _find_interior_singular(ref, count=4, seed=77)
    q_t, seeds, tcps, tgs, s_mins = [], [], [], [], []
    for qs in q_sing_list:
        for radius in (0.01, 0.05, 0.15):
            for _ in range(10):
                direction = rng.normal(size=6)
                direction /= np.linalg.norm(direction)
                qt = qs + radius * direction
                if np.any(qt < lower) or np.any(qt > upper):
                    continue
                q_t.append(qt)
                seeds.append(np.clip(qs + rng.uniform(-0.5, 0.5) * radius * direction * 2.0, lower, upper))
                tcps.append(TCP_ZERO); tgs.append(ref.fk(qt)); s_mins.append(ref.sigma_min(qt))
    add_suite("singular_near", q_t, seeds, tcps, tgs, {"s_min_true": np.array(s_mins)})
    print(f"point suites done in {time.perf_counter()-t_all:.2f}s; singular_near N={len(q_t)}", flush=True)

    # 7) 轨迹
    n_steps = N_STEPS
    u_cos = np.array([0.5 - 0.5 * math.cos(math.pi * t / (n_steps - 1)) for t in range(n_steps)])
    trajs = []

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
            trajs.append(tr); break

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
            trajs.append(tr); break

    # T2 近奇异 RMRC 曲线：从精确奇异点双向速度积分，保证存在平滑精确参考解且贴近奇异点
    qs_sing_ref = np.array([0.04498, 0.63363, -2.86294, 0.53597, -0.06176, -0.16775])
    r_qs = minimize(lambda q: ref.sigma_min(q), qs_sing_ref, method="Nelder-Mead",
                    bounds=list(zip(ref.lower + 0.1, ref.upper - 0.1)), options={"maxiter": 1500, "fatol": 1e-14})
    qs0 = r_qs.x
    v_des = np.array([-0.3735404471278414, -0.7868519365838264, -0.0641990091081768,
                      0.4361493356304945, -0.009584405644277798, 0.21654548640151103])
    v_des = v_des / np.linalg.norm(v_des)

    def _rmrc(q_init, direction, ds=0.0015, steps=500, lam=1e-4):
        q = q_init.copy()
        pts = [q.copy()]
        for _ in range(steps):
            jj = ref.jacobian(q)
            dq = jj.T @ np.linalg.solve(jj @ jj.T + (lam ** 2) * np.eye(6), direction) * ds
            q = np.clip(q + dq, ref.lower, ref.upper)
            pts.append(q.copy())
        return np.array(pts)

    back, fwd = _rmrc(qs0, -v_des), _rmrc(qs0, v_des)
    curve = np.vstack([back[::-1][:-1], fwd])
    cum_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    mid_s = cum_s[len(back) - 1]
    q_ref_t2 = np.column_stack([np.interp(np.linspace(mid_s - 1.0, mid_s + 1.0, n_steps), cum_s, curve[:, j]) for j in range(6)])
    t2_targets = np.stack([ref.fk(q) for q in q_ref_t2], axis=0)
    t2_step_max = float(np.max(np.abs(np.diff(q_ref_t2, axis=0)), axis=1).max())
    t2_s_min = min(ref.sigma_min(q) for q in q_ref_t2)
    assert t2_step_max < 0.03 and t2_s_min < 1e-3, (t2_step_max, t2_s_min)
    trajs.append({"name": "movel_near_sing_rmrc", "tcp_mm_rpy": TCP_ZERO.copy(), "targets_flange": t2_targets,
                  "q_start": q_ref_t2[0].copy(), "q_ref": q_ref_t2, "max_ref_step_rad": t2_step_max,
                  "min_s_min_flange": t2_s_min, "n_steps": n_steps})

    npz_data = {"lower": lower, "upper": upper, "home": home, "urdf_path": np.array(args.urdf)}
    for sname, sd in suites.items():
        for k, v in sd.items():
            npz_data[f"suite__{sname}__{k}"] = v

    n_traj = len(trajs)
    npz_data.update({
        "traj_names": np.array([tr["name"] for tr in trajs]),
        "traj_targets_flange": np.stack([tr["targets_flange"] for tr in trajs], axis=0),
        "traj_q_ref": np.stack([tr["q_ref"] for tr in trajs], axis=0),
        "traj_q_start": np.stack([tr["q_start"] for tr in trajs], axis=0),
        "traj_tcp_mm_rpy": np.stack([tr["tcp_mm_rpy"] for tr in trajs], axis=0),
    })

    n_branch, n_branch_starts = 20, 16
    npz_data["branch_target_indices"] = np.linspace(0, 299, n_branch, dtype=int)
    npz_data["branch_starts"] = rng.uniform(lower, upper, size=(n_branch, n_branch_starts, 6))
    np.savez_compressed(out_dir / "cases.npz", **npz_data)

    meta = {
        "urdf_path": str(Path(args.urdf).resolve()),
        "lower_rad": lower.tolist(), "upper_rad": upper.tolist(),
        "lower_deg": np.rad2deg(lower).round(4).tolist(), "upper_deg": np.rad2deg(upper).round(4).tolist(),
        "flange_max_radius_triangle_bound_m": r_bound_flange,
        "home_seed_rad": home.tolist(),
        "tcp_presets_mm_rpy": {"ZERO": TCP_ZERO.tolist(), "G2_DEFAULT": TCP_G2.tolist(), "CUSTOM_6D": TCP_6D.tolist()},
        "suites": {k: int(v["seed"].shape[0]) for k, v in suites.items()},
        "ms_targets": n_ms, "ms_starts_per_target": 10,
        "branch_targets": n_branch, "branch_starts_per_target": n_branch_starts,
        "out_of_reach_breakdown": {
            "far_50mm_beyond_triangle_bound": int(np.sum(np.array(kinds) == 0)),
            "far_200mm_beyond_triangle_bound": int(np.sum(np.array(kinds) == 1)),
            "proof": "||p_link6(q)|| <= sum||t_i|| = 1.0309 m；目标法兰位置模长 = 1.0309 + extra，严格无解。",
        },
        "singular_centers_rad": [q.tolist() for q in q_sing_list],
        "singular_centers_s_min": [ref.sigma_min(q) for q in q_sing_list],
        "trajectories": [
            {"name": tr["name"], "tcp_mm_rpy": tr["tcp_mm_rpy"].tolist(), "n_steps": tr["n_steps"], "dt_s": 0.01,
             "max_ref_step_rad": tr["max_ref_step_rad"], "min_s_min_flange": tr["min_s_min_flange"]}
            for tr in trajs
        ],
    }
    (out_dir / "cases_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("suites", "ms_targets", "branch_targets", "singular_centers_s_min")}, indent=2, ensure_ascii=False))
    print("trajectories:", [(t["name"], round(t["max_ref_step_rad"], 5), f"{t['min_s_min_flange']:.2e}", t["n_steps"]) for t in meta["trajectories"]])


if __name__ == "__main__":
    main()
