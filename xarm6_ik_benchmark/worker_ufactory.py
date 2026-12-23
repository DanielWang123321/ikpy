"""纯 NumPy 的 ufactory_genesis IK 执行器（不导入 genesis / torch / mujoco）。

运行：PYTHONPATH=<ufactory_genesis 仓库根> python worker_ufactory.py --cases-dir ... --out-dir ...
"""
from __future__ import annotations

import argparse
import platform
import sys
import time

import numpy as np

from bench_runner import ResultCollector, measure_point_method, measure_trajectories
from common import matrix_rpy, se3_to_mm_rpy

TCP_PRESETS = np.array([
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 178.6, 0.0, 0.0, 0.0],
    [15.0, -25.0, 120.0, 0.15, -0.25, 0.4],
])


def tcp_index(tcp_mm_rpy):
    arr = np.asarray(tcp_mm_rpy, dtype=np.float64).reshape(6)
    for idx, p in enumerate(TCP_PRESETS):
        if np.allclose(arr, p, atol=1e-9, rtol=0.0):
            return idx
    raise ValueError(f"未预注册的 TCP 参数: {arr.tolist()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases-dir", default="/workspace/xarm6_ik_benchmark/work")
    parser.add_argument("--out-dir", default="/workspace/xarm6_ik_benchmark/work")
    args = parser.parse_args()

    from ufactory.control import ArmController, CalibratedKinematicsChain, solve_exact_ik
    import ufactory.control.solvers as uf_solvers

    t0 = time.perf_counter()
    data = dict(np.load(f"{args.cases_dir}/cases.npz", allow_pickle=False))
    urdf = str(data["urdf_path"])
    chains = [CalibratedKinematicsChain.from_robot("xarm6", urdf_path=urdf, tcp_offset_mm_rpy=tcp) for tcp in TCP_PRESETS]
    ctrls_exact = [ArmController.from_robot("xarm6", urdf_path=urdf, tcp_offset_mm_rpy=tcp, check_torque_limits=False, allow_approx_motion=False) for tcp in TCP_PRESETS]
    ctrls_approx = [ArmController.from_robot("xarm6", urdf_path=urdf, tcp_offset_mm_rpy=tcp, check_torque_limits=False, allow_approx_motion=True) for tcp in TCP_PRESETS]
    model_setup_s = time.perf_counter() - t0

    col = ResultCollector("ufactory_pure_numpy")
    col.meta["model_setup_s"] = model_setup_s
    col.meta["versions"] = {"python": platform.python_version(), "numpy": np.__version__, "uf_solvers_file": uf_solvers.__file__}
    print(f"[uf_pure] model setup {model_setup_s:.3f}s", flush=True)

    pack_list = []
    for sname in ("near_0p15", "medium_0p6", "cold_home", "near_limits", "out_of_reach", "singular_near"):
        prefix = f"suite__{sname}__"
        s = {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}
        n = len(s["seed"])
        t_idx = np.array([tcp_index(t) for t in s["tcp_mm_rpy"]], dtype=int)
        target_tcp = np.stack([s["targets_flange"][i] @ chains[t_idx[i]].tcp_transform_m for i in range(n)], axis=0)
        pose_mm_rpy = np.stack([se3_to_mm_rpy(target_tcp[i]) for i in range(n)], axis=0)
        pose_m_rpy = np.empty((n, 6))
        for i in range(n):
            pose_m_rpy[i, :3] = target_tcp[i, :3, 3]
            pose_m_rpy[i, 3:] = matrix_rpy(target_tcp[i, :3, :3])
        pack_list.append({"name": sname, "s": s, "t_idx": t_idx, "target_tcp": target_tcp, "pose_mm_rpy": pose_mm_rpy, "pose_m_rpy": pose_m_rpy})

    def prep_point(s_arr, i, mode):
        for pack in pack_list:
            if np.shares_memory(pack["s"]["seed"], s_arr["seed"]):
                return (int(pack["t_idx"][i]), pack["target_tcp"][i], pack["pose_mm_rpy"][i], pack["pose_m_rpy"][i], pack["s"]["seed"][i], mode)
        raise KeyError("suite 缓存未找到")

    def call_uf_single(p, i, mode):
        ti, t_tcp, _, _, seed, m = p
        sd = None if m == "default_zero" else seed
        res = solve_exact_ik(chains[ti], t_tcp, seed_q_rad=sd, include_tcp=True, cold_start_fallback=False)
        return res.q_rad, 0

    measure_point_method(col, "uf_single", data, call_uf_single, prep_point, run_default_zero_seed=True,
                         note="solve_exact_ik(cold_start_fallback=False)，默认 pos_tol=1e-7m, rot_tol=1e-5rad；失败抛 ValueError 记为未返回")
    col.save(args.out_dir, "ufactory_pure")

    def call_uf_sdk(p, i, mode):
        ti, _, p_mm_rpy, _, seed, m = p
        sd = None if m == "default_zero" else seed
        code, q = ctrls_exact[ti].get_inverse_kinematics(p_mm_rpy, input_is_radian=True, return_is_radian=True, seed_q=sd)
        return (np.asarray(q, dtype=np.float64), 0) if (code == 0 and len(q)) else (None, 0)

    measure_point_method(col, "uf_sdk", data, call_uf_sdk, prep_point, run_default_zero_seed=True,
                         note="ArmController.get_inverse_kinematics，cold_start_fallback=True（先 seed 再试启发式种子+限位中点），code!=0 记失败")
    col.save(args.out_dir, "ufactory_pure")

    # 轨迹
    traj_tcp_idx = [tcp_index(t) for t in data["traj_tcp_mm_rpy"]]
    n_traj, n_steps = data["traj_targets_flange"].shape[:2]
    traj_pose_m_rpy = np.empty((n_traj, n_steps, 6))
    for ti in range(n_traj):
        t_tcp_all = data["traj_targets_flange"][ti] @ chains[traj_tcp_idx[ti]].tcp_transform_m
        for k in range(n_steps):
            traj_pose_m_rpy[ti, k, :3] = t_tcp_all[k, :3, 3]
            traj_pose_m_rpy[ti, k, 3:] = matrix_rpy(t_tcp_all[k, :3, :3])

    def traj_uf_single(ti, k, t_fl, tcp, last_q, is_first):
        tidx = traj_tcp_idx[ti]
        res = solve_exact_ik(chains[tidx], t_fl @ chains[tidx].tcp_transform_m, seed_q_rad=last_q, include_tcp=True, cold_start_fallback=False)
        return res.q_rad, 0

    measure_trajectories(col, "uf_single", data, traj_uf_single, note="闭环 solve_exact_ik 单种子，未收敛抛错后保持上一步指令")

    def traj_uf_sdk(ti, k, t_fl, tcp, last_q, is_first):
        tidx = traj_tcp_idx[ti]
        t_tcp = t_fl @ chains[tidx].tcp_transform_m
        code, q = ctrls_exact[tidx].get_inverse_kinematics(se3_to_mm_rpy(t_tcp), seed_q=last_q)
        return (np.asarray(q), 0) if code == 0 else (None, 0)

    measure_trajectories(col, "uf_sdk", data, traj_uf_sdk, note="闭环 get_inverse_kinematics（带 4 种子 cold_start_fallback），code!=0 保持上一步")

    def traj_uf_approx(ti, k, t_fl, tcp, last_q, is_first):
        tidx = traj_tcp_idx[ti]
        res = ctrls_approx[tidx].solve_step(traj_pose_m_rpy[ti, k], last_q, dt_s=0.01, include_tcp=True)
        return res.q_rad, int(res.used_approx)

    measure_trajectories(col, "uf_approx", data, traj_uf_approx,
                         note="solve_cartesian_step(allow_approx_motion=True, dt_s=0.01)：精确 IK 失败或进入奇异带时退到固件对齐 DLS；warned 计数表示 used_approx 步数")
    col.save(args.out_dir, "ufactory_pure")

    # 多起点（相同 10 起点）
    ms_starts = data["suite__cold_home__ms_starts"]
    n_ms, k_ms, _ = ms_starts.shape
    ch_pack = next(p for p in pack_list if p["name"] == "cold_home")
    cand_q = np.full((n_ms, k_ms, 6), np.nan)
    choice_q = np.full((n_ms, 6), np.nan)
    choice_t = np.zeros(n_ms)
    for i in range(n_ms):
        ti = int(ch_pack["t_idx"][i])
        t_tcp = ch_pack["target_tcp"][i]
        elapsed, got_first = 0.0, False
        for k in range(k_ms):
            tk0 = time.perf_counter()
            try:
                qk = solve_exact_ik(chains[ti], t_tcp, seed_q_rad=ms_starts[i, k], include_tcp=True, cold_start_fallback=False).q_rad
            except ValueError:
                qk = None
            elapsed += time.perf_counter() - tk0
            if qk is not None:
                cand_q[i, k] = qk
                if not got_first:
                    got_first, choice_q[i], choice_t[i] = True, qk, elapsed
        if not got_first:
            choice_t[i] = elapsed
    col.register_method("uf_ms10_seq", note="相同 10 起点顺序执行 solve_exact_ik（cold_start_fallback=False），首个成功解胜出并提前退出（同起点集包装）")
    col.add("ms__uf_ms10_seq__choice_q", choice_q)
    col.add("ms__uf_ms10_seq__choice_t", choice_t)
    col.add("ms__uf_ms10_seq__cand_q", cand_q)
    col.save(args.out_dir, "ufactory_pure")

    # 分支枚举（相同起点）
    s_idx = data["branch_target_indices"]
    b_starts = data["branch_starts"]
    n_branch, n_branch_starts, _ = b_starts.shape
    b_cand_q = np.full((n_branch, n_branch_starts, 6), np.nan)
    b_t = np.zeros(n_branch)
    for bi in range(n_branch):
        ci = int(s_idx[bi])
        ti = int(ch_pack["t_idx"][ci])
        t_tcp = ch_pack["target_tcp"][ci]
        t0 = time.perf_counter()
        for k in range(n_branch_starts):
            try:
                b_cand_q[bi, k] = solve_exact_ik(chains[ti], t_tcp, seed_q_rad=b_starts[bi, k], include_tcp=True, cold_start_fallback=False).q_rad
            except ValueError:
                pass
        b_t[bi] = time.perf_counter() - t0
    col.register_method("uf_branch20", note="同一目标从相同随机起点分别跑单起点 solve_exact_ik，汇总候选后统一去重（自定义批量枚举）")
    col.add("br__uf_branch20__cand_q", b_cand_q)
    col.add("br__uf_branch20__pool_t", b_t)
    col.meta["heavy_imports_loaded"] = {m: (m in sys.modules) for m in ("genesis", "torch", "mujoco", "scipy")}
    col.save(args.out_dir, "ufactory_pure")


if __name__ == "__main__":
    main()
