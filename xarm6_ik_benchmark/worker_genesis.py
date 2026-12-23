"""Genesis 引擎原生 robot.inverse_kinematics 基准执行器（CPU 后端）。

无头容器缺少 EGL，仅在构建场景前跳过 visualizer 的 OpenGL rasterizer.build()；
不修改任何物理、运动学或 IK 内核代码。IK 目标统一传 link6 法兰的 pos(m) 与 quat(wxyz)，
所有成功/误差指标由聚合器用独立参考 FK 重算。
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np

from bench_runner import ResultCollector, measure_point_method, measure_trajectories
from common import rot_to_quat_wxyz, so3_angle

POINT_SUITES = ("near_0p15", "medium_0p6", "cold_home", "near_limits", "out_of_reach", "singular_near")


def build_scene(gs, urdf: str, n_envs: int = 0):
    from ufactory.simulation import make_rigid_options

    t0 = time.perf_counter()
    scene = gs.Scene(show_viewer=False, rigid_options=make_rigid_options(gs))
    robot = scene.add_entity(gs.morphs.URDF(file=urdf, fixed=True, pos=(0.0, 0.0, 0.0)))
    scene._visualizer._rasterizer.build = lambda: None  # 跳过离屏 OpenGL 渲染器，IK 内核不依赖它
    if n_envs > 0:
        scene.build(n_envs=n_envs, env_spacing=(0.0, 0.0))
    else:
        scene.build()
    setup_s = time.perf_counter() - t0
    link6 = next(l for l in robot.links if l.name.split("/")[-1] == "link6")
    jmap = {j.name.split("/")[-1]: j for j in robot.joints}
    arm_dof_idx = [int(jmap[f"joint{i}"].dofs_idx_local[0]) for i in range(1, 7)]
    return scene, robot, link6, arm_dof_idx, setup_s


def extract_arm(q_sol, arm_dof_idx, ndim_expected=None):
    arr = np.asarray(q_sol.detach().cpu().numpy(), dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[0] == 1:
            arr = arr[0]
    q_arm = arr[arm_dof_idx]
    return np.asarray(q_arm, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", type=int, default=32, choices=[32, 64])
    parser.add_argument("--cases-dir", default="/tmp/ik_bench_work")
    parser.add_argument("--out-dir", default="/tmp/ik_bench_work")
    args = parser.parse_args()

    p = args.precision
    prefix_m = f"gs{p}"

    import genesis as gs
    import torch
    from ufactory.simulation import GenesisRuntimeManager, forward_kinematics

    data = dict(np.load(f"{args.cases_dir}/cases.npz", allow_pickle=False))
    urdf = str(data["urdf_path"])

    col = ResultCollector(f"genesis_engine_p{p}")
    with GenesisRuntimeManager.for_backend("cpu", precision=str(p), seed=0, logging_level="warning"):
        t0 = time.perf_counter()
        scene, robot, link6, arm_dof_idx, scene_setup_s = build_scene(gs, urdf, n_envs=0)
        col.meta["model_setup_s"] = scene_setup_s
        col.meta["gs_init_and_import_s_note"] = "GenesisRuntimeManager 上下文外的 gs/torch 导入在计时外完成"
        col.meta["versions"] = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "genesis": gs.__version__,
            "gs_device": str(gs.device),
            "gs_tc_float": str(gs.tc_float),
            "precision": p,
            "torch_num_threads": torch.get_num_threads(),
            "arm_dof_idx": arm_dof_idx,
            "link6_idx_local": int(link6.idx_local),
            "robot_n_qs": int(robot.n_qs),
            "robot_n_dofs": int(robot.n_dofs),
        }
        print(f"[{prefix_m}] scene built in {scene_setup_s:.2f}s, n_qs={robot.n_qs}, arm_dof_idx={arm_dof_idx}", flush=True)

        # 跨模型 FK 一致性校验：直接验证 Genesis 引擎 FK 与生成目标用参考 URDF FK 是否一致
        from ufactory.kinematics.genesis import normalize_init_qpos
        q_sample = data["suite__near_0p15__q_true"][:50]
        max_fk_pos_err = 0.0
        max_fk_rot_err = 0.0
        for i in range(50):
            qt = torch.as_tensor(q_sample[i], dtype=gs.tc_float, device=gs.device)
            lpos, lquat = forward_kinematics(robot, qt)
            gp = (lpos[link6.idx_local] if lpos.ndim == 2 else lpos[0, link6.idx_local]).detach().cpu().numpy()
            gq = (lquat[link6.idx_local] if lquat.ndim == 2 else lquat[0, link6.idx_local]).detach().cpu().numpy()
            t_ref = data["suite__near_0p15__targets_flange"][i]
            max_fk_pos_err = max(max_fk_pos_err, float(np.linalg.norm(gp - t_ref[:3, 3])))
            w, x, y, z = [float(v) for v in gq]
            qxyzw_r = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            max_fk_rot_err = max(max_fk_rot_err, so3_angle(t_ref[:3, :3], qxyzw_r))
        col.meta["gs_vs_ref_fk_max_pos_err_m"] = max_fk_pos_err
        col.meta["gs_vs_ref_fk_max_rot_err_rad"] = max_fk_rot_err
        print(f"[{prefix_m}] Genesis FK vs ref URDF FK: pos_err={max_fk_pos_err:.3e} m, rot_err={max_fk_rot_err:.3e} rad", flush=True)

        # 预生成各测试集在 link6 上的原生输入（米 + wxyz 四元数），计时器外准备
        prep_map = {}
        for sname in POINT_SUITES:
            pack = {
                "pos": [data[f"suite__{sname}__targets_flange"][i, :3, 3].copy() for i in range(len(data[f"suite__{sname}__seed"]))],
                "quat": [rot_to_quat_wxyz(data[f"suite__{sname}__targets_flange"][i, :3, :3]).astype(np.float64) for i in range(len(data[f"suite__{sname}__seed"]))],
                "seed": data[f"suite__{sname}__seed"],
            }
            prep_map[sname] = pack
        # 用 seed 数组形状匹配对应 pack（s_arr 可能为前 200 切片）
        def find_pack(s_arr):
            for sname, pack in prep_map.items():
                if np.shares_memory(pack["seed"], s_arr["seed"]):
                    return pack
            raise KeyError("suite 缓存未找到")

        q_zero_full = torch.zeros(int(robot.n_qs), dtype=gs.tc_float, device=gs.device)

        specs = [
            (f"{prefix_m}_default", {}, True, "Genesis 默认参数（max_samples=50, iters=20, damping=0.01, pos_tol=5e-4m, rot_tol=5e-3rad）"),
            (f"{prefix_m}_seed1", {"max_samples": 1}, True, "严格单起点（max_samples=1，其余 Genesis 默认参数）"),
            (f"{prefix_m}_seed1_tight", {"max_samples": 1, "max_solver_iters": 100, "pos_tol": 1e-5, "rot_tol": 1e-4, "damping": 1e-3}, False,
             "严格单起点 + 收紧容差 pos_tol=1e-5m, rot_tol=1e-4rad, iters=100, damping=1e-3"),
            (f"{prefix_m}_ms50_tight", {"max_samples": 50, "max_solver_iters": 100, "pos_tol": 1e-5, "rot_tol": 1e-4, "damping": 1e-3}, False,
             "默认多采样重启预算 max_samples=50 + 收紧容差 pos_tol=1e-5m, rot_tol=1e-4rad"),
        ]

        for mname, kw, run_def, note in specs:
            params = dict(kw)

            def make_prep():
                def prep(s_arr, i, mode):
                    pack = find_pack(s_arr)
                    if mode == "default_zero":
                        # init_qpos=None 时 Genesis 读当前 live qpos；将其置于 URDF 零位（原始默认状态）
                        robot.set_qpos(q_zero_full)
                        init_q = None
                    else:
                        init_q = normalize_init_qpos(robot, pack["seed"][i], arm_dof_idx).detach().cpu().numpy()
                    return (pack["pos"][i], pack["quat"][i], init_q)
                return prep

            def make_call(params=params):
                def call(p_in, i, mode):
                    pos, quat, init_q = p_in
                    q_sol, err_pose = robot.inverse_kinematics(
                        link=link6,
                        pos=pos,
                        quat=quat,
                        init_qpos=init_q,
                        dofs_idx_local=arm_dof_idx,
                        respect_joint_limit=True,
                        return_error=True,
                        seed=12345,
                        **params,
                    )
                    q_arm = extract_arm(q_sol, arm_dof_idx)
                    err = np.asarray(err_pose.detach().cpu().numpy()).reshape(-1)
                    # 记录自报误差是否超 Genesis 自身目标容差（作为自检标志，不作为评分依据）
                    pe_self = float(np.linalg.norm(err[:3]))
                    re_self = float(np.linalg.norm(err[3:]))
                    ptol = params.get("pos_tol", 5e-4)
                    rtol = params.get("rot_tol", 5e-3)
                    not_ok_self = int(pe_self > ptol or re_self > rtol)
                    return q_arm, not_ok_self
                return call

            measure_point_method(
                col, mname, data, make_call(), make_prep(),
                run_default_zero_seed=run_def,
                note=note + "；warn 标志记录自报残差是否超过本次设定容差（评分全用外部参考 FK）",
            )
            col.save(args.out_dir, f"genesis_p{p}")

        # 轨迹测试（Scene A，单环境闭环自馈 last_q）
        traj_link_pos = [
            [data["traj_targets_flange"][ti, k, :3, 3].copy() for k in range(data["traj_targets_flange"].shape[1])]
            for ti in range(len(data["traj_targets_flange"]))
        ]
        traj_link_quat = [
            [rot_to_quat_wxyz(data["traj_targets_flange"][ti, k, :3, :3]).astype(np.float64) for k in range(data["traj_targets_flange"].shape[1])]
            for ti in range(len(data["traj_targets_flange"]))
        ]

        def make_traj(params, guard_mode):
            def step(ti, k, t_fl, tcp, last_q, is_first):
                init_q = normalize_init_qpos(robot, last_q, arm_dof_idx).detach().cpu().numpy()
                q_sol, err_pose = robot.inverse_kinematics(
                    link=link6,
                    pos=traj_link_pos[ti][k],
                    quat=traj_link_quat[ti][k],
                    init_qpos=init_q,
                    dofs_idx_local=arm_dof_idx,
                    respect_joint_limit=True,
                    return_error=True,
                    seed=12345,
                    **params,
                )
                q_arm = extract_arm(q_sol, arm_dof_idx)
                err = np.asarray(err_pose.detach().cpu().numpy()).reshape(-1)
                pe = float(np.linalg.norm(err[:3]))
                re = float(np.linalg.norm(err[3:]))
                if guard_mode == "link6_pos2mm":
                    # 复刻 ufactory/kinematics/genesis.py solve_link6_ik 默认 max_pos_err_m=2e-3 的守护（只查位置不查姿态）
                    if pe > 2e-3:
                        return None, True
                    return q_arm, False
                return q_arm, 0
            return step

        gs_trajs = [
            (f"{prefix_m}_default", {}, None, "Genesis 默认 IK 参数，直接采信返回解（不检查误差）"),
            (f"{prefix_m}_default_guard", {}, "link6_pos2mm", "复刻仓库 solve_link6_ik 守护策略：默认 IK + 位置残差>2mm 判失败并保持上一步（姿态残差不设限）"),
            (f"{prefix_m}_seed1_tight", {"max_samples": 1, "max_solver_iters": 100, "pos_tol": 1e-5, "rot_tol": 1e-4, "damping": 1e-3}, None,
             "单起点收紧容差 IK，直接采信返回解"),
        ]
        for mname, params, gmode, note in gs_trajs:
            measure_trajectories(col, mname, data, make_traj(params, gmode), note=f"{note}；闭环 last_q 自馈")
            col.save(args.out_dir, f"genesis_p{p}")

        # 以下为批量/多环境并行实验：在 Scene A 全部计时完成后再惰性构建 n_envs=64 的 Scene B
        print(f"[{prefix_m}] building batched scene (n_envs=64) for parallel/multi-start/batch tests...", flush=True)
        tb0 = time.perf_counter()
        scene_b, robot_b, link6_b, arm_dof_idx_b, scene_b_setup_s = build_scene(gs, urdf, n_envs=64)
        col.meta["batched_scene_n_envs64_setup_s"] = scene_b_setup_s
        print(f"[{prefix_m}] batched scene built in {scene_b_setup_s:.2f}s", flush=True)

        def call_parallel(envs_count, pos_mat, quat_mat, init_full_mat, params):
            envs_idx = list(range(envs_count))
            t0 = time.perf_counter()
            q_sol, err_pose = robot_b.inverse_kinematics(
                link=link6_b,
                pos=pos_mat,
                quat=quat_mat,
                init_qpos=init_full_mat,
                dofs_idx_local=arm_dof_idx_b,
                respect_joint_limit=True,
                return_error=True,
                seed=12345,
                envs_idx=envs_idx,
                **params,
            )
            q_np = np.asarray(q_sol.detach().cpu().numpy(), dtype=np.float64)
            if q_np.ndim == 1:
                q_np = q_np[None, :]
            cand = q_np[:, arm_dof_idx_b]
            err_np = np.asarray(err_pose.detach().cpu().numpy(), dtype=np.float64)
            err_np = err_np.reshape(-1, err_np.shape[-1])
            # 在计时内按 Genesis 自报误差挑选一个代表解（贴近用户取最优解的自然用法）
            score = np.linalg.norm(err_np[:, :3], axis=1) + 0.3 * np.linalg.norm(err_np[:, 3:], axis=1)
            best_k = int(np.argmin(score))
            choice = cand[best_k].copy()
            dt = time.perf_counter() - t0
            return choice, cand, dt

        n_ms = 200
        ms_s10 = data["suite__cold_home__ms_starts"][:n_ms]
        ms_t = data["suite__cold_home__targets_flange"][:n_ms]
        ms_params = [
            (f"{prefix_m}_ms10_parallel_def", {"max_samples": 1}, "10 个给定起点映射到 10 个并行环境同时求解（max_samples=1 无额外重启，默认步数/阻尼/容差）"),
            (f"{prefix_m}_ms10_parallel_tight", {"max_samples": 1, "max_solver_iters": 120, "damping": 1e-3, "pos_tol": 1e-5, "rot_tol": 1e-4},
             "10 个给定起点映射到 10 个并行环境同时求解（max_samples=1，iters=120, damping=1e-3, tol=1e-5m/1e-4rad）"),
        ]
        for mname, params, note in ms_params:
            # 预热
            for wi in range(3):
                pos_m = np.repeat(ms_t[wi, None, :3, 3], 10, axis=0)
                quat_m = np.repeat(rot_to_quat_wxyz(ms_t[wi, :3, :3])[None, :], 10, axis=0)
                init_m = np.asarray(ms_s10[wi], dtype=np.float64).copy()
                call_parallel(10, pos_m, quat_m, init_m, params)
            ch_q = np.zeros((n_ms, 6))
            ch_t = np.zeros(n_ms)
            c_q = np.zeros((n_ms, 10, 6))
            for i in range(n_ms):
                pos_m = np.repeat(ms_t[i, None, :3, 3], 10, axis=0)
                quat_m = np.repeat(rot_to_quat_wxyz(ms_t[i, :3, :3])[None, :], 10, axis=0)
                init_m = np.asarray(ms_s10[i], dtype=np.float64).copy()
                ch_q[i], c_q[i], ch_t[i] = call_parallel(10, pos_m, quat_m, init_m, params)
            col.register_method(mname, note=note)
            col.add(f"ms__{mname}__choice_q", ch_q)
            col.add(f"ms__{mname}__choice_t", ch_t)
            col.add(f"ms__{mname}__choice_warn", np.zeros(n_ms, dtype=np.uint8))
            col.add(f"ms__{mname}__cand_q", c_q)
            col.save(args.out_dir, f"genesis_p{p}")
            print(f"[{prefix_m}] parallel multistart {mname} done", flush=True)

        # 分支枚举 32 并行起点
        s32_idx = data["branch_target_indices"]
        s32_starts = data["branch_starts"]
        s32_t = data["suite__cold_home__targets_flange"][s32_idx]
        br_params = [
            (f"{prefix_m}_branch32_def", {"max_samples": 1}, "32 个给定起点在 32 个并行环境求解（max_samples=1，默认步数/容差）"),
            (f"{prefix_m}_branch32_tight", {"max_samples": 1, "max_solver_iters": 120, "damping": 1e-3, "pos_tol": 1e-5, "rot_tol": 1e-4},
             "32 个给定起点在 32 个并行环境求解（max_samples=1, iters=120, tol=1e-5m/1e-4rad）"),
        ]
        for bname, params, note in br_params:
            pos_m0 = np.repeat(s32_t[0, None, :3, 3], 32, axis=0)
            quat_m0 = np.repeat(rot_to_quat_wxyz(s32_t[0, :3, :3])[None, :], 32, axis=0)
            _ = call_parallel(32, pos_m0, quat_m0, s32_starts[0].copy(), params)
            b_cand = np.zeros((len(s32_idx), 32, 6))
            b_t = np.zeros(len(s32_idx))
            for bi in range(len(s32_idx)):
                pos_m = np.repeat(s32_t[bi, None, :3, 3], 32, axis=0)
                quat_m = np.repeat(rot_to_quat_wxyz(s32_t[bi, :3, :3])[None, :], 32, axis=0)
                _, cand, dt = call_parallel(32, pos_m, quat_m, s32_starts[bi].copy(), params)
                b_cand[bi] = cand
                b_t[bi] = dt
            col.register_method(bname, note=note)
            col.add(f"br__{bname}__cand_q", b_cand)
            col.add(f"br__{bname}__pool_t", b_t)
            col.save(args.out_dir, f"genesis_p{p}")
            print(f"[{prefix_m}] branch enum {bname} done", flush=True)

        # 多目标批量吞吐：B 个独立目标各自有不同种子，一次调用并行求解
        batch_bs = [1, 8, 16, 32, 64]
        batch_seeds = data["suite__cold_home__ms_starts"][:64, 1]  # 每个目标配不同的随机限位内种子
        batch_t_all = data["suite__cold_home__targets_flange"][:64]
        batch_specs = [
            (f"{prefix_m}_batch_default", {}, "批量多目标（各目标独立 seed）：Genesis 默认参数"),
            (f"{prefix_m}_batch_tight", {"max_samples": 10, "max_solver_iters": 100, "pos_tol": 1e-5, "rot_tol": 1e-4, "damping": 1e-3},
             "批量多目标（各目标独立 seed）：收紧容差 max_samples=10, iters=100, tol=1e-5m/1e-4rad, damping=1e-3"),
        ]
        for bname, params, note in batch_specs:
            inputs_b = []
            for b_val in batch_bs:
                pos_m = np.stack([batch_t_all[i, :3, 3] for i in range(b_val)], axis=0)
                quat_m = np.stack([rot_to_quat_wxyz(batch_t_all[i, :3, :3]) for i in range(b_val)], axis=0)
                init_m = batch_seeds[:b_val].copy()
                inputs_b.append((b_val, pos_m, quat_m, init_m))
            # 预热每个 B
            for b_val, pos_m, quat_m, init_m in inputs_b:
                envs_idx = list(range(b_val))
                _ = robot_b.inverse_kinematics(
                    link=link6_b, pos=pos_m, quat=quat_m, init_qpos=init_m,
                    dofs_idx_local=arm_dof_idx_b, respect_joint_limit=True,
                    seed=12345, envs_idx=envs_idx, **params,
                )
            n_reps = 7
            times_mat = np.zeros((len(batch_bs), n_reps))
            qs_mat = np.full((len(batch_bs), 64, 6), np.nan)
            for bi, (b_val, pos_m, quat_m, init_m) in enumerate(inputs_b):
                envs_idx = list(range(b_val))
                for rep in range(n_reps):
                    t0 = time.perf_counter()
                    q_sol = robot_b.inverse_kinematics(
                        link=link6_b, pos=pos_m, quat=quat_m, init_qpos=init_m,
                        dofs_idx_local=arm_dof_idx_b, respect_joint_limit=True,
                        seed=12345, envs_idx=envs_idx, **params,
                    )
                    dt = time.perf_counter() - t0
                    times_mat[bi, rep] = dt
                    if rep == 0:
                        q_np = np.asarray(q_sol.detach().cpu().numpy(), dtype=np.float64)
                        if q_np.ndim == 1:
                            q_np = q_np[None, :]
                        qs_mat[bi, :b_val] = q_np[:, arm_dof_idx_b]
            col.register_method(bname, note=note)
            col.add(f"batch__{bname}__times_s", times_mat)
            col.add(f"batch__{bname}__qs", qs_mat)
            col.save(args.out_dir, f"genesis_p{p}")
            print(f"[{prefix_m}] batch throughput {bname} done", flush=True)

    col.save(args.out_dir, f"genesis_p{p}")


if __name__ == "__main__":
    main()
