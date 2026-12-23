"""ikpy IK 基准执行器（工作区本地 ikpy 5.0 源码，numpy/SciPy 与 JAX/LM 后端）。

用法：
  JAX_PLATFORMS=cpu python worker_ikpy.py --x64 0 ...
  JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python worker_ikpy.py --x64 1 ...
"""
from __future__ import annotations

import argparse
import os
import platform
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--x64", type=int, default=0, choices=[0, 1])
    parser.add_argument("--cases-dir", default="/tmp/ik_bench_work")
    parser.add_argument("--out-dir", default="/tmp/ik_bench_work")
    args = parser.parse_args()

    os.environ["JAX_ENABLE_X64"] = str(args.x64)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import numpy as np
    import jax
    import scipy
    jax.config.update("jax_enable_x64", bool(args.x64))

    from ikpy import __version__ as ikpy_version
    from ikpy.chain import Chain
    from ikpy.inverse_kinematics import IKConvergenceWarning

    from bench_runner import ResultCollector, WarningCatcher, measure_point_method, measure_trajectories

    data = dict(np.load(f"{args.cases_dir}/cases.npz", allow_pickle=False))
    urdf = str(data["urdf_path"])

    t0 = time.perf_counter()
    chain = Chain.from_urdf_file(urdf, base="link_base", tip="link6")
    model_setup_s = time.perf_counter() - t0

    tj0 = time.perf_counter()
    _ = chain.jax_cache  # 触发 JAX cache 创建与 FK AOT 编译，单独计时
    jax_cache_init_s = time.perf_counter() - tj0

    active_mask = np.asarray(chain.active_joints_mask, dtype=bool)
    n_chain = len(chain.joints)

    def full_from_q(q6):
        out = np.zeros(n_chain, dtype=np.float64)
        out[active_mask] = np.asarray(q6, dtype=np.float64)
        return out

    def full_from_q_batch(q6_mat):
        mat = np.asarray(q6_mat, dtype=np.float64)
        out = np.zeros((mat.shape[0], n_chain), dtype=np.float64)
        out[:, active_mask] = mat
        return out

    suffix = "f64" if args.x64 else "f32"
    tag = f"ikpy_{suffix}"
    col = ResultCollector(tag)
    col.meta["model_setup_s"] = model_setup_s
    col.meta["jax_cache_aot_init_s"] = jax_cache_init_s
    col.meta["versions"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "jax": jax.__version__,
        "ikpy": ikpy_version,
        "jax_enable_x64": bool(jax.config.jax_enable_x64),
        "chain_len": n_chain,
        "active_mask": active_mask.tolist(),
    }
    print(f"[{tag}] chain setup={model_setup_s:.3f}s, jax_cache AOT init={jax_cache_init_s:.3f}s, n_chain_joints={n_chain}", flush=True)

    point_specs: list[tuple[str, str, dict]] = []
    if not args.x64:
        point_specs.append(("ikpy_scipy", "numpy", {}))
    point_specs.append((f"ikpy_jax_{suffix}", "jax", {}))

    for mname, backend, kw in point_specs:
        def make_prep(backend=backend):
            def prep(s_arr, i, mode):
                init_pos = None if mode == "default_zero" else full_from_q(s_arr["seed"][i])
                return (s_arr["targets_flange"][i], init_pos, mode)
            return prep

        def make_call(backend=backend, kw=kw):
            def call(p, i, mode):
                target, init_pos, _ = p
                with WarningCatcher(IKConvergenceWarning) as wc:
                    sol = chain.inverse_kinematics_frame(
                        target, initial_position=init_pos, backend=backend, orientation_mode="all", **kw
                    )
                return chain.active_from_full(sol), wc.count
            return call

        measure_point_method(
            col, mname, data, make_call(), make_prep(),
            run_default_zero_seed=True,
            note=f"backend={backend}（ikpy 5.0 公开 inverse_kinematics_frame，orientation_mode='all'），warn 统计 IKConvergenceWarning 次数",
        )
        col.save(args.out_dir, tag)

    # 轨迹测试
    def make_traj(mname, backend, guard_warn, kw=None):
        kw = kw or {}

        def step(ti, k, t_fl, tcp, last_q, is_first):
            seed_full = full_from_q(last_q)
            with WarningCatcher(IKConvergenceWarning) as wc:
                sol = chain.inverse_kinematics_frame(
                    t_fl, initial_position=seed_full, backend=backend, orientation_mode="all", **kw
                )
            has_warn = wc.count > 0
            if guard_warn and has_warn:
                return None, True  # 触发警告则视为失败并保持上一步
            return chain.active_from_full(sol), has_warn

        policy = "警告守护（触发 IKConvergenceWarning 即保持上一步指令）" if guard_warn else "直接采信返回解（不拦截警告，记录 warned 步数）"
        measure_trajectories(col, mname, data, step, note=f"backend={backend}，闭环 last_q 自馈；策略：{policy}")
        col.save(args.out_dir, tag)

    for mname, backend, _ in point_specs:
        make_traj(mname, backend, False)
        make_traj(f"{mname}_guard", backend, True)

    # 多起点对比：cold_home 前 200 个目标，相同 10 起点 ms_starts
    n_ms = 200
    ch_t = data["suite__cold_home__targets_flange"][:n_ms]
    ms_s10 = data["suite__cold_home__ms_starts"][:n_ms]
    ms_s10_full = full_from_q_batch(ms_s10.reshape(-1, 6)).reshape(n_ms, 10, n_chain)

    ms_specs = []
    if not args.x64:
        ms_specs.append((f"ikpy_ms10_numpy", "numpy"))
    ms_specs.append((f"ikpy_ms10_jax_{suffix}", "jax"))

    for mname, backend in ms_specs:
        # 预热 3 个目标（编译/预热多起点路径）
        for wi in range(3):
            with WarningCatcher(IKConvergenceWarning):
                _ = chain.inverse_kinematics_frame(
                    ch_t[wi], initial_position=ms_s10_full[wi], orientation_mode="all", backend=backend
                )
        choice_q = np.full((n_ms, 6), np.nan, dtype=np.float64)
        choice_t = np.zeros(n_ms)
        choice_warn = np.zeros(n_ms, dtype=np.uint8)
        for i in range(n_ms):
            with WarningCatcher(IKConvergenceWarning) as wc:
                t0 = time.perf_counter()
                sol = chain.inverse_kinematics_frame(
                    ch_t[i], initial_position=ms_s10_full[i], orientation_mode="all", backend=backend
                )
                choice_t[i] = time.perf_counter() - t0
            choice_q[i] = chain.active_from_full(sol)
            choice_warn[i] = wc.count

        # 候选池（计时外获取，用于 best-of-K 覆盖率与分支距离分析）
        cand_q = np.full((n_ms, 10, 6), np.nan, dtype=np.float64)
        for i in range(n_ms):
            if backend == "jax":
                sols_full = chain.jax_cache.inverse_kinematics_starts(ch_t[i], ms_s10_full[i], orientation_mode="all")
                cand_q[i] = np.asarray(sols_full)[:, active_mask]
            else:
                for k in range(10):
                    with WarningCatcher(IKConvergenceWarning):
                        s_one = chain.inverse_kinematics_frame(
                            ch_t[i], initial_position=ms_s10_full[i, k], orientation_mode="all", backend="numpy"
                        )
                    cand_q[i, k] = chain.active_from_full(s_one)

        col.register_method(mname, note=f"ikpy 原生多起点公开 API（initial_position 传 10 个起点，backend={backend}，取残差最优解）")
        col.add(f"ms__{mname}__choice_q", choice_q)
        col.add(f"ms__{mname}__choice_t", choice_t)
        col.add(f"ms__{mname}__choice_warn", choice_warn)
        col.add(f"ms__{mname}__cand_q", cand_q)
        col.save(args.out_dir, tag)
        print(f"[{tag}] multistart {mname} done", flush=True)

    # 分支枚举：相同 32 起点
    s32_idx = data["branch_target_indices"]
    s32_starts = data["branch_starts"]
    s32_t = data["suite__cold_home__targets_flange"][s32_idx]
    s32_full = full_from_q_batch(s32_starts.reshape(-1, 6)).reshape(len(s32_idx), 32, n_chain)

    br_specs = []
    if not args.x64:
        br_specs.append(("ikpy_branch32_scipy", "numpy"))
    br_specs.append((f"ikpy_branch32_jax_{suffix}", "jax"))

    for bname, backend in br_specs:
        # 预热
        if backend == "jax":
            _ = chain.jax_cache.inverse_kinematics_starts(s32_t[0], s32_full[0], orientation_mode="all")
        b_cand = np.full((len(s32_idx), 32, 6), np.nan, dtype=np.float64)
        b_t = np.zeros(len(s32_idx))
        b_native_t = np.zeros(len(s32_idx))
        for bi in range(len(s32_idx)):
            t0 = time.perf_counter()
            if backend == "jax":
                sols_full = chain.jax_cache.inverse_kinematics_starts(s32_t[bi], s32_full[bi], orientation_mode="all")
                b_cand[bi] = np.asarray(sols_full)[:, active_mask]
            else:
                for k in range(32):
                    with WarningCatcher(IKConvergenceWarning):
                        s_one = chain.inverse_kinematics_frame(
                            s32_t[bi], initial_position=s32_full[bi, k], orientation_mode="all", backend="numpy"
                        )
                    b_cand[bi, k] = chain.active_from_full(s_one)
            b_t[bi] = time.perf_counter() - t0
            with WarningCatcher(IKConvergenceWarning):
                t0 = time.perf_counter()
                _ = chain._inverse_kinematics_solutions_frame(
                    s32_t[bi], initial_position=s32_full[bi], orientation_mode="all", backend=backend, max_error=1e-3
                )
                b_native_t[bi] = time.perf_counter() - t0
        col.register_method(bname, note=f"同一目标从相同 32 个起点求解并收集全部候选（backend={backend}），统一外部 FK 验证与 mod 2π 去重")
        col.add(f"br__{bname}__cand_q", b_cand)
        col.add(f"br__{bname}__pool_t", b_t)
        col.add(f"br__{bname}__native_t", b_native_t)
        col.save(args.out_dir, tag)
        print(f"[{tag}] branch enum {bname} done", flush=True)

    col.save(args.out_dir, tag)


if __name__ == "__main__":
    main()
