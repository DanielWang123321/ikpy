"""补充批量吞吐对比：让 ufactory / ikpy 在与 Genesis 相同的 64 个目标和随机种子上测批量吞吐。

运行：
  --lib uf   用 /tmp/venvs/ufpure/bin/python（PYTHONPATH 含 ufactory_genesis）
  --lib ikpy 用 /tmp/venvs/ikpy/bin/python
输出 raw_batch_{lib}.npz，键名与 worker_genesis.py 的 batch__* 对齐。
"""
from __future__ import annotations

import argparse
import platform
import time

import numpy as np

BATCH_BS = [1, 8, 16, 32, 64]
N_REPS = 7


def measure_batch_loops(col_meta, label, solve_loop_fn):
    """solve_loop_fn(b_val, targets_fl, seeds) -> (q_out (b,6), mean wall s per rep 由外层计时)。"""
    times = np.zeros((len(BATCH_BS), N_REPS))
    qs = np.full((len(BATCH_BS), 64, 6), np.nan)
    return times, qs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lib", choices=["uf", "ikpy"], required=True)
    parser.add_argument("--cases-dir", default="/tmp/ik_bench_work")
    parser.add_argument("--out-dir", default="/tmp/ik_bench_work")
    args = parser.parse_args()

    data = dict(np.load(f"{args.cases_dir}/cases.npz", allow_pickle=False))
    targets64 = data["suite__cold_home__targets_flange"][:64]
    seeds64 = data["suite__cold_home__ms_starts"][:64, 1]
    urdf = str(data["urdf_path"])

    methods = []  # list of (name, fn(B)->q_mat, note)
    init_times = {}

    if args.lib == "uf":
        from ufactory.control import CalibratedKinematicsChain, solve_exact_ik
        from ufactory import __file__ as uf_file
        chain = CalibratedKinematicsChain.from_robot("xarm6", urdf_path=urdf)  # TCP=0，targets 已是法兰目标

        def uf_single_loop(b_val):
            out = np.full((b_val, 6), np.nan)
            for i in range(b_val):
                try:
                    r = solve_exact_ik(chain, targets64[i], seed_q_rad=seeds64[i], include_tcp=False, cold_start_fallback=False)
                    out[i] = r.q_rad
                except ValueError:
                    pass
            return out

        methods.append(("uf_single_batch_loop", uf_single_loop, "非批量原生接口：串行 for 循环调用 solve_exact_ik（单种子）解 B 个独立目标"))
        versions = {"python": platform.python_version(), "numpy": np.__version__, "uf_file": uf_file}
        tag = "batch_uf"
    else:
        import jax
        import jax.numpy as jnp
        import scipy
        from ikpy import __version__ as ikpy_version
        from ikpy.chain import Chain
        from ikpy.inverse_kinematics import IKConvergenceWarning
        from ikpy.jax_backend import lm_solve
        from bench_runner import WarningCatcher

        chain = Chain.from_urdf_file(urdf, base="link_base", tip="link6")
        am = np.asarray(chain.active_joints_mask, dtype=bool)
        n_chain = len(chain.joints)

        def full_from_q(q6):
            out = np.zeros(n_chain)
            out[am] = q6
            return out

        def ikpy_scipy_loop(b_val):
            out = np.full((b_val, 6), np.nan)
            with WarningCatcher(IKConvergenceWarning):
                for i in range(b_val):
                    s = chain.inverse_kinematics_frame(
                        targets64[i], initial_position=full_from_q(seeds64[i]), orientation_mode="all", backend="numpy"
                    )
                    out[i] = chain.active_from_full(s)
            return out

        def ikpy_jax_loop(b_val):
            out = np.full((b_val, 6), np.nan)
            with WarningCatcher(IKConvergenceWarning):
                for i in range(b_val):
                    s = chain.inverse_kinematics_frame(
                        targets64[i], initial_position=full_from_q(seeds64[i]), orientation_mode="all", backend="jax"
                    )
                    out[i] = chain.active_from_full(s)
            return out

        methods.append(("ikpy_scipy_batch_loop", ikpy_scipy_loop, "非批量原生接口：串行 for 循环调用 ikpy inverse_kinematics_frame（backend='numpy'）解 B 个独立目标"))
        methods.append(("ikpy_jax_batch_loop", ikpy_jax_loop, "非批量原生接口：串行 for 循环调用 ikpy inverse_kinematics_frame（backend='jax'）解 B 个独立目标"))

        # 用户侧基于 ikpy 自带 lm_solve 的 jax.vmap 多目标并行扩展（明确非公开 API）
        cache = chain.jax_cache
        lower_b, upper_b = cache.lower_bounds, cache.upper_bounds
        active_indices = cache.active_indices
        active_pos_np = np.flatnonzero(am)
        active_pos_j = jnp.array(active_pos_np)
        res_fn = cache._create_residual_function("all", False)
        max_iter, ftol, xtol = cache._lm_options(None, None)

        def single_lm(seed_active, target_frame):
            init_full = jnp.zeros((n_chain,), dtype=seed_active.dtype).at[active_indices].set(seed_active)
            x0 = jnp.clip(seed_active, lower_b, upper_b)
            x, _, _ = lm_solve(lambda xx: res_fn(xx, target_frame, init_full), x0, lower_b, upper_b,
                               max_iter=max_iter, ftol=ftol, xtol=xtol)
            return x

        batched_lm = jax.jit(jax.vmap(single_lm, in_axes=(0, 0)))

        def ikpy_jax_vmap_ext(b_val):
            seeds_j = jnp.asarray(seeds64[:b_val], dtype=cache._dtype)
            targ_j = jnp.asarray(targets64[:b_val], dtype=cache._dtype)
            out_j = batched_lm(seeds_j, targ_j)
            return np.asarray(out_j, dtype=np.float64)

        methods.append(("ikpy_jax_vmap_ext_lm", ikpy_jax_vmap_ext,
                        "【非公开 API 的用户自定义扩展】直接调用 ikpy.jax_backend.lm_solve 并在外层 jax.vmap 对 B 个独立目标并行求解（参数与默认 LM 一致）"))
        versions = {
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "jax": jax.__version__, "ikpy": ikpy_version, "jax_enable_x64": bool(jax.config.jax_enable_x64),
        }
        tag = "batch_ikpy"

    arrays = {}
    notes = {}
    for name, fn, note in methods:
        # 预热每个 B（触发编译路径）
        cold_first = None
        for b_val in BATCH_BS:
            t0 = time.perf_counter()
            fn(b_val)
            if cold_first is None:
                cold_first = time.perf_counter() - t0
        init_times[name] = {"first_batch_call_s": cold_first}
        times = np.zeros((len(BATCH_BS), N_REPS))
        qs = np.full((len(BATCH_BS), 64, 6), np.nan)
        for bi, b_val in enumerate(BATCH_BS):
            for rep in range(N_REPS):
                t0 = time.perf_counter()
                out = fn(b_val)
                times[bi, rep] = time.perf_counter() - t0
                if rep == 0:
                    qs[bi, :b_val] = out
            print(f"[{tag}] {name} B={b_val} mean={np.mean(times[bi])*1e3:.2f}ms", flush=True)
        arrays[f"batch__{name}__times_s"] = times
        arrays[f"batch__{name}__qs"] = qs
        notes[name] = note

    np.savez_compressed(f"{args.out_dir}/raw_{tag}.npz", **arrays)
    import json
    meta = {
        "label": tag, "methods": [m[0] for m in methods], "notes": notes,
        "init_times_s": init_times, "versions": versions,
        "env_threads": {k: __import__("os").environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    with open(f"{args.out_dir}/raw_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
