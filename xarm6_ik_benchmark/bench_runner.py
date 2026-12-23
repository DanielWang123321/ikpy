"""各求解器子进程共享的计时与结果收集工具（仅依赖 numpy + 标准库）。"""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np

POINT_SUITES = ("near_0p15", "medium_0p6", "cold_home", "near_limits", "out_of_reach", "singular_near")


class ResultCollector:
    def __init__(self, label: str):
        self.label = label
        self.arrays: dict[str, np.ndarray] = {}
        self.meta: dict = {
            "label": label,
            "methods": [],
            "init_times_s": {},
            "notes": {},
            "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JAX_PLATFORMS", "JAX_ENABLE_X64")},
        }

    def register_method(self, name: str, init_info: dict | None = None, note: str = ""):
        if name not in self.meta["methods"]:
            self.meta["methods"].append(name)
        if init_info:
            self.meta["init_times_s"][name] = init_info
        if note:
            self.meta["notes"][name] = note

    def add(self, key: str, value):
        self.arrays[key] = np.asarray(value)

    def save(self, out_dir: str | Path, tag: str):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        npz_path = out_dir / f"raw_{tag}.npz"
        meta_path = out_dir / f"raw_{tag}.json"
        np.savez_compressed(npz_path, **self.arrays)
        meta_path.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{self.label}] saved {npz_path} ({len(self.arrays)} arrays)", flush=True)


def get_suite(data: dict[str, np.ndarray], name: str) -> dict[str, np.ndarray]:
    prefix = f"suite__{name}__"
    return {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}


def measure_point_method(
    collector: ResultCollector,
    method: str,
    suites_data: dict[str, np.ndarray],
    call_one,
    prep_one,
    warmup_n: int = 3,
    suites: tuple[str, ...] = POINT_SUITES,
    run_default_zero_seed: bool = False,
    default_zero_suite: str = "cold_home",
    default_zero_n: int = 200,
    note: str = "",
):
    """对单目标方法测稳态逐次耗时。

    prep_one(s_arr, i) 在计时器外准备原生输入；call_one(prepared, i, mode) 在计时器内执行，
    返回 (q_arm_or_None, warn_bool, extra_ok_bool)。q_arm 为 None 表示显式失败/拒绝。
    mode='normal' 使用给定 seed；mode='default_zero' 由方法实现忽略 seed 走库默认种子。
    """
    collector.register_method(method, note=note)
    first_call_s = None
    for sname in suites:
        s_arr = get_suite(suites_data, sname)
        n = len(s_arr["seed"])
        q_out = np.full((n, 6), np.nan, dtype=np.float64)
        t_out = np.zeros(n, dtype=np.float64)
        w_out = np.zeros(n, dtype=np.uint8)
        ret_out = np.zeros(n, dtype=bool)

        # 预热（覆盖同 shape 编译路径，不计入统计）；第一次预热调用单独记为冷启动首次 IK 耗时
        for wi in range(min(warmup_n, n)):
            p = prep_one(s_arr, wi, "normal")
            t_c0 = time.perf_counter()
            try:
                call_one(p, wi, "normal")
            except Exception:
                pass
            if wi == 0 and sname == suites[0]:
                entry = collector.meta["init_times_s"].setdefault(method, {})
                if isinstance(entry, dict):
                    entry["first_ik_call_s_incl_compile"] = time.perf_counter() - t_c0

        for i in range(n):
            p = prep_one(s_arr, i, "normal")
            t0 = time.perf_counter()
            try:
                q, wflag = call_one(p, i, "normal")[:2]
            except Exception:
                q, wflag = None, 0
            dt = time.perf_counter() - t0
            if first_call_s is None:
                first_call_s = dt
            t_out[i] = dt
            w_out[i] = int(bool(wflag))
            if q is not None:
                arr = np.asarray(q, dtype=np.float64).reshape(-1)
                if arr.size == 6 and np.all(np.isfinite(arr)):
                    q_out[i] = arr
                    ret_out[i] = True
        collector.add(f"pt__{method}__{sname}__q", q_out)
        collector.add(f"pt__{method}__{sname}__t", t_out)
        collector.add(f"pt__{method}__{sname}__warn", w_out)
        collector.add(f"pt__{method}__{sname}__ret", ret_out)
        print(
            f"[{collector.label}] {method} @ {sname}: ret={int(ret_out.sum())}/{n} "
            f"t_p50={np.median(t_out)*1e3:.3f}ms t_max={t_out.max()*1e3:.1f}ms",
            flush=True,
        )

    # 记录真正“冷启动首次 IK 调用”（含 JIT/内核编译）的耗时，供单独报告
    # 上面若 first_call_s 已是预热后值，则由调用方在首次执行前单独测量并传入 meta

    if run_default_zero_seed:
        s_arr_full = get_suite(suites_data, default_zero_suite)
        n = min(default_zero_n, len(s_arr_full["seed"]))
        s_arr = {k: (v[:n] if isinstance(v, np.ndarray) and v.shape[0] == len(s_arr_full["seed"]) else v) for k, v in s_arr_full.items()}
        q_out = np.full((n, 6), np.nan, dtype=np.float64)
        t_out = np.zeros(n, dtype=np.float64)
        w_out = np.zeros(n, dtype=np.uint8)
        ret_out = np.zeros(n, dtype=bool)
        # 预热两次默认零种子模式
        for wi in range(2):
            p = prep_one(s_arr, wi, "default_zero")
            try:
                call_one(p, wi, "default_zero")
            except Exception:
                pass
        for i in range(n):
            p = prep_one(s_arr, i, "default_zero")
            t0 = time.perf_counter()
            try:
                q, wflag = call_one(p, i, "default_zero")[:2]
            except Exception:
                q, wflag = None, 0
            t_out[i] = time.perf_counter() - t0
            w_out[i] = int(bool(wflag))
            if q is not None:
                arr = np.asarray(q, dtype=np.float64).reshape(-1)
                if arr.size == 6 and np.all(np.isfinite(arr)):
                    q_out[i] = arr
                    ret_out[i] = True
        collector.add(f"defpt__{method}__q", q_out)
        collector.add(f"defpt__{method}__t", t_out)
        collector.add(f"defpt__{method}__warn", w_out)
        collector.add(f"defpt__{method}__ret", ret_out)
        print(
            f"[{collector.label}] {method} @ default_zero({default_zero_suite}): ret={int(ret_out.sum())}/{n} "
            f"t_p50={np.median(t_out)*1e3:.3f}ms",
            flush=True,
        )


def measure_trajectories(
    collector: ResultCollector,
    method: str,
    data: dict[str, np.ndarray],
    step_fn,
    hold_on_fail: bool = True,
    note: str = "",
):
    """按仓库 trajectory/ik.py 的闭环自馈逻辑跑 MoveL 轨迹。

    step_fn(traj_idx, step_idx, T_target_flange, tcp_mm_rpy, last_q, is_first) -> (q_or_None, warn_flag)
    若返回 None 且 hold_on_fail=True，则机械臂保持上一条指令 last_q，并记录 traj_failed=True；
    hold_on_fail=False 时把求解器返回（或 last_q）原样继续自馈。
    """
    collector.register_method(method, note=note)
    t_targets = data["traj_targets_flange"]
    t_tcp = data["traj_tcp_mm_rpy"]
    t_qstart = data["traj_q_start"]
    n_traj, n_steps = t_targets.shape[:2]
    q_cmd = np.zeros((n_traj, n_steps, 6), dtype=np.float64)
    q_ret = np.full((n_traj, n_steps, 6), np.nan, dtype=np.float64)
    failed = np.zeros((n_traj, n_steps), dtype=bool)
    warned = np.zeros((n_traj, n_steps), dtype=bool)
    times = np.zeros((n_traj, n_steps), dtype=np.float64)

    # 预热一次首步（触发编译路径），并记录冷启动首次调用耗时
    t_w0 = time.perf_counter()
    try:
        step_fn(0, 0, t_targets[0, 0], t_tcp[0], t_qstart[0], True)
    except Exception:
        pass
    entry = collector.meta["init_times_s"].setdefault(method, {})
    if isinstance(entry, dict):
        entry["traj_first_step_s_incl_compile"] = time.perf_counter() - t_w0

    for ti in range(n_traj):
        last_q = t_qstart[ti].copy()
        for k in range(n_steps):
            t0 = time.perf_counter()
            try:
                q, wflag = step_fn(ti, k, t_targets[ti, k], t_tcp[ti], last_q, k == 0)
            except Exception:
                q, wflag = None, True
            times[ti, k] = time.perf_counter() - t0
            ok = False
            if q is not None:
                arr = np.asarray(q, dtype=np.float64).reshape(-1)
                if arr.size == 6 and np.all(np.isfinite(arr)):
                    q_ret[ti, k] = arr
                    ok = True
            warned[ti, k] = bool(wflag)
            if not ok:
                failed[ti, k] = True
                q_cmd[ti, k] = last_q  # 保持上一条有效位置指令（安全保持策略）
            else:
                q_cmd[ti, k] = arr
                last_q = arr
    collector.add(f"traj__{method}__q_cmd", q_cmd)
    collector.add(f"traj__{method}__q_ret", q_ret)
    collector.add(f"traj__{method}__failed", failed)
    collector.add(f"traj__{method}__warned", warned)
    collector.add(f"traj__{method}__t", times)
    print(
        f"[{collector.label}] traj {method}: fail_steps={int(failed.sum())}/({n_traj}*{n_steps}) "
        f"warn_steps={int(warned.sum())} t_p50={np.median(times)*1e3:.3f}ms",
        flush=True,
    )


class WarningCatcher:
    """捕获 ikpy 收敛警告而不中断执行，同时静默其他非关键警告。"""

    def __init__(self, warning_cls=None):
        self.warning_cls = warning_cls
        self.count = 0

    def __enter__(self):
        self._cm = warnings.catch_warnings(record=True)
        self.records = self._cm.__enter__()
        warnings.simplefilter("ignore")
        if self.warning_cls is not None:
            warnings.simplefilter("always", self.warning_cls)
        return self

    def __exit__(self, *args):
        for w in self.records:
            if self.warning_cls is not None and issubclass(w.category, self.warning_cls):
                self.count += 1
        self._cm.__exit__(*args)
        return False
