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
            "label": label, "methods": [], "init_times_s": {}, "notes": {},
            "env_threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "JAX_PLATFORMS", "JAX_ENABLE_X64")},
        }

    def register_method(self, name: str, note: str = ""):
        if name not in self.meta["methods"]:
            self.meta["methods"].append(name)
        if note:
            self.meta["notes"][name] = note

    def add(self, key: str, value):
        self.arrays[key] = np.asarray(value)

    def save(self, out_dir, tag: str):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"raw_{tag}.npz", **self.arrays)
        (out_dir / f"raw_{tag}.json").write_text(json.dumps(self.meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{self.label}] saved raw_{tag}.npz ({len(self.arrays)} arrays)", flush=True)


def get_suite(data: dict, name: str) -> dict:
    prefix = f"suite__{name}__"
    return {k[len(prefix):]: v for k, v in data.items() if k.startswith(prefix)}


def measure_point_method(collector, method, suites_data, call_one, prep_one, warmup_n=3,
                         run_default_zero_seed=False, default_zero_suite="cold_home", default_zero_n=150, note=""):
    """call_one(prep, i, mode) -> (q6_or_None, warn_flag)；mode='normal' 用给定 seed，'default_zero' 走库默认种子。"""
    collector.register_method(method, note=note)
    for sname in POINT_SUITES:
        s_arr = get_suite(suites_data, sname)
        n = len(s_arr["seed"])
        q_out = np.full((n, 6), np.nan)
        t_out = np.zeros(n)
        w_out = np.zeros(n, dtype=np.uint8)
        ret_out = np.zeros(n, dtype=bool)

        for wi in range(min(warmup_n, n)):
            p = prep_one(s_arr, wi, "normal")
            t_c0 = time.perf_counter()
            try:
                call_one(p, wi, "normal")
            except Exception:
                pass
            if wi == 0 and sname == POINT_SUITES[0]:
                entry = collector.meta["init_times_s"].setdefault(method, {})
                entry["first_ik_call_s_incl_compile"] = time.perf_counter() - t_c0

        for i in range(n):
            p = prep_one(s_arr, i, "normal")
            t0 = time.perf_counter()
            try:
                q, wflag = call_one(p, i, "normal")[:2]
            except Exception:
                q, wflag = None, 0
            t_out[i] = time.perf_counter() - t0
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
        print(f"[{collector.label}] {method} @ {sname}: ret={int(ret_out.sum())}/{n} t_p50={np.median(t_out)*1e3:.3f}ms max={t_out.max()*1e3:.1f}ms", flush=True)

    if run_default_zero_seed:
        s_full = get_suite(suites_data, default_zero_suite)
        n = min(default_zero_n, len(s_full["seed"]))
        s_arr = {k: (v[:n] if isinstance(v, np.ndarray) and v.shape[0] == len(s_full["seed"]) else v) for k, v in s_full.items()}
        q_out = np.full((n, 6), np.nan)
        t_out = np.zeros(n)
        w_out = np.zeros(n, dtype=np.uint8)
        ret_out = np.zeros(n, dtype=bool)
        for wi in range(2):
            try:
                call_one(prep_one(s_arr, wi, "default_zero"), wi, "default_zero")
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
        print(f"[{collector.label}] {method} @ default_zero: ret={int(ret_out.sum())}/{n} p50={np.median(t_out)*1e3:.3f}ms", flush=True)


def measure_trajectories(collector, method, data, step_fn, note=""):
    """step_fn(traj_idx, step_idx, T_target_flange, tcp_mm_rpy, last_q, is_first) -> (q6_or_None, warn_flag)。

    闭环自馈 last_q；失败/守护返回 None 时保持上一条位置指令（模拟安全伺服）。
    """
    collector.register_method(method, note=note)
    targets = data["traj_targets_flange"]
    tcps = data["traj_tcp_mm_rpy"]
    qstart = data["traj_q_start"]
    n_traj, n_steps = targets.shape[:2]
    q_cmd = np.zeros((n_traj, n_steps, 6))
    failed = np.zeros((n_traj, n_steps), dtype=bool)
    warned = np.zeros((n_traj, n_steps), dtype=bool)
    times = np.zeros((n_traj, n_steps))

    t_w0 = time.perf_counter()
    try:
        step_fn(0, 0, targets[0, 0], tcps[0], qstart[0], True)
    except Exception:
        pass
    entry = collector.meta["init_times_s"].setdefault(method, {})
    entry["traj_first_step_s_incl_compile"] = time.perf_counter() - t_w0

    for ti in range(n_traj):
        last_q = qstart[ti].copy()
        for k in range(n_steps):
            t0 = time.perf_counter()
            try:
                q, wflag = step_fn(ti, k, targets[ti, k], tcps[ti], last_q, k == 0)
            except Exception:
                q, wflag = None, True
            times[ti, k] = time.perf_counter() - t0
            ok = False
            if q is not None:
                arr = np.asarray(q, dtype=np.float64).reshape(-1)
                if arr.size == 6 and np.all(np.isfinite(arr)):
                    ok = True
            warned[ti, k] = bool(wflag)
            if not ok:
                failed[ti, k] = True
                q_cmd[ti, k] = last_q
            else:
                q_cmd[ti, k] = arr
                last_q = arr
    collector.add(f"traj__{method}__q_cmd", q_cmd)
    collector.add(f"traj__{method}__failed", failed)
    collector.add(f"traj__{method}__warned", warned)
    collector.add(f"traj__{method}__t", times)
    print(f"[{collector.label}] traj {method}: fail={int(failed.sum())}/{n_traj*n_steps} warn={int(warned.sum())} p50={np.median(times)*1e3:.3f}ms", flush=True)


class WarningCatcher:
    """捕获指定警告（如 IKConvergenceWarning）而不中断，同时静默其他警告。"""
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
        self.count = sum(1 for w in self.records if self.warning_cls is not None and issubclass(w.category, self.warning_cls))
        self._cm.__exit__(*args)
        return False
