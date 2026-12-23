"""聚合各隔离子进程的原始输出，统一用独立 URDF 参考 FK 评分并导出 JSON/CSV。

运行（在 ikpy venv 中，可同时导入 ufactory 纯链做交叉校验）：
  PYTHONPATH=/tmp/ufactory_genesis:/workspace/xarm6_ik_benchmark python aggregate.py ...
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from common import ReferenceKinematics, matrix_rpy, so3_angle

SUITE_ORDER = ("near_0p15", "medium_0p6", "cold_home", "near_limits", "singular_near", "out_of_reach")

SUITE_LABELS_ZH = {
    "near_0p15": "局部跟踪（±0.15 rad 种子噪声，复刻仓库 sample_ik_case）",
    "medium_0p6": "中偏移种子（±0.6 rad 噪声）",
    "cold_home": "冷启动全限位目标（固定 home 种子）",
    "near_limits": "可达贴关节限位目标",
    "singular_near": "内部奇异点邻域（s_min 极低）",
    "out_of_reach": "严格不可达目标（超三角不等式臂展上限）",
}

# 统一成功判据（均要求关节限位合规，越界容差 1e-6 rad）
REPO_POS_MM = 1.0       # 仓库 validation.py: PASS_POS_MM = 1.0
REPO_RPY_DEG = 0.5      # 仓库 validation.py: PASS_RPY_DEG = 0.5
STRICT_POS_MM = 0.01    # 10 µm
STRICT_ROT_DEG = 0.01   # 0.01° (0.1745 mrad)


def wrap_to_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def percentile(values, q):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.percentile(arr, q))


def mean_or_none(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.mean(arr))


def max_or_none(values):
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    return float(np.max(arr))


def eval_q_against_targets(ref: ReferenceKinematics, q_mat: np.ndarray, targets: np.ndarray, lower, upper):
    """统一外部 FK 评估返回的关节向量（NaN 表示未返回）。"""
    q_mat = np.asarray(q_mat, dtype=np.float64).reshape(-1, 6)
    n = len(q_mat)
    returned = np.isfinite(q_mat).all(axis=1)
    pe_mm = np.full(n, np.nan)
    re_deg = np.full(n, np.nan)
    rpy_max_deg = np.full(n, np.nan)
    lim_viol = np.full(n, np.nan)
    rpy_t_cache = {}

    idx = np.flatnonzero(returned)
    for i in idx:
        fk = ref.fk(q_mat[i])
        t = targets[i]
        pe_mm[i] = float(np.linalg.norm(fk[:3, 3] - t[:3, 3]) * 1000.0)
        re_deg[i] = math.degrees(so3_angle(t[:3, :3], fk[:3, :3]))
        rt = rpy_t_cache.setdefault(i, matrix_rpy(t[:3, :3]))
        ra = matrix_rpy(fk[:3, :3])
        diffs = [abs(math.degrees(float(wrap_to_pi(a - b)))) for a, b in zip(ra, rt)]
        rpy_max_deg[i] = max(diffs)
        q = q_mat[i]
        lv = max(float(np.max(lower - q)), float(np.max(q - upper)), 0.0)
        lim_viol[i] = lv

    lim_ok = returned & (np.nan_to_num(lim_viol, nan=np.inf) <= 1e-6)
    succ_repo = lim_ok & (pe_mm < REPO_POS_MM) & (rpy_max_deg < REPO_RPY_DEG)
    succ_strict = lim_ok & (pe_mm <= STRICT_POS_MM) & (re_deg <= STRICT_ROT_DEG)
    return {
        "returned": returned,
        "lim_ok": lim_ok,
        "pe_mm": pe_mm,
        "re_deg": re_deg,
        "rpy_max_deg": rpy_max_deg,
        "lim_viol": lim_viol,
        "succ_repo": succ_repo,
        "succ_strict": succ_strict,
    }


def pct(mask) -> float:
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return 0.0
    return float(np.mean(m) * 100.0)


def summarize_point_suite(ev, t_arr, warn_arr, seed):
    n = len(seed)
    returned = ev["returned"]
    ret_q_err = ev["pe_mm"]
    t_ms = np.asarray(t_arr, dtype=np.float64) * 1000.0
    return {
        "n": n,
        "returned_pct": pct(returned),
        "succ_repo_pct": pct(ev["succ_repo"]),
        "succ_strict_pct": pct(ev["succ_strict"]),
        "lim_viol_max_rad_among_ret": max_or_none(ev["lim_viol"][returned]),
        "lim_viol_gt_1e4rad_pct": pct((ev["lim_viol"] > 1e-4)[returned]) if np.any(returned) else None,
        "pe_mm_p50_ret": percentile(ret_q_err[returned], 50),
        "pe_mm_p95_ret": percentile(ret_q_err[returned], 95),
        "re_deg_p50_ret": percentile(ev["re_deg"][returned], 50),
        "re_deg_p95_ret": percentile(ev["re_deg"][returned], 95),
        "t_mean_ms": mean_or_none(t_ms),
        "t_p50_ms": percentile(t_ms, 50),
        "t_p95_ms": percentile(t_ms, 95),
        "t_max_ms": max_or_none(t_ms),
        "t_p50_on_succ_repo_ms": percentile(t_ms[ev["succ_repo"]], 50),
        "warn_pct": pct(np.asarray(warn_arr) > 0),
    }


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    keys: list[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            clean = {}
            for k in keys:
                v = r.get(k)
                if isinstance(v, float):
                    clean[k] = round(v, 6) if abs(v) >= 1e-6 or v == 0.0 else f"{v:.4e}"
                elif isinstance(v, (list, tuple)):
                    clean[k] = json.dumps(v, ensure_ascii=False)
                else:
                    clean[k] = v
            writer.writerow(clean)


def count_distinct_branches(q_candidates: np.ndarray, valid_mask: np.ndarray, dedup_tol_rad: float = 0.02) -> int:
    """对达到精度且限位合规的候选按关节 mod 2π 去重，统计物理几何分支数。"""
    qs = q_candidates[valid_mask]
    kept: list[np.ndarray] = []
    for q in qs:
        is_new = True
        for prev in kept:
            d = np.max(np.abs(wrap_to_pi(q - prev)))
            if d < dedup_tol_rad:
                is_new = False
                break
        if is_new:
            kept.append(q)
    return len(kept)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/tmp/ik_bench_work")
    parser.add_argument("--out-dir", default="/workspace/xarm6_ik_benchmark/results")
    args = parser.parse_args()

    work = Path(args.work_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = dict(np.load(work / "cases.npz", allow_pickle=False))
    cases_meta = json.loads((work / "cases_meta.json").read_text(encoding="utf-8"))
    lower, upper = data["lower"], data["upper"]
    urdf = str(data["urdf_path"])
    ref = ReferenceKinematics(urdf, base="link_base", tip="link6")

    # 1. 交叉模型 FK 一致性审计
    fk_audit = {}
    rng = np.random.default_rng(999)
    qs_check = rng.uniform(lower, upper, size=(200, 6))
    t_ref_list = [ref.fk(q) for q in qs_check]

    # ufactory 纯 NumPy 链
    try:
        from ufactory.control import CalibratedKinematicsChain
        uchain = CalibratedKinematicsChain.from_robot("xarm6", urdf_path=urdf)
        dmax = max(float(np.max(np.abs(ref.fk(q) - uchain.forward_matrix(q, include_tcp=False)))) for q in qs_check)
        fk_audit["ref_vs_ufactory_pure_chain_max_matrix_diff"] = dmax
    except Exception as e:
        fk_audit["ref_vs_ufactory_pure_chain_error"] = str(e)

    # ikpy Chain
    try:
        from ikpy.chain import Chain
        c = Chain.from_urdf_file(urdf, base="link_base", tip="link6")
        am = np.asarray(c.active_joints_mask, dtype=bool)
        dmax = 0.0
        for q, tr in zip(qs_check, t_ref_list):
            full = np.zeros(len(c.joints))
            full[am] = q
            dmax = max(dmax, float(np.max(np.abs(c.forward_kinematics(full) - tr))))
        fk_audit["ref_vs_ikpy_chain_max_matrix_diff"] = dmax
    except Exception as e:
        fk_audit["ref_vs_ikpy_chain_error"] = str(e)

    # 加载各 worker 原始结果与元数据
    merged_arrays: dict[str, np.ndarray] = {}
    workers_meta = {}
    method_notes = {}
    init_times = {}
    for meta_file in sorted(work.glob("raw_*.json")):
        m = json.loads(meta_file.read_text(encoding="utf-8"))
        tag = meta_file.stem[4:]
        npz_file = work / f"raw_{tag}.npz"
        if not npz_file.exists():
            continue
        arr = dict(np.load(npz_file, allow_pickle=False))
        overlap = set(arr) & set(merged_arrays)
        if overlap:
            raise RuntimeError(f"不同 raw 文件键冲突: {overlap}")
        merged_arrays.update(arr)
        workers_meta[tag] = {k: v for k, v in m.items() if k not in ("methods",)}
        for meth in m.get("methods", []):
            method_notes[meth] = m.get("notes", {}).get(meth, "")
        for meth, info in m.get("init_times_s", {}).items():
            init_times[meth] = info

    # Genesis 引擎自报 FK 与参考 FK 的一致性也并入审计
    for tag, wm in workers_meta.items():
        if "gs_vs_ref_fk_max_pos_err_m" in wm:
            fk_audit[f"{tag}_gs_vs_ref_fk_max_pos_err_m"] = wm["gs_vs_ref_fk_max_pos_err_m"]
            fk_audit[f"{tag}_gs_vs_ref_fk_max_rot_err_rad"] = wm["gs_vs_ref_fk_max_rot_err_rad"]

    # 2. 点测试集汇总
    point_rows = []
    point_detail = {}
    pt_methods = sorted({k.split("__")[1] for k in merged_arrays if k.startswith("pt__") and k.endswith("__q")})
    for sname in SUITE_ORDER:
        targets = data[f"suite__{sname}__targets_flange"]
        seeds = data[f"suite__{sname}__seed"]
        point_detail[sname] = {}
        for m in pt_methods:
            qkey = f"pt__{m}__{sname}__q"
            if qkey not in merged_arrays:
                continue
            q_mat = merged_arrays[qkey]
            t_arr = merged_arrays.get(f"pt__{m}__{sname}__t", np.zeros(len(q_mat)))
            warn_arr = merged_arrays.get(f"pt__{m}__{sname}__warn", np.zeros(len(q_mat)))
            ev = eval_q_against_targets(ref, q_mat, targets, lower, upper)
            summ = summarize_point_suite(ev, t_arr, warn_arr, seeds)
            # 关节移动幅度（原始坐标差，不 wrap）
            returned = ev["returned"]
            dq_max = np.full(len(q_mat), np.nan)
            dq_l2 = np.full(len(q_mat), np.nan)
            for i in np.flatnonzero(returned):
                d = q_mat[i] - seeds[i]
                dq_max[i] = float(np.max(np.abs(d)))
                dq_l2[i] = float(np.linalg.norm(d))
            summ["dq_from_seed_max_p50_rad"] = percentile(dq_max, 50)
            summ["dq_from_seed_max_p95_rad"] = percentile(dq_max, 95)
            summ["dq_from_seed_gt_1rad_pct"] = pct((dq_max > 1.0)[returned]) if np.any(returned) else None

            # 不可达集专门指标：拒绝率与“静默坏解”率（返回了数值解且无任何告警信号，但外部 FK 不合格）
            if sname == "out_of_reach":
                flagged_by_solver = (~returned) | (np.asarray(warn_arr) > 0)
                bad_external = ~ev["succ_repo"]
                summ["unreach_explicit_reject_or_warn_pct"] = pct(flagged_by_solver)
                summ["unreach_unflagged_bad_solution_pct"] = pct(returned & (~flagged_by_solver) & bad_external)
                summ["unreach_returned_best_approx_pct"] = pct(returned)
            point_detail[sname][m] = summ
            row = {"suite": sname, "suite_label": SUITE_LABELS_ZH[sname], "method": m, **summ}
            point_rows.append(row)

    # 默认零种子对照（cold_home 前 200 个）
    default_zero_rows = []
    t_cold_200 = data["suite__cold_home__targets_flange"][:200]
    seeds_cold_200 = data["suite__cold_home__seed"][:200]
    for m in pt_methods:
        q_def = merged_arrays.get(f"defpt__{m}__q")
        if q_def is None:
            continue
        ev_def = eval_q_against_targets(ref, q_def, t_cold_200, lower, upper)
        # 同方法 home 种子下同样前 200 个对比
        q_home = merged_arrays.get(f"pt__{m}__cold_home__q")
        ev_home = None
        if q_home is not None:
            ev_home = eval_q_against_targets(ref, q_home[:200], t_cold_200, lower, upper)
        default_zero_rows.append({
            "method": m,
            "zero_seed_returned_pct": pct(ev_def["returned"]),
            "zero_seed_succ_repo_pct": pct(ev_def["succ_repo"]),
            "zero_seed_succ_strict_pct": pct(ev_def["succ_strict"]),
            "home_seed_returned_pct": pct(ev_home["returned"]) if ev_home else None,
            "home_seed_succ_repo_pct": pct(ev_home["succ_repo"]) if ev_home else None,
            "home_seed_succ_strict_pct": pct(ev_home["succ_strict"]) if ev_home else None,
        })

    # 奇异邻域按 s_min 桶细分
    s_min_true = data["suite__singular_near__s_min_true"]
    s_min_buckets = [("<0.01", s_min_true < 0.01), ("0.01~0.05", (s_min_true >= 0.01) & (s_min_true < 0.05)), (">=0.05", s_min_true >= 0.05)]
    sing_bucket_rows = []
    for bname, bmask in s_min_buckets:
        if not np.any(bmask):
            continue
        for m in pt_methods:
            q_mat = merged_arrays.get(f"pt__{m}__singular_near__q")
            if q_mat is None:
                continue
            ev = eval_q_against_targets(ref, q_mat[bmask], data["suite__singular_near__targets_flange"][bmask], lower, upper)
            sing_bucket_rows.append({
                "s_min_bucket": bname, "method": m, "n": int(np.sum(bmask)),
                "succ_repo_pct": pct(ev["succ_repo"]), "succ_strict_pct": pct(ev["succ_strict"]),
                "returned_pct": pct(ev["returned"]),
            })

    # 3. 轨迹汇总
    traj_meta_list = cases_meta["trajectories"]
    t_qref = data["traj_q_ref"]
    t_qstart = data["traj_q_start"]
    t_targets = data["traj_targets_flange"]
    traj_methods = sorted({k.split("__")[1] for k in merged_arrays if k.startswith("traj__") and k.endswith("__q_cmd")})
    traj_rows = []
    traj_detail = {}
    for m in traj_methods:
        q_cmd = merged_arrays[f"traj__{m}__q_cmd"]
        failed = merged_arrays[f"traj__{m}__failed"]
        warned = merged_arrays[f"traj__{m}__warned"]
        times = merged_arrays[f"traj__{m}__t"] * 1000.0
        traj_detail[m] = {}
        per_tr_rows = []
        for ti, tinfo in enumerate(traj_meta_list):
            n_steps = tinfo["n_steps"]
            pe_list, re_list = [], []
            for k in range(n_steps):
                fk = ref.fk(q_cmd[ti, k])
                t = t_targets[ti, k]
                pe_list.append(float(np.linalg.norm(fk[:3, 3] - t[:3, 3]) * 1000.0))
                re_list.append(math.degrees(so3_angle(t[:3, :3], fk[:3, :3])))
            pe_arr, re_arr = np.array(pe_list), np.array(re_list)
            dq_seq = np.diff(np.vstack([t_qstart[ti][None, :], q_cmd[ti]]), axis=0)
            max_dq_step = np.max(np.abs(dq_seq), axis=1)
            vel_step = max_dq_step / 0.01  # rad/s
            # 相对参考分支的最大偏离（mod 2π 只看分支翻转）
            dev_ref = np.array([np.max(np.abs(wrap_to_pi(q_cmd[ti, k] - t_qref[ti, k]))) for k in range(n_steps)])
            path_len = float(np.sum(np.linalg.norm(dq_seq, axis=1)))
            ref_path_len = float(np.sum(np.linalg.norm(np.diff(np.vstack([t_qstart[ti][None, :], t_qref[ti]]), axis=0), axis=1)))
            row = {
                "traj": tinfo["name"], "method": m,
                "track_ok_repo_pct": pct((pe_arr < 1.0) & (re_arr < 0.5)),
                "track_ok_0p1mm_pct": pct((pe_arr < 0.1) & (re_arr < 0.05)),
                "solver_fail_pct": pct(failed[ti, :n_steps]),
                "warn_or_approx_steps": int(np.sum(warned[ti, :n_steps])),
                "pe_mm_p50": percentile(pe_arr, 50), "pe_mm_max": max_or_none(pe_arr),
                "re_deg_p95": percentile(re_arr, 95), "re_deg_max": max_or_none(re_arr),
                "overspeed_gt_3p14rad_s_pct": pct(vel_step > 3.14),
                "max_step_jump_rad": max_or_none(max_dq_step),
                "max_step_jump_deg": math.degrees(max_or_none(max_dq_step) or 0.0),
                "peak_vel_rad_s": max_or_none(vel_step),
                "branch_flip_gt_0p5rad": bool(np.max(dev_ref) > 0.5),
                "max_dev_from_qref_rad": max_or_none(dev_ref),
                "joint_path_len_rad": path_len,
                "path_len_over_ref": path_len / max(ref_path_len, 1e-9),
                "tick_t_mean_ms": mean_or_none(times[ti, :n_steps]),
                "tick_t_p95_ms": percentile(times[ti, :n_steps], 95),
                "tick_over_10ms_pct": pct(times[ti, :n_steps] > 10.0),
                "ref_min_s_min": tinfo["min_s_min_flange"],
                "ref_max_step_rad": tinfo["max_ref_step_rad"],
            }
            traj_rows.append(row)
            traj_detail[m][tinfo["name"]] = row
            per_tr_rows.append((pe_arr, re_arr, max_dq_step, dev_ref))
        # 跨轨迹综合均值
        same_m_rows = [r for r in traj_rows if r["method"] == m]
        traj_detail[m]["_overall"] = {
            "track_ok_repo_pct": mean_or_none([r["track_ok_repo_pct"] for r in same_m_rows]),
            "track_ok_0p1mm_pct": mean_or_none([r["track_ok_0p1mm_pct"] for r in same_m_rows]),
            "solver_fail_pct": mean_or_none([r["solver_fail_pct"] for r in same_m_rows]),
            "overspeed_pct": mean_or_none([r["overspeed_gt_3p14rad_s_pct"] for r in same_m_rows]),
            "max_jump_deg": max_or_none([r["max_step_jump_deg"] for r in same_m_rows]),
            "any_branch_flip": any(r["branch_flip_gt_0p5rad"] for r in same_m_rows),
        }

    # 4. 多起点汇总（cold_home 前 200 目标、相同 10 起点）
    ms_rows = []
    ms_methods = sorted({k.split("__")[1] for k in merged_arrays if k.startswith("ms__") and k.endswith("__choice_q")})
    t_ms_targets = data["suite__cold_home__targets_flange"][:200]
    home_seeds = data["suite__cold_home__seed"][:200]
    for m in ms_methods:
        ch_q = merged_arrays[f"ms__{m}__choice_q"]
        ch_t = merged_arrays[f"ms__{m}__choice_t"]
        cand_q = merged_arrays[f"ms__{m}__cand_q"]
        n = len(ch_q)
        ev_ch = eval_q_against_targets(ref, ch_q, t_ms_targets[:n], lower, upper)
        # 候选池 best-of-K 覆盖（用统一的仓库标准与严格标准）
        pool_ok_repo = np.zeros(n, dtype=bool)
        pool_ok_strict = np.zeros(n, dtype=bool)
        for i in range(n):
            ev_pool = eval_q_against_targets(ref, cand_q[i], np.repeat(t_ms_targets[i:i+1], len(cand_q[i]), axis=0), lower, upper)
            pool_ok_repo[i] = bool(np.any(ev_pool["succ_repo"]))
            pool_ok_strict[i] = bool(np.any(ev_pool["succ_strict"]))
        dq_l2 = np.array([np.linalg.norm(ch_q[i] - home_seeds[i]) if ev_ch["returned"][i] else np.nan for i in range(n)])
        dq_max = np.array([np.max(np.abs(ch_q[i] - home_seeds[i])) if ev_ch["returned"][i] else np.nan for i in range(n)])
        ms_rows.append({
            "method": m, "n": n,
            "choice_returned_pct": pct(ev_ch["returned"]),
            "choice_succ_repo_pct": pct(ev_ch["succ_repo"]),
            "choice_succ_strict_pct": pct(ev_ch["succ_strict"]),
            "best_of_k_succ_repo_pct": pct(pool_ok_repo),
            "best_of_k_succ_strict_pct": pct(pool_ok_strict),
            "selection_gap_repo_pp": pct(pool_ok_repo) - pct(ev_ch["succ_repo"]),
            "dq_home_l2_p50_rad": percentile(dq_l2, 50),
            "dq_home_max_p50_rad": percentile(dq_max, 50),
            "choice_t_mean_ms": mean_or_none(np.asarray(ch_t) * 1000.0),
            "choice_t_p50_ms": percentile(np.asarray(ch_t) * 1000.0, 50),
            "choice_t_p95_ms": percentile(np.asarray(ch_t) * 1000.0, 95),
        })

    # 多起点同样前 200 个目标上单起点参照
    single_ref_on_ms200 = {}
    for m in pt_methods:
        q_m = merged_arrays.get(f"pt__{m}__cold_home__q")
        if q_m is not None:
            ev = eval_q_against_targets(ref, q_m[:200], t_ms_targets, lower, upper)
            single_ref_on_ms200[m] = {
                "succ_repo_pct": pct(ev["succ_repo"]), "succ_strict_pct": pct(ev["succ_strict"]),
            }

    # 5. 分支枚举汇总（相同 32 起点）
    br_rows = []
    br_methods = sorted({k.split("__")[1] for k in merged_arrays if k.startswith("br__") and k.endswith("__cand_q")})
    s32_idx = data["branch_target_indices"]
    s32_targets = data["suite__cold_home__targets_flange"][s32_idx]
    for m in br_methods:
        cand_q = merged_arrays[f"br__{m}__cand_q"]
        pool_t = merged_arrays[f"br__{m}__pool_t"]
        nb = cand_q.shape[1]
        cnt_repo, cnt_strict = [], []
        for i in range(len(cand_q)):
            rep_t = np.repeat(s32_targets[i:i+1], nb, axis=0)
            ev = eval_q_against_targets(ref, cand_q[i], rep_t, lower, upper)
            # 有效候选需限位合规
            valid_repo = ev["lim_ok"] & (ev["pe_mm"] < 1.0) & (ev["re_deg"] < 0.05)
            valid_strict = ev["succ_strict"]
            cnt_repo.append(count_distinct_branches(cand_q[i], valid_repo, dedup_tol_rad=0.02))
            cnt_strict.append(count_distinct_branches(cand_q[i], valid_strict, dedup_tol_rad=0.02))
        pool_t_s = np.asarray(pool_t, dtype=np.float64)
        mean_t = float(np.mean(pool_t_s))
        br_rows.append({
            "method": m, "starts_per_target": nb, "targets": len(cand_q),
            "distinct_branches_repo_tol_mean": mean_or_none(cnt_repo),
            "distinct_branches_repo_tol_median": percentile(cnt_repo, 50),
            "distinct_branches_repo_tol_max": max_or_none(cnt_repo),
            "distinct_branches_strict_mean": mean_or_none(cnt_strict),
            "found_ge_2_branches_repo_pct": pct(np.array(cnt_repo) >= 2),
            "pool_t_mean_ms": mean_t * 1000.0,
            "pool_t_p50_ms": percentile(pool_t_s * 1000.0, 50),
            "branches_per_second": (mean_or_none(cnt_repo) / mean_t) if mean_t > 0 else None,
        })

    # 6. 批量吞吐汇总
    batch_rows = []
    batch_methods = sorted({k.split("__")[1] for k in merged_arrays if k.startswith("batch__") and k.endswith("__times_s")})
    batch_t_full = data["suite__cold_home__targets_flange"][:64]
    for m in batch_methods:
        t_mat = merged_arrays[f"batch__{m}__times_s"]  # (n_B, n_reps)
        qs_mat = merged_arrays.get(f"batch__{m}__qs")
        for bi in range(t_mat.shape[0]):
            if qs_mat is not None:
                b_val = int(np.sum(np.isfinite(qs_mat[bi, :, 0])))
            else:
                b_val = int(round(1 + bi * 15))
            mean_s = float(np.mean(t_mat[bi]))
            t_row = {
                "method": m, "B": b_val,
                "batch_mean_ms": mean_s * 1000.0,
                "batch_p50_ms": percentile(t_mat[bi] * 1000.0, 50),
                "amortized_per_target_ms": mean_s * 1000.0 / max(b_val, 1),
                "throughput_targets_per_s": b_val / max(mean_s, 1e-12),
            }
            if qs_mat is not None and b_val > 0:
                ev = eval_q_against_targets(ref, qs_mat[bi, :b_val], batch_t_full[:b_val], lower, upper)
                t_row["succ_repo_pct"] = pct(ev["succ_repo"])
                t_row["succ_strict_pct"] = pct(ev["succ_strict"])
            batch_rows.append(t_row)

    # 组装汇总并导出
    summary = {
        "environment": {
            "machine_note": "CPU-only 容器（无 GPU）：2 vCPU Intel Xeon Platinum 8260 @ 2.40GHz，内存约 3.9 GiB，Linux x86_64",
            "thread_env": "OMP_NUM_THREADS=1 (uf 纯链及 ikpy 待核对各 worker), OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1, CUDA_VISIBLE_DEVICES=''",
            "urdf_path": urdf,
            "cases_meta": cases_meta,
        },
        "fk_audit": fk_audit,
        "workers_meta": workers_meta,
        "method_notes": method_notes,
        "init_times": init_times,
        "point_summary": point_detail,
        "default_zero_seed": default_zero_rows,
        "singular_buckets": sing_bucket_rows,
        "trajectory_summary": traj_detail,
        "multistart_summary": ms_rows,
        "multistart_single_ref_200": single_ref_on_ms200,
        "branch_summary": br_rows,
        "batch_summary": batch_rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    write_csv(out / "point_summary.csv", point_rows)
    write_csv(out / "default_zero_seed.csv", default_zero_rows)
    write_csv(out / "singular_buckets.csv", sing_bucket_rows)
    write_csv(out / "trajectory_summary.csv", traj_rows)
    write_csv(out / "multistart_summary.csv", ms_rows)
    write_csv(out / "branch_summary.csv", br_rows)
    write_csv(out / "batch_summary.csv", batch_rows)

    # 绘图所需曲线数据（每条轨迹各方法的逐步位置误差 mm、单步关节增量 rad、参考 s_min 曲线）
    plot_payload = {}
    smin_arr = np.array([[ref.sigma_min(q) for q in t_qref[ti]] for ti in range(len(t_qref))])
    plot_payload["smin"] = smin_arr
    for m in traj_methods:
        q_cmd = merged_arrays[f"traj__{m}__q_cmd"]
        n_tr, n_steps = q_cmd.shape[:2]
        pe_c = np.zeros((n_tr, n_steps))
        dq_c = np.zeros((n_tr, n_steps))
        for ti in range(n_tr):
            q_prev = t_qstart[ti]
            for k in range(n_steps):
                fk = ref.fk(q_cmd[ti, k])
                pe_c[ti, k] = float(np.linalg.norm(fk[:3, 3] - t_targets[ti, k, :3, 3]) * 1000.0)
                dq_c[ti, k] = float(np.max(np.abs(q_cmd[ti, k] - q_prev)))
                q_prev = q_cmd[ti, k]
        plot_payload[f"pe__{m}"] = pe_c
        plot_payload[f"dq__{m}"] = dq_c
    np.savez_compressed(out / "plot_series.npz", **plot_payload)

    print(f"Aggregation complete. Outputs written to {out}")
    print("FK audit:", json.dumps(fk_audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
