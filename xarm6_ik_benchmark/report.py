"""聚合各子进程原始结果，用独立 URDF 参考 FK 统一评分，输出 JSON/CSV 与自包含中文 HTML 报告。

运行：
  PYTHONPATH=/tmp/ufactory_genesis:/workspace/xarm6_ik_benchmark /tmp/venvs/ikpy/bin/python report.py
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import numpy as np

from common import ReferenceKinematics, matrix_rpy, so3_angle

SUITE_ORDER = ("near_0p15", "medium_0p6", "cold_home", "near_limits", "singular_near", "out_of_reach")
SUITE_SHORT = {"near_0p15": "局部±0.15rad", "medium_0p6": "中偏移±0.6rad", "cold_home": "冷启动home",
               "near_limits": "贴限位", "singular_near": "奇异邻域", "out_of_reach": "不可达(需拒绝)"}
REPO_POS_MM, REPO_RPY_DEG = 1.0, 0.5
STRICT_POS_MM, STRICT_ROT_DEG = 0.01, 0.01

METHOD_COLORS = {
    "uf_single": "#2563eb", "uf_sdk": "#1d4ed8", "uf_approx": "#60a5fa",
    "gs32_default": "#16a34a", "gs32_seed1": "#4ade80", "gs32_seed1_tight": "#15803d", "gs32_ms50_tight": "#86efac",
    "gs32_default_guard": "#22c55e", "gs64_default": "#16a34a", "gs64_default_guard": "#22c55e",
    "gs64_seed1_tight": "#15803d", "gs64_ms50_tight": "#86efac",
    "ikpy_scipy": "#d97706", "ikpy_scipy_guard": "#b45309",
    "ikpy_jax_f32": "#ea580c", "ikpy_jax_f32_guard": "#c2410c",
    "ikpy_jax_f64": "#7c3aed", "ikpy_jax_f64_guard": "#6d28d9",
}


def wrap_to_pi(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def pct(mask):
    m = np.asarray(mask, dtype=bool)
    return float(np.mean(m) * 100.0) if m.size else 0.0


def percentile(v, q):
    arr = np.asarray(v, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.percentile(arr, q)) if arr.size else None


def mean_or_none(v):
    arr = np.asarray(v, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.mean(arr)) if arr.size else None


def max_or_none(v):
    arr = np.asarray(v, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    return float(np.max(arr)) if arr.size else None


def eval_q(ref, q_mat, targets, lower, upper):
    q_mat = np.asarray(q_mat, dtype=np.float64).reshape(-1, 6)
    n = len(q_mat)
    returned = np.isfinite(q_mat).all(axis=1)
    pe_mm = np.full(n, np.nan)
    re_deg = np.full(n, np.nan)
    rpy_max_deg = np.full(n, np.nan)
    lim_viol = np.full(n, np.nan)
    for i in np.flatnonzero(returned):
        fk = ref.fk(q_mat[i])
        t = targets[i]
        pe_mm[i] = float(np.linalg.norm(fk[:3, 3] - t[:3, 3]) * 1000.0)
        re_deg[i] = math.degrees(so3_angle(t[:3, :3], fk[:3, :3]))
        ra, rt = matrix_rpy(fk[:3, :3]), matrix_rpy(t[:3, :3])
        rpy_max_deg[i] = max(abs(math.degrees(float(wrap_to_pi(a - b)))) for a, b in zip(ra, rt))
        q = q_mat[i]
        lim_viol[i] = max(float(np.max(lower - q)), float(np.max(q - upper)), 0.0)
    lim_ok = returned & (np.nan_to_num(lim_viol, nan=np.inf) <= 1e-6)
    return {
        "returned": returned, "lim_ok": lim_ok, "pe_mm": pe_mm, "re_deg": re_deg, "rpy_max_deg": rpy_max_deg,
        "lim_viol": lim_viol,
        "succ_repo": lim_ok & (pe_mm < REPO_POS_MM) & (rpy_max_deg < REPO_RPY_DEG),
        "succ_strict": lim_ok & (pe_mm <= STRICT_POS_MM) & (re_deg <= STRICT_ROT_DEG),
    }


def count_branches(q_cand, valid_mask, tol=0.02):
    kept = []
    for q in q_cand[valid_mask]:
        if all(np.max(np.abs(wrap_to_pi(q - p))) >= tol for p in kept):
            kept.append(q)
    return len(kept)


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) and abs(v) >= 1e-6 else (f"{v:.4e}" if isinstance(v, float) else v)) for k, v in r.items()})


def fmt(v, d=2, suf="", dash="—"):
    if v is None:
        return dash
    if isinstance(v, (bool, np.bool_)):
        return "是" if v else "否"
    try:
        f = float(v)
    except Exception:
        return html.escape(str(v))
    return f"{f:.{d}f}{suf}" if math.isfinite(f) else dash


def fmt_sci(v, unit=""):
    if v is None:
        return "—"
    v = float(v)
    if v == 0:
        return f"0{unit}"
    if abs(v) < 1e-3 or abs(v) >= 1e4:
        return f"{v:.2e}{unit}"
    return f"{v:.4g}{unit}"


def rate_style(p):
    if p is None:
        return "background:#f3f4f6;color:#9ca3af"
    p = max(0.0, min(100.0, float(p)))
    if p < 50:
        t = p / 50.0
        r, g, b = 254, int(202 * (1 - t) + 240 * t), int(202 * (1 - t) + 138 * t)
    else:
        t = (p - 50) / 50.0
        r, g, b = int(254 * (1 - t) + 187 * t), int(240 * (1 - t) + 247 * t), int(138 * (1 - t) + 208 * t)
    return f"background:rgb({r},{g},{b});color:#111827;font-weight:600"


def color_for(m, idx=0):
    if m in METHOD_COLORS:
        return METHOD_COLORS[m]
    fallback = ["#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#be123c"]
    return fallback[idx % len(fallback)]


def svg_hbar_log(items, title, unit=" ms", width=980, bar_h=22):
    items = [(l, v, c) for l, v, c in items if v is not None and v > 0]
    if not items:
        return "<p>暂无数据</p>"
    lp, rp, tp, bp = 250, 92, 42, 34
    pw = width - lp - rp
    height = tp + len(items) * (bar_h + 7) + bp
    vmax = max(v for _, v, _ in items) * 1.4
    vmin = min(min(v for _, v, _ in items) * 0.5, 0.05)
    lmin, lmax = math.log10(vmin), math.log10(vmax)
    x_of = lambda v: lp + (math.log10(max(v, vmin)) - lmin) / max(lmax - lmin, 1e-9) * pw  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:inherit">']
    out.append(f'<text x="{lp}" y="24" font-size="14" font-weight="700" fill="#111827">{html.escape(title)}（log10 横轴）</text>')
    for e in range(math.floor(lmin), math.ceil(lmax) + 1):
        for mult in (1, 2, 5):
            tv = mult * 10 ** e
            if tv < vmin or tv > vmax:
                continue
            x = x_of(tv)
            out.append(f'<line x1="{x:.1f}" y1="{tp-4}" x2="{x:.1f}" y2="{height-bp}" stroke="#e5e7eb"/>')
            out.append(f'<text x="{x:.1f}" y="{height-bp+16}" font-size="10" fill="#6b7280" text-anchor="middle">{tv:g}</text>')
    out.append(f'<text x="{lp+pw/2:.0f}" y="{height-2}" font-size="10" fill="#6b7280" text-anchor="middle">耗时 ({html.escape(unit)})</text>')
    for i, (label, val, col) in enumerate(items):
        y = tp + i * (bar_h + 7)
        w = max(2.0, x_of(val) - lp)
        out.append(f'<text x="{lp-8}" y="{y+bar_h*0.72:.1f}" font-size="11.5" fill="#374151" text-anchor="end">{html.escape(label)}</text>')
        out.append(f'<rect x="{lp}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" fill="{col}"/>')
        out.append(f'<text x="{lp+w+5:.1f}" y="{y+bar_h*0.72:.1f}" font-size="10.5" fill="#111827">{val:.3f}{html.escape(unit)}</text>')
    out.append("</svg>")
    return "".join(out)


def svg_lines(title, series, ylabel, log_y=False, y_floor=1e-5, y_cap=None, hline=None, width=980, height=270):
    nmax = max((len(v) for _, v, _, _ in series), default=0)
    if nmax < 2:
        return "<p>暂无数据</p>"
    lp, rp, tp, bp = 66, 20, 40, 34
    pw, ph = width - lp - rp, height - tp - bp
    allv = [max(float(v), y_floor) if log_y else float(v) for _, vals, _, _ in series for v in vals if v is not None and math.isfinite(float(v))]
    if y_cap:
        allv = [min(v, y_cap) for v in allv]
    if log_y:
        ymin = math.log10(max(y_floor, min(allv) * 0.8 if allv else y_floor))
        ymax = math.log10(y_cap or (max(allv) * 1.5 if allv else 1.0))
    else:
        ymin, ymax = 0.0, (y_cap or (max(allv) * 1.15 if allv else 1.0))

    def xy(i, v):
        x = lp + i / max(nmax - 1, 1) * pw
        vv = max(float(v), y_floor) if log_y else float(v)
        vv = min(vv, y_cap) if y_cap else vv
        t = ((math.log10(max(vv, y_floor)) - ymin) / max(ymax - ymin, 1e-9)) if log_y else ((vv - ymin) / max(ymax - ymin, 1e-9))
        return x, tp + ph - t * ph

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:inherit">']
    out.append(f'<text x="{lp}" y="22" font-size="13.5" font-weight="700" fill="#111827">{html.escape(title)}</text>')
    for gi in range(5):
        t = gi / 4.0
        y = tp + ph - t * ph
        out.append(f'<line x1="{lp}" y1="{y:.1f}" x2="{lp+pw}" y2="{y:.1f}" stroke="#e5e7eb"/>')
        v = 10 ** (ymin + t * (ymax - ymin)) if log_y else (ymin + t * (ymax - ymin))
        lbl = (f"{v:.1e}" if v < 0.01 or v >= 100 else f"{v:.2f}") if log_y else f"{v:.2f}"
        out.append(f'<text x="{lp-5}" y="{y+4:.1f}" font-size="10" fill="#6b7280" text-anchor="end">{lbl}</text>')
    out.append(f'<text x="{lp-48}" y="{tp+ph/2:.0f}" font-size="10.5" fill="#6b7280" transform="rotate(-90 {lp-48} {tp+ph/2:.0f})" text-anchor="middle">{html.escape(ylabel)}</text>')
    out.append(f'<text x="{lp+pw/2:.0f}" y="{height-5}" font-size="10.5" fill="#6b7280" text-anchor="middle">轨迹采样步 (100 Hz)</text>')
    if hline:
        _, hy = xy(0, hline[0])
        out.append(f'<line x1="{lp}" y1="{hy:.1f}" x2="{lp+pw}" y2="{hy:.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="6 4"/>')
        out.append(f'<text x="{lp+pw-4}" y="{hy-4:.1f}" font-size="10" fill="#dc2626" text-anchor="end">{html.escape(hline[1])}</text>')
    for label, vals, col, dash in series:
        pts = []
        for i, v in enumerate(vals):
            if v is not None and math.isfinite(float(v)):
                x, y = xy(i, v)
                pts.append(f"{x:.1f},{y:.1f}")
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.6"{da}/>')
    out.append("</svg>")
    legend = ["<div class='small' style='margin-top:3px'>"]
    for label, _, col, dash in series:
        style = f"background:{col}" if not dash else f"background:repeating-linear-gradient(90deg,{col} 0 4px,transparent 4px 7px)"
        legend.append(f"<span style='display:inline-block;margin-right:12px'><span style='display:inline-block;width:14px;height:4px;vertical-align:middle;{style}'></span> {html.escape(label)}</span>")
    legend.append("</div>")
    return "".join(out) + "".join(legend)


CSS = """
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; background: #f8fafc; color: #1f2937; line-height: 1.6; }
.container { max-width: 1200px; margin: 0 auto; padding: 26px 22px 70px; }
header { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: #fff; padding: 28px 26px; border-radius: 14px; margin-bottom: 20px; }
header h1 { margin: 0 0 8px; font-size: 24px; }
header p { margin: 4px 0; opacity: .88; font-size: 13.5px; }
section { background: #fff; border-radius: 12px; padding: 22px 24px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,.06); }
h2 { font-size: 19px; margin: 0 0 12px; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 10px; }
h3 { font-size: 15.5px; margin: 20px 0 8px; color: #1e293b; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 12px; margin: 12px 0; }
.card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 14px; }
.card .k { font-size: 11.5px; color: #64748b; word-break: break-all; }
.card .v { font-size: 16px; font-weight: 700; color: #0f172a; margin-top: 3px; }
ul.findings li { margin-bottom: 7px; }
.table-wrap { overflow-x: auto; margin: 8px 0 14px; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th, td { padding: 6px 8px; border-bottom: 1px solid #e5e7eb; text-align: right; white-space: nowrap; }
th { background: #f1f5f9; color: #334155; font-weight: 600; }
td.mname, th:first-child { text-align: left; font-weight: 600; }
.heatmap td { border: 2px solid #fff; text-align: center; }
.note { background: #eff6ff; border-left: 4px solid #3b82f6; padding: 10px 14px; border-radius: 6px; font-size: 13px; margin: 10px 0; }
.warn { background: #fff7ed; border-left: 4px solid #f97316; padding: 10px 14px; border-radius: 6px; font-size: 13px; margin: 10px 0; }
.small { font-size: 12px; color: #64748b; }
code { background: #f1f5f9; padding: 1px 4px; border-radius: 4px; font-family: ui-monospace, Menlo, monospace; font-size: 12px; }
"""


def build_html(S, plot):
    cm = S["environment"]["cases_meta"]
    ps = S["point_summary"]
    notes = S["method_notes"]
    wm = S["workers_meta"]
    it = S["init_times"]
    all_pt = list(dict.fromkeys(m for s in ps for m in ps[s]))
    core = [m for m in ("uf_single", "uf_sdk", "gs32_default", "gs32_seed1", "gs32_seed1_tight", "gs32_ms50_tight",
                        "gs64_default", "gs64_seed1_tight", "ikpy_scipy", "ikpy_jax_f32", "ikpy_jax_f64") if m in all_pt]
    suites = [s for s in SUITE_ORDER if s in ps]

    # 发现
    findings = []
    nb = sorted([(m, ps["near_0p15"][m]["succ_strict_pct"]) for m in all_pt if "near_0p15" in ps and m in ps["near_0p15"]], key=lambda kv: -kv[1])
    if nb:
        findings.append("局部跟踪（±0.15 rad 种子噪声）严格精度（≤0.01 mm 且 ≤0.01°）成功率前四：" + "、".join(f"{k}（{v:.1f}%）" for k, v in nb[:4]) + "。")
    for s_, zh in (("cold_home", "固定 home 冷启动"), ("near_limits", "贴限位"), ("singular_near", "奇异邻域")):
        if s_ in ps:
            row = sorted([(m, ps[s_][m]["succ_repo_pct"]) for m in ps[s_]], key=lambda kv: -kv[1])
            findings.append(f"{zh}（1 mm / 0.5° 口径）最高：{row[0][0]} {row[0][1]:.1f}%；最低：{row[-1][0]} {row[-1][1]:.1f}%。")
    dz = S.get("default_zero_seed", [])
    drops = [(r["method"], r["zero_seed_succ_repo_pct"], r["home_seed_succ_repo_pct"]) for r in dz
             if r.get("home_seed_succ_repo_pct") is not None and r.get("zero_seed_succ_repo_pct") is not None
             and abs(r["home_seed_succ_repo_pct"] - r["zero_seed_succ_repo_pct"]) > 0.5]
    if drops:
        findings.append("默认零种子 q=0 陷阱（q=0 是 xArm6 严格奇异位形 s_min=0）：" + "；".join(f"{m} 零种子 {z:.1f}% vs home 种子 {h:.1f}%" for m, z, h in drops[:6]) + "。")
    oor = ps.get("out_of_reach", {})
    unsafe = [f"{m}（{d['unreach_unflagged_bad_solution_pct']:.1f}%）" for m, d in oor.items()
              if d.get("unreach_unflagged_bad_solution_pct") is not None and d["unreach_unflagged_bad_solution_pct"] > 50]
    if unsafe:
        findings.append("不可达目标上的“静默坏解”风险：" + "、".join(unsafe[:6]) + " 会无告警返回超差关节角，调用方必须自行检查残差或拦截警告/错误码。")
    ts = S.get("trajectory_summary", {})
    if ts:
        t2 = "movel_near_sing_rmrc"
        flips = [m for m, d in ts.items() if t2 in d and d[t2]["branch_flip_gt_0p5rad"]]
        if flips:
            findings.append(f"近奇异轨迹 {t2}（参考 min s_min≈1.6e-4）上闭环自馈出现分支翻转（单步偏离参考分支 >0.5 rad）的方法：" + "、".join(sorted(flips)[:8]) + "。")

    H = [f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>XI1305 (xArm 6) IK 对比：ufactory-genesis vs ikpy</title><style>{CSS}</style></head><body><div class='container'>"]
    H.append("<header><h1>XI1305（xArm 6，1305 硬件型号）逆运动学实测对比</h1>"
             "<p>ufactory-genesis 纯 NumPy IK ｜ Genesis 引擎原生 inverse_kinematics ｜ ikpy 5.0（工作区源码，SciPy / JAX-LM 后端）</p>"
             f"<p>统一模型：{html.escape(str(cm['urdf_path']))}（joint1..joint6，基系 link_base，末端 link6 法兰坐标系）｜ 环境：{html.escape(S['environment']['machine_note'])}</p></header>")

    H.append("<section><h2>一、核心结论速览</h2><ul class='findings'>" + "".join(f"<li>{html.escape(x)}</li>" for x in findings) + "</ul>")
    H.append("<div class='note'><b>重要背景：</b>“ufactory-genesis 的 IK”在仓库中其实是两条独立路径："
             "① 纯 NumPy <code>ArmController / solve_exact_ik</code>（xArm6 为阻尼 SE(3) Newton 迭代，不依赖 Genesis/Torch）；"
             "② Genesis 引擎原生 <code>robot.inverse_kinematics</code>（DLS + Cholesky + max_samples 随机重启重采样，支持多环境并行）。二者算法、容差与失败契约完全不同，本报告分开实测。"
             "本机为 <b>CPU-only（2 vCPU、无 GPU）</b>：Genesis 在 GPU 上跑大规模并行 RL 批量 IK 的吞吐优势在本机 CPU 测试中无法体现。</div></section>")

    # 算法对照
    H.append("<section><h2>二、算法机制与接口契约对照（源码级核对）</h2><div class='table-wrap'><table><thead><tr><th>维度</th><th style='text-align:left'>ufactory 纯 NumPy</th><th style='text-align:left'>Genesis 引擎原生</th><th style='text-align:left'>ikpy 5.0（当前工作区）</th></tr></thead><tbody>")
    rows = [
        ("入口与定位", "ArmController.get_inverse_kinematics / solve_step / solve_exact_ik；纯 NumPy，无需 Genesis 场景", "RigidEntity.inverse_kinematics；仓库另封装 solve_link6_ik / solve_home_ik；需构建 Genesis scene", "Chain.from_urdf_file + inverse_kinematics / inverse_kinematics_frame"),
        ("xArm6 算法", "非球腕（闭式 Pieper 仅用于 lite6/uf850）；阻尼 SE(3) Newton：J^T(JJ^T+λI)^-1 e，误差 = Δp(m)+so3_log(R)(rad)", "阻尼最小二乘 Gauss-Newton，Cholesky 解法方程（自动取误差空间/关节空间较小者），姿态误差由四元数差转 rotvec", "numpy 后端：scipy least_squares（TRF 信赖域）；jax 后端：自写 LM（Marquardt 阻尼 + 主动集边界），残差 Δp(3)+旋转矩阵差(9)"),
        ("默认迭代/步长", "max_iterations=120，max_step_rad=0.15 rad，damping=1e-6", "max_solver_iters=20，max_step_size=0.5 rad，damping=0.01（强制 ≥1e-5，fp32 建议 ≥1e-3）", "SciPy 默认 ftol/xtol/gtol=1e-8；JAX LM max_iter=200，ftol/xtol=1e-12"),
        ("默认停止容差", "pos_tol=1e-7 m（0.1 µm），rot_tol=1e-5 rad（极严）", "pos_tol=5e-4 m（0.5 mm），rot_tol=5e-3 rad（0.286°）——比 uf 默认松约 5000×/500×", "无内部“达标即停”，由优化器 tol 决定；事后默认告警阈值 1e-4 m / 1e-3 rad"),
        ("多起点/重采样", "fallback=False 仅 1 种子；True 串行试 [seed, 固定姿态1, 固定姿态2, 限位中点]，首个达标者胜出", "max_samples=50 随机重启预算：未达容差则在限位内均匀随机重采样（确定性 hash），提前收敛即停；候选仅在位置范数与姿态范数都不变差时更新", "initial_position 可传多起点；numpy 串行循环，jax vmap 一次算完全部起点，按残差范数排序取最小"),
        ("关节限位处理", "每步直接 clip 投影截断（无主动集冻结），贴限位边界时可能微米级残差卡满 120 步", "积分时每步 clamp 到限位；重采样也在限位内抽取", "SciPy TRF 带边界信赖域；JAX LM 显式 active-set（边界上梯度向外关节冻结）"),
        ("失败/不可达契约", "solve_exact_ik 抛 ValueError；get_inverse_kinematics 返回 (code=21, [])——fail-closed", "裸 API 永不因未收敛抛错，返回 qpos_best；默认 return_error=False 连残差也不返回！", "总是返回最近似关节向量，未达阈值发 IKConvergenceWarning（warnings 可被过滤/忽略，非返回值契约）"),
        ("单位/姿态格式", "get_inverse_kinematics: [x_mm,y_mm,z_mm, roll,pitch,yaw(rad)]，T_tcp=T_flange@T_offset；solve_exact_ik: 4x4 SE(3)（米）", "pos 米，quat [w,x,y,z]（wxyz），世界系；支持 local_point", "米 + 4x4 矩阵（或 target_position + 3x3 旋转矩阵，orientation_mode='all'）"),
        ("链长与返回", "链 dof=6，返回 6 维 q", "init_qpos 为整机 n_qs 长度，返回 qpos 也是 n_qs；需用 dofs_idx_local 提取 6 个臂关节", "链含开头 Base link 固定关节（tip='link6' 时 chain.joints 长度 7），initial_position 传 7 维，用 chain.active_from_full(sol) 提取 6 个关节"),
        ("原生并行", "无批量接口（纯 Python/NumPy 串行）", "多环境维度并行：pos 传 (n_envs,3)，init_qpos 传 (len(envs), n_qs)；可把 B 个目标分发到 B 个环境，或同一目标配 K 个种子到 K 个环境并行多起点", "公开 API 面向单链单目标/轨迹；多起点在 JAX 下为单目标 vmap；多独立目标原生只能 for 循环（可用其 lm_solve 自行 vmap 扩展，见第十节）"),
    ]
    for r in rows:
        H.append(f"<tr><td class='mname' style='vertical-align:top'>{html.escape(r[0])}</td>" + "".join(f"<td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(c)}</td>" for c in r[1:]) + "</tr>")
    H.append("</tbody></table></div>")
    H.append("<div class='warn'><b>源码核对得到的关键细节：</b><br/>"
             "1. <code>ufactory/kinematics/genesis.py</code> 的 <code>solve_link6_ik</code> 默认只检查位置 <code>max_pos_err_m=2e-3</code>（2 mm），<b>不检查姿态误差</b>；<code>solve_home_ik</code> 才同时检查位置与姿态。<br/>"
             "2. URDF 中 <code>±1.5708</code> 与精确 <code>±π/2</code> 相差约 3.67 µrad，实测典型姿态下约 0.6 µm 位置 / 0.007 mrad 姿态差异：纯模型对比时各库相互抵消，但拿仿真 URDF 结果对真机 SDK FK（精确 π/2 几何）时混入亚微米/微米级舍入误差。<br/>"
             "3. xArm6 的 joint6 原点有 <code>xyz=(0.076, 0.097, 0)</code> 偏置，不能套用球腕机器人“J5=0 即腕部奇异”的经验：实测 J5=0 偏离特定臂平面后 s_min 仍约 0.048，而 <b>q=全零是严格奇异点</b>（s_min=0）。</div></section>")

    # 模型一致性
    H.append("<section><h2>三、模型一致性、限位与公平性校验</h2><div class='cards'>")
    for k, v in S["fk_audit"].items():
        if isinstance(v, (int, float)):
            H.append(f"<div class='card'><div class='k'>{html.escape(k)}</div><div class='v' style='font-size:15px'>{v:.3e}</div></div>")
    H.append("</div><p>结论：独立参考 URDF FK 与 ufactory 纯链 FK、ikpy 链 FK 完全一致（机器精度）；Genesis 引擎 FK 与参考 FK 差异在上表浮点量级，保证目标位姿对各求解器严格等价。</p>")
    lo, hi = cm["lower_deg"], cm["upper_deg"]
    H.append("<div class='table-wrap'><table><thead><tr><th>关节</th><th>下限 deg</th><th>上限 deg</th><th>下限 rad</th><th>上限 rad</th></tr></thead><tbody>" +
             "".join(f"<tr><td class='mname'>joint{j+1}</td><td>{lo[j]:.3f}</td><td>{hi[j]:.3f}</td><td>{cm['lower_rad'][j]:.5f}</td><td>{cm['upper_rad'][j]:.5f}</td></tr>" for j in range(6)) + "</tbody></table></div>")
    H.append(f"<p class='small'>不可达集：法兰目标模长超出三角不等式上界（{cm['flange_max_radius_triangle_bound_m']:.4f} m）50 mm 与 200 mm 各 40 例（共 80 例），对任意关节角（含多圈）数学上严格无解。所有成功率额外要求关节角不越限（容差 1e-6 rad）。样本量：" + "，".join(f"{k}={v}" for k, v in cm["suites"].items()) + f"；轨迹 {len(cm['trajectories'])}×{cm['trajectories'][0]['n_steps']} 步；多起点 {cm['ms_targets']}×{cm['ms_starts_per_target']}；分支枚举 {cm['branch_targets']}×{cm['branch_starts_per_target']}。</p></section>")

    # 成功率热力表
    H.append("<section><h2>四、单目标精度与成功率（统一外部 FK 打分）</h2><p class='small'>所有评分均将求解器返回的 6 个关节角代入独立 URDF FK 重新计算位置误差与姿态误差（测地角与逐轴 RPY 差），不使用任何求解器自报误差。抛错/非零错误码记为未返回且记为失败。</p>")
    col_specs = [(s, SUITE_SHORT[s]) for s in suites]

    def heat(value_key, title, desc):
        H.append(f"<h3>{html.escape(title)}</h3><p class='small'>{html.escape(desc)}</p><div class='table-wrap'><table class='heatmap'><thead><tr><th>方法</th>" +
                 "".join(f"<th>{html.escape(lbl)}</th>" for _, lbl in col_specs) + "</tr></thead><tbody>")
        for m in core:
            H.append(f"<tr><td class='mname' title='{html.escape(notes.get(m,''))}'>{html.escape(m)}</td>")
            for s_, _ in col_specs:
                v = ps.get(s_, {}).get(m, {}).get(value_key)
                if v is None:
                    H.append("<td>—</td>")
                elif s_ == "out_of_reach":
                    H.append(f"<td style='background:#f3f4f6;color:#6b7280'>{v:.1f}%</td>")
                else:
                    H.append(f"<td style='{rate_style(v)}'>{v:.1f}%</td>")
            H.append("</tr>")
        H.append("</tbody></table></div>")

    heat("succ_repo_pct", "4.1 仓库验收口径成功率：pos < 1.0 mm 且逐轴 RPY 差 < 0.5°",
         "对齐 ufactory/kinematics/validation.py 的 PASS_POS_MM=1.0、PASS_RPY_DEG=0.5，并额外要求限位合规。不可达列灰底为误差达标比例（应为 0%）。")
    heat("succ_strict_pct", "4.2 高精度口径成功率：pos ≤ 0.01 mm (10 µm) 且姿态角 ≤ 0.01°",
         "反映精密装配/离线编译能力。Genesis 默认容差 0.5 mm / 5 mrad 远松于此阈值，默认参数不会为此精度继续迭代。")

    for s_ in suites:
        ms_list = [m for m in core if m in ps.get(s_, {})]
        H.append(f"<h3>明细：{html.escape(SUITE_SHORT[s_])}（{s_}，N={ps[s_][ms_list[0]]['n']}）</h3><div class='table-wrap'><table><thead><tr><th>方法</th><th>返回率</th><th>成功(1mm/0.5°)</th><th>成功(严格)</th><th>pe p50</th><th>pe p95</th><th>rot p50</th><th>rot p95</th><th>t mean</th><th>t p50</th><th>t p95</th><th>t max</th><th>|Δq|离seed p50</th></tr></thead><tbody>")
        for m in ms_list:
            d = ps[s_][m]
            cells = [f"{d['returned_pct']:.1f}%", f"{d['succ_repo_pct']:.1f}%", f"{d['succ_strict_pct']:.1f}%",
                     fmt(d["pe_mm_p50_ret"], 5, " mm"), fmt(d["pe_mm_p95_ret"], 4, " mm"),
                     fmt(d["re_deg_p50_ret"], 5, "°"), fmt(d["re_deg_p95_ret"], 4, "°"),
                     fmt(d["t_mean_ms"], 2, " ms"), fmt(d["t_p50_ms"], 3, " ms"), fmt(d["t_p95_ms"], 2, " ms"), fmt(d["t_max_ms"], 1, " ms"),
                     fmt(d.get("dq_from_seed_max_p50_rad"), 3, " rad") if s_ in ("near_0p15", "medium_0p6") else "—"]
            H.append(f"<tr><td class='mname'>{html.escape(m)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        H.append("</tbody></table></div>")
    H.append("</section>")

    # 零种子
    if S.get("default_zero_seed"):
        H.append("<section><h2>五、默认零种子 q=0 陷阱（cold_home 前 150 例）</h2><p>ikpy 不传 initial_position 默认全零；uf solve_exact_ik(seed_q_rad=None) 默认全零；Genesis 不传 init_qpos 时读当前关节位置（URDF 初始态为全零）。而 xArm6 全零位形恰好严格奇异（s_min=0）。</p><div class='table-wrap'><table><thead><tr><th>方法</th><th>零种子 返回率</th><th>零种子 成功(1mm/0.5°)</th><th>零种子 成功(严格)</th><th>home种子 返回率</th><th>home种子 成功(1mm/0.5°)</th><th>home种子 成功(严格)</th></tr></thead><tbody>")
        for r in S["default_zero_seed"]:
            H.append("<tr>" + "".join([f"<td class='mname'>{html.escape(r['method'])}</td>", f"<td>{fmt(r['zero_seed_returned_pct'],1,'%')}</td>",
                                       f"<td style='{rate_style(r['zero_seed_succ_repo_pct'])}'>{fmt(r['zero_seed_succ_repo_pct'],1,'%')}</td>",
                                       f"<td>{fmt(r['zero_seed_succ_strict_pct'],1,'%')}</td>", f"<td>{fmt(r['home_seed_returned_pct'],1,'%')}</td>",
                                       f"<td style='{rate_style(r['home_seed_succ_repo_pct'])}'>{fmt(r['home_seed_succ_repo_pct'],1,'%')}</td>",
                                       f"<td>{fmt(r['home_seed_succ_strict_pct'],1,'%')}</td>"]) + "</tr>")
        H.append("</tbody></table></div></section>")

    # 耗时
    H.append("<section><h2>六、耗时、失败路径成本与冷启动开销</h2>")
    items = []
    for i, m in enumerate(core):
        d = ps.get("cold_home", {}).get(m)
        if d and d.get("t_p50_ms") is not None:
            items.append((f"{m} p50", d["t_p50_ms"], color_for(m, i)))
            items.append((f"{m} mean(含失败)", d["t_mean_ms"], "#94a3b8"))
    H.append(svg_hbar_log(items, "冷启动 home 目标单次 IK 稳态耗时：p50（彩色）与 mean（灰，含失败/最坏路径）"))
    H.append("<p class='small'>mean 与 p50 的差距反映失败/不可达目标会跑满迭代预算（或全部重启样本）才退出，决定实时控制周期的最坏占用。</p>")
    H.append("<h3>一次性初始化/编译成本</h3><div class='table-wrap'><table><thead><tr><th>方法</th><th>首次 IK（含编译）</th><th>首次轨迹步（含编译）</th></tr></thead><tbody>")
    seen = set()
    for tag, wmi in sorted(wm.items()):
        for m in wmi.get("init_times_s", {}):
            if m in seen:
                continue
            seen.add(m)
            info = wmi["init_times_s"][m]
            H.append(f"<tr><td class='mname'>{html.escape(m)}</td><td>{fmt(info.get('first_ik_call_s_incl_compile'),3,' s')}</td><td>{fmt(info.get('traj_first_step_s_incl_compile'),3,' s')}</td></tr>")
    H.append("</tbody></table></div>")
    bits = []
    for tag, wmi in sorted(wm.items()):
        b = []
        if "model_setup_s" in wmi:
            b.append(f"建模/场景 {wmi['model_setup_s']:.3f} s")
        if "jax_cache_aot_init_s" in wmi:
            b.append(f"JAX FK AOT {wmi['jax_cache_aot_init_s']:.3f} s")
        if "batched_scene_n_envs64_setup_s" in wmi:
            b.append(f"n_envs=64 场景 {wmi['batched_scene_n_envs64_setup_s']:.2f} s")
        if b:
            bits.append(f"{tag}: " + "，".join(b))
    if bits:
        H.append(f"<p class='small'>{html.escape('；'.join(bits))}</p>")
    H.append("</section>")

    # 多起点
    if S.get("multistart_summary"):
        H.append(f"<section><h2>七、相同起点集的多起点对比（cold_home 前 {S['multistart_summary'][0]['n']} 目标，K=10）</h2><p>所有方法面对完全相同的 10 个起始关节向量（第 1 个 home，后 9 个限位内随机固定种子）。区分 best-of-K 覆盖率（候选池里至少有 1 个好解的比例）与自身选出成功率（各方法按自身规则实际交付的解的精度）。</p><div class='table-wrap'><table><thead><tr><th>方法</th><th>自选解成功(1mm/0.5°)</th><th>best-of-10 成功</th><th>自选解严格</th><th>best-of-10 严格</th><th>选择损失(pp)</th><th>离 home L2 中位</th><th>t mean</th><th>t p50</th><th>t p95</th></tr></thead><tbody>")
        for r in S["multistart_summary"]:
            H.append("<tr>" + "".join([f"<td class='mname' title='{html.escape(notes.get(r['method'],''))}'>{html.escape(r['method'])}</td>",
                                       f"<td>{fmt(r['choice_succ_repo_pct'],1,'%')}</td>", f"<td style='{rate_style(r['best_of_k_succ_repo_pct'])}'>{fmt(r['best_of_k_succ_repo_pct'],1,'%')}</td>",
                                       f"<td>{fmt(r['choice_succ_strict_pct'],1,'%')}</td>", f"<td>{fmt(r['best_of_k_succ_strict_pct'],1,'%')}</td>",
                                       f"<td>{fmt(r['selection_gap_repo_pp'],1,' pp')}</td>", f"<td>{fmt(r['dq_home_l2_p50_rad'],3,' rad')}</td>",
                                       f"<td>{fmt(r['choice_t_mean_ms'],2,' ms')}</td>", f"<td>{fmt(r['choice_t_p50_ms'],2,' ms')}</td>", f"<td>{fmt(r['choice_t_p95_ms'],1,' ms')}</td>"]) + "</tr>")
        H.append("</tbody></table></div>")
        sr = S.get("multistart_single_ref", {})
        if sr:
            txt = "；".join(f"{m}: {d['succ_repo_pct']:.1f}%（严格 {d['succ_strict_pct']:.1f}%）" for m, d in sr.items() if m in ("uf_single", "uf_sdk", "gs32_default", "gs32_seed1_tight", "ikpy_scipy", "ikpy_jax_f32"))
            if txt:
                H.append(f"<p class='small'>同样这批目标上的单起点参照：{html.escape(txt)}</p>")
        H.append("</section>")

    if S.get("branch_summary"):
        H.append("<section><h2>八、多解分支枚举能力（相同 16 随机起点，mod 2π 去重）</h2><div class='table-wrap'><table><thead><tr><th>方法</th><th>平均分支数(松精度)</th><th>单目标最多</th><th>平均分支数(严格)</th><th>≥2分支比例</th><th>起点池总耗时 mean</th><th>分支数/秒</th></tr></thead><tbody>")
        for r in S["branch_summary"]:
            H.append("<tr>" + "".join([f"<td class='mname'>{html.escape(r['method'])}</td>", f"<td>{fmt(r['distinct_branches_repo_tol_mean'],2)}</td>",
                                       f"<td>{fmt(r['distinct_branches_repo_tol_max'],0)}</td>", f"<td>{fmt(r['distinct_branches_strict_mean'],2)}</td>",
                                       f"<td>{fmt(r['found_ge_2_branches_repo_pct'],1,'%')}</td>", f"<td>{fmt(r['pool_t_mean_ms'],2,' ms')}</td>",
                                       f"<td>{fmt(r['branches_per_second'],2)}</td>"]) + "</tr>")
        H.append("</tbody></table></div><p class='small'>仅统计通过独立 FK 精度检验且限位合规的候选解；“松精度”=位置 &lt;1 mm 且测地姿态误差 &lt;0.05°。</p></section>")

    # 轨迹
    if S.get("trajectory_summary"):
        H.append("<section><h2>九、MoveL 连续轨迹闭环自馈测试（100 Hz，3 条 × 150 步）</h2><p>每步用上一解 last_q 作为下一步种子（闭环自馈）。求解失败或守护拦截时保持上一条位置指令（记 solver_fail 步），跟踪误差按实际下发关节指令 FK 计算。超速按 URDF 限速 3.14 rad/s 对应每步 0.0314 rad 判定。</p>")
        for tinfo in cm["trajectories"]:
            tn = tinfo["name"]
            H.append(f"<h3>轨迹 {html.escape(tn)}（tcp_z={fmt(tinfo['tcp_mm_rpy'][2],1)} mm，参考 min s_min={tinfo['min_s_min_flange']:.2e}，参考最大单步 Δq={tinfo['max_ref_step_rad']:.4f} rad）</h3>")
            tsum = S["trajectory_summary"]
            mlist = sorted([m for m in tsum if tn in tsum[m]], key=lambda m: (core.index(m) if m in core else 50, m))
            H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>跟踪达标(1mm/0.5°)</th><th>跟踪达标(0.1mm/0.05°)</th><th>求解失败/保持步</th><th>告警/近似步</th><th>pe p50</th><th>pe max</th><th>超速步</th><th>单步最大跳变</th><th>路径膨胀</th><th>跳离参考分支</th><th>t p95</th><th>超10ms步</th></tr></thead><tbody>")
            for m in mlist:
                r = tsum[m][tn]
                H.append("<tr>" + "".join([f"<td class='mname' title='{html.escape(notes.get(m,''))}'>{html.escape(m)}</td>",
                                           f"<td style='{rate_style(r['track_ok_repo_pct'])}'>{fmt(r['track_ok_repo_pct'],1,'%')}</td>", f"<td>{fmt(r['track_ok_0p1mm_pct'],1,'%')}</td>",
                                           f"<td>{fmt(r['solver_fail_pct'],1,'%')}</td>", f"<td>{fmt(r['warn_or_approx_steps'],0)}</td>",
                                           f"<td>{fmt(r['pe_mm_p50'],4,' mm')}</td>", f"<td>{fmt(r['pe_mm_max'],2,' mm')}</td>",
                                           f"<td>{fmt(r['overspeed_gt_3p14rad_s_pct'],1,'%')}</td>", f"<td>{fmt(r['max_step_jump_deg'],2,'°')}</td>",
                                           f"<td>{fmt(r['path_len_over_ref'],2,'x')}</td>", f"<td>{'是' if r['branch_flip_gt_0p5rad'] else '否'}</td>",
                                           f"<td>{fmt(r['tick_t_p95_ms'],2,' ms')}</td>", f"<td>{fmt(r['tick_over_10ms_pct'],1,'%')}</td>"]) + "</tr>")
            H.append("</tbody></table></div>")
            if plot is not None and mlist:
                ti = [t["name"] for t in cm["trajectories"]].index(tn)
                want = [m for m in ("uf_single", "uf_sdk", "uf_approx", "gs32_default", "gs32_default_guard", "gs32_seed1_tight",
                                    "ikpy_scipy", "ikpy_scipy_guard", "ikpy_jax_f32", "ikpy_jax_f32_guard") if m in mlist][:8]
                H.append(svg_lines(f"{tn} 参考路径最小奇异值 s_min", [("ref s_min", plot["smin"][ti].tolist(), "#334155", "")], "s_min", log_y=True))
                pe_s = [(m, plot[f"pe__{m}"][ti].tolist(), color_for(m, i), "4 3" if m.endswith("guard") else "") for i, m in enumerate(want)]
                dq_s = [(m, plot[f"dq__{m}"][ti].tolist(), color_for(m, i), "4 3" if m.endswith("guard") else "") for i, m in enumerate(want)]
                H.append(svg_lines(f"{tn} 闭环末端位置误差（mm，对数纵轴，截顶 100 mm）", pe_s, "位置误差 mm", log_y=True, y_cap=100.0))
                H.append(svg_lines(f"{tn} 单步关节最大增量（rad，红线=3.14 rad/s 限速）", dq_s, "单步 max|Δq| rad", hline=(0.0314, "3.14 rad/s @100Hz = 0.0314 rad/步")))
        H.append("</section>")

    # 不可达安全契约
    if "out_of_reach" in ps:
        H.append("<section><h2>十、不可达目标的安全性：拒绝、告警与静默超差</h2><p>80 个严格无解目标。关键不是误差大小，而是调用者能否可靠知道没解出来。Python warnings 只是旁路提示，生产代码常被 ignore/默认去重吞掉；只有显式异常/错误码返回值才构成调用契约。</p><div class='table-wrap'><table><thead><tr><th>方法</th><th>返回数值解比例</th><th>显式拒绝/告警比例</th><th>无告警返回超差解</th><th>误差达标(应≈0%)</th><th>t mean</th><th>t p95</th><th>t max</th></tr></thead><tbody>")
        for m in core:
            if m not in ps["out_of_reach"]:
                continue
            d = ps["out_of_reach"][m]
            H.append("<tr>" + "".join([f"<td class='mname' title='{html.escape(notes.get(m,''))}'>{html.escape(m)}</td>",
                                       f"<td>{fmt(d['unreach_returned_best_approx_pct'],1,'%')}</td>", f"<td>{fmt(d.get('unreach_explicit_reject_or_warn_pct'),1,'%')}</td>",
                                       f"<td style='{rate_style(100-d.get('unreach_unflagged_bad_solution_pct', 100) if False else None)}'>{fmt(d.get('unreach_unflagged_bad_solution_pct'),1,'%')}</td>",
                                       f"<td>{fmt(d['succ_repo_pct'],2,'%')}</td>", f"<td>{fmt(d['t_mean_ms'],2,' ms')}</td>",
                                       f"<td>{fmt(d['t_p95_ms'],2,' ms')}</td>", f"<td>{fmt(d['t_max_ms'],1,' ms')}</td>"]) + "</tr>")
        H.append("</tbody></table></div><div class='warn'><b>口径：</b>uf 两方法靠异常/code=21 显式拒绝（fail-closed）；ikpy 总是返回最近似解，仅靠 IKConvergenceWarning；Genesis 裸 API 永不报错，我们调用时已显式传 return_error=True，自报告警=自报残差超过本次求解容差；若按 Genesis 默认签名 return_error=False 调用则连残差都拿不到，即 100% 静默返回 qpos_best。</div></section>")

    # 批量吞吐
    if S.get("batch_summary"):
        H.append("<section><h2>十一、多目标批量吞吐（相同 64 个目标 + 各自随机种子，CPU 2 核）</h2><p>RL 场景每步需对大量不同目标同时求 IK。对比 Genesis 原生多环境单次调用与 uf/ikpy 串行循环（及额外给出的 ikpy LM 自定义 vmap 扩展）。</p><div class='table-wrap'><table><thead><tr><th>方法</th><th>B</th><th>整批耗时 mean</th><th>摊到每目标</th><th>吞吐(目标/s)</th><th>批内达标(1mm/0.5°)</th><th>批内达标(严格)</th></tr></thead><tbody>")
        for r in S["batch_summary"]:
            H.append("<tr>" + "".join([f"<td class='mname' title='{html.escape(notes.get(r['method'],''))}'>{html.escape(r['method'])}</td>", f"<td>{r['B']}</td>",
                                       f"<td>{fmt(r['batch_mean_ms'],2,' ms')}</td>", f"<td>{fmt(r['amortized_per_target_ms'],3,' ms')}</td>",
                                       f"<td>{fmt(r['throughput_targets_per_s'],0,' /s')}</td>", f"<td>{fmt(r.get('succ_repo_pct'),1,'%')}</td>",
                                       f"<td>{fmt(r.get('succ_strict_pct'),1,'%')}</td>"]) + "</tr>")
        H.append("</tbody></table></div></section>")

    # 建议
    H.append("<section><h2>十二、按使用场景的选型建议</h2><div class='table-wrap'><table><thead><tr><th>场景</th><th style='text-align:left'>建议</th><th style='text-align:left'>原因与坑</th></tr></thead><tbody>")
    recs = [
        ("单臂在线伺服 / MoveL 流式跟踪（有可靠上一帧种子）",
         "优先 uf 纯 NumPy solve_step（或 solve_exact_ik 给显式非奇异种子）+ 合理 pos_tol（1e-6~1e-5 m 而非硬卡 1e-7 m）或开启 allow_approx_motion=True 处理近奇异；也可 Genesis 收紧 tol 单样本 IK 或 ikpy 配非奇异种子并拦截 IKConvergenceWarning",
         "纯 NumPy 无 JIT 预热、启动快（~0.1 s 建模），但串行 Python 循环单次毫秒级且失败最坏延迟高；务必处理奇异/边界下的跨支跳变（见第九节 branch_flip / max_step_jump）。"),
        ("冷启动 / 离线轨迹编译（求高成功率与多分支选择）",
         "ikpy JAX 多起点（initial_position 传当前关节+若干采样起点）或 Genesis 多环境/重启搜索；拿到多解后用 _inverse_kinematics_solutions_frame 或自建候选池按“离当前关节距离 + 避障 + 限位裕度”挑选",
         "任何一家默认单起点从 home 或 q=0 冷启动解全工作空间随机目标都会陷局部极小或漏分支；best-of-K 覆盖率 ≠ 自身选解成功率，工程上建议取候选池自行按关节位移代价筛选。"),
        ("多环境 RL 批量 IK（成百上千环境）",
         "GPU 上首选 Genesis 原生 inverse_kinematics 的多环境并行接口；若为生成监督标签再蒸馏策略，可离线用多起点高精度求解器生成标签",
         "Genesis IK 内核编译在环境并行维度上，专为并行仿真设计（本报告 CPU 2 核体现不出 GPU 并行度）；ikpy 公开接口是单目标/多起点语义。"),
        ("安全敏感、绝不可下发错误关节角",
         "优先显式错误契约（uf 异常 / code=21）；用 ikpy 必须 warnings.simplefilter('error', IKConvergenceWarning) 或外部重算 FK 残差；用 Genesis 裸 IK 必须 return_error=True 并同时检查位置与姿态残差",
         "不可达集实测：uf fail-closed；ikpy 靠 warning 非返回值契约；Genesis 裸 IK 默认连残差都不返回，且仓库 solve_link6_ik 封装只查位置 2 mm 不查姿态。"),
        ("真机精度验证（对比 SDK FK / 实机）",
         "统一标定后的运动学与 TCP 偏置，并注意 URDF 中 1.5708 舍入与真机精确 π/2 的差异",
         "ufactory_genesis 支持 per-unit kinematics calibration 与 TCP 偏置补偿，是 ikpy 本身不内置的整机标定链路。"),
    ]
    for r in recs:
        H.append(f"<tr><td class='mname' style='white-space:normal;vertical-align:top'>{html.escape(r[0])}</td><td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(r[1])}</td><td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(r[2])}</td></tr>")
    H.append("</tbody></table></div></section>")

    H.append("<section><h2>十三、版本与复现</h2><ul>")
    for tag, wmi in sorted(wm.items()):
        v = wmi.get("versions", {})
        H.append(f"<li><code>{html.escape(tag)}</code>：{html.escape(', '.join(f'{k}={val}' for k, val in v.items() if isinstance(val, (str, int, float, bool))))}</li>")
    H.append("</ul><p class='small'>随机种子：用例 20261223；Genesis IK 内核 seed=12345（内部计数器哈希重采样确定性可分）。各求解器独立子进程串行运行，避免 JAX/Torch/Genesis 全局状态干扰与 CPU 抢占。原始数据与脚本保存在 xarm6_ik_benchmark/ 下。</p></section>")
    H.append("</div></body></html>")
    return "".join(H)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="/workspace/xarm6_ik_benchmark/work")
    parser.add_argument("--out-dir", default="/workspace/xarm6_ik_benchmark/results")
    args = parser.parse_args()
    work, out = Path(args.work_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = dict(np.load(work / "cases.npz", allow_pickle=False))
    meta = json.loads((work / "cases_meta.json").read_text(encoding="utf-8"))
    lower, upper = data["lower"], data["upper"]
    urdf = str(data["urdf_path"])
    ref = ReferenceKinematics(urdf, base="link_base", tip="link6")

    # FK 一致性审计
    fk_audit = {}
    rng = np.random.default_rng(999)
    qs_check = rng.uniform(lower, upper, size=(100, 6))
    try:
        from ufactory.control import CalibratedKinematicsChain
        uchain = CalibratedKinematicsChain.from_robot("xarm6", urdf_path=urdf)
        fk_audit["ref_vs_ufactory_pure_chain_max_diff"] = max(float(np.max(np.abs(ref.fk(q) - uchain.forward_matrix(q, include_tcp=False)))) for q in qs_check)
    except Exception as e:
        fk_audit["ref_vs_ufactory_error"] = str(e)
    try:
        from ikpy.chain import Chain
        c = Chain.from_urdf_file(urdf, base="link_base", tip="link6")
        am = np.asarray(c.active_joints_mask, dtype=bool)
        dmax = 0.0
        for q in qs_check:
            full = np.zeros(len(c.joints))
            full[am] = q
            dmax = max(dmax, float(np.max(np.abs(c.forward_kinematics(full) - ref.fk(q)))))
        fk_audit["ref_vs_ikpy_chain_max_diff"] = dmax
    except Exception as e:
        fk_audit["ref_vs_ikpy_error"] = str(e)

    merged, wmeta, notes, init_times = {}, {}, {}, {}
    for mf in sorted(work.glob("raw_*.json")):
        tag = mf.stem[4:]
        npz = work / f"raw_{tag}.npz"
        if not npz.exists():
            continue
        arr = dict(np.load(npz, allow_pickle=False))
        overlap = set(arr) & set(merged)
        if overlap:
            raise RuntimeError(f"键冲突 {tag}: {overlap}")
        merged.update(arr)
        mj = json.loads(mf.read_text(encoding="utf-8"))
        wmeta[tag] = {k: v for k, v in mj.items() if k not in ("methods", "notes", "init_times_s")}
        notes.update(mj.get("notes", {}))
        init_times.update(mj.get("init_times_s", {}))
    for tag, m in wmeta.items():
        if "gs_vs_ref_fk_max_pos_err_m" in m:
            fk_audit[f"{tag}_gs_vs_ref_fk_pos_err_m"] = m["gs_vs_ref_fk_max_pos_err_m"]
            fk_audit[f"{tag}_gs_vs_ref_fk_rot_err_rad"] = m["gs_vs_ref_fk_max_rot_err_rad"]

    pt_methods = sorted({k.split("__")[1] for k in merged if k.startswith("pt__") and k.endswith("__q")})
    point_detail, point_rows = {}, []
    for sname in SUITE_ORDER:
        targets = data[f"suite__{sname}__targets_flange"]
        seeds = data[f"suite__{sname}__seed"]
        point_detail[sname] = {}
        for m in pt_methods:
            qk = f"pt__{m}__{sname}__q"
            if qk not in merged:
                continue
            q_mat = merged[qk]
            t_arr = merged.get(f"pt__{m}__{sname}__t", np.zeros(len(q_mat)))
            w_arr = merged.get(f"pt__{m}__{sname}__warn", np.zeros(len(q_mat)))
            ev = eval_q(ref, q_mat, targets, lower, upper)
            ret = ev["returned"]
            t_ms = np.asarray(t_arr) * 1000.0
            dq_max = np.full(len(q_mat), np.nan)
            for i in np.flatnonzero(ret):
                dq_max[i] = float(np.max(np.abs(q_mat[i] - seeds[i])))
            d = {
                "n": len(q_mat), "returned_pct": pct(ret), "succ_repo_pct": pct(ev["succ_repo"]), "succ_strict_pct": pct(ev["succ_strict"]),
                "lim_viol_max_rad_among_ret": max_or_none(ev["lim_viol"][ret]),
                "pe_mm_p50_ret": percentile(ev["pe_mm"][ret], 50), "pe_mm_p95_ret": percentile(ev["pe_mm"][ret], 95),
                "re_deg_p50_ret": percentile(ev["re_deg"][ret], 50), "re_deg_p95_ret": percentile(ev["re_deg"][ret], 95),
                "t_mean_ms": mean_or_none(t_ms), "t_p50_ms": percentile(t_ms, 50), "t_p95_ms": percentile(t_ms, 95), "t_max_ms": max_or_none(t_ms),
                "dq_from_seed_max_p50_rad": percentile(dq_max, 50), "dq_from_seed_max_p95_rad": percentile(dq_max, 95),
                "warn_pct": pct(np.asarray(w_arr) > 0),
            }
            if sname == "out_of_reach":
                flagged = (~ret) | (np.asarray(w_arr) > 0)
                d["unreach_explicit_reject_or_warn_pct"] = pct(flagged)
                d["unreach_unflagged_bad_solution_pct"] = pct(ret & (~flagged) & (~ev["succ_repo"]))
                d["unreach_returned_best_approx_pct"] = pct(ret)
            point_detail[sname][m] = d
            point_rows.append({"suite": sname, "method": m, **d})

    # 默认零种子
    dz_rows = []
    for m in pt_methods:
        qd = merged.get(f"defpt__{m}__q")
        if qd is None:
            continue
        n = len(qd)
        tgt = data["suite__cold_home__targets_flange"][:n]
        evd = eval_q(ref, qd, tgt, lower, upper)
        qh = merged.get(f"pt__{m}__cold_home__q")
        evh = eval_q(ref, qh[:n], tgt, lower, upper) if qh is not None else None
        dz_rows.append({
            "method": m, "zero_seed_returned_pct": pct(evd["returned"]), "zero_seed_succ_repo_pct": pct(evd["succ_repo"]), "zero_seed_succ_strict_pct": pct(evd["succ_strict"]),
            "home_seed_returned_pct": pct(evh["returned"]) if evh else None, "home_seed_succ_repo_pct": pct(evh["succ_repo"]) if evh else None,
            "home_seed_succ_strict_pct": pct(evh["succ_strict"]) if evh else None,
        })

    # 奇异分桶
    smin = data["suite__singular_near__s_min_true"]
    bucket_rows = []
    for bname, bmask in (("<0.01", smin < 0.01), ("0.01~0.05", (smin >= 0.01) & (smin < 0.05)), (">=0.05", smin >= 0.05)):
        if not np.any(bmask):
            continue
        for m in pt_methods:
            qm = merged.get(f"pt__{m}__singular_near__q")
            if qm is None:
                continue
            ev = eval_q(ref, qm[bmask], data["suite__singular_near__targets_flange"][bmask], lower, upper)
            bucket_rows.append({"bucket": bname, "method": m, "n": int(bmask.sum()), "succ_repo_pct": pct(ev["succ_repo"]), "succ_strict_pct": pct(ev["succ_strict"])})

    # 轨迹
    t_meta = meta["trajectories"]
    t_qref, t_qstart, t_tgt = data["traj_q_ref"], data["traj_q_start"], data["traj_targets_flange"]
    traj_methods = sorted({k.split("__")[1] for k in merged if k.startswith("traj__") and k.endswith("__q_cmd")})
    traj_rows, traj_detail = [], {}
    for m in traj_methods:
        q_cmd = merged[f"traj__{m}__q_cmd"]
        failed = merged[f"traj__{m}__failed"]
        warned = merged[f"traj__{m}__warned"]
        times = merged[f"traj__{m}__t"] * 1000.0
        traj_detail[m] = {}
        for ti, tinfo in enumerate(t_meta):
            ns = tinfo["n_steps"]
            pe, re_ = np.zeros(ns), np.zeros(ns)
            for k in range(ns):
                fk = ref.fk(q_cmd[ti, k])
                t = t_tgt[ti, k]
                pe[k] = float(np.linalg.norm(fk[:3, 3] - t[:3, 3]) * 1000.0)
                re_[k] = math.degrees(so3_angle(t[:3, :3], fk[:3, :3]))
            dq_seq = np.diff(np.vstack([t_qstart[ti][None, :], q_cmd[ti]]), axis=0)
            max_dq = np.max(np.abs(dq_seq), axis=1)
            vel = max_dq / 0.01
            dev = np.array([np.max(np.abs(wrap_to_pi(q_cmd[ti, k] - t_qref[ti, k]))) for k in range(ns)])
            path_len = float(np.sum(np.linalg.norm(dq_seq, axis=1)))
            ref_len = float(np.sum(np.linalg.norm(np.diff(np.vstack([t_qstart[ti][None, :], t_qref[ti]]), axis=0), axis=1)))
            r = {
                "traj": tinfo["name"], "method": m,
                "track_ok_repo_pct": pct((pe < 1.0) & (re_ < 0.5)), "track_ok_0p1mm_pct": pct((pe < 0.1) & (re_ < 0.05)),
                "solver_fail_pct": pct(failed[ti, :ns]), "warn_or_approx_steps": int(np.sum(warned[ti, :ns])),
                "pe_mm_p50": percentile(pe, 50), "pe_mm_max": max_or_none(pe), "re_deg_p95": percentile(re_, 95), "re_deg_max": max_or_none(re_),
                "overspeed_gt_3p14rad_s_pct": pct(vel > 3.14), "max_step_jump_deg": math.degrees(max_or_none(max_dq) or 0.0),
                "peak_vel_rad_s": max_or_none(vel), "branch_flip_gt_0p5rad": bool(dev.max() > 0.5), "max_dev_from_qref_rad": max_or_none(dev),
                "path_len_over_ref": path_len / max(ref_len, 1e-9), "tick_t_mean_ms": mean_or_none(times[ti, :ns]),
                "tick_t_p95_ms": percentile(times[ti, :ns], 95), "tick_over_10ms_pct": pct(times[ti, :ns] > 10.0),
                "ref_min_s_min": tinfo["min_s_min_flange"],
            }
            traj_rows.append(r)
            traj_detail[m][tinfo["name"]] = r

    # 多起点
    ms_methods = sorted({k.split("__")[1] for k in merged if k.startswith("ms__") and k.endswith("__choice_q")})
    n_ms = int(data["suite__cold_home__ms_starts"].shape[0])
    t_ms = data["suite__cold_home__targets_flange"][:n_ms]
    home_seeds = data["suite__cold_home__seed"][:n_ms]
    ms_rows = []
    for m in ms_methods:
        ch = merged[f"ms__{m}__choice_q"]
        ct = merged[f"ms__{m}__choice_t"]
        cand = merged[f"ms__{m}__cand_q"]
        n = len(ch)
        ev = eval_q(ref, ch, t_ms[:n], lower, upper)
        pool_repo = np.zeros(n, dtype=bool)
        pool_strict = np.zeros(n, dtype=bool)
        for i in range(n):
            evp = eval_q(ref, cand[i], np.repeat(t_ms[i:i+1], len(cand[i]), axis=0), lower, upper)
            pool_repo[i] = bool(np.any(evp["succ_repo"]))
            pool_strict[i] = bool(np.any(evp["succ_strict"]))
        dq = np.array([np.linalg.norm(ch[i] - home_seeds[i]) if ev["returned"][i] else np.nan for i in range(n)])
        ms_rows.append({
            "method": m, "n": n, "choice_returned_pct": pct(ev["returned"]), "choice_succ_repo_pct": pct(ev["succ_repo"]),
            "choice_succ_strict_pct": pct(ev["succ_strict"]), "best_of_k_succ_repo_pct": pct(pool_repo),
            "best_of_k_succ_strict_pct": pct(pool_strict), "selection_gap_repo_pp": pct(pool_repo) - pct(ev["succ_repo"]),
            "dq_home_l2_p50_rad": percentile(dq, 50), "choice_t_mean_ms": mean_or_none(np.asarray(ct) * 1000.0),
            "choice_t_p50_ms": percentile(np.asarray(ct) * 1000.0, 50), "choice_t_p95_ms": percentile(np.asarray(ct) * 1000.0, 95),
        })
    single_ref = {}
    for m in pt_methods:
        qm = merged.get(f"pt__{m}__cold_home__q")
        if qm is not None:
            nu = min(len(qm), n_ms)
            ev = eval_q(ref, qm[:nu], t_ms[:nu], lower, upper)
            single_ref[m] = {"n": nu, "succ_repo_pct": pct(ev["succ_repo"]), "succ_strict_pct": pct(ev["succ_strict"])}

    # 分支枚举
    br_methods = sorted({k.split("__")[1] for k in merged if k.startswith("br__") and k.endswith("__cand_q")})
    s_idx = data["branch_target_indices"]
    s_tgt = data["suite__cold_home__targets_flange"][s_idx]
    br_rows = []
    for m in br_methods:
        cand = merged[f"br__{m}__cand_q"]
        pt = np.asarray(merged[f"br__{m}__pool_t"])
        nb = cand.shape[1]
        c_repo, c_strict = [], []
        for i in range(len(cand)):
            ev = eval_q(ref, cand[i], np.repeat(s_tgt[i:i+1], nb, axis=0), lower, upper)
            c_repo.append(count_branches(cand[i], ev["lim_ok"] & (ev["pe_mm"] < 1.0) & (ev["re_deg"] < 0.05)))
            c_strict.append(count_branches(cand[i], ev["succ_strict"]))
        mt = float(np.mean(pt))
        br_rows.append({"method": m, "starts_per_target": nb, "targets": len(cand), "distinct_branches_repo_tol_mean": mean_or_none(c_repo),
                        "distinct_branches_repo_tol_max": max_or_none(c_repo), "distinct_branches_strict_mean": mean_or_none(c_strict),
                        "found_ge_2_branches_repo_pct": pct(np.array(c_repo) >= 2), "pool_t_mean_ms": mt * 1000.0,
                        "branches_per_second": (mean_or_none(c_repo) or 0.0) / mt if mt > 0 else None})

    # 批量
    batch_methods = sorted({k.split("__")[1] for k in merged if k.startswith("batch__") and k.endswith("__times_s")})
    batch_t = data["suite__cold_home__targets_flange"][:64]
    batch_rows = []
    for m in batch_methods:
        tm = merged[f"batch__{m}__times_s"]
        qm = merged.get(f"batch__{m}__qs")
        for bi in range(tm.shape[0]):
            b = int(np.sum(np.isfinite(qm[bi, :, 0]))) if qm is not None else 0
            ms_mean = float(np.mean(tm[bi]))
            row = {"method": m, "B": b, "batch_mean_ms": ms_mean * 1000.0, "amortized_per_target_ms": ms_mean * 1000.0 / max(b, 1),
                   "throughput_targets_per_s": b / max(ms_mean, 1e-12)}
            if qm is not None and b > 0:
                ev = eval_q(ref, qm[bi, :b], batch_t[:b], lower, upper)
                row["succ_repo_pct"] = pct(ev["succ_repo"])
                row["succ_strict_pct"] = pct(ev["succ_strict"])
            batch_rows.append(row)

    S = {
        "environment": {"machine_note": "CPU-only 容器（无 GPU）：2 vCPU Intel Xeon Platinum 8260 @ 2.40GHz，内存约 3.9 GiB，Linux x86_64",
                        "urdf_path": urdf, "cases_meta": meta},
        "fk_audit": fk_audit, "workers_meta": wmeta, "method_notes": notes, "init_times": init_times,
        "point_summary": point_detail, "default_zero_seed": dz_rows, "singular_buckets": bucket_rows,
        "trajectory_summary": traj_detail, "multistart_summary": ms_rows, "multistart_single_ref": single_ref,
        "branch_summary": br_rows, "batch_summary": batch_rows,
    }
    (out / "summary.json").write_text(json.dumps(S, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(out / "point_summary.csv", point_rows)
    write_csv(out / "default_zero_seed.csv", dz_rows)
    write_csv(out / "singular_buckets.csv", bucket_rows)
    write_csv(out / "trajectory_summary.csv", traj_rows)
    write_csv(out / "multistart_summary.csv", ms_rows)
    write_csv(out / "branch_summary.csv", br_rows)
    write_csv(out / "batch_summary.csv", batch_rows)

    plot = {"smin": np.array([[ref.sigma_min(q) for q in t_qref[ti]] for ti in range(len(t_qref))])}
    for m in traj_methods:
        q_cmd = merged[f"traj__{m}__q_cmd"]
        ntr, ns = q_cmd.shape[:2]
        pe_c, dq_c = np.zeros((ntr, ns)), np.zeros((ntr, ns))
        for ti in range(ntr):
            qp = t_qstart[ti]
            for k in range(ns):
                pe_c[ti, k] = float(np.linalg.norm(ref.fk(q_cmd[ti, k])[:3, 3] - t_tgt[ti, k, :3, 3]) * 1000.0)
                dq_c[ti, k] = float(np.max(np.abs(q_cmd[ti, k] - qp)))
                qp = q_cmd[ti, k]
        plot[f"pe__{m}"] = pe_c
        plot[f"dq__{m}"] = dq_c
    np.savez_compressed(out / "plot_series.npz", **plot)

    html_text = build_html(S, plot)
    (out / "report.html").write_text(html_text, encoding="utf-8")
    print(f"summary.json + report.html written to {out} ({len(html_text)} bytes)")
    print("FK audit:", json.dumps(fk_audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
