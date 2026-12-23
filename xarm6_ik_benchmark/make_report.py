"""由 summary.json 生成自包含中文 HTML 对比报告（内嵌 CSS 与 SVG，无外部依赖）。"""
from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path

import numpy as np

METHOD_COLORS = {
    "uf_single": "#2563eb",
    "uf_sdk": "#1d4ed8",
    "uf_approx": "#60a5fa",
    "gs32_default": "#16a34a",
    "gs32_seed1": "#4ade80",
    "gs32_seed1_tight": "#15803d",
    "gs32_ms50_tight": "#86efac",
    "gs32_default_guard": "#22c55e",
    "gs64_default": "#16a34a",
    "gs64_seed1_tight": "#15803d",
    "gs64_ms50_tight": "#86efac",
    "ikpy_scipy": "#d97706",
    "ikpy_jax_f32": "#ea580c",
    "ikpy_jax_f64": "#7c3aed",
    "ikpy_scipy_guard": "#b45309",
    "ikpy_jax_f32_guard": "#c2410c",
    "ikpy_jax_f64_guard": "#6d28d9",
}

SUITE_LABELS_ZH = {
    "near_0p15": "局部跟踪（±0.15 rad 种子噪声，复刻仓库 sample_ik_case）",
    "medium_0p6": "中偏移种子（±0.6 rad 噪声）",
    "cold_home": "冷启动全限位目标（固定 home 种子）",
    "near_limits": "可达贴关节限位目标",
    "singular_near": "内部奇异点邻域（s_min 极低）",
    "out_of_reach": "严格不可达目标（超三角不等式臂展上限）",
}

SUITES_SHORT = {
    "near_0p15": "局部 ±0.15rad",
    "medium_0p6": "中偏移 ±0.6rad",
    "cold_home": "冷启动 home",
    "near_limits": "贴限位",
    "singular_near": "奇异邻域",
    "out_of_reach": "不可达(需拒绝)",
}


def color_for(m: str, idx: int = 0) -> str:
    if m in METHOD_COLORS:
        return METHOD_COLORS[m]
    fallback = ["#2563eb", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#be123c", "#4b5563"]
    return fallback[idx % len(fallback)]


def fmt(v, digits=2, suffix="", dash="—"):
    if v is None:
        return dash
    if isinstance(v, (bool, np.bool_)):
        return "是" if v else "否"
    try:
        f = float(v)
    except Exception:
        return html.escape(str(v))
    if not math.isfinite(f):
        return dash
    return f"{f:.{digits}f}{suffix}"


def fmt_sci(v, unit=""):
    if v is None:
        return "—"
    v = float(v)
    if v == 0.0:
        return f"0{unit}"
    if abs(v) < 1e-3 or abs(v) >= 1e4:
        return f"{v:.2e}{unit}"
    return f"{v:.4g}{unit}"


def rate_style(pct_val):
    if pct_val is None:
        return "background:#f3f4f6;color:#9ca3af"
    p = max(0.0, min(100.0, float(pct_val)))
    if p < 50.0:
        t = p / 50.0
        r, g, b = int(254 * (1 - t) + 254 * t), int(202 * (1 - t) + 240 * t), int(202 * (1 - t) + 138 * t)
    else:
        t = (p - 50.0) / 50.0
        r, g, b = int(254 * (1 - t) + 187 * t), int(240 * (1 - t) + 247 * t), int(138 * (1 - t) + 208 * t)
    return f"background:rgb({r},{g},{b});color:#111827;font-weight:600"


def svg_hbar_log(items, title, unit=" ms", width=980, bar_h=24):
    items = [(l, v, c) for l, v, c in items if v is not None and v > 0]
    if not items:
        return "<p>暂无数据</p>"
    left_pad, right_pad, top_pad, bottom_pad = 240, 95, 44, 38
    plot_w = width - left_pad - right_pad
    height = top_pad + len(items) * (bar_h + 8) + bottom_pad
    vmax = max(v for _, v, _ in items) * 1.35
    vmin = min(min(v for _, v, _ in items) * 0.5, 0.05)
    lmin, lmax = math.log10(vmin), math.log10(vmax)

    def x_of(v):
        return left_pad + (math.log10(max(v, vmin)) - lmin) / max(lmax - lmin, 1e-9) * plot_w

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:inherit">']
    parts.append(f'<text x="{left_pad}" y="24" font-size="15" font-weight="700" fill="#111827">{html.escape(title)}（对数横轴）</text>')
    for e in range(math.floor(lmin), math.ceil(lmax) + 1):
        for mult in (1, 2, 5):
            tv = mult * (10 ** e)
            if tv < vmin or tv > vmax:
                continue
            x = x_of(tv)
            parts.append(f'<line x1="{x:.1f}" y1="{top_pad-6}" x2="{x:.1f}" y2="{height-bottom_pad}" stroke="#e5e7eb" stroke-width="1"/>')
            lbl = f"{tv:g}" if tv < 10 else f"{tv:.0f}"
            parts.append(f'<text x="{x:.1f}" y="{height-bottom_pad+18}" font-size="10" fill="#6b7280" text-anchor="middle">{lbl}</text>')
    parts.append(f'<text x="{left_pad + plot_w/2:.0f}" y="{height-2}" font-size="11" fill="#6b7280" text-anchor="middle">耗时 ({html.escape(unit)})，log10 刻度</text>')
    for i, (label, val, col) in enumerate(items):
        y = top_pad + i * (bar_h + 8)
        w = max(2.0, x_of(val) - left_pad)
        parts.append(f'<text x="{left_pad-10}" y="{y+bar_h*0.7:.1f}" font-size="12" fill="#374151" text-anchor="end">{html.escape(label)}</text>')
        parts.append(f'<rect x="{left_pad}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" fill="{col}"><title>{html.escape(label)}: {val:.3f}{html.escape(unit)}</title></rect>')
        parts.append(f'<text x="{left_pad+w+6:.1f}" y="{y+bar_h*0.7:.1f}" font-size="11" fill="#111827">{val:.3f}{html.escape(unit)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def svg_line_series(title, series_list, ylabel, log_y=False, y_floor=1e-4, y_cap=None, hline=None, width=980, height=300):
    n_max = max((len(v) for _, v, _, _ in series_list), default=0)
    if n_max < 2:
        return "<p>暂无曲线数据</p>"
    left_pad, right_pad, top_pad, bottom_pad = 68, 24, 42, 42
    pw, ph = width - left_pad - right_pad, height - top_pad - bottom_pad
    all_vals = []
    for _, vals, _, _ in series_list:
        for v in vals:
            if v is not None and math.isfinite(float(v)):
                all_vals.append(max(float(v), y_floor) if log_y else float(v))
    if y_cap is not None:
        all_vals = [min(v, y_cap) for v in all_vals]
    if log_y:
        ymin = math.log10(max(y_floor, min(all_vals) * 0.8 if all_vals else y_floor))
        ymax = math.log10(y_cap if y_cap else (max(all_vals) * 1.5 if all_vals else 1.0))
    else:
        ymin = 0.0
        ymax = (y_cap if y_cap else (max(all_vals) * 1.15 if all_vals else 1.0))

    def xy(i, v):
        x = left_pad + i / max(n_max - 1, 1) * pw
        vv = max(float(v), y_floor) if log_y else float(v)
        if y_cap is not None:
            vv = min(vv, y_cap)
        if log_y:
            t = (math.log10(max(vv, y_floor)) - ymin) / max(ymax - ymin, 1e-9)
        else:
            t = (vv - ymin) / max(ymax - ymin, 1e-9)
        return x, top_pad + ph - t * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;font-family:inherit">']
    parts.append(f'<text x="{left_pad}" y="22" font-size="14" font-weight="700" fill="#111827">{html.escape(title)}</text>')
    for gi in range(6):
        t = gi / 5.0
        y = top_pad + ph - t * ph
        parts.append(f'<line x1="{left_pad}" y1="{y:.1f}" x2="{left_pad+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        if log_y:
            val = 10 ** (ymin + t * (ymax - ymin))
            lbl = f"{val:.1e}" if val < 0.01 or val >= 100 else f"{val:.2f}"
        else:
            val = ymin + t * (ymax - ymin)
            lbl = f"{val:.2f}" if val < 10 else f"{val:.1f}"
        parts.append(f'<text x="{left_pad-6}" y="{y+4:.1f}" font-size="10" fill="#6b7280" text-anchor="end">{lbl}</text>')
    parts.append(f'<text x="{left_pad-50}" y="{top_pad+ph/2:.0f}" font-size="11" fill="#6b7280" transform="rotate(-90 {left_pad-50} {top_pad+ph/2:.0f})" text-anchor="middle">{html.escape(ylabel)}</text>')
    parts.append(f'<text x="{left_pad+pw/2:.0f}" y="{height-6}" font-size="11" fill="#6b7280" text-anchor="middle">轨迹采样步索引 (100 Hz, dt=10 ms)</text>')
    if hline is not None:
        _, hx, hy = xy(0, hline[0])
        parts.append(f'<line x1="{left_pad}" y1="{hy:.1f}" x2="{left_pad+pw}" y2="{hy:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6 4"/>')
        parts.append(f'<text x="{left_pad+pw-6}" y="{hy-5:.1f}" font-size="11" fill="#dc2626" text-anchor="end">{html.escape(hline[1])}</text>')
    legend_x, legend_y = left_pad, height - 8
    for label, vals, col, dash in series_list:
        pts = []
        for i, v in enumerate(vals):
            if v is None or not math.isfinite(float(v)):
                continue
            x, y = xy(i, v)
            pts.append(f"{x:.1f},{y:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="1.7"{dash_attr}><title>{html.escape(label)}</title></polyline>')
    parts.append("</svg>")
    # 图例外置 HTML 便于换行
    legend_html = ["<div class='small' style='margin-top:4px'>"]
    for label, _, col, dash in series_list:
        style = f"background:{col}" if not dash else f"background:repeating-linear-gradient(90deg,{col} 0 4px,transparent 4px 7px)"
        legend_html.append(f"<span style='display:inline-block;margin-right:14px'><span style='display:inline-block;width:14px;height:4px;vertical-align:middle;{style}'></span> {html.escape(label)}</span>")
    legend_html.append("</div>")
    return "".join(parts) + "".join(legend_html)


CSS = """
:root { color-scheme: light; }
body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; margin: 0; background: #f8fafc; color: #1f2937; line-height: 1.62; }
.container { max-width: 1180px; margin: 0 auto; padding: 28px 24px 80px; }
header { background: linear-gradient(135deg, #0f172a, #1e3a8a); color: white; padding: 32px 28px; border-radius: 14px; margin-bottom: 24px; }
header h1 { margin: 0 0 8px; font-size: 26px; }
header p { margin: 4px 0; opacity: 0.88; font-size: 14px; }
section { background: white; border-radius: 12px; padding: 24px 26px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(15,23,42,0.06); }
h2 { font-size: 20px; margin: 0 0 14px; color: #0f172a; border-left: 4px solid #2563eb; padding-left: 10px; }
h3 { font-size: 16px; margin: 22px 0 8px; color: #1e293b; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin: 16px 0; }
.card { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }
.card .k { font-size: 12px; color: #64748b; word-break: break-all; }
.card .v { font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 4px; }
ul.findings li { margin-bottom: 8px; }
.table-wrap { overflow-x: auto; margin: 10px 0 16px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { padding: 7px 9px; border-bottom: 1px solid #e5e7eb; text-align: right; white-space: nowrap; }
th { background: #f1f5f9; color: #334155; font-weight: 600; }
td.mname, th:first-child { text-align: left; font-weight: 600; }
.heatmap td { border: 2px solid white; text-align: center; }
.note { background: #eff6ff; border-left: 4px solid #3b82f6; padding: 10px 14px; border-radius: 6px; font-size: 13.5px; margin: 12px 0; }
.warn { background: #fff7ed; border-left: 4px solid #f97316; padding: 10px 14px; border-radius: 6px; font-size: 13.5px; margin: 12px 0; }
.small { font-size: 12.5px; color: #64748b; }
code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; }
"""


def heat_table(row_labels, col_specs, cell_fn, note_fn=None):
    """col_specs: [(suite_key, short_label)]; cell_fn(r_key, suite_key, raw) -> (val, text, style)."""
    out = ['<div class="table-wrap"><table class="heatmap"><thead><tr><th>方法</th>']
    for _, label in col_specs:
        out.append(f"<th>{html.escape(label)}</th>")
    out.append("</tr></thead><tbody>")
    for r_label, r_key in row_labels:
        out.append(f'<tr><td class="mname" title="{html.escape(note_fn(r_key) if note_fn else "")}">{html.escape(r_label)}</td>')
        for s_key, _ in col_specs:
            val, text, style = cell_fn(r_key, s_key, False)
            out.append(f'<td style="{style or ""}">{html.escape(text)}</td>')
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def build_html(summary: dict, plot_npz_path: Path) -> str:
    cm = summary["environment"]["cases_meta"]
    fk_audit = summary["fk_audit"]
    ps = summary["point_summary"]
    notes = summary["method_notes"]
    init_times = summary["init_times"]
    wmeta = summary["workers_meta"]
    plot_npz = np.load(plot_npz_path) if plot_npz_path.exists() else None

    all_pt_methods = []
    for s in ps:
        for m in ps[s]:
            if m not in all_pt_methods:
                all_pt_methods.append(m)

    core_order = [
        "uf_single", "uf_sdk",
        "gs32_default", "gs32_seed1", "gs32_seed1_tight", "gs32_ms50_tight",
        "gs64_default", "gs64_seed1_tight",
        "ikpy_scipy", "ikpy_jax_f32", "ikpy_jax_f64",
    ]
    present_core = [m for m in core_order if any(m in ps[s] for s in ps)]
    suite_keys = [s for s in ("near_0p15", "medium_0p6", "cold_home", "near_limits", "singular_near", "out_of_reach") if s in ps]

    findings = []

    def get_pt(s, m, k):
        return ps.get(s, {}).get(m, {}).get(k)

    near_best = sorted(
        [(m, get_pt("near_0p15", m, "succ_strict_pct")) for m in all_pt_methods if get_pt("near_0p15", m, "succ_strict_pct") is not None],
        key=lambda kv: (-kv[1], kv[0]),
    )
    if near_best:
        findings.append("局部跟踪（±0.15 rad 种子噪声）严格精度（≤0.01 mm 且 ≤0.01°）成功率前四：" +
                        "、".join(f"{k}（{v:.1f}%）" for k, v in near_best[:4]) + "。")

    for sname, zh_short in [("cold_home", "固定 home 冷启动"), ("near_limits", "贴限位目标"), ("singular_near", "奇异邻域")]:
        row = [(m, get_pt(sname, m, "succ_repo_pct")) for m in all_pt_methods if get_pt(sname, m, "succ_repo_pct") is not None]
        if row:
            row.sort(key=lambda kv: -kv[1])
            findings.append(f"{zh_short}（1 mm / 0.5° 仓库验收口径）最高：{row[0][0]} 达 {row[0][1]:.1f}%，最低：{row[-1][0]} 为 {row[-1][1]:.1f}%。")

    dz_drop = []
    for r in summary.get("default_zero_seed", []):
        if r.get("home_seed_succ_repo_pct") is not None and r.get("zero_seed_succ_repo_pct") is not None:
            if abs(r["home_seed_succ_repo_pct"] - r["zero_seed_succ_repo_pct"]) > 0.5:
                dz_drop.append((r["method"], r["zero_seed_succ_repo_pct"], r["home_seed_succ_repo_pct"]))
    if dz_drop:
        findings.append("默认零种子 q=0 陷阱（xArm 6 在 q=0 处 s_min=0 严格奇异）：" +
                        "；".join(f"{m} 零种子 {z:.1f}% vs home 种子 {h:.1f}%" for m, z, h in dz_drop[:6]) + "。")

    oor = ps.get("out_of_reach", {})
    if oor:
        unsafe = [f"{m}（{d['unreach_unflagged_bad_solution_pct']:.1f}%）"
                  for m, d in oor.items()
                  if d.get("unreach_unflagged_bad_solution_pct") is not None and d["unreach_unflagged_bad_solution_pct"] > 50.0]
        if unsafe:
            findings.append("不可达目标上的“静默坏解”风险：" + "、".join(unsafe[:6]) +
                            " 会不带告警地返回超差关节角，调用方必须自行做外部残差检查或显式拦截警告/错误码。")

    # 轨迹亮点
    ts = summary.get("trajectory_summary", {})
    if ts:
        near_rows = []
        for m, d in ts.items():
            if "movel_near_sing_rmrc" in d:
                r = d["movel_near_sing_rmrc"]
                near_rows.append((m, r["track_ok_repo_pct"], r["branch_flip_gt_0p5rad"], r["overspeed_gt_3p14rad_s_pct"], r["max_step_jump_deg"]))
        flips = [m for m, _, flip, _, _ in near_rows if flip]
        if flips:
            findings.append("近奇异轨迹 movel_near_sing_rmrc（参考 min s_min≈4e-5）上检测到分支翻转（单步偏离参考分支 >0.5 rad）的方法：" +
                            "、".join(flips[:8]) + "——闭环自馈时即便是“成功收敛”也可能甩臂，需重点关注第 8 节的单步跳变与超速指标。")

    H = []
    H.append(f"<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'><title>XI1305 (xArm 6) IK 对比：ufactory-genesis vs ikpy</title><style>{CSS}</style></head><body><div class='container'>")
    H.append("<header><h1>XI1305（xArm 6，1305 硬件型号）逆运动学实测对比</h1>"
             "<p>对比对象：ufactory-genesis 纯 NumPy IK、Genesis 引擎原生 inverse_kinematics、ikpy（当前工作区 5.0 源码：SciPy 与 JAX/LM 后端）</p>")
    H.append(f"<p>统一模型：{html.escape(str(cm['urdf_path']))}（joint1..joint6，基系 link_base，目标末端 link6 法兰坐标系）｜ 评测环境：{html.escape(summary['environment']['machine_note'])}</p></header>")

    # 1 核心结论
    H.append("<section><h2>一、核心结论速览</h2><ul class='findings'>")
    for f in findings:
        H.append(f"<li>{html.escape(f)}</li>")
    H.append("</ul>")
    H.append("<div class='note'><b>阅读前必知：</b>“ufactory-genesis 的 IK”在本仓库中包含两条完全独立的求解路径："
             "① 纯 NumPy 的 <code>ArmController</code> / <code>solve_exact_ik</code>（xArm6 为阻尼 SE(3) Newton 迭代，不依赖 Genesis/Torch）；"
             "② Genesis 引擎原生 <code>robot.inverse_kinematics</code>（DLS + Cholesky + max_samples 随机重启重采样，支持多环境并行）。"
             "二者算法、默认容差和失败契约完全不同，因此本报告分开实测。同时本机为 <b>CPU-only（2 vCPU、无 GPU）</b>："
             "Genesis 在 GPU 上运行大规模多环境 RL 批量 IK 时的吞吐优势在本机 CPU 测试中无法体现，CPU 延迟数字不可直接外推到 GPU。</div>")
    H.append("</section>")

    # 2 算法对照
    H.append("<section><h2>二、算法机制与接口契约对照（源码级核对）</h2><div class='table-wrap'><table>"
             "<thead><tr><th>维度</th><th style='text-align:left'>ufactory 纯 NumPy（solve_exact_ik / ArmController）</th><th style='text-align:left'>Genesis 引擎原生 inverse_kinematics</th><th style='text-align:left'>ikpy（当前 5.0 工作区）</th></tr></thead><tbody>")
    algo_rows = [
        ("入口与定位", "ArmController.get_inverse_kinematics / solve_step / solve_exact_ik；纯 NumPy，无需 Genesis 场景", "RigidEntity.inverse_kinematics；仓库封装 solve_link6_ik / solve_home_ik；需构建 Genesis scene", "Chain.from_urdf_file + inverse_kinematics / inverse_kinematics_frame"),
        ("xArm6 算法", "6 自由度非球腕，不走闭式 Pieper（SPHERICAL_WRIST_ROBOTS 仅含 lite6/uf850）；阻尼 SE(3) Newton-Raphson：J^T(JJ^T+λI)^-1 e，位置误差(m)与 so3_log 旋转向量(rad)拼接", "阻尼最小二乘 Gauss-Newton，法方程 Cholesky 分解（自动选误差空间/关节空间较小者），旋转误差用四元数差转 rotvec", "backend='numpy'：scipy.optimize.least_squares（TRF 信赖域）；backend='jax'：自写 LM（Marquardt 阻尼 + 主动集边界处理），残差为 Δp(3)+旋转矩阵差(9)"),
        ("默认迭代与步长", "max_iterations=120，max_step_rad=0.15，damping=1e-6", "max_solver_iters=20，max_step_size=0.5 rad，damping=0.01（库强制 ≥1e-5，fp32 建议 ≥1e-3）", "SciPy 默认 ftol/xtol/gtol=1e-8；JAX LM max_iter=200，ftol/xtol=1e-12"),
        ("默认停止容差", "pos_tol=1e-7 m（0.1 µm），rot_tol=1e-5 rad（极严）", "pos_tol=5e-4 m（0.5 mm），rot_tol=5e-3 rad（0.286°）——默认容差比 uf 松约 5000 倍/500 倍", "无显式内部达标即停阈值，由优化器 tol 决定；事后默认 max_position_error=1e-4 m、max_orientation_error=1e-3 rad"),
        ("多起点/重采样", "cold_start_fallback=False 仅 1 个种子；True 时串行尝试 [seed, 固定姿态1, 固定姿态2, 限位中点]，首个达标者胜出", "max_samples=50 随机重启预算：未达容差则在限位内均匀随机重采样（确定性 hash），提前收敛即停；仅当位置范数与姿态范数都不变差才更新最优", "initial_position 可传多起点；numpy 后端串行循环，JAX 后端 vmap 一次并行算完所有起点，按残差范数排序取最小"),
        ("关节限位处理", "每步直接 clip 投影截断（无主动集冻结被截断关节），贴边界时可能微米级残差卡满 120 步", "积分时每步 clamp 到限位（respect_joint_limit=True），重采样也在限位内抽取", "SciPy TRF 带边界信赖域；JAX LM 有显式 active-set（顶着边界且梯度向外的关节从线性系统冻结）"),
        ("失败/不可达契约", "solve_exact_ik 抛 ValueError；get_inverse_kinematics 返回 (code=21, [])——fail-closed", "裸 API 永不因 IK 未收敛而抛错，返回 qpos_best；默认 return_error=False 时连残差也不返回！", "总是返回关节向量（可能是最近似解），未达阈值发 IKConvergenceWarning（warnings 可被忽略/过滤，非返回值契约）"),
        ("单位与姿态格式", "get_inverse_kinematics: [x_mm,y_mm,z_mm, roll,pitch,yaw(rad)]，T_tcp = T_flange @ T_offset；solve_exact_ik: 4x4 SE(3)（米）", "pos 为米，quat 为 [w, x, y, z]（wxyz），世界系；支持 local_point", "米 + 4x4 矩阵（或 target_position + 3x3 旋转矩阵，orientation_mode='all'）"),
        ("链长与返回值细节", "链对象 dof=6，返回 6 维 q", "init_qpos 为整机 n_qs 长度，返回 qpos 也为 n_qs 长度，需用 dofs_idx_local 提取臂关节", "链中包含开头 Base link 固定关节（tip='link6' 时 chain.joints 长度 7），initial_position 需传 7 维，用 chain.active_from_full(sol) 提取 6 个关节"),
        ("原生并行维度", "无批量并行接口（纯 Python/NumPy 串行）", "多环境维度并行：pos 可传 (n_envs, 3)，init_qpos 可传 (len(envs_idx), n_qs)——可把 B 个目标分发到 B 个环境，也可把同一目标配 K 个种子分发到 K 个环境做并行多起点", "公开 API 面向单链单目标或轨迹；多起点在 JAX 下是单目标 vmap 多起点；多独立目标原生只能 for 循环（可自行用其 lm_solve 做 vmap 扩展，见批量测试）"),
    ]
    for row in algo_rows:
        H.append(f"<tr><td class='mname' style='vertical-align:top'>{html.escape(row[0])}</td>" +
                 "".join(f"<td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(c)}</td>" for c in row[1:]) + "</tr>")
    H.append("</tbody></table></div>")
    H.append("<div class='warn'><b>代码级细节提醒（来自 ufactory_genesis 源码核对）：</b><br/>"
             "1. <code>ufactory/kinematics/genesis.py</code> 的 <code>solve_link6_ik</code> 默认只检查位置误差 <code>max_pos_err_m=2e-3</code>（2 mm），<b>不检查姿态误差</b>；仓库 <code>solve_home_ik</code> 则同时检查位置与姿态。<br/>"
             "2. URDF 中 <code>1.5708</code> 与精确 <code>π/2</code> 相差约 3.67 µrad，实测典型姿态下带来约 <b>0.0006 mm（0.6 µm）</b>位置偏差与约 0.007 mrad 姿态差异——纯模型对比时相互抵消，但拿神经网络训练/仿真 URDF 结果去对真实控制器 SDK FK 时会混入模型舍入误差。<br/>"
             "3. xArm6 的 joint6 原点有 <code>xyz=(0.076, 0.097, 0)</code> 偏置，不能套用球腕机器人“J5=0 即腕部奇异”的经验：实测 J5=0 偏离特定臂平面后 s_min 仍约 0.048，而 <b>q=全零是严格奇异点</b>（J1/J4/J6 轴平行共面退化，s_min=0）。</div>")
    H.append("</section>")

    # 3 模型一致性
    H.append("<section><h2>三、模型一致性、限位与公平性校验</h2><div class='cards'>")
    for k, v in fk_audit.items():
        if isinstance(v, (int, float)):
            H.append(f"<div class='card'><div class='k'>{html.escape(k)}</div><div class='v' style='font-size:16px'>{v:.3e}</div></div>")
    H.append("</div>")
    H.append("<p>结论：独立参考 URDF FK 与 ufactory 纯链 FK、ikpy 链 FK 完全一致（机器精度），Genesis 引擎 FK 与参考 FK 的差异量级如上，确保各求解器目标位姿严格等价。</p>")
    lo_deg, hi_deg = cm["lower_deg"], cm["upper_deg"]
    lim_rows = [f"<tr><td class='mname'>joint{j+1}</td><td>{lo_deg[j]:.3f}°</td><td>{hi_deg[j]:.3f}°</td><td>{cm['lower_rad'][j]:.5f}</td><td>{cm['upper_rad'][j]:.5f}</td></tr>" for j in range(6)]
    H.append("<div class='table-wrap'><table><thead><tr><th>关节</th><th>下限 (deg)</th><th>上限 (deg)</th><th>下限 (rad)</th><th>上限 (rad)</th></tr></thead><tbody>" + "".join(lim_rows) + "</tbody></table></div>")
    H.append(f"<p class='small'>不可达测试集：超出三角不等式理论半径上界（{cm['flange_max_radius_triangle_bound_m']:.4f} m）50 mm 与 200 mm 各 40 例（共 80 例），对任意关节角（含 mod 2π 多圈）均严格无解。成功判据除末端误差外均要求关节角不越出限位（越界容差 1e-6 rad）。</p>")
    H.append("</section>")

    # 4 点测试成功率
    col_specs = [(s, SUITES_SHORT[s]) for s in suite_keys]
    H.append("<section><h2>四、单目标可达精度与成功率总览（统一外部 FK 打分）</h2>")
    H.append("<p class='small'>全部评分均将求解器返回的 6 个关节角代入独立 URDF FK 重新计算位置与姿态误差，不使用任何求解器自报误差。若求解器抛错或返回非零错误码，记为未返回且所有成功率记为失败。</p>")

    def make_heat(value_key, title, desc):
        def cell(r_key, s_key, raw):
            v = ps.get(s_key, {}).get(r_key, {}).get(value_key)
            if raw:
                return v
            if v is None:
                return None, "—", None
            if s_key == "out_of_reach":
                return 0, f"{v:.1f}%", "background:#f3f4f6;color:#6b7280"
            return v, f"{v:.1f}%", rate_style(v)

        H.append(f"<h3>{html.escape(title)}</h3><p class='small'>{html.escape(desc)}</p>")
        H.append(heat_table([(m, m) for m in present_core], col_specs, cell, note_fn=lambda k: notes.get(k, "")))

    make_heat("succ_repo_pct", "4.1 仓库验收口径成功率：pos < 1.0 mm 且各轴 RPY 差 < 0.5°（热力表，越绿越高）",
              "对齐 ufactory/kinematics/validation.py 的 PASS_POS_MM=1.0、PASS_RPY_DEG=0.5（额外要求限位合规）。不可达列显示误差达标比例（数学上应为 0%，灰底）。")
    make_heat("succ_strict_pct", "4.2 高精度口径成功率：pos ≤ 0.01 mm (10 µm) 且姿态角 ≤ 0.01°（热力表）",
              "反映高精度装配/离线精密轨迹编译能力。注意 Genesis 默认停止容差（0.5 mm / 5 mrad）远松于此阈值，默认参数天然不会为此精度继续迭代。")

    # 明细表
    for sname in suite_keys:
        H.append(f"<h3>明细：{html.escape(SUITES_SHORT[sname])}（{html.escape(sname)}，N={ps[sname][next(iter(ps[sname]))]['n']}）</h3>")
        ms_list = [m for m in core_order if m in ps.get(sname, {})]
        rows_html = []
        for m in ms_list:
            d = ps[sname][m]
            cells = [
                f"{d['returned_pct']:.1f}%", f"{d['succ_repo_pct']:.1f}%", f"{d['succ_strict_pct']:.1f}%",
                fmt_sci(d["pe_mm_p50_ret"] * 1e-3 if d["pe_mm_p50_ret"] is not None else None, " m"),
                fmt(d["pe_mm_p50_ret"], 5, " mm"), fmt(d["pe_mm_p95_ret"], 4, " mm"),
                fmt(d["re_deg_p50_ret"], 5, "°"), fmt(d["re_deg_p95_ret"], 4, "°"),
                fmt(d["t_mean_ms"], 2, " ms"), fmt(d["t_p50_ms"], 3, " ms"), fmt(d["t_p95_ms"], 2, " ms"), fmt(d["t_max_ms"], 1, " ms"),
                fmt(d.get("dq_from_seed_max_p50_rad"), 3, " rad") if sname in ("near_0p15", "medium_0p6") else "—",
            ]
            rows_html.append(f"<tr><td class='mname'>{html.escape(m)}</td>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>返回率</th><th>成功率(1mm/0.5°)</th><th>成功率(0.01mm/0.01°)</th>"
                 "<th>pe p50</th><th>pe p50(mm)</th><th>pe p95(mm)</th><th>rot p50(°)</th><th>rot p95(°)</th><th>t mean</th><th>t p50</th><th>t p95</th><th>t max</th><th>|Δq|离seed p50</th></tr></thead><tbody>"
                 + "".join(rows_html) + "</tbody></table></div>")
    H.append("</section>")

    # 5 零种子
    if summary.get("default_zero_seed"):
        H.append("<section><h2>五、默认零种子 q=0 陷阱（冷启动全限位目标前 150 例）</h2>")
        H.append("<p>ikpy 不传 <code>initial_position</code> 时默认从全零开始；uf 的 <code>solve_exact_ik(seed_q_rad=None)</code> 默认也是 <code>np.zeros(6)</code>；Genesis 不传 <code>init_qpos</code> 时读取当前关节位置（URDF 初始状态为全零）。而 xArm6 的全零位形恰好是奇异位形（s_min = 0）。下表对比各方法用<b>各自默认零种子</b>与用<b>推荐非奇异 home 种子 [0, -0.5, 0, 0, 0.5, 0]</b> 的表现：</p>")
        rows = []
        for r in summary["default_zero_seed"]:
            rows.append("<tr>" + "".join([
                f"<td class='mname'>{html.escape(r['method'])}</td>",
                f"<td>{fmt(r['zero_seed_returned_pct'],1,'%')}</td>",
                f"<td style='{rate_style(r['zero_seed_succ_repo_pct'])}'>{fmt(r['zero_seed_succ_repo_pct'],1,'%')}</td>",
                f"<td>{fmt(r['zero_seed_succ_strict_pct'],1,'%')}</td>",
                f"<td>{fmt(r['home_seed_returned_pct'],1,'%')}</td>",
                f"<td style='{rate_style(r['home_seed_succ_repo_pct'])}'>{fmt(r['home_seed_succ_repo_pct'],1,'%')}</td>",
                f"<td>{fmt(r['home_seed_succ_strict_pct'],1,'%')}</td>",
            ]) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>零种子 返回率</th><th>零种子 成功(1mm/0.5°)</th><th>零种子 成功(严格)</th><th>home种子 返回率</th><th>home种子 成功(1mm/0.5°)</th><th>home种子 成功(严格)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></section>")

    # 6 耗时
    H.append("<section><h2>六、耗时、失败路径成本与冷启动开销</h2>")
    items = []
    for i, m in enumerate(present_core):
        d = ps.get("cold_home", {}).get(m)
        if d and d.get("t_p50_ms") is not None:
            items.append((f"{m} p50", d["t_p50_ms"], color_for(m, i)))
            items.append((f"{m} mean（含失败重试）", d["t_mean_ms"], "#94a3b8"))
    H.append(svg_hbar_log(items, "冷启动 home 目标单次 IK 稳态耗时：p50（彩色）与 mean（灰色，含失败重试代价）"))
    H.append("<p class='small'>mean 与 p50 的差距说明问题：局部迭代法在失败/不可达目标上会跑满迭代预算（或全部重启样本）才退出，因此 mean 和 p95/max 反映了“失败最坏路径”对实时控制周期的占用。</p>")

    H.append("<h3>初始化、编译与首次调用成本（一次性投入）</h3><div class='table-wrap'><table><thead><tr><th>方法</th><th>首次 IK（含编译）s</th><th>首次轨迹步（含编译）s</th></tr></thead><tbody>")
    seen_init = set()
    for tag, wm in sorted(wmeta.items()):
        for m in wm.get("init_times_s", {}):
            if m in seen_init:
                continue
            seen_init.add(m)
            info = wm["init_times_s"][m]
            H.append(f"<tr><td class='mname'>{html.escape(m)}</td><td>{fmt(info.get('first_ik_call_s_incl_compile'),3,' s')}</td><td>{fmt(info.get('traj_first_step_s_incl_compile'),3,' s')}</td></tr>")
    H.append("</tbody></table></div>")
    setup_bits = []
    for tag, wm in sorted(wmeta.items()):
        b = []
        if "model_setup_s" in wm:
            b.append(f"建模/场景构建 {wm['model_setup_s']:.3f} s")
        if "jax_cache_aot_init_s" in wm:
            b.append(f"JAX FK AOT 编译 {wm['jax_cache_aot_init_s']:.3f} s")
        if "batched_scene_n_envs64_setup_s" in wm:
            b.append(f"n_envs=64 批量场景构建 {wm['batched_scene_n_envs64_setup_s']:.2f} s")
        if b:
            setup_bits.append(f"{tag}: " + "，".join(b))
    if setup_bits:
        H.append(f"<p class='small'>{html.escape('；'.join(setup_bits))}</p>")
    H.append("</section>")

    # 7 多起点与分支
    if summary.get("multistart_summary"):
        H.append("<section><h2>七、相同起点集的多起点公平对比（cold_home 前 " + str(summary['multistart_summary'][0]['n']) + " 目标，K=10）</h2>")
        H.append("<p>所有方法面对<b>完全相同的 10 个起始关节向量</b>（第 1 个为 home 种子，后 9 个为全限位内均匀随机固定种子）。区分两件事：<b>best-of-K 覆盖率</b>（10 个解里至少有一个好解的比例，只考察起点集质量/搜索能力上限）与 <b>自身选出成功率</b>（各方法按自己的规则实际交给用户的那个解的精度）。</p>")
        rows = []
        for r in summary["multistart_summary"]:
            rows.append("<tr>" + "".join([
                f"<td class='mname' title='{html.escape(notes.get(r['method'], ''))}'>{html.escape(r['method'])}</td>",
                f"<td>{fmt(r['choice_succ_repo_pct'],1,'%')}</td>",
                f"<td style='{rate_style(r['best_of_k_succ_repo_pct'])}'>{fmt(r['best_of_k_succ_repo_pct'],1,'%')}</td>",
                f"<td>{fmt(r['choice_succ_strict_pct'],1,'%')}</td>",
                f"<td>{fmt(r['best_of_k_succ_strict_pct'],1,'%')}</td>",
                f"<td>{fmt(r['selection_gap_repo_pp'],1,' pp')}</td>",
                f"<td>{fmt(r['dq_home_l2_p50_rad'],3,' rad')}</td>",
                f"<td>{fmt(r['choice_t_mean_ms'],2,' ms')}</td>",
                f"<td>{fmt(r['choice_t_p50_ms'],2,' ms')}</td>",
                f"<td>{fmt(r['choice_t_p95_ms'],1,' ms')}</td>",
            ]) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>自选解成功(1mm/0.5°)</th><th>best-of-10 成功(1mm/0.5°)</th><th>自选解成功(严格)</th><th>best-of-10 成功(严格)</th><th>选择损失(pp)</th><th>解离home L2中位</th><th>t mean</th><th>t p50</th><th>t p95</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
        sref = summary.get("multistart_single_ref", {})
        if sref:
            s_txt = "；".join(f"{m}: {d['succ_repo_pct']:.1f}%（严格 {d['succ_strict_pct']:.1f}%）" for m, d in sref.items() if m in ("uf_single", "uf_sdk", "gs32_default", "gs32_seed1", "gs32_seed1_tight", "ikpy_scipy", "ikpy_jax_f32"))
            if s_txt:
                H.append(f"<p class='small'>同样这批目标上的单起点参照（无多起点）：{html.escape(s_txt)}</p>")
        H.append("<p class='small'>机制差异：uf 风格多起点顺序尝试并取“首个成功”；ikpy 原生多起点并行/串行算完所有起点后取“残差最小”的解（不保证离种子最近）；Genesis 并行多环境方案把 10 个起点放在 10 个 env 里同时迭代，再从 10 个结果中按自报误差挑选一个。候选池覆盖率相同/相近时，差距主要来自选择策略与迭代步数预算。</p>")

    if summary.get("branch_summary"):
        H.append("<h3>多解分支枚举能力（相同 16 个随机起点，mod 2π 去重合并多圈分支）</h3>")
        rows = []
        for r in summary["branch_summary"]:
            rows.append("<tr>" + "".join([
                f"<td class='mname'>{html.escape(r['method'])}</td>",
                f"<td>{fmt(r['distinct_branches_repo_tol_mean'],2)}</td>",
                f"<td>{fmt(r['distinct_branches_repo_tol_max'],0)}</td>",
                f"<td>{fmt(r['distinct_branches_strict_mean'],2)}</td>",
                f"<td>{fmt(r['found_ge_2_branches_repo_pct'],1,'%')}</td>",
                f"<td>{fmt(r['pool_t_mean_ms'],2,' ms')}</td>",
                f"<td>{fmt(r['branches_per_second'],2)}</td>",
            ]) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>平均分支数(仓库松精度口径)</th><th>单目标最多分支</th><th>平均分支数(严格精度口径)</th><th>找到≥2分支比例</th><th>起点池总耗时 mean</th><th>有效分支数/秒</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
        H.append("<p class='small'>注：分支数只统计通过统一外部 FK 精度检验且限位合规的候选解，并按 mod 2π 合并同一几何分支的多圈表示。“仓库松精度口径”指位置 &lt;1 mm、测地姿态误差 &lt;0.05°。</p></section>")

    # 8 轨迹
    if summary.get("trajectory_summary"):
        H.append("<section><h2>八、MoveL 连续轨迹闭环自馈测试（100 Hz，复刻仓库 trajectory/ik.py 自馈逻辑）</h2>")
        H.append("<p>每一步用上一解 <code>last_q</code> 作为下一步种子（<b>闭环自馈</b>，而非每步用真值作弊）。当求解器失败或被守护拦截时，模拟安全伺服<b>保持上一条位置指令</b>（记录为 solver_fail 步），跟踪误差按实际下发关节指令的 FK 计算。速度超限按 URDF 关节限速 <code>3.14 rad/s</code>（10 ms 对应每步 <code>0.0314 rad ≈ 1.8°</code>）判定。</p>")
        for tinfo in cm["trajectories"]:
            tname = tinfo["name"]
            H.append(f"<h3>轨迹：{html.escape(tname)}（tcp_offset_z={fmt(tinfo['tcp_mm_rpy'][2],1)} mm，参考 min s_min={tinfo['min_s_min_flange']:.2e}，参考单步最大 Δq={tinfo['max_ref_step_rad']:.4f} rad）</h3>")
            tsum = summary["trajectory_summary"]
            mlist = [m for m in sorted(tsum.keys()) if tname in tsum[m]]
            mlist.sort(key=lambda m: (core_order.index(m) if m in core_order else 50, m))
            rows = []
            for m in mlist:
                r = tsum[m][tname]
                rows.append("<tr>" + "".join([
                    f"<td class='mname' title='{html.escape(notes.get(m,''))}'>{html.escape(m)}</td>",
                    f"<td style='{rate_style(r['track_ok_repo_pct'])}'>{fmt(r['track_ok_repo_pct'],1,'%')}</td>",
                    f"<td>{fmt(r['track_ok_0p1mm_pct'],1,'%')}</td>",
                    f"<td>{fmt(r['solver_fail_pct'],1,'%')}</td>",
                    f"<td>{fmt(r['warn_or_approx_steps'],0)}</td>",
                    f"<td>{fmt(r['pe_mm_p50'],4,' mm')}</td>",
                    f"<td>{fmt(r['pe_mm_max'],2,' mm')}</td>",
                    f"<td>{fmt(r['overspeed_gt_3p14rad_s_pct'],1,'%')}</td>",
                    f"<td>{fmt(r['max_step_jump_deg'],2,'°')}</td>",
                    f"<td>{fmt(r['path_len_over_ref'],2,'x')}</td>",
                    f"<td>{'是' if r['branch_flip_gt_0p5rad'] else '否'}</td>",
                    f"<td>{fmt(r['tick_t_p95_ms'],2,' ms')}</td>",
                    f"<td>{fmt(r['tick_over_10ms_pct'],1,'%')}</td>",
                ]) + "</tr>")
            H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>跟踪达标(1mm/0.5°)</th><th>跟踪达标(0.1mm/0.05°)</th><th>求解失败/守护保持步</th><th>警告/近似DLS步数</th><th>pe p50</th><th>pe max</th><th>超速(&gt;3.14rad/s)步</th><th>单步最大跳变</th><th>关节路径膨胀</th><th>跳离参考分支(&gt;0.5rad)</th><th>单步t p95</th><th>超10ms预算</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")

            if plot_npz is not None and mlist and f"pe__{mlist[0]}" in plot_npz.files:
                want = [m for m in ("uf_single", "uf_sdk", "uf_approx", "gs32_default", "gs32_default_guard",
                                    "gs32_seed1_tight", "ikpy_scipy", "ikpy_scipy_guard", "ikpy_jax_f32",
                                    "ikpy_jax_f32_guard", "ikpy_jax_f64_guard") if m in mlist]
                ti_idx = [t["name"] for t in cm["trajectories"]].index(tname)
                # s_min 曲线
                smin_series = [("ref s_min", plot_npz["smin"][ti_idx].tolist(), "#334155", "")]
                H.append(svg_line_series(f"{tname} 参考路径雅可比最小奇异值 s_min（位置 m / 姿态 rad 混合雅可比）",
                                         smin_series, "s_min", log_y=True, y_floor=1e-6))
                pe_series, dq_series = [], []
                for i, m in enumerate(want[:9]):
                    col = color_for(m, i)
                    dash = "4 3" if m.endswith("guard") else ""
                    pe_series.append((m, plot_npz[f"pe__{m}"][ti_idx].tolist(), col, dash))
                    dq_series.append((m, plot_npz[f"dq__{m}"][ti_idx].tolist(), col, dash))
                H.append(svg_line_series(f"{tname} 闭环末端位置误差（mm，对数纵轴，超过 100 mm 截顶显示）",
                                         pe_series, "位置误差 (mm)", log_y=True, y_floor=1e-5, y_cap=100.0))
                H.append(svg_line_series(f"{tname} 单步关节最大增量（rad，红线为 3.14 rad/s 限速对应的 0.0314 rad/步）",
                                         dq_series, "单步 max|Δq| (rad)", log_y=False,
                                         hline=(0.0314, "硬件限速 0.0314 rad/步 (3.14 rad/s @100Hz)")))
        H.append("</section>")

    # 9 不可达安全契约
    if "out_of_reach" in ps and ps["out_of_reach"]:
        H.append("<section><h2>九、不可达目标的安全性：拒绝、告警与静默超差</h2>")
        H.append("<p>这 80 个目标在数学上严格无解。重点不是“误差有多大”，而是<b>调用者能否可靠地知道自己没解出来</b>。注意 Python 的 <code>warnings</code> 只是旁路提示，在生产代码中常被 <code>warnings.filterwarnings('ignore')</code> 或默认去重机制吞掉；只有显式异常/错误码返回值才构成函数调用契约的一部分。</p>")
        rows = []
        for m in core_order:
            if m not in ps["out_of_reach"]:
                continue
            d = ps["out_of_reach"][m]
            rows.append("<tr>" + "".join([
                f"<td class='mname' title='{html.escape(notes.get(m,''))}'>{html.escape(m)}</td>",
                f"<td>{fmt(d['unreach_returned_best_approx_pct'],1,'%')}</td>",
                f"<td>{fmt(d.get('unreach_explicit_reject_or_warn_pct'),1,'%')}</td>",
                f"<td>{fmt(d.get('unreach_unflagged_bad_solution_pct'),1,'%')}</td>",
                f"<td>{fmt(d['succ_repo_pct'],2,'%')}</td>",
                f"<td>{fmt(d['t_mean_ms'],2,' ms')}</td>",
                f"<td>{fmt(d['t_p95_ms'],2,' ms')}</td>",
                f"<td>{fmt(d['t_max_ms'],1,' ms')}</td>",
            ]) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>返回了数值解比例</th><th>显式拒绝/告警比例</th><th>无告警返回超差解(风险敞口)</th><th>精度达标(应≈0%)</th><th>耗时 mean</th><th>耗时 p95</th><th>耗时 max</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
        H.append("<div class='warn'><b>口径说明：</b><br/>"
                 "• uf 两方法：不可达时抛 ValueError 或返回 code=21，因此“显式拒绝/告警”靠<b>异常/错误码</b>完成，fail-closed。<br/>"
                 "• ikpy：总是返回最近似向量，依靠 <code>IKConvergenceWarning</code> 告警（默认阈值 1e-4 m / 1e-3 rad）。表中计入其收敛警告；若调用方过滤 warnings 且不自行调 <code>ikpy.target_errors</code> 检查，则所有返回解都会被静默采用。<br/>"
                 "• Genesis 裸 API：我们传了 <code>return_error=True</code>，“自报告警”指自报残差超过本次求解容差（默认 0.5mm/5mrad）。若按 Genesis 默认签名（<code>return_error=False</code>）调用，连自报残差都拿不到，裸 API 对不可达目标就是 <b>100% 静默返回 qpos_best</b>。</div>")
        H.append("</section>")

    # 10 批量吞吐
    if summary.get("batch_summary"):
        H.append("<section><h2>十、多目标批量吞吐（相同 64 个全限位目标 + 各自独立随机种子，CPU 2 核）</h2>")
        H.append("<p>RL 场景每步有大量不同目标需要同时求 IK。下面比较 Genesis 原生多环境单次调用与 ufactory/ikpy 串行循环（及额外给出的 ikpy LM 自定义 vmap 扩展）在 CPU 上的真实吞吐。</p>")
        rows = []
        for r in summary["batch_summary"]:
            rows.append("<tr>" + "".join([
                f"<td class='mname' title='{html.escape(notes.get(r['method'],''))}'>{html.escape(r['method'])}</td>",
                f"<td>{r['B']}</td>",
                f"<td>{fmt(r['batch_mean_ms'],2,' ms')}</td>",
                f"<td>{fmt(r['amortized_per_target_ms'],3,' ms')}</td>",
                f"<td>{fmt(r['throughput_targets_per_s'],0,' /s')}</td>",
                f"<td>{fmt(r.get('succ_repo_pct'),1,'%')}</td>",
                f"<td>{fmt(r.get('succ_strict_pct'),1,'%')}</td>",
            ]) + "</tr>")
        H.append("<div class='table-wrap'><table><thead><tr><th>方法</th><th>批量 B</th><th>整批耗时 mean</th><th>摊到每目标</th><th>吞吐(目标/s)</th><th>批内达标(1mm/0.5°)</th><th>批内达标(严格)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
        H.append("<p class='small'>注意：Genesis 默认容差（0.5mm/5mrad）与默认随机重启策略下批内“严格精度达标率”与“1mm 达标率”不同属预期现象；比较批内精度应同时参考第 4 节同口径结果。</p></section>")

    # 11 选型建议
    H.append("<section><h2>十一、按使用场景的选型建议</h2><div class='table-wrap'><table><thead><tr><th>使用场景</th><th style='text-align:left'>建议方案</th><th style='text-align:left'>原因与必须注意的事项</th></tr></thead><tbody>")
    recs = [
        ("单臂在线伺服 / MoveL 流式跟踪（有可靠上一帧种子）",
         "优先：uf 纯 NumPy solve_step（或 solve_exact_ik 给显式非奇异种子）+ 合理的 pos_tol（如 1e-6~1e-5 m 而非硬卡 1e-7 m）或开启 allow_approx_motion=True 处理近奇异；也可选 Genesis 收紧 tol 的单样本 IK 或 ikpy 配非奇异种子并拦截 IKConvergenceWarning",
         "纯 NumPy 无 JIT 预热、启动快（约 0.1 s 建模），但串行 Python 循环单次毫秒级且失败时最坏延迟较高；一定要处理奇异/边界下的跨支跳变（看第 8 节 branch_flip 与 max_step_jump）。"),
        ("冷启动 / 离线轨迹编译（要求尽量高成功率与多分支选择）",
         "ikpy JAX 多起点（initial_position 传当前关节+若干采样起点）或 Genesis 多环境/重启搜索；拿到多解后用 _inverse_kinematics_solutions_frame 或自建候选池按“离当前关节距离 + 避障 + 关节限位裕度”挑选",
         "单靠任何一家默认单起点从 home 或 q=0 冷启动解全工作空间随机目标，都会陷入局部极小或漏分支；best-of-K 覆盖率与自身选解成功率并不相同，工程上建议取候选池自行按关节位移代价筛选。"),
        ("多环境强化学习批量 IK（成百上千环境）",
         "在 GPU 上首选 Genesis 原生 inverse_kinematics 的多环境并行接口；若目标是获取监督标签再蒸馏策略，可离线用多起点高精度求解器（ikpy JAX 或 SciPy）生成标签",
         "Genesis 的 IK 内核编译在环境并行维度上，专为仿真并行环境设计（本报告 CPU 测试只有 2 核，体现不出 GPU 并行度）；ikpy 原生公开接口是单目标/多起点语义。"),
        ("实时安全敏感、绝不可下发错误关节角",
         "优先选显式错误契约（uf 异常 / code=21），若用 ikpy 必须 warnings.simplefilter('error', IKConvergenceWarning) 或外部重算 FK 残差；若用 Genesis 裸 IK 必须 return_error=True 并同时检查位置与姿态残差",
         "不可达集实测中，uf 是 fail-closed；ikpy 靠 warning 而非返回值契约；Genesis 裸 IK 默认连残差都不返回，且 ufactory_genesis 自带的 solve_link6_ik 封装只查位置 2 mm、不查姿态。"),
        ("装机真机精度验证（对比 SDK FK / 实机）",
         "统一使用同一套标定后的运动学参数与 TCP 偏置，并注意 URDF 中 1.5708 四舍五入与真机精确 π/2 几何的差异",
         "ufactory_genesis 支持 per-unit kinematics calibration 补偿与 TCP 偏置补偿，这是纯通用 URDF 库（ikpy）本身不内置的整机标定链路。"),
    ]
    for s, rec, why in recs:
        H.append(f"<tr><td class='mname' style='white-space:normal;vertical-align:top'>{html.escape(s)}</td><td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(rec)}</td><td style='text-align:left;white-space:normal;vertical-align:top'>{html.escape(why)}</td></tr>")
    H.append("</tbody></table></div></section>")

    # 12 复现说明
    H.append("<section><h2>十二、版本、随机种子与复现说明</h2><ul>")
    for tag, wm in sorted(wmeta.items()):
        v = wm.get("versions", {})
        v_str = ", ".join(f"{k}={val}" for k, val in v.items() if isinstance(val, (str, int, float, bool)))
        H.append(f"<li><code>{html.escape(tag)}</code>：{html.escape(v_str)}</li>")
    H.append("</ul>")
    H.append("<p>用例生成固定随机种子 <code>20261223</code>；Genesis IK 内核调用固定 <code>seed=12345</code>（内部计数器哈希重采样跨运行确定性可复现）。所有测试点/轨迹/多起点矩阵保存在 <code>cases.npz</code> 中，各求解器在独立子进程中运行避免 JAX/Torch/Genesis 全局状态互相干扰，且基准进程严格串行运行避免 CPU 抢占污染计时。</p>")
    H.append("</section>")
    H.append("</div></body></html>")
    return "".join(H)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="/workspace/xarm6_ik_benchmark/results")
    args = parser.parse_args()
    rd = Path(args.results_dir)
    summary = json.loads((rd / "summary.json").read_text(encoding="utf-8"))
    html_text = build_html(summary, rd / "plot_series.npz")
    (rd / "report.html").write_text(html_text, encoding="utf-8")
    print(f"Report written: {rd / 'report.html'} ({len(html_text)} bytes)")


if __name__ == "__main__":
    main()
