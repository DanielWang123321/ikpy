"""公共几何工具与独立 URDF 参考正运动学（仅依赖标准库 + NumPy）。

所有 IK 结果统一由这里的参考模型重新计算误差，不采用各求解器自报误差作为评分依据。
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF 固定轴 RPY 约定：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)。"""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def matrix_rpy(r: np.ndarray) -> tuple[float, float, float]:
    """Rz(yaw) @ Ry(pitch) @ Rx(roll) 的逆分解（处理万向锁）。"""
    r = np.asarray(r, dtype=np.float64)
    cos_pitch = math.hypot(float(r[0, 0]), float(r[1, 0]))
    pitch = math.atan2(-float(r[2, 0]), cos_pitch)
    if cos_pitch > 1e-9:
        return math.atan2(float(r[2, 1]), float(r[2, 2])), pitch, math.atan2(float(r[1, 0]), float(r[0, 0]))
    return math.atan2(-float(r[1, 2]), float(r[1, 1])), pitch, 0.0


def axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def so3_angle(r_target: np.ndarray, r_actual: np.ndarray) -> float:
    """两姿态间的测地角误差（rad），用 atan2 避免小角度 arccos 灾难性抵消。"""
    rel = np.asarray(r_target, dtype=np.float64) @ np.asarray(r_actual, dtype=np.float64).T
    s_vec = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]], dtype=np.float64)
    sin_theta = 0.5 * float(np.linalg.norm(s_vec))
    cos_theta = 0.5 * (float(np.trace(rel)) - 1.0)
    return float(math.atan2(sin_theta, cos_theta))


def so3_log(r: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射，返回旋转向量（rad）。"""
    theta = so3_angle(np.eye(3), r)
    rel = np.asarray(r, dtype=np.float64)
    if theta < 1e-12:
        return 0.5 * np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
    if math.pi - theta < 1e-5:
        diag = np.maximum(0.5 * (np.diag(rel) + 1.0), 0.0)
        idx = int(np.argmax(diag))
        axis = np.zeros(3)
        axis[idx] = math.sqrt(float(diag[idx]))
        for j in range(3):
            if j != idx:
                axis[j] = 0.5 * float(rel[idx, j] + rel[j, idx]) / max(2.0 * axis[idx], 1e-30)
        nrm = float(np.linalg.norm(axis))
        axis = axis / nrm if nrm > 1e-12 else np.array([1.0, 0.0, 0.0])
        vee = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]])
        if float(np.dot(axis, vee)) < 0.0:
            axis = -axis
        return axis * theta
    vee = np.array([rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]], dtype=np.float64)
    return vee * (0.5 * theta / math.sin(theta))


def slerp_rotation(r0: np.ndarray, r1: np.ndarray, alpha: float) -> np.ndarray:
    if alpha <= 0.0:
        return np.asarray(r0, dtype=np.float64).copy()
    if alpha >= 1.0:
        return np.asarray(r1, dtype=np.float64).copy()
    omega = so3_log(np.asarray(r0, dtype=np.float64).T @ np.asarray(r1, dtype=np.float64))
    theta = float(np.linalg.norm(omega))
    if theta < 1e-15:
        return np.asarray(r0, dtype=np.float64).copy()
    return np.asarray(r0) @ axis_angle_matrix(omega / theta, theta * float(alpha))


def rot_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 -> 单位四元数 [w, x, y, z]（Genesis 约定）。"""
    r = np.asarray(r, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(1.0 + float(r[0, 0] - r[1, 1] - r[2, 2]), 0.0)) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(max(1.0 + float(r[1, 1] - r[0, 0] - r[2, 2]), 0.0)) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + float(r[2, 2] - r[0, 0] - r[1, 1]), 0.0)) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[0] < 0.0:
        q = -q
    return q


def quat_wxyz_to_rot(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def se3_from_xyz_rpy(xyz, rpy) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rpy_matrix(*[float(v) for v in rpy])
    t[:3, 3] = np.asarray(xyz, dtype=np.float64)
    return t


def tcp_offset_matrix(tcp_mm_rpy) -> np.ndarray:
    """[x_mm, y_mm, z_mm, roll, pitch, yaw(rad)] -> 法兰到 TCP 的 4x4 齐次变换（米）。"""
    arr = np.asarray(tcp_mm_rpy, dtype=np.float64).reshape(6)
    return se3_from_xyz_rpy(arr[:3] * 1e-3, arr[3:])


def se3_to_mm_rpy(t: np.ndarray) -> np.ndarray:
    r, p, y = matrix_rpy(np.asarray(t)[:3, :3])
    return np.array([t[0, 3] * 1000.0, t[1, 3] * 1000.0, t[2, 3] * 1000.0, r, p, y], dtype=np.float64)


def mm_rpy_to_se3(pose_mm_rpy) -> np.ndarray:
    arr = np.asarray(pose_mm_rpy, dtype=np.float64).reshape(6)
    return se3_from_xyz_rpy(arr[:3] * 1e-3, arr[3:])


def so3_log_batch(r: np.ndarray) -> np.ndarray:
    """批量 SO(3) 对数映射，r 形状 (K, 3, 3)，返回 (K, 3)。"""
    r = np.asarray(r, dtype=np.float64)
    cos_theta = np.clip((np.trace(r, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    vee = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], axis=1)
    sin_theta = np.sin(theta)
    scale = np.where(sin_theta > 1e-8, theta / np.maximum(sin_theta, 1e-30), 0.5)
    out = vee * scale[:, None]
    small = theta < 1e-4
    out[small] = 0.5 * vee[small]
    near_pi = theta > (math.pi - 1e-4)
    for idx in np.flatnonzero(near_pi):
        out[idx] = so3_log(r[idx])
    return out


class ReferenceKinematics:
    """直接从 URDF XML 解析 base -> tip 关节链的独立参考正运动学与几何雅可比。"""

    def __init__(self, urdf_path: str, base: str = "link_base", tip: str = "link6"):
        self.urdf_path = str(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        parent_of = {}
        children_of = {}
        for j in root.findall("joint"):
            p = j.find("parent").get("link")
            c = j.find("child").get("link")
            parent_of[c] = (p, j)
            children_of.setdefault(p, []).append(c)

        queue = [(base, [])]
        visited = {base}
        found_path = None
        while queue:
            node, acc = queue.pop(0)
            if node == tip:
                found_path = acc
                break
            for child in children_of.get(node, []):
                if child not in visited:
                    visited.add(child)
                    _, j = parent_of[child]
                    queue.append((child, acc + [j]))
        if found_path is None:
            raise ValueError(f"URDF 中找不到从 {base} 到 {tip} 的关节路径")

        self.joint_names = []
        self.origins = []
        self.axes = []
        self.is_revolute = []
        lo_list, hi_list = [], []
        for j in found_path:
            jtype = j.get("type")
            origin = j.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            self.origins.append(se3_from_xyz_rpy(xyz, rpy))
            self.is_revolute.append(jtype in ("revolute", "continuous"))
            self.joint_names.append(j.get("name"))
            if jtype in ("revolute", "continuous"):
                ax = j.find("axis")
                axis = np.array([float(v) for v in (ax.get("xyz", "0 0 1") if ax is not None else "0 0 1").split()])
                axis = axis / np.linalg.norm(axis)
                self.axes.append(axis)
                lim = j.find("limit")
                lo_list.append(float(lim.get("lower", "-3.14159265")))
                hi_list.append(float(lim.get("upper", "3.14159265")))
            else:
                self.axes.append(np.array([0.0, 0.0, 1.0]))
        self.lower = np.array(lo_list, dtype=np.float64)
        self.upper = np.array(hi_list, dtype=np.float64)
        self.n_dof = len(lo_list)
        self.base_link = base
        self.tip_link = tip
        self._R_orig = [o[:3, :3].copy() for o in self.origins]
        self._t_orig = [o[:3, 3].copy() for o in self.origins]
        self._K = []
        self._K2 = []
        self._I3 = np.eye(3)
        for ax in self.axes:
            kx = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
            self._K.append(kx)
            self._K2.append(kx @ kx)

    def _rot_step(self, idx: int, angle: float) -> np.ndarray:
        s = math.sin(angle)
        c1 = 1.0 - math.cos(angle)
        k, k2 = self._K[idx], self._K2[idx]
        r = self._I3.copy()
        r += s * k
        r += c1 * k2
        return r

    def fk(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        r_tot = self._I3.copy()
        p_tot = np.zeros(3, dtype=np.float64)
        iq = 0
        for idx, (r0, t0, is_rev) in enumerate(zip(self._R_orig, self._t_orig, self.is_revolute)):
            p_tot = p_tot + r_tot @ t0
            r_tot = r_tot @ r0
            if is_rev:
                r_tot = r_tot @ self._rot_step(idx, float(q[iq]))
                iq += 1
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = r_tot
        pose[:3, 3] = p_tot
        return pose

    def jacobian(self, q) -> np.ndarray:
        """基坐标系（与末端原点重合的世界对齐系）下的 6x6 几何雅可比 [v_m; w_rad]。"""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        n = self.n_dof
        jp = np.empty((n, 3))
        za = np.empty((n, 3))
        r_tot = self._I3.copy()
        p_tot = np.zeros(3, dtype=np.float64)
        iq = 0
        for idx, (r0, t0, ax, is_rev) in enumerate(zip(self._R_orig, self._t_orig, self.axes, self.is_revolute)):
            p_tot = p_tot + r_tot @ t0
            r_tot = r_tot @ r0
            if is_rev:
                jp[iq] = p_tot
                za[iq] = r_tot @ ax
                r_tot = r_tot @ self._rot_step(idx, float(q[iq]))
                iq += 1
        jac = np.empty((6, n), dtype=np.float64)
        for i in range(n):
            jac[:3, i] = np.cross(za[i], p_tot - jp[i])
            jac[3:, i] = za[i]
        return jac

    def fk_and_jacobian_batch(self, q_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q_batch = np.asarray(q_batch, dtype=np.float64)
        poses = np.empty((len(q_batch), 4, 4), dtype=np.float64)
        jacs = np.empty((len(q_batch), 6, self.n_dof), dtype=np.float64)
        for i, q in enumerate(q_batch):
            poses[i] = self.fk(q)
            jacs[i] = self.jacobian(q)
        return poses, jacs

    def sigma_min(self, q) -> float:
        return float(np.min(np.linalg.svd(self.jacobian(q), compute_uv=False)))

    def max_flange_radius_bound(self) -> float:
        """由三角不等式给出的末端原点到基座原点距离的严格上界（米）。"""
        total = 0.0
        for orig, is_rev in zip(self.origins, self.is_revolute):
            if is_rev:
                total += float(np.linalg.norm(orig[:3, 3]))
        return total
