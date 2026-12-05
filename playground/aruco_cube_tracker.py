#!/usr/bin/env python3
"""Locate the ArUco cube on the A3 playground from a USB camera.

Uses mat markers (IDs 0–3) as a known board in the MuJoCo world frame, then
cube face markers (IDs 5–10) to estimate the free-joint cube pose.

Stabilization
-------------
- Auto-pick in-plane mat marker orientation (lowest board PnP RMSE).
- Prefer **top** face (ID 9) when visible.
- Evaluate both IPPE solutions; score by reprojection + continuity.
- EMA + jump gate to reject large discontinuous pose jumps.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from playground.generate_a3_playground_scene import layout_mm, page_to_mujoco
from playground.generate_a3_workspace import ARUCO_IDS, ARUCO_SIZE_MM, DICT_ID
from playground.generate_cube_template import CUBE_SIDE_MM, FACE_IDS, MARKER_MARGIN_MM

MAT_MARKER_SIZE_M = ARUCO_SIZE_MM / 1000.0
CUBE_HALF_M = CUBE_SIDE_MM / 2000.0
CUBE_MARKER_SIZE_M = (CUBE_SIDE_MM - 2.0 * MARKER_MARGIN_MM) / 1000.0
CUBE_FACE_IDS = set(FACE_IDS.values())
MAT_IDS = set(ARUCO_IDS)
TOP_ID = FACE_IDS["top"]

# Right-handed: marker Z = world +Z; marker X = one of ±X/±Y world.
# Correct printed in-plane rotation is chosen online by board RMSE.
def _z_up_Rs() -> list[np.ndarray]:
    out: list[np.ndarray] = []
    for x in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]):
        x = np.asarray(x, dtype=float)
        z = np.array([0.0, 0.0, 1.0])
        y = np.cross(z, x)
        out.append(np.column_stack([x, y, z]))
    return out


_MAT_R_CANDIDATES = _z_up_Rs()

# Columns = marker X,Y,Z in the cube frame (Z = outward normal).
_FACE_AXES_CUBE: dict[int, np.ndarray] = {
    FACE_IDS["front"]: np.column_stack(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    ),
    FACE_IDS["back"]: np.column_stack(
        [[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]
    ),
    FACE_IDS["right"]: np.column_stack(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    ),
    FACE_IDS["left"]: np.column_stack(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    ),
    FACE_IDS["top"]: np.column_stack(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    ),
    FACE_IDS["bottom"]: np.column_stack(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]
    ),
}


def marker_object_points(size_m: float) -> np.ndarray:
    h = size_m * 0.5
    return np.array(
        [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]],
        dtype=np.float64,
    )


# Logitech C270 K — DATASHEET-DERIVED only (not a chessboard calib).
# Logitech's page does NOT list an OpenCV matrix; only f and FOV:
#   https://support.logi.com/hc/en-us/articles/360023462093-Logitech-HD-Webcam-C270-Technical-Specifications
# Construction:
#   f_mm = 4.0          (Logitech "Focal Length")
#   pixel_mm = 0.0028   (2.8 µm — common C270 CMOS pitch; not on that page)
#   fx_at_1280 = f_mm / pixel_mm ≈ 1428.57
#   cx, cy = image center; distortion = 0
#   other widths: fx *= width/1280
C270_FX_AT_1280 = 4.0 / 0.0028  # ≈ 1428.57


def default_camera_matrix(width: int, height: int, fov_deg: float = 60.0) -> np.ndarray:
    """Pinhole K from horizontal FOV (degrees)."""
    f = 0.5 * width / np.tan(np.deg2rad(fov_deg) * 0.5)
    return np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def c270_camera_matrix(width: int, height: int) -> np.ndarray:
    """Build C270 K from datasheet f=4 mm and 2.8 µm pitch (see module comment)."""
    scale = float(width) / 1280.0
    f = C270_FX_AT_1280 * scale
    return np.array(
        [[f, 0.0, width * 0.5], [0.0, f, height * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def resolve_camera_matrix(
    width: int,
    height: int,
    *,
    model: str = "c270",
    fov_deg: float | None = None,
    camera_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Return (K, label). Explicit camera_matrix wins; else model preset / FOV."""
    if camera_matrix is not None:
        return np.asarray(camera_matrix, dtype=float), "custom"
    m = (model or "c270").strip().lower()
    if fov_deg is not None:
        return default_camera_matrix(width, height, fov_deg=float(fov_deg)), f"fov={fov_deg}"
    if m in ("c270", "logitech_c270", "logitech-c270"):
        return c270_camera_matrix(width, height), "c270"
    if m in ("fov", "generic"):
        return default_camera_matrix(width, height, fov_deg=60.0), "fov=60"
    raise SystemExit(f"Unknown camera model: {model!r} (try c270)")


def mat_marker_centers_world_m(z_m: float = 0.0016) -> dict[int, np.ndarray]:
    lay = layout_mm()
    origin = lay["page_cad"]
    out: dict[int, np.ndarray] = {}
    for _name, (px, py, mid) in lay["markers"].items():
        out[int(mid)] = np.array(
            page_to_mujoco(float(px), float(py), origin, z_m), dtype=float
        )
    return out


def rvec_tvec_to_R_t(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3))
    t = np.asarray(tvec, dtype=float).reshape(3)
    return R, t


def rot_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    tr = float(np.trace(R))
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w, x = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        y, z = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w, x = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        y, z = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w, x = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        y, z = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w, x = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        y, z = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=float)
    return q / np.linalg.norm(q)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    return (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)


def reprojection_rmse(
    obj: np.ndarray,
    img: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> float:
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = proj.reshape(-1, 2) - img.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(err * err, axis=1))))


@dataclass
class CubePose:
    pos_m: np.ndarray
    quat_wxyz: np.ndarray
    n_mat: int
    n_cube: int
    face_ids: tuple[int, ...]
    score: float = 0.0
    stamp_s: float = field(default_factory=time.perf_counter)


@dataclass
class _Cand:
    pos: np.ndarray
    quat: np.ndarray
    mid: int
    rmse: float
    score: float


class ArucoCubeTracker:
    """USB camera → cube freejoint pose in MuJoCo world.

    Vision runs on a **background thread** (``start_background``). The robot /
    MuJoCo control loop should only call ``latest_pose()`` — never ``read()`` —
    so camera latency cannot stall motor commands.
    """

    def __init__(
        self,
        camera: str | int = 5,
        *,
        width: int = 1280,
        height: int = 720,
        model: str = "c270",
        fov_deg: float | None = None,
        show: bool = False,
        camera_matrix: np.ndarray | None = None,
        dist_coeffs: np.ndarray | None = None,
        ema: float = 0.4,
        max_jump_m: float = 0.08,
        on_table: bool = True,
        background: bool = True,
    ) -> None:
        self.show = bool(show)
        self.ema = float(np.clip(ema, 0.05, 1.0))
        self.max_jump_m = float(max_jump_m)
        self.on_table = bool(on_table)
        self._centers_w = mat_marker_centers_world_m()
        self._mat_obj = marker_object_points(MAT_MARKER_SIZE_M)
        self._cube_obj = marker_object_points(CUBE_MARKER_SIZE_M)
        self._mat_R = _MAT_R_CANDIDATES[3]  # default; refined on first good board
        self._mat_R_locked = False
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(DICT_ID), params
        )

        src: str | int = int(camera) if isinstance(camera, str) and camera.isdigit() else camera
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera: {camera}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.cap.release()
            raise SystemExit(f"Camera opened but returned no frames: {camera}")
        h, w = frame.shape[:2]
        self.K, k_label = resolve_camera_matrix(
            w,
            h,
            model=model,
            fov_deg=fov_deg,
            camera_matrix=camera_matrix,
        )
        self.dist = (
            np.asarray(dist_coeffs, dtype=float).reshape(-1)
            if dist_coeffs is not None
            else np.zeros(5, dtype=float)
        )
        self._pose_lock = threading.Lock()
        self._last_pose: CubePose | None = None
        self._hold_frames = 0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        print(
            f"Camera {camera}: {w}x{h}  K={k_label} fx={self.K[0,0]:.1f}  "
            f"cube marker={CUBE_MARKER_SIZE_M*1000:.1f} mm  "
            f"mat={MAT_MARKER_SIZE_M*1000:.0f} mm  ema={self.ema}",
            flush=True,
        )
        if background:
            self.start_background()

    def start_background(self) -> None:
        """Start vision thread (idempotent). Control loops must use ``latest_pose``."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._vision_loop,
            name="aruco_cube_vision",
            daemon=True,
        )
        self._thread.start()
        print("ArUco vision thread started (independent of robot control).", flush=True)

    def stop_background(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _vision_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.read()
            except Exception as exc:
                print(f"vision thread error: {exc}", flush=True)
                time.sleep(0.05)

    def latest_pose(self, *, max_age_s: float | None = 0.75) -> CubePose | None:
        """Non-blocking: last pose from the vision thread (or None if stale/missing)."""
        with self._pose_lock:
            pose = self._last_pose
            if pose is None:
                return None
            # Return a shallow copy so callers can use arrays safely.
            out = CubePose(
                pos_m=pose.pos_m.copy(),
                quat_wxyz=pose.quat_wxyz.copy(),
                n_mat=pose.n_mat,
                n_cube=pose.n_cube,
                face_ids=pose.face_ids,
                score=pose.score,
                stamp_s=pose.stamp_s,
            )
        if max_age_s is not None and (time.perf_counter() - out.stamp_s) > max_age_s:
            return None
        return out

    def close(self) -> None:
        self.stop_background()
        self.cap.release()
        if self.show:
            try:
                cv2.destroyWindow("aruco_cube")
            except Exception:
                pass

    def __enter__(self) -> ArucoCubeTracker:
        if self._thread is None or not self._thread.is_alive():
            self.start_background()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _board_points(
        self, ids: np.ndarray, corners: list, R_wm: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        obj_pts: list[np.ndarray] = []
        img_pts: list[np.ndarray] = []
        for i, mid in enumerate(ids.reshape(-1)):
            mid = int(mid)
            if mid not in self._centers_w:
                continue
            c = self._centers_w[mid]
            obj_pts.append((R_wm @ self._mat_obj.T).T + c)
            img_pts.append(corners[i].reshape(4, 2))
        if len(obj_pts) < 2:
            return None
        return np.vstack(obj_pts).astype(np.float64), np.vstack(img_pts).astype(np.float64)

    def _solve_board(
        self, obj: np.ndarray, img: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        ok, rvec, tvec = cv2.solvePnP(
            obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, self.K, self.dist, rvec, tvec)
        rmse = reprojection_rmse(obj, img, rvec, tvec, self.K, self.dist)
        R, t = rvec_tvec_to_R_t(rvec, tvec)
        return R, t, rmse

    def _estimate_T_cam_world(
        self, ids: np.ndarray, corners: list
    ) -> tuple[np.ndarray, np.ndarray, float] | None:
        if not self._mat_R_locked:
            best = None
            for R_wm in _MAT_R_CANDIDATES:
                pts = self._board_points(ids, corners, R_wm)
                if pts is None:
                    continue
                sol = self._solve_board(*pts)
                if sol is None:
                    continue
                R, t, rmse = sol
                cam_w = -R.T @ t
                # Prefer solutions with the camera above the table.
                score = rmse + (0.0 if cam_w[2] > 0.12 else 50.0)
                if best is None or score < best[0]:
                    best = (score, rmse, R_wm, R, t)
            if best is None:
                return None
            _score, rmse, R_wm, R, t = best
            self._mat_R = R_wm
            if rmse < 8.0 and float((-R.T @ t)[2]) > 0.12:
                self._mat_R_locked = True
                print(
                    f"Locked mat marker orientation (board RMSE={rmse:.2f} px, "
                    f"cam_z={(-R.T @ t)[2]:.2f} m)",
                    flush=True,
                )
            return R, t, rmse

        pts = self._board_points(ids, corners, self._mat_R)
        if pts is None:
            return None
        return self._solve_board(*pts)

    def _face_candidates(
        self,
        mid: int,
        corner: np.ndarray,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
    ) -> list[_Cand]:
        axes = _FACE_AXES_CUBE.get(int(mid))
        if axes is None:
            return []
        img = corner.reshape(4, 2).astype(np.float64)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            self._cube_obj, img, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok or not rvecs:
            return []

        out: list[_Cand] = []
        for rvec, tvec in zip(rvecs, tvecs):
            rmse = reprojection_rmse(
                self._cube_obj, img, rvec, tvec, self.K, self.dist
            )
            R_cam_m, t_cam_m = rvec_tvec_to_R_t(rvec, tvec)
            if float(t_cam_m[2]) <= 0.05:
                continue
            # Facing camera: marker Z has negative cam-Z component.
            if float(R_cam_m[2, 2]) > 0.25:
                continue

            R_cam_cube = R_cam_m @ axes.T
            t_cam_cube = t_cam_m - R_cam_cube @ (axes[:, 2] * CUBE_HALF_M)
            R_w = R_wc @ R_cam_cube
            t_w = R_wc @ t_cam_cube + t_wc
            t_w = t_w.copy()
            if self.on_table:
                t_w[2] = CUBE_HALF_M

            # Soft workspace (A3); keep a margin so we don't drop valid edge poses.
            if not (-0.05 <= float(t_w[0]) <= 0.40 and abs(float(t_w[1])) <= 0.28):
                continue

            score = rmse
            if mid == TOP_ID:
                score -= 3.0
            if self._last_pose is not None:
                score += 25.0 * float(np.linalg.norm(t_w[:2] - self._last_pose.pos_m[:2]))
            out.append(
                _Cand(pos=t_w, quat=rot_to_quat_wxyz(R_w), mid=int(mid), rmse=rmse, score=score)
            )
        return out

    def _smooth(self, raw: CubePose) -> CubePose:
        if self._last_pose is None:
            return raw
        jump = float(np.linalg.norm(raw.pos_m[:2] - self._last_pose.pos_m[:2]))
        if jump > self.max_jump_m:
            self._hold_frames += 1
            if self._hold_frames < 5:
                return self._last_pose
            self._hold_frames = 0
        else:
            self._hold_frames = 0

        a = self.ema
        pos = (1.0 - a) * self._last_pose.pos_m + a * raw.pos_m
        if self.on_table:
            pos = pos.copy()
            pos[2] = CUBE_HALF_M
        quat = quat_slerp(self._last_pose.quat_wxyz, raw.quat_wxyz, a)
        return CubePose(
            pos_m=pos,
            quat_wxyz=quat,
            n_mat=raw.n_mat,
            n_cube=raw.n_cube,
            face_ids=raw.face_ids,
            score=raw.score,
        )

    def read(self) -> CubePose | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self._last_pose

        corners, ids, _rej = self._detector.detectMarkers(frame)
        if ids is None or len(ids) == 0:
            if self.show:
                self._show(frame, None, [], None)
            return self._last_pose

        ids = ids.reshape(-1)
        Tw = self._estimate_T_cam_world(ids, corners)
        mat_seen = [int(i) for i in ids if int(i) in MAT_IDS]
        if Tw is None:
            if self.show:
                self._show(frame, ids, corners, None)
            return self._last_pose

        R_cw, t_cw, mat_rmse = Tw
        if mat_rmse > 25.0:
            if self.show:
                self._show(frame, ids, corners, self._last_pose)
            return self._last_pose

        R_wc = R_cw.T
        t_wc = -R_wc @ t_cw

        id_set = {int(x) for x in ids}
        prefer_top = TOP_ID in id_set
        cands: list[_Cand] = []
        for i, mid in enumerate(ids):
            mid = int(mid)
            if mid not in CUBE_FACE_IDS:
                continue
            if prefer_top and mid != TOP_ID:
                continue
            cands.extend(self._face_candidates(mid, corners[i], R_wc, t_wc))

        if not cands:
            if self.show:
                self._show(frame, ids, corners, self._last_pose)
            return self._last_pose

        best = min(cands, key=lambda c: c.score)
        raw = CubePose(
            pos_m=best.pos,
            quat_wxyz=best.quat,
            n_mat=len(mat_seen),
            n_cube=len({c.mid for c in cands}),
            face_ids=(best.mid,),
            score=best.score,
        )
        pose = self._smooth(raw)
        pose.stamp_s = time.perf_counter()
        with self._pose_lock:
            self._last_pose = pose
        if self.show:
            self._show(frame, ids, corners, pose)
        return pose

    def _show(
        self,
        frame: np.ndarray,
        ids: np.ndarray | None,
        corners: list,
        pose: CubePose | None,
    ) -> None:
        vis = frame.copy()
        if ids is not None and len(corners):
            cv2.aruco.drawDetectedMarkers(vis, corners, ids.reshape(-1, 1))
        if pose is not None:
            p = pose.pos_m
            label = (
                f"mat={pose.n_mat} face={pose.face_ids}  "
                f"xyz=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})"
            )
        else:
            label = "no cube pose"
        cv2.putText(
            vis, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2
        )
        try:
            cv2.imshow("aruco_cube", vis)
            cv2.waitKey(1)
        except cv2.error:
            pass


def parse_camera_arg(value: str) -> str | int:
    p = Path(value)
    if value.isdigit():
        return int(value)
    if p.exists() or value.startswith("/dev/"):
        return str(p) if p.exists() else value
    return value
