"""Math analysis of YOLO-pose keypoints for the "dangerous movement" system.

Based on Diffendaffer et al. (2023), "The Clinician's Guide to Baseball
Pitching Biomechanics", Sports Health 15(2):274-281 (PMID 35465789).

This module does NOT call the model. The model only outputs 17 COCO
keypoints per detected person per frame.  Everything below is plain numpy
math on top of those keypoints.

COCO keypoints (Ultralytics order):
  0  nose          1  l_eye        2  r_eye       3  l_ear      4  r_ear
  5  l_shoulder    6  r_shoulder  7  l_elbow     8  r_elbow
  9  l_wrist      10 r_wrist     11 l_hip       12 r_hip
  13 l_knee       14 r_knee      15 l_ankle     16 r_ankle
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np

KEYPOINT_NAMES = [
    "nose", "l_eye", "r_eye", "l_ear", "r_ear",
    "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
    "l_wrist", "r_wrist", "l_hip", "r_hip",
    "l_knee", "r_knee", "l_ankle", "r_ankle",
]
KP = {n: i for i, n in enumerate(KEYPOINT_NAMES)}
L_ANKLE, R_ANKLE = KP["l_ankle"], KP["r_ankle"]
L_KNEE, R_KNEE = KP["l_knee"], KP["r_knee"]
L_HIP, R_HIP = KP["l_hip"], KP["r_hip"]
L_SHO, R_SHO = KP["l_shoulder"], KP["r_shoulder"]
L_ELB, R_ELB = KP["l_elbow"], KP["r_elbow"]
L_WR, R_WR = KP["l_wrist"], KP["r_wrist"]
NOSE = KP["nose"]


# ---------------------------------------------------------------------------
# Per-frame person selection
# ---------------------------------------------------------------------------

def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    area_a = max(0.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(0.0, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def pick_person(result, prev_box: Optional[np.ndarray] = None,
                frame_w: Optional[int] = None, frame_h: Optional[int] = None):
    """Choose target player. Score = 0.6 * mean_keypoint_conf + 0.4 * centeredness.

    Locked to most-confident AND most-centered, with IoU continuity so we
    keep tracking the same person across frames.
    """
    boxes = result.boxes
    kpts = result.keypoints
    if boxes is None or kpts is None or len(boxes) == 0:
        return None

    boxes_np = boxes.xyxy.cpu().numpy()
    kpts_np = kpts.data.cpu().numpy()
    confs = kpts_np[..., 2].mean(axis=1)

    if frame_w and frame_h:
        cx_img, cy_img = frame_w / 2.0, frame_h / 2.0
        max_d = float(np.hypot(cx_img, cy_img)) or 1.0
        box_cx = (boxes_np[:, 0] + boxes_np[:, 2]) / 2.0
        box_cy = (boxes_np[:, 1] + boxes_np[:, 3]) / 2.0
        d = np.hypot(box_cx - cx_img, box_cy - cy_img)
        centeredness = 1.0 - np.clip(d / max_d, 0.0, 1.0)
        score = 0.6 * confs + 0.4 * centeredness
    else:
        score = confs

    if prev_box is not None:
        ious = np.array([_iou(b, prev_box) for b in boxes_np])
        match = np.where(ious > 0.3)[0]
        if match.size:
            return kpts_np[int(match[np.argmax(score[match])])], boxes_np[int(match[np.argmax(score[match])])], float(confs[int(match[np.argmax(score[match])])])
        i = int(np.argmax(score))
    else:
        i = int(np.argmax(score))
    return kpts_np[i], boxes_np[i], float(confs[i])


# ---------------------------------------------------------------------------
# Math helpers
# ---------------------------------------------------------------------------

def smooth(y: np.ndarray, w: int = 5) -> np.ndarray:
    if y.size <= w:
        return y
    kernel = np.ones(w) / w
    return np.convolve(y, kernel, mode="same")


def velocity(y: np.ndarray, dt: float) -> np.ndarray:
    if y.size < 2:
        return np.zeros_like(y)
    return np.gradient(y, dt)


def angle_2d(a, b, c) -> Optional[float]:
    """Angle at b (in degrees) for points a-b-c."""
    a, b, c = np.asarray(a, float), np.asarray(b, float), np.asarray(c, float)
    ba = a - b
    bc = c - b
    nb = np.linalg.norm(ba) * np.linalg.norm(bc)
    if nb == 0:
        return None
    cos = np.dot(ba, bc) / nb
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def safe_xy(kpts_frame, idx) -> Optional[tuple[float, float]]:
    if kpts_frame is None:
        return None
    x, y, conf = kpts_frame[idx]
    if conf < 0.3 or not np.isfinite(x) or not np.isfinite(y):
        return None
    return float(x), float(y)


def mid(a_xy, b_xy):
    if a_xy is None or b_xy is None:
        return None
    return ((a_xy[0] + b_xy[0]) / 2.0, (a_xy[1] + b_xy[1]) / 2.0)


# ---------------------------------------------------------------------------
# View auto-detection
# ---------------------------------------------------------------------------

def detect_view(kpts: np.ndarray) -> str:
    """Return 'side' or 'front' (or 'unknown').

    Side view → shoulders seen roughly along the line of sight, so the
    left-right shoulder spread is small; knees are also roughly stacked.
    Front view → large shoulder lateral spread.
    """
    T = kpts.shape[0]
    sho_spreads, knee_spreads = [], []
    for t in range(T):
        ls = safe_xy(kpts[t], L_SHO)
        rs = safe_xy(kpts[t], R_SHO)
        lk = safe_xy(kpts[t], L_KNEE)
        rk = safe_xy(kpts[t], R_KNEE)
        if ls and rs:
            sho_spreads.append(abs(ls[0] - rs[0]))
        if lk and rk:
            knee_spreads.append(abs(lk[0] - rk[0]))
    if not sho_spreads:
        return "unknown"
    sho_mean = float(np.mean(sho_spreads))
    knee_mean = float(np.mean(knee_spreads)) if knee_spreads else 0.0
    # front view: shoulders spread >> knees (player square-on)
    if sho_mean > 1.5 * knee_mean and sho_mean > 0.15 * (kpts.shape[0] and 1):
        # need a positive shoulder spread to be confident front
        return "front"
    return "side"


# ---------------------------------------------------------------------------
# Event detection
# ---------------------------------------------------------------------------

def detect_plant_frame(
    ankle_y: np.ndarray,
    fps: float,
    ankle_floor_signed: Optional[np.ndarray] = None,
    bbox_aspect: Optional[np.ndarray] = None,
    search_window: Optional[tuple[int, int]] = None,
) -> Optional[int]:
    """Detect the frame where the front foot lands, using two independent
    signals (per user pattern):

      1. Bounding-box aspect ratio (width/height) reaches a local maximum —
         the stride is wide on x and low on y, i.e. a planted stance.
      2. The ankle's signed perpendicular distance to the user-drawn floor
         line crosses from negative (foot above the floor in image coords) to
         approximately 0 (foot on the pavement) — the ankle reaches the floor.

    If both signals are available, the chosen plant frame is the one where
    the aspect ratio peaks AND the ankle is at (or just below) the floor
    line in the same ±3-frame neighborhood. If only one signal exists, that
    signal alone is used. If the floor line is not given, the aspect-ratio
    peak (corroborated by the ankle reaching its lowest image position)
    drives the decision.

    All signals are evaluated inside `search_window` (typically
    [BR - 3 s, BR]); the leading first few frames are skipped to avoid
    YOLO-initialization artifacts.
    """
    T = ankle_y.size
    if T < 12 or fps <= 0:
        return None

    # Forward-fill NaNs.
    def ff(a):
        out = a.copy()
        last = np.nan
        for i in range(T):
            if np.isnan(out[i]):
                out[i] = last
            else:
                last = out[i]
        return out

    y = ff(ankle_y)
    asp = ff(bbox_aspect) if bbox_aspect is not None else None
    sd = ff(ankle_floor_signed) if ankle_floor_signed is not None else None

    lo, hi = (0, T)
    if search_window is not None:
        lo = max(5, search_window[0])  # skip initial YOLO artifact frames
        hi = min(T, search_window[1])
    if hi - lo < 8:
        return None

    # ---- Candidate scoring ----
    # Each frame in the window gets a score built from:
    #   - aspect-ratio percentile rank (0..1)  -> wide stance
    #   - ankle-lowest percentile rank         -> ankle near the ground in image
    #   - ankle signed dist crossing (if floor line): reward frames where the
    #     ankle is right at the floor (signed dist ≈ 0) after being above it
    #     (signed dist < 0). The "landing" frame is the first one where
    #     signed dist >= 0 within a sustained descent run.
    cand_scores = np.zeros(hi - lo, dtype=np.float32)
    asp_rank = np.zeros_like(cand_scores)
    y_rank = np.zeros_like(cand_scores)

    seg_asp = asp[lo:hi] if asp is not None else None
    seg_y = y[lo:hi]
    if seg_asp is not None and not np.all(np.isnan(seg_asp)):
        r = seg_asp.argsort().argsort().astype(np.float32) / (seg_asp.size - 1)
        asp_rank = r
    if not np.all(np.isnan(seg_y)):
        r = seg_y.argsort().argsort().astype(np.float32) / (seg_y.size - 1)
        y_rank = r

    crossing_rank = np.zeros_like(cand_scores)
    if sd is not None:
        seg_sd = sd[lo:hi]
        if not np.all(np.isnan(seg_sd)):
            # Reward frames where signed dist is closest to 0 from negative side
            # (ankle crossing the floor line — landing).
            for i in range(1, len(seg_sd) - 1):
                prev_sd = seg_sd[i - 1]
                cur_sd = seg_sd[i]
                # crossing from <0 to >=0 indicates the ankle reached the floor.
                if np.isfinite(prev_sd) and np.isfinite(cur_sd) and prev_sd < 0 and cur_sd >= -2:
                    crossing_rank[i] = 1.0
                # Mildly reward frames where the ankle is very close to the
                # drawn floor line (within ~10 px), even if no strict crossing.
                if np.isfinite(cur_sd) and abs(cur_sd) < 15:
                    crossing_rank[i] = max(crossing_rank[i], 0.5)

    # Weights: floor-line signal dominates when present; otherwise rely on
    # aspect-ratio peak + ankle-lowest agreement.
    if sd is not None and crossing_rank.sum() > 0:
        w_asp, w_y, w_cross = 0.35, 0.15, 0.5
    elif asp is not None:
        w_asp, w_y, w_cross = 0.6, 0.4, 0.0
    else:
        w_asp, w_y, w_cross = 0.0, 1.0, 0.0

    cand_scores = w_asp * asp_rank + w_y * y_rank + w_cross * crossing_rank

    if np.all(cand_scores == cand_scores[0]):
        # degenerate (all-equal) scoring → bail
        return None

    pk_rel = int(np.argmax(cand_scores))
    pk = lo + pk_rel

    # Sanity: require a meaningful change in at least one signal across the
    # window, otherwise we'd be picking noise.
    if asp is not None and not np.all(np.isnan(seg_asp if asp is not None else [0])):
        if (np.nanmax(asp[lo:hi]) - np.nanmin(asp[lo:hi])) < 0.15:
            return None
    if (np.nanmax(y[lo:hi]) - np.nanmin(y[lo:hi])) < 30:
        return None

    return pk


# ---------------------------------------------------------------------------
# Floor line helpers (user-drawn pavement reference)
# ---------------------------------------------------------------------------

def _line_vec(floor_line):
    if not floor_line:
        return None
    try:
        (x1, y1), (x2, y2) = floor_line
    except Exception:
        return None
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    vx, vy = x2 - x1, y2 - y1
    n = math.hypot(vx, vy)
    if n == 0:
        return None
    return (x1, y1, vx / n, vy / n)


def _proj_t(p, lv) -> Optional[float]:
    """Parameter t along the floor line direction (units = pixels)."""
    if lv is None or p is None:
        return None
    x1, y1, dx, dy = lv
    return (p[0] - x1) * dx + (p[1] - y1) * dy


def _dist_to_line(p, lv) -> Optional[float]:
    """Perpendicular distance from p to the (infinite) floor line."""
    if lv is None or p is None:
        return None
    x1, y1, dx, dy = lv
    return abs((p[0] - x1) * dy - (p[1] - y1) * dx)


def _signed_dist_to_line(p, lv) -> Optional[float]:
    """Signed perpendicular distance. Positive = "below" the floor in image
    coords for a typical horizontal line (because we use the line direction's
    normal computed as (-dy, dx); pixels grow downward so the signed value
    flips to positive once the ankle passes the line going down the image).
    """
    if lv is None or p is None:
        return None
    x1, y1, dx, dy = lv
    # normal vector to the line (rotates direction by +90°)
    nx, ny = -dy, dx
    return (p[0] - x1) * nx + (p[1] - y1) * ny


def analyze_pitch(
    kpts: np.ndarray,
    fps: float,
    pitcher_height_m: Optional[float] = None,
    floor_line: Optional[list] = None,
    bboxes: Optional[np.ndarray] = None,
) -> dict:
    """Compute the full pitch-biomechanics report from the tracked player's
    per-frame keypoints. (T, 17, 3). NaN where the player wasn't detected.

    floor_line: optional ((x1,y1),(x2,y2)) in image pixel coords drawn by the
    user on a single frame as the "pavement" / ground reference. Used to
    project stride length along the ground, refine the plant frame, and
    calibrate body-height-normalized measurements.
    """
    T, K, _ = kpts.shape
    if T < 10:
        return {"error": "Not enough frames"}

    view = detect_view(kpts)
    lv = _line_vec(floor_line)

    # Smooth projections — wider window (w=11) cuts real-video jitter without
    # washing out the gesture.
    la_y = smooth(kpts[:, L_ANKLE, 1], w=11)
    ra_y = smooth(kpts[:, R_ANKLE, 1], w=11)
    la_x = smooth(kpts[:, L_ANKLE, 0], w=11)
    ra_x = smooth(kpts[:, R_ANKLE, 0], w=11)
    lw_x = smooth(kpts[:, L_WR, 0], w=11)
    rw_x = smooth(kpts[:, R_WR, 0], w=11)

    dt = 1.0 / fps
    lw_vx = velocity(lw_x, dt)
    rw_vx = velocity(rw_x, dt)

    # ----- Ball release FIRST (anchors everything else) -----
    # The wrist with the largest |horiz velocity| peak anywhere in the clip is
    # the throwing wrist; the global peak frame is the release (BR). Skip the
    # first ~0.3s to avoid YOLO-initialization artifacts.
    start_skip = max(5, int(0.3 * fps))
    lw_mag = np.abs(lw_vx)
    rw_mag = np.abs(rw_vx)
    lw_pk = int(np.argmax(lw_mag[start_skip:])) + start_skip if T > start_skip else 0
    rw_pk = int(np.argmax(rw_mag[start_skip:])) + start_skip if T > start_skip else 0
    if lw_mag[lw_pk] >= rw_mag[rw_pk]:
        throw_wrist = "l"; release_frame = lw_pk
    else:
        throw_wrist = "r"; release_frame = rw_pk

    # ----- Per-foot signed perpendicular distance to floor line, when available -----
    la_floor = np.full(T, np.nan)
    ra_floor = np.full(T, np.nan)
    if lv is not None:
        for t in range(T):
            lp = safe_xy(kpts[t], L_ANKLE)
            rp = safe_xy(kpts[t], R_ANKLE)
            if lp:
                la_floor[t] = _signed_dist_to_line(lp, lv)
            if rp:
                ra_floor[t] = _signed_dist_to_line(rp, lv)

    # ----- Bbox aspect ratio (w / h) per frame -----
    bbox_aspect = np.full(T, np.nan, dtype=np.float32)
    if bboxes is not None and bboxes.shape == (T, 4):
        for t in range(T):
            b = bboxes[t]
            if np.all(np.isfinite(b)):
                w = float(b[2] - b[0])
                h = float(b[3] - b[1])
                if h > 0:
                    bbox_aspect[t] = w / h

    # ----- Front foot plant (FC), anchored BEFORE BR -----
    window_lo = max(0, release_frame - int(3.0 * fps))
    window_hi = min(T, release_frame + int(0.1 * fps))
    search_window = (window_lo, window_hi)

    l_plant = detect_plant_frame(
        la_y, fps,
        ankle_floor_signed=la_floor if lv is not None else None,
        bbox_aspect=bbox_aspect,
        search_window=search_window,
    )
    r_plant = detect_plant_frame(
        ra_y, fps,
        ankle_floor_signed=ra_floor if lv is not None else None,
        bbox_aspect=bbox_aspect,
        search_window=search_window,
    )

    lead_foot: Optional[str] = None
    fc_frame: Optional[int] = None
    if l_plant is not None and r_plant is not None:
        if lv is not None:
            # With a floor line: prefer the ankle that actually reaches that
            # floor (smaller absolute signed distance to the line).
            ld = abs(la_floor[l_plant]) if not np.isnan(la_floor[l_plant]) else float("inf")
            rd = abs(ra_floor[r_plant]) if not np.isnan(ra_floor[r_plant]) else float("inf")
            lead_foot = "l" if ld <= rd else "r"
        else:
            # No floor line: front foot plants FIRST in the clip (the back
            # leg had been carrying weight all along). Pick the earlier
            # candidate; tie-break on larger descent (lower image-y).
            if l_plant <= r_plant:
                lead_foot = "l"
            else:
                lead_foot = "r"
        fc_frame = l_plant if lead_foot == "l" else r_plant
    elif l_plant is not None:
        lead_foot, fc_frame = "l", l_plant
    elif r_plant is not None:
        lead_foot, fc_frame = "r", r_plant

    # Max knee height — peak of lead knee LIFT (y minimum in image coords)
    # Looking for the lift BEFORE foot plant.
    lead_foot_idx = L_KNEE if lead_foot == "l" else (R_KNEE if lead_foot == "r" else L_KNEE)
    lead_knee_y = smooth(kpts[:, lead_foot_idx, 1]) if lead_foot else smooth(kpts[:, L_KNEE, 1])
    # search window before FC
    upper = fc_frame if fc_frame is not None else T
    upper = max(2, upper - 2)
    if np.all(np.isnan(lead_knee_y[:upper])):
        mkh_frame = None
    else:
        mkh_frame = int(np.nanargmin(lead_knee_y[:upper]))  # y min = highest in image

    # MER proxy: furthest throw-wrist horizontal extent from throwing shoulder
    # within [FC, BR].
    mer_frame: Optional[int] = None
    if fc_frame is not None and release_frame is not None and release_frame > fc_frame:
        wr_idx = L_WR if throw_wrist == "l" else R_WR
        sho_idx = L_SHO if throw_wrist == "l" else R_SHO
        wr_x_seg = smooth(kpts[fc_frame:release_frame, wr_idx, 0])
        sho_x_seg = kpts[fc_frame:release_frame, sho_idx, 0]
        delta = np.abs(wr_x_seg - sho_x_seg)
        if delta.size:
            mer_frame = fc_frame + int(np.argmax(delta))

    events = {
        "mkh": {"frame": mkh_frame, "time": (mkh_frame / fps) if mkh_frame is not None else None},
        "fc": {"frame": fc_frame, "time": (fc_frame / fps) if fc_frame is not None else None},
        "mer": {"frame": mer_frame, "time": (mer_frame / fps) if mer_frame is not None else None},
        "br": {"frame": release_frame, "time": (release_frame / fps) if release_frame is not None else None},
        "lead_foot": lead_foot,
        "throw_wrist": throw_wrist,
    }

    # ---------------- Measurements ----------------

    def kp_xy(frame, idx):
        if frame is None or frame < 0 or frame >= T:
            return None
        return safe_xy(kpts[frame], idx)

    lf = events["lead_foot"]
    lead_ank = L_ANKLE if lf == "l" else (R_ANKLE if lf == "r" else None)
    trail_ank = R_ANKLE if lf == "l" else (L_ANKLE if lf == "r" else None)
    lead_knee = L_KNEE if lf == "l" else (R_KNEE if lf == "r" else None)
    lead_hip = L_HIP if lf == "l" else (R_HIP if lf == "r" else None)
    throw_sho = L_SHO if events["throw_wrist"] == "l" else R_SHO
    throw_elb = L_ELB if events["throw_wrist"] == "l" else R_ELB
    throw_wr = L_WR if events["throw_wrist"] == "l" else R_WR

    measurements = {}

    # Stride length — back ankle @ MKH → lead ankle @ FC
    back_ank_xy = kp_xy(mkh_frame, trail_ank) if (mkh_frame is not None and trail_ank is not None) else None
    lead_ank_xy = kp_xy(fc_frame, lead_ank) if (fc_frame is not None and lead_ank is not None) else None
    if back_ank_xy and lead_ank_xy:
        if lv is not None:
            # Project both ankles onto the floor line → ground-projected stride
            t_back = _proj_t(back_ank_xy, lv)
            t_lead = _proj_t(lead_ank_xy, lv)
            stride_px = abs(t_lead - t_back) if t_back is not None and t_lead is not None else math.hypot(
                lead_ank_xy[0] - back_ank_xy[0], lead_ank_xy[1] - back_ank_xy[1])
        else:
            stride_px = math.hypot(lead_ank_xy[0] - back_ank_xy[0], lead_ank_xy[1] - back_ank_xy[1])
        # torso proxy: shoulder center → hip center length at FC frame
        ls = kp_xy(fc_frame, L_SHO); rs = kp_xy(fc_frame, R_SHO)
        lh = kp_xy(fc_frame, L_HIP); rh = kp_xy(fc_frame, R_HIP)
        sho_c = mid(ls, rs); hip_c = mid(lh, rh)
        if sho_c and hip_c:
            torso_len_px = math.hypot(sho_c[0]-hip_c[0], sho_c[1]-hip_c[1])
            stride_torso = stride_px / torso_len_px if torso_len_px > 0 else None
        else:
            stride_torso = None
        # height calibration: prefer nose-to-floor-line (perpendicular distance
        # at MKH), else nose-to-ankle distance, when user gave pitcher height
        stride_pct_height = None
        if pitcher_height_m and mkh_frame is not None:
            nose_xy = kp_xy(mkh_frame, NOSE)
            stand_h_px = None
            if lv is not None and nose_xy:
                d = _dist_to_line(nose_xy, lv)
                if d is not None:
                    stand_h_px = d
            if stand_h_px is None:
                ank_c = mid(kp_xy(mkh_frame, L_ANKLE), kp_xy(mkh_frame, R_ANKLE))
                if nose_xy and ank_c:
                    stand_h_px = abs(nose_xy[1] - ank_c[1])
            if stand_h_px and stand_h_px > 0:
                mpp = pitcher_height_m / stand_h_px
                stride_m = stride_px * mpp
                stride_pct_height = 100.0 * stride_m / pitcher_height_m
        measurements["stride_length"] = _m(
            value_torso=stride_torso,
            value_pct_height=stride_pct_height,
            recommended_low=75.0, recommended_high=95.0,
            unit="% of height" if stride_pct_height is not None else "× torso length",
            view=view,
            consequence="Improper stride length alters arm path and shoulder "
                        "external rotation at foot contact, increasing elbow and "
                        "shoulder torques (Diffendaffer 2023).",
        )
    else:
        measurements["stride_length"] = _m(value=None, recommended_low=75.0, recommended_high=95.0,
            view=view, status="missing",
            consequence="Improper stride length alters arm path and shoulder "
                        "external rotation at foot contact, increasing elbow and "
                        "shoulder torques (Diffendaffer 2023).")

    # Lead knee flexion at FC (target ≈ 45°) and at BR (target ≈ 30°).
    # Per the paper: lead knee extension from FC to BR drives the kinematic chain
    # delivering energy to the upper body. Insufficient extension → low ball
    # velocity + technical/strength issue to correct via stride / foot
    # position / lower-body strength.
    knee_fc_val = None; knee_br_val = None
    for label, ev in (("at_fc", fc_frame), ("at_br", release_frame)):
        h = kp_xy(ev, lead_hip) if lead_hip else None
        k = kp_xy(ev, lead_knee) if lead_knee else None
        a = kp_xy(ev, lead_ank) if lead_ank else None
        ang = angle_2d(h, k, a) if h and k and a else None
        if label == "at_fc": knee_fc_val = ang
        else: knee_br_val = ang
        rec = 45.0 if label == "at_fc" else 30.0
        measurements[f"lead_knee_flexion_{label}"] = _m(
            value=ang,
            recommended_low=max(0.0, rec - 10.0),
            recommended_high=rec + 10.0,
            unit="°",
            view=view,
            warn_view=("front" if view == "front" else None),
            consequence=("At foot contact the lead knee should be flexed ≈45°; "
                          "deviation reduces the kinematic chain to pelvis/trunk/"
                          "elbow and lowers ball velocity (Diffendaffer 2023).")
            if label == "at_fc" else
            ("Lead knee should extend to ≈30° at ball release; insufficient "
             "extension suggests technical (stride/foot) or lower-body "
             "strength deficits (Diffendaffer 2023)."),
        )

    # Lead knee extension (FC → BR) — a positive change (knee angle got
    # closer to straight) is the expected kinematic-chain progression.
    if knee_fc_val is not None and knee_br_val is not None:
        delta_deg = knee_fc_val - knee_br_val  # should be ≥ 0 (extension)
        measurements["lead_knee_extension_fc_to_br"] = _m(
            value=delta_deg,
            recommended_low=5.0, recommended_high=30.0,
            unit="°", view=view,
            consequence="Lead knee must extend between foot contact and ball "
                        "release to drive the kinematic chain (pelvis → trunk "
                        "→ elbow → shoulder IR). Lack of extension sinks ball "
                        "velocity (Diffendaffer 2023).",
        )

    # Lead foot position (closed/open/neutral) — using stride direction axis.
    # Per the paper: "lead foot in a slightly closed position".
    if back_ank_xy and lead_ank_xy:
        stride_vec = (lead_ank_xy[0] - back_ank_xy[0], lead_ank_xy[1] - back_ank_xy[1])
        hips_x_mkh = [p[0] for p in (kp_xy(mkh_frame, L_HIP), kp_xy(mkh_frame, R_HIP)) if p]
        if hips_x_mkh:
            hips_mid_x = sum(hips_x_mkh) / len(hips_x_mkh)
            if view == "side":
                foot_pos = {"value": None, "label": "unknown (side view)",
                            "recommended": "slightly closed", "status": "info",
                            "view": view, "unit": "", "approx": True,
                            "consequence": "Foot position cannot be assessed in "
                                            "side view; needs front view."}
            else:
                offset = lead_ank_xy[0] - hips_mid_x
                if events["throw_wrist"] == "r":
                    label = "closed" if offset > 15 else ("open" if offset < -15 else "neutral")
                else:
                    label = "closed" if offset < -15 else ("open" if offset > 15 else "neutral")
                # Paper wants "slightly closed"; closed/neutral are acceptable,
                # open is a warning (exposes arm to higher valgus torque).
                if label == "open":
                    status = "warning"
                elif label == "neutral":
                    status = "ok"  # acceptable
                else:
                    status = "ok"  # ideal
                foot_pos = {"value": label, "recommended": "slightly closed",
                            "status": status,
                            "metric": "lead_foot_position", "unit": "", "view": view,
                            "consequence": "An open lead foot position causes the "
                                            "pelvis to fly open early, increasing "
                                            "elbow valgus load (Diffendaffer 2023)."}
            measurements["lead_foot_position"] = foot_pos
        else:
            measurements["lead_foot_position"] = _m(value=None, recommended_low=None,
                recommended_high=None, unit="", view=view, status="missing")
    else:
        measurements["lead_foot_position"] = _m(value=None, recommended_low=None,
            recommended_high=None, unit="", view=view, status="missing")

    # Lead foot angle (proxy — COCO has no toe). Reported as info only.
    if back_ank_xy and lead_ank_xy:
        ang_deg = math.degrees(math.atan2(lead_ank_xy[1] - back_ank_xy[1], lead_ank_xy[0] - back_ank_xy[0]))
        measurements["lead_foot_angle"] = {
            "value": ang_deg, "unit": "°", "recommended": "≈ 0–25° closed toward home",
            "status": "info", "metric": "lead_foot_angle", "approx": True,
            "view": view,
            "consequence": "Lead foot angle affects pelvis orientation and arm "
                            "slot; closed foot keeps pelvis closed longer "
                            "(Diffendaffer 2023).",
        }

    # Elbow flexion (shoulder→elbow→wrist) at FC — paper target ≈ 90°.
    s = kp_xy(fc_frame, throw_sho); e = kp_xy(fc_frame, throw_elb); w = kp_xy(fc_frame, throw_wr)
    ang = angle_2d(s, e, w) if s and e and w else None
    measurements["elbow_flexion_at_fc"] = _m(
        value=ang, recommended_low=80.0, recommended_high=100.0, unit="°", view=view,
        consequence="At foot contact the elbow should be flexed ≈90°. Deviation "
                    "compromises arm slot and increases elbow valgus torque "
                    "(Diffendaffer 2023).",
    )

    # Shoulder abduction at FC — paper target ≈ 90°. The paper explicitly
    # warns: "Deviation from 90° abduction decreases the ability to achieve
    # maximum external rotation, increases elbow torque, and decreases the
    # dynamic stability in the glenohumeral joint."
    ls = kp_xy(fc_frame, L_SHO); rs = kp_xy(fc_frame, R_SHO)
    elb = kp_xy(fc_frame, throw_elb); hip_c = mid(kp_xy(fc_frame, L_HIP), kp_xy(fc_frame, R_HIP))
    sho_c = mid(ls, rs)
    if sho_c and hip_c and elb:
        trunk = (sho_c[0] - hip_c[0], sho_c[1] - hip_c[1])
        arm = (elb[0] - sho_c[0], elb[1] - sho_c[1])
        ang = angle_2d((0.0, 0.0), trunk, arm)
    else:
        ang = None
    measurements["shoulder_abduction_at_fc"] = _m(
        value=ang, recommended_low=80.0, recommended_high=100.0, unit="°", view=view,
        warn_view=("side" if view == "side" else None),
        approx=True,
        consequence="Deviation from 90° abduction decreases the ability to "
                    "achieve maximum external rotation, increases elbow "
                    "torque, and decreases glenohumeral dynamic stability "
                    "(Diffendaffer 2023).",
    )

    # Horizontal abduction at FC — paper target ≈ 20°. 2D approximation:
    # angle of the upper-arm vector projected onto the horizontal axis
    # (i.e. how far behind the frontal plane the elbow sits) — we use the
    # throwing-shoulder's horizontal distance from the hip-center and the
    # elbow's horizontal distance from the shoulder.
    throw_sho_xy = kp_xy(fc_frame, throw_sho)
    elb_xy = kp_xy(fc_frame, throw_elb)
    sho_c_xy = mid(kp_xy(fc_frame, L_SHO), kp_xy(fc_frame, R_SHO))
    horiz_abd = None
    if throw_sho_xy and elb_xy and sho_c_xy:
        # Horizontal abduction ≈ how far the elbow is BEHIND the shoulder
        # along the front-back axis. In side view we can estimate this from
        # dx of shoulder→elbow divided by the torso_depth proxy (sho_c → hip_c)
        # — proxy-only, labelled approx.
        dx = elb_xy[0] - throw_sho_xy[0]
        dy = elb_xy[1] - throw_sho_xy[1]
        arm_len = math.hypot(dx, dy) or 1.0
        # project the shoulder→elbow vector onto the trunk axis (hip_c → sho_c)
        trunk_x = sho_c_xy[0] - (hip_c[0] if hip_c else throw_sho_xy[0])
        trunk_y = sho_c_xy[1] - (hip_c[1] if hip_c else throw_sho_xy[1])
        trunk_len = math.hypot(trunk_x, trunk_y) or 1.0
        # horizontal abduction = arccos(dot(arm, trunk) / (|arm| * |trunk|))
        # measured as the angle between arm and trunk direction. Positive when
        # the arm is behind the trunk frontal plane.
        cos_t = (dx*trunk_x + dy*trunk_y) / (arm_len * trunk_len)
        cos_t = max(-1.0, min(1.0, cos_t))
        horiz_abd = 180.0 - math.degrees(math.acos(cos_t))  # shift so 0° = arm aligned with trunk, 20° = behind
        if horiz_abd < 0: horiz_abd = 0.0
    measurements["horizontal_abduction_at_fc"] = _m(
        value=horiz_abd, recommended_low=10.0, recommended_high=30.0, unit="°",
        view=view, approx=True,
        consequence="Improper horizontal abduction at foot contact places the "
                    "arm out of the optimal cocking slot, increasing shoulder "
                    "and elbow torques (Diffendaffer 2023).",
        warn_view=("side" if view == "side" else None),
        note="2D projection of arm-vs-trunk angle; needs 3D pose for true "
             "horizontal abduction.",
    )

    # Shoulder ER proxy: angular sweep of the upper arm between FC and MER.
    # Paper: ≈45° at FC.
    if mer_frame is not None and fc_frame is not None and mer_frame > fc_frame:
        segments = []
        sh = throw_sho; el = throw_elb
        for f in range(fc_frame, mer_frame + 1, 2):
            s_xy = kp_xy(f, sh); e_xy = kp_xy(f, el)
            if s_xy and e_xy:
                segments.append(math.degrees(math.atan2(e_xy[1] - s_xy[1], e_xy[0] - s_xy[0])))
        if len(segments) >= 2:
            sweep = max(segments) - min(segments)
        else:
            sweep = None
    else:
        sweep = None
    measurements["shoulder_er_at_fc"] = _m(
        value=sweep, recommended_low=35.0, recommended_high=55.0, unit="°",
        view=view, approx=True,
        note="arc proxy from 2D arm angles, labelled approx — needs 3D pose",
        consequence="Improper shoulder ER at foot contact is associated with "
                    "increased elbow and shoulder torques and forces "
                    "(Diffendaffer 2023). Correct via stride length or arm path.",
    )

    # NEW: shoulder ER at MER (paper target ≈ 170°). Use the actual upper-arm
    # angle at the MER frame in degrees, picking the extreme orientation.
    max_er = None
    if mer_frame is not None:
        s_xy = kp_xy(mer_frame, throw_sho); e_xy = kp_xy(mer_frame, throw_elb)
        if s_xy and e_xy:
            ang_at_mer = math.degrees(math.atan2(e_xy[1] - s_xy[1], e_xy[0] - s_xy[0]))
            # Frame it as deviation from neutral (0° in front; 170° = arm cocked back).
            # We report the absolute deviation of the arm direction from the trunk
            # axis at MER; needs 3D for true ER but used as proxy.
            tr_xy = kp_xy(mer_frame, throw_sho)
            hip_xy = mid(kp_xy(mer_frame, L_HIP), kp_xy(mer_frame, R_HIP))
            if tr_xy and hip_xy:
                trunk_ang = math.degrees(math.atan2(tr_xy[1] - hip_xy[1], tr_xy[0] - hip_xy[0]))
                max_er = abs(ang_at_mer - trunk_ang)
                if max_er > 180.0: max_er = 360.0 - max_er
    measurements["max_shoulder_er_at_mer"] = _m(
        value=max_er, recommended_low=160.0, recommended_high=180.0, unit="°",
        view=view, approx=True,
        note="2D projection of arm-vs-trunk angle at MER; needs 3D pose for "
             "true ER.",
        consequence="Insufficient maximum shoulder external rotation leads to "
                    "low shoulder internal rotation velocity and low ball "
                    "velocity (Diffendaffer 2023).",
    )

    # Pelvis rotation proxy (L/R hip line vs image x-axis) at FC.
    # Paper: "pelvis should be rotated slightly open toward home plate".
    lh = kp_xy(fc_frame, L_HIP); rh = kp_xy(fc_frame, R_HIP)
    pelvis_deg = math.degrees(math.atan2(abs((lh[1] - rh[1]) if lh and rh else 0),
                                        abs((lh[0] - rh[0]) if lh and rh else 1))) if (lh and rh) else None
    measurements["pelvis_rotation_at_fc"] = {
        "value": pelvis_deg, "unit": "°",
        "recommended": "slightly open toward home",
        "status": ("warning" if pelvis_deg is not None and (pelvis_deg > 60
                    or pelvis_deg < 5) else
                   ("ok" if pelvis_deg is not None else "missing")),
        "metric": "pelvis_rotation_at_fc", "view": view,
        "approx": True, "note": "2D projection of hip-line; needs 3D pose",
        "consequence": "Improper pelvis rotation indicates need for core "
                        "strength and flexibility; open pelvis early leaks "
                        "energy (Diffendaffer 2023).",
    }

    # Trunk rotation proxy (shoulder-line vs hip-line) at FC.
    # Paper: "upper torso in line with the pitching direction".
    ls = kp_xy(fc_frame, L_SHO); rs = kp_xy(fc_frame, R_SHO)
    if ls and rs and lh and rh:
        trunk_proj = (math.degrees(math.atan2(abs(ls[1] - rs[1]), abs(ls[0] - rs[0]))) -
                      math.degrees(math.atan2(abs(lh[1] - rh[1]), abs(lh[0] - rh[0]))))
    else:
        trunk_proj = None
    measurements["trunk_rotation_at_fc"] = {
        "value": trunk_proj, "unit": "°",
        "recommended": "aligned with pitching direction",
        "status": ("warning" if trunk_proj is not None and abs(trunk_proj) > 25
                   else ("ok" if trunk_proj is not None else "missing")),
        "metric": "trunk_rotation_at_fc", "view": view,
        "approx": True,
        "note": "2D projection of shoulder-hip line; needs 3D pose",
        "consequence": "Improper upper-trunk rotation indicates core strength "
                        "and flexibility deficits; misalignment reduces energy "
                        "transfer to the arm (Diffendaffer 2023).",
    }

    return {
        "view": view,
        "events": events,
        "measurements": measurements,
    }


# ---------------------------------------------------------------------------
# Measurement descriptor helper
# ---------------------------------------------------------------------------

def _m(value=None, recommended_low=None, recommended_high=None, unit="", view=None,
        status=None, warn_view=None, approx=False, note=None,
        consequence=None,
        value_torso=None, value_pct_height=None) -> dict:
    """Build a measurement descriptor.

    `consequence` is the paper-cited biomechanical consequence of deviating
    from the recommended range (used by the UI's danger banner).
    """
    rec = None
    if recommended_low is not None and recommended_high is not None:
        rec = f"{recommended_low:g}–{recommended_high:g} {unit}".strip()
    # Determine status
    if status is None:
        if value_pct_height is not None:
            v = value_pct_height; lo, hi = recommended_low, recommended_high
        elif value is not None:
            v = value
            lo, hi = recommended_low, recommended_high
        else:
            v = None; lo, hi = None, None
        if v is None or lo is None or hi is None:
            status = "missing"
        elif v < lo or v > hi:
            # Paper-driven danger threshold: any deviation > 15° (or 15% of
            # the larger bound for non-angle units) is "danger", else warning.
            margin = (lo - v) if v < lo else (v - hi)
            scale = max(abs(lo), abs(hi)) or 1.0
            danger_thr = 15.0 if unit == "°" else 0.15 * scale
            status = "danger" if margin > danger_thr else "warning"
        else:
            status = "ok"
    if warn_view and view == warn_view:
        note = (note or "") + f" (unreliable in {warn_view} view)"
    return {
        "value": value if value_pct_height is None else value_pct_height,
        "value_torso": value_torso,
        "value_pct_height": value_pct_height,
        "recommended": rec if rec else (f"{recommended_low:g}–{recommended_high:g} {unit}".strip() if recommended_low is not None else None),
        "recommended_low": recommended_low,
        "recommended_high": recommended_high,
        "unit": unit,
        "status": status,
        "approx": approx,
        "view": view,
        "note": note,
        "consequence": consequence,
    }


def to_dict(res) -> dict:
    return res


# ---------------------------------------------------------------------------
# Single-image analysis (no temporal events; instantaneous joint angles only)
# ---------------------------------------------------------------------------

def analyze_single_frame(kpts_frame: np.ndarray, view: Optional[str] = None,
                          floor_line: Optional[list] = None) -> dict:
    """Instantaneous joint-angle report for a single image's keypoints.

    Returns a measurements dict (no events) — knee flexion, elbow flexion,
    shoulder abduction, both sides where detectable. Stride-length and the
    temporal events (MKH/FC/MER/BR) are NOT computable from a single frame
    and are omitted.
    """
    if kpts_frame is None or kpts_frame.shape != (17, 3):
        return {"error": "No person detected"}

    if view is None:
        # trivial view guess from a single frame: look at shoulder spread
        ls = safe_xy(kpts_frame, L_SHO)
        rs = safe_xy(kpts_frame, R_SHO)
        lk = safe_xy(kpts_frame, L_KNEE)
        rk = safe_xy(kpts_frame, R_KNEE)
        sho = abs(ls[0] - rs[0]) if ls and rs else 0
        knee = abs(lk[0] - rk[0]) if lk and rk else 0
        view = "front" if (sho > 0 and sho > 1.5 * knee) else "side"

    measurements = {}

    # Knee flexion (both sides) — paper: lead knee ~45° at FC / 30° at BR,
# but for a single image without phase context we use the 30–60° band.
    for side, hip, knee, ank in (("l", L_HIP, L_KNEE, L_ANKLE),
                                 ("r", R_HIP, R_KNEE, R_ANKLE)):
        h = safe_xy(kpts_frame, hip)
        k = safe_xy(kpts_frame, knee)
        a = safe_xy(kpts_frame, ank)
        ang = angle_2d(h, k, a) if h and k and a else None
        measurements[f"knee_flexion_{side}"] = _m(
            value=ang, recommended_low=30.0, recommended_high=60.0,
            unit="°", view=view,
            warn_view=("front" if view == "front" else None),
            note="instantaneous, no phase context",
            consequence="Lead knee should be flexed ≈45° at foot contact and "
                        "extend to ≈30° at ball release; insufficient extension "
                        "indicates technical (stride/foot) or lower-body "
                        "strength deficits (Diffendaffer 2023).",
        )

    # Elbow flexion (both sides) — paper: ≈90° at FC.
    for side, sho, elb, wr in (("l", L_SHO, L_ELB, L_WR),
                                ("r", R_SHO, R_ELB, R_WR)):
        s = safe_xy(kpts_frame, sho)
        e = safe_xy(kpts_frame, elb)
        w = safe_xy(kpts_frame, wr)
        ang = angle_2d(s, e, w) if s and e and w else None
        measurements[f"elbow_flexion_{side}"] = _m(
            value=ang, recommended_low=80.0, recommended_high=100.0,
            unit="°", view=view, note="instantaneous, no phase context",
            consequence="At foot contact the elbow should be flexed ≈90°; "
                        "deviation compromises arm slot and increases elbow "
                        "valgus torque (Diffendaffer 2023).",
        )

    # Shoulder abduction (frontal plane), both sides — paper: ≈90°.
    ls = safe_xy(kpts_frame, L_SHO); rs = safe_xy(kpts_frame, R_SHO)
    lh = safe_xy(kpts_frame, L_HIP);  rh = safe_xy(kpts_frame, R_HIP)
    sho_c = mid(ls, rs); hip_c = mid(lh, rh)
    for side, sho, elb in (("l", L_SHO, L_ELB), ("r", R_SHO, R_ELB)):
        s = safe_xy(kpts_frame, sho)
        e = safe_xy(kpts_frame, elb)
        if sho_c and hip_c and s and e:
            trunk = (sho_c[0] - hip_c[0], sho_c[1] - hip_c[1])
            arm = (e[0] - sho_c[0], e[1] - sho_c[1])
            ang = angle_2d((0.0, 0.0), trunk, arm)
        else:
            ang = None
        measurements[f"shoulder_abduction_{side}"] = _m(
            value=ang, recommended_low=80.0, recommended_high=100.0,
            unit="°", view=view,
            warn_view=("side" if view == "side" else None),
            approx=True, note="instantaneous, 2D frontal-plane proxy",
            consequence="Deviation from 90° abduction decreases the ability "
                        "to achieve maximum external rotation, increases "
                        "elbow torque, and decreases glenohumeral dynamic "
                        "stability (Diffendaffer 2023).",
        )

    # If a floor line is given, report each ankle's signed distance to it.
    lv = _line_vec(floor_line) if floor_line is not None else None
    if lv is not None:
        for side, ank in (("l", L_ANKLE), ("r", R_ANKLE)):
            p = safe_xy(kpts_frame, ank)
            d = _signed_dist_to_line(p, lv) if p is not None else None
            measurements[f"ankle_to_floor_{side}"] = {
                "value": d, "unit": "px",
                "recommended": "0 (on the floor)",
                "recommended_low": -15.0, "recommended_high": 15.0,
                "status": ("ok" if d is not None and abs(d) < 15 else
                           ("warning" if d is not None else "missing")),
                "approx": False, "view": view,
                "note": "signed distance to user-drawn floor line (px)",
                "consequence": "Ankle close to / on the floor = foot plant.",
            }

    return {"view": view, "measurements": measurements}