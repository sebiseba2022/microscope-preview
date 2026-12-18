"""
Real-time OpenCV image processing pipeline for Kendrion Microscope Viewer:
- Software AWB (Gray-World / presets / manual RGB gains)
- Real-time HDR (CLAHE local contrast + tone enhancement)
- Inspection filters (Grayscale, Invert, Canny, Sobel, Emboss, Unsharp, Denoise, Binary, False Color)
- Video masks & overlays (Crosshair, Grid, Concentric Circles, Rule of Thirds, Scope Vignette, ROI Box, Scale Bar, Timestamp)
- Kendrion corner logo badge
- Measurement annotations & interactive Magnifier loupe
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import zxingcpp as _zxingcpp
except Exception:
    _zxingcpp = None


FILTER_OPTIONS = [
    "Normal",
    "Alb-Negru (Grayscale)",
    "Negativ (Invert)",
    "Contur (Canny)",
    "Contur (Sobel)",
    "Relief (Emboss)",
    "Claritate (Unsharp)",
    "Reducere Zgomot",
    "Contrast Ridicat (Binar)",
    "Termic (Jet)",
    "Termic (Inferno)",
    "Falsă Culoare (Viridis)",
]

AWB_MODES = [
    "Oprit",
    "Auto (Gray-World)",
    "Cald (Warm)",
    "Rece (Cool)",
    "Manual RGB",
]


@dataclass
class MeasurementLine:
    p1: Tuple[float, float]  # normalized (0..1, 0..1) in processed frame coordinates
    p2: Tuple[float, float]


@dataclass
class ProcessingParams:
    rotation: int = 0
    flip_h: bool = False
    flip_v: bool = False
    zoom: float = 1.0
    pan_x: float = 0.0  # normalized offset (-0.5..0.5)
    pan_y: float = 0.0

    # HDR
    hdr_enabled: bool = False
    hdr_strength: float = 55.0  # 0..100

    # AWB / Color balance
    awb_mode: str = "Oprit"
    gain_r: float = 1.0
    gain_g: float = 1.0
    gain_b: float = 1.0

    # Sensor software controls (0..100, neutral = 50)
    gamma: float = 50.0
    hue: float = 50.0
    gain: float = 50.0

    # Filter
    filter_name: str = "Normal"

    # Masks & Overlays
    mask_crosshair: bool = False
    mask_grid: bool = False
    mask_circles: bool = False
    mask_thirds: bool = False
    mask_vignette: bool = False
    mask_roi: bool = False
    mask_scale_bar: bool = False
    mask_timestamp: bool = False
    show_logo_overlay: bool = True

    # Calibration
    px_per_mm: float = 100.0
    measure_unit: str = "mm"  # "mm", "µm", "px"


_GAMMA_GAIN_LUT_CACHE: dict[Tuple[int, int], np.ndarray] = {}
_HUE_LUT_CACHE: dict[int, np.ndarray] = {}


def apply_sensor_adjustments(frame: np.ndarray, params: ProcessingParams) -> np.ndarray:
    """
    Real-time software Gamma, Gain (amplification), and Hue adjustments.
    Provides instant, visible control for UVC microscopes (e.g. YW5801AFC)
    whose firmware advertises but ignores these DirectShow properties.
    """
    g_val = int(round(float(np.clip(params.gamma, 0.0, 100.0))))
    gain_val = int(round(float(np.clip(params.gain, 0.0, 100.0))))
    hue_val = int(round(float(np.clip(params.hue, 0.0, 100.0))))

    if g_val == 50 and gain_val == 50 and hue_val == 50:
        return frame

    out = frame
    if g_val != 50 or gain_val != 50:
        key = (g_val, gain_val)
        lut = _GAMMA_GAIN_LUT_CACHE.get(key)
        if lut is None:
            gamma_exp = 2.5 ** ((50.0 - g_val) / 50.0)
            gain_mult = 2.5 ** ((gain_val - 50.0) / 50.0)
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.clip((np.power(x, gamma_exp) * gain_mult) * 255.0, 0.0, 255.0).astype(np.uint8)
            if len(_GAMMA_GAIN_LUT_CACHE) > 256:
                _GAMMA_GAIN_LUT_CACHE.clear()
            _GAMMA_GAIN_LUT_CACHE[key] = lut
        out = cv2.LUT(out, lut)

    if hue_val != 50:
        shift = int(round((hue_val - 50) * 1.8))  # -90..+90 in OpenCV 0..179 hue space (-180..+180 deg)
        if shift != 0:
            hue_lut = _HUE_LUT_CACHE.get(shift)
            if hue_lut is None:
                hue_lut = np.array(
                    [((i + shift) % 180) if i < 180 else i for i in range(256)],
                    dtype=np.uint8,
                )
                _HUE_LUT_CACHE[shift] = hue_lut
            hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
            hsv[:, :, 0] = cv2.LUT(hsv[:, :, 0], hue_lut)
            out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    return out


def apply_awb_and_color(frame: np.ndarray, params: ProcessingParams) -> np.ndarray:
    mode = params.awb_mode
    if mode == "Oprit":
        return frame

    if mode == "Auto (Gray-World)":
        f = frame.astype(np.float32)
        avg_b = float(np.mean(f[:, :, 0])) + 1e-5
        avg_g = float(np.mean(f[:, :, 1])) + 1e-5
        avg_r = float(np.mean(f[:, :, 2])) + 1e-5
        gray = (avg_b + avg_g + avg_r) / 3.0
        kb = np.clip(gray / avg_b, 0.5, 2.2)
        kg = np.clip(gray / avg_g, 0.5, 2.2)
        kr = np.clip(gray / avg_r, 0.5, 2.2)
        f[:, :, 0] *= kb
        f[:, :, 1] *= kg
        f[:, :, 2] *= kr
        return np.clip(f, 0, 255).astype(np.uint8)

    if mode == "Cald (Warm)":
        kb, kg, kr = 0.88, 1.0, 1.15
    elif mode == "Rece (Cool)":
        kb, kg, kr = 1.15, 1.0, 0.88
    else:  # Manual RGB
        kb, kg, kr = params.gain_b, params.gain_g, params.gain_r

    if abs(kb - 1.0) < 0.01 and abs(kg - 1.0) < 0.01 and abs(kr - 1.0) < 0.01:
        return frame

    f = frame.astype(np.float32)
    f[:, :, 0] *= kb
    f[:, :, 1] *= kg
    f[:, :, 2] *= kr
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_hdr(frame: np.ndarray, strength: float) -> np.ndarray:
    """Real-time local tone mapping + CLAHE HDR simulation."""
    alpha = np.clip(strength / 100.0, 0.0, 1.0)
    if alpha <= 0.01:
        return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clip = 1.5 + 3.5 * alpha
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)

    # Mild local detail boost
    blur = cv2.GaussianBlur(l_clahe, (0, 0), 3.0)
    l_detail = cv2.addWeighted(l_clahe, 1.0 + 0.35 * alpha, blur, -0.35 * alpha, 0)

    merged = cv2.merge((l_detail, a_ch, b_ch))
    hdr_bgr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(frame, 1.0 - alpha * 0.85, hdr_bgr, alpha * 0.85, 0)


def apply_filter(frame: np.ndarray, filter_name: str) -> np.ndarray:
    if filter_name == "Normal":
        return frame

    if filter_name == "Alb-Negru (Grayscale)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if filter_name == "Negativ (Invert)":
        return cv2.bitwise_not(frame)

    if filter_name == "Contur (Canny)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 140)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    if filter_name == "Contur (Sobel)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
        mag = cv2.convertScaleAbs(cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0))
        return cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)

    if filter_name == "Relief (Emboss)":
        kernel = np.array([[-2, -1, 0], [-1, 1, 1], [0, 1, 2]], dtype=np.float32)
        emb = cv2.filter2D(frame, -1, kernel)
        return np.clip(emb.astype(np.int16) + 128, 0, 255).astype(np.uint8)

    if filter_name == "Claritate (Unsharp)":
        blur = cv2.GaussianBlur(frame, (0, 0), 2.0)
        return cv2.addWeighted(frame, 1.65, blur, -0.65, 0)

    if filter_name == "Reducere Zgomot":
        return cv2.bilateralFilter(frame, 7, 50, 50)

    if filter_name == "Contrast Ridicat (Binar)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        thr = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
        )
        return cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR)

    if filter_name == "Termic (Jet)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    if filter_name == "Termic (Inferno)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)

    if filter_name == "Falsă Culoare (Viridis)":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.applyColorMap(gray, cv2.COLORMAP_VIRIDIS)

    return frame


def process_base_frame(frame: np.ndarray, params: ProcessingParams) -> np.ndarray:
    """Apply geometry (rotate, flip, zoom+pan), AWB, HDR, and filter."""
    out = frame

    if params.rotation == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif params.rotation == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif params.rotation == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if params.flip_h:
        out = cv2.flip(out, 1)
    if params.flip_v:
        out = cv2.flip(out, 0)

    if params.zoom > 1.01:
        h, w = out.shape[:2]
        cw = max(16, int(w / params.zoom))
        ch = max(16, int(h / params.zoom))
        max_dx = (w - cw) / 2.0
        max_dy = (h - ch) / 2.0
        cx = w / 2.0 + np.clip(params.pan_x, -0.5, 0.5) * 2.0 * max_dx
        cy = h / 2.0 + np.clip(params.pan_y, -0.5, 0.5) * 2.0 * max_dy
        x1 = int(np.clip(cx - cw / 2.0, 0, w - cw))
        y1 = int(np.clip(cy - ch / 2.0, 0, h - ch))
        cropped = out[y1 : y1 + ch, x1 : x1 + cw]
        out = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    out = apply_sensor_adjustments(out, params)
    out = apply_awb_and_color(out, params)
    if params.hdr_enabled:
        out = apply_hdr(out, params.hdr_strength)
    out = apply_filter(out, params.filter_name)
    return out


def apply_masks_and_overlays(
    frame: np.ndarray,
    params: ProcessingParams,
    measurements: List[MeasurementLine],
    active_p1: Optional[Tuple[float, float]] = None,
    cursor_norm: Optional[Tuple[float, float]] = None,
    logo_badge: Optional[np.ndarray] = None,
    include_logo: bool = True,
    accent_bgr: Tuple[int, int, int] = (32, 25, 215),
) -> np.ndarray:
    """Draw video masks, scale bar, timestamp, measurements, and Kendrion corner badge."""
    out = frame.copy()
    h, w = out.shape[:2]
    cx, cy = w // 2, h // 2

    # 1. Circular Scope Vignette Mask
    if params.mask_vignette:
        mask = np.zeros((h, w), dtype=np.uint8)
        radius = int(min(w, h) * 0.47)
        cv2.circle(mask, (cx, cy), radius, 255, -1)
        out[mask == 0] = (out[mask == 0] * 0.15).astype(np.uint8)
        cv2.circle(out, (cx, cy), radius, (200, 200, 200), 2, cv2.LINE_AA)

    # 2. Grid
    if params.mask_grid:
        step = max(40, min(w, h) // 10)
        overlay = out.copy()
        for x in range(cx % step, w, step):
            cv2.line(overlay, (x, 0), (x, h), (160, 220, 255), 1)
        for y in range(cy % step, h, step):
            cv2.line(overlay, (0, y), (w, y), (160, 220, 255), 1)
        cv2.addWeighted(overlay, 0.35, out, 0.65, 0, out)

    # 3. Rule of Thirds
    if params.mask_thirds:
        overlay = out.copy()
        for f in (1 / 3, 2 / 3):
            cv2.line(overlay, (int(w * f), 0), (int(w * f), h), (255, 220, 120), 1)
            cv2.line(overlay, (0, int(h * f)), (w, int(h * f)), (255, 220, 120), 1)
        cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)

    # 4. Concentric Circles
    if params.mask_circles:
        max_r = int(min(w, h) * 0.45)
        for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
            r = int(max_r * frac)
            cv2.circle(out, (cx, cy), r, (0, 230, 180), 1, cv2.LINE_AA)

    # 5. Center ROI Box
    if params.mask_roi:
        rw, rh = int(w * 0.45), int(h * 0.45)
        x1, y1 = cx - rw // 2, cy - rh // 2
        x2, y2 = cx + rw // 2, cy + rh // 2
        cv2.rectangle(out, (x1, y1), (x2, y2), (32, 25, 215), 2)
        cv2.putText(out, "ROI", (x1 + 6, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (32, 25, 215), 2, cv2.LINE_AA)

    # 6. Graduated Crosshair (Reticul)
    if params.mask_crosshair:
        color = (0, 255, 110)
        cv2.line(out, (0, cy), (w, cy), color, 1)
        cv2.line(out, (cx, 0), (cx, h), color, 1)
        tick_step = max(20, min(w, h) // 24)
        for d in range(tick_step, max(w, h) // 2, tick_step):
            tl = 8 if (d // tick_step) % 2 == 0 else 4
            if cx + d < w:
                cv2.line(out, (cx + d, cy - tl), (cx + d, cy + tl), color, 1)
            if cx - d >= 0:
                cv2.line(out, (cx - d, cy - tl), (cx - d, cy + tl), color, 1)
            if cy + d < h:
                cv2.line(out, (cx - tl, cy + d), (cx + tl, cy + d), color, 1)
            if cy - d >= 0:
                cv2.line(out, (cx - tl, cy - d), (cx + tl, cy - d), color, 1)
        cv2.circle(out, (cx, cy), 14, color, 1, cv2.LINE_AA)

    # 7. Scale Bar (bottom-left)
    if params.mask_scale_bar:
        px_per_mm_eff = max(1.0, params.px_per_mm * params.zoom)
        target_px = w * 0.16
        mm_candidates = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
        best_mm = min(mm_candidates, key=lambda m: abs(m * px_per_mm_eff - target_px))
        bar_px = max(24, int(best_mm * px_per_mm_eff))
        x0, y0 = 24, h - 28
        cv2.rectangle(out, (x0 - 8, y0 - 26), (x0 + bar_px + 8, y0 + 12), (20, 20, 24), -1)
        cv2.line(out, (x0, y0), (x0 + bar_px, y0), (255, 255, 255), 3)
        cv2.line(out, (x0, y0 - 6), (x0, y0 + 6), (255, 255, 255), 2)
        cv2.line(out, (x0 + bar_px, y0 - 6), (x0 + bar_px, y0 + 6), (255, 255, 255), 2)
        if best_mm < 1.0:
            lbl = f"{int(best_mm * 1000)} um"
        else:
            lbl = f"{best_mm:g} mm"
        cv2.putText(out, lbl, (x0 + 4, y0 - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    # 8. Timestamp (top-left)
    if params.mask_timestamp:
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw, th), _ = cv2.getTextSize(ts, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 1)
        cv2.rectangle(out, (12, 12), (24 + tw, 24 + th), (18, 20, 24), -1)
        cv2.putText(out, ts, (18, 18 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 235), 1, cv2.LINE_AA)

    # 9. Measurements
    all_lines = list(measurements)
    if active_p1 is not None and cursor_norm is not None:
        all_lines.append(MeasurementLine(active_p1, cursor_norm))

    for idx, line in enumerate(all_lines):
        x1, y1 = int(line.p1[0] * w), int(line.p1[1] * h)
        x2, y2 = int(line.p2[0] * w), int(line.p2[1] * h)
        is_preview = active_p1 is not None and idx == len(all_lines) - 1
        col = (0, 220, 255) if is_preview else (40, 255, 140)
        cv2.line(out, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        cv2.circle(out, (x1, y1), 5, col, -1, cv2.LINE_AA)
        cv2.circle(out, (x2, y2), 5, col, -1, cv2.LINE_AA)

        dist_px = math.hypot(x2 - x1, y2 - y1)
        label = format_distance(dist_px, params.px_per_mm * params.zoom, params.measure_unit)
        mx, my = (x1 + x2) // 2, (y1 + y2) // 2
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bx1 = max(4, min(w - tw - 14, mx - tw // 2 - 4))
        by1 = max(th + 10, my - 10)
        cv2.rectangle(out, (bx1, by1 - th - 6), (bx1 + tw + 10, by1 + 4), (16, 18, 22), -1)
        cv2.rectangle(out, (bx1, by1 - th - 6), (bx1 + tw + 10, by1 + 4), col, 1)
        cv2.putText(out, label, (bx1 + 5, by1 - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # 10. Kendrion Logo Corner Badge (bottom-right)
    if include_logo and params.show_logo_overlay and logo_badge is not None:
        bh, bw = logo_badge.shape[:2]
        # Scale badge relative to frame width (~14% of width, clamped)
        target_bw = int(np.clip(w * 0.14, 100, 210))
        scale = target_bw / max(1, bw)
        nbw = max(1, int(bw * scale))
        nbh = max(1, int(bh * scale))
        resized_badge = cv2.resize(logo_badge, (nbw, nbh), interpolation=cv2.INTER_AREA)

        margin = 14
        x1 = max(0, w - nbw - margin)
        y1 = max(0, h - nbh - margin)
        x2 = min(w, x1 + nbw)
        y2 = min(h, y1 + nbh)
        roi = out[y1:y2, x1:x2]
        badge_crop = resized_badge[: y2 - y1, : x2 - x1]
        if roi.shape == badge_crop.shape:
            cv2.addWeighted(badge_crop, 0.90, roi, 0.10, 0, roi)
            cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), accent_bgr, 2)

    return out


def format_distance(dist_px: float, px_per_mm_eff: float, unit: str) -> str:
    if unit == "px" or px_per_mm_eff <= 0:
        return f"{dist_px:.1f} px"
    mm = dist_px / px_per_mm_eff
    if unit == "µm":
        return f"{mm * 1000.0:.1f} um"
    return f"{mm:.3f} mm"


def draw_magnifier(
    display_frame: np.ndarray,
    cursor_norm: Tuple[float, float],
    mag_factor: float = 3.0,
    radius: int = 95,
) -> np.ndarray:
    """Overlay a circular magnifying loupe centered at cursor_norm on display_frame."""
    out = display_frame.copy()
    h, w = out.shape[:2]
    cx = int(np.clip(cursor_norm[0] * w, 0, w - 1))
    cy = int(np.clip(cursor_norm[1] * h, 0, h - 1))

    src_r = max(8, int(radius / max(1.2, mag_factor)))
    x1, y1 = max(0, cx - src_r), max(0, cy - src_r)
    x2, y2 = min(w, cx + src_r), min(h, cy + src_r)
    crop = display_frame[y1:y2, x1:x2]
    if crop.size == 0:
        return out

    diam = radius * 2
    zoomed = cv2.resize(crop, (diam, diam), interpolation=cv2.INTER_LINEAR)

    # Place loupe centered on cursor, clamped inside frame
    lx = int(np.clip(cx, radius + 4, max(radius + 4, w - radius - 4)))
    ly = int(np.clip(cy, radius + 4, max(radius + 4, h - radius - 4)))
    dx1, dy1 = lx - radius, ly - radius
    dx2, dy2 = dx1 + diam, dy1 + diam

    if dx1 < 0 or dy1 < 0 or dx2 > w or dy2 > h:
        return out

    mask = np.zeros((diam, diam), dtype=np.uint8)
    cv2.circle(mask, (radius, radius), radius, 255, -1)

    roi = out[dy1:dy2, dx1:dx2]
    roi[mask == 255] = zoomed[mask == 255]

    # Reticle & border
    cv2.line(out, (lx - 12, ly), (lx + 12, ly), (32, 25, 215), 1, cv2.LINE_AA)
    cv2.line(out, (lx, ly - 12), (lx, ly + 12), (32, 25, 215), 1, cv2.LINE_AA)
    cv2.circle(out, (lx, ly), radius, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.circle(out, (lx, ly), radius + 2, (32, 25, 215), 2, cv2.LINE_AA)

    tag = f"{mag_factor:.1f}x"
    cv2.rectangle(out, (lx - 24, dy2 - 22), (lx + 24, dy2 - 2), (20, 20, 24), -1)
    cv2.putText(out, tag, (lx - 18, dy2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def compute_roi_sharpness(
    frame: np.ndarray,
    center_norm: Tuple[float, float],
    roi_frac: float = 0.18,
) -> float:
    """
    Compute multi-scale Tenengrad (Sobel gradient energy at 1x and 0.5x scale)
    around center_norm. Much higher SNR and wider capture shoulders than plain
    Laplacian, so Click-to-Focus reliably locks onto low-contrast surfaces too.
    """
    if frame is None or frame.size == 0:
        return 0.0
    h, w = frame.shape[:2]
    side = max(80, min(280, int(min(w, h) * roi_frac)))
    half = side // 2
    cx = int(np.clip(center_norm[0] * w, half, max(half, w - half)))
    cy = int(np.clip(center_norm[1] * h, half, max(half, h - half)))
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, x1 + side)
    y2 = min(h, y1 + side)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    if roi.ndim == 3:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = roi

    # 1x scale Tenengrad (fine detail)
    gb = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3)
    ten1 = float(np.mean(gx * gx + gy * gy))

    # 0.5x scale Tenengrad (wide-shoulder medium texture & noise rejection)
    if gray.shape[0] >= 32 and gray.shape[1] >= 32:
        g2 = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        gx2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0, ksize=3)
        gy2 = cv2.Sobel(g2, cv2.CV_32F, 0, 1, ksize=3)
        ten2 = float(np.mean(gx2 * gx2 + gy2 * gy2))
    else:
        ten2 = 0.0

    return ten1 + ten2


def draw_focus_reticle(
    display_frame: np.ndarray,
    focus_norm: Tuple[float, float],
    state: str = "searching",
    elapsed: float = 0.0,
) -> np.ndarray:
    """Draw a modern DSLR-style corner-bracket focus reticle on screen_frame (not saved to captures)."""
    out = display_frame.copy()
    h, w = out.shape[:2]
    cx = int(np.clip(focus_norm[0] * w, 0, w - 1))
    cy = int(np.clip(focus_norm[1] * h, 0, h - 1))

    base_half = max(30, min(72, int(min(w, h) * 0.075)))
    if state == "searching":
        pulse = int(round(math.sin(elapsed * 12.0) * 5.0))
        half = max(24, base_half + pulse)
        col = (0, 215, 255)  # Amber/gold BGR
        tag = "AF..."
    elif state == "locked":
        half = base_half
        col = (80, 235, 100)  # Crisp green BGR
        tag = "FOCUS"
    else:
        half = base_half
        col = (80, 100, 255)  # Soft red BGR
        tag = "NO AF"

    x1 = max(4, cx - half)
    y1 = max(4, cy - half)
    x2 = min(w - 5, cx + half)
    y2 = min(h - 5, cy + half)
    corner = max(10, (x2 - x1) // 4)

    # Dark outer shadow for contrast on bright microscope surfaces
    for thick, c in ((4, (12, 14, 18)), (2, col)):
        # Top-left
        cv2.line(out, (x1, y1), (x1 + corner, y1), c, thick, cv2.LINE_AA)
        cv2.line(out, (x1, y1), (x1, y1 + corner), c, thick, cv2.LINE_AA)
        # Top-right
        cv2.line(out, (x2, y1), (x2 - corner, y1), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y1), (x2, y1 + corner), c, thick, cv2.LINE_AA)
        # Bottom-left
        cv2.line(out, (x1, y2), (x1 + corner, y2), c, thick, cv2.LINE_AA)
        cv2.line(out, (x1, y2), (x1, y2 - corner), c, thick, cv2.LINE_AA)
        # Bottom-right
        cv2.line(out, (x2, y2), (x2 - corner, y2), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y2), (x2, y2 - corner), c, thick, cv2.LINE_AA)

    # Subtle center crosshair
    cv2.line(out, (cx - 7, cy), (cx + 7, cy), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx, cy - 7), (cx, cy + 7), col, 1, cv2.LINE_AA)

    # Compact pill label above (or below if near top edge)
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    tx = max(6, min(w - tw - 12, cx - tw // 2 - 4))
    ty = y1 - 8 if y1 - th - 14 > 0 else y2 + th + 12
    cv2.rectangle(out, (tx - 4, ty - th - 4), (tx + tw + 6, ty + 4), (16, 18, 22), -1)
    cv2.rectangle(out, (tx - 4, ty - th - 4), (tx + tw + 6, ty + 4), col, 1)
    cv2.putText(out, tag, (tx + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _zxing_decode(
    gray: np.ndarray,
    try_denoise: bool = False,
    global_hist: bool = False,
) -> Optional[str]:
    if _zxingcpp is None or gray is None or gray.size == 0:
        return None
    try:
        binarizer = (
            _zxingcpp.Binarizer.GlobalHistogram
            if global_hist
            else _zxingcpp.Binarizer.LocalAverage
        )
        results = _zxingcpp.read_barcodes(
            gray,
            try_rotate=True,
            try_downscale=True,
            try_invert=True,
            try_denoise=try_denoise,
            binarizer=binarizer,
        )
        for res in results:
            if res.text and res.text.strip():
                return res.text.strip()
    except Exception:
        pass
    return None


def _aruco_decode(gray: np.ndarray, aruco_detector) -> Optional[str]:
    if aruco_detector is None or gray is None or gray.size == 0:
        return None
    try:
        text, _pts, _ = aruco_detector.detectAndDecode(gray)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    return None


def _rotate_bound_gray(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = gray.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nw = int(math.ceil(h * sin_a + w * cos_a))
    nh = int(math.ceil(h * cos_a + w * sin_a))
    M[0, 2] += (nw * 0.5) - cx
    M[1, 2] += (nh * 0.5) - cy
    border_val = int(np.median(gray))
    return cv2.warpAffine(
        gray, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_val
    )


QR_SCAN_OVERLAY_FRAC = 0.94
QR_SCAN_ROI_FRAC = 0.92


def _resize_max_dim(img: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize image preserving aspect ratio so max(w, h) <= max_dim."""
    h, w = img.shape[:2]
    m = max(w, h)
    if m <= max_dim:
        return img
    sc = max_dim / float(m)
    return cv2.resize(img, (max(1, int(round(w * sc))), max(1, int(round(h * sc)))), interpolation=cv2.INTER_AREA)


def _norm_percentile(channel: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """Stretch channel intensity between percentiles [lo, hi] into 0..255 uint8."""
    p_lo, p_hi = np.percentile(channel, (lo, hi))
    if p_hi <= p_lo + 1e-3:
        return np.clip(channel, 0, 255).astype(np.uint8)
    return np.clip((channel.astype(np.float32) - p_lo) * (255.0 / (p_hi - p_lo)), 0.0, 255.0).astype(np.uint8)


def _extract_qr_scan_roi(frame: np.ndarray, roi_frac: float = QR_SCAN_ROI_FRAC) -> np.ndarray:
    """Crop a center square ROI (used by the specialized glare-compensated PCB sub-window preset)."""
    h, w = frame.shape[:2]
    side = max(240, int(min(w, h) * roi_frac))
    side = min(side, w, h)
    x1 = max(0, (w - side) // 2)
    y1 = max(0, (h - side) // 2)
    return frame[y1 : y1 + side, x1 : x1 + side]


def _glare_compensated_pcb_score(
    bgr: np.ndarray,
    g_thr: float = 120.0,
    glare_cap: float = 90.0,
) -> np.ndarray:
    """
    Backend color/brightness transform for laser-etched codes on green/colored PCB under specular glare:
    combines green-minus-red chroma separation (G - R) with a capped glare-brightness boost so both
    dark green solder mask and bright specular glare map above the etched modules.
    """
    f = bgr.astype(np.float32)
    g_ch = f[:, :, 1]
    r_ch = f[:, :, 2]
    return (g_ch - r_ch) + np.clip(g_ch - g_thr, 0.0, glare_cap)


def detect_center_qr_or_barcode(
    frame: np.ndarray,
    qr_detector: cv2.QRCodeDetector,
    barcode_detector=None,
    roi_frac: float = QR_SCAN_ROI_FRAC,
    aruco_detector=None,
) -> Optional[str]:
    """
    Full-frame backend preset pipeline for wide 1D Barcodes, QR Codes, and DataMatrix (ECC200)
    under microscope lighting (clean labels, wide 1D barcodes, grainy brushed metal,
    copper-on-green PCB, laser-rastered modules, and specular glare).

    Scans the entire frame (preserving full 16:9 width for wide barcodes) without altering the
    live display frame, returning immediately on the first decoded hit:
      Preset 1: Full-frame standard luminance (800px) — instant decode on clean codes & wide barcodes
      Preset 2: Full-frame grainy-metal denoiser (420px Gaussian 5x5 + Otsu / GlobalHistogram)
      Preset 3: Full-frame local brightness & contrast boost (CLAHE 800px)
      Preset 4: Full-frame color / hue separation (CIE LAB a* & b* with percentile contrast stretch)
      Preset 5: Glare-compensated PCB chroma + raster-line merge (overlapping sub-windows)
      Preset 6: High-res full-frame (1280px) for tiny/dense 4K codes & fine 1D barcodes
      Preset 7: Arbitrary-angle rotations (45 deg, +/-22.5 deg) on CLAHE & LAB a*
      Preset 8: OpenCV / ArUco fallback when zxing-cpp is unavailable
    """
    if frame is None or frame.size == 0:
        return None
    h, w = frame.shape[:2]

    # --- Preset 1: Full-frame standard luminance (max 1024px, preserves 16:9 width for wide barcodes) ---
    f800 = _resize_max_dim(frame, 1024)
    g800 = cv2.cvtColor(f800, cv2.COLOR_BGR2GRAY) if f800.ndim == 3 else f800

    if _zxingcpp is not None:
        code = _zxing_decode(g800)
        if code:
            return code

    code = _aruco_decode(g800, aruco_detector)
    if code:
        return code

    # --- Preset 2: Full-frame grainy-metal / large-module denoiser (max 480px Gaussian + Otsu) ---
    if _zxingcpp is not None:
        g420 = _resize_max_dim(g800, 480)
        g420_blur = cv2.GaussianBlur(g420, (5, 5), 0)
        _, otsu420 = cv2.threshold(g420_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        code = _zxing_decode(otsu420)
        if code:
            return code
        code = _zxing_decode(g420_blur, global_hist=True)
        if code:
            return code

    # --- Preset 3: Full-frame local brightness & contrast normalization (CLAHE 800px) ---
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    c800 = clahe.apply(g800)

    if _zxingcpp is not None:
        code = _zxing_decode(c800, try_denoise=True)
        if code:
            return code
        code = _zxing_decode(c800, try_denoise=True, global_hist=True)
        if code:
            return code

    code = _aruco_decode(c800, aruco_detector)
    if code:
        return code

    # --- Preset 4 & 5: Color / Hue / Glare-compensated PCB presets ---
    a800 = None
    if f800.ndim == 3 and _zxingcpp is not None:
        lab800 = cv2.cvtColor(f800, cv2.COLOR_BGR2LAB)
        a800 = _norm_percentile(lab800[:, :, 1], 2.0, 98.0)
        code = _zxing_decode(a800, try_denoise=True)
        if code:
            return code

        # Preset 5: Center ROI luminance + glare-compensated PCB chroma + laser raster-line smoothing
        # Single clean downscale from center ROI avoids double-resize aliasing on fine laser scanlines.
        roi = _extract_qr_scan_roi(frame, roi_frac=roi_frac)
        r560 = _resize_max_dim(roi, 560)
        g560 = cv2.cvtColor(r560, cv2.COLOR_BGR2GRAY)
        code = _zxing_decode(g560)
        if code:
            return code
        sc = _glare_compensated_pcb_score(r560, g_thr=120.0, glare_cap=90.0)
        s_dim = min(r560.shape[0], r560.shape[1])
        win = max(64, int(s_dim * 0.74))
        hi = max(0, s_dim - win)
        mid = hi // 2
        for x0, y0, sz in (
            (0, 0, s_dim),
            (mid, mid, win),
            (hi, mid, win),
            (0, mid, win),
            (hi, 0, win),
            (0, 0, win),
        ):
            sub = sc[y0 : y0 + sz, x0 : x0 + sz]
            norm = _norm_percentile(sub, 2.0, 98.0)
            sm = cv2.GaussianBlur(
                cv2.resize(norm, (220, 220), interpolation=cv2.INTER_AREA),
                (5, 5),
                0,
            )
            code = _zxing_decode(sm, global_hist=True)
            if code:
                return code
            code = _zxing_decode(sm, try_denoise=True)
            if code:
                return code

        # CIE LAB b* (Blue <-> Yellow/Gold)
        b800 = _norm_percentile(lab800[:, :, 2], 2.0, 98.0)
        code = _zxing_decode(b800, try_denoise=True)
        if code:
            return code

    # --- Preset 6: High-res full-frame (1280px) for tiny/dense 4K codes & fine 1D barcodes ---
    c1280 = c800
    if max(w, h) > 900:
        f1280 = _resize_max_dim(frame, 1280)
        g1280 = cv2.cvtColor(f1280, cv2.COLOR_BGR2GRAY) if f1280.ndim == 3 else f1280
        c1280 = clahe.apply(g1280)
        if _zxingcpp is not None:
            code = _zxing_decode(g1280, try_denoise=True)
            if code:
                return code
            code = _zxing_decode(c1280, try_denoise=True)
            if code:
                return code
        code = _aruco_decode(c1280, aruco_detector)
        if code:
            return code

    # --- Preset 7: Arbitrary-angle rotations (45, +22.5, -22.5 deg) ---
    for angle in (45.0, 22.5, -22.5):
        rotated = _rotate_bound_gray(c800, angle)
        if _zxingcpp is not None:
            code = _zxing_decode(rotated, try_denoise=True)
            if code:
                return code
        if angle == 45.0:
            code = _aruco_decode(rotated, aruco_detector)
            if code:
                return code
            if a800 is not None and _zxingcpp is not None:
                code = _zxing_decode(_rotate_bound_gray(a800, 45.0), try_denoise=True)
                if code:
                    return code

    # --- Preset 8: OpenCV fallback when zxing-cpp is not available ---
    if _zxingcpp is None:
        for img_in in (f800, c800, c1280):
            if img_in is None:
                continue
            try:
                text, _pts, _ = qr_detector.detectAndDecode(img_in)
                if text and text.strip():
                    return text.strip()
            except Exception:
                pass

        if barcode_detector is not None:
            for img_in in (f800, c800, c1280):
                if img_in is None:
                    continue
                try:
                    ok, decoded_info, _types, _pts = barcode_detector.detectAndDecodeWithType(img_in)
                    if ok and decoded_info:
                        for item in decoded_info:
                            if item and str(item).strip():
                                return str(item).strip()
                except Exception:
                    pass

    return None


def draw_qr_scanner_overlay(
    display_frame: np.ndarray,
    detected_code: Optional[str] = None,
    progress: float = 0.0,
    active_folder_name: str = "",
    is_same_as_active: bool = False,
) -> np.ndarray:
    """
    Draw sleek full-viewport corner brackets indicating full-screen QR/Barcode scanning
    (supports wide 1D barcodes & 2D codes anywhere on screen). Never burned into saved captures.
    """
    out = display_frame.copy()
    h, w = out.shape[:2]
    ui_scale = max(0.75, h / 900.0)

    # Full-screen scan brackets with a clean subtle margin from edges
    mx = max(16, int(w * 0.03))
    my = max(16, int(h * 0.04))
    x1, y1 = mx, my
    x2, y2 = w - mx, h - my
    corner = max(24, int(min(w, h) * 0.06))

    if detected_code and is_same_as_active:
        col = (80, 235, 100)  # Green: already active subfolder
    elif detected_code:
        col = (0, 215, 255)   # Amber/gold: detected
    else:
        col = (180, 195, 210) # Subtle neutral: active full-screen scan

    outer_t = max(3, int(round(4 * ui_scale)))
    inner_t = max(2, int(round(2 * ui_scale)))
    for thick, c in ((outer_t, (14, 16, 20)), (inner_t, col)):
        cv2.line(out, (x1, y1), (x1 + corner, y1), c, thick, cv2.LINE_AA)
        cv2.line(out, (x1, y1), (x1, y1 + corner), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y1), (x2 - corner, y1), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y1), (x2, y1 + corner), c, thick, cv2.LINE_AA)
        cv2.line(out, (x1, y2), (x1 + corner, y2), c, thick, cv2.LINE_AA)
        cv2.line(out, (x1, y2), (x1, y2 - corner), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y2), (x2 - corner, y2), c, thick, cv2.LINE_AA)
        cv2.line(out, (x2, y2), (x2, y2 - corner), c, thick, cv2.LINE_AA)

    # Subtle top-left status pill
    if detected_code:
        short = detected_code if len(detected_code) <= 32 else detected_code[:29] + "..."
        label = f"Folder activ: {short}" if is_same_as_active else f"QR/Barcode: {short}"
    else:
        label = f"Scan activ ({active_folder_name})" if active_folder_name else "Scan QR / Barcode (Full Screen)"

    font_scale = 0.50 * ui_scale
    font_thick = max(1, int(round(1.3 * ui_scale)))
    pad = max(6, int(round(7 * ui_scale)))
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
    tx1 = x1 + pad
    ty1 = y1 + pad
    tx2 = min(w - mx, tx1 + tw + pad * 2)
    ty2 = min(h - my, ty1 + th + pad * 2)
    roi_pill = out[ty1:ty2, tx1:tx2]
    if roi_pill.size > 0:
        dark = np.full_like(roi_pill, (16, 18, 22))
        cv2.addWeighted(dark, 0.72, roi_pill, 0.28, 0, roi_pill)
        cv2.rectangle(out, (tx1, ty1), (tx2, ty2), col, 1, cv2.LINE_AA)
        cv2.putText(out, label, (tx1 + pad, ty2 - pad), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (245, 248, 252), font_thick, cv2.LINE_AA)

    return out


def draw_qr_toast_overlay(
    display_frame: np.ndarray,
    title: str,
    code_text: str,
    subtitle: str,
    hint: str = "",
    progress: Optional[float] = None,
    accent_bgr: Tuple[int, int, int] = (32, 25, 215),
) -> np.ndarray:
    """
    Draw a sleek semi-transparent glass notification HUD in the top-right corner of the video
    (no modal mini-window popup). Drawn only on screen_frame.
    """
    out = display_frame.copy()
    h, w = out.shape[:2]
    ui_scale = max(0.75, min(1.35, h / 720.0))

    card_w = min(w - 36, int(round(390 * ui_scale)))
    card_h = int(round((118 if progress is not None else 86) * ui_scale))
    margin = max(18, int(round(22 * ui_scale)))
    x2 = w - margin
    x1 = max(margin, x2 - card_w)
    y1 = margin
    y2 = min(h - margin, y1 + card_h)

    roi = out[y1:y2, x1:x2]
    if roi.size == 0:
        return out

    # Semi-transparent dark glass background
    glass = np.full_like(roi, (20, 23, 30))
    cv2.addWeighted(glass, 0.78, roi, 0.22, 0, roi)

    # Subtle outer border + crisp left accent bar
    cv2.rectangle(out, (x1, y1), (x2, y2), (65, 74, 92), 1, cv2.LINE_AA)
    bar_w = max(4, int(round(4 * ui_scale)))
    cv2.rectangle(out, (x1, y1), (x1 + bar_w, y2), accent_bgr, -1)

    pad_x = x1 + bar_w + int(round(12 * ui_scale))
    cur_y = y1 + int(round(22 * ui_scale))

    # Title (accent/muted small uppercase)
    cv2.putText(
        out, title, (pad_x, cur_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44 * ui_scale, (175, 185, 200), max(1, int(round(1.1 * ui_scale))), cv2.LINE_AA,
    )

    # Scanned code value (bold white)
    cur_y += int(round(24 * ui_scale))
    shown_code = code_text if len(code_text) <= 30 else code_text[:27] + "..."
    cv2.putText(
        out, shown_code, (pad_x, cur_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.60 * ui_scale, (255, 255, 255), max(1, int(round(1.6 * ui_scale))), cv2.LINE_AA,
    )

    # Subtitle (action / countdown)
    cur_y += int(round(22 * ui_scale))
    cv2.putText(
        out, subtitle, (pad_x, cur_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46 * ui_scale, (215, 222, 234), max(1, int(round(1.1 * ui_scale))), cv2.LINE_AA,
    )

    # Optional countdown progress bar + ESC hint
    if progress is not None:
        cur_y += int(round(12 * ui_scale))
        px1 = pad_x
        px2 = x2 - int(round(14 * ui_scale))
        bh = max(5, int(round(6 * ui_scale)))
        cv2.rectangle(out, (px1, cur_y), (px2, cur_y + bh), (48, 54, 68), -1)
        fill_w = int(round((px2 - px1) * max(0.0, min(1.0, progress))))
        if fill_w > 0:
            cv2.rectangle(out, (px1, cur_y), (px1 + fill_w, cur_y + bh), accent_bgr, -1)
        if hint:
            cur_y += bh + int(round(18 * ui_scale))
            cv2.putText(
                out, hint, (pad_x, cur_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42 * ui_scale, (60, 185, 255), max(1, int(round(1.1 * ui_scale))), cv2.LINE_AA,
            )

    return out


def prepare_brand_badge(logo_path: str) -> Optional[np.ndarray]:
    """Load a brand logo (JPG or transparent PNG) onto a crisp white padded badge."""
    img = cv2.imread(logo_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        bgr = img[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        comp = (bgr * alpha + white * (1.0 - alpha)).astype(np.uint8)
    else:
        comp = img
    pad_x, pad_y = 24, 16
    return cv2.copyMakeBorder(
        comp, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


prepare_kendrion_badge = prepare_brand_badge
