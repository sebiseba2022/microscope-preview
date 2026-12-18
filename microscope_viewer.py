"""
Microscope Viewer (Kendrion / Knorr-Bremse Internal Edition)
Author: Chitu Florian Sebastian

Modern CustomTkinter UI with:
- Instant DirectShow microscope auto-detection & cached COM UVC control (< 5ms latency)
- Background frame capture thread for lowest-latency live preview
- Dual branding (Kendrion Red / Knorr-Bremse Blue) across UI, taskbar icon & video corner badge
- Top dropdown menu bar (File, Edit, View, Brand, Settings, Info)
- Full microscope tools: Snap, Record MP4, Freeze, Magnifier, Measure + Calibration, HDR, AWB, AE, AF, Zoom/Pan, 12 Filters & 9 Masks
"""

from __future__ import annotations

import atexit
import ctypes
import math
import os
import re
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog
from typing import Dict, List, Optional, Tuple

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image, ImageTk

from app_config import (
    APP_NAME,
    APP_VERSION,
    AUTHOR_NAME,
    BRANDS,
    CREDITS_TEXT_RO,
    SHORTCUTS_TEXT_RO,
    TERMS_AND_CONDITIONS_RO,
    TERMS_VERSION,
    load_config,
    resource_path,
    save_config,
)
from camera_backend import (
    CameraDevice,
    DirectShowController,
    PropertySpec,
    list_cameras,
    pick_best_microscope_camera,
)
from image_processing import (
    AWB_MODES,
    FILTER_OPTIONS,
    MeasurementLine,
    ProcessingParams,
    apply_awb_and_color,
    apply_filter,
    apply_hdr,
    apply_masks_and_overlays,
    apply_sensor_adjustments,
    compute_roi_sharpness,
    detect_center_qr_or_barcode,
    draw_focus_reticle,
    draw_magnifier,
    draw_qr_scanner_overlay,
    draw_qr_toast_overlay,
    format_distance,
    prepare_brand_badge,
    process_base_frame,
)

# Modern rounded dark theme palette
BG_APP = "#101217"
BG_SURFACE = "#171A21"
BG_CARD = "#1F232C"
BG_ELEVATED = "#272C38"
BORDER_SUBTLE = "#2D3342"
TEXT_PRIMARY = "#F3F5F8"
TEXT_SECONDARY = "#A3ACBC"
TEXT_MUTED = "#6E7787"
SUCCESS_GREEN = "#2EA043"
WARN_AMBER = "#D98A1B"

TARGET_FPS = 30.0
SOFTWARE_SENSOR_PROPS = frozenset({"gamma", "hue", "gain"})
RESOLUTION_OPTIONS = ["Max", "3840x2160", "2560x1440", "1920x1080", "1280x720", "1024x768", "640x480"]
MAX_RES_FALLBACK_CANDIDATES = (
    (3840, 2160),
    (2592, 1944),
    (2560, 1440),
    (1920, 1080),
    (1280, 720),
)


def set_windows_app_id(app_id: str = "ChituFlorianSebastian.MicroscopeViewer.1"):
    """Ensure Windows taskbar uses our custom icon instead of the default Python icon."""
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def apply_window_icons(win: tk.Misc, ico_path: str, png_path: str) -> Optional[ImageTk.PhotoImage]:
    """Set both titlebar (.ico) and taskbar (iconphoto) icons cleanly on Windows."""
    photo_ref = None
    if os.path.exists(ico_path):
        try:
            win.iconbitmap(default=ico_path)
        except Exception:
            try:
                win.iconbitmap(ico_path)
            except Exception:
                pass
    if os.path.exists(png_path):
        try:
            pil = Image.open(png_path).convert("RGBA")
            photo_ref = ImageTk.PhotoImage(pil)
            win.iconphoto(True, photo_ref)
        except Exception:
            pass
    return photo_ref


# ---------------------------------------------------------------------------
# Threaded Camera Grabber (always delivers the freshest frame with 0 backlog)
# ---------------------------------------------------------------------------

class CameraGrabber:
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._seq: int = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.is_set():
            try:
                if not self.cap.isOpened():
                    time.sleep(0.02)
                    continue
                ret, frame = self.cap.read()
            except Exception:
                break
            if self._stop.is_set():
                break
            if ret and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._seq += 1
            else:
                time.sleep(0.005)

    def get_latest(self) -> Tuple[Optional[np.ndarray], int]:
        with self._lock:
            return self._frame, self._seq

    def stop(self, timeout: float = 2.5) -> bool:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        return not self._thread.is_alive()


# ---------------------------------------------------------------------------
# Wall-Clock Paced Background Video Recorder (always exact 1.0x playback)
# ---------------------------------------------------------------------------

class VideoRecorder:
    """
    Records processed frames to an MP4 file on a dedicated background thread
    paced by a monotonic wall clock (`time.perf_counter()`).

    Uses Windows Media Foundation hardware-accelerated H.264 (`CAP_MSMF` + `avc1`)
    when available (10x faster than software `mp4v` at 1440p/4K, easily sustaining
    30 FPS), with automatic fallback to `mp4v`. All VideoWriter create/write/release
    calls stay on the worker thread so Media Foundation COM stays thread-affine.
    """

    def __init__(self, path: str, width: int, height: int, fps: float = TARGET_FPS):
        self.path = path
        # H.264 (YUV420) requires even dimensions
        self.width = max(2, int(width) & ~1)
        self.height = max(2, int(height) & ~1)
        self.fps = float(fps)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._stop = threading.Event()
        self._has_frame = threading.Event()
        self._opened_ev = threading.Event()
        self._start_time: Optional[float] = None
        self._frames_written: int = 0
        self.is_opened: bool = False

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._opened_ev.wait(timeout=4.0)

    def _create_writer(self) -> Optional[cv2.VideoWriter]:
        # 1. Fast hardware-accelerated H.264 via Windows Media Foundation
        try:
            wr = cv2.VideoWriter(
                self.path,
                cv2.CAP_MSMF,
                cv2.VideoWriter_fourcc(*"avc1"),
                self.fps,
                (self.width, self.height),
            )
            if wr.isOpened():
                return wr
            wr.release()
        except Exception:
            pass

        # 2. Fallback to software mp4v
        try:
            wr = cv2.VideoWriter(
                self.path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
            )
            if wr.isOpened():
                return wr
            wr.release()
        except Exception:
            pass
        return None

    def submit(self, frame: np.ndarray):
        if self._stop.is_set() or not self.is_opened:
            return
        frame_copy = frame.copy()
        with self._lock:
            self._latest_frame = frame_copy
        self._has_frame.set()

    def _loop(self):
        writer = self._create_writer()
        self.is_opened = writer is not None
        self._opened_ev.set()
        if writer is None:
            return

        frame_interval = 1.0 / self.fps
        try:
            while not self._stop.is_set() and not self._has_frame.is_set():
                self._has_frame.wait(timeout=0.05)

            if self._stop.is_set():
                return

            self._start_time = time.perf_counter()

            while not self._stop.is_set():
                now = time.perf_counter()
                target_time = self._start_time + self._frames_written * frame_interval
                wait = target_time - now
                if wait > 0:
                    self._stop.wait(timeout=wait)
                    if self._stop.is_set():
                        break

                with self._lock:
                    frame = self._latest_frame
                if frame is None:
                    continue

                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

                try:
                    writer.write(frame)
                except Exception:
                    break
                self._frames_written += 1
        finally:
            try:
                writer.release()
            except Exception:
                pass
            self.is_opened = False

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        self._has_frame.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self.is_opened = False


# ---------------------------------------------------------------------------
# Backlash-Free Unidirectional Upward Autofocus (Click-to-Focus)
# ---------------------------------------------------------------------------

class ClickFocusSearch:
    """
    Non-blocking state machine designed for UVC microscope stepper/VCM lenses
    (e.g. YW5801AFC) that exhibit directional gear backlash when reversing.

    Algorithm:
    1. Coarse scan strictly UPWARD from min_val (0 -> max_val) with early-stop
       as soon as a clear sharpness peak is passed.
    2. Re-approach from below the coarse peak and fine-scan strictly UPWARD
       to pinpoint the exact sharpest focus value.
    3. Final backlash-cleared approach: step briefly below best_val, then move
       UPWARD onto best_val so the lens lands on the exact same physical plane.
    """

    def __init__(self, min_val: int, max_val: int, step: int, current_val: int):
        self.min_val = int(min_val)
        self.max_val = int(max_val)
        self.step = max(1, int(step))
        self.span = max(1, self.max_val - self.min_val)

        # Coarse step ~80 for 0..1280 (17 points max, stops early once peak is passed)
        self.coarse_step = max(self.step * 4, self.span // 16)
        self.fine_step = max(self.step, self.coarse_step // 4)  # ~20 for 0..1280

        self.scores: Dict[int, float] = {}
        self.best_val: int = self._clamp(current_val)
        self.best_score: float = -1.0

        self._phase: str = "coarse_up"
        self._queue: List[int] = []
        self._baseline: Optional[float] = None
        self._drops_after_peak: int = 0
        self._pre_lock_done: bool = False
        self._steps_taken: int = 0
        self._max_steps: int = 34

        # Queue strictly upward coarse sweep from min_val -> max_val
        v = self.min_val
        while v < self.max_val:
            self._queue.append(self._clamp(v))
            v += self.coarse_step
        if not self._queue or self._queue[-1] != self.max_val:
            self._queue.append(self.max_val)

    def _clamp(self, val: int) -> int:
        clamped = max(self.min_val, min(self.max_val, int(round(val))))
        offset = ((clamped - self.min_val) // self.step) * self.step
        return self.min_val + offset

    def next_candidate(self) -> Optional[int]:
        if self._steps_taken >= self._max_steps:
            return None
        if not self._queue:
            return None
        self._steps_taken += 1
        return self._queue.pop(0)

    @property
    def is_pre_lock_step(self) -> bool:
        return self._phase == "pre_lock"

    def record(self, val: int, score: float):
        if self._phase == "pre_lock":
            # Pre-lock only clears backlash; don't overwrite best_val/best_score
            return

        self.scores[val] = score
        if self._baseline is None:
            self._baseline = score
        else:
            self._baseline = min(self._baseline, score)

        if score > self.best_score:
            self.best_score = score
            self.best_val = val
            self._drops_after_peak = 0
        else:
            # Count consecutive sharp drops after passing a strong peak
            base = max(self._baseline or 1.0, 20.0)
            if self.best_score > max(250.0, base * 4.0) and score < self.best_score * 0.45:
                self._drops_after_peak += 1
            else:
                self._drops_after_peak = 0

        if self._phase == "coarse_up":
            if self._drops_after_peak >= 2 or not self._queue:
                self._start_fine_up()
        elif self._phase == "fine_up":
            if self._drops_after_peak >= 2 or not self._queue:
                self._start_pre_lock(current_val=val)

    def _start_fine_up(self):
        self._phase = "fine_up"
        self._queue.clear()
        self._drops_after_peak = 0
        # Reset fine best tracking so the fine upward pass picks its own exact peak
        low = self._clamp(self.best_val - self.coarse_step)
        high = self._clamp(self.best_val + self.coarse_step)
        self.best_score = -1.0
        v = low
        while v <= high:
            self._queue.append(self._clamp(v))
            v += self.fine_step
        if self._queue and self._queue[-1] < high:
            self._queue.append(high)

    def _start_pre_lock(self, current_val: int):
        self._queue.clear()
        # If the lens moved past best_val, step below best_val first so the final
        # lock command approaches best_val UPWARD with zero gear backlash.
        if current_val > self.best_val:
            self._phase = "pre_lock"
            pre = self._clamp(self.best_val - self.coarse_step)
            self._queue.append(pre)
        else:
            self._phase = "done"


def sanitize_folder_name(raw_code: str) -> str:
    """Convert a scanned QR/Barcode string into a safe Windows folder name."""
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", raw_code).strip()
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip(" ._")
    if not cleaned:
        return "UNKNOWN_SN"
    # Avoid reserved Windows device names
    if cleaned.upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}:
        cleaned = f"SN_{cleaned}"
    return cleaned[:80]


class QRBarcodeWorker:
    """
    Lightweight background scanner thread that decodes QR codes and 1D barcodes
    from the center of the live frame at ~5 Hz with zero UI render lag.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._pending_frame: Optional[np.ndarray] = None
        self._last_code: Optional[str] = None
        self._last_seen_at: float = 0.0
        self._busy: bool = False
        self._enabled = threading.Event()
        self._stop = threading.Event()
        self._qr = cv2.QRCodeDetector()
        self._aruco_qr = cv2.QRCodeDetectorAruco() if hasattr(cv2, "QRCodeDetectorAruco") else None
        self._bc = cv2.barcode.BarcodeDetector() if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector") else None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_enabled(self, enabled: bool):
        if enabled:
            with self._lock:
                self._pending_frame = None
                self._last_code = None
                self._last_seen_at = 0.0
            self._enabled.set()
        else:
            self._enabled.clear()
            with self._lock:
                self._pending_frame = None
                self._last_code = None
                self._last_seen_at = 0.0

    def submit(self, frame: np.ndarray):
        if not self._enabled.is_set():
            return
        with self._lock:
            if self._busy:
                return
            self._pending_frame = frame

    def get_result(self) -> Tuple[Optional[str], float]:
        with self._lock:
            return self._last_code, self._last_seen_at

    def clear_result(self):
        with self._lock:
            self._last_code = None
            self._last_seen_at = 0.0

    def _loop(self):
        while not self._stop.is_set():
            if not self._enabled.is_set():
                time.sleep(0.10)
                continue
            frame = None
            with self._lock:
                if self._pending_frame is not None:
                    frame = self._pending_frame
                    self._pending_frame = None
                    self._busy = True
            if frame is None:
                time.sleep(0.05)
                continue
            try:
                code = detect_center_qr_or_barcode(frame, self._qr, self._bc, aruco_detector=self._aruco_qr)
                if code and self._enabled.is_set():
                    with self._lock:
                        self._last_code = code
                        self._last_seen_at = time.time()
            finally:
                with self._lock:
                    self._busy = False
            time.sleep(0.12)

    def stop(self):
        self._enabled.clear()
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)


# ---------------------------------------------------------------------------
# Terms & Conditions Dialog (First-run gate, large always-visible buttons)
# ---------------------------------------------------------------------------

class TermsDialog(ctk.CTkToplevel):
    def __init__(self, parent: ctk.CTk, brand: Dict):
        super().__init__(parent)
        self.accepted = False
        self.brand = brand
        self.title(f"Termeni și Condiții – {brand['window_title']}")
        self.geometry("720x620")
        self.minsize(640, 540)
        self.configure(fg_color=BG_SURFACE)
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._decline)

        self._icon_ref = apply_window_icons(
            self, resource_path(brand["icon_ico"]), resource_path(brand["icon_png"])
        )

        # 1. Top Banner (Kendrion + Knorr-Bremse)
        top = ctk.CTkFrame(self, fg_color="#FFFFFF", corner_radius=0, height=70)
        top.pack(side=tk.TOP, fill=tk.X)
        top.pack_propagate(False)

        self._logos = []
        for key in ("kendrion", "knorr_bremse"):
            lp = resource_path(BRANDS[key]["logo_file"])
            if os.path.exists(lp):
                try:
                    pil = Image.open(lp).convert("RGBA")
                    pil.thumbnail((170, 38), Image.Resampling.LANCZOS)
                    ctk_img = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
                    self._logos.append(ctk_img)
                    side = tk.LEFT if key == "kendrion" else tk.RIGHT
                    ctk.CTkLabel(top, image=ctk_img, text="", fg_color="#FFFFFF").pack(
                        side=side, padx=22, pady=14
                    )
                except Exception:
                    pass

        ctk.CTkFrame(self, fg_color=brand["accent"], height=3, corner_radius=0).pack(side=tk.TOP, fill=tk.X)

        # 2. BOTTOM ACTION BAR PACKED FIRST -> guarantees buttons are ALWAYS large & visible!
        bottom = ctk.CTkFrame(self, fg_color=BG_CARD, corner_radius=0)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=0, pady=0)

        self.confirm_var = tk.BooleanVar(value=False)
        chk = ctk.CTkCheckBox(
            bottom,
            text="Confirm că utilizez aplicația exclusiv în cadrul Kendrion / Knorr-Bremse.",
            variable=self.confirm_var,
            command=self._toggle_btn,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        )
        chk.pack(anchor="w", padx=24, pady=(14, 12))

        btn_row = ctk.CTkFrame(bottom, fg_color="transparent")
        btn_row.pack(fill=tk.X, padx=24, pady=(0, 18))

        ctk.CTkButton(
            btn_row,
            text="Refuză și Ieși",
            command=self._decline,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            text_color=TEXT_PRIMARY,
            corner_radius=10,
            height=42,
            width=160,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        ).pack(side=tk.LEFT)

        self.accept_btn = ctk.CTkButton(
            btn_row,
            text="Accept și Continuă",
            command=self._accept,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            text_color="#FFFFFF",
            corner_radius=10,
            height=42,
            width=210,
            state="disabled",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        )
        self.accept_btn.pack(side=tk.RIGHT)

        # 3. MIDDLE: Scrollable Terms text
        mid = ctk.CTkFrame(self, fg_color="transparent")
        mid.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=22, pady=14)

        ctk.CTkLabel(
            mid,
            text="Vă rugăm să citiți și să acceptați Termenii și Condițiile înainte de utilizare:",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        txt = ctk.CTkTextbox(
            mid,
            fg_color=BG_APP,
            text_color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_width=1,
            corner_radius=10,
            wrap="word",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        txt.pack(fill=tk.BOTH, expand=True)
        txt.insert("1.0", TERMS_AND_CONDITIONS_RO)
        txt.configure(state="disabled")

        self.update_idletasks()
        x = (self.winfo_screenwidth() - 720) // 2
        y = (self.winfo_screenheight() - 620) // 2
        self.geometry(f"720x620+{max(0, x)}+{max(0, y)}")
        self.lift()
        self.focus_force()

    def _toggle_btn(self):
        self.accept_btn.configure(state="normal" if self.confirm_var.get() else "disabled")

    def _accept(self):
        self.accepted = True
        self.destroy()

    def _decline(self):
        self.accepted = False
        self.destroy()


# ---------------------------------------------------------------------------
# Settings Dialog (Camera & Save Options ONLY — no Terms & Conditions here!)
# ---------------------------------------------------------------------------

class SettingsDialog(ctk.CTkToplevel):
    def __init__(self, app: "MicroscopeViewer"):
        super().__init__(app.root)
        self.app = app
        brand = app.brand
        self.title("Setări – Cameră & Salvare")
        self.geometry("560x510")
        self.resizable(False, False)
        self.configure(fg_color=BG_SURFACE)
        self.transient(app.root)
        self.grab_set()

        self._icon_ref = apply_window_icons(
            self, resource_path(brand["icon_ico"]), resource_path(brand["icon_png"])
        )

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=18)

        # Section 1: Camera Selection
        ctk.CTkLabel(
            body,
            text="Selectare Cameră / Microscop",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        ctk.CTkLabel(
            body,
            text="Aplicația se conectează automat la microscop. Dacă s-a selectat altă cameră, o poți schimba mai jos:",
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            wraplength=500,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        self.cam_list_var = tk.StringVar()
        self.cam_menu = ctk.CTkOptionMenu(
            body,
            variable=self.cam_list_var,
            values=["Se încarcă..."],
            fg_color=BG_ELEVATED,
            button_color=brand["accent"],
            button_hover_color=brand["accent_hover"],
            dropdown_fg_color=BG_CARD,
            corner_radius=10,
            height=34,
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        self.cam_menu.pack(fill=tk.X, pady=(0, 10))
        self._populate_cameras()

        cam_btns = ctk.CTkFrame(body, fg_color="transparent")
        cam_btns.pack(fill=tk.X, pady=(0, 16))

        ctk.CTkButton(
            cam_btns,
            text="Conectează",
            command=self._connect_selected,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            corner_radius=10,
            height=34,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        ctk.CTkButton(
            cam_btns,
            text="Auto-detectează Microscop",
            command=self._auto_detect,
            fg_color=SUCCESS_GREEN,
            hover_color="#258638",
            corner_radius=10,
            height=34,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.LEFT, padx=(0, 8))

        ctk.CTkButton(
            cam_btns,
            text="Reîmprospătează",
            command=self._refresh_cameras,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=10,
            height=34,
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(side=tk.RIGHT)

        # Resolution
        res_row = ctk.CTkFrame(body, fg_color="transparent")
        res_row.pack(fill=tk.X, pady=(0, 14))
        ctk.CTkLabel(
            res_row,
            text="Rezoluție captură:",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(side=tk.LEFT)
        ctk.CTkOptionMenu(
            res_row,
            variable=self.app.res_var,
            values=RESOLUTION_OPTIONS,
            command=lambda _v: self.app.apply_resolution(),
            fg_color=BG_ELEVATED,
            button_color=brand["accent"],
            button_hover_color=brand["accent_hover"],
            corner_radius=10,
            width=150,
            height=32,
        ).pack(side=tk.RIGHT)

        # Divider
        ctk.CTkFrame(body, fg_color=BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(2, 14))

        # Section 2: Save Destination
        ctk.CTkLabel(
            body,
            text="Folder Destinație (Foto & Video)",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        dir_row = ctk.CTkFrame(body, fg_color="transparent")
        dir_row.pack(fill=tk.X, pady=(0, 12))
        self.dir_var = tk.StringVar(value=self.app.primary_captures_dir)
        ctk.CTkEntry(
            dir_row,
            textvariable=self.dir_var,
            state="readonly",
            fg_color=BG_APP,
            border_color=BORDER_SUBTLE,
            corner_radius=10,
            height=34,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ctk.CTkButton(
            dir_row,
            text="Alege folder...",
            command=self._choose_folder,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=10,
            height=34,
            width=120,
        ).pack(side=tk.RIGHT)

        ctk.CTkCheckBox(
            body,
            text="Include sigla pe fotografiile și videoclipurile salvate",
            variable=self.app.burn_logo_var,
            command=self.app.save_current_config,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(anchor="w", pady=4)

        ctk.CTkCheckBox(
            body,
            text="Include măștile / măsurătorile active pe fotografiile salvate",
            variable=self.app.burn_overlays_var,
            command=self.app.save_current_config,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(anchor="w", pady=4)

        # Divider + QR/Barcode Folder Generator toggle
        ctk.CTkFrame(body, fg_color=BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(10, 10))

        ctk.CTkSwitch(
            body,
            text="QR / Barcode Folder Generator (creare automată)",
            variable=self.app.qr_folder_gen_var,
            command=self.app.on_toggle_qr_folder_generator,
            progress_color=brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(anchor="w", pady=(0, 2))

        ctk.CTkLabel(
            body,
            text="Scanează instant codul QR/Barcode și creează automat un subfolder cu seria piesei după 3s (anulare cu ESC).",
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            wraplength=500,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 4))

        # Footer Close
        ctk.CTkButton(
            body,
            text="Închide",
            command=self.destroy,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            corner_radius=10,
            height=36,
            width=120,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.RIGHT, pady=(10, 0))

        self.update_idletasks()
        x = app.root.winfo_x() + (app.root.winfo_width() - 560) // 2
        y = app.root.winfo_y() + (app.root.winfo_height() - 510) // 2
        self.geometry(f"560x510+{max(0, x)}+{max(0, y)}")

    def _populate_cameras(self):
        cams = self.app.detected_cameras
        labels = [c.display_label for c in cams] if cams else ["Nicio cameră detectată"]
        self.cam_menu.configure(values=labels)
        for c in cams:
            if c.index == self.app.camera_index:
                self.cam_list_var.set(c.display_label)
                return
        self.cam_list_var.set(labels[0])

    def _refresh_cameras(self):
        self.app.detected_cameras = list_cameras()
        self._populate_cameras()

    def _connect_selected(self):
        sel = self.cam_list_var.get()
        for c in self.app.detected_cameras:
            if c.display_label == sel:
                self.app.connect_camera(c.index, c.name, remember=True)
                return

    def _auto_detect(self):
        self.app.auto_connect_microscope(force=True)
        self._populate_cameras()

    def _choose_folder(self):
        chosen = filedialog.askdirectory(initialdir=self.app.captures_dir, title="Selectează folderul destinație")
        if chosen:
            self.app.set_captures_dir(chosen)
            self.dir_var.set(chosen)


# ---------------------------------------------------------------------------
# Info Text Dialog (Credits, Terms & Conditions, Keyboard Shortcuts)
# ---------------------------------------------------------------------------

class InfoDialog(ctk.CTkToplevel):
    def __init__(self, parent: ctk.CTk, brand: Dict, title: str, content: str, show_both_logos: bool = False):
        super().__init__(parent)
        self.title(title)
        self.geometry("620x500")
        self.resizable(False, False)
        self.configure(fg_color=BG_SURFACE)
        self.transient(parent)
        self.grab_set()

        self._icon_ref = apply_window_icons(
            self, resource_path(brand["icon_ico"]), resource_path(brand["icon_png"])
        )

        top = ctk.CTkFrame(self, fg_color="#FFFFFF", corner_radius=0, height=62)
        top.pack(side=tk.TOP, fill=tk.X)
        top.pack_propagate(False)

        self._logos = []
        keys = ("kendrion", "knorr_bremse") if show_both_logos else (brand["key"],)
        for k in keys:
            lp = resource_path(BRANDS[k]["logo_file"])
            if os.path.exists(lp):
                try:
                    pil = Image.open(lp).convert("RGBA")
                    pil.thumbnail((155, 34), Image.Resampling.LANCZOS)
                    img = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
                    self._logos.append(img)
                    side = tk.LEFT if k == keys[0] else tk.RIGHT
                    ctk.CTkLabel(top, image=img, text="", fg_color="#FFFFFF").pack(side=side, padx=20, pady=12)
                except Exception:
                    pass

        ctk.CTkFrame(self, fg_color=brand["accent"], height=3, corner_radius=0).pack(side=tk.TOP, fill=tk.X)

        bottom = ctk.CTkFrame(self, fg_color="transparent")
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=20, pady=14)
        ctk.CTkButton(
            bottom,
            text="Închide",
            command=self.destroy,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            corner_radius=10,
            height=36,
            width=120,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.RIGHT)

        txt = ctk.CTkTextbox(
            self,
            fg_color=BG_APP,
            text_color=TEXT_PRIMARY,
            border_color=BORDER_SUBTLE,
            border_width=1,
            corner_radius=10,
            wrap="word",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        txt.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=20, pady=(14, 0))
        txt.insert("1.0", content)
        txt.configure(state="disabled")

        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 620) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 500) // 2
        self.geometry(f"620x500+{max(0, x)}+{max(0, y)}")


# ---------------------------------------------------------------------------
# Auto-Countdown QR / Barcode Folder Popup (3s auto-create, ESC to cancel)
# ---------------------------------------------------------------------------

class QRCountdownPopup(ctk.CTkToplevel):
    def __init__(
        self,
        parent: ctk.CTk,
        brand: Dict,
        raw_code: str,
        folder_name: str,
        target_path: str,
        folder_exists: bool,
        on_confirm,
        on_cancel,
        countdown_sec: float = 3.0,
    ):
        super().__init__(parent)
        self._on_confirm = on_confirm
        self._on_cancel = on_cancel
        self._countdown_sec = float(countdown_sec)
        self._start_t = time.perf_counter()
        self._folder_name = folder_name
        self._folder_exists = folder_exists
        self._done = False
        self._tick_id: Optional[str] = None

        self.title("Cod QR / Barcode Detectat")
        self.geometry("520x270")
        self.resizable(False, False)
        self.configure(fg_color=BG_SURFACE)
        self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        self.bind("<Escape>", lambda _e: self._cancel())
        self.bind("<Return>", lambda _e: self._confirm())

        self._icon_ref = apply_window_icons(
            self, resource_path(brand["icon_ico"]), resource_path(brand["icon_png"])
        )

        ctk.CTkFrame(self, fg_color=brand["accent"], height=4, corner_radius=0).pack(side=tk.TOP, fill=tk.X)

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill=tk.BOTH, expand=True, padx=22, pady=16)

        ctk.CTkLabel(
            body,
            text="S-a scanat codul QR / Barcode cu valoarea:",
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            anchor="w",
        ).pack(fill=tk.X)

        code_box = ctk.CTkFrame(body, fg_color=BG_APP, border_color=BORDER_SUBTLE, border_width=1, corner_radius=8)
        code_box.pack(fill=tk.X, pady=(6, 12))
        shown_code = raw_code if len(raw_code) <= 64 else raw_code[:61] + "..."
        ctk.CTkLabel(
            code_box,
            text=shown_code,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=8)

        self._msg_lbl = ctk.CTkLabel(
            body,
            text="",
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            wraplength=470,
            justify="left",
            anchor="w",
        )
        self._msg_lbl.pack(fill=tk.X, pady=(0, 8))

        self._progress = ctk.CTkProgressBar(
            body,
            progress_color=brand["accent"],
            fg_color=BG_ELEVATED,
            height=10,
            corner_radius=5,
        )
        self._progress.set(1.0)
        self._progress.pack(fill=tk.X, pady=(0, 10))

        ctk.CTkLabel(
            body,
            text="Dacă nu doriți acest lucru, apăsați ESC.",
            text_color=WARN_AMBER,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        btn_row = ctk.CTkFrame(body, fg_color="transparent")
        btn_row.pack(fill=tk.X)
        ctk.CTkButton(
            btn_row,
            text="Anulează (ESC)",
            command=self._cancel,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            text_color=TEXT_PRIMARY,
            corner_radius=9,
            height=34,
            width=140,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.LEFT)

        ctk.CTkButton(
            btn_row,
            text="Activează acum" if folder_exists else "Creează acum",
            command=self._confirm,
            fg_color=brand["accent"],
            hover_color=brand["accent_hover"],
            text_color="#FFFFFF",
            corner_radius=9,
            height=34,
            width=150,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(side=tk.RIGHT)

        self._update_text(int(math.ceil(self._countdown_sec)))

        self.update_idletasks()
        x = parent.winfo_x() + (parent.winfo_width() - 520) // 2
        y = parent.winfo_y() + (parent.winfo_height() - 270) // 2
        self.geometry(f"520x270+{max(0, x)}+{max(0, y)}")
        try:
            self.attributes("-topmost", True)
        except Exception:
            pass
        self.lift()
        self.focus_force()

        self._tick_id = self.after(50, self._tick)

    def _update_text(self, sec_left: int):
        action = "se va activa folderul existent" if self._folder_exists else "se va crea folderul"
        sec_word = "secundă" if sec_left == 1 else "secunde"
        self._msg_lbl.configure(
            text=(
                f"În {sec_left} {sec_word} {action} „{self._folder_name}” "
                f"și toate pozele și videoclipurile vor fi salvate acolo."
            )
        )

    def _tick(self):
        self._tick_id = None
        if self._done:
            return
        elapsed = time.perf_counter() - self._start_t
        rem = self._countdown_sec - elapsed
        if rem <= 0:
            self._confirm()
            return
        self._progress.set(max(0.0, min(1.0, rem / self._countdown_sec)))
        self._update_text(max(1, int(math.ceil(rem))))
        self._tick_id = self.after(50, self._tick)

    def _cleanup(self):
        if self._tick_id is not None:
            try:
                self.after_cancel(self._tick_id)
            except Exception:
                pass
            self._tick_id = None
        try:
            self.destroy()
        except Exception:
            pass

    def _confirm(self):
        if self._done:
            return
        self._done = True
        self._cleanup()
        if self._on_confirm is not None:
            self._on_confirm()

    def _cancel(self):
        if self._done:
            return
        self._done = True
        self._cleanup()
        if self._on_cancel is not None:
            self._on_cancel()


# ---------------------------------------------------------------------------
# Floating Transparent Launch Splash (coding-app-launcher style, no mini-window)
# ---------------------------------------------------------------------------

class LoadingSplash(tk.Toplevel):
    """
    Frameless, transparent-background floating launch emblem with animated spinner ring
    (similar to coding-app-launcher — zero rectangular window box or chrome).
    """

    WIDTH = 340
    HEIGHT = 250
    TRANS_KEY = "#010203"

    def __init__(self, parent: tk.Misc, brand: Dict):
        super().__init__(parent)
        self.brand = brand
        self._angle = 0.0
        self._closed = False
        self._tick_id: Optional[str] = None
        self._icon_photo: Optional[ImageTk.PhotoImage] = None

        self.withdraw()
        self.overrideredirect(True)
        self.configure(bg=self.TRANS_KEY)
        try:
            self.attributes("-topmost", True)
            self.wm_attributes("-transparentcolor", self.TRANS_KEY)
        except Exception:
            pass

        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        x = max(0, (sw - self.WIDTH) // 2)
        y = max(0, (sh - self.HEIGHT) // 2)
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")

        self._canvas = tk.Canvas(
            self,
            width=self.WIDTH,
            height=self.HEIGHT,
            bg=self.TRANS_KEY,
            highlightthickness=0,
            bd=0,
        )
        self._canvas.pack(fill=tk.BOTH, expand=True)

        cx = self.WIDTH // 2
        cy = 96
        r_outer = 68
        r_inner = 56

        # Floating circular dark-glass emblem (no rectangular window frame!)
        self._canvas.create_oval(
            cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer,
            fill="#141821", outline="#2A3142", width=2,
        )
        # Subtle track ring
        self._canvas.create_oval(
            cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner,
            outline="#252B38", width=5,
        )
        # Smooth rotating brand-accent spinner arcs
        self._arc_id = self._canvas.create_arc(
            cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner,
            start=0, extent=100, style=tk.ARC, outline=brand["accent"], width=5,
        )
        self._arc2_id = self._canvas.create_arc(
            cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner,
            start=180, extent=45, style=tk.ARC, outline="#6E7787", width=3,
        )

        # Centered brand icon inside floating circle
        icon_p = resource_path(brand["icon_png"])
        if os.path.exists(icon_p):
            try:
                pil = Image.open(icon_p).convert("RGBA")
                pil.thumbnail((64, 64), Image.Resampling.LANCZOS)
                # Composite onto emblem dark background so transparency edges stay crisp
                bg_img = Image.new("RGBA", pil.size, (20, 24, 33, 255))
                bg_img.alpha_composite(pil)
                self._icon_photo = ImageTk.PhotoImage(bg_img.convert("RGB"))
                self._canvas.create_image(cx, cy, image=self._icon_photo)
            except Exception:
                pass

        # Floating pill label below circle (readable on any light or dark desktop wallpaper)
        pill_y1, pill_y2 = 178, 232
        pill_x1, pill_x2 = 34, self.WIDTH - 34
        self._draw_rounded_rect(pill_x1, pill_y1, pill_x2, pill_y2, 16, fill="#141821", outline="#2A3142")

        self._canvas.create_text(
            cx, pill_y1 + 18,
            text=f"{brand['window_title']}  v{APP_VERSION}",
            fill=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self._status_txt_id = self._canvas.create_text(
            cx, pill_y1 + 38,
            text="Se pornește aplicația...",
            fill=TEXT_SECONDARY,
            font=("Segoe UI", 9),
        )

        self.deiconify()
        self.lift()
        self.update()
        self._animate()

    def _draw_rounded_rect(self, x1, y1, x2, y2, r, **kwargs):
        pts = [
            x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
            x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
        ]
        return self._canvas.create_polygon(pts, smooth=True, **kwargs)

    def _animate(self):
        self._tick_id = None
        if self._closed:
            return
        self._angle = (self._angle - 14.0) % 360.0
        try:
            self._canvas.itemconfig(self._arc_id, start=self._angle)
            self._canvas.itemconfig(self._arc2_id, start=(self._angle + 180.0) % 360.0)
            self._tick_id = self.after(25, self._animate)
        except Exception:
            pass

    def set_status(self, text: str):
        if self._closed:
            return
        try:
            self._canvas.itemconfig(self._status_txt_id, text=text)
            self._angle = (self._angle - 24.0) % 360.0
            self._canvas.itemconfig(self._arc_id, start=self._angle)
            self._canvas.itemconfig(self._arc2_id, start=(self._angle + 180.0) % 360.0)
            self.update()
        except Exception:
            pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._tick_id is not None:
            try:
                self.after_cancel(self._tick_id)
            except Exception:
                pass
            self._tick_id = None
        try:
            self.destroy()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

class MicroscopeViewer:
    SIDEBAR_WIDTH = 368

    def __init__(self, root: ctk.CTk, splash: Optional[LoadingSplash] = None):
        self.root = root
        self.config = load_config()
        self.brand_key: str = self.config.get("brand", "kendrion")
        self.brand: Dict = BRANDS.get(self.brand_key, BRANDS["kendrion"])
        self.primary_captures_dir = self.config["captures_dir"]
        self.captures_dir = self.primary_captures_dir
        self.active_qr_subfolder: str = ""
        os.makedirs(self.captures_dir, exist_ok=True)

        self.root.title(f"{self.brand['window_title']} v{APP_VERSION}")
        self.root.geometry("1380x840")
        self.root.minsize(1060, 680)
        self.root.configure(fg_color=BG_APP)

        self._window_icon_ref = apply_window_icons(
            self.root,
            resource_path(self.brand["icon_ico"]),
            resource_path(self.brand["icon_png"]),
        )

        # First-run Terms & Conditions gate
        if not self.config.get("terms_accepted") or self.config.get("terms_version") != TERMS_VERSION:
            if splash is not None:
                try:
                    splash.withdraw()
                except Exception:
                    pass
            self.root.withdraw()
            dlg = TermsDialog(self.root, self.brand)
            self.root.wait_window(dlg)
            if not dlg.accepted:
                if splash is not None:
                    splash.close()
                self.root.destroy()
                return
            self.config["terms_accepted"] = True
            self.config["terms_version"] = TERMS_VERSION
            self.config["terms_accepted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            save_config(self.config)
            if splash is not None:
                try:
                    splash.deiconify()
                    splash.lift()
                    splash.update()
                except Exception:
                    pass

        # Runtime camera & DirectShow state
        self.detected_cameras: List[CameraDevice] = []
        self.camera_index: int = -1
        self.camera_name: str = ""
        self.cap: Optional[cv2.VideoCapture] = None
        self.grabber: Optional[CameraGrabber] = None
        self.dshow_ctrl = DirectShowController()
        self.hw_specs: Dict[str, PropertySpec] = {}
        self.running = True
        self._closing = False
        self._update_after_id: Optional[str] = None
        self._connect_after_id: Optional[str] = None
        self._af_after_id: Optional[str] = None
        self._tap_focus_after_id: Optional[str] = None
        self._focus_clear_after_id: Optional[str] = None

        # Click-to-Focus state
        self._focus_target: Optional[Tuple[float, float]] = None
        self._focus_state: str = ""  # "", "searching", "locked", "unsupported"
        self._focus_state_time: float = 0.0
        self._focus_search: Optional[ClickFocusSearch] = None
        self._focus_pending_val: Optional[int] = None
        self._focus_last_cmd_val: Optional[int] = None
        self._focus_settle_sec: float = 0.35
        self._focus_settled: bool = False
        self._focus_prev_sample: Optional[float] = None
        self._focus_prev_sample_time: float = 0.0
        self._focus_wait_seq: int = 0
        self._focus_cmd_time: float = 0.0
        self._left_press_pos: Optional[Tuple[int, int, Optional[Tuple[float, float]]]] = None
        self._did_pan_drag: bool = False

        self.frozen = False
        self.frozen_frame: Optional[np.ndarray] = None
        self.current_frame: Optional[np.ndarray] = None
        self.processed_base: Optional[np.ndarray] = None
        self.photo_image: Optional[ImageTk.PhotoImage] = None
        self._photo_size: Tuple[int, int] = (0, 0)
        self._last_resize_time: float = 0.0
        self._connect_gen: int = 0
        self.capture_count = 0

        # Video recording
        self.recording = False
        self.video_recorder: Optional[VideoRecorder] = None
        self.record_start_time: float = 0.0
        self._last_rec_elapsed_sec: int = -1
        self.record_path: str = ""

        # Viewport canvas geometry (never resizes parent!)
        self.canvas_w = 800
        self.canvas_h = 600
        self.canvas_img_id: Optional[int] = None
        self.display_rect: Tuple[int, int, int, int] = (0, 0, 800, 600)

        # Interactive tools
        self.cursor_norm: Optional[Tuple[float, float]] = None
        self.pan_drag_start: Optional[Tuple[int, int, float, float]] = None
        self.measure_mode = tk.BooleanVar(value=False)
        self.measurements: List[MeasurementLine] = []
        self.active_measure_p1: Optional[Tuple[float, float]] = None

        self.magnifier_enabled = tk.BooleanVar(value=False)
        self.magnifier_zoom = tk.DoubleVar(value=3.0)
        self.magnifier_radius = tk.IntVar(value=95)

        # Variables
        self.brand_menu_var = tk.StringVar(value=self.brand_key)
        self.res_var = tk.StringVar(value=self.config.get("resolution", "Max"))
        self.burn_logo_var = tk.BooleanVar(value=bool(self.config.get("burn_logo_on_capture", True)))
        self.burn_overlays_var = tk.BooleanVar(value=bool(self.config.get("burn_overlays_on_capture", True)))
        self.qr_folder_gen_var = tk.BooleanVar(value=bool(self.config.get("qr_folder_generator", False)))
        self.feat_freeze_var = tk.BooleanVar(value=False)
        self.feat_awb_var = tk.BooleanVar(value=False)

        # QR / Barcode Folder Generator runtime state
        self._qr_worker = QRBarcodeWorker()
        self._qr_worker.set_enabled(self.qr_folder_gen_var.get())
        self._qr_dismissed_code: Optional[str] = None
        self._qr_prompt_open: bool = False
        self._qr_popup: Optional[QRCountdownPopup] = None
        self._qr_pending: Optional[Dict] = None
        self._qr_confirmed_toast: Optional[Tuple[str, float]] = None

        self.zoom_var = tk.DoubleVar(value=1.0)
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.rotation_var = tk.IntVar(value=0)
        self.flip_h_var = tk.BooleanVar(value=False)
        self.flip_v_var = tk.BooleanVar(value=False)

        self.filter_var = tk.StringVar(value="Normal")
        self.hdr_var = tk.BooleanVar(value=False)
        self.hdr_strength_var = tk.DoubleVar(value=55.0)
        self.awb_mode_var = tk.StringVar(value="Oprit")
        self.gain_r_var = tk.DoubleVar(value=1.0)
        self.gain_g_var = tk.DoubleVar(value=1.0)
        self.gain_b_var = tk.DoubleVar(value=1.0)

        # Masks
        self.mask_crosshair_var = tk.BooleanVar(value=False)
        self.mask_grid_var = tk.BooleanVar(value=False)
        self.mask_circles_var = tk.BooleanVar(value=False)
        self.mask_thirds_var = tk.BooleanVar(value=False)
        self.mask_vignette_var = tk.BooleanVar(value=False)
        self.mask_roi_var = tk.BooleanVar(value=False)
        self.mask_scale_bar_var = tk.BooleanVar(value=False)
        self.mask_timestamp_var = tk.BooleanVar(value=False)
        self.show_logo_var = tk.BooleanVar(value=True)

        # Calibration
        self.px_per_mm_var = tk.DoubleVar(value=float(self.config.get("px_per_mm", 100.0)))
        self.measure_unit_var = tk.StringVar(value=self.config.get("measure_unit", "mm"))

        # Hardware variables
        self.af_var = tk.BooleanVar(value=False)
        self.ae_var = tk.BooleanVar(value=True)
        self.blc_var = tk.BooleanVar(value=False)
        self.hw_vars: Dict[str, tk.DoubleVar] = {
            "focus": tk.DoubleVar(value=571),
            "exposure": tk.DoubleVar(value=-5),
            "brightness": tk.DoubleVar(value=50),
            "contrast": tk.DoubleVar(value=50),
            "saturation": tk.DoubleVar(value=50),
            "sharpness": tk.DoubleVar(value=50),
            "gamma": tk.DoubleVar(value=50),
            "hue": tk.DoubleVar(value=50),
            "gain": tk.DoubleVar(value=50),
        }
        self.hw_sliders: Dict[str, ctk.CTkSlider] = {}
        self.hw_val_labels: Dict[str, ctk.CTkLabel] = {}
        self._suppress_hw_callbacks = False

        # Brand-accented widget registries (so switching Kendrion <-> Knorr-Bremse recolors everything live!)
        self._accent_buttons: List[ctk.CTkButton] = []
        self._accent_sliders: List[ctk.CTkSlider] = []
        self._accent_switches: List[ctk.CTkSwitch] = []
        self._accent_checkboxes: List[ctk.CTkCheckBox] = []
        self._accent_menus: List[ctk.CTkOptionMenu] = []
        self._accent_radios: List[ctk.CTkRadioButton] = []
        self._section_labels: List[ctk.CTkLabel] = []

        if splash is not None:
            splash.set_status("Se încarcă resursele grafice...")

        # Brand badges & logos
        self.brand_badges: Dict[str, Optional[np.ndarray]] = {
            k: prepare_brand_badge(resource_path(b["logo_file"])) for k, b in BRANDS.items()
        }
        self.header_logo_ctk: Optional[ctk.CTkImage] = None

        if splash is not None:
            splash.set_status("Se construiește interfața...")
        self._build_menubar()
        self._build_ui()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        atexit.register(self._release_camera)

        # Finish full layout off-screen before revealing the main window (zero widget pop-in!)
        if splash is not None:
            splash.set_status("Se finalizează inițializarea...")
        self.root.update_idletasks()
        self.root.deiconify()
        self.root.lift()
        self.root.update()
        if splash is not None:
            splash.close()

        self._connect_after_id = self.root.after(40, self.auto_connect_microscope)
        self._update_after_id = self.root.after(80, self._update_frame)

    # -----------------------------------------------------------------------
    # Native Windows Dropdown Menu Bar (File, Edit, View, Brand, Settings, Info)
    # -----------------------------------------------------------------------

    def _build_menubar(self):
        menubar = tk.Menu(self.root)

        # File
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Snap (Captură Foto)    Space", command=self.take_picture)
        file_menu.add_command(label="Start / Stop Record (MP4)    R", command=self.toggle_recording)
        file_menu.add_separator()
        file_menu.add_command(label="Selectează folder destinație...", command=self.choose_captures_folder)
        file_menu.add_command(label="Deschide folder capturi", command=self.open_captures_folder)
        file_menu.add_separator()
        file_menu.add_command(label="Ieșire", command=self.on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        # Edit
        edit_menu = tk.Menu(menubar, tearoff=0)
        edit_menu.add_command(label="Reset Hardware Microscop", command=self.reset_hardware_defaults)
        edit_menu.add_command(label="Reset Filtre & Măști", command=self.reset_filters_masks)
        edit_menu.add_command(label="Reset Zoom & Pan", command=self.reset_zoom_pan)
        edit_menu.add_separator()
        edit_menu.add_command(label="Calibrează măsurare...", command=self.calibrate_from_last_line)
        edit_menu.add_command(label="Șterge măsurători", command=self.clear_measurements)
        menubar.add_cascade(label="Edit", menu=edit_menu)

        # View
        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Freeze / Unfreeze    F", command=self.toggle_freeze)
        view_menu.add_checkbutton(label="Lupă (Magnifier)    M", variable=self.magnifier_enabled, command=self._sync_toolbar_styles)
        view_menu.add_checkbutton(label="Mod Măsurare (Measure)    L", variable=self.measure_mode, command=self._sync_toolbar_styles)
        view_menu.add_checkbutton(label="HDR    H", variable=self.hdr_var, command=self._on_hdr_var_change)
        view_menu.add_command(label="AWB (Auto White Balance)    W", command=self.toggle_awb)
        view_menu.add_separator()
        view_menu.add_command(label="Zoom In (+)", command=lambda: self.step_zoom(0.25))
        view_menu.add_command(label="Zoom Out (−)", command=lambda: self.step_zoom(-0.25))
        view_menu.add_command(label="Zoom 100%", command=self.reset_zoom_pan)
        view_menu.add_separator()

        rot_menu = tk.Menu(view_menu, tearoff=0)
        for angle in (0, 90, 180, 270):
            rot_menu.add_radiobutton(label=f"{angle}°", variable=self.rotation_var, value=angle)
        view_menu.add_cascade(label="Rotație", menu=rot_menu)
        view_menu.add_checkbutton(label="Oglindă Orizontal (Flip H)", variable=self.flip_h_var)
        view_menu.add_checkbutton(label="Oglindă Vertical (Flip V)", variable=self.flip_v_var)
        view_menu.add_separator()
        view_menu.add_checkbutton(label="Afișează sigla pe colț", variable=self.show_logo_var)
        menubar.add_cascade(label="View", menu=view_menu)

        # Brand
        brand_menu = tk.Menu(menubar, tearoff=0)
        brand_menu.add_radiobutton(
            label="Kendrion (Roșu)",
            variable=self.brand_menu_var,
            value="kendrion",
            command=lambda: self.set_brand("kendrion"),
        )
        brand_menu.add_radiobutton(
            label="Knorr-Bremse (Albastru)",
            variable=self.brand_menu_var,
            value="knorr_bremse",
            command=lambda: self.set_brand("knorr_bremse"),
        )
        menubar.add_cascade(label="Brand", menu=brand_menu)

        # Settings
        settings_menu = tk.Menu(menubar, tearoff=0)
        settings_menu.add_command(label="Cameră & Salvare...", command=self.open_settings)
        settings_menu.add_command(label="Auto-detectează Microscop", command=lambda: self.auto_connect_microscope(force=True))
        settings_menu.add_checkbutton(
            label="QR / Barcode Folder Generator",
            variable=self.qr_folder_gen_var,
            command=self.on_toggle_qr_folder_generator,
        )
        settings_menu.add_separator()
        res_menu = tk.Menu(settings_menu, tearoff=0)
        for r in RESOLUTION_OPTIONS:
            res_menu.add_radiobutton(label=r, variable=self.res_var, value=r, command=self.apply_resolution)
        settings_menu.add_cascade(label="Rezoluție", menu=res_menu)
        menubar.add_cascade(label="Settings", menu=settings_menu)

        # Info
        info_menu = tk.Menu(menubar, tearoff=0)
        info_menu.add_command(label="Credite & Despre", command=self.open_credits)
        info_menu.add_command(label="Termeni și Condiții", command=self.open_terms_info)
        info_menu.add_command(label="Scurtături tastatură", command=self.open_shortcuts)
        menubar.add_cascade(label="Info", menu=info_menu)

        self.root.configure(menu=menubar)

    # -----------------------------------------------------------------------
    # Modern Rounded UI Construction
    # -----------------------------------------------------------------------

    def _build_ui(self):
        # 1. Clean Minimal Top Brand Header (No subtitle, no camera name, no cluttered buttons)
        header = ctk.CTkFrame(self.root, fg_color=BG_SURFACE, corner_radius=0, height=54)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        self.logo_pill = ctk.CTkFrame(header, fg_color="#FFFFFF", corner_radius=8, height=36)
        self.logo_pill.pack(side=tk.LEFT, padx=(14, 12), pady=9)
        self.header_logo_lbl = ctk.CTkLabel(self.logo_pill, text="", fg_color="#FFFFFF")
        self.header_logo_lbl.pack(padx=10, pady=4)

        self.header_title_lbl = ctk.CTkLabel(
            header,
            text=self.brand["window_title"],
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
        )
        self.header_title_lbl.pack(side=tk.LEFT)

        # Subtle Brand Switcher Pill on the right (Kendrion <-> Knorr-Bremse)
        self.brand_switch = ctk.CTkSegmentedButton(
            header,
            values=["Kendrion", "Knorr-Bremse"],
            command=self._on_brand_segmented,
            fg_color=BG_CARD,
            selected_color=self.brand["accent"],
            selected_hover_color=self.brand["accent_hover"],
            unselected_color=BG_CARD,
            unselected_hover_color=BG_ELEVATED,
            text_color="#FFFFFF",
            corner_radius=10,
            height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        self.brand_switch.set(self.brand["name"])
        self.brand_switch.pack(side=tk.RIGHT, padx=14, pady=12)

        self._refresh_header_logo()

        # Accent line
        self.accent_bar = ctk.CTkFrame(self.root, fg_color=self.brand["accent"], height=2, corner_radius=0)
        self.accent_bar.pack(side=tk.TOP, fill=tk.X)

        # 2. Main Body (Grid: Column 0 = fluid video, Column 1 = strictly fixed sidebar)
        body = ctk.CTkFrame(self.root, fg_color=BG_APP, corner_radius=0)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=12, pady=12)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0, minsize=self.SIDEBAR_WIDTH)

        # --- LEFT COLUMN: Video Viewport + Rounded Action Dock + Status Bar ---
        left_col = ctk.CTkFrame(body, fg_color="transparent")
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        # Rounded container around tk.Canvas (pack_propagate=False keeps preview strictly contained)
        viewport_card = ctk.CTkFrame(
            left_col, fg_color="#090B0E", border_color=BORDER_SUBTLE, border_width=1, corner_radius=14
        )
        viewport_card.grid(row=0, column=0, sticky="nsew")
        viewport_card.pack_propagate(False)

        self.video_canvas = tk.Canvas(viewport_card, bg="#090B0E", highlightthickness=0, cursor="crosshair")
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.video_canvas.bind("<Motion>", self._on_canvas_motion)
        self.video_canvas.bind("<Leave>", self._on_canvas_leave)
        self.video_canvas.bind("<Button-1>", self._on_canvas_left_down)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_left_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_left_up)
        self.video_canvas.bind("<MouseWheel>", self._on_canvas_wheel)

        # Rounded Quick Action Toolbar below video
        toolbar = ctk.CTkFrame(
            left_col, fg_color=BG_SURFACE, border_color=BORDER_SUBTLE, border_width=1, corner_radius=12
        )
        toolbar.grid(row=1, column=0, sticky="ew", pady=(10, 0))

        self.snap_btn = self._dock_btn(toolbar, "📷 Snap", self.take_picture, primary=True, width=90)
        self.rec_btn = self._dock_btn(toolbar, "⏺ Record", self.toggle_recording, width=88)
        self.freeze_btn = self._dock_btn(toolbar, "❄ Freeze", self.toggle_freeze, width=82)
        self.mag_btn = self._dock_btn(toolbar, "🔍 Lupă", self.toggle_magnifier, width=76)
        self.meas_btn = self._dock_btn(toolbar, "📏 Măsoară", self.toggle_measure, width=90)

        ctk.CTkFrame(toolbar, fg_color=BORDER_SUBTLE, width=1, height=22).pack(side=tk.LEFT, padx=6, pady=8)

        self.hdr_btn = self._dock_btn(toolbar, "⚡ HDR", self.toggle_hdr, width=68)
        self.awb_btn = self._dock_btn(toolbar, "🎨 AWB", self.toggle_awb, width=70)
        self.ae_btn = self._dock_btn(toolbar, "☀ AE", self.toggle_ae, width=58)
        self.af_btn = self._dock_btn(toolbar, "🎯 AF", self.toggle_af, width=58)

        # Zoom pill on right
        zoom_box = ctk.CTkFrame(toolbar, fg_color="transparent")
        zoom_box.pack(side=tk.RIGHT, padx=8, pady=6)
        ctk.CTkButton(
            zoom_box, text="−", command=lambda: self.step_zoom(-0.25),
            fg_color=BG_ELEVATED, hover_color="#353B4B", corner_radius=8, width=30, height=30,
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side=tk.LEFT, padx=2)
        self.zoom_badge = ctk.CTkButton(
            zoom_box, text="1.0×", command=self.reset_zoom_pan,
            fg_color=BG_CARD, hover_color=BG_ELEVATED, corner_radius=8, width=50, height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        self.zoom_badge.pack(side=tk.LEFT, padx=2)
        ctk.CTkButton(
            zoom_box, text="+", command=lambda: self.step_zoom(0.25),
            fg_color=BG_ELEVATED, hover_color="#353B4B", corner_radius=8, width=30, height=30,
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(side=tk.LEFT, padx=2)

        # Subtle Bottom Status Bar (includes clickable destination folder indicator)
        status_bar = ctk.CTkFrame(left_col, fg_color=BG_SURFACE, corner_radius=10, height=32)
        status_bar.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        status_bar.pack_propagate(False)

        self.status_label = ctk.CTkLabel(
            status_bar,
            text="Gata. Apasă Snap (Space) pentru captură foto.",
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=12)

        self.res_label = ctk.CTkLabel(
            status_bar,
            text="--",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        self.res_label.pack(side=tk.RIGHT, padx=(8, 12))

        self.dest_status_btn = ctk.CTkButton(
            status_bar,
            text=self._format_dest_label(),
            command=self.choose_captures_folder,
            fg_color="transparent",
            hover_color=BG_ELEVATED,
            text_color=TEXT_SECONDARY,
            corner_radius=6,
            height=24,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        self.dest_status_btn.pack(side=tk.RIGHT, padx=4)

        # --- RIGHT COLUMN: Fixed-Width Rounded Tabbed Sidebar ---
        sidebar = ctk.CTkFrame(
            body,
            fg_color=BG_SURFACE,
            border_color=BORDER_SUBTLE,
            border_width=1,
            corner_radius=14,
            width=self.SIDEBAR_WIDTH,
        )
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.pack_propagate(False)

        self.tabview = ctk.CTkTabview(
            sidebar,
            fg_color="transparent",
            segmented_button_fg_color=BG_CARD,
            segmented_button_selected_color=self.brand["accent"],
            segmented_button_selected_hover_color=self.brand["accent_hover"],
            segmented_button_unselected_color=BG_CARD,
            segmented_button_unselected_hover_color=BG_ELEVATED,
            text_color="#FFFFFF",
            corner_radius=10,
        )
        self.tabview.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 8))

        t_hw = self.tabview.add("Microscop")
        t_fx = self.tabview.add("Filtre")
        t_ms = self.tabview.add("Măsurare")
        t_ft = self.tabview.add("Features")

        hw_scroll = ctk.CTkScrollableFrame(t_hw, fg_color="transparent", corner_radius=0)
        hw_scroll.pack(fill=tk.BOTH, expand=True)
        fx_scroll = ctk.CTkScrollableFrame(t_fx, fg_color="transparent", corner_radius=0)
        fx_scroll.pack(fill=tk.BOTH, expand=True)
        ms_scroll = ctk.CTkScrollableFrame(t_ms, fg_color="transparent", corner_radius=0)
        ms_scroll.pack(fill=tk.BOTH, expand=True)
        ft_scroll = ctk.CTkScrollableFrame(t_ft, fg_color="transparent", corner_radius=0)
        ft_scroll.pack(fill=tk.BOTH, expand=True)

        self._build_hardware_tab(hw_scroll)
        self._build_filters_masks_tab(fx_scroll)
        self._build_measure_zoom_tab(ms_scroll)
        self._build_features_tab(ft_scroll)

    def _dock_btn(self, parent, text, command, primary=False, width=80) -> ctk.CTkButton:
        btn = ctk.CTkButton(
            parent,
            text=text,
            command=command,
            fg_color=self.brand["accent"] if primary else BG_ELEVATED,
            hover_color=self.brand["accent_hover"] if primary else "#353B4B",
            text_color="#FFFFFF",
            corner_radius=9,
            height=32,
            width=width,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold" if primary else "normal"),
        )
        btn.pack(side=tk.LEFT, padx=(6 if primary else 3, 2), pady=6)
        if primary:
            self._accent_buttons.append(btn)
        return btn

    def _section(self, parent, title: str):
        lbl = ctk.CTkLabel(
            parent,
            text=title.upper(),
            text_color=self.brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            anchor="w",
        )
        lbl.pack(fill=tk.X, pady=(10, 3))
        self._section_labels.append(lbl)
        ctk.CTkFrame(parent, fg_color=BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(0, 6))

    def _add_ctk_slider(self, parent, label: str, var: tk.DoubleVar, from_: float, to: float, command, fmt="{:.0f}"):
        card = ctk.CTkFrame(parent, fg_color="transparent")
        card.pack(fill=tk.X, pady=3)

        top_row = ctk.CTkFrame(card, fg_color="transparent")
        top_row.pack(fill=tk.X)
        ctk.CTkLabel(
            top_row, text=label, text_color=TEXT_SECONDARY, font=ctk.CTkFont(family="Segoe UI", size=11), anchor="w"
        ).pack(side=tk.LEFT)
        val_lbl = ctk.CTkLabel(
            top_row,
            text=fmt.format(var.get()),
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            anchor="e",
        )
        val_lbl.pack(side=tk.RIGHT)

        def _on_slide(v):
            val_lbl.configure(text=fmt.format(float(v)))
            if command is not None:
                command(float(v))

        slider = ctk.CTkSlider(
            card,
            variable=var,
            from_=from_,
            to=to,
            command=_on_slide,
            progress_color=self.brand["accent"],
            button_color=self.brand["accent"],
            button_hover_color=self.brand["accent_hover"],
            fg_color=BG_ELEVATED,
            height=16,
        )
        slider.pack(fill=tk.X, pady=(2, 0))
        self._accent_sliders.append(slider)
        return slider, val_lbl

    # --- Tab 1: Hardware Microscope Controls (No Driver DirectShow button!) ---
    def _build_hardware_tab(self, parent):
        self._section(parent, "Focus & Expunere")

        sw_row = ctk.CTkFrame(parent, fg_color="transparent")
        sw_row.pack(fill=tk.X, pady=(0, 8))
        sw_af = ctk.CTkSwitch(
            sw_row, text="Auto-Focus", variable=self.af_var, command=self._on_af_toggle,
            progress_color=self.brand["accent"], font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        sw_af.pack(side=tk.LEFT, padx=(0, 8))
        self._accent_switches.append(sw_af)

        sw_ae = ctk.CTkSwitch(
            sw_row, text="Auto-Exp.", variable=self.ae_var, command=self._on_ae_toggle,
            progress_color=self.brand["accent"], font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        sw_ae.pack(side=tk.RIGHT)
        self._accent_switches.append(sw_ae)

        af_row = ctk.CTkFrame(parent, fg_color="transparent")
        af_row.pack(fill=tk.X, pady=(0, 6))
        ctk.CTkButton(
            af_row, text="🎯 Focus 1-Shot", command=self.trigger_one_shot_af,
            fg_color=BG_ELEVATED, hover_color="#353B4B", corner_radius=9, height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))

        sw_blc = ctk.CTkSwitch(
            af_row, text="BLC", variable=self.blc_var, command=self._on_blc_toggle,
            progress_color=self.brand["accent"], font=ctk.CTkFont(family="Segoe UI", size=11), width=65,
        )
        sw_blc.pack(side=tk.RIGHT)
        self._accent_switches.append(sw_blc)

        s, l = self._add_ctk_slider(parent, "Focus", self.hw_vars["focus"], 0, 1280, lambda v: self._on_hw_slider("focus", v))
        self.hw_sliders["focus"], self.hw_val_labels["focus"] = s, l
        s, l = self._add_ctk_slider(parent, "Expunere", self.hw_vars["exposure"], -13, 0, lambda v: self._on_hw_slider("exposure", v))
        self.hw_sliders["exposure"], self.hw_val_labels["exposure"] = s, l

        self._section(parent, "Parametri Senzor")
        for key, label, mn, mx in (
            ("brightness", "Luminozitate", 0, 100),
            ("contrast", "Contrast", 0, 100),
            ("saturation", "Saturație", 0, 100),
            ("sharpness", "Claritate", 0, 100),
            ("gamma", "Gamma", 0, 100),
            ("hue", "Nuanță (Hue)", 0, 100),
            ("gain", "Amplificare (Gain)", 0, 100),
        ):
            s, l = self._add_ctk_slider(
                parent, label, self.hw_vars[key], mn, mx, lambda v, k=key: self._on_hw_slider(k, v)
            )
            self.hw_sliders[key], self.hw_val_labels[key] = s, l

        ctk.CTkButton(
            parent,
            text="Reset Hardware Microscop",
            command=self.reset_hardware_defaults,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=9,
            height=32,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X, pady=(12, 4))

    # --- Tab 2: Filters, HDR, AWB & Masks ---
    def _build_filters_masks_tab(self, parent):
        self._section(parent, "Filtru Video & HDR")
        flt_menu = ctk.CTkOptionMenu(
            parent,
            variable=self.filter_var,
            values=FILTER_OPTIONS,
            fg_color=BG_ELEVATED,
            button_color=self.brand["accent"],
            button_hover_color=self.brand["accent_hover"],
            dropdown_fg_color=BG_CARD,
            corner_radius=9,
            height=32,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        flt_menu.pack(fill=tk.X, pady=(0, 8))
        self._accent_menus.append(flt_menu)

        sw_hdr = ctk.CTkSwitch(
            parent, text="Activează HDR (Contrast Local)", variable=self.hdr_var,
            command=self._on_hdr_var_change, progress_color=self.brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        sw_hdr.pack(anchor="w", pady=(2, 4))
        self._accent_switches.append(sw_hdr)
        self._add_ctk_slider(parent, "Intensitate HDR", self.hdr_strength_var, 10, 100, None)

        self._section(parent, "Balans de Alb (AWB)")
        awb_menu = ctk.CTkOptionMenu(
            parent,
            variable=self.awb_mode_var,
            values=AWB_MODES,
            command=lambda _v: self._sync_toolbar_styles(),
            fg_color=BG_ELEVATED,
            button_color=self.brand["accent"],
            button_hover_color=self.brand["accent_hover"],
            dropdown_fg_color=BG_CARD,
            corner_radius=9,
            height=32,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        awb_menu.pack(fill=tk.X, pady=(0, 6))
        self._accent_menus.append(awb_menu)
        self._add_ctk_slider(parent, "Canal Roșu (R)", self.gain_r_var, 0.5, 1.8, None, fmt="{:.2f}")
        self._add_ctk_slider(parent, "Canal Verde (G)", self.gain_g_var, 0.5, 1.8, None, fmt="{:.2f}")
        self._add_ctk_slider(parent, "Canal Albastru (B)", self.gain_b_var, 0.5, 1.8, None, fmt="{:.2f}")

        self._section(parent, "Orientare")
        rot_row = ctk.CTkFrame(parent, fg_color="transparent")
        rot_row.pack(fill=tk.X, pady=3)
        for angle in (0, 90, 180, 270):
            rb = ctk.CTkRadioButton(
                rot_row, text=f"{angle}°", variable=self.rotation_var, value=angle,
                fg_color=self.brand["accent"], hover_color=self.brand["accent_hover"],
                font=ctk.CTkFont(family="Segoe UI", size=11), width=62,
            )
            rb.pack(side=tk.LEFT, padx=2)
            self._accent_radios.append(rb)

        flip_row = ctk.CTkFrame(parent, fg_color="transparent")
        flip_row.pack(fill=tk.X, pady=(4, 2))
        for txt, var in (("Flip H", self.flip_h_var), ("Flip V", self.flip_v_var)):
            cb = ctk.CTkCheckBox(
                flip_row, text=txt, variable=var,
                fg_color=self.brand["accent"], hover_color=self.brand["accent_hover"],
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            cb.pack(side=tk.LEFT, padx=(0, 16))
            self._accent_checkboxes.append(cb)

        self._section(parent, "Măști & Overlay-uri")
        for txt, var in (
            ("Reticul gradat (Crosshair)", self.mask_crosshair_var),
            ("Grilă calibrare (Grid)", self.mask_grid_var),
            ("Cercuri concentrice", self.mask_circles_var),
            ("Regula treimilor (3×3)", self.mask_thirds_var),
            ("Mască circulară microscop", self.mask_vignette_var),
            ("Chenar ROI central", self.mask_roi_var),
            ("Bară scară (Scale Bar)", self.mask_scale_bar_var),
            ("Data & Ora pe video", self.mask_timestamp_var),
            ("Siglă brand pe colț", self.show_logo_var),
        ):
            cb = ctk.CTkCheckBox(
                parent, text=txt, variable=var,
                fg_color=self.brand["accent"], hover_color=self.brand["accent_hover"],
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            cb.pack(anchor="w", pady=3)
            self._accent_checkboxes.append(cb)

        ctk.CTkButton(
            parent,
            text="Resetează Filtre & Măști",
            command=self.reset_filters_masks,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=9,
            height=32,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X, pady=(10, 4))

    # --- Tab 3: Measure, Magnifier & Zoom ---
    def _build_measure_zoom_tab(self, parent):
        self._section(parent, "Măsurare pe Video")
        sw_m = ctk.CTkSwitch(
            parent, text="Mod Măsurare (click 2 puncte)", variable=self.measure_mode,
            command=self._sync_toolbar_styles, progress_color=self.brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        sw_m.pack(anchor="w", pady=(0, 8))
        self._accent_switches.append(sw_m)

        unit_row = ctk.CTkFrame(parent, fg_color="transparent")
        unit_row.pack(fill=tk.X, pady=3)
        for u in ("mm", "µm", "px"):
            rb = ctk.CTkRadioButton(
                unit_row, text=u, variable=self.measure_unit_var, value=u,
                command=self.save_current_config, fg_color=self.brand["accent"],
                hover_color=self.brand["accent_hover"], font=ctk.CTkFont(family="Segoe UI", size=11), width=68,
            )
            rb.pack(side=tk.LEFT, padx=4)
            self._accent_radios.append(rb)

        cal_row = ctk.CTkFrame(parent, fg_color="transparent")
        cal_row.pack(fill=tk.X, pady=6)
        ctk.CTkLabel(
            cal_row, text="Calibrare (px/mm):", text_color=TEXT_SECONDARY, font=ctk.CTkFont(family="Segoe UI", size=11)
        ).pack(side=tk.LEFT)
        cal_entry = ctk.CTkEntry(
            cal_row, textvariable=self.px_per_mm_var, fg_color=BG_APP, border_color=BORDER_SUBTLE,
            corner_radius=8, width=90, height=28,
        )
        cal_entry.pack(side=tk.RIGHT)
        cal_entry.bind("<FocusOut>", lambda _e: self.save_current_config())

        m_btns = ctk.CTkFrame(parent, fg_color="transparent")
        m_btns.pack(fill=tk.X, pady=(4, 8))
        btn_cal = ctk.CTkButton(
            m_btns, text="Calibrează linia", command=self.calibrate_from_last_line,
            fg_color=self.brand["accent"], hover_color=self.brand["accent_hover"],
            corner_radius=9, height=30, font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        btn_cal.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        self._accent_buttons.append(btn_cal)

        ctk.CTkButton(
            m_btns, text="Șterge", command=self.clear_measurements,
            fg_color=BG_ELEVATED, hover_color="#353B4B", corner_radius=9, height=30, width=72,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(side=tk.RIGHT)

        self.measure_info_lbl = ctk.CTkLabel(
            parent, text="Nicio măsurătoare activă.", fg_color=BG_CARD, text_color=TEXT_SECONDARY,
            corner_radius=9, justify="left", anchor="w", padx=10, pady=8,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        )
        self.measure_info_lbl.pack(fill=tk.X, pady=(0, 8))

        self._section(parent, "Lupă (Magnifier)")
        sw_mag = ctk.CTkSwitch(
            parent, text="Activează Lupă la cursor (M)", variable=self.magnifier_enabled,
            command=self._sync_toolbar_styles, progress_color=self.brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        )
        sw_mag.pack(anchor="w", pady=(0, 4))
        self._accent_switches.append(sw_mag)
        self._add_ctk_slider(parent, "Mărire Lupă (×)", self.magnifier_zoom, 1.5, 6.0, None, fmt="{:.1f}×")
        self._add_ctk_slider(parent, "Dimensiune Lupă", self.magnifier_radius, 55, 160, None, fmt="{:.0f} px")

        self._section(parent, "Zoom Digital & Pan")
        self._add_ctk_slider(
            parent, "Zoom (×)", self.zoom_var, 1.0, 8.0, lambda _v: self._update_zoom_badge(), fmt="{:.1f}×"
        )
        ctk.CTkLabel(
            parent,
            text="Rotița mouse-ului pe video = Zoom • Click-stânga drag = Pan.",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            wraplength=280,
            justify="left",
        ).pack(fill=tk.X, pady=(4, 8))
        ctk.CTkButton(
            parent, text="Reset Zoom & Pan", command=self.reset_zoom_pan,
            fg_color=BG_ELEVATED, hover_color="#353B4B", corner_radius=9, height=32,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X)

    def _build_features_tab(self, parent):
        # 1. QR / Barcode Folder Generator
        self._section(parent, "QR / Barcode Folder Generator")
        qr_card = ctk.CTkFrame(
            parent, fg_color=BG_CARD, border_color=BORDER_SUBTLE, border_width=1, corner_radius=10
        )
        qr_card.pack(fill=tk.X, pady=(0, 8))

        sw_qr = ctk.CTkSwitch(
            qr_card,
            text="Activare scanare QR / DataMatrix",
            variable=self.qr_folder_gen_var,
            command=self.on_toggle_qr_folder_generator,
            progress_color=self.brand["accent"],
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        )
        sw_qr.pack(anchor="w", padx=12, pady=(10, 4))
        self._accent_switches.append(sw_qr)

        ctk.CTkLabel(
            qr_card,
            text="Scanează zona delimitată cu preseturi automate (PCB, metal, reflexii) și creează subfolder după 3s.",
            text_color=TEXT_SECONDARY,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            wraplength=296,
            justify="left",
            anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(0, 6))

        self.features_qr_status_lbl = ctk.CTkLabel(
            qr_card,
            text="",
            text_color=TEXT_MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
            anchor="w",
            wraplength=296,
            justify="left",
        )
        self.features_qr_status_lbl.pack(fill=tk.X, padx=12, pady=(0, 6))

        ctk.CTkButton(
            qr_card,
            text="Resetează folder QR activ",
            command=self.reset_active_qr_subfolder,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=8,
            height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X, padx=12, pady=(0, 10))
        self._update_features_qr_status()

        # 2. Instrumente Interactive
        self._section(parent, "Instrumente Interactive")
        tools_card = ctk.CTkFrame(
            parent, fg_color=BG_CARD, border_color=BORDER_SUBTLE, border_width=1, corner_radius=10
        )
        tools_card.pack(fill=tk.X, pady=(0, 8))

        for label, var, cmd in (
            ("Lupă (Magnifier)  [M]", self.magnifier_enabled, self._sync_toolbar_styles),
            ("Mod Măsurare (Measure)  [L]", self.measure_mode, self._sync_toolbar_styles),
            ("Freeze Imagine  [F]", self.feat_freeze_var, self._on_features_freeze_switch),
        ):
            sw = ctk.CTkSwitch(
                tools_card,
                text=label,
                variable=var,
                command=cmd,
                progress_color=self.brand["accent"],
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            sw.pack(anchor="w", padx=12, pady=6)
            self._accent_switches.append(sw)

        # 3. Îmbunătățire Imagine & Senzor
        self._section(parent, "Îmbunătățire Live")
        img_card = ctk.CTkFrame(
            parent, fg_color=BG_CARD, border_color=BORDER_SUBTLE, border_width=1, corner_radius=10
        )
        img_card.pack(fill=tk.X, pady=(0, 8))

        for label, var, cmd in (
            ("HDR (Contrast Local)  [H]", self.hdr_var, self._on_hdr_var_change),
            ("Auto White Balance (AWB)  [W]", self.feat_awb_var, self._on_features_awb_switch),
            ("Auto Exposure (AE)", self.ae_var, self._on_ae_toggle),
            ("Auto Focus (AF)", self.af_var, self._on_af_toggle),
        ):
            sw = ctk.CTkSwitch(
                img_card,
                text=label,
                variable=var,
                command=cmd,
                progress_color=self.brand["accent"],
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            sw.pack(anchor="w", padx=12, pady=6)
            self._accent_switches.append(sw)

        # 4. Captură & Acțiuni Rapide
        self._section(parent, "Captură & Acțiuni")
        cap_card = ctk.CTkFrame(
            parent, fg_color=BG_CARD, border_color=BORDER_SUBTLE, border_width=1, corner_radius=10
        )
        cap_card.pack(fill=tk.X, pady=(0, 8))

        for label, var, cmd in (
            ("Afișează sigla pe colț", self.show_logo_var, None),
            ("Include sigla pe capturi", self.burn_logo_var, self.save_current_config),
            ("Include măști pe capturi", self.burn_overlays_var, self.save_current_config),
        ):
            sw = ctk.CTkSwitch(
                cap_card,
                text=label,
                variable=var,
                command=cmd,
                progress_color=self.brand["accent"],
                font=ctk.CTkFont(family="Segoe UI", size=11),
            )
            sw.pack(anchor="w", padx=12, pady=6)
            self._accent_switches.append(sw)

        ctk.CTkButton(
            cap_card,
            text="📂 Deschide folder capturi",
            command=self.open_captures_folder,
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=8,
            height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X, padx=12, pady=(4, 6))

        ctk.CTkButton(
            cap_card,
            text="🔄 Auto-detectează Microscop",
            command=lambda: self.auto_connect_microscope(force=True),
            fg_color=BG_ELEVATED,
            hover_color="#353B4B",
            corner_radius=8,
            height=30,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(fill=tk.X, padx=12, pady=(0, 10))

    def _on_features_freeze_switch(self):
        if bool(self.feat_freeze_var.get()) != bool(self.frozen):
            self.toggle_freeze()

    def _on_features_awb_switch(self):
        want_on = bool(self.feat_awb_var.get())
        is_on = self.awb_mode_var.get() != "Oprit"
        if want_on != is_on:
            self.toggle_awb()

    def _update_features_qr_status(self):
        if not hasattr(self, "features_qr_status_lbl"):
            return
        if not self.qr_folder_gen_var.get():
            self.features_qr_status_lbl.configure(text="Stare: OPRIT", text_color=TEXT_MUTED)
        elif self.active_qr_subfolder:
            self.features_qr_status_lbl.configure(
                text=f"Folder activ: {self.active_qr_subfolder}", text_color="#56D364"
            )
        else:
            self.features_qr_status_lbl.configure(
                text="Stare: PORNIT (așteaptă cod QR)", text_color="#58A6FF"
            )

    def reset_active_qr_subfolder(self):
        self.active_qr_subfolder = ""
        self.captures_dir = self.primary_captures_dir
        self._qr_dismissed_code = None
        self._qr_worker.clear_result()
        if hasattr(self, "dest_status_btn"):
            self.dest_status_btn.configure(text=self._format_dest_label())
        self._update_features_qr_status()
        if hasattr(self, "status_label"):
            self.status_label.configure(
                text="Folder activ QR resetat — poți scana din nou orice cod.",
                text_color=TEXT_SECONDARY,
            )

    # -----------------------------------------------------------------------
    # Dual Branding Switcher (Kendrion Red <-> Knorr-Bremse Blue)
    # -----------------------------------------------------------------------

    def _on_brand_segmented(self, label: str):
        key = "knorr_bremse" if "knorr" in label.lower() else "kendrion"
        self.set_brand(key)

    def _refresh_header_logo(self):
        lp = resource_path(self.brand["logo_file"])
        if os.path.exists(lp):
            try:
                pil = Image.open(lp).convert("RGBA")
                pil.thumbnail((155, 28), Image.Resampling.LANCZOS)
                self.header_logo_ctk = ctk.CTkImage(light_image=pil, dark_image=pil, size=pil.size)
                self.header_logo_lbl.configure(image=self.header_logo_ctk, text="")
                return
            except Exception:
                pass
        self.header_logo_lbl.configure(image=None, text=self.brand["name"].upper(), text_color=self.brand["accent"])

    def set_brand(self, brand_key: str):
        if brand_key not in BRANDS:
            return
        self.brand_key = brand_key
        self.brand = BRANDS[brand_key]
        self.brand_menu_var.set(brand_key)
        self.brand_switch.set(self.brand["name"])

        accent = self.brand["accent"]
        hover = self.brand["accent_hover"]

        # Update window title, taskbar icon, header logo & accent bar
        self.root.title(f"{self.brand['window_title']} v{APP_VERSION}")
        self.header_title_lbl.configure(text=self.brand["window_title"])
        self._refresh_header_logo()
        self.accent_bar.configure(fg_color=accent)
        self._window_icon_ref = apply_window_icons(
            self.root, resource_path(self.brand["icon_ico"]), resource_path(self.brand["icon_png"])
        )

        # Recolor all brand-accented controls live
        self.brand_switch.configure(selected_color=accent, selected_hover_color=hover)
        self.tabview.configure(segmented_button_selected_color=accent, segmented_button_selected_hover_color=hover)
        for btn in self._accent_buttons:
            btn.configure(fg_color=accent, hover_color=hover)
        for sl in self._accent_sliders:
            sl.configure(progress_color=accent, button_color=accent, button_hover_color=hover)
        for sw in self._accent_switches:
            sw.configure(progress_color=accent)
        for cb in self._accent_checkboxes:
            cb.configure(fg_color=accent, hover_color=hover)
        for mn in self._accent_menus:
            mn.configure(button_color=accent, button_hover_color=hover)
        for rb in self._accent_radios:
            rb.configure(fg_color=accent, hover_color=hover)
        for lbl in self._section_labels:
            lbl.configure(text_color=accent)

        self._sync_toolbar_styles()
        self.config["brand"] = brand_key
        self.save_current_config()
        self.status_label.configure(text=f"Temă & siglă schimbate: {self.brand['name']}.", text_color=TEXT_PRIMARY)

    # -----------------------------------------------------------------------
    # Keyboard Shortcuts
    # -----------------------------------------------------------------------

    def _bind_shortcuts(self):
        self.root.bind("<space>", lambda _e: self.take_picture())
        self.root.bind("<Key-r>", lambda _e: self.toggle_recording())
        self.root.bind("<Key-R>", lambda _e: self.toggle_recording())
        self.root.bind("<Key-f>", lambda _e: self.toggle_freeze())
        self.root.bind("<Key-F>", lambda _e: self.toggle_freeze())
        self.root.bind("<Key-m>", lambda _e: self.toggle_magnifier())
        self.root.bind("<Key-M>", lambda _e: self.toggle_magnifier())
        self.root.bind("<Key-l>", lambda _e: self.toggle_measure())
        self.root.bind("<Key-L>", lambda _e: self.toggle_measure())
        self.root.bind("<Key-h>", lambda _e: self.toggle_hdr())
        self.root.bind("<Key-H>", lambda _e: self.toggle_hdr())
        self.root.bind("<Key-w>", lambda _e: self.toggle_awb())
        self.root.bind("<Key-W>", lambda _e: self.toggle_awb())
        self.root.bind("<plus>", lambda _e: self.step_zoom(0.25))
        self.root.bind("<KP_Add>", lambda _e: self.step_zoom(0.25))
        self.root.bind("<minus>", lambda _e: self.step_zoom(-0.25))
        self.root.bind("<KP_Subtract>", lambda _e: self.step_zoom(-0.25))
        self.root.bind("<Escape>", lambda _e: self._cancel_active_measure())
        self.root.bind("<Return>", lambda _e: self._confirm_qr_pending() if self._qr_pending is not None else None)

    # -----------------------------------------------------------------------
    # Camera Auto-Detection & Ultra-Fast DirectShow Hardware Control
    # -----------------------------------------------------------------------

    @staticmethod
    def _open_dshow_capture(
        index: int, res_setting: str, target_fps: int = 30
    ) -> Tuple[Optional[cv2.VideoCapture], int, int, int]:
        """Open a DirectShow camera in a single graph build with MJPG + requested resolution/FPS."""
        mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        res_clean = (res_setting or "Max").strip()
        is_max = res_clean.lower() == "max" or "x" not in res_clean.lower()
        if is_max:
            req_w, req_h = 10000, 10000
        else:
            w_str, h_str = res_clean.lower().split("x", 1)
            req_w, req_h = int(w_str), int(h_str)

        params = [
            cv2.CAP_PROP_FOURCC, mjpg_fourcc,
            cv2.CAP_PROP_FRAME_WIDTH, req_w,
            cv2.CAP_PROP_FRAME_HEIGHT, req_h,
            cv2.CAP_PROP_FPS, target_fps,
            cv2.CAP_PROP_BUFFERSIZE, 1,
        ]
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW, params)
        if not cap.isOpened():
            try:
                cap.release()
            except Exception:
                pass
            return None, 0, 0, target_fps
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # Fallback for drivers that ignore out-of-range dimensions instead of snapping to max
        if is_max and w <= 640 and h <= 480:
            best_w, best_h = w, h
            for rw, rh in MAX_RES_FALLBACK_CANDIDATES:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, rw)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, rh)
                cw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ch = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                if cw >= rw and ch >= rh:
                    best_w, best_h = cw, ch
                    break
                if cw * ch > best_w * best_h:
                    best_w, best_h = cw, ch
            w, h = best_w, best_h

        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        fps_disp = int(round(actual_fps)) if actual_fps and actual_fps >= 1.0 else target_fps
        return cap, w, h, fps_disp

    def auto_connect_microscope(self, force: bool = False):
        self._connect_after_id = None
        if not self.running:
            return

        self._connect_gen += 1
        gen = self._connect_gen
        self._release_camera()
        self.status_label.configure(text="Se detectează și se conectează camera...", text_color="#58A6FF")

        pref_name = self.config.get("preferred_camera_name", "")
        res_setting = (self.res_var.get() or "Max").strip()
        target_fps = int(round(TARGET_FPS))

        def _worker():
            devices = list_cameras()
            if not self.running or gen != self._connect_gen:
                return
            if not devices:
                self.root.after(0, lambda: self._finish_camera_connect(gen, [], None, None, 0, 0, target_fps, False))
                return

            ranked = sorted(devices, key=lambda d: d.priority_score, reverse=True)
            ordered: List[CameraDevice] = []
            seen_idx = set()

            if not force and pref_name:
                for c in devices:
                    if c.name == pref_name:
                        ordered.append(c)
                        seen_idx.add(c.index)
                        break

            for c in ranked:
                if not c.is_virtual and c.index not in seen_idx:
                    ordered.append(c)
                    seen_idx.add(c.index)
            for c in ranked:
                if c.index not in seen_idx:
                    ordered.append(c)
                    seen_idx.add(c.index)

            chosen: Optional[CameraDevice] = None
            opened_cap: Optional[cv2.VideoCapture] = None
            w = h = 0
            fps_disp = target_fps

            for dev in ordered:
                if not self.running or gen != self._connect_gen:
                    return
                cap, cw, ch, cfps = self._open_dshow_capture(dev.index, res_setting, target_fps)
                if cap is not None:
                    chosen = dev
                    opened_cap = cap
                    w, h, fps_disp = cw, ch, cfps
                    break

            if not self.running or gen != self._connect_gen:
                if opened_cap is not None:
                    try:
                        opened_cap.release()
                    except Exception:
                        pass
                return

            self.root.after(
                0,
                lambda: self._finish_camera_connect(gen, devices, chosen, opened_cap, w, h, fps_disp, False),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _release_camera(self):
        self._cancel_tap_focus(clear_reticle=True)
        # 1. Stop video recorder safely (without requiring live Tk widgets)
        self.recording = False
        if self.video_recorder is not None:
            try:
                self.video_recorder.stop()
            except Exception:
                pass
            self.video_recorder = None

        # 2. Stop background grabber thread before touching VideoCapture
        grabber_stopped = True
        if self.grabber is not None:
            try:
                grabber_stopped = self.grabber.stop(timeout=2.5)
            except Exception:
                grabber_stopped = False
            self.grabber = None

        # 3. Release DirectShow COM filter references BEFORE tearing down VideoCapture
        try:
            self.dshow_ctrl.close()
        except Exception:
            pass

        # 4. Release OpenCV VideoCapture only if grabber thread is no longer inside cap.read()
        if self.cap is not None:
            cap = self.cap
            self.cap = None
            if grabber_stopped:
                try:
                    cap.release()
                except Exception:
                    pass

    def connect_camera(self, index: int, name: str = "", remember: bool = False):
        if not self.running:
            return

        self._connect_gen += 1
        gen = self._connect_gen
        self._release_camera()

        cam_label = name or f"Camera {index}"
        self.status_label.configure(text=f"Se conectează la {cam_label}...", text_color="#58A6FF")

        res_setting = (self.res_var.get() or "Max").strip()
        target_fps = int(round(TARGET_FPS))
        target_dev = CameraDevice(index=index, name=cam_label)

        def _worker():
            cap, w, h, fps_disp = self._open_dshow_capture(index, res_setting, target_fps)
            if not self.running or gen != self._connect_gen:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                return
            self.root.after(
                0,
                lambda: self._finish_camera_connect(
                    gen, self.detected_cameras, target_dev, cap, w, h, fps_disp, remember
                ),
            )

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_camera_connect(
        self,
        gen: int,
        devices: List[CameraDevice],
        chosen: Optional[CameraDevice],
        cap: Optional[cv2.VideoCapture],
        w: int,
        h: int,
        fps_disp: int,
        remember: bool,
    ):
        if not self.running or gen != self._connect_gen:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            return

        if devices:
            self.detected_cameras = devices

        if chosen is None or cap is None:
            if not self.detected_cameras:
                self.status_label.configure(
                    text="Nicio cameră detectată. Verifică cablul USB al microscopului.", text_color="#FF6B6B"
                )
            elif chosen is not None:
                self.status_label.configure(
                    text=f"Nu s-a putut deschide camera [{chosen.index}] {chosen.name}.", text_color="#FF6B6B"
                )
            else:
                self.status_label.configure(
                    text="Nu s-a putut deschide nicio cameră disponibilă.", text_color="#FF6B6B"
                )
            return

        self.cap = cap
        self.grabber = CameraGrabber(cap)
        self.camera_index = chosen.index
        self.camera_name = chosen.name or f"Camera {chosen.index}"
        self.frozen = False
        self.frozen_frame = None

        if remember:
            self.config["preferred_camera_name"] = self.camera_name
            self.save_current_config()

        # Attach cached DirectShow COM controller ONCE -> < 5 ms per slider change!
        self.hw_specs = self.dshow_ctrl.attach(chosen.index)
        self._sync_hardware_controls()

        self.res_label.configure(text=f"{w}×{h} • {fps_disp} FPS")
        self.status_label.configure(
            text=f"Conectat la {self.camera_name} ({w}×{h} @ {fps_disp} FPS).", text_color="#56D364"
        )
        self._sync_toolbar_styles()

    def _sync_hardware_controls(self):
        self._suppress_hw_callbacks = True
        try:
            for key, slider in self.hw_sliders.items():
                if key in SOFTWARE_SENSOR_PROPS:
                    slider.configure(state="normal", from_=0, to=100)
                    cur_val = int(round(self.hw_vars[key].get()))
                    cur_val = max(0, min(100, cur_val))
                    self.hw_vars[key].set(cur_val)
                    self.hw_val_labels[key].configure(text=f"{cur_val}")
                    continue
                spec = self.hw_specs.get(key)
                if spec is not None and spec.max_val > spec.min_val:
                    slider.configure(state="normal", from_=spec.min_val, to=spec.max_val)
                    self.hw_vars[key].set(spec.current)
                    self.hw_val_labels[key].configure(text=f"{spec.current}")
                else:
                    slider.configure(state="disabled")
                    self.hw_val_labels[key].configure(text="--")

            if "focus" in self.hw_specs:
                self.af_var.set(self.hw_specs["focus"].is_auto)
            if "exposure" in self.hw_specs:
                self.ae_var.set(self.hw_specs["exposure"].is_auto)
            if "backlight" in self.hw_specs:
                self.blc_var.set(bool(self.hw_specs["backlight"].current))
        finally:
            self._suppress_hw_callbacks = False

    def _on_hw_slider(self, prop_name: str, value: float):
        if self._suppress_hw_callbacks:
            return
        if prop_name in SOFTWARE_SENSOR_PROPS:
            return
        if self.cap is None:
            return
        ival = int(round(value))
        if prop_name == "focus":
            self._cancel_tap_focus(clear_reticle=True)
        if prop_name == "focus" and self.af_var.get():
            self.af_var.set(False)
            self._sync_toolbar_styles()
        if prop_name == "exposure" and self.ae_var.get():
            self.ae_var.set(False)
            self._sync_toolbar_styles()

        # Instant cached COM call (~5ms, zero filter re-binding!)
        self.dshow_ctrl.set_property(prop_name, ival, auto=False)

    def _on_af_toggle(self):
        if self.cap is None:
            return
        auto = self.af_var.get()
        cur = int(round(self.hw_vars["focus"].get()))
        self.dshow_ctrl.set_property("focus", cur, auto=auto)
        self._sync_toolbar_styles()
        self.status_label.configure(text=f"Auto-Focus (AF): {'PORNIT' if auto else 'MANUAL'}", text_color=TEXT_PRIMARY)

    def trigger_one_shot_af(self):
        if self.cap is None:
            return
        cur = int(round(self.hw_vars["focus"].get()))
        self.dshow_ctrl.set_property("focus", cur, auto=True)
        self.af_var.set(True)
        self._sync_toolbar_styles()
        self.status_label.configure(text="Auto-Focus (1-Shot) declanșat...", text_color="#58A6FF")

        def _lock_af():
            self._af_after_id = None
            if not self.running or self.cap is None:
                return
            res = self.dshow_ctrl.get_property("focus")
            if res is not None:
                val, _ = res
                self._suppress_hw_callbacks = True
                self.hw_vars["focus"].set(val)
                self.hw_val_labels["focus"].configure(text=f"{val}")
                self._suppress_hw_callbacks = False
                self.dshow_ctrl.set_property("focus", val, auto=False)
                self.af_var.set(False)
                self._sync_toolbar_styles()
                self.status_label.configure(text=f"Focus blocat la {val}.", text_color="#56D364")

        if self._af_after_id is not None:
            try:
                self.root.after_cancel(self._af_after_id)
            except Exception:
                pass
        self._af_after_id = self.root.after(1200, _lock_af)

    def _on_ae_toggle(self):
        if self.cap is None:
            return
        auto = self.ae_var.get()
        cur = int(round(self.hw_vars["exposure"].get()))
        self.dshow_ctrl.set_property("exposure", cur, auto=auto)
        self._sync_toolbar_styles()
        self.status_label.configure(text=f"Auto-Expunere (AE): {'PORNIT' if auto else 'MANUAL'}", text_color=TEXT_PRIMARY)

    def _on_blc_toggle(self):
        if self.cap is None:
            return
        self.dshow_ctrl.set_property("backlight", 1 if self.blc_var.get() else 0, auto=False)

    def reset_hardware_defaults(self):
        if self.cap is None:
            return
        self._suppress_hw_callbacks = True
        try:
            for name in SOFTWARE_SENSOR_PROPS:
                if name in self.hw_vars:
                    self.hw_vars[name].set(50)
                    self.hw_val_labels[name].configure(text="50")
            for name, spec in self.hw_specs.items():
                if name in SOFTWARE_SENSOR_PROPS:
                    continue
                if name in self.hw_vars:
                    self.hw_vars[name].set(spec.default)
                    self.hw_val_labels[name].configure(text=f"{spec.default}")
                auto = name == "exposure" and spec.supports_auto
                self.dshow_ctrl.set_property(name, spec.default, auto=auto)
            self.ae_var.set(True)
            self.af_var.set(False)
            self.blc_var.set(False)
        finally:
            self._suppress_hw_callbacks = False
        self._sync_toolbar_styles()
        self.status_label.configure(text="Setările hardware au fost resetate la valorile implicite.", text_color="#56D364")

    def apply_resolution(self):
        self.config["resolution_user_set"] = True
        self.save_current_config()
        if self.camera_index >= 0:
            self.connect_camera(self.camera_index, self.camera_name, remember=False)

    # -----------------------------------------------------------------------
    # Quick Dock Toggles
    # -----------------------------------------------------------------------

    def _sync_toolbar_styles(self):
        accent = self.brand["accent"]
        self.freeze_btn.configure(
            fg_color=accent if self.frozen else BG_ELEVATED,
            text="▶ Unfreeze" if self.frozen else "❄ Freeze",
        )
        self.rec_btn.configure(
            fg_color="#D71920" if self.recording else BG_ELEVATED,
            text="⏹ Stop REC" if self.recording else "⏺ Record",
        )
        self.mag_btn.configure(fg_color=accent if self.magnifier_enabled.get() else BG_ELEVATED)
        self.meas_btn.configure(fg_color=SUCCESS_GREEN if self.measure_mode.get() else BG_ELEVATED)
        self.hdr_btn.configure(fg_color=WARN_AMBER if self.hdr_var.get() else BG_ELEVATED)
        self.awb_btn.configure(fg_color=accent if self.awb_mode_var.get() != "Oprit" else BG_ELEVATED)
        self.ae_btn.configure(fg_color=SUCCESS_GREEN if self.ae_var.get() else BG_ELEVATED)
        self.af_btn.configure(fg_color=SUCCESS_GREEN if self.af_var.get() else BG_ELEVATED)
        if hasattr(self, "feat_freeze_var"):
            self.feat_freeze_var.set(bool(self.frozen))
        if hasattr(self, "feat_awb_var"):
            self.feat_awb_var.set(self.awb_mode_var.get() != "Oprit")

    def toggle_freeze(self):
        self.frozen = not self.frozen
        if self.frozen and self.current_frame is not None:
            self.frozen_frame = self.current_frame.copy()
            self.status_label.configure(text="Imagine ÎNGHEȚATĂ (Freeze).", text_color="#58A6FF")
        else:
            self.frozen_frame = None
            self.status_label.configure(text="Flux video live reluat.", text_color=TEXT_SECONDARY)
        self._sync_toolbar_styles()

    def toggle_magnifier(self):
        self.magnifier_enabled.set(not self.magnifier_enabled.get())
        self._sync_toolbar_styles()

    def toggle_measure(self):
        new_val = not self.measure_mode.get()
        self.measure_mode.set(new_val)
        if not new_val:
            self.active_measure_p1 = None
        else:
            self.status_label.configure(text="Mod Măsurare: click pe 2 puncte pe imagine.", text_color="#56D364")
        self._sync_toolbar_styles()

    def _on_hdr_var_change(self):
        val = self.hdr_var.get()
        if "backlight" in self.hw_specs:
            self.blc_var.set(val)
            self._on_blc_toggle()
        self._sync_toolbar_styles()

    def toggle_hdr(self):
        self.hdr_var.set(not self.hdr_var.get())
        self._on_hdr_var_change()

    def toggle_awb(self):
        self.awb_mode_var.set("Auto (Gray-World)" if self.awb_mode_var.get() == "Oprit" else "Oprit")
        self._sync_toolbar_styles()

    def toggle_ae(self):
        self.ae_var.set(not self.ae_var.get())
        self._on_ae_toggle()

    def toggle_af(self):
        self.af_var.set(not self.af_var.get())
        self._on_af_toggle()

    def step_zoom(self, delta: float):
        z = round(min(8.0, max(1.0, self.zoom_var.get() + delta)), 2)
        self.zoom_var.set(z)
        if z <= 1.01:
            self.pan_x = 0.0
            self.pan_y = 0.0
        self._update_zoom_badge()

    def _update_zoom_badge(self):
        self.zoom_badge.configure(text=f"{self.zoom_var.get():.1f}×")

    def reset_zoom_pan(self):
        self.zoom_var.set(1.0)
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._update_zoom_badge()

    def reset_filters_masks(self):
        self.filter_var.set("Normal")
        self.hdr_var.set(False)
        self.awb_mode_var.set("Oprit")
        self.gain_r_var.set(1.0)
        self.gain_g_var.set(1.0)
        self.gain_b_var.set(1.0)
        self.rotation_var.set(0)
        self.flip_h_var.set(False)
        self.flip_v_var.set(False)
        for v in (
            self.mask_crosshair_var, self.mask_grid_var, self.mask_circles_var,
            self.mask_thirds_var, self.mask_vignette_var, self.mask_roi_var,
            self.mask_scale_bar_var, self.mask_timestamp_var,
        ):
            v.set(False)
        self.show_logo_var.set(True)
        self._sync_toolbar_styles()

    # -----------------------------------------------------------------------
    # Measurements & Calibration
    # -----------------------------------------------------------------------

    def _cancel_active_measure(self):
        if self._qr_pending is not None:
            self._cancel_qr_pending()
            return
        if self._qr_popup is not None:
            self._qr_popup._cancel()
            return
        self.active_measure_p1 = None

    def clear_measurements(self):
        self.measurements.clear()
        self.active_measure_p1 = None
        self._update_measure_summary()

    def _native_frame_shape(self) -> Optional[Tuple[int, int]]:
        src = self.frozen_frame if (self.frozen and self.frozen_frame is not None) else self.current_frame
        if src is None:
            if self.processed_base is None:
                return None
            return self.processed_base.shape[:2]
        h, w = src.shape[:2]
        if self.rotation_var.get() in (90, 270):
            return (w, h)
        return (h, w)

    def _update_measure_summary(self):
        shape = self._native_frame_shape()
        if not self.measurements or shape is None:
            self.measure_info_lbl.configure(text="Nicio măsurătoare activă.")
            return
        h, w = shape
        px_mm = self._safe_px_per_mm() * self.zoom_var.get()
        unit = self.measure_unit_var.get()
        lines_txt = []
        for i, m in enumerate(self.measurements[-5:], start=max(1, len(self.measurements) - 4)):
            dist_px = math.hypot((m.p2[0] - m.p1[0]) * w, (m.p2[1] - m.p1[1]) * h)
            lines_txt.append(f"#{i}: {format_distance(dist_px, px_mm, unit)}  ({dist_px:.1f} px)")
        self.measure_info_lbl.configure(text="\n".join(lines_txt))

    def calibrate_from_last_line(self):
        shape = self._native_frame_shape()
        if not self.measurements or shape is None:
            messagebox.showinfo(
                "Calibrare",
                "Trasează mai întâi o linie de măsurare peste un obiect cu dimensiune cunoscută.",
                parent=self.root,
            )
            return
        real_mm = simpledialog.askfloat(
            "Calibrare Măsurare",
            "Introduceți lungimea reală a ultimei linii (în mm):",
            minvalue=0.001,
            maxvalue=10000.0,
            parent=self.root,
        )
        if not real_mm:
            return
        h, w = shape
        m = self.measurements[-1]
        dist_px = math.hypot((m.p2[0] - m.p1[0]) * w, (m.p2[1] - m.p1[1]) * h)
        if dist_px > 1.0:
            base_px_per_mm = (dist_px / real_mm) / max(1.0, self.zoom_var.get())
            self.px_per_mm_var.set(round(base_px_per_mm, 3))
            self.save_current_config()
            self._update_measure_summary()
            self.status_label.configure(text=f"Calibrat: {base_px_per_mm:.2f} px/mm.", text_color="#56D364")

    def _safe_px_per_mm(self) -> float:
        try:
            v = float(self.px_per_mm_var.get())
            return v if v > 0 else 100.0
        except Exception:
            return 100.0

    # -----------------------------------------------------------------------
    # Canvas Mouse Events
    # -----------------------------------------------------------------------

    def _on_canvas_resize(self, event):
        new_w = max(120, int(event.width))
        new_h = max(120, int(event.height))
        if new_w != self.canvas_w or new_h != self.canvas_h:
            self.canvas_w = new_w
            self.canvas_h = new_h
            self._last_resize_time = time.perf_counter()

    def _canvas_to_norm(self, x: int, y: int) -> Optional[Tuple[float, float]]:
        ox, oy, dw, dh = self.display_rect
        if dw <= 0 or dh <= 0:
            return None
        if ox <= x <= ox + dw and oy <= y <= oy + dh:
            return ((x - ox) / dw, (y - oy) / dh)
        return None

    def _on_canvas_motion(self, event):
        self.cursor_norm = self._canvas_to_norm(event.x, event.y)

    def _on_canvas_leave(self, _event):
        self.cursor_norm = None

    def _cancel_tap_focus(self, clear_reticle: bool = False):
        if self._tap_focus_after_id is not None:
            try:
                self.root.after_cancel(self._tap_focus_after_id)
            except Exception:
                pass
            self._tap_focus_after_id = None
        if self._focus_clear_after_id is not None:
            try:
                self.root.after_cancel(self._focus_clear_after_id)
            except Exception:
                pass
            self._focus_clear_after_id = None
        self._focus_search = None
        self._focus_pending_val = None
        if clear_reticle:
            self._focus_target = None
            self._focus_state = ""

    def _schedule_clear_focus_reticle(self, delay_ms: int = 1600):
        if self._focus_clear_after_id is not None:
            try:
                self.root.after_cancel(self._focus_clear_after_id)
            except Exception:
                pass

        def _clear():
            self._focus_clear_after_id = None
            if self._focus_state != "searching":
                self._focus_target = None
                self._focus_state = ""

        self._focus_clear_after_id = self.root.after(delay_ms, _clear)

    def _set_focus_ui_value(self, val: int):
        self._suppress_hw_callbacks = True
        try:
            self.hw_vars["focus"].set(val)
            if "focus" in self.hw_val_labels:
                self.hw_val_labels["focus"].configure(text=f"{val}")
        finally:
            self._suppress_hw_callbacks = False

    def trigger_click_focus(self, norm: Tuple[float, float]):
        """Focus the microscope on the clicked normalized viewport coordinate (nx, ny)."""
        if not self.running or self.cap is None or self.grabber is None:
            return
        if self.frozen:
            self.status_label.configure(
                text="Imaginea este înghețată (Freeze) — dezactivează Freeze pentru Click-to-Focus.",
                text_color=WARN_AMBER,
            )
            return

        self._cancel_tap_focus(clear_reticle=False)
        self._focus_target = norm
        self._focus_state_time = time.time()

        spec = self.hw_specs.get("focus")
        if spec is None:
            self._focus_state = "unsupported"
            self.status_label.configure(
                text="Camera curentă nu suportă focus hardware.",
                text_color=WARN_AMBER,
            )
            self._schedule_clear_focus_reticle(1200)
            return

        if not spec.supports_manual:
            if spec.supports_auto:
                self._focus_state = "searching"
                self.trigger_one_shot_af()
                self._schedule_clear_focus_reticle(1500)
            else:
                self._focus_state = "unsupported"
                self._schedule_clear_focus_reticle(1200)
            return

        # Read latest hardware focus value as starting point
        cur_info = self.dshow_ctrl.get_property("focus")
        cur_val = cur_info[0] if cur_info is not None else int(round(self.hw_vars["focus"].get()))

        if self.af_var.get():
            self.af_var.set(False)
            self._sync_toolbar_styles()

        self._focus_state = "searching"
        self._focus_last_cmd_val = cur_val
        self._focus_search = ClickFocusSearch(spec.min_val, spec.max_val, spec.step, cur_val)
        self.status_label.configure(text="Focalizare pe punctul selectat...", text_color="#58A6FF")
        self._issue_next_tap_focus_step()

    def _issue_next_tap_focus_step(self):
        if not self.running or self._focus_search is None or self.grabber is None:
            return
        nxt = self._focus_search.next_candidate()
        if nxt is None:
            best = self._focus_search.best_val
            self.dshow_ctrl.set_property("focus", best, auto=False)
            self._set_focus_ui_value(best)
            self._focus_search = None
            self._focus_pending_val = None
            self._focus_last_cmd_val = best
            self._focus_state = "locked"
            self._focus_state_time = time.time()
            self.status_label.configure(text=f"Focus blocat pe punct la {best}.", text_color="#56D364")
            self._schedule_clear_focus_reticle(1600)
            return

        # Scale mechanical settle time to lens travel distance:
        # homing/reversing (nxt < last_val) needs extra time to clear backlash,
        # while small upward steps settle cleanly in ~0.24-0.30s.
        prev_v = self._focus_last_cmd_val if self._focus_last_cmd_val is not None else nxt
        jump = abs(nxt - prev_v)
        reversing = nxt < prev_v
        span = max(1, self._focus_search.span)
        ratio = jump / span
        if reversing or ratio > 0.25:
            self._focus_settle_sec = 0.65 if ratio > 0.35 else 0.45
        elif ratio >= 0.05:
            self._focus_settle_sec = 0.28
        else:
            self._focus_settle_sec = 0.22
        self._focus_settled = False
        self._focus_prev_sample = None
        self._focus_prev_sample_time = 0.0

        self._focus_pending_val = nxt
        self._focus_last_cmd_val = nxt
        self.dshow_ctrl.set_property("focus", nxt, auto=False)
        self._set_focus_ui_value(nxt)
        self._focus_cmd_time = time.time()
        self._tap_focus_after_id = self.root.after(35, self._tap_focus_tick)

    def _tap_focus_tick(self):
        self._tap_focus_after_id = None
        if not self.running or self._focus_search is None or self.grabber is None or self._focus_target is None:
            return

        now = time.time()
        elapsed = now - self._focus_cmd_time
        _, seq = self.grabber.get_latest()

        # Step A: Wait for mechanical travel time
        if not self._focus_settled:
            if elapsed < self._focus_settle_sec:
                self._tap_focus_after_id = self.root.after(30, self._tap_focus_tick)
                return
            self._focus_settled = True
            self._focus_wait_seq = seq
            if self._focus_search.is_pre_lock_step:
                # Backlash-clear step does not need sharpness measurement
                val = self._focus_pending_val
                if val is not None:
                    self._focus_search.record(val, 0.0)
                self._issue_next_tap_focus_step()
                return
            self._tap_focus_after_id = self.root.after(25, self._tap_focus_tick)
            return

        # Step B: Wait for a fresh frame captured AFTER settle
        if seq <= self._focus_wait_seq and elapsed < (self._focus_settle_sec + 0.45):
            self._tap_focus_after_id = self.root.after(25, self._tap_focus_tick)
            return

        frame = self.processed_base
        if frame is None:
            raw, _ = self.grabber.get_latest()
            frame = raw
        score = compute_roi_sharpness(frame, self._focus_target) if frame is not None else 0.0

        val = self._focus_pending_val
        if val is not None:
            self._focus_search.record(val, score)
        self._issue_next_tap_focus_step()

    def _on_canvas_left_down(self, event):
        norm = self._canvas_to_norm(event.x, event.y)
        if self.measure_mode.get() and norm is not None:
            if self.active_measure_p1 is None:
                self.active_measure_p1 = norm
            else:
                self.measurements.append(MeasurementLine(self.active_measure_p1, norm))
                self.active_measure_p1 = None
                self._update_measure_summary()
            return

        self._left_press_pos = (event.x, event.y, norm)
        self._did_pan_drag = False
        if self.zoom_var.get() > 1.01:
            self.pan_drag_start = (event.x, event.y, self.pan_x, self.pan_y)

    def _on_canvas_left_drag(self, event):
        if self.pan_drag_start is None or self.measure_mode.get():
            return
        sx, sy, px0, py0 = self.pan_drag_start
        if math.hypot(event.x - sx, event.y - sy) >= 5.0:
            self._did_pan_drag = True
        _, _, dw, dh = self.display_rect
        if dw > 0 and dh > 0:
            dx = (event.x - sx) / dw
            dy = (event.y - sy) / dh
            self.pan_x = float(np.clip(px0 - dx, -0.5, 0.5))
            self.pan_y = float(np.clip(py0 - dy, -0.5, 0.5))

    def _on_canvas_left_up(self, event):
        press = self._left_press_pos
        did_drag = self._did_pan_drag
        self._left_press_pos = None
        self._did_pan_drag = False
        self.pan_drag_start = None

        if not self.measure_mode.get() and not did_drag and press is not None:
            px, py, press_norm = press
            if math.hypot(event.x - px, event.y - py) < 6.0:
                norm = self._canvas_to_norm(event.x, event.y) or press_norm
                if norm is not None:
                    self.trigger_click_focus(norm)

    def _on_canvas_wheel(self, event):
        self.step_zoom(0.25 if event.delta > 0 else -0.25)

    # -----------------------------------------------------------------------
    # Main Render Loop (reads latest frame from background grabber thread)
    # -----------------------------------------------------------------------

    def _collect_params(self) -> ProcessingParams:
        return ProcessingParams(
            rotation=self.rotation_var.get(),
            flip_h=self.flip_h_var.get(),
            flip_v=self.flip_v_var.get(),
            zoom=self.zoom_var.get(),
            pan_x=self.pan_x,
            pan_y=self.pan_y,
            hdr_enabled=self.hdr_var.get(),
            hdr_strength=self.hdr_strength_var.get(),
            awb_mode=self.awb_mode_var.get(),
            gain_r=self.gain_r_var.get(),
            gain_g=self.gain_g_var.get(),
            gain_b=self.gain_b_var.get(),
            gamma=self.hw_vars["gamma"].get(),
            hue=self.hw_vars["hue"].get(),
            gain=self.hw_vars["gain"].get(),
            filter_name=self.filter_var.get(),
            mask_crosshair=self.mask_crosshair_var.get(),
            mask_grid=self.mask_grid_var.get(),
            mask_circles=self.mask_circles_var.get(),
            mask_thirds=self.mask_thirds_var.get(),
            mask_vignette=self.mask_vignette_var.get(),
            mask_roi=self.mask_roi_var.get(),
            mask_scale_bar=self.mask_scale_bar_var.get(),
            mask_timestamp=self.mask_timestamp_var.get(),
            show_logo_overlay=self.show_logo_var.get(),
            px_per_mm=self._safe_px_per_mm(),
            measure_unit=self.measure_unit_var.get(),
        )

    def _build_preview_base(
        self, frame: np.ndarray, params: ProcessingParams, cw: int, ch: int
    ) -> Tuple[np.ndarray, float, int, int]:
        """
        Ultra-low-latency live preview pipeline:
        Applies rotation/flip + lossless native zoom crop first, then downscales ONCE
        to canvas size BEFORE running software sensor/AWB/HDR/filter/overlay passes.
        ~10x faster than processing 4K frames on CPU every tick, eliminating laptop lag.
        """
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

        fh, fw = out.shape[:2]
        scale = min(cw / max(1, fw), ch / max(1, fh))
        new_w = max(1, int(fw * scale))
        new_h = max(1, int(fh * scale))

        if params.zoom > 1.01:
            crop_w = max(16, int(fw / params.zoom))
            crop_h = max(16, int(fh / params.zoom))
            max_dx = (fw - crop_w) / 2.0
            max_dy = (fh - crop_h) / 2.0
            cx = fw / 2.0 + float(np.clip(params.pan_x, -0.5, 0.5)) * 2.0 * max_dx
            cy = fh / 2.0 + float(np.clip(params.pan_y, -0.5, 0.5)) * 2.0 * max_dy
            x1 = int(np.clip(cx - crop_w / 2.0, 0, fw - crop_w))
            y1 = int(np.clip(cy - crop_h / 2.0, 0, fh - crop_h))
            out = out[y1 : y1 + crop_h, x1 : x1 + crop_w]

        if out.shape[1] != new_w or out.shape[0] != new_h:
            out = cv2.resize(out, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        out = apply_sensor_adjustments(out, params)
        out = apply_awb_and_color(out, params)
        if params.hdr_enabled:
            out = apply_hdr(out, params.hdr_strength)
        out = apply_filter(out, params.filter_name)
        return out, scale, new_w, new_h

    def _get_full_processed_frame(self) -> Optional[np.ndarray]:
        """Process the latest native-resolution frame on-demand (for Snap / Calibration)."""
        src = self.frozen_frame if (self.frozen and self.frozen_frame is not None) else self.current_frame
        if src is None:
            return self.processed_base
        return process_base_frame(src, self._collect_params())

    def _update_frame(self):
        self._update_after_id = None
        if not self.running:
            return
        loop_t0 = time.perf_counter()

        frame = None
        if self.frozen and self.frozen_frame is not None:
            frame = self.frozen_frame
        elif self.grabber is not None:
            raw, _seq = self.grabber.get_latest()
            if raw is not None:
                self.current_frame = raw
                frame = raw

        if frame is not None:
            params = self._collect_params()
            cw = max(120, self.canvas_w)
            ch = max(120, self.canvas_h)

            preview_base, preview_scale, new_w, new_h = self._build_preview_base(frame, params, cw, ch)
            self.processed_base = preview_base

            badge = self.brand_badges.get(self.brand_key)
            accent_bgr = self.brand["accent_bgr"]

            # Scale px_per_mm to preview resolution so scale bar & measurement text match native 4K
            preview_params = ProcessingParams(
                rotation=params.rotation,
                flip_h=params.flip_h,
                flip_v=params.flip_v,
                zoom=params.zoom,
                pan_x=params.pan_x,
                pan_y=params.pan_y,
                mask_crosshair=params.mask_crosshair,
                mask_grid=params.mask_grid,
                mask_circles=params.mask_circles,
                mask_thirds=params.mask_thirds,
                mask_vignette=params.mask_vignette,
                mask_roi=params.mask_roi,
                mask_scale_bar=params.mask_scale_bar,
                mask_timestamp=params.mask_timestamp,
                show_logo_overlay=params.show_logo_overlay,
                px_per_mm=params.px_per_mm * preview_scale,
                measure_unit=params.measure_unit,
            )

            display = apply_masks_and_overlays(
                preview_base,
                preview_params,
                self.measurements,
                active_p1=self.active_measure_p1 if self.measure_mode.get() else None,
                cursor_norm=self.cursor_norm if self.measure_mode.get() else None,
                logo_badge=badge,
                include_logo=True,
                accent_bgr=accent_bgr,
            )

            if self.recording and self.video_recorder is not None:
                full_base = process_base_frame(frame, params)
                if self.burn_overlays_var.get():
                    rec_frame = apply_masks_and_overlays(
                        full_base,
                        params,
                        self.measurements,
                        logo_badge=badge,
                        include_logo=self.burn_logo_var.get(),
                        accent_bgr=accent_bgr,
                    )
                elif self.burn_logo_var.get() and badge is not None:
                    rec_frame = apply_masks_and_overlays(
                        full_base,
                        ProcessingParams(show_logo_overlay=True),
                        [],
                        logo_badge=badge,
                        include_logo=True,
                        accent_bgr=accent_bgr,
                    )
                else:
                    rec_frame = full_base
                self.video_recorder.submit(rec_frame)
                elapsed = int(time.perf_counter() - self.record_start_time)
                if elapsed != self._last_rec_elapsed_sec:
                    self._last_rec_elapsed_sec = elapsed
                    mm, ss = divmod(elapsed, 60)
                    self.rec_btn.configure(text=f"⏹ {mm:02d}:{ss:02d}")

            screen_frame = display
            if self.qr_folder_gen_var.get():
                # Feed native-res frame to background QR worker (worker ignores if busy -> zero lag)
                qr_code, qr_progress, qr_same = self._process_qr_scan(frame)
                screen_frame = draw_qr_scanner_overlay(
                    screen_frame,
                    detected_code=qr_code,
                    progress=qr_progress,
                    active_folder_name=self.active_qr_subfolder,
                    is_same_as_active=qr_same,
                )
            # Semi-transparent top-right corner HUD toast for QR folder creation (no mini-window popup!)
            if self._qr_pending is not None:
                rem = self._qr_pending["duration"] - (time.perf_counter() - self._qr_pending["start_t"])
                if rem <= 0.0:
                    self._confirm_qr_pending()
                else:
                    sec_left = max(1, int(math.ceil(rem)))
                    verb = "Activez folder in" if self._qr_pending["folder_exists"] else "Creez folder in"
                    screen_frame = draw_qr_toast_overlay(
                        screen_frame,
                        title="QR / BARCODE DETECTAT",
                        code_text=self._qr_pending["folder_name"],
                        subtitle=f"{verb} {sec_left}s...",
                        hint="ESC = Anuleaza  |  ENTER = Acum",
                        progress=rem / self._qr_pending["duration"],
                        accent_bgr=accent_bgr,
                    )
            elif self._qr_confirmed_toast is not None:
                toast_name, until_t = self._qr_confirmed_toast
                if time.perf_counter() < until_t:
                    screen_frame = draw_qr_toast_overlay(
                        screen_frame,
                        title="FOLDER ACTIV",
                        code_text=toast_name,
                        subtitle="Capturile se salveaza aici.",
                        progress=None,
                        accent_bgr=(80, 220, 100),
                    )
                else:
                    self._qr_confirmed_toast = None
            if self._focus_target is not None and self._focus_state:
                screen_frame = draw_focus_reticle(
                    screen_frame,
                    self._focus_target,
                    state=self._focus_state,
                    elapsed=time.time() - self._focus_state_time,
                )
            if self.magnifier_enabled.get() and self.cursor_norm is not None:
                screen_frame = draw_magnifier(
                    screen_frame,
                    self.cursor_norm,
                    mag_factor=self.magnifier_zoom.get(),
                    radius=int(self.magnifier_radius.get()),
                )

            ox = (cw - new_w) // 2
            oy = (ch - new_h) // 2
            self.display_rect = (ox, oy, new_w, new_h)

            try:
                size_changed = (new_w, new_h) != self._photo_size or self.photo_image is None
                if size_changed and self.photo_image is not None and (time.perf_counter() - self._last_resize_time) < 0.06:
                    if self.canvas_img_id is not None:
                        self.video_canvas.coords(self.canvas_img_id, cw // 2, ch // 2)
                else:
                    rgb = cv2.cvtColor(screen_frame, cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb)
                    if not size_changed and self.photo_image is not None:
                        self.photo_image.paste(img)
                        if self.canvas_img_id is not None:
                            self.video_canvas.coords(self.canvas_img_id, cw // 2, ch // 2)
                    else:
                        new_photo = ImageTk.PhotoImage(image=img)
                        if self.canvas_img_id is None:
                            self.canvas_img_id = self.video_canvas.create_image(
                                cw // 2, ch // 2, image=new_photo, anchor=tk.CENTER
                            )
                        else:
                            self.video_canvas.coords(self.canvas_img_id, cw // 2, ch // 2)
                            self.video_canvas.itemconfig(self.canvas_img_id, image=new_photo)
                        self.photo_image = new_photo
                        self._photo_size = (new_w, new_h)
            except (tk.TclError, RuntimeError):
                pass

        if self.running:
            elapsed_ms = (time.perf_counter() - loop_t0) * 1000.0
            delay_ms = max(4, int(round((1000.0 / TARGET_FPS) - elapsed_ms)))
            self._update_after_id = self.root.after(delay_ms, self._update_frame)

    # -----------------------------------------------------------------------
    # Snap, Record, Destination Folder, Dialogs, Config
    # -----------------------------------------------------------------------

    def take_picture(self):
        full_base = self._get_full_processed_frame()
        if full_base is None:
            self.status_label.configure(text="Nicio imagine disponibilă de salvat.", text_color="#FF6B6B")
            return

        params = self._collect_params()
        badge = self.brand_badges.get(self.brand_key)
        accent_bgr = self.brand["accent_bgr"]

        if self.burn_overlays_var.get():
            frame_to_save = apply_masks_and_overlays(
                full_base,
                params,
                self.measurements,
                logo_badge=badge,
                include_logo=self.burn_logo_var.get(),
                accent_bgr=accent_bgr,
            )
        elif self.burn_logo_var.get() and badge is not None:
            frame_to_save = apply_masks_and_overlays(
                full_base,
                ProcessingParams(show_logo_overlay=True),
                [],
                logo_badge=badge,
                include_logo=True,
                accent_bgr=accent_bgr,
            )
        else:
            frame_to_save = full_base

        os.makedirs(self.captures_dir, exist_ok=True)
        prefix = self.brand_key
        filename = f"{prefix}_microscope_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
        filepath = os.path.join(self.captures_dir, filename)
        cv2.imwrite(filepath, frame_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        self.capture_count += 1
        self.status_label.configure(text=f"Poză #{self.capture_count} salvată: {filename}", text_color="#56D364")

    def toggle_recording(self):
        if self.recording:
            self.recording = False
            self._last_rec_elapsed_sec = -1
            if self.video_recorder is not None:
                self.video_recorder.stop()
                self.video_recorder = None
            self._sync_toolbar_styles()
            self.status_label.configure(
                text=f"Video salvat: {os.path.basename(self.record_path)}", text_color="#56D364"
            )
            return

        full_base = self._get_full_processed_frame()
        if full_base is None:
            self.status_label.configure(text="Nu se poate înregistra fără semnal video.", text_color="#FF6B6B")
            return

        os.makedirs(self.captures_dir, exist_ok=True)
        h, w = full_base.shape[:2]
        filename = f"{self.brand_key}_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        self.record_path = os.path.join(self.captures_dir, filename)
        recorder = VideoRecorder(self.record_path, w, h, fps=TARGET_FPS)
        if not recorder.is_opened:
            self.status_label.configure(text="Eroare la inițializarea înregistrării video.", text_color="#FF6B6B")
            return

        self.video_recorder = recorder
        self.recording = True
        self.record_start_time = time.perf_counter()
        self._last_rec_elapsed_sec = -1
        self._sync_toolbar_styles()
        self.status_label.configure(text=f"Înregistrare pornită: {filename}", text_color="#FF6B6B")

    def _format_dest_label(self) -> str:
        norm = os.path.normpath(self.captures_dir)
        base = os.path.basename(norm) or norm
        if len(base) > 26:
            base = base[:23] + "..."
        return f"📂 {base}"

    def on_toggle_qr_folder_generator(self):
        enabled = bool(self.qr_folder_gen_var.get())
        self._qr_dismissed_code = None
        if not enabled:
            self._qr_pending = None
            self._qr_confirmed_toast = None
            if self._qr_popup is not None:
                try:
                    self._qr_popup._cleanup()
                except Exception:
                    pass
                self._qr_popup = None
        self._qr_prompt_open = False
        self._qr_worker.set_enabled(enabled)
        self._update_features_qr_status()
        self.save_current_config()
        if hasattr(self, "status_label"):
            if enabled:
                self.status_label.configure(
                    text="QR/Barcode Folder Generator PORNIT — pune codul QR/Barcode oriunde pe ecran.",
                    text_color="#56D364",
                )
            else:
                self.status_label.configure(
                    text="QR/Barcode Folder Generator OPRIT.",
                    text_color=TEXT_SECONDARY,
                )

    def _process_qr_scan(self, base_frame: np.ndarray) -> Tuple[Optional[str], float, bool]:
        if self.frozen or self._qr_prompt_open or self._qr_pending is not None or not self.qr_folder_gen_var.get():
            return None, 0.0, False

        self._qr_worker.submit(base_frame)
        code, seen_at = self._qr_worker.get_result()
        now = time.time()

        if code and (now - seen_at) <= 2.5:
            folder_name = sanitize_folder_name(code)
            if self.active_qr_subfolder and folder_name == self.active_qr_subfolder:
                return folder_name, 1.0, True

            if code == self._qr_dismissed_code:
                return None, 0.0, False

            # Instant trigger -> show semi-transparent corner HUD toast (3s countdown, ESC to cancel)
            self._qr_prompt_open = True
            self._qr_worker.clear_result()
            self._start_qr_pending_toast(code, folder_name)
            return folder_name, 1.0, False

        # No code detected recently -> after 1.5s clear dismissed cooldown so re-scanning works
        if self._qr_dismissed_code is not None and (now - seen_at) > 1.5:
            self._qr_dismissed_code = None
        return None, 0.0, False

    def _start_qr_pending_toast(self, raw_code: str, folder_name: str):
        if not self.running or not self.qr_folder_gen_var.get():
            self._qr_prompt_open = False
            return
        target_path = os.path.join(self.primary_captures_dir, folder_name)
        self._qr_pending = {
            "raw_code": raw_code,
            "folder_name": folder_name,
            "target_path": target_path,
            "folder_exists": os.path.isdir(target_path),
            "start_t": time.perf_counter(),
            "duration": 3.0,
        }

    def _confirm_qr_pending(self):
        pending = self._qr_pending
        self._qr_pending = None
        self._qr_prompt_open = False
        if pending is None or not self.running:
            return
        target_path = pending["target_path"]
        folder_name = pending["folder_name"]
        os.makedirs(target_path, exist_ok=True)
        self.captures_dir = target_path
        self.active_qr_subfolder = folder_name
        self._qr_dismissed_code = None
        self._qr_confirmed_toast = (folder_name, time.perf_counter() + 2.2)
        if hasattr(self, "dest_status_btn"):
            self.dest_status_btn.configure(text=self._format_dest_label())
        self._update_features_qr_status()
        if hasattr(self, "status_label"):
            self.status_label.configure(
                text=f"Folder activ QR: {folder_name} — toate capturile se salvează aici.",
                text_color="#56D364",
            )

    def _cancel_qr_pending(self):
        pending = self._qr_pending
        self._qr_pending = None
        self._qr_prompt_open = False
        if pending is None:
            return
        self._qr_dismissed_code = pending["raw_code"]
        self._update_features_qr_status()
        if self.running and hasattr(self, "status_label"):
            self.status_label.configure(
                text=f"Creare folder QR anulată (ESC): {pending['folder_name']}.",
                text_color=WARN_AMBER,
            )

    def set_captures_dir(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        self.primary_captures_dir = folder
        self.captures_dir = folder
        self.active_qr_subfolder = ""
        self.save_current_config()
        if hasattr(self, "dest_status_btn"):
            self.dest_status_btn.configure(text=self._format_dest_label())
        self._update_features_qr_status()
        if hasattr(self, "status_label"):
            self.status_label.configure(text=f"Folder destinație primar: {folder}", text_color="#58A6FF")

    def choose_captures_folder(self):
        chosen = filedialog.askdirectory(
            initialdir=self.captures_dir,
            title="Selectează folderul destinație pentru poze și video",
            parent=self.root,
        )
        if chosen:
            self.set_captures_dir(chosen)

    def open_captures_folder(self):
        os.makedirs(self.captures_dir, exist_ok=True)
        os.startfile(self.captures_dir)

    def open_settings(self):
        SettingsDialog(self)

    def open_credits(self):
        InfoDialog(self.root, self.brand, f"Credite & Despre – {AUTHOR_NAME}", CREDITS_TEXT_RO, show_both_logos=True)

    def open_terms_info(self):
        InfoDialog(self.root, self.brand, "Termeni și Condiții", TERMS_AND_CONDITIONS_RO, show_both_logos=True)

    def open_shortcuts(self):
        InfoDialog(self.root, self.brand, "Scurtături Tastatură", SHORTCUTS_TEXT_RO, show_both_logos=False)

    def save_current_config(self):
        self.config["brand"] = self.brand_key
        self.config["resolution"] = self.res_var.get()
        self.config["captures_dir"] = self.primary_captures_dir
        self.config["burn_logo_on_capture"] = self.burn_logo_var.get()
        self.config["burn_overlays_on_capture"] = self.burn_overlays_var.get()
        self.config["px_per_mm"] = self._safe_px_per_mm()
        self.config["measure_unit"] = self.measure_unit_var.get()
        self.config["qr_folder_generator"] = bool(self.qr_folder_gen_var.get())
        save_config(self.config)

    def on_close(self):
        if self._closing:
            return
        self._closing = True
        self.running = False
        self._connect_gen += 1

        # Cancel all pending Tk after() callbacks before destroying widgets
        for attr in (
            "_update_after_id",
            "_connect_after_id",
            "_af_after_id",
            "_tap_focus_after_id",
            "_focus_clear_after_id",
        ):
            after_id = getattr(self, attr, None)
            if after_id is not None:
                setattr(self, attr, None)
                try:
                    self.root.after_cancel(after_id)
                except Exception:
                    pass

        try:
            self.root.withdraw()
        except Exception:
            pass

        if self._qr_popup is not None:
            try:
                self._qr_popup._cleanup()
            except Exception:
                pass
            self._qr_popup = None

        try:
            self._qr_worker.stop()
        except Exception:
            pass

        self._release_camera()

        try:
            self.save_current_config()
        except Exception:
            pass

        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass


def main():
    set_windows_app_id()
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    root = ctk.CTk()
    # Keep main window completely hidden while splash is shown and all UI elements load
    root.withdraw()

    cfg = load_config()
    brand = BRANDS.get(cfg.get("brand", "kendrion"), BRANDS["kendrion"])
    splash = LoadingSplash(root, brand)

    app = MicroscopeViewer(root, splash=splash)
    try:
        if root.winfo_exists():
            root.mainloop()
    finally:
        splash.close()
        if hasattr(app, "_release_camera"):
            try:
                app._release_camera()
            except Exception:
                pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
    # Guarantee immediate process exit on Windows so DirectShow/COM threads
    # cannot keep the executable alive in the background holding the camera.
    os._exit(0)


if __name__ == "__main__":
    main()
