"""
Kendrion Microscope Viewer
Internal optical inspection & digital microscope control application for Kendrion.
"""

from __future__ import annotations

import math
import os
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from app_config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    CREDITS_TEXT_RO,
    KENDRION_RED,
    KENDRION_RED_HOVER,
    TERMS_AND_CONDITIONS_RO,
    TERMS_VERSION,
    load_config,
    resource_path,
    save_config,
)
from camera_backend import (
    CameraDevice,
    PropertySpec,
    get_camera_property_specs,
    list_cameras,
    pick_best_microscope_camera,
    set_directshow_property,
)
from image_processing import (
    AWB_MODES,
    FILTER_OPTIONS,
    MeasurementLine,
    ProcessingParams,
    apply_masks_and_overlays,
    draw_magnifier,
    format_distance,
    prepare_kendrion_badge,
    process_base_frame,
)

# Dark theme palette
BG_DARK = "#121417"
BG_PANEL = "#1B1E23"
BG_CARD = "#23272E"
BG_INPUT = "#2B3038"
FG_PRIMARY = "#F1F3F5"
FG_SECONDARY = "#AAB2BD"
FG_MUTED = "#76808F"
BORDER_COLOR = "#313742"
ACCENT_BLUE = "#2B7DE9"
ACCENT_GREEN = "#2EA043"
ACCENT_AMBER = "#D98A1B"


# ---------------------------------------------------------------------------
# Terms & Conditions Modal (First-run gate)
# ---------------------------------------------------------------------------

class TermsDialog(tk.Toplevel):
    def __init__(self, parent: tk.Tk):
        super().__init__(parent)
        self.accepted = False
        self.title(f"Termeni și Condiții – {APP_NAME}")
        self.geometry("680x560")
        self.resizable(False, False)
        self.configure(bg=BG_PANEL)
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._decline)

        ico_path = resource_path(os.path.join("assets", "kendrion_icon.ico"))
        if os.path.exists(ico_path):
            try:
                self.iconbitmap(ico_path)
            except Exception:
                pass

        # Top Kendrion banner
        top = tk.Frame(self, bg="#FFFFFF", height=64)
        top.pack(fill=tk.X)
        top.pack_propagate(False)

        self._logo_img = None
        logo_path = resource_path(os.path.join("assets", "kendrion_logo.jpg"))
        if os.path.exists(logo_path):
            try:
                pil = Image.open(logo_path)
                pil.thumbnail((180, 42), Image.Resampling.LANCZOS)
                self._logo_img = ImageTk.PhotoImage(pil)
                tk.Label(top, image=self._logo_img, bg="#FFFFFF").pack(side=tk.LEFT, padx=18, pady=10)
            except Exception:
                pass

        tk.Label(
            top,
            text="UZ INTERN EXCLUSIV KENDRION",
            bg="#FFFFFF",
            fg=KENDRION_RED,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.RIGHT, padx=18)

        tk.Frame(self, bg=KENDRION_RED, height=3).pack(fill=tk.X)

        body = tk.Frame(self, bg=BG_PANEL, padx=20, pady=14)
        body.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            body,
            text="Vă rugăm să citiți și să acceptați Termenii și Condițiile înainte de utilizare:",
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        text_frame = tk.Frame(body, bg=BORDER_COLOR, padx=1, pady=1)
        text_frame.pack(fill=tk.BOTH, expand=True)

        txt = tk.Text(
            text_frame,
            wrap=tk.WORD,
            bg=BG_DARK,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=12,
            pady=10,
        )
        sb = ttk.Scrollbar(text_frame, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        txt.insert("1.0", TERMS_AND_CONDITIONS_RO)
        txt.configure(state=tk.DISABLED)

        self.confirm_var = tk.BooleanVar(value=False)
        chk = tk.Checkbutton(
            body,
            text="Confirm că utilizez această aplicație exclusiv în interiorul organizației Kendrion.",
            variable=self.confirm_var,
            command=self._toggle_btn,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_PRIMARY,
            font=("Segoe UI", 9, "bold"),
        )
        chk.pack(anchor="w", pady=(12, 10))

        btn_row = tk.Frame(body, bg=BG_PANEL)
        btn_row.pack(fill=tk.X)

        tk.Button(
            btn_row,
            text="Refuză și Ieși",
            command=self._decline,
            bg=BG_CARD,
            fg=FG_SECONDARY,
            activebackground=BG_INPUT,
            activeforeground=FG_PRIMARY,
            relief=tk.FLAT,
            padx=16,
            pady=8,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side=tk.LEFT)

        self.accept_btn = tk.Button(
            btn_row,
            text="Accept și Continuă",
            command=self._accept,
            bg=KENDRION_RED,
            fg="#FFFFFF",
            activebackground=KENDRION_RED_HOVER,
            activeforeground="#FFFFFF",
            disabledforeground="#AAAAAA",
            relief=tk.FLAT,
            padx=20,
            pady=8,
            font=("Segoe UI", 10, "bold"),
            state=tk.DISABLED,
            cursor="hand2",
        )
        self.accept_btn.pack(side=tk.RIGHT)

        self.update_idletasks()
        x = (self.winfo_screenwidth() - self.winfo_width()) // 2
        y = (self.winfo_screenheight() - self.winfo_height()) // 2
        self.geometry(f"+{x}+{y}")

    def _toggle_btn(self):
        self.accept_btn.config(state=tk.NORMAL if self.confirm_var.get() else tk.DISABLED)

    def _accept(self):
        self.accepted = True
        self.destroy()

    def _decline(self):
        self.accepted = False
        self.destroy()


# ---------------------------------------------------------------------------
# Settings Modal (Camera Selection, Terms & Conditions, Credits)
# ---------------------------------------------------------------------------

class SettingsDialog(tk.Toplevel):
    def __init__(self, app: "MicroscopeViewer"):
        super().__init__(app.root)
        self.app = app
        self.title(f"Setări – {APP_NAME}")
        self.geometry("640x520")
        self.resizable(False, False)
        self.configure(bg=BG_PANEL)
        self.transient(app.root)
        self.grab_set()

        ico_path = resource_path(os.path.join("assets", "kendrion_icon.ico"))
        if os.path.exists(ico_path):
            try:
                self.iconbitmap(ico_path)
            except Exception:
                pass

        nb = ttk.Notebook(self)
        nb.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 8))

        tab_cam = tk.Frame(nb, bg=BG_PANEL, padx=16, pady=14)
        tab_terms = tk.Frame(nb, bg=BG_PANEL, padx=16, pady=14)
        tab_credits = tk.Frame(nb, bg=BG_PANEL, padx=16, pady=14)

        nb.add(tab_cam, text="  Cameră & Salvare  ")
        nb.add(tab_terms, text="  Termeni și Condiții  ")
        nb.add(tab_credits, text="  Credite & Despre  ")

        self._build_camera_tab(tab_cam)
        self._build_terms_tab(tab_terms)
        self._build_credits_tab(tab_credits)

        footer = tk.Frame(self, bg=BG_PANEL, padx=12, pady=8)
        footer.pack(fill=tk.X)
        tk.Button(
            footer,
            text="Închide",
            command=self.destroy,
            bg=KENDRION_RED,
            fg="#FFFFFF",
            activebackground=KENDRION_RED_HOVER,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=20,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        self.update_idletasks()
        x = app.root.winfo_x() + (app.root.winfo_width() - self.winfo_width()) // 2
        y = app.root.winfo_y() + (app.root.winfo_height() - self.winfo_height()) // 2
        self.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _build_camera_tab(self, parent: tk.Frame):
        tk.Label(
            parent,
            text="Selectare Cameră / Microscop",
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))

        tk.Label(
            parent,
            text="Aplicația detectează automat microscopul conectat. Dacă s-a selectat altă cameră, alegeți manual dispozitivul corect mai jos:",
            bg=BG_PANEL,
            fg=FG_SECONDARY,
            font=("Segoe UI", 8),
            wraplength=560,
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        self.cam_list_var = tk.StringVar()
        self.cam_combo = ttk.Combobox(parent, textvariable=self.cam_list_var, state="readonly", font=("Segoe UI", 9))
        self.cam_combo.pack(fill=tk.X, pady=(0, 8))
        self._populate_cameras()

        cam_btns = tk.Frame(parent, bg=BG_PANEL)
        cam_btns.pack(fill=tk.X, pady=(0, 14))

        tk.Button(
            cam_btns,
            text="Conectează camera selectată",
            command=self._connect_selected,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            cam_btns,
            text="Auto-detectează Microscop",
            command=self._auto_detect,
            bg=ACCENT_GREEN,
            fg="#FFFFFF",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            cam_btns,
            text="Reîmprospătează",
            command=self._refresh_cameras,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=10,
            pady=6,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # Resolution & Driver
        tk.Frame(parent, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=8)

        res_row = tk.Frame(parent, bg=BG_PANEL)
        res_row.pack(fill=tk.X, pady=6)
        tk.Label(res_row, text="Rezoluție captură:", bg=BG_PANEL, fg=FG_PRIMARY, font=("Segoe UI", 9)).pack(side=tk.LEFT)
        self.res_combo = ttk.Combobox(
            res_row,
            textvariable=self.app.res_var,
            values=["1920x1080", "1280x720", "1024x768", "640x480"],
            width=14,
            state="readonly",
        )
        self.res_combo.pack(side=tk.LEFT, padx=10)
        self.res_combo.bind("<<ComboboxSelected>>", lambda _e: self.app.apply_resolution())

        tk.Button(
            res_row,
            text="Setări Driver DirectShow",
            command=self.app.open_driver_settings,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=12,
            pady=5,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        # Save folder & capture options
        tk.Frame(parent, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=8)

        tk.Label(
            parent,
            text="Salvare Capturi (Foto & Video)",
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(4, 6))

        dir_row = tk.Frame(parent, bg=BG_PANEL)
        dir_row.pack(fill=tk.X, pady=(0, 8))
        self.dir_var = tk.StringVar(value=self.app.captures_dir)
        tk.Entry(
            dir_row,
            textvariable=self.dir_var,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 9),
            state="readonly",
            readonlybackground=BG_INPUT,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4, padx=(0, 8))
        tk.Button(
            dir_row,
            text="Alege folder...",
            command=self._choose_folder,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=12,
            pady=5,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side=tk.RIGHT)

        tk.Checkbutton(
            parent,
            text="Include sigla Kendrion pe fotografiile și videoclipurile salvate",
            variable=self.app.burn_logo_var,
            command=self.app.save_current_config,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_PRIMARY,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=2)

        tk.Checkbutton(
            parent,
            text="Include măștile / măsurătorile active pe fotografiile salvate",
            variable=self.app.burn_overlays_var,
            command=self.app.save_current_config,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground=FG_PRIMARY,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=2)

    def _populate_cameras(self):
        cams = self.app.detected_cameras
        labels = [c.display_label for c in cams]
        self.cam_combo["values"] = labels
        current_idx = self.app.camera_index
        for c in cams:
            if c.index == current_idx:
                self.cam_list_var.set(c.display_label)
                return
        if labels:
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
        chosen = filedialog.askdirectory(initialdir=self.app.captures_dir, title="Selectează folderul de capturi")
        if chosen:
            self.app.set_captures_dir(chosen)
            self.dir_var.set(chosen)

    def _build_terms_tab(self, parent: tk.Frame):
        accepted_at = self.app.config.get("terms_accepted_at", "N/A")
        tk.Label(
            parent,
            text=f"Status: Acceptat ({accepted_at}) – Versiune {TERMS_VERSION}",
            bg=BG_PANEL,
            fg="#56D364",
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        box = tk.Frame(parent, bg=BORDER_COLOR, padx=1, pady=1)
        box.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(
            box,
            wrap=tk.WORD,
            bg=BG_DARK,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=10,
            pady=10,
        )
        sb = ttk.Scrollbar(box, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        txt.insert("1.0", TERMS_AND_CONDITIONS_RO)
        txt.configure(state=tk.DISABLED)

    def _build_credits_tab(self, parent: tk.Frame):
        header = tk.Frame(parent, bg="#FFFFFF", padx=14, pady=10)
        header.pack(fill=tk.X, pady=(0, 10))

        self._credits_logo = None
        logo_path = resource_path(os.path.join("assets", "kendrion_logo.jpg"))
        if os.path.exists(logo_path):
            try:
                pil = Image.open(logo_path)
                pil.thumbnail((170, 38), Image.Resampling.LANCZOS)
                self._credits_logo = ImageTk.PhotoImage(pil)
                tk.Label(header, image=self._credits_logo, bg="#FFFFFF").pack(side=tk.LEFT)
            except Exception:
                pass

        tk.Label(
            header,
            text=f"v{APP_VERSION}",
            bg="#FFFFFF",
            fg=KENDRION_RED,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.RIGHT)

        box = tk.Frame(parent, bg=BORDER_COLOR, padx=1, pady=1)
        box.pack(fill=tk.BOTH, expand=True)
        txt = tk.Text(
            box,
            wrap=tk.WORD,
            bg=BG_DARK,
            fg=FG_PRIMARY,
            font=("Segoe UI", 9),
            relief=tk.FLAT,
            padx=12,
            pady=10,
        )
        sb = ttk.Scrollbar(box, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        txt.insert("1.0", CREDITS_TEXT_RO)
        txt.configure(state=tk.DISABLED)


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

class MicroscopeViewer:
    SIDEBAR_WIDTH = 348

    def __init__(self, root: tk.Tk):
        self.root = root
        self.config = load_config()
        self.captures_dir = self.config["captures_dir"]
        os.makedirs(self.captures_dir, exist_ok=True)

        self.root.title(f"{APP_NAME} v{APP_VERSION}")
        self.root.geometry("1360x820")
        self.root.minsize(1040, 660)
        self.root.configure(bg=BG_DARK)

        ico_path = resource_path(os.path.join("assets", "kendrion_icon.ico"))
        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(ico_path)
            except Exception:
                pass

        self._configure_ttk_styles()

        # First-run Terms & Conditions check
        if not self.config.get("terms_accepted") or self.config.get("terms_version") != TERMS_VERSION:
            self.root.withdraw()
            dlg = TermsDialog(self.root)
            self.root.wait_window(dlg)
            if not dlg.accepted:
                self.root.destroy()
                return
            self.config["terms_accepted"] = True
            self.config["terms_version"] = TERMS_VERSION
            self.config["terms_accepted_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            save_config(self.config)
            self.root.deiconify()

        # Runtime state
        self.detected_cameras: List[CameraDevice] = []
        self.camera_index: int = -1
        self.camera_name: str = "Neconectat"
        self.cap: Optional[cv2.VideoCapture] = None
        self.hw_specs: Dict[str, PropertySpec] = {}
        self.running = True
        self.frozen = False
        self.frozen_frame: Optional[np.ndarray] = None
        self.current_frame: Optional[np.ndarray] = None
        self.processed_base: Optional[np.ndarray] = None
        self.rendered_frame: Optional[np.ndarray] = None
        self.photo_image: Optional[ImageTk.PhotoImage] = None
        self.capture_count = 0

        # Video recording state
        self.recording = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.record_start_time: float = 0.0
        self.record_path: str = ""

        # Canvas viewport geometry (prevents preview from ever expanding)
        self.canvas_w = 800
        self.canvas_h = 600
        self.canvas_img_id: Optional[int] = None
        self.display_rect: Tuple[int, int, int, int] = (0, 0, 800, 600)

        # Interactive tools state
        self.cursor_norm: Optional[Tuple[float, float]] = None
        self.pan_drag_start: Optional[Tuple[int, int, float, float]] = None
        self.measure_mode = tk.BooleanVar(value=False)
        self.measurements: List[MeasurementLine] = []
        self.active_measure_p1: Optional[Tuple[float, float]] = None

        self.magnifier_enabled = tk.BooleanVar(value=False)
        self.magnifier_zoom = tk.DoubleVar(value=3.0)
        self.magnifier_radius = tk.IntVar(value=95)

        # Processing & UI variables
        self.res_var = tk.StringVar(value=self.config.get("resolution", "1920x1080"))
        self.burn_logo_var = tk.BooleanVar(value=bool(self.config.get("burn_logo_on_capture", True)))
        self.burn_overlays_var = tk.BooleanVar(value=bool(self.config.get("burn_overlays_on_capture", True)))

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

        # Masks & Overlays
        self.mask_crosshair_var = tk.BooleanVar(value=False)
        self.mask_grid_var = tk.BooleanVar(value=False)
        self.mask_circles_var = tk.BooleanVar(value=False)
        self.mask_thirds_var = tk.BooleanVar(value=False)
        self.mask_vignette_var = tk.BooleanVar(value=False)
        self.mask_roi_var = tk.BooleanVar(value=False)
        self.mask_scale_bar_var = tk.BooleanVar(value=False)
        self.mask_timestamp_var = tk.BooleanVar(value=False)
        self.show_logo_var = tk.BooleanVar(value=True)

        # Measurement calibration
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
        self.hw_sliders: Dict[str, tk.Scale] = {}
        self._suppress_hw_callbacks = False

        # Load Kendrion assets
        self.logo_badge = prepare_kendrion_badge(resource_path(os.path.join("assets", "kendrion_logo.jpg")))
        self.header_logo_img: Optional[ImageTk.PhotoImage] = None

        self._build_ui()
        self._bind_shortcuts()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Auto-connect to the active microscope right away
        self.root.after(60, self.auto_connect_microscope)
        self.root.after(100, self._update_frame)

    def _configure_ttk_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TNotebook", background=BG_PANEL, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            background=BG_CARD,
            foreground=FG_SECONDARY,
            padding=[10, 6],
            font=("Segoe UI", 9, "bold"),
            borderwidth=0,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", KENDRION_RED)],
            foreground=[("selected", "#FFFFFF")],
        )
        style.configure(
            "TCombobox",
            fieldbackground=BG_INPUT,
            background=BG_CARD,
            foreground=FG_PRIMARY,
            arrowcolor=FG_PRIMARY,
            bordercolor=BORDER_COLOR,
        )
        style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT)], foreground=[("readonly", FG_PRIMARY)])

    # -----------------------------------------------------------------------
    # UI Construction (Grid layout with fixed sidebar so preview NEVER grows)
    # -----------------------------------------------------------------------

    def _build_ui(self):
        # 1. Top Header Bar
        header = tk.Frame(self.root, bg=BG_PANEL, height=54)
        header.pack(side=tk.TOP, fill=tk.X)
        header.pack_propagate(False)

        # Kendrion Logo pill in top-left corner
        logo_pill = tk.Frame(header, bg="#FFFFFF", padx=10, pady=4)
        logo_pill.pack(side=tk.LEFT, padx=(12, 12), pady=8)
        logo_path = resource_path(os.path.join("assets", "kendrion_logo.jpg"))
        if os.path.exists(logo_path):
            try:
                pil = Image.open(logo_path)
                pil.thumbnail((145, 30), Image.Resampling.LANCZOS)
                self.header_logo_img = ImageTk.PhotoImage(pil)
                tk.Label(logo_pill, image=self.header_logo_img, bg="#FFFFFF").pack()
            except Exception:
                tk.Label(logo_pill, text="KENDRION", bg="#FFFFFF", fg=KENDRION_RED, font=("Segoe UI", 11, "bold")).pack()
        else:
            tk.Label(logo_pill, text="KENDRION", bg="#FFFFFF", fg=KENDRION_RED, font=("Segoe UI", 11, "bold")).pack()

        title_col = tk.Frame(header, bg=BG_PANEL)
        title_col.pack(side=tk.LEFT, pady=6)
        tk.Label(
            title_col,
            text=APP_NAME,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            anchor="w",
        ).pack(anchor="w")
        tk.Label(
            title_col,
            text="Uz Intern Kendrion • Inspecție Optică",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            anchor="w",
        ).pack(anchor="w")

        # Right side of header: camera status badge + Settings button
        tk.Button(
            header,
            text="⚙  Setări",
            command=self.open_settings,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            activebackground=BG_INPUT,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=14,
            pady=6,
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(6, 12), pady=10)

        tk.Button(
            header,
            text="📁  Deschide",
            command=self.open_captures_folder,
            bg=BG_CARD,
            fg=FG_SECONDARY,
            activebackground=BG_INPUT,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=10,
            pady=6,
            font=("Segoe UI", 9),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=3, pady=10)

        self.dest_btn = tk.Button(
            header,
            text=self._format_dest_btn_text(),
            command=self.choose_captures_folder,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            activebackground=ACCENT_BLUE,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=10,
            pady=6,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        self.dest_btn.pack(side=tk.RIGHT, padx=3, pady=10)

        self.cam_badge = tk.Label(
            header,
            text="● Se caută microscopul...",
            bg=BG_CARD,
            fg="#F0B429",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
        )
        self.cam_badge.pack(side=tk.RIGHT, padx=8, pady=10)

        # Thin Kendrion Red accent line
        tk.Frame(self.root, bg=KENDRION_RED, height=2).pack(side=tk.TOP, fill=tk.X)

        # 2. Main Body using GRID (Column 0 expands, Column 1 is strictly fixed width)
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        body.grid_columnconfigure(1, weight=0, minsize=self.SIDEBAR_WIDTH)

        # --- LEFT: Video Canvas + Quick Microscope Toolbar + Status Bar ---
        left_col = tk.Frame(body, bg=BG_DARK)
        left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_col.grid_rowconfigure(0, weight=1)
        left_col.grid_columnconfigure(0, weight=1)

        # Canvas container with pack_propagate(False) guarantees video NEVER resizes layout
        viewport_frame = tk.Frame(left_col, bg="#090B0E", highlightbackground=BORDER_COLOR, highlightthickness=1)
        viewport_frame.grid(row=0, column=0, sticky="nsew")
        viewport_frame.pack_propagate(False)

        self.video_canvas = tk.Canvas(viewport_frame, bg="#090B0E", highlightthickness=0, cursor="crosshair")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        self.video_canvas.bind("<Configure>", self._on_canvas_resize)
        self.video_canvas.bind("<Motion>", self._on_canvas_motion)
        self.video_canvas.bind("<Leave>", self._on_canvas_leave)
        self.video_canvas.bind("<Button-1>", self._on_canvas_left_down)
        self.video_canvas.bind("<B1-Motion>", self._on_canvas_left_drag)
        self.video_canvas.bind("<ButtonRelease-1>", self._on_canvas_left_up)
        self.video_canvas.bind("<MouseWheel>", self._on_canvas_wheel)

        # Quick Action Toolbar (Snap, Record, Freeze, Magnifier, Measure, HDR, AWB, AE, AF, Zoom)
        toolbar = tk.Frame(left_col, bg=BG_PANEL, padx=8, pady=6)
        toolbar.grid(row=1, column=0, sticky="ew", pady=(8, 0))

        self.snap_btn = self._tool_btn(toolbar, "📷 Snap", self.take_picture, bg=KENDRION_RED, fg="#FFFFFF", bold=True)
        self.rec_btn = self._tool_btn(toolbar, "⏺ Record", self.toggle_recording, bg=BG_CARD)
        self.freeze_btn = self._tool_btn(toolbar, "❄ Freeze", self.toggle_freeze, bg=BG_CARD)
        self.mag_btn = self._tool_btn(toolbar, "🔍 Lupă", self.toggle_magnifier, bg=BG_CARD)
        self.meas_btn = self._tool_btn(toolbar, "📏 Măsoară", self.toggle_measure, bg=BG_CARD)

        tk.Frame(toolbar, bg=BORDER_COLOR, width=1, height=24).pack(side=tk.LEFT, padx=6, pady=2)

        self.hdr_btn = self._tool_btn(toolbar, "⚡ HDR", self.toggle_hdr, bg=BG_CARD)
        self.awb_btn = self._tool_btn(toolbar, "🎨 AWB", self.toggle_awb, bg=BG_CARD)
        self.ae_btn = self._tool_btn(toolbar, "☀ AE", self.toggle_ae, bg=BG_CARD)
        self.af_btn = self._tool_btn(toolbar, "🎯 AF", self.toggle_af, bg=BG_CARD)

        # Zoom controls on the right of the toolbar
        zoom_box = tk.Frame(toolbar, bg=BG_PANEL)
        zoom_box.pack(side=tk.RIGHT)
        self._tool_btn(zoom_box, "−", lambda: self.step_zoom(-0.25), bg=BG_CARD, padx=8)
        self.zoom_badge = tk.Button(
            zoom_box,
            text="1.0×",
            command=self.reset_zoom_pan,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            padx=8,
            pady=5,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        )
        self.zoom_badge.pack(side=tk.LEFT, padx=2)
        self._tool_btn(zoom_box, "+", lambda: self.step_zoom(0.25), bg=BG_CARD, padx=8)

        # Status Bar
        status_bar = tk.Frame(left_col, bg=BG_CARD, padx=10, pady=5)
        status_bar.grid(row=2, column=0, sticky="ew", pady=(6, 0))

        self.status_label = tk.Label(
            status_bar,
            text="Gata. Apasă Snap (Space) pentru captură foto sau folosește bara de unelte.",
            bg=BG_CARD,
            fg=FG_SECONDARY,
            font=("Segoe UI", 8),
            anchor="w",
        )
        self.status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.res_label = tk.Label(
            status_bar,
            text="Rezoluție: --",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        )
        self.res_label.pack(side=tk.RIGHT)

        # --- RIGHT: Fixed-width Tabbed Control Sidebar ---
        sidebar = tk.Frame(body, bg=BG_PANEL, width=self.SIDEBAR_WIDTH, highlightbackground=BORDER_COLOR, highlightthickness=1)
        sidebar.grid(row=0, column=1, sticky="nsew")
        sidebar.grid_propagate(False)
        sidebar.pack_propagate(False)

        self.notebook = ttk.Notebook(sidebar)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        tab_hw = self._create_scrollable_tab(self.notebook, "Microscop")
        tab_fx = self._create_scrollable_tab(self.notebook, "Filtre & Măști")
        tab_tools = self._create_scrollable_tab(self.notebook, "Măsurare & Lupă")

        self._build_hardware_tab(tab_hw)
        self._build_filters_masks_tab(tab_fx)
        self._build_measure_zoom_tab(tab_tools)

    def _create_scrollable_tab(self, nb: ttk.Notebook, title: str) -> tk.Frame:
        outer = tk.Frame(nb, bg=BG_PANEL)
        nb.add(outer, text=f" {title} ")

        canvas = tk.Canvas(outer, bg=BG_PANEL, highlightthickness=0)
        sb = ttk.Scrollbar(outer, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG_PANEL, padx=10, pady=8)

        win_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=sb.set)

        inner.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))

        sb.pack(side=tk.RIGHT, fill=tk.Y)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Mousewheel scrolling inside sidebar
        def _on_mw(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        inner.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", _on_mw))
        inner.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        return inner

    def _tool_btn(self, parent, text, command, bg=BG_CARD, fg=FG_PRIMARY, bold=False, padx=9):
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=BG_INPUT,
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            padx=padx,
            pady=5,
            font=("Segoe UI", 8, "bold" if bold else "normal"),
            cursor="hand2",
        )
        btn.pack(side=tk.LEFT, padx=2)
        return btn

    def _section(self, parent: tk.Frame, title: str):
        tk.Label(
            parent,
            text=title.upper(),
            bg=BG_PANEL,
            fg=KENDRION_RED,
            font=("Segoe UI", 8, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(10, 2))
        tk.Frame(parent, bg=BORDER_COLOR, height=1).pack(fill=tk.X, pady=(0, 6))

    def _add_slider(self, parent, label, var, from_, to, res, command):
        row = tk.Frame(parent, bg=BG_PANEL)
        row.pack(fill=tk.X, pady=2)
        tk.Label(row, text=label, bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8), width=13, anchor="w").pack(
            side=tk.LEFT
        )
        scale = tk.Scale(
            row,
            variable=var,
            from_=from_,
            to=to,
            resolution=res,
            orient=tk.HORIZONTAL,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            highlightthickness=0,
            troughcolor=BG_INPUT,
            activebackground=KENDRION_RED,
            sliderlength=14,
            showvalue=True,
            font=("Segoe UI", 8),
            command=command,
        )
        scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        return scale

    # --- Tab 1: Hardware Microscope Controls ---
    def _build_hardware_tab(self, parent: tk.Frame):
        self._section(parent, "Focus & Expunere (Hardware)")

        auto_row = tk.Frame(parent, bg=BG_PANEL)
        auto_row.pack(fill=tk.X, pady=(0, 6))
        for txt, var, cmd in (
            ("Auto-Focus (AF)", self.af_var, self._on_af_toggle),
            ("Auto-Expunere (AE)", self.ae_var, self._on_ae_toggle),
        ):
            tk.Checkbutton(
                auto_row,
                text=txt,
                variable=var,
                command=cmd,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_PANEL,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 8, "bold"),
            ).pack(side=tk.LEFT, padx=(0, 8))

        af_btns = tk.Frame(parent, bg=BG_PANEL)
        af_btns.pack(fill=tk.X, pady=(0, 4))
        tk.Button(
            af_btns,
            text="🎯 Focus Automat (1-Shot)",
            command=self.trigger_one_shot_af,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=5,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        tk.Checkbutton(
            af_btns,
            text="BLC (Comp. Lumină)",
            variable=self.blc_var,
            command=self._on_blc_toggle,
            bg=BG_PANEL,
            fg=FG_SECONDARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 8),
        ).pack(side=tk.RIGHT)

        self.hw_sliders["focus"] = self._add_slider(
            parent, "Focus", self.hw_vars["focus"], 0, 1280, 1, lambda v: self._on_hw_slider("focus", float(v))
        )
        self.hw_sliders["exposure"] = self._add_slider(
            parent, "Expunere", self.hw_vars["exposure"], -13, 0, 1, lambda v: self._on_hw_slider("exposure", float(v))
        )

        self._section(parent, "Parametri Senzor UVC")
        hw_defs = [
            ("brightness", "Luminozitate", 0, 100),
            ("contrast", "Contrast", 0, 100),
            ("saturation", "Saturație", 0, 100),
            ("sharpness", "Claritate", 0, 100),
            ("gamma", "Gamma", 0, 100),
            ("hue", "Nuanță (Hue)", 0, 100),
            ("gain", "Amplif. (Gain)", 0, 100),
        ]
        for key, label, mn, mx in hw_defs:
            self.hw_sliders[key] = self._add_slider(
                parent, label, self.hw_vars[key], mn, mx, 1, lambda v, k=key: self._on_hw_slider(k, float(v))
            )

        btn_row = tk.Frame(parent, bg=BG_PANEL)
        btn_row.pack(fill=tk.X, pady=(10, 4))
        tk.Button(
            btn_row,
            text="Reset Hardware",
            command=self.reset_hardware_defaults,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=6,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            btn_row,
            text="Driver DirectShow",
            command=self.open_driver_settings,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=6,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(4, 0))

    # --- Tab 2: Filters, HDR, AWB, Masks ---
    def _build_filters_masks_tab(self, parent: tk.Frame):
        self._section(parent, "Filtru Video & HDR")

        f_row = tk.Frame(parent, bg=BG_PANEL)
        f_row.pack(fill=tk.X, pady=3)
        tk.Label(f_row, text="Filtru:", bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8), width=10, anchor="w").pack(side=tk.LEFT)
        ttk.Combobox(
            f_row, textvariable=self.filter_var, values=FILTER_OPTIONS, state="readonly", font=("Segoe UI", 8)
        ).pack(side=tk.RIGHT, fill=tk.X, expand=True)

        tk.Checkbutton(
            parent,
            text="Activează HDR (Contrast Local & Detalii)",
            variable=self.hdr_var,
            command=self._sync_toolbar_styles,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(6, 0))
        self._add_slider(parent, "Intensitate HDR", self.hdr_strength_var, 10, 100, 1, None)

        self._section(parent, "Balans de Alb (AWB)")
        awb_row = tk.Frame(parent, bg=BG_PANEL)
        awb_row.pack(fill=tk.X, pady=3)
        tk.Label(awb_row, text="Mod AWB:", bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8), width=10, anchor="w").pack(side=tk.LEFT)
        awb_cb = ttk.Combobox(
            awb_row, textvariable=self.awb_mode_var, values=AWB_MODES, state="readonly", font=("Segoe UI", 8)
        )
        awb_cb.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        awb_cb.bind("<<ComboboxSelected>>", lambda _e: self._sync_toolbar_styles())

        self._add_slider(parent, "Canal Roșu (R)", self.gain_r_var, 0.5, 1.8, 0.02, None)
        self._add_slider(parent, "Canal Verde (G)", self.gain_g_var, 0.5, 1.8, 0.02, None)
        self._add_slider(parent, "Canal Albastru (B)", self.gain_b_var, 0.5, 1.8, 0.02, None)

        self._section(parent, "Orientare Imagine")
        rot_row = tk.Frame(parent, bg=BG_PANEL)
        rot_row.pack(fill=tk.X, pady=3)
        tk.Label(rot_row, text="Rotație:", bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for angle in (0, 90, 180, 270):
            tk.Radiobutton(
                rot_row,
                text=f"{angle}°",
                variable=self.rotation_var,
                value=angle,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_PANEL,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=3)

        flip_row = tk.Frame(parent, bg=BG_PANEL)
        flip_row.pack(fill=tk.X, pady=2)
        for txt, var in (("Oglindă Orizontal (Flip H)", self.flip_h_var), ("Vertical (Flip V)", self.flip_v_var)):
            tk.Checkbutton(
                flip_row,
                text=txt,
                variable=var,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_PANEL,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=(0, 8))

        self._section(parent, "Măști & Overlay-uri Video")
        masks = [
            ("Reticul gradat (Crosshair)", self.mask_crosshair_var),
            ("Grilă calibrare (Grid)", self.mask_grid_var),
            ("Cercuri concentrice (Țintă)", self.mask_circles_var),
            ("Regula treimilor (3×3)", self.mask_thirds_var),
            ("Mască circulară microscop", self.mask_vignette_var),
            ("Chenar ROI central", self.mask_roi_var),
            ("Bară scară (Scale Bar)", self.mask_scale_bar_var),
            ("Data & Ora pe video", self.mask_timestamp_var),
            ("Siglă Kendrion pe colț", self.show_logo_var),
        ]
        for txt, var in masks:
            tk.Checkbutton(
                parent,
                text=txt,
                variable=var,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_PANEL,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 8),
            ).pack(anchor="w", pady=1)

        tk.Button(
            parent,
            text="Resetează Filtre & Măști",
            command=self.reset_filters_masks,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=6,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(fill=tk.X, pady=(10, 4))

    # --- Tab 3: Measure, Magnifier & Zoom ---
    def _build_measure_zoom_tab(self, parent: tk.Frame):
        self._section(parent, "Măsurare pe Video (Measure)")
        tk.Checkbutton(
            parent,
            text="Mod Măsurare activ (click 2 puncte pe video)",
            variable=self.measure_mode,
            command=self._sync_toolbar_styles,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 6))

        unit_row = tk.Frame(parent, bg=BG_PANEL)
        unit_row.pack(fill=tk.X, pady=3)
        tk.Label(unit_row, text="Unitate:", bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for u in ("mm", "µm", "px"):
            tk.Radiobutton(
                unit_row,
                text=u,
                variable=self.measure_unit_var,
                value=u,
                command=self.save_current_config,
                bg=BG_PANEL,
                fg=FG_PRIMARY,
                selectcolor=BG_INPUT,
                activebackground=BG_PANEL,
                activeforeground="#FFFFFF",
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=6)

        cal_row = tk.Frame(parent, bg=BG_PANEL)
        cal_row.pack(fill=tk.X, pady=4)
        tk.Label(cal_row, text="Calibrare (px/mm):", bg=BG_PANEL, fg=FG_SECONDARY, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        cal_entry = tk.Entry(
            cal_row,
            textvariable=self.px_per_mm_var,
            bg=BG_INPUT,
            fg=FG_PRIMARY,
            insertbackground="#FFFFFF",
            relief=tk.FLAT,
            width=10,
            font=("Segoe UI", 9),
        )
        cal_entry.pack(side=tk.RIGHT, ipady=2)
        cal_entry.bind("<FocusOut>", lambda _e: self.save_current_config())

        m_btns = tk.Frame(parent, bg=BG_PANEL)
        m_btns.pack(fill=tk.X, pady=(4, 6))
        tk.Button(
            m_btns,
            text="Calibrează ultima linie",
            command=self.calibrate_from_last_line,
            bg=ACCENT_BLUE,
            fg="#FFFFFF",
            relief=tk.FLAT,
            pady=5,
            font=("Segoe UI", 8, "bold"),
            cursor="hand2",
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        tk.Button(
            m_btns,
            text="Șterge linii",
            command=self.clear_measurements,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=5,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(4, 0))

        self.measure_info_lbl = tk.Label(
            parent,
            text="Nicio măsurătoare activă.",
            bg=BG_CARD,
            fg=FG_SECONDARY,
            font=("Segoe UI", 8),
            justify=tk.LEFT,
            anchor="w",
            padx=8,
            pady=6,
        )
        self.measure_info_lbl.pack(fill=tk.X, pady=(2, 8))

        self._section(parent, "Lupă (Magnifier)")
        tk.Checkbutton(
            parent,
            text="Activează Lupă la cursor (tasta M)",
            variable=self.magnifier_enabled,
            command=self._sync_toolbar_styles,
            bg=BG_PANEL,
            fg=FG_PRIMARY,
            selectcolor=BG_INPUT,
            activebackground=BG_PANEL,
            activeforeground="#FFFFFF",
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", pady=(0, 4))
        self._add_slider(parent, "Mărire Lupă (×)", self.magnifier_zoom, 1.5, 6.0, 0.5, None)
        self._add_slider(parent, "Dimensiune Lupă", self.magnifier_radius, 55, 160, 5, None)

        self._section(parent, "Zoom Digital & Pan")
        self._add_slider(
            parent, "Zoom (×)", self.zoom_var, 1.0, 8.0, 0.1, lambda _v: self._update_zoom_badge()
        )
        tk.Label(
            parent,
            text="Sfat: Folosește rotița mouse-ului pe imagine pentru Zoom și trage cu click-stânga pentru Pan.",
            bg=BG_PANEL,
            fg=FG_MUTED,
            font=("Segoe UI", 8),
            wraplength=290,
            justify=tk.LEFT,
        ).pack(fill=tk.X, pady=(4, 6))
        tk.Button(
            parent,
            text="Reset Zoom & Pan (1.0×)",
            command=self.reset_zoom_pan,
            bg=BG_CARD,
            fg=FG_PRIMARY,
            relief=tk.FLAT,
            pady=6,
            font=("Segoe UI", 8),
            cursor="hand2",
        ).pack(fill=tk.X)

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

    # -----------------------------------------------------------------------
    # Camera Auto-Detection & Hardware Control
    # -----------------------------------------------------------------------

    def auto_connect_microscope(self, force: bool = False):
        self.detected_cameras = list_cameras()
        if not self.detected_cameras:
            self.cam_badge.config(text="● Nicio cameră detectată", fg="#FF6B6B")
            self.status_label.config(text="Nu s-a găsit nicio cameră conectată. Verifică cablul USB al microscopului.", fg="#FF6B6B")
            return

        chosen: Optional[CameraDevice] = None
        pref_name = self.config.get("preferred_camera_name", "")

        # Always prioritize a connected microscope over a previously saved webcam unless user manually picked one
        microscopes = [c for c in self.detected_cameras if c.is_microscope]
        if not force and pref_name:
            for c in self.detected_cameras:
                if c.name == pref_name:
                    chosen = c
                    break

        if chosen is None or (force and microscopes):
            chosen = pick_best_microscope_camera(self.detected_cameras)

        if chosen is not None:
            self.connect_camera(chosen.index, chosen.name, remember=False)

    def connect_camera(self, index: int, name: str = "", remember: bool = False):
        if self.recording:
            self.toggle_recording()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self.cam_badge.config(text=f"● Eroare cameră [{index}]", fg="#FF6B6B")
            self.status_label.config(text=f"Nu s-a putut deschide camera [{index}] {name}.", fg="#FF6B6B")
            return

        w_str, h_str = self.res_var.get().split("x")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w_str))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h_str))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.cap = cap
        self.camera_index = index
        self.camera_name = name or f"Camera {index}"
        self.frozen = False
        self.frozen_frame = None

        if remember:
            self.config["preferred_camera_name"] = self.camera_name
            self.save_current_config()

        self.cam_badge.config(text=f"● {self.camera_name} (#{index})", fg="#56D364")
        self.res_label.config(text=f"Rezoluție: {w}×{h}")
        self.status_label.config(text=f"Conectat instant la {self.camera_name} ({w}×{h}).", fg="#58A6FF")

        self._sync_hardware_controls()
        self._sync_toolbar_styles()

    def _sync_hardware_controls(self):
        """Read exact UVC ranges & current values from DirectShow for the connected camera."""
        self.hw_specs = get_camera_property_specs(self.camera_index)
        self._suppress_hw_callbacks = True
        try:
            for key, slider in self.hw_sliders.items():
                spec = self.hw_specs.get(key)
                if spec is not None:
                    slider.config(
                        state=tk.NORMAL,
                        from_=spec.min_val,
                        to=spec.max_val,
                        resolution=max(1, spec.step),
                    )
                    self.hw_vars[key].set(spec.current)
                else:
                    slider.config(state=tk.DISABLED)

            if "focus" in self.hw_specs:
                self.af_var.set(self.hw_specs["focus"].is_auto)
            if "exposure" in self.hw_specs:
                self.ae_var.set(self.hw_specs["exposure"].is_auto)
            if "backlight" in self.hw_specs:
                self.blc_var.set(bool(self.hw_specs["backlight"].current))
        finally:
            self._suppress_hw_callbacks = False

    def _on_hw_slider(self, prop_name: str, value: float):
        if self._suppress_hw_callbacks or self.cap is None:
            return
        ival = int(round(value))
        if prop_name == "focus" and self.af_var.get():
            self.af_var.set(False)
            self._sync_toolbar_styles()
        if prop_name == "exposure" and self.ae_var.get():
            self.ae_var.set(False)
            self._sync_toolbar_styles()

        # Apply directly via DirectShow (ensures Manual flag + full range) and mirror to OpenCV
        ok = set_directshow_property(self.camera_index, prop_name, ival, auto=False)
        if not ok:
            cv_map = {
                "brightness": cv2.CAP_PROP_BRIGHTNESS,
                "contrast": cv2.CAP_PROP_CONTRAST,
                "saturation": cv2.CAP_PROP_SATURATION,
                "sharpness": cv2.CAP_PROP_SHARPNESS,
                "gamma": cv2.CAP_PROP_GAMMA,
                "hue": cv2.CAP_PROP_HUE,
                "gain": cv2.CAP_PROP_GAIN,
                "exposure": cv2.CAP_PROP_EXPOSURE,
                "focus": cv2.CAP_PROP_FOCUS,
            }
            if prop_name in cv_map:
                self.cap.set(cv_map[prop_name], float(ival))

    def _on_af_toggle(self):
        if self.cap is None:
            return
        auto = self.af_var.get()
        cur = int(self.hw_vars["focus"].get())
        set_directshow_property(self.camera_index, "focus", cur, auto=auto)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 1.0 if auto else 0.0)
        self._sync_toolbar_styles()
        self.status_label.config(text=f"Auto-Focus (AF): {'PORNIT' if auto else 'MANUAL'}", fg=FG_PRIMARY)

    def trigger_one_shot_af(self):
        if self.cap is None:
            return
        cur = int(self.hw_vars["focus"].get())
        set_directshow_property(self.camera_index, "focus", cur, auto=True)
        self.af_var.set(True)
        self._sync_toolbar_styles()
        self.status_label.config(text="Auto-Focus (1-Shot) declanșat...", fg="#58A6FF")

        def _lock_af():
            specs = get_camera_property_specs(self.camera_index)
            if "focus" in specs:
                val = specs["focus"].current
                self._suppress_hw_callbacks = True
                self.hw_vars["focus"].set(val)
                self._suppress_hw_callbacks = False
                set_directshow_property(self.camera_index, "focus", val, auto=False)
                self.af_var.set(False)
                self._sync_toolbar_styles()
                self.status_label.config(text=f"Focus blocat la {val}.", fg="#56D364")

        self.root.after(1400, _lock_af)

    def _on_ae_toggle(self):
        if self.cap is None:
            return
        auto = self.ae_var.get()
        cur = int(self.hw_vars["exposure"].get())
        set_directshow_property(self.camera_index, "exposure", cur, auto=auto)
        self._sync_toolbar_styles()
        self.status_label.config(text=f"Auto-Expunere (AE): {'PORNIT' if auto else 'MANUAL'}", fg=FG_PRIMARY)

    def _on_blc_toggle(self):
        if self.cap is None:
            return
        val = 1 if self.blc_var.get() else 0
        set_directshow_property(self.camera_index, "backlight", val, auto=False)

    def reset_hardware_defaults(self):
        if self.cap is None:
            return
        self._suppress_hw_callbacks = True
        try:
            for name, spec in self.hw_specs.items():
                if name in self.hw_vars:
                    self.hw_vars[name].set(spec.default)
                auto = name == "exposure" and spec.supports_auto
                set_directshow_property(self.camera_index, name, spec.default, auto=auto)
            self.ae_var.set(True)
            self.af_var.set(False)
            self.blc_var.set(False)
        finally:
            self._suppress_hw_callbacks = False
        self._sync_toolbar_styles()
        self.status_label.config(text="Setările hardware ale microscopului au fost resetate la valorile implicite.", fg="#56D364")

    def apply_resolution(self):
        self.save_current_config()
        if self.cap is None or not self.cap.isOpened():
            return
        w_str, h_str = self.res_var.get().split("x")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(w_str))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(h_str))
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.res_label.config(text=f"Rezoluție: {w}×{h}")

    def open_driver_settings(self):
        if self.cap is not None and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_SETTINGS, 1)

    # -----------------------------------------------------------------------
    # Quick Toolbar Toggles
    # -----------------------------------------------------------------------

    def _sync_toolbar_styles(self):
        self.freeze_btn.config(
            bg=ACCENT_BLUE if self.frozen else BG_CARD,
            text="▶ Unfreeze" if self.frozen else "❄ Freeze",
        )
        self.rec_btn.config(
            bg=KENDRION_RED if self.recording else BG_CARD,
            text="⏹ Stop REC" if self.recording else "⏺ Record",
        )
        self.mag_btn.config(bg=ACCENT_BLUE if self.magnifier_enabled.get() else BG_CARD)
        self.meas_btn.config(bg=ACCENT_GREEN if self.measure_mode.get() else BG_CARD)
        self.hdr_btn.config(bg=ACCENT_AMBER if self.hdr_var.get() else BG_CARD)
        self.awb_btn.config(bg=ACCENT_BLUE if self.awb_mode_var.get() != "Oprit" else BG_CARD)
        self.ae_btn.config(bg=ACCENT_GREEN if self.ae_var.get() else BG_CARD)
        self.af_btn.config(bg=ACCENT_GREEN if self.af_var.get() else BG_CARD)

    def toggle_freeze(self):
        self.frozen = not self.frozen
        if self.frozen and self.current_frame is not None:
            self.frozen_frame = self.current_frame.copy()
            self.status_label.config(text="Imagine ÎNGHEȚATĂ (Freeze). Poți măsura, aplica filtre sau face Snap.", fg="#58A6FF")
        else:
            self.frozen_frame = None
            self.status_label.config(text="Flux video live reluat.", fg=FG_SECONDARY)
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
            self.status_label.config(text="Mod Măsurare: Fă click pe 2 puncte pe imagine pentru a măsura distanța.", fg="#56D364")
        self._sync_toolbar_styles()

    def toggle_hdr(self):
        new_val = not self.hdr_var.get()
        self.hdr_var.set(new_val)
        if "backlight" in self.hw_specs:
            self.blc_var.set(new_val)
            self._on_blc_toggle()
        self._sync_toolbar_styles()
        self.status_label.config(text=f"HDR: {'ACTIVAT' if new_val else 'OPRIT'}", fg=FG_PRIMARY)

    def toggle_awb(self):
        if self.awb_mode_var.get() == "Oprit":
            self.awb_mode_var.set("Auto (Gray-World)")
        else:
            self.awb_mode_var.set("Oprit")
        self._sync_toolbar_styles()
        self.status_label.config(text=f"AWB: {self.awb_mode_var.get()}", fg=FG_PRIMARY)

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
        self.zoom_badge.config(text=f"{self.zoom_var.get():.1f}×")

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
            self.mask_crosshair_var,
            self.mask_grid_var,
            self.mask_circles_var,
            self.mask_thirds_var,
            self.mask_vignette_var,
            self.mask_roi_var,
            self.mask_scale_bar_var,
            self.mask_timestamp_var,
        ):
            v.set(False)
        self.show_logo_var.set(True)
        self._sync_toolbar_styles()

    # -----------------------------------------------------------------------
    # Measurements & Calibration
    # -----------------------------------------------------------------------

    def _cancel_active_measure(self):
        self.active_measure_p1 = None

    def clear_measurements(self):
        self.measurements.clear()
        self.active_measure_p1 = None
        self._update_measure_summary()

    def _update_measure_summary(self):
        if not self.measurements or self.processed_base is None:
            self.measure_info_lbl.config(text="Nicio măsurătoare activă.")
            return
        h, w = self.processed_base.shape[:2]
        px_mm = self._safe_px_per_mm() * self.zoom_var.get()
        unit = self.measure_unit_var.get()
        lines_txt = []
        for i, m in enumerate(self.measurements[-5:], start=max(1, len(self.measurements) - 4)):
            dist_px = math.hypot((m.p2[0] - m.p1[0]) * w, (m.p2[1] - m.p1[1]) * h)
            lines_txt.append(f"#{i}: {format_distance(dist_px, px_mm, unit)}  ({dist_px:.1f} px)")
        self.measure_info_lbl.config(text="\n".join(lines_txt))

    def calibrate_from_last_line(self):
        if not self.measurements or self.processed_base is None:
            messagebox.showinfo(
                "Calibrare",
                "Trasează mai întâi o linie de măsurare peste un obiect cu dimensiune cunoscută (ex: riglă/etalon).",
                parent=self.root,
            )
            return
        real_mm = simpledialog.askfloat(
            "Calibrare Măsurare",
            "Introduceți lungimea reală a ultimei linii trasate (în milimetri, mm):",
            minvalue=0.001,
            maxvalue=10000.0,
            parent=self.root,
        )
        if not real_mm:
            return
        h, w = self.processed_base.shape[:2]
        m = self.measurements[-1]
        dist_px = math.hypot((m.p2[0] - m.p1[0]) * w, (m.p2[1] - m.p1[1]) * h)
        if dist_px > 1.0:
            # Store base px/mm at zoom=1.0
            base_px_per_mm = (dist_px / real_mm) / max(1.0, self.zoom_var.get())
            self.px_per_mm_var.set(round(base_px_per_mm, 3))
            self.save_current_config()
            self._update_measure_summary()
            self.status_label.config(text=f"Calibrat: {base_px_per_mm:.2f} px/mm (la zoom 1.0×).", fg="#56D364")

    def _safe_px_per_mm(self) -> float:
        try:
            v = float(self.px_per_mm_var.get())
            return v if v > 0 else 100.0
        except Exception:
            return 100.0

    # -----------------------------------------------------------------------
    # Canvas Mouse Events (Measure, Magnifier, Zoom, Pan)
    # -----------------------------------------------------------------------

    def _on_canvas_resize(self, event):
        self.canvas_w = max(120, event.width)
        self.canvas_h = max(120, event.height)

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

        if self.zoom_var.get() > 1.01:
            self.pan_drag_start = (event.x, event.y, self.pan_x, self.pan_y)

    def _on_canvas_left_drag(self, event):
        if self.pan_drag_start is None or self.measure_mode.get():
            return
        sx, sy, px0, py0 = self.pan_drag_start
        _, _, dw, dh = self.display_rect
        if dw > 0 and dh > 0:
            dx = (event.x - sx) / dw
            dy = (event.y - sy) / dh
            self.pan_x = float(np.clip(px0 - dx, -0.5, 0.5))
            self.pan_y = float(np.clip(py0 - dy, -0.5, 0.5))

    def _on_canvas_left_up(self, _event):
        self.pan_drag_start = None

    def _on_canvas_wheel(self, event):
        step = 0.25 if event.delta > 0 else -0.25
        self.step_zoom(step)

    # -----------------------------------------------------------------------
    # Main Video Loop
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

    def _update_frame(self):
        if not self.running:
            return

        frame = None
        if self.frozen and self.frozen_frame is not None:
            frame = self.frozen_frame
        elif self.cap is not None and self.cap.isOpened():
            ret, raw = self.cap.read()
            if ret and raw is not None:
                self.current_frame = raw
                frame = raw

        if frame is not None:
            params = self._collect_params()
            base = process_base_frame(frame, params)
            self.processed_base = base

            display = apply_masks_and_overlays(
                base,
                params,
                self.measurements,
                active_p1=self.active_measure_p1 if self.measure_mode.get() else None,
                cursor_norm=self.cursor_norm if self.measure_mode.get() else None,
                logo_badge=self.logo_badge,
                include_logo=True,
            )
            self.rendered_frame = display

            # Write video frame if recording
            if self.recording and self.video_writer is not None:
                rec_frame = display if self.burn_overlays_var.get() else base
                if not self.burn_overlays_var.get() and self.burn_logo_var.get() and self.logo_badge is not None:
                    rec_frame = apply_masks_and_overlays(
                        base,
                        ProcessingParams(show_logo_overlay=True),
                        [],
                        logo_badge=self.logo_badge,
                        include_logo=True,
                    )
                self.video_writer.write(rec_frame)
                elapsed = int(time.time() - self.record_start_time)
                mm, ss = divmod(elapsed, 60)
                self.rec_btn.config(text=f"⏹ REC {mm:02d}:{ss:02d}")

            # Draw interactive magnifier only on live screen (not on saved file)
            screen_frame = display
            if self.magnifier_enabled.get() and self.cursor_norm is not None:
                screen_frame = draw_magnifier(
                    display,
                    self.cursor_norm,
                    mag_factor=self.magnifier_zoom.get(),
                    radius=self.magnifier_radius.get(),
                )

            # Fit inside fixed canvas viewport without EVER changing widget requested size
            fh, fw = screen_frame.shape[:2]
            scale = min(self.canvas_w / fw, self.canvas_h / fh)
            new_w = max(1, int(fw * scale))
            new_h = max(1, int(fh * scale))
            ox = (self.canvas_w - new_w) // 2
            oy = (self.canvas_h - new_h) // 2
            self.display_rect = (ox, oy, new_w, new_h)

            rgb = cv2.cvtColor(screen_frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(resized)
            self.photo_image = ImageTk.PhotoImage(image=img)

            if self.canvas_img_id is None:
                self.canvas_img_id = self.video_canvas.create_image(
                    self.canvas_w // 2, self.canvas_h // 2, image=self.photo_image, anchor=tk.CENTER
                )
            else:
                self.video_canvas.coords(self.canvas_img_id, self.canvas_w // 2, self.canvas_h // 2)
                self.video_canvas.itemconfig(self.canvas_img_id, image=self.photo_image)

        self.root.after(16, self._update_frame)

    # -----------------------------------------------------------------------
    # Snap, Record, Settings, Config
    # -----------------------------------------------------------------------

    def take_picture(self):
        if self.processed_base is None:
            self.status_label.config(text="Nicio imagine disponibilă de salvat.", fg="#FF6B6B")
            return

        params = self._collect_params()
        if self.burn_overlays_var.get():
            frame_to_save = apply_masks_and_overlays(
                self.processed_base,
                params,
                self.measurements,
                logo_badge=self.logo_badge,
                include_logo=self.burn_logo_var.get(),
            )
        elif self.burn_logo_var.get() and self.logo_badge is not None:
            frame_to_save = apply_masks_and_overlays(
                self.processed_base,
                ProcessingParams(show_logo_overlay=True),
                [],
                logo_badge=self.logo_badge,
                include_logo=True,
            )
        else:
            frame_to_save = self.processed_base

        os.makedirs(self.captures_dir, exist_ok=True)
        filename = f"kendrion_microscope_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.jpg"
        filepath = os.path.join(self.captures_dir, filename)
        cv2.imwrite(filepath, frame_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
        self.capture_count += 1
        self.status_label.config(text=f"Poză #{self.capture_count} salvată: {filename}", fg="#56D364")

    def toggle_recording(self):
        if self.recording:
            self.recording = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            self._sync_toolbar_styles()
            self.status_label.config(
                text=f"Înregistrare video salvată: {os.path.basename(self.record_path)}", fg="#56D364"
            )
            return

        if self.processed_base is None:
            self.status_label.config(text="Nu se poate înregistra fără semnal video.", fg="#FF6B6B")
            return

        os.makedirs(self.captures_dir, exist_ok=True)
        h, w = self.processed_base.shape[:2]
        filename = f"kendrion_video_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        self.record_path = os.path.join(self.captures_dir, filename)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(self.record_path, fourcc, 24.0, (w, h))
        if not writer.isOpened():
            self.status_label.config(text="Eroare la inițializarea înregistrării video.", fg="#FF6B6B")
            return

        self.video_writer = writer
        self.recording = True
        self.record_start_time = time.time()
        self._sync_toolbar_styles()
        self.status_label.config(text=f"Înregistrare video pornită: {filename}", fg=KENDRION_RED)

    def _format_dest_btn_text(self) -> str:
        norm = os.path.normpath(self.captures_dir)
        base = os.path.basename(norm) or norm
        if len(base) > 22:
            base = base[:19] + "..."
        return f"📂  Salvare: {base}"

    def set_captures_dir(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        self.captures_dir = folder
        self.save_current_config()
        if hasattr(self, "dest_btn"):
            self.dest_btn.config(text=self._format_dest_btn_text())
        if hasattr(self, "status_label"):
            self.status_label.config(text=f"Folder destinație schimbat: {folder}", fg="#58A6FF")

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

    def save_current_config(self):
        self.config["resolution"] = self.res_var.get()
        self.config["captures_dir"] = self.captures_dir
        self.config["burn_logo_on_capture"] = self.burn_logo_var.get()
        self.config["burn_overlays_on_capture"] = self.burn_overlays_var.get()
        self.config["px_per_mm"] = self._safe_px_per_mm()
        self.config["measure_unit"] = self.measure_unit_var.get()
        save_config(self.config)

    def on_close(self):
        self.running = False
        if self.recording and self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.save_current_config()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = MicroscopeViewer(root)
    if root.winfo_exists():
        root.mainloop()


if __name__ == "__main__":
    main()
