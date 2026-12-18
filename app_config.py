"""
Application configuration, dual brand themes (Kendrion / Knorr-Bremse),
PyInstaller resource path helper, Terms & Conditions, and Credits.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict

APP_NAME = "Microscope Viewer"
APP_VERSION = "1.1.8"
AUTHOR_NAME = "Chitu Florian Sebastian"

TERMS_VERSION = "1.1"

BRANDS: Dict[str, Dict[str, Any]] = {
    "kendrion": {
        "key": "kendrion",
        "name": "Kendrion",
        "window_title": "Kendrion Microscope Viewer",
        "accent": "#D71920",
        "accent_hover": "#B5141A",
        "accent_bgr": (32, 25, 215),  # BGR for OpenCV
        "logo_file": os.path.join("assets", "kendrion_logo.jpg"),
        "icon_ico": os.path.join("assets", "kendrion_icon.ico"),
        "icon_png": os.path.join("assets", "kendrion_icon.png"),
    },
    "knorr_bremse": {
        "key": "knorr_bremse",
        "name": "Knorr-Bremse",
        "window_title": "Knorr-Bremse Microscope Viewer",
        "accent": "#0055A4",
        "accent_hover": "#003F7D",
        "accent_bgr": (164, 85, 0),  # BGR for OpenCV
        "logo_file": os.path.join("assets", "knorr_bremse_logo.png"),
        "icon_ico": os.path.join("assets", "knorr_bremse_icon.ico"),
        "icon_png": os.path.join("assets", "knorr_bremse_icon.png"),
    },
}

TERMS_AND_CONDITIONS_RO = f"""TERMENI ȘI CONDIȚII DE UTILIZARE – UZ INTERN KENDRION & KNORR-BREMSE

1. SCOP ȘI DREPT DE UTILIZARE
Această aplicație („Microscope Viewer”), dezvoltată de {AUTHOR_NAME}, este destinată EXCLUSIV utilizării interne în cadrul companiilor KENDRION și KNORR-BREMSE (departamentele de calitate, producție, inginerie și laborator).

2. RESTRICȚII DE DISTRIBUIRE ȘI UTILIZARE
• Este strict interzisă copierea, distribuirea, publicarea, revânzarea sau punerea la dispoziție a acestei aplicații către terți din afara organizațiilor Kendrion și Knorr-Bremse fără acordul autorului și al conducerii.
• Aplicația nu poate fi utilizată în scopuri comerciale externe sau pe echipamente neautorizate din afara locațiilor Kendrion / Knorr-Bremse.
• Capturile foto și video realizate cu această aplicație pot conține date tehnice confidențiale privind produse, componente sau procese și trebuie gestionate conform politicilor interne de confidențialitate și securitate a informațiilor.

3. RESPONSABILITATE ȘI CALIBRARE
• Funcțiile de măsurare optică (mm / µm) depind de calibrarea manuală efectuată de operator pentru distanța de lucru și factorul de mărire curent.
• Pentru măsurători critice de certificare sau raportare către clienți, operatorul are obligația de a verifica calibrarea utilizând un etalon certificat.

4. PROPRIETATE INTELECTUALĂ
Aplicația și codul sursă sunt realizate integral de {AUTHOR_NAME}. Mărcile și siglele „Kendrion” și „Knorr-Bremse” aparțin proprietarilor respectivi și sunt integrate exclusiv pentru uz intern.

5. ACCEPTARE
Prin apăsarea butonului „Accept și Continuă”, confirmați că sunteți angajat sau colaborator autorizat Kendrion / Knorr-Bremse și că vă angajați să respectați acești Termeni și Condiții de utilizare internă.
"""

CREDITS_TEXT_RO = f"""Microscope Viewer  v{APP_VERSION}

Autor & Dezvoltator (100%):
  {AUTHOR_NAME}

Scopul aplicației:
  Utilizare exclusiv internă în cadrul companiilor
  Kendrion și Knorr-Bremse pentru inspecție optică,
  control digital al microscopului și captură foto/video.

Compatibilitate Hardware:
  • Microscop digital UVC YW5801AFC (VID 0AC8 / PID 3420)
  • Orice microscop sau cameră UVC compatibilă Windows DirectShow

© {datetime.now().year} {AUTHOR_NAME}.
Destinat exclusiv uzului intern Kendrion & Knorr-Bremse.
"""

SHORTCUTS_TEXT_RO = """Scurtături Tastatură:

  Space   – Snap (captură foto instant)
  R       – Start / Stop înregistrare video (MP4)
  F       – Freeze / Unfreeze imagine live
  M       – Activează / Dezactivează Lupă (Magnifier)
  L       – Activează / Dezactivează mod Măsurare (Measure)
  H       – Activează / Dezactivează HDR
  W       – Activează / Dezactivează AWB (Auto White Balance)
  + / -   – Zoom In / Zoom Out (sau rotița mouse-ului pe imagine)
  Drag    – Pan (mutare imagine când Zoom > 1.0×)
  Click   – Focus automat pe punctul selectat (Click-to-Focus)
  Esc     – Anulează punctul curent de măsurare
"""


def resource_path(relative_path: str) -> str:
    """Resolve resource path both in dev mode and inside PyInstaller onefile bundle."""
    base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base, relative_path)


def get_app_data_dir() -> str:
    appdata = os.environ.get("APPDATA") or os.path.expanduser("~")
    path = os.path.join(appdata, "KendrionMicroscopeViewer")
    os.makedirs(path, exist_ok=True)
    return path


def get_default_captures_dir() -> str:
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    captures = os.path.join(base, "captures")
    try:
        os.makedirs(captures, exist_ok=True)
        return captures
    except OSError:
        fallback = os.path.join(get_app_data_dir(), "captures")
        os.makedirs(fallback, exist_ok=True)
        return fallback


def _config_file_path() -> str:
    return os.path.join(get_app_data_dir(), "config.json")


DEFAULT_CONFIG: Dict[str, Any] = {
    "terms_accepted": False,
    "terms_version": "",
    "terms_accepted_at": "",
    "brand": "kendrion",
    "preferred_camera_name": "",
    "resolution": "Max",
    "resolution_user_set": False,
    "captures_dir": "",
    "burn_logo_on_capture": True,
    "burn_overlays_on_capture": True,
    "px_per_mm": 100.0,
    "measure_unit": "mm",
    "qr_folder_generator": False,
}


def load_config() -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    path = _config_file_path()
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception:
            pass
    if not cfg.get("resolution_user_set", False):
        cfg["resolution"] = "Max"
    if cfg.get("brand") not in BRANDS:
        cfg["brand"] = "kendrion"
    if not cfg.get("captures_dir") or not os.path.isdir(cfg["captures_dir"]):
        cfg["captures_dir"] = get_default_captures_dir()
    return cfg


def save_config(cfg: Dict[str, Any]) -> None:
    path = _config_file_path()
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception:
        pass
