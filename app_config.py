"""
Application configuration, PyInstaller resource path helper, Terms & Conditions,
and Credits for Kendrion Microscope Viewer.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict

APP_NAME = "Kendrion Microscope Viewer"
APP_VERSION = "1.0.0"
APP_SUBTITLE = "Sistem Intern de Inspecție Optică & Control Microscop"

KENDRION_RED = "#D71920"
KENDRION_RED_HOVER = "#B5141A"

TERMS_VERSION = "1.0"

TERMS_AND_CONDITIONS_RO = """TERMENI ȘI CONDIȚII DE UTILIZARE – UZ INTERN KENDRION

1. SCOP ȘI DREPT DE UTILIZARE
Aplicația „Kendrion Microscope Viewer” este destinată EXCLUSIV utilizării interne în cadrul companiei KENDRION (inclusiv departamentele de calitate, producție, inginerie și laborator).

2. RESTRICȚII DE DISTRIBUIRE ȘI UTILIZARE
• Este strict interzisă copierea, distribuirea, publicarea, revânzarea sau punerea la dispoziție a acestei aplicații către terți din afara organizației Kendrion fără acordul scris al conducerii Kendrion.
• Aplicația nu poate fi utilizată în scopuri personale, comerciale externe sau pe echipamente neautorizate din afara rețelei / locațiilor Kendrion.
• Capturile foto și video realizate cu această aplicație pot conține date tehnice confidențiale privind produse, componente sau procese Kendrion și trebuie gestionate conform politicilor interne de confidențialitate și securitate a informațiilor.

3. RESPONSABILITATE ȘI CALIBRARE
• Funcțiile de măsurare optică (mm / µm) depind de calibrarea manuală efectuată de operator pentru distanța de lucru și factorul de mărire curent.
• Pentru măsurători critice de certificare sau raportare către clienți, operatorul are obligația de a verifica calibrarea utilizând un etalon certificat.

4. PROPRIETATE INTELECTUALĂ
Marca „KENDRION”, sigla și materialele vizuale integrate aparțin Kendrion și sunt protejate conform legislației în vigoare.

5. ACCEPTARE
Prin apăsarea butonului „Accept și Continuă”, confirmați că sunteți angajat sau colaborator autorizat Kendrion și că vă angajați să respectați acești Termeni și Condiții de utilizare strict internă.
"""

CREDITS_TEXT_RO = f"""{APP_NAME}  v{APP_VERSION}
{APP_SUBTITLE}

Dezvoltat pentru uz intern:
  • KENDRION – Inspecție Optică & Calitate
  • Dezvoltare & Integrare: Sebastian (sebiseba2022)

Compatibilitate Hardware:
  • Microscop digital UVC YW5801AFC (VID 0AC8 / PID 3420)
  • Orice microscop sau cameră UVC compatibilă Windows DirectShow

Tehnologii & Biblioteci Open-Source:
  • Python 3 & Tkinter (interfață grafică)
  • OpenCV (captură video DirectShow, procesare imagine, HDR, filtre)
  • Pillow & NumPy (randare și manipulare imagini)
  • Windows DirectShow COM API (detecție automată & control UVC nativ)

Scurtături tastatură:
  • Space  – Snap (captură foto instant)
  • R      – Start / Stop înregistrare video (MP4)
  • F      – Freeze / Unfreeze imagine live
  • M      – Activează / Dezactivează Lupă (Magnifier)
  • L      – Activează / Dezactivează mod Măsurare
  • H      – Activează / Dezactivează HDR
  • W      – Activează / Dezactivează AWB (Auto White Balance)
  • + / -  – Zoom In / Zoom Out (sau rotița mouse-ului)
  • Esc    – Resetează modul de măsurare / anulare punct curent

© {datetime.now().year} Kendrion – Uz Intern Exclusiv. Toate drepturile rezervate.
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
    "preferred_camera_name": "",
    "resolution": "1920x1080",
    "captures_dir": "",
    "burn_logo_on_capture": True,
    "burn_overlays_on_capture": True,
    "px_per_mm": 100.0,
    "measure_unit": "mm",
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
