# Kendrion Microscope Viewer

Aplicație desktop Windows pentru vizualizare live, control hardware UVC și inspecție optică cu microscopul digital (**YW5801AFC** și alte microscoape UVC compatibile DirectShow), dezvoltată **exclusiv pentru uz intern în cadrul Kendrion**.

## Funcționalități

- **Detecție automată instantă a microscopului**: identifică automat microscopul conectat prin Windows DirectShow (prioritizând `YW5801AFC` și camerele USB fizice în fața webcam-urilor integrate sau a camerelor virtuale).
- **Layout stabil (fără redimensionare necontrolată)**: zona de preview folosește un viewport `Canvas` fix proporționat, iar panoul lateral de control rămâne mereu la lățime fixă și complet accesibil.
- **Meniu Setări (⚙)**:
  - Selectare manuală a camerei (cu nume reale DirectShow), reîmprospătare, auto-detecție microscop, rezoluție și driver DirectShow.
  - **Termeni și Condiții** (utilizare exclusiv internă Kendrion, cu acceptare la prima pornire).
  - **Credite & Despre** + scurtături tastatură.
- **Branding Kendrion**: siglă Kendrion în bara de titlu, iconiță `.ico` pentru aplicație/executabil și watermark configurabil pe colțul preview-ului.
- **Control Hardware Microscop (DirectShow UVC)**:
  - **Focus (0–1280)** + **Auto-Focus (AF)** + **1-Shot AF**
  - **Expunere (-13–0)** + **Auto-Expunere (AE)** + **Backlight Compensation (BLC)**
  - **Luminozitate, Contrast, Saturație, Claritate, Gamma, Nuanță (Hue), Gain** (cu intervale citite dinamic din driverul camerei)
- **Unelte & Procesare Video în Timp Real**:
  - **Snap (`Space`)** – captură foto JPG de calitate înaltă
  - **Record (`R`)** – înregistrare video MP4 cu cronometru live
  - **Freeze (`F`)** – înghețare cadru pentru inspecție și măsurare
  - **Magnifier / Lupă (`M`)** – lupă circulară interactivă la cursor (`1.5× – 6.0×`)
  - **Measure (`L`)** – măsurare distanțe pe imagine (`mm`, `µm`, `px`) cu calibrare pe etalon
  - **HDR (`H`)** – contrast local CLAHE + tonemap + BLC
  - **AWB (`W`)** – Auto White Balance (Gray-World), preseturi Warm/Cool și reglaj manual R/G/B
  - **Zoom In/Out (`+`/`-` sau rotița mouse-ului)** `1.0× – 8.0×` + **Pan** (click-drag)
  - **12 Filtre Video**: Normal, Alb-Negru, Negativ, Canny, Sobel, Relief (Emboss), Unsharp, Denoise, Binar, Termic (Jet, Inferno), Falsă Culoare (Viridis)
  - **Măști & Overlay-uri**: Reticul gradat, Grilă, Cercuri concentrice, Regula treimilor, Mască circulară microscop, Chenar ROI, Bară scară, Data & Ora, Siglă Kendrion

## Descărcare Executabil (Windows)

Descarcă ultima versiune `Kendrion-Microscope-Viewer.exe` direct din secțiunea **[Releases](https://github.com/sebiseba2022/microscope-preview/releases)**.

## Rulare din sursă & Build EXE

```powershell
pip install -r requirements.txt
python microscope_viewer.py
```

Build executabil standalone:

```powershell
pyinstaller --clean --noconfirm KendrionMicroscopeViewer.spec
```

Executabilul va fi generat în `dist\Kendrion-Microscope-Viewer.exe`.

---
*Atenție: Aplicație destinată exclusiv utilizării interne în cadrul organizației **Kendrion**.*
