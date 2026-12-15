"""
DirectShow camera enumeration, smart microscope auto-detection, and hardware
UVC property range/value control (IAMVideoProcAmp + IAMCameraControl) for Windows.
Uses pure ctypes COM calls so it has zero external dependencies and bundles
cleanly with PyInstaller.
"""

from __future__ import annotations

import ctypes
from ctypes import POINTER, byref, c_int, c_long, c_uint, c_ulong, c_void_p, c_wchar_p
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2


# ---------------------------------------------------------------------------
# COM GUIDs & minimal ctypes interfaces for DirectShow
# ---------------------------------------------------------------------------

class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", c_ulong),
        ("Data2", ctypes.c_ushort),
        ("Data3", ctypes.c_ushort),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    def __init__(self, guid_str: str):
        super().__init__()
        import uuid
        u = uuid.UUID(guid_str)
        self.Data1 = u.time_low
        self.Data2 = u.time_mid
        self.Data3 = u.time_hi_version
        for i in range(8):
            self.Data4[i] = u.bytes[8 + i]


CLSID_SystemDeviceEnum = GUID("62BE5D10-60EB-11d0-BD3B-00A0C911CE86")
CLSID_VideoInputDeviceCategory = GUID("860BB310-5D01-11d0-BD3B-00A0C911CE86")
IID_ICreateDevEnum = GUID("29840822-5B84-11D0-BD3B-00A0C911CE86")
IID_IPropertyBag = GUID("55272A00-42CB-11CE-8135-00AA004BB851")
IID_IBaseFilter = GUID("56a86895-0ad4-11ce-b03a-0020af0ba770")
IID_IAMVideoProcAmp = GUID("C6E13360-30AC-11d0-A18C-00A0C9118956")
IID_IAMCameraControl = GUID("C6E13370-30AC-11d0-A18C-00A0C9118956")

CLSCTX_INPROC_SERVER = 1
COINIT_APARTMENTTHREADED = 2
VT_BSTR = 8

# IAMVideoProcAmp property IDs
VPA_PROPS = {
    "brightness": 0,
    "contrast": 1,
    "hue": 2,
    "saturation": 3,
    "sharpness": 4,
    "gamma": 5,
    "color_enable": 6,
    "white_balance": 7,
    "backlight": 8,
    "gain": 9,
}

# IAMCameraControl property IDs
CC_PROPS = {
    "pan": 0,
    "tilt": 1,
    "roll": 2,
    "zoom": 3,
    "exposure": 4,
    "iris": 5,
    "focus": 6,
}

# Flags: 1 = Auto, 2 = Manual, 3 = Both
FLAG_AUTO = 1
FLAG_MANUAL = 2


class VARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("val", ctypes.c_void_p),
        ("pad", ctypes.c_void_p),
    ]


def _vtable_func(ptr: c_void_p, index: int, restype, *argtypes):
    vtable = ctypes.cast(ptr, POINTER(POINTER(c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, c_void_p, *argtypes)
    return fn_type(vtable[index])


def _release(ptr: Optional[c_void_p]):
    if ptr and ptr.value:
        try:
            _vtable_func(ptr, 2, c_ulong)(ptr)
        except Exception:
            pass


def _query_interface(ptr: c_void_p, iid: GUID) -> Optional[c_void_p]:
    out = c_void_p()
    hr = _vtable_func(ptr, 0, c_long, POINTER(GUID), POINTER(c_void_p))(ptr, byref(iid), byref(out))
    if hr == 0 and out.value:
        return out
    return None


def _read_prop_bag_str(bag: c_void_p, name: str) -> str:
    oleaut32 = ctypes.windll.oleaut32
    var = VARIANT()
    hr = _vtable_func(bag, 3, c_long, c_wchar_p, POINTER(VARIANT), c_void_p)(
        bag, name, byref(var), None
    )
    if hr != 0:
        return ""
    try:
        if var.vt == VT_BSTR and var.val:
            return ctypes.wstring_at(var.val)
        return ""
    finally:
        oleaut32.VariantClear(byref(var))


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------

@dataclass
class PropertySpec:
    name: str
    min_val: int
    max_val: int
    step: int
    default: int
    caps_flags: int  # 1=Auto, 2=Manual, 3=Auto+Manual
    current: int
    current_flags: int  # 1=Auto, 2=Manual

    @property
    def supports_auto(self) -> bool:
        return bool(self.caps_flags & FLAG_AUTO)

    @property
    def supports_manual(self) -> bool:
        return bool(self.caps_flags & FLAG_MANUAL)

    @property
    def is_auto(self) -> bool:
        return bool(self.current_flags & FLAG_AUTO)


@dataclass
class CameraDevice:
    index: int
    name: str
    device_path: str = ""
    is_virtual: bool = False
    is_builtin: bool = False
    is_microscope: bool = False
    priority_score: int = 0

    @property
    def display_label(self) -> str:
        tag = ""
        if self.is_microscope:
            tag = " [Microscop]"
        elif self.is_virtual:
            tag = " [Virtuală]"
        elif self.is_builtin:
            tag = " [Webcam]"
        return f"[{self.index}] {self.name}{tag}"


# Known keywords for smart microscope auto-detection
MICROSCOPE_KEYWORDS = (
    "yw5801",
    "yw58",
    "microscope",
    "microscop",
    "amscope",
    "hayear",
    "andostar",
    "dino-lite",
    "dinolite",
    "jiusion",
    "celestron",
    "toup",
    "svbony",
    "eakins",
    "vid_0ac8&pid_3420",
    "vid_0ac8",
    "usb2.0 pc camera",
    "usb microscope",
    "digital microscope",
)

VIRTUAL_KEYWORDS = (
    "virtual",
    "obs ",
    "obs-",
    "amd privacy",
    "snap camera",
    "manycam",
    "iriun",
    "droidcam",
    "epoccam",
    "nvidia broadcast",
    "xsplit",
    "vcam",
    "swd#vcam",
)

BUILTIN_KEYWORDS = (
    "asus",
    "integrated",
    "built-in",
    "internal",
    "facetime",
    "ir camera",
    "hp truevision",
    "hp wide vision",
    "dell ",
    "lenovo",
    "realtek",
    "chicony",
    "hd webcam",
    "front camera",
)


def _classify_camera(index: int, name: str, device_path: str) -> CameraDevice:
    low_name = name.lower()
    low_path = device_path.lower()
    combined = f"{low_name} {low_path}"

    is_virtual = any(k in combined for k in VIRTUAL_KEYWORDS) or (not device_path.strip())
    is_microscope = any(k in combined for k in MICROSCOPE_KEYWORDS)
    is_builtin = any(k in low_name for k in BUILTIN_KEYWORDS) and not is_microscope

    score = 0
    if is_microscope:
        score += 1000
    if not is_virtual:
        score += 100
    if not is_builtin:
        score += 50
    if "usb#" in low_path:
        score += 20
    # Slight tie-breaker preferring lower index among equals
    score -= index

    return CameraDevice(
        index=index,
        name=name,
        device_path=device_path,
        is_virtual=is_virtual,
        is_builtin=is_builtin,
        is_microscope=is_microscope,
        priority_score=score,
    )


def list_cameras() -> List[CameraDevice]:
    """Enumerate all DirectShow video capture devices in OpenCV CAP_DSHOW index order."""
    ole32 = ctypes.windll.ole32
    co_hr = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
    co_init = co_hr in (0, 1)

    devices: List[CameraDevice] = []
    dev_enum = c_void_p()
    enum_moniker = c_void_p()

    try:
        hr = ole32.CoCreateInstance(
            byref(CLSID_SystemDeviceEnum),
            None,
            CLSCTX_INPROC_SERVER,
            byref(IID_ICreateDevEnum),
            byref(dev_enum),
        )
        if hr != 0 or not dev_enum.value:
            return _fallback_probe_cameras()

        # ICreateDevEnum::CreateClassEnumerator is vtable index 3
        hr = _vtable_func(
            dev_enum, 3, c_long, POINTER(GUID), POINTER(c_void_p), c_ulong
        )(dev_enum, byref(CLSID_VideoInputDeviceCategory), byref(enum_moniker), 0)

        if hr != 0 or not enum_moniker.value:
            return []

        idx = 0
        while True:
            moniker = c_void_p()
            fetched = c_ulong(0)
            # IEnumMoniker::Next is vtable index 3
            hr = _vtable_func(
                enum_moniker, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong)
            )(enum_moniker, 1, byref(moniker), byref(fetched))
            if hr != 0 or fetched.value == 0 or not moniker.value:
                break

            bag = c_void_p()
            try:
                # IMoniker::BindToStorage is vtable index 9
                hr_bag = _vtable_func(
                    moniker,
                    9,
                    c_long,
                    c_void_p,
                    c_void_p,
                    POINTER(GUID),
                    POINTER(c_void_p),
                )(moniker, None, None, byref(IID_IPropertyBag), byref(bag))
                name = f"Camera {idx}"
                dev_path = ""
                if hr_bag == 0 and bag.value:
                    fn = _read_prop_bag_str(bag, "FriendlyName")
                    if fn:
                        name = fn
                    dev_path = _read_prop_bag_str(bag, "DevicePath")
                devices.append(_classify_camera(idx, name, dev_path))
            finally:
                _release(bag)
                _release(moniker)
            idx += 1
    except Exception:
        if not devices:
            return _fallback_probe_cameras()
    finally:
        _release(enum_moniker)
        _release(dev_enum)
        if co_init:
            ole32.CoUninitialize()

    return devices


def _fallback_probe_cameras(max_idx: int = 5) -> List[CameraDevice]:
    found: List[CameraDevice] = []
    for i in range(max_idx):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            found.append(_classify_camera(i, f"Camera {i}", ""))
            cap.release()
    return found


def pick_best_microscope_camera(devices: Optional[List[CameraDevice]] = None) -> Optional[CameraDevice]:
    """
    Pick the active microscope camera automatically:
    1. Prefer known microscope devices (e.g., YW5801AFC).
    2. Prefer external USB physical cameras over built-in laptop webcams or virtual cameras.
    3. Verify the chosen device actually opens via DirectShow.
    """
    if devices is None:
        devices = list_cameras()
    if not devices:
        return None

    ranked = sorted(devices, key=lambda d: d.priority_score, reverse=True)
    for dev in ranked:
        if dev.is_virtual:
            continue
        cap = cv2.VideoCapture(dev.index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.release()
            return dev
        cap.release()

    # Last resort: try any device including virtual
    for dev in ranked:
        cap = cv2.VideoCapture(dev.index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.release()
            return dev
        cap.release()

    return ranked[0]


def get_camera_property_specs(camera_index: int) -> Dict[str, PropertySpec]:
    """
    Query IAMVideoProcAmp and IAMCameraControl directly for the given DirectShow
    device index so the UI gets exact hardware min/max/default/auto capabilities.
    """
    ole32 = ctypes.windll.ole32
    co_hr = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
    co_init = co_hr in (0, 1)

    specs: Dict[str, PropertySpec] = {}
    dev_enum = c_void_p()
    enum_moniker = c_void_p()

    try:
        hr = ole32.CoCreateInstance(
            byref(CLSID_SystemDeviceEnum),
            None,
            CLSCTX_INPROC_SERVER,
            byref(IID_ICreateDevEnum),
            byref(dev_enum),
        )
        if hr != 0 or not dev_enum.value:
            return specs

        hr = _vtable_func(
            dev_enum, 3, c_long, POINTER(GUID), POINTER(c_void_p), c_ulong
        )(dev_enum, byref(CLSID_VideoInputDeviceCategory), byref(enum_moniker), 0)
        if hr != 0 or not enum_moniker.value:
            return specs

        idx = 0
        target_moniker = None
        while True:
            moniker = c_void_p()
            fetched = c_ulong(0)
            hr = _vtable_func(
                enum_moniker, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong)
            )(enum_moniker, 1, byref(moniker), byref(fetched))
            if hr != 0 or fetched.value == 0 or not moniker.value:
                break
            if idx == camera_index:
                target_moniker = moniker
                break
            _release(moniker)
            idx += 1

        if target_moniker is None:
            return specs

        base_filter = c_void_p()
        try:
            # IMoniker::BindToObject is vtable index 8
            hr = _vtable_func(
                target_moniker,
                8,
                c_long,
                c_void_p,
                c_void_p,
                POINTER(GUID),
                POINTER(c_void_p),
            )(target_moniker, None, None, byref(IID_IBaseFilter), byref(base_filter))
            if hr != 0 or not base_filter.value:
                return specs

            vpa = _query_interface(base_filter, IID_IAMVideoProcAmp)
            if vpa:
                try:
                    for name, prop_id in VPA_PROPS.items():
                        mn, mx, st, df, fl = c_long(), c_long(), c_long(), c_long(), c_long()
                        # GetRange = index 3, Set = index 4, Get = index 5
                        if _vtable_func(
                            vpa, 3, c_long, c_long, POINTER(c_long), POINTER(c_long),
                            POINTER(c_long), POINTER(c_long), POINTER(c_long)
                        )(vpa, prop_id, byref(mn), byref(mx), byref(st), byref(df), byref(fl)) == 0:
                            cur, cfl = c_long(), c_long()
                            _vtable_func(
                                vpa, 5, c_long, c_long, POINTER(c_long), POINTER(c_long)
                            )(vpa, prop_id, byref(cur), byref(cfl))
                            specs[name] = PropertySpec(
                                name=name,
                                min_val=mn.value,
                                max_val=mx.value,
                                step=max(1, st.value),
                                default=df.value,
                                caps_flags=fl.value,
                                current=cur.value,
                                current_flags=cfl.value,
                            )
                finally:
                    _release(vpa)

            cc = _query_interface(base_filter, IID_IAMCameraControl)
            if cc:
                try:
                    for name, prop_id in CC_PROPS.items():
                        mn, mx, st, df, fl = c_long(), c_long(), c_long(), c_long(), c_long()
                        if _vtable_func(
                            cc, 3, c_long, c_long, POINTER(c_long), POINTER(c_long),
                            POINTER(c_long), POINTER(c_long), POINTER(c_long)
                        )(cc, prop_id, byref(mn), byref(mx), byref(st), byref(df), byref(fl)) == 0:
                            cur, cfl = c_long(), c_long()
                            _vtable_func(
                                cc, 5, c_long, c_long, POINTER(c_long), POINTER(c_long)
                            )(cc, prop_id, byref(cur), byref(cfl))
                            specs[name] = PropertySpec(
                                name=name,
                                min_val=mn.value,
                                max_val=mx.value,
                                step=max(1, st.value),
                                default=df.value,
                                caps_flags=fl.value,
                                current=cur.value,
                                current_flags=cfl.value,
                            )
                finally:
                    _release(cc)
        finally:
            _release(base_filter)
            _release(target_moniker)
    except Exception:
        pass
    finally:
        _release(enum_moniker)
        _release(dev_enum)
        if co_init:
            ole32.CoUninitialize()

    return specs


class DirectShowController:
    """
    Holds cached DirectShow IAMVideoProcAmp and IAMCameraControl COM pointers
    for the currently connected camera so slider changes apply in < 1 ms
    (exact same responsiveness as the native DirectShow Driver dialog).
    """

    def __init__(self):
        self.camera_index: int = -1
        self._base_filter: Optional[c_void_p] = None
        self._vpa: Optional[c_void_p] = None
        self._cc: Optional[c_void_p] = None
        self._vpa_set = None
        self._vpa_get = None
        self._cc_set = None
        self._cc_get = None
        self._last_sent: Dict[str, Tuple[int, bool]] = {}
        self._co_init: bool = False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def close(self):
        _release(self._vpa)
        _release(self._cc)
        _release(self._base_filter)
        self._vpa = None
        self._cc = None
        self._base_filter = None
        self._vpa_set = None
        self._vpa_get = None
        self._cc_set = None
        self._cc_get = None
        self._last_sent.clear()
        self.camera_index = -1
        if self._co_init:
            self._co_init = False
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass

    def attach(self, camera_index: int) -> Dict[str, PropertySpec]:
        """Bind once to the DirectShow filter for camera_index and return all property specs."""
        self.close()
        ole32 = ctypes.windll.ole32
        co_hr = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
        self._co_init = co_hr in (0, 1)

        specs: Dict[str, PropertySpec] = {}
        dev_enum = c_void_p()
        enum_moniker = c_void_p()
        target_moniker = None

        try:
            if ole32.CoCreateInstance(
                byref(CLSID_SystemDeviceEnum),
                None,
                CLSCTX_INPROC_SERVER,
                byref(IID_ICreateDevEnum),
                byref(dev_enum),
            ) != 0 or not dev_enum.value:
                return specs

            if _vtable_func(
                dev_enum, 3, c_long, POINTER(GUID), POINTER(c_void_p), c_ulong
            )(dev_enum, byref(CLSID_VideoInputDeviceCategory), byref(enum_moniker), 0) != 0:
                return specs

            idx = 0
            while True:
                moniker = c_void_p()
                fetched = c_ulong(0)
                hr = _vtable_func(
                    enum_moniker, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong)
                )(enum_moniker, 1, byref(moniker), byref(fetched))
                if hr != 0 or fetched.value == 0 or not moniker.value:
                    break
                if idx == camera_index:
                    target_moniker = moniker
                    break
                _release(moniker)
                idx += 1

            if target_moniker is None:
                return specs

            base_filter = c_void_p()
            hr = _vtable_func(
                target_moniker,
                8,
                c_long,
                c_void_p,
                c_void_p,
                POINTER(GUID),
                POINTER(c_void_p),
            )(target_moniker, None, None, byref(IID_IBaseFilter), byref(base_filter))
            if hr != 0 or not base_filter.value:
                return specs

            self._base_filter = base_filter
            self.camera_index = camera_index

            vpa = _query_interface(base_filter, IID_IAMVideoProcAmp)
            if vpa:
                self._vpa = vpa
                self._vpa_set = _vtable_func(vpa, 4, c_long, c_long, c_long, c_long)
                self._vpa_get = _vtable_func(vpa, 5, c_long, c_long, POINTER(c_long), POINTER(c_long))
                vpa_range = _vtable_func(
                    vpa, 3, c_long, c_long, POINTER(c_long), POINTER(c_long),
                    POINTER(c_long), POINTER(c_long), POINTER(c_long)
                )
                for name, prop_id in VPA_PROPS.items():
                    mn, mx, st, df, fl = c_long(), c_long(), c_long(), c_long(), c_long()
                    if vpa_range(vpa, prop_id, byref(mn), byref(mx), byref(st), byref(df), byref(fl)) == 0:
                        cur, cfl = c_long(), c_long()
                        self._vpa_get(vpa, prop_id, byref(cur), byref(cfl))
                        specs[name] = PropertySpec(
                            name=name,
                            min_val=mn.value,
                            max_val=mx.value,
                            step=max(1, st.value),
                            default=df.value,
                            caps_flags=fl.value,
                            current=cur.value,
                            current_flags=cfl.value,
                        )

            cc = _query_interface(base_filter, IID_IAMCameraControl)
            if cc:
                self._cc = cc
                self._cc_set = _vtable_func(cc, 4, c_long, c_long, c_long, c_long)
                self._cc_get = _vtable_func(cc, 5, c_long, c_long, POINTER(c_long), POINTER(c_long))
                cc_range = _vtable_func(
                    cc, 3, c_long, c_long, POINTER(c_long), POINTER(c_long),
                    POINTER(c_long), POINTER(c_long), POINTER(c_long)
                )
                for name, prop_id in CC_PROPS.items():
                    mn, mx, st, df, fl = c_long(), c_long(), c_long(), c_long(), c_long()
                    if cc_range(cc, prop_id, byref(mn), byref(mx), byref(st), byref(df), byref(fl)) == 0:
                        cur, cfl = c_long(), c_long()
                        self._cc_get(cc, prop_id, byref(cur), byref(cfl))
                        specs[name] = PropertySpec(
                            name=name,
                            min_val=mn.value,
                            max_val=mx.value,
                            step=max(1, st.value),
                            default=df.value,
                            caps_flags=fl.value,
                            current=cur.value,
                            current_flags=cfl.value,
                        )
        except Exception:
            pass
        finally:
            _release(target_moniker)
            _release(enum_moniker)
            _release(dev_enum)

        return specs

    def set_property(self, prop_name: str, value: int, auto: bool = False) -> bool:
        ival = int(value)
        key = (ival, bool(auto))
        if self._last_sent.get(prop_name) == key:
            return True
        flags = FLAG_AUTO if auto else FLAG_MANUAL
        try:
            if prop_name in VPA_PROPS and self._vpa and self._vpa_set:
                hr = self._vpa_set(self._vpa, VPA_PROPS[prop_name], ival, flags)
                if hr == 0:
                    self._last_sent[prop_name] = key
                    return True
            elif prop_name in CC_PROPS and self._cc and self._cc_set:
                hr = self._cc_set(self._cc, CC_PROPS[prop_name], ival, flags)
                if hr == 0:
                    self._last_sent[prop_name] = key
                    return True
        except Exception:
            pass
        return False

    def get_property(self, prop_name: str) -> Optional[Tuple[int, bool]]:
        cur, cfl = c_long(), c_long()
        try:
            if prop_name in VPA_PROPS and self._vpa and self._vpa_get:
                if self._vpa_get(self._vpa, VPA_PROPS[prop_name], byref(cur), byref(cfl)) == 0:
                    return cur.value, bool(cfl.value & FLAG_AUTO)
            elif prop_name in CC_PROPS and self._cc and self._cc_get:
                if self._cc_get(self._cc, CC_PROPS[prop_name], byref(cur), byref(cfl)) == 0:
                    return cur.value, bool(cfl.value & FLAG_AUTO)
        except Exception:
            pass
        return None


def set_directshow_property(camera_index: int, prop_name: str, value: int, auto: bool = False) -> bool:
    """
    Set a DirectShow IAMVideoProcAmp or IAMCameraControl property directly with
    explicit Auto/Manual flag. Useful when OpenCV's CAP_PROP_* doesn't reliably
    switch auto/manual flags (e.g. Focus AF or Exposure AE on UVC microscopes).
    """
    ole32 = ctypes.windll.ole32
    co_hr = ole32.CoInitializeEx(None, COINIT_APARTMENTTHREADED)
    co_init = co_hr in (0, 1)

    is_vpa = prop_name in VPA_PROPS
    is_cc = prop_name in CC_PROPS
    if not is_vpa and not is_cc:
        if co_init:
            ole32.CoUninitialize()
        return False

    dev_enum = c_void_p()
    enum_moniker = c_void_p()
    try:
        if ole32.CoCreateInstance(
            byref(CLSID_SystemDeviceEnum),
            None,
            CLSCTX_INPROC_SERVER,
            byref(IID_ICreateDevEnum),
            byref(dev_enum),
        ) != 0 or not dev_enum.value:
            return False

        if _vtable_func(
            dev_enum, 3, c_long, POINTER(GUID), POINTER(c_void_p), c_ulong
        )(dev_enum, byref(CLSID_VideoInputDeviceCategory), byref(enum_moniker), 0) != 0:
            return False

        idx = 0
        target_moniker = None
        while True:
            moniker = c_void_p()
            fetched = c_ulong(0)
            hr = _vtable_func(
                enum_moniker, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong)
            )(enum_moniker, 1, byref(moniker), byref(fetched))
            if hr != 0 or fetched.value == 0 or not moniker.value:
                break
            if idx == camera_index:
                target_moniker = moniker
                break
            _release(moniker)
            idx += 1

        if target_moniker is None:
            return False

        base_filter = c_void_p()
        try:
            if _vtable_func(
                target_moniker, 8, c_long, c_void_p, c_void_p, POINTER(GUID), POINTER(c_void_p)
            )(target_moniker, None, None, byref(IID_IBaseFilter), byref(base_filter)) != 0:
                return False

            flags = FLAG_AUTO if auto else FLAG_MANUAL
            if is_vpa:
                iface = _query_interface(base_filter, IID_IAMVideoProcAmp)
                prop_id = VPA_PROPS[prop_name]
            else:
                iface = _query_interface(base_filter, IID_IAMCameraControl)
                prop_id = CC_PROPS[prop_name]

            if not iface:
                return False
            try:
                hr = _vtable_func(iface, 4, c_long, c_long, c_long, c_long)(
                    iface, prop_id, int(value), flags
                )
                return hr == 0
            finally:
                _release(iface)
        finally:
            _release(base_filter)
            _release(target_moniker)
    except Exception:
        return False
    finally:
        _release(enum_moniker)
        _release(dev_enum)
        if co_init:
            ole32.CoUninitialize()
