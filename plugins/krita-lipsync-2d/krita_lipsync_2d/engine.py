"""Zero-NumPy native C11 + Python stdlib inference engine for Krita 5.x (with NumPy fallback)."""

from __future__ import annotations

from array import array
import ast
import ctypes
from dataclasses import dataclass
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from typing import Any

SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400
HOP_LENGTH = 160
N_MELS = 80
F_MIN = 64.0
F_MAX = 7800.0
LOG_EPS = 1e-6
CAUSAL_LEFT_PAD = WIN_LENGTH - HOP_LENGTH  # 240
DEFAULT_MEL_MEAN = -6.0
DEFAULT_MEL_STD = 4.0
AGC_TARGET_RMS = 0.125
AGC_MIN_SPEECH_RMS = 0.005
AGC_MAX_GAIN = 10.0

RHUBARB_SHAPES: tuple[str, ...] = ("X", "A", "B", "C", "D", "E", "F", "G", "H")
ANIME_CANONICAL_RHUBARB: tuple[str, ...] = ("X", "D", "B", "F", "C", "E")
ANIME_VOWEL_TO_RHUBARB: dict[str, str] = {"N": "X", "a": "D", "i": "B", "u": "F", "e": "C", "o": "E"}
OPENNESS4_CANONICAL_RHUBARB: tuple[str, ...] = ("X", "B", "C", "D")
OPENNESS4_TO_RHUBARB: dict[str, str] = {"closed": "X", "small": "B", "mid": "C", "open": "D"}
OPENNESS3_CANONICAL_RHUBARB: tuple[str, ...] = ("X", "C", "D")
OPENNESS3_TO_RHUBARB: dict[str, str] = {"closed": "X", "half": "C", "open": "D"}
RHUBARB_TO_OPENNESS4_RHUBARB: dict[str, str] = {
    "X": "X", "A": "X", "B": "B", "F": "B", "G": "B", "H": "B", "C": "C", "E": "C", "D": "D",
}
RHUBARB_TO_OPENNESS3_RHUBARB: dict[str, str] = {
    "X": "X", "A": "X", "B": "C", "C": "C", "F": "C", "G": "C", "H": "C", "D": "D", "E": "D",
}
DEFAULT_SWITCH_PENALTY: float = 0.8
_RHUBARB_OPEN_VOWELS: tuple[int, ...] = (3, 4, 5, 6, 8)
VOCAL_GATE_ENTER: float = 0.18
VOCAL_GATE_EXIT: float = 0.75
VOCAL_GATE_SMOOTH_FRAMES: int = 5
VOCAL_GATE_HANGOVER_FRAMES: int = 5
VOCAL_GATE_MIN_ACTIVE_FRAMES: int = 7
VOCAL_GATE_MAX_BACKTRACK_FRAMES: int = 8
VOCAL_GATE_PRE_OPEN_FRAMES: int = 2
_GUID_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_GUID_IEEE_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


@dataclass(frozen=True)
class MouthCue:
    start: float
    end: float
    value: str


def _hz_to_mel_slaney(hz: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    if hz < min_log_hz:
        return hz / f_sp
    return (min_log_hz / f_sp) + math.log(hz / min_log_hz) / (math.log(6.4) / 27.0)


def _mel_to_hz_slaney(mels: float) -> float:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    if mels < min_log_mel:
        return mels * f_sp
    return min_log_hz * math.exp((math.log(6.4) / 27.0) * (mels - min_log_mel))


def _build_sparse_mel_fb() -> tuple[list[list[tuple[int, float]]], list[float]]:
    """Precompute Slaney Mel filterbank as sparse (fft_bin, weight) rows + band center Hz."""
    n_freqs = N_FFT // 2 + 1
    fft_freqs = [i * (SAMPLE_RATE / 2.0) / (n_freqs - 1) for i in range(n_freqs)]
    mel_min = _hz_to_mel_slaney(F_MIN)
    mel_max = _hz_to_mel_slaney(F_MAX)
    mel_pts = [mel_min + (mel_max - mel_min) * i / (N_MELS + 1) for i in range(N_MELS + 2)]
    hz_pts = [_mel_to_hz_slaney(m) for m in mel_pts]

    sparse_rows: list[list[tuple[int, float]]] = []
    centers: list[float] = []
    for i in range(N_MELS):
        f_lo, f_mid, f_hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        centers.append(f_mid)
        enorm = 2.0 / (f_hi - f_lo)
        d0 = f_mid - f_lo
        d1 = f_hi - f_mid
        row: list[tuple[int, float]] = []
        for k, f in enumerate(fft_freqs):
            if f <= f_lo or f >= f_hi:
                continue
            w = min((f - f_lo) / d0, (f_hi - f) / d1) * enorm
            if w > 0.0:
                row.append((k, float(w)))
        sparse_rows.append(row)
    return sparse_rows, centers


def _build_hann_window_f32() -> array:
    return array("f", (0.5 - 0.5 * math.cos(2.0 * math.pi * n / WIN_LENGTH) for n in range(WIN_LENGTH)))


_SPARSE_MEL_FB, _MEL_CENTERS = _build_sparse_mel_fb()
_HANN_WIN = _build_hann_window_f32()


def _parse_npy_bytes(blob: bytes) -> tuple[str, tuple[int, ...], bytes]:
    """Parse a NumPy .npy payload using Python stdlib only (zero numpy dependency)."""
    if len(blob) < 10 or blob[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major, _minor = blob[6], blob[7]
    if major == 1:
        hlen = struct.unpack_from("<H", blob, 8)[0]
        body_off = 10 + hlen
        hdr_text = blob[10:body_off].decode("latin1")
    elif major in (2, 3):
        hlen = struct.unpack_from("<I", blob, 8)[0]
        body_off = 12 + hlen
        hdr_text = blob[12:body_off].decode("utf-8" if major == 3 else "latin1")
    else:
        raise ValueError(f"Unsupported .npy version {major}")
    meta = ast.literal_eval(hdr_text.strip())
    return str(meta["descr"]), tuple(int(d) for d in meta["shape"]), blob[body_off:]


def _native_lib_candidates() -> list[Path]:
    here = Path(__file__).resolve().parent
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        names = ["liblipsync2d.dylib"]
    elif sys_name == "windows":
        names = [f"lipsync2d_{machine}.dll", "lipsync2d.dll"]
    else:
        names = [f"liblipsync2d_{machine}.so", "liblipsync2d.so"]
    cands: list[Path] = []
    env_lib = os.environ.get("LIPSYNC_2D_NATIVE_LIB")
    if env_lib:
        cands.append(Path(env_lib))
    for folder in (here / "native", here):
        for name in names:
            cands.append(folder / name)
    return cands


def resolve_weights_path(explicit: str | Path | None = None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return p
    env_p = os.environ.get("LIPSYNC_2D_NPZ")
    if env_p and Path(env_p).exists():
        return Path(env_p)
    here = Path(__file__).resolve().parent
    for fname in ("lipsync_student_q4.npz", "lipsync_student_q8.npz", "lipsync_student_fp16.npz"):
        for cand in (here / "weights" / fname, here / fname):
            if cand.exists():
                return cand
    raise FileNotFoundError(
        "Bundled weights ('weights/lipsync_student_*.npz') not found. "
        "Install the official Krita plugin ZIP or set LIPSYNC_2D_NPZ."
    )


def _load_native_lib() -> ctypes.CDLL | None:
    c_f_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_i_p = ctypes.POINTER(ctypes.c_int)
    for cand in _native_lib_candidates():
        if not cand.exists():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            lib.ls2d_fp16_to_f32.argtypes = [c_u16_p, c_f_p, ctypes.c_int]
            lib.ls2d_fp16_to_f32.restype = None
            if hasattr(lib, "ls2d_q4_g64_to_f32"):
                lib.ls2d_q4_g64_to_f32.argtypes = [ctypes.POINTER(ctypes.c_uint8), c_u16_p, c_f_p, ctypes.c_int]
                lib.ls2d_q4_g64_to_f32.restype = None
            if hasattr(lib, "ls2d_q8_g64_to_f32"):
                lib.ls2d_q8_g64_to_f32.argtypes = [ctypes.POINTER(ctypes.c_int8), c_u16_p, c_f_p, ctypes.c_int]
                lib.ls2d_q8_g64_to_f32.restype = None
            lib.ls2d_model_create.argtypes = [ctypes.c_int, ctypes.c_int, c_i_p]
            lib.ls2d_model_create.restype = ctypes.c_void_p
            lib.ls2d_model_destroy.argtypes = [ctypes.c_void_p]
            lib.ls2d_model_destroy.restype = None
            lib.ls2d_model_set_stem_and_heads.argtypes = [ctypes.c_void_p] + [c_f_p] * 12
            lib.ls2d_model_set_stem_and_heads.restype = ctypes.c_int
            lib.ls2d_model_set_block.argtypes = [ctypes.c_void_p, ctypes.c_int] + [c_f_p] * 9
            lib.ls2d_model_set_block.restype = ctypes.c_int
            lib.ls2d_model_forward.argtypes = [ctypes.c_void_p, c_f_p, ctypes.c_int, c_f_p, c_f_p, c_f_p]
            lib.ls2d_model_forward.restype = ctypes.c_int
            if hasattr(lib, "ls2d_vgate_create"):
                lib.ls2d_vgate_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_i_p]
                lib.ls2d_vgate_create.restype = ctypes.c_void_p
                lib.ls2d_vgate_destroy.argtypes = [ctypes.c_void_p]
                lib.ls2d_vgate_destroy.restype = None
                lib.ls2d_vgate_set_stem_and_head.argtypes = [ctypes.c_void_p] + [c_f_p] * 8
                lib.ls2d_vgate_set_stem_and_head.restype = ctypes.c_int
                lib.ls2d_vgate_set_block.argtypes = [ctypes.c_void_p, ctypes.c_int] + [c_f_p] * 9
                lib.ls2d_vgate_set_block.restype = ctypes.c_int
                lib.ls2d_vgate_forward.argtypes = [ctypes.c_void_p, c_f_p, ctypes.c_int, c_f_p]
                lib.ls2d_vgate_forward.restype = ctypes.c_int
            lib.ls2d_stft_power_512.argtypes = [c_f_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f_p, c_f_p]
            lib.ls2d_stft_power_512.restype = ctypes.c_int
            lib.ls2d_resample_kaiser.argtypes = [c_f_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_f_p, ctypes.c_int]
            lib.ls2d_resample_kaiser.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    return None


def _arr_ptr_f(buf: array) -> ctypes.POINTER(ctypes.c_float):
    addr, _ = buf.buffer_info()
    return ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))


class NativeLipSyncEngine:
    """Zero-NumPy CausalConvNeXt inference engine backed by liblipsync2d C11 library."""

    def __init__(self, lib: ctypes.CDLL, weights_path: Path) -> None:
        self._lib = lib
        self._handle: int | None = None
        self._vg_handle: int | None = None

        raw_arrays: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        with zipfile.ZipFile(weights_path, "r") as zf:
            for name in zf.namelist():
                if name.endswith(".npy"):
                    key = name[:-4]
                    raw_arrays[key] = _parse_npy_bytes(zf.read(name))

        def _as_i32(key: str) -> list[int]:
            descr, _shape, payload = raw_arrays[key]
            if descr in ("<i4", "i4"):
                if len(payload) % 4 != 0:
                    raise ValueError(f"Truncated int32 metadata {key!r}")
                cnt = len(payload) // 4
                return list(struct.unpack_from(f"<{cnt}i", payload, 0))
            if descr in ("<i8", "i8"):
                if len(payload) % 8 != 0:
                    raise ValueError(f"Truncated int64 metadata {key!r}")
                cnt = len(payload) // 8
                return list(struct.unpack_from(f"<{cnt}q", payload, 0))
            raise ValueError(f"Unsupported integer metadata dtype {descr!r} for {key}")

        def _as_f32_buf(key: str, expected_shape: tuple[int, ...]) -> array:
            expected_count = 1
            for dim in expected_shape:
                expected_count *= dim
            if key not in raw_arrays:
                if f"{key}__q4" in raw_arrays and f"{key}__sc" in raw_arrays and hasattr(self._lib, "ls2d_q4_g64_to_f32"):
                    _dq, _sq, q_pay = raw_arrays[f"{key}__q4"]
                    _ds, _ss, sc_pay = raw_arrays[f"{key}__sc"]
                    src_q = (ctypes.c_uint8 * len(q_pay)).from_buffer_copy(q_pay)
                    src_sc = (ctypes.c_uint16 * (len(sc_pay) // 2)).from_buffer_copy(sc_pay)
                    dst = array("f", [0.0]) * expected_count
                    self._lib.ls2d_q4_g64_to_f32(src_q, src_sc, _arr_ptr_f(dst), expected_count)
                    return dst
                if f"{key}__q8" in raw_arrays and f"{key}__sc" in raw_arrays and hasattr(self._lib, "ls2d_q8_g64_to_f32"):
                    _dq, _sq, q_pay = raw_arrays[f"{key}__q8"]
                    _ds, _ss, sc_pay = raw_arrays[f"{key}__sc"]
                    src_q = (ctypes.c_int8 * len(q_pay)).from_buffer_copy(q_pay)
                    src_sc = (ctypes.c_uint16 * (len(sc_pay) // 2)).from_buffer_copy(sc_pay)
                    dst = array("f", [0.0]) * expected_count
                    self._lib.ls2d_q8_g64_to_f32(src_q, src_sc, _arr_ptr_f(dst), expected_count)
                    return dst
                raise ValueError(f"Missing required weight tensor {key!r} in {weights_path}")
            descr, shape, payload = raw_arrays[key]
            if shape != expected_shape:
                raise ValueError(f"Weight {key!r} shape mismatch: expected {expected_shape}, got {shape}")
            if descr in ("<f4", "f4"):
                if len(payload) != expected_count * 4:
                    raise ValueError(f"Truncated float32 tensor {key!r}")
                out = array("f")
                out.frombytes(payload)
                return out
            if descr in ("<f2", "f2"):
                if len(payload) != expected_count * 2:
                    raise ValueError(f"Truncated float16 tensor {key!r}")
                src = (ctypes.c_uint16 * expected_count).from_buffer_copy(payload)
                dst = array("f", [0.0]) * expected_count
                self._lib.ls2d_fp16_to_f32(src, _arr_ptr_f(dst), expected_count)
                return dst
            raise ValueError(f"Unsupported weight dtype {descr!r} for {key}")

        dilations = _as_i32("dilations") if "dilations" in raw_arrays else [1, 2, 4, 8, 16, 1, 2, 4, 8, 16]
        if not dilations or len(dilations) > 10 or any(d <= 0 for d in dilations):
            raise ValueError(f"Unsupported dilations metadata in {weights_path}: {dilations}")
        if "lookahead_frames" in raw_arrays:
            la_vals = _as_i32("lookahead_frames")
            if len(la_vals) != 1:
                raise ValueError(f"Invalid lookahead_frames length in {weights_path}")
            lookahead = la_vals[0]
        else:
            lookahead = 2
        if lookahead < 0 or lookahead > 32:
            raise ValueError(f"Invalid lookahead_frames={lookahead} in {weights_path}")
        c_dils = (ctypes.c_int * len(dilations))(*dilations)
        handle = self._lib.ls2d_model_create(len(dilations), int(lookahead), c_dils)
        if not handle:
            raise RuntimeError("Failed to allocate native LipSync 2D model")
        self._handle = int(handle)

        stem_specs = (
            ("stem_w", (160, 288)),
            ("stem_b", (288,)),
            ("stem_ln_w", (288,)),
            ("stem_ln_b", (288,)),
            ("out_ln_w", (288,)),
            ("out_ln_b", (288,)),
            ("v15_w", (288, 15)),
            ("v15_b", (15,)),
            ("r9_w", (288, 9)),
            ("r9_b", (9,)),
            ("mc_w", (288, 3)),
            ("mc_b", (3,)),
        )
        try:
            stem_bufs = [_as_f32_buf(k, shp) for k, shp in stem_specs]
            rc = self._lib.ls2d_model_set_stem_and_heads(self._handle, *(_arr_ptr_f(b) for b in stem_bufs))
            if rc != 0:
                raise RuntimeError("Failed to initialize stem and head weights")

            for i in range(len(dilations)):
                b_specs = (
                    (f"b{i}_dw_w", (5, 288)),
                    (f"b{i}_dw_b", (288,)),
                    (f"b{i}_ln_w", (288,)),
                    (f"b{i}_ln_b", (288,)),
                    (f"b{i}_pw1_w", (288, 576)),
                    (f"b{i}_pw1_b", (576,)),
                    (f"b{i}_pw2_w", (576, 288)),
                    (f"b{i}_pw2_b", (288,)),
                    (f"b{i}_gamma", (288,)),
                )
                b_bufs = [_as_f32_buf(k, shp) for k, shp in b_specs]
                if self._lib.ls2d_model_set_block(self._handle, i, *(_arr_ptr_f(b) for b in b_bufs)) != 0:
                    raise RuntimeError(f"Failed to initialize block {i}")

            if "vg_dilations" in raw_arrays and hasattr(self._lib, "ls2d_vgate_create"):
                vg_dils = _as_i32("vg_dilations")
                vg_la = _as_i32("vg_lookahead")[0] if "vg_lookahead" in raw_arrays else 2
                vg_c = int(raw_arrays["vg_stem_b"][1][0])
                vg_h = int(raw_arrays["vg_b0_pw1_b"][1][0])
                c_vg_dils = (ctypes.c_int * len(vg_dils))(*vg_dils)
                vg_hnd = self._lib.ls2d_vgate_create(len(vg_dils), vg_c, vg_h, int(vg_la), c_vg_dils)
                if not vg_hnd:
                    raise RuntimeError("Failed to allocate native VocalGate")
                self._vg_handle = int(vg_hnd)
                vg_stem_specs = (
                    ("vg_stem_w", (160, vg_c)),
                    ("vg_stem_b", (vg_c,)),
                    ("vg_stem_ln_w", (vg_c,)),
                    ("vg_stem_ln_b", (vg_c,)),
                    ("vg_out_ln_w", (vg_c,)),
                    ("vg_out_ln_b", (vg_c,)),
                    ("vg_head_w", (vg_c, 1)),
                    ("vg_head_b", (1,)),
                )
                vg_stem_bufs = [_as_f32_buf(k, shp) for k, shp in vg_stem_specs]
                if self._lib.ls2d_vgate_set_stem_and_head(self._vg_handle, *(_arr_ptr_f(b) for b in vg_stem_bufs)) != 0:
                    raise RuntimeError("Failed to initialize VocalGate stem/head")
                for i in range(len(vg_dils)):
                    vg_b_specs = (
                        (f"vg_b{i}_dw_w", (5, vg_c)),
                        (f"vg_b{i}_dw_b", (vg_c,)),
                        (f"vg_b{i}_ln_w", (vg_c,)),
                        (f"vg_b{i}_ln_b", (vg_c,)),
                        (f"vg_b{i}_pw1_w", (vg_c, vg_h)),
                        (f"vg_b{i}_pw1_b", (vg_h,)),
                        (f"vg_b{i}_pw2_w", (vg_h, vg_c)),
                        (f"vg_b{i}_pw2_b", (vg_c,)),
                        (f"vg_b{i}_gamma", (vg_c,)),
                    )
                    vg_b_bufs = [_as_f32_buf(k, shp) for k, shp in vg_b_specs]
                    if self._lib.ls2d_vgate_set_block(self._vg_handle, i, *(_arr_ptr_f(b) for b in vg_b_bufs)) != 0:
                        raise RuntimeError(f"Failed to initialize VocalGate block {i}")
        except Exception:
            self.close()
            raise

    @property
    def has_vocal_gate(self) -> bool:
        return self._vg_handle is not None

    def close(self) -> None:
        if self._vg_handle:
            self._lib.ls2d_vgate_destroy(self._vg_handle)
            self._vg_handle = None
        if self._handle:
            self._lib.ls2d_model_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def resample_16k(self, wav: array, orig_sr: int) -> array:
        if orig_sr == SAMPLE_RATE or len(wav) == 0:
            return wav
        out_cap = max(1, int(round(len(wav) * (float(SAMPLE_RATE) / float(orig_sr)))) + 4)
        dst = array("f", [0.0]) * out_cap
        n_out = self._lib.ls2d_resample_kaiser(_arr_ptr_f(wav), len(wav), int(orig_sr), SAMPLE_RATE, _arr_ptr_f(dst), out_cap)
        del dst[n_out:]
        return dst

    def stft_power(self, wav: array) -> tuple[array, int]:
        total = len(wav) + CAUSAL_LEFT_PAD
        if total < WIN_LENGTH:
            return array("f"), 0
        n_frames = 1 + (total - WIN_LENGTH) // HOP_LENGTH
        power = array("f", [0.0]) * (n_frames * 257)
        got = self._lib.ls2d_stft_power_512(
            _arr_ptr_f(wav), len(wav), CAUSAL_LEFT_PAD, WIN_LENGTH, HOP_LENGTH, _arr_ptr_f(_HANN_WIN), _arr_ptr_f(power)
        )
        return power, int(got)

    def forward(self, mel_flat: array, t_10ms: int) -> tuple[array, array, array, int]:
        if t_10ms < 2:
            return array("f"), array("f"), array("f"), 0
        max_out = max(1, (t_10ms + 4) // 2)
        v15 = array("f", [0.0]) * (max_out * 15)
        r9 = array("f", [0.0]) * (max_out * 9)
        mc = array("f", [0.0]) * (max_out * 3)
        n_out = self._lib.ls2d_model_forward(
            self._handle, _arr_ptr_f(mel_flat), int(t_10ms), _arr_ptr_f(v15), _arr_ptr_f(r9), _arr_ptr_f(mc)
        )
        if n_out < 0:
            raise RuntimeError("Native inference forward pass failed")
        del v15[n_out * 15 :]
        del r9[n_out * 9 :]
        del mc[n_out * 3 :]
        return v15, r9, mc, int(n_out)

    def forward_vgate(self, raw_mel_flat: array, t_10ms: int) -> tuple[array, int]:
        if not self._vg_handle or t_10ms < 2:
            return array("f"), 0
        max_out = max(1, (t_10ms + 4) // 2)
        probs = array("f", [0.0]) * max_out
        n_out = self._lib.ls2d_vgate_forward(
            self._vg_handle, _arr_ptr_f(raw_mel_flat), int(t_10ms), _arr_ptr_f(probs)
        )
        if n_out < 0:
            raise RuntimeError("Native VocalGate forward pass failed")
        del probs[n_out:]
        return probs, int(n_out)


def _find_ffmpeg() -> str | None:
    """Locate Krita's bundled ffmpeg (macOS/Windows) or system ffmpeg for MP3/OGG/FLAC."""
    exe_dir = Path(sys.executable).resolve().parent
    is_win = platform.system().lower() == "windows"
    bin_name = "ffmpeg.exe" if is_win else "ffmpeg"
    cands = [
        exe_dir / bin_name,
        exe_dir.parent / "bin" / bin_name,
        Path("/Applications/Krita.app/Contents/MacOS/ffmpeg"),
    ]
    for cand in cands:
        if cand.exists() and (is_win or os.access(cand, os.X_OK)):
            return str(cand)
    return shutil.which("ffmpeg")


def load_wav_mono_f32(path: str | Path) -> tuple[array, int]:
    """Pure-Python stdlib RIFF WAV loader (PCM 8/16/24/32-bit, IEEE float32/64, EXTENSIBLE)."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a standard RIFF WAV file: {path}")

    pos = 12
    fmt_tag: int | None = None
    channels = 1
    sample_rate = SAMPLE_RATE
    bits = 16
    data_bytes: bytes | None = None

    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csize = struct.unpack_from("<I", raw, pos + 4)[0]
        b0 = pos + 8
        b1 = min(len(raw), b0 + csize)
        if cid == b"fmt ":
            if b1 - b0 < 16:
                raise ValueError(f"Truncated WAV fmt chunk: {path}")
            fmt_tag, channels, sample_rate, _br, _ba, bits = struct.unpack_from("<HHIIHH", raw, b0)
            if fmt_tag == 0xFFFE:
                if b1 - b0 < 40:
                    raise ValueError(f"Truncated WAVE_FORMAT_EXTENSIBLE chunk: {path}")
                sub = raw[b0 + 24 : b0 + 40]
                if sub == _GUID_PCM:
                    fmt_tag = 1
                elif sub == _GUID_IEEE_FLOAT:
                    fmt_tag = 3
                else:
                    raise ValueError(f"Unsupported WAVE_FORMAT_EXTENSIBLE subformat: {path}")
        elif cid == b"data":
            data_bytes = raw[b0:b1]
            if fmt_tag is not None:
                break
        pos = b0 + csize + (csize & 1)

    if fmt_tag is None or data_bytes is None:
        raise ValueError(f"Missing fmt or data chunk in WAV: {path}")
    if channels < 1 or sample_rate < 1:
        raise ValueError(f"Invalid WAV header (channels={channels}, sample_rate={sample_rate}): {path}")
    bps = bits // 8
    frame_bytes = bps * channels
    if bps < 1 or frame_bytes < 1:
        raise ValueError(f"Unsupported WAV bits_per_sample={bits}: {path}")
    n_frames = len(data_bytes) // frame_bytes
    if n_frames == 0:
        return array("f"), int(sample_rate)
    trimmed = memoryview(data_bytes)[: n_frames * frame_bytes]

    samples: list[float]
    if fmt_tag == 1 and bits == 8:
        samples = [(b - 128.0) / 128.0 for b in trimmed]
    elif fmt_tag == 1 and bits == 16:
        arr16 = array("h")
        arr16.frombytes(trimmed)
        if sys.byteorder != "little":
            arr16.byteswap()
        samples = [v / 32768.0 for v in arr16]
    elif fmt_tag == 1 and bits == 24:
        mv = trimmed
        samples = []
        for i in range(0, len(mv), 3):
            v = mv[i] | (mv[i + 1] << 8) | (mv[i + 2] << 16)
            if v & 0x800000:
                v -= 0x1000000
            samples.append(v / 8388608.0)
    elif fmt_tag == 1 and bits == 32:
        arr32 = array("i")
        arr32.frombytes(trimmed)
        if sys.byteorder != "little":
            arr32.byteswap()
        samples = [v / 2147483648.0 for v in arr32]
    elif fmt_tag == 3 and bits == 32:
        arrf = array("f")
        arrf.frombytes(trimmed)
        if sys.byteorder != "little":
            arrf.byteswap()
        samples = list(arrf)
    elif fmt_tag == 3 and bits == 64:
        arrd = array("d")
        arrd.frombytes(trimmed)
        if sys.byteorder != "little":
            arrd.byteswap()
        samples = list(arrd)
    else:
        raise ValueError(f"Unsupported WAV encoding tag={fmt_tag}, bits={bits}")

    if channels > 1:
        inv_c = 1.0 / float(channels)
        mono = array("f", (sum(samples[i : i + channels]) * inv_c for i in range(0, len(samples), channels)))
    else:
        mono = array("f", samples)
    return mono, int(sample_rate)


def load_audio_mono_f32(path: str | Path) -> tuple[array, int]:
    """Load WAV directly in pure Python; decode MP3/OGG/FLAC/M4A via Krita's bundled ffmpeg."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")
    if p.suffix.lower() == ".wav":
        return load_wav_mono_f32(p)

    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        raise ValueError(f"Non-WAV audio ({p.suffix}) requires ffmpeg; convert to WAV or configure FFmpeg in Krita.")
    tmp_wav = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        run_kwargs: dict[str, Any] = {"check": True}
        if platform.system().lower() == "windows":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(p), "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", tmp_wav],
            **run_kwargs,
        )
        return load_wav_mono_f32(tmp_wav)
    finally:
        if tmp_wav and os.path.exists(tmp_wav):
            os.unlink(tmp_wav)


def _linear_quantile(vals: list[float], q: float) -> float:
    n = len(vals)
    if n == 0:
        return 0.0
    s = sorted(vals)
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def _smooth_11_edge(arr: list[float]) -> list[float]:
    n = len(arr)
    if n == 0:
        return []
    out = [0.0] * n
    for t in range(n):
        acc = 0.0
        for d in range(-5, 6):
            idx = 0 if t + d < 0 else (n - 1 if t + d >= n else t + d)
            acc += arr[idx]
        out[t] = acc / 11.0
    return out


def _normalize_rms(wav: array) -> array:
    n = len(wav)
    if n == 0:
        return wav
    clean = [0.0 if not math.isfinite(x) else x for x in wav]
    rms = math.sqrt(sum(x * x for x in clean) / float(n))
    if rms <= AGC_MIN_SPEECH_RMS:
        return array("f", clean)
    gain = min(AGC_MAX_GAIN, AGC_TARGET_RMS / rms)
    if abs(gain - 1.0) < 1e-3:
        return array("f", clean)
    return array("f", (max(-1.0, min(1.0, x * gain)) for x in clean))


def _compute_vocal_gate_closed_stdlib(
    vocal_probs: array | list[float],
    n_frames: int,
    *,
    enter: float = VOCAL_GATE_ENTER,
    exit_prob: float = VOCAL_GATE_EXIT,
    smooth_frames: int = VOCAL_GATE_SMOOTH_FRAMES,
    hangover_frames: int = VOCAL_GATE_HANGOVER_FRAMES,
    min_active_frames: int = VOCAL_GATE_MIN_ACTIVE_FRAMES,
    max_backtrack_frames: int = VOCAL_GATE_MAX_BACKTRACK_FRAMES,
    pre_open_frames: int = VOCAL_GATE_PRE_OPEN_FRAMES,
) -> list[bool]:
    t_len = min(n_frames, len(vocal_probs))
    if t_len <= 0:
        return []
    if smooth_frames > 1:
        pv_s = [0.0] * t_len
        inv_w = 1.0 / float(smooth_frames)
        for i in range(t_len):
            acc = 0.0
            for k in range(smooth_frames):
                idx = i - k if i >= k else 0
                acc += float(vocal_probs[idx])
            pv_s[i] = acc * inv_w
    else:
        pv_s = [float(vocal_probs[i]) for i in range(t_len)]

    closed = [False] * t_len
    in_bgm = True
    hang = 0
    for i in range(t_len):
        p_raw = float(vocal_probs[i])
        p_sm = pv_s[i]
        if in_bgm:
            if p_raw >= exit_prob or p_sm >= exit_prob:
                in_bgm = False
                hang = hangover_frames
        else:
            if p_raw >= enter or p_sm >= enter:
                hang = hangover_frames
            elif hang > 0:
                hang -= 1
            else:
                in_bgm = True
        closed[i] = in_bgm

    if min_active_frames > 1:
        i = 0
        while i < t_len:
            if not closed[i]:
                j = i
                raw_hits = 0
                while j < t_len and not closed[j]:
                    if float(vocal_probs[j]) >= enter:
                        raw_hits += 1
                    j += 1
                if raw_hits < min_active_frames:
                    for k in range(i, j):
                        closed[k] = True
                i = j
            else:
                i += 1

    if max_backtrack_frames > 0 or pre_open_frames > 0:
        i = 0
        while i < t_len:
            if not closed[i]:
                k = i - 1
                steps = 0
                while (
                    k >= 0
                    and closed[k]
                    and steps < max_backtrack_frames
                    and (float(vocal_probs[k]) >= enter or pv_s[k] >= enter)
                ):
                    closed[k] = False
                    k -= 1
                    steps += 1
                for _ in range(pre_open_frames):
                    if k >= 0 and closed[k]:
                        closed[k] = False
                        k -= 1
                while i < t_len and not closed[i]:
                    i += 1
            else:
                i += 1
    return closed


def _decode_cues_stdlib(
    logits: array,
    n_frames: int,
    *,
    rms_db: list[float],
    hard_ns: list[bool],
    soft_ns: list[bool],
    denoise_strength: float,
    total_duration: float,
    vocal_gate_closed: list[bool] | None = None,
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
    anime: bool = False,
    mode: str | None = None,
    mouth_curves: array | None = None,
) -> list[MouthCue]:
    if n_frames == 0:
        return []

    eff_mode = mode if mode is not None else ("anime" if anime else "rhubarb")
    if eff_mode in ("anime", "openness4", "openness3"):
        protected_cls = 0
        probs: list[list[float]] = []
        for t in range(n_frames):
            base = t * 15
            row15 = [float(logits[base + c]) for c in range(15)]
            if denoise_strength > 0.01:
                row15[0] += 0.35 * denoise_strength
                if t < len(soft_ns) and soft_ns[t]:
                    row15[0] += 1.6 * denoise_strength
            mx = max(row15)
            exps = [math.exp(v - mx) for v in row15]
            s = sum(exps)
            p15 = [e / s for e in exps]
            if eff_mode == "anime":
                raw = [p15[0] + p15[1], p15[10], p15[12], p15[14], p15[11], p15[13]]
            elif eff_mode == "openness4":
                c_tight = p15[2] + p15[3] + p15[4] + p15[5] + p15[6] + p15[7] + p15[8]
                p_cls = p15[0] + p15[1]
                p_sml = p15[12] + p15[14] + 0.15 * c_tight
                p_mid = p15[11] + p15[13] + 0.25 * p15[9]
                p_opn = p15[10]
                if mouth_curves is not None and (t * 3) < len(mouth_curves):
                    jaw = max(0.0, min(1.0, float(mouth_curves[t * 3])))
                    up = max(0.0, min(1.0, (jaw - 0.68) / 0.22)) * 0.35
                    dn = max(0.0, min(1.0, (0.26 - jaw) / 0.18)) * 0.25
                    p_sml = p_sml + p_mid * dn
                    p_opn = p_opn + p_mid * up
                    p_mid = p_mid * (1.0 - up - dn)
                raw = [p_cls, p_sml, p_mid, p_opn]
            else:
                c_tight = p15[2] + p15[3] + p15[4] + p15[5] + p15[6] + p15[7] + p15[8]
                p_cls = p15[0] + p15[1]
                p_hlf = p15[12] + p15[14] + 0.15 * c_tight + 0.25 * p15[9] + 0.60 * p15[11] + 0.35 * p15[13]
                p_opn = p15[10] + 0.40 * p15[11] + 0.65 * p15[13]
                if mouth_curves is not None and (t * 3) < len(mouth_curves):
                    jaw = max(0.0, min(1.0, float(mouth_curves[t * 3])))
                    up = max(0.0, min(1.0, (jaw - 0.65) / 0.25)) * 0.35
                    dn = max(0.0, min(1.0, (0.28 - jaw) / 0.18)) * 0.25
                    new_hlf = p_hlf * (1.0 - up) + p_opn * dn
                    new_opn = p_opn * (1.0 - dn) + p_hlf * up
                    p_hlf, p_opn = new_hlf, new_opn
                raw = [p_cls, p_hlf, p_opn]
            denom = max(sum(raw), 1e-6)
            probs.append([v / denom for v in raw])
        if eff_mode == "anime":
            n_classes = 6
            labels: tuple[str, ...] = ANIME_CANONICAL_RHUBARB
        elif eff_mode == "openness4":
            n_classes = 4
            labels = OPENNESS4_CANONICAL_RHUBARB
        else:
            n_classes = 3
            labels = OPENNESS3_CANONICAL_RHUBARB
    else:
        n_classes = 9
        labels = RHUBARB_SHAPES
        protected_cls = 1
        probs = []
        for t in range(n_frames):
            base = t * 9
            row = [float(logits[base + c]) for c in range(9)]
            if denoise_strength > 0.01:
                row[0] += 0.35 * denoise_strength
                if t < len(soft_ns) and soft_ns[t]:
                    row[0] += 1.6 * denoise_strength
            mx = max(row)
            exps = [math.exp(v - mx) for v in row]
            s = sum(exps)
            probs.append([e / s for e in exps])

    eff_rms = list(rms_db[:n_frames])
    if len(eff_rms) < n_frames:
        eff_rms.extend([0.0] * (n_frames - len(eff_rms)))
    if denoise_strength > 0.1:
        for t in range(min(n_frames, len(hard_ns))):
            if hard_ns[t]:
                eff_rms[t] = -80.0
    if vocal_gate_closed is not None:
        for t in range(min(n_frames, len(vocal_gate_closed))):
            if vocal_gate_closed[t]:
                eff_rms[t] = -80.0

    eff_switch = switch_penalty
    eff_enter = 0.65
    eff_exit = 0.45
    if denoise_strength > 0.01:
        eff_switch = switch_penalty + denoise_strength * 0.4
        eff_enter = 0.65 + denoise_strength * (0.52 - 0.65)
        eff_exit = 0.45 + denoise_strength * (0.58 - 0.45)

    sil_mask = [False] * n_frames
    in_sil = True
    for t in range(n_frames):
        p_sil = probs[t][0]
        p_sp = 1.0 - p_sil
        quiet = eff_rms[t] < -52.0
        if in_sil:
            if not quiet and p_sp >= eff_exit:
                in_sil = False
        else:
            if quiet or p_sil >= eff_enter:
                in_sil = True
        sil_mask[t] = in_sil

    pen: list[list[float]] | None = None
    if eff_mode == "rhubarb":
        pen = [[0.0 if p == c else eff_switch for c in range(9)] for p in range(9)]
        for v in _RHUBARB_OPEN_VOWELS:
            pen[2][v] = eff_switch * 0.25
            pen[v][2] = eff_switch * 0.50

    dp = [[0.0] * n_classes for _ in range(n_frames)]
    bptr = [[0] * n_classes for _ in range(n_frames)]
    for t in range(n_frames):
        if sil_mask[t]:
            lp = [-12.0] * n_classes
            lp[0] = 0.0
        else:
            lp = [math.log(max(1e-6, probs[t][c])) for c in range(n_classes)]
            lp[0] = min(lp[0], -4.0)
        if t == 0:
            dp[0] = lp
        elif pen is not None:
            prev = dp[t - 1]
            for c in range(n_classes):
                best_p = 0
                best_v = prev[0] - pen[0][c]
                for p in range(1, n_classes):
                    cand = prev[p] - pen[p][c]
                    if cand > best_v:
                        best_v = cand
                        best_p = p
                dp[t][c] = best_v + lp[c]
                bptr[t][c] = best_p
        else:
            prev = dp[t - 1]
            best_idx = 0
            best_val = prev[0]
            for c in range(1, n_classes):
                if prev[c] > best_val:
                    best_val = prev[c]
                    best_idx = c
            sw = best_val - eff_switch
            for c in range(n_classes):
                if prev[c] >= sw:
                    dp[t][c] = prev[c] + lp[c]
                    bptr[t][c] = c
                else:
                    dp[t][c] = sw + lp[c]
                    bptr[t][c] = best_idx

    path = [0] * n_frames
    last = dp[-1]
    path[-1] = max(range(n_classes), key=lambda c: last[c])
    for t in range(n_frames - 1, 0, -1):
        path[t - 1] = bptr[t][path[t]]

    frame_dt = 0.02
    min_frames = max(1, int(round((min_duration_ms / 1000.0) / frame_dt)))
    prot_frames = 1
    segs: list[list[int]] = []
    s0 = 0
    for i in range(1, n_frames):
        if path[i] != path[s0]:
            segs.append([s0, i, path[s0]])
            s0 = i
    segs.append([s0, n_frames, path[s0]])

    while len(segs) > 1:
        best_i = -1
        best_len = 10**9
        for idx, (s, e, cls) in enumerate(segs):
            req = prot_frames if cls == protected_cls else min_frames
            if (e - s) < req and (e - s) < best_len:
                best_len = e - s
                best_i = idx
        if best_i == -1:
            break
        s, e, _ = segs[best_i]
        if best_i == 0:
            segs[1][0] = s
        elif best_i == len(segs) - 1:
            segs[-2][1] = e
        else:
            lc = segs[best_i - 1][2]
            rc = segs[best_i + 1][2]
            ls = sum(max(1e-6, probs[t][lc]) for t in range(s, e)) / (e - s)
            rs = sum(max(1e-6, probs[t][rc]) for t in range(s, e)) / (e - s)
            if ls >= rs:
                segs[best_i - 1][1] = e
            else:
                segs[best_i + 1][0] = s
        segs.pop(best_i)
        merged: list[list[int]] = []
        for seg in segs:
            if merged and merged[-1][2] == seg[2]:
                merged[-1][1] = seg[1]
            else:
                merged.append(seg)
        segs = merged

    cues: list[MouthCue] = []
    for idx, (s, e, cls) in enumerate(segs):
        t_start = round(s * frame_dt, 4)
        t_end = round(e * frame_dt, 4)
        if idx == len(segs) - 1 and total_duration > s * frame_dt:
            t_end = round(float(total_duration), 4)
        cues.append(MouthCue(start=t_start, end=t_end, value=labels[cls]))
    return cues


def analyze_wav_native(
    engine: NativeLipSyncEngine,
    audio_path: str | Path,
    *,
    denoise: str = "auto",
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
    anime: bool = False,
    mode: str | None = None,
) -> tuple[list[MouthCue], float]:
    """Run full zero-NumPy audio -> Mel/denoise -> CausalConvNeXt -> Viterbi cues pipeline."""
    wav_raw, sr = load_audio_mono_f32(audio_path)
    duration = float(len(wav_raw)) / float(sr) if sr > 0 else 0.0
    wav_16k = engine.resample_16k(wav_raw, sr)
    wav_norm = _normalize_rms(wav_16k)
    power, n_t = engine.stft_power(wav_norm)
    if n_t < 2:
        return [], duration

    # 20 ms RMS energy (320 samples per hop)
    hop20 = 320
    n_rms = len(wav_norm) // hop20
    rms_db: list[float] = []
    for i in range(n_rms):
        seg = wav_norm[i * hop20 : (i + 1) * hop20]
        rms_db.append(20.0 * math.log10(math.sqrt(sum(v * v for v in seg) / hop20 + 1e-12)))

    n_freqs = 257
    freqs = [k * (SAMPLE_RATE / 2.0) / (n_freqs - 1) for k in range(n_freqs)]
    speech_bins = [k for k, f in enumerate(freqs) if 250.0 <= f <= 3800.0]
    sub_bins = [k for k, f in enumerate(freqs) if 40.0 <= f < 220.0]
    hp_mask = [max(0.0, min(1.0, (f - 95.0) / 75.0)) ** 2 for f in freqs]
    formant_mels = [m for m, fc in enumerate(_MEL_CENTERS) if 250.0 <= fc <= 3600.0]
    log_n_formant = math.log(float(len(formant_mels)))

    # Raw Mel spectrogram [n_t][80]
    raw_mel: list[list[float]] = []
    sb_pow: list[float] = []
    sub_pow: list[float] = []
    for t in range(n_t):
        off = t * n_freqs
        row = [sum(power[off + k] * w for k, w in band) for band in _SPARSE_MEL_FB]
        raw_mel.append(row)
        sb_pow.append(sum(power[off + k] for k in speech_bins) / len(speech_bins))
        sub_pow.append(sum(power[off + k] for k in sub_bins) / len(sub_bins))

    strength = 0.0
    n50 = n_t // 2
    hard_ns = [False] * n50
    soft_ns = [False] * n50
    clean_mel = raw_mel

    if denoise != "off":
        p_low = _linear_quantile(sb_pow, 0.03)
        p_hi = _linear_quantile(sb_pow, 0.90)
        clip_snr_db = 10.0 * math.log10((p_hi + 1e-12) / (p_low + 1e-12))

        spec_ent: list[float] = []
        sb_sub_db: list[float] = []
        sb_log: list[float] = []
        for t in range(n_t):
            vals = [raw_mel[t][m] + 1e-12 for m in formant_mels]
            s_val = sum(vals)
            ent = -sum((v / s_val) * math.log(v / s_val) for v in vals) / log_n_formant
            spec_ent.append(ent)
            sb_sub_db.append(10.0 * math.log10((sb_pow[t] + 1e-12) / (sub_pow[t] + 1e-12)))
            sb_log.append(math.log((s_val / len(formant_mels)) + 1e-9))

        flux_raw = [0.0] + [abs(sb_log[t] - sb_log[t - 1]) for t in range(1, n_t)]
        flux_sm = _smooth_11_edge(flux_raw)
        ent_sm = _smooth_11_edge(spec_ent)
        sbs_sm = _smooth_11_edge(sb_sub_db)

        sub_hard_db = -14.0
        sub_extreme_db = -24.0
        sub_bgm_10ms = [(sbs_sm[t] < sub_extreme_db) or ((sbs_sm[t] < sub_hard_db + 1.0) and (flux_sm[t] < 0.22)) for t in range(n_t)]

        if denoise == "on":
            strength = 1.0
        else:
            snr_s = min(1.0, max(0.0, (25.0 - clip_snr_db) / 10.0))
            act_idx = [t for t in range(n_t) if sb_pow[t] > (p_hi * 0.10)]
            if act_idx:
                hits = sum(
                    1
                    for t in act_idx
                    if sub_bgm_10ms[t] or (ent_sm[t] < 0.36 and flux_sm[t] < 0.20)
                )
                bgm_frac = float(hits) / float(len(act_idx))
            else:
                bgm_frac = 0.0
            bgm_s = 0.0 if clip_snr_db >= 28.0 else min(1.0, max(0.0, (bgm_frac - 0.35) / 0.30))
            strength = max(snr_s, bgm_s)

        if strength > 0.01:
            eff_hp = [(1.0 - strength) + strength * hm for hm in hp_mask]
            mel_e: list[list[float]] = []
            for t in range(n_t):
                off = t * n_freqs
                mel_e.append([sum(power[off + k] * eff_hp[k] * w for k, w in band) for band in _SPARSE_MEL_FB])

            k_q = min(n_t, max(3, int(round(n_t * 0.18))))
            order = sorted(range(n_t), key=lambda t: (sb_pow[t], t))[:k_q]
            n_glob = [_linear_quantile([mel_e[t][b] for t in order], 0.5) for b in range(N_MELS)]

            if n_t >= 20:
                noise_mel: list[list[float]] = [n_glob[:] for _ in range(n_t)]
                for t0 in range(0, n_t, 10):
                    lo = max(0, t0 - 40)
                    hi = min(n_t, t0 + 50)
                    t_end = min(n_t, t0 + 10)
                    q_row = [max(n_glob[b], 0.35 * _linear_quantile([mel_e[t][b] for t in range(lo, hi)], 0.18)) for b in range(N_MELS)]
                    for t in range(t0, t_end):
                        noise_mel[t] = q_row
            else:
                noise_mel = [n_glob] * n_t

            clean_mel = []
            for t in range(n_t):
                row_out = [0.0] * N_MELS
                for b in range(N_MELS):
                    if 0 < t < n_t - 1:
                        m_sm = 0.25 * mel_e[t - 1][b] + 0.50 * mel_e[t][b] + 0.25 * mel_e[t + 1][b]
                    else:
                        m_sm = mel_e[t][b]
                    g = max(0.16, min(1.0, 1.0 - 0.90 * (noise_mel[t][b] / (m_sm + 1e-12))))
                    row_out[b] = mel_e[t][b] * ((1.0 - strength) + strength * g)
                clean_mel.append(row_out)

            speech_like = [t for t in range(n_t) if (not sub_bgm_10ms[t]) and (0.36 <= ent_sm[t] <= 0.87)]
            if len(speech_like) >= max(5, int(0.08 * n_t)) and clip_snr_db > 3.5:
                raw_hi = _linear_quantile([sum(raw_mel[t][m] for m in formant_mels) / len(formant_mels) for t in speech_like], 0.90)
                cln_hi = _linear_quantile([sum(clean_mel[t][m] for m in formant_mels) / len(formant_mels) for t in speech_like], 0.90)
                if cln_hi > 1e-10:
                    scale = min(2.8, max(1.0, max(raw_hi, 0.030) / cln_hi))
                    eff_sc = 1.0 + strength * (scale - 1.0)
                    clean_mel = [[v * eff_sc for v in row] for row in clean_mel]

        if strength > 0.1 and n50 > 0:
            rel_db = [10.0 * math.log10((0.5 * (sb_pow[2 * t] + sb_pow[2 * t + 1]) + 1e-12) / (p_low + 1e-12)) for t in range(n50)]
            for t in range(n50):
                syl_prom = max(rel_db[max(0, min(n50 - 1, t + d))] for d in range(-2, 3))
                ent50 = 0.5 * (ent_sm[2 * t] + ent_sm[2 * t + 1])
                flx50 = 0.5 * (flux_sm[2 * t] + flux_sm[2 * t + 1])
                sbs50 = 0.5 * (sbs_sm[2 * t] + sbs_sm[2 * t + 1])
                hard_ns[t] = (
                    (sbs50 < sub_extreme_db)
                    or ((sbs50 < sub_hard_db) and (flx50 < 0.22))
                    or ((ent50 < 0.36) and (flx50 < 0.20) and (syl_prom < 6.0))
                    or ((ent50 > 0.87) and (flx50 < 0.20))
                )
                soft_ns[t] = (
                    (syl_prom < 4.0 * strength)
                    or (sbs50 < sub_extreme_db + 2.0)
                    or ((sbs50 < sub_hard_db + 3.0) and (flx50 < 0.22))
                )

    inv_std = 1.0 / DEFAULT_MEL_STD
    mel_flat = array("f", [0.0]) * (n_t * N_MELS)
    idx = 0
    for t in range(n_t):
        row = clean_mel[t]
        for b in range(N_MELS):
            mel_flat[idx] = (math.log(max(row[b], 0.0) + LOG_EPS) - DEFAULT_MEL_MEAN) * inv_std
            idx += 1

    v15, r9, mc, n_out = engine.forward(mel_flat, n_t)
    vg_closed: list[bool] | None = None
    if denoise != "off" and engine.has_vocal_gate and n_out > 0:
        if strength > 0.01:
            raw_mel_flat = array("f", [0.0]) * (n_t * N_MELS)
            ridx = 0
            for t in range(n_t):
                rrow = raw_mel[t]
                for b in range(N_MELS):
                    raw_mel_flat[ridx] = (math.log(max(rrow[b], 0.0) + LOG_EPS) - DEFAULT_MEL_MEAN) * inv_std
                    ridx += 1
        else:
            raw_mel_flat = mel_flat
        vg_probs, n_vg = engine.forward_vgate(raw_mel_flat, n_t)
        if n_vg > 0:
            vg_closed = _compute_vocal_gate_closed_stdlib(vg_probs, n_out)
    eff_mode = mode if mode is not None else ("anime" if anime else "rhubarb")
    cues = _decode_cues_stdlib(
        v15 if eff_mode in ("anime", "openness4", "openness3") else r9,
        n_out,
        rms_db=rms_db,
        hard_ns=hard_ns,
        soft_ns=soft_ns,
        denoise_strength=strength,
        total_duration=duration,
        vocal_gate_closed=vg_closed,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        mode=eff_mode,
        mouth_curves=mc,
    )
    return cues, duration


_ENGINE_CACHE: dict[str, Any] = {}


def _merge_mapped_cues(cues: list[MouthCue], mapping: dict[str, str]) -> list[MouthCue]:
    out: list[MouthCue] = []
    for c in cues:
        val = mapping.get(c.value, "X")
        if out and out[-1].value == val and abs(out[-1].end - c.start) <= 0.005:
            out[-1] = MouthCue(out[-1].start, c.end, val)
        else:
            out.append(MouthCue(c.start, c.end, val))
    return out


def analyze_audio_file(
    audio_path: str | Path,
    *,
    denoise: str = "auto",
    weights_path: str | Path | None = None,
    anime: bool = False,
    mode: str | None = None,
) -> tuple[list[MouthCue], float]:
    """Run offline lip-sync from audio (C11/NumPy) or vocal-synth score (.ustx/.svp/.ust/.vsqx/.lab)."""
    eff_mode = mode if mode is not None else ("anime" if anime else "rhubarb")
    p = Path(audio_path)
    if p.suffix.lower() in {".ustx", ".svp", ".ust", ".vsqx", ".lab"}:
        try:
            from .core.scores import load_score_file
        except ImportError:
            from lipsync_2d.scores import load_score_file
        tl = load_score_file(p)
        if eff_mode == "anime":
            if len(tl.viseme15_probs) > 0:
                try:
                    from .core.decode import decode_anime_cues
                except ImportError:
                    from lipsync_2d.decode import decode_anime_cues
                a_cues = decode_anime_cues(tl.viseme15_probs, total_duration=tl.duration)
                return [MouthCue(c.start, c.end, ANIME_VOWEL_TO_RHUBARB.get(c.value, "X")) for c in a_cues], tl.duration
            return [MouthCue(c.start, c.end, c.value) for c in tl.cues], tl.duration
        if eff_mode in ("openness4", "openness3"):
            if len(tl.viseme15_probs) > 0:
                try:
                    from .core.decode import decode_openness_cues
                except ImportError:
                    from lipsync_2d.decode import decode_openness_cues
                o_cues = decode_openness_cues(
                    tl.viseme15_probs,
                    mouth_curves=tl.mouth_curves if len(tl.mouth_curves) > 0 else None,
                    levels=4 if eff_mode == "openness4" else 3,
                    total_duration=tl.duration,
                )
                o_map = OPENNESS4_TO_RHUBARB if eff_mode == "openness4" else OPENNESS3_TO_RHUBARB
                return [MouthCue(c.start, c.end, o_map.get(c.value, "X")) for c in o_cues], tl.duration
            fb = RHUBARB_TO_OPENNESS4_RHUBARB if eff_mode == "openness4" else RHUBARB_TO_OPENNESS3_RHUBARB
            return _merge_mapped_cues([MouthCue(c.start, c.end, c.value) for c in tl.cues], fb), tl.duration
        return [MouthCue(c.start, c.end, c.value) for c in tl.cues], tl.duration

    w_path = resolve_weights_path(weights_path)
    key = str(w_path.resolve())
    lib = _load_native_lib()
    if lib is not None:
        eng = _ENGINE_CACHE.get(f"c11:{key}")
        if eng is None:
            eng = NativeLipSyncEngine(lib, w_path)
            _ENGINE_CACHE[f"c11:{key}"] = eng
        return analyze_wav_native(eng, audio_path, denoise=denoise, mode=eff_mode)

    # Pure-NumPy fallback when running on an architecture without a prebuilt C11 binary
    try:
        try:
            from .core.numpy_infer import NumpyLipSyncModel, analyze_wav_np
        except ImportError:
            from lipsync_2d.numpy_infer import NumpyLipSyncModel, analyze_wav_np

        model = _ENGINE_CACHE.get(f"np:{key}")
        if model is None:
            model = NumpyLipSyncModel.from_npz(w_path)
            _ENGINE_CACHE[f"np:{key}"] = model
        res = analyze_wav_np(model, audio_path, denoise=denoise)  # type: ignore[arg-type]
        if eff_mode == "anime" and res.anime_cues is not None:
            return [MouthCue(c.start, c.end, ANIME_VOWEL_TO_RHUBARB.get(c.value, "X")) for c in res.anime_cues], res.duration
        if eff_mode == "openness4" and res.openness4_cues is not None:
            return [MouthCue(c.start, c.end, OPENNESS4_TO_RHUBARB.get(c.value, "X")) for c in res.openness4_cues], res.duration
        if eff_mode == "openness3" and res.openness3_cues is not None:
            return [MouthCue(c.start, c.end, OPENNESS3_TO_RHUBARB.get(c.value, "X")) for c in res.openness3_cues], res.duration
        return [MouthCue(c.start, c.end, c.value) for c in res.cues], res.duration
    except ImportError as exc:
        raise RuntimeError(
            "LipSync 2D native library not found for this platform and NumPy is not installed in Krita's Python. "
            "Install the official release ZIP or compile plugins/krita-lipsync-2d/csrc/lipsync2d_native.c."
        ) from exc
