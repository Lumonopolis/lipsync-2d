"""Zero-dependency pure-NumPy CausalConvNeXt inference, WAV loader, and resampler."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np

from .decode import (
    DEFAULT_SWITCH_PENALTY,
    MouthCue,
    apply_noise_aware_silence_prior,
    compute_vocal_gate_closed,
    decode_anime_cues,
    decode_cues,
    decode_openness_cues,
)
from .features import (
    N_MELS,
    SAMPLE_RATE,
    DenoiseMode,
    compute_frame_energy_db,
    extract_robust_log_mel_np,
    normalize_speech_rms,
)

DEFAULT_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)
DEFAULT_LOOKAHEAD: int = 2
_GUID_PCM = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_GUID_IEEE_FLOAT = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


@dataclass(frozen=True)
class AnalysisResult:
    cues: list[MouthCue]
    viseme15_probs: np.ndarray
    rhubarb9_probs: np.ndarray
    mouth_curves: np.ndarray
    duration: float
    denoise_strength: float
    clip_snr_db: float
    anime_cues: list[MouthCue] | None = None
    openness4_cues: list[MouthCue] | None = None
    openness3_cues: list[MouthCue] | None = None


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _erf_f32(x: np.ndarray) -> np.ndarray:
    """Vectorized Abramowitz & Stegun 7.1.26 erf approximation (max abs error < 1.5e-7)."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * ax)
    poly = (
        ((((np.float32(1.061405429) * t - np.float32(1.453152027)) * t) + np.float32(1.421413741)) * t
         - np.float32(0.284496736)) * t
        + np.float32(0.254829592)
    )
    return sign * (np.float32(1.0) - poly * t * np.exp(-ax * ax))


def _gelu_f32(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (np.float32(1.0) + _erf_f32(x * np.float32(0.7071067811865476)))


def _layer_norm_f32(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = np.mean(x, axis=-1, keepdims=True)
    centered = x - mean
    var = np.mean(centered * centered, axis=-1, keepdims=True)
    return centered * (weight / np.sqrt(var + np.float32(eps))) + bias


def _sigmoid_f32(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, np.float32(-60.0), np.float32(60.0))
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-clipped))


def extract_weights_from_onnx(onnx_path: str | Path, dtype: str = "float16") -> dict[str, np.ndarray]:
    """Extract canonical CausalConvNeXt weights from an offline ONNX file."""
    import onnx
    from onnx import numpy_helper

    np_dtype = np.float16 if dtype == "float16" else np.float32
    model = onnx.load(str(onnx_path))
    inits = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output:
            for attr in node.attribute:
                if attr.name == "value" and attr.t is not None:
                    inits[node.output[0]] = numpy_helper.to_array(attr.t)
        elif node.op_type == "Identity" and node.input and node.output and node.input[0] in inits:
            inits[node.output[0]] = inits[node.input[0]]
    mm_map: dict[str, np.ndarray] = {}
    block_dilations: dict[int, int] = {}

    for node in model.graph.node:
        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in inits:
            mm_map[node.output[0]] = inits[node.input[1]]
        elif node.op_type == "Conv" and len(node.input) >= 2 and node.input[1].startswith("blocks."):
            idx = int(node.input[1].split(".")[1])
            dil = 1
            for attr in node.attribute:
                if attr.name == "dilations" and len(attr.ints) > 0:
                    dil = int(attr.ints[0])
            block_dilations[idx] = dil

    n_blocks = len(block_dilations) if block_dilations else len(DEFAULT_DILATIONS)
    dilations = tuple(block_dilations.get(i, DEFAULT_DILATIONS[i]) for i in range(n_blocks))

    sc_w = inits["stem_conv.weight"].astype(np_dtype)
    weights: dict[str, np.ndarray] = {
        "dilations": np.asarray(dilations, dtype=np.int32),
        "lookahead_frames": np.asarray(DEFAULT_LOOKAHEAD, dtype=np.int32),
        "stem_w": np.ascontiguousarray(np.concatenate([sc_w[:, :, 0], sc_w[:, :, 1]], axis=1).T),
        "stem_b": np.ascontiguousarray(inits["stem_conv.bias"].astype(np_dtype)),
        "stem_ln_w": np.ascontiguousarray(inits["stem_norm.weight"].astype(np_dtype)),
        "stem_ln_b": np.ascontiguousarray(inits["stem_norm.bias"].astype(np_dtype)),
        "out_ln_w": np.ascontiguousarray(inits["out_norm.weight"].astype(np_dtype)),
        "out_ln_b": np.ascontiguousarray(inits["out_norm.bias"].astype(np_dtype)),
        "v15_w": np.ascontiguousarray(mm_map["/viseme15_head/MatMul_output_0"].astype(np_dtype)),
        "v15_b": np.ascontiguousarray(inits["viseme15_head.bias"].astype(np_dtype)),
        "r9_w": np.ascontiguousarray(mm_map["/rhubarb9_head/MatMul_output_0"].astype(np_dtype)),
        "r9_b": np.ascontiguousarray(inits["rhubarb9_head.bias"].astype(np_dtype)),
        "mc_w": np.ascontiguousarray(mm_map["/mouth_curves_head/MatMul_output_0"].astype(np_dtype)),
        "mc_b": np.ascontiguousarray(inits["mouth_curves_head.bias"].astype(np_dtype)),
    }

    for i in range(n_blocks):
        p = f"blocks.{i}"
        weights[f"b{i}_dw_w"] = np.ascontiguousarray(inits[f"{p}.dwconv.weight"][:, 0, :].T.astype(np_dtype))
        weights[f"b{i}_dw_b"] = np.ascontiguousarray(inits[f"{p}.dwconv.bias"].astype(np_dtype))
        weights[f"b{i}_ln_w"] = np.ascontiguousarray(inits[f"{p}.norm.weight"].astype(np_dtype))
        weights[f"b{i}_ln_b"] = np.ascontiguousarray(inits[f"{p}.norm.bias"].astype(np_dtype))
        weights[f"b{i}_pw1_w"] = np.ascontiguousarray(mm_map[f"/{p}/pwconv1/MatMul_output_0"].astype(np_dtype))
        weights[f"b{i}_pw1_b"] = np.ascontiguousarray(inits[f"{p}.pwconv1.bias"].astype(np_dtype))
        weights[f"b{i}_pw2_w"] = np.ascontiguousarray(mm_map[f"/{p}/pwconv2/MatMul_output_0"].astype(np_dtype))
        weights[f"b{i}_pw2_b"] = np.ascontiguousarray(inits[f"{p}.pwconv2.bias"].astype(np_dtype))
        weights[f"b{i}_gamma"] = np.ascontiguousarray(inits[f"{p}.gamma"].astype(np_dtype))

    return weights


def _to_np(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def extract_weights_from_state_dict(
    state_dict: dict[str, Any],
    *,
    dilations: tuple[int, ...] = DEFAULT_DILATIONS,
    lookahead_frames: int = DEFAULT_LOOKAHEAD,
    dtype: str = "float16",
) -> dict[str, np.ndarray]:
    """Extract canonical CausalConvNeXt weights from a PyTorch LipSyncStudent state_dict."""
    np_dtype = np.float16 if dtype == "float16" else np.float32
    sc_w = _to_np(state_dict["stem_conv.weight"]).astype(np_dtype)
    weights: dict[str, np.ndarray] = {
        "dilations": np.asarray(dilations, dtype=np.int32),
        "lookahead_frames": np.asarray(int(lookahead_frames), dtype=np.int32),
        "stem_w": np.ascontiguousarray(np.concatenate([sc_w[:, :, 0], sc_w[:, :, 1]], axis=1).T),
        "stem_b": np.ascontiguousarray(_to_np(state_dict["stem_conv.bias"]).astype(np_dtype)),
        "stem_ln_w": np.ascontiguousarray(_to_np(state_dict["stem_norm.weight"]).astype(np_dtype)),
        "stem_ln_b": np.ascontiguousarray(_to_np(state_dict["stem_norm.bias"]).astype(np_dtype)),
        "out_ln_w": np.ascontiguousarray(_to_np(state_dict["out_norm.weight"]).astype(np_dtype)),
        "out_ln_b": np.ascontiguousarray(_to_np(state_dict["out_norm.bias"]).astype(np_dtype)),
        "v15_w": np.ascontiguousarray(_to_np(state_dict["viseme15_head.weight"]).T.astype(np_dtype)),
        "v15_b": np.ascontiguousarray(_to_np(state_dict["viseme15_head.bias"]).astype(np_dtype)),
        "r9_w": np.ascontiguousarray(_to_np(state_dict["rhubarb9_head.weight"]).T.astype(np_dtype)),
        "r9_b": np.ascontiguousarray(_to_np(state_dict["rhubarb9_head.bias"]).astype(np_dtype)),
        "mc_w": np.ascontiguousarray(_to_np(state_dict["mouth_curves_head.weight"]).T.astype(np_dtype)),
        "mc_b": np.ascontiguousarray(_to_np(state_dict["mouth_curves_head.bias"]).astype(np_dtype)),
    }

    for i in range(len(dilations)):
        p = f"blocks.{i}"
        weights[f"b{i}_dw_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.dwconv.weight"])[:, 0, :].T.astype(np_dtype))
        weights[f"b{i}_dw_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.dwconv.bias"]).astype(np_dtype))
        weights[f"b{i}_ln_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.norm.weight"]).astype(np_dtype))
        weights[f"b{i}_ln_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.norm.bias"]).astype(np_dtype))
        weights[f"b{i}_pw1_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv1.weight"]).T.astype(np_dtype))
        weights[f"b{i}_pw1_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv1.bias"]).astype(np_dtype))
        weights[f"b{i}_pw2_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv2.weight"]).T.astype(np_dtype))
        weights[f"b{i}_pw2_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv2.bias"]).astype(np_dtype))
        weights[f"b{i}_gamma"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.gamma"]).astype(np_dtype))

    return weights


def extract_vgate_weights_from_state_dict(
    state_dict: dict[str, Any],
    *,
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
    lookahead_frames: int = DEFAULT_LOOKAHEAD,
    dtype: str = "float16",
    quant: str = "q8",
) -> dict[str, np.ndarray]:
    """Extract compact VocalGate CausalConvNeXt weights (FP16 stem/dw/ln/head + optional Q8_g64/Q4_g64 pw)."""
    np_dtype = np.float16 if dtype == "float16" else np.float32
    sc_w = _to_np(state_dict["stem_conv.weight"]).astype(np_dtype)
    weights: dict[str, np.ndarray] = {
        "vg_dilations": np.asarray(dilations, dtype=np.int32),
        "vg_lookahead": np.asarray(int(lookahead_frames), dtype=np.int32),
        "vg_stem_w": np.ascontiguousarray(np.concatenate([sc_w[:, :, 0], sc_w[:, :, 1]], axis=1).T),
        "vg_stem_b": np.ascontiguousarray(_to_np(state_dict["stem_conv.bias"]).astype(np_dtype)),
        "vg_stem_ln_w": np.ascontiguousarray(_to_np(state_dict["stem_norm.weight"]).astype(np_dtype)),
        "vg_stem_ln_b": np.ascontiguousarray(_to_np(state_dict["stem_norm.bias"]).astype(np_dtype)),
        "vg_out_ln_w": np.ascontiguousarray(_to_np(state_dict["out_norm.weight"]).astype(np_dtype)),
        "vg_out_ln_b": np.ascontiguousarray(_to_np(state_dict["out_norm.bias"]).astype(np_dtype)),
        "vg_head_w": np.ascontiguousarray(_to_np(state_dict["head.weight"]).T.astype(np_dtype)),
        "vg_head_b": np.ascontiguousarray(_to_np(state_dict["head.bias"]).astype(np_dtype)),
    }
    for i in range(len(dilations)):
        p = f"blocks.{i}"
        weights[f"vg_b{i}_dw_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.dwconv.weight"])[:, 0, :].T.astype(np_dtype))
        weights[f"vg_b{i}_dw_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.dwconv.bias"]).astype(np_dtype))
        weights[f"vg_b{i}_ln_w"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.norm.weight"]).astype(np_dtype))
        weights[f"vg_b{i}_ln_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.norm.bias"]).astype(np_dtype))
        pw1 = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv1.weight"]).T.astype(np.float32))
        pw2 = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv2.weight"]).T.astype(np.float32))
        if quant in ("q4", "q8"):
            q1, s1 = _quantize_pw_array(pw1, quant=quant, group=64)
            q2, s2 = _quantize_pw_array(pw2, quant=quant, group=64)
            weights[f"vg_b{i}_pw1_w__{quant}"] = q1
            weights[f"vg_b{i}_pw1_w__sc"] = s1
            weights[f"vg_b{i}_pw2_w__{quant}"] = q2
            weights[f"vg_b{i}_pw2_w__sc"] = s2
        elif quant == "fp16":
            weights[f"vg_b{i}_pw1_w"] = pw1.astype(np_dtype)
            weights[f"vg_b{i}_pw2_w"] = pw2.astype(np_dtype)
        else:
            raise ValueError(f"Unsupported VocalGate quant mode {quant!r}")
        weights[f"vg_b{i}_pw1_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv1.bias"]).astype(np_dtype))
        weights[f"vg_b{i}_pw2_b"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.pwconv2.bias"]).astype(np_dtype))
        weights[f"vg_b{i}_gamma"] = np.ascontiguousarray(_to_np(state_dict[f"{p}.gamma"]).astype(np_dtype))
    return weights


def _load_vgate_weights_from_path(
    vocal_gate_path: str | Path,
    *,
    dtype: str = "float16",
    quant: str = "q8",
) -> dict[str, np.ndarray]:
    vp = Path(vocal_gate_path)
    if vp.suffix.lower() == ".npz":
        with np.load(str(vp), allow_pickle=False) as data:
            return {k: data[k] for k in data.files if k.startswith("vg_")}
    if vp.suffix.lower() in (".pt", ".pth"):
        import torch

        ckpt = torch.load(str(vp), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        dils = tuple(int(d) for d in cfg.get("dilations", (1, 2, 4, 8, 16)))
        la = int(cfg.get("lookahead_frames", DEFAULT_LOOKAHEAD))
        return extract_vgate_weights_from_state_dict(
            state, dilations=dils, lookahead_frames=la, dtype=dtype, quant=quant
        )
    raise ValueError(f"Unsupported VocalGate source {vp.suffix!r}; expected .pt, .pth, or .npz")


def _quantize_pw_array(arr: np.ndarray, quant: str, group: int = 64) -> tuple[np.ndarray, np.ndarray]:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = flat.size
    pad = (-n) % group
    fp = np.pad(flat, (0, pad)) if pad else flat
    g = fp.reshape(-1, group)
    qmax = 7.0 if quant == "q4" else 127.0
    mx = np.max(np.abs(g), axis=1, keepdims=True)
    sc = np.where(mx > 0, mx / qmax, 1.0).astype("<f2").reshape(-1)
    if quant == "q4":
        q = np.clip(np.round(g / sc.astype(np.float32)[:, None]), -8, 7).astype(np.int16) + 8
        qf = q.reshape(-1)[:n].astype(np.uint8)
        if n % 2 == 1:
            qf = np.pad(qf, (0, 1))
        packed = ((qf[0::2] & 0x0F) | ((qf[1::2] & 0x0F) << 4)).astype(np.uint8)
        return packed, sc
    q = np.clip(np.round(g / sc.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q.reshape(-1)[:n]), sc


def _dequantize_pw_array(
    weights: dict[str, np.ndarray],
    key: str,
    expected_shape: tuple[int, int],
    group: int = 64,
) -> np.ndarray:
    if key in weights:
        return np.ascontiguousarray(weights[key], dtype=np.float32)
    count = int(expected_shape[0]) * int(expected_shape[1])
    if f"{key}__q4" in weights and f"{key}__sc" in weights:
        packed = np.asarray(weights[f"{key}__q4"], dtype=np.uint8).reshape(-1)
        sc = np.asarray(weights[f"{key}__sc"], dtype=np.float32).reshape(-1)
        lo = (packed & 0x0F).astype(np.int16) - 8
        hi = ((packed >> 4) & 0x0F).astype(np.int16) - 8
        q = np.empty(packed.size * 2, dtype=np.float32)
        q[0::2] = lo
        q[1::2] = hi
        q = q[:count]
        pad = (-count) % group
        if pad:
            q = np.pad(q, (0, pad))
        deq = (q.reshape(-1, group) * sc[:, None]).reshape(-1)[:count]
        return np.ascontiguousarray(deq.reshape(expected_shape), dtype=np.float32)
    if f"{key}__q8" in weights and f"{key}__sc" in weights:
        q = np.asarray(weights[f"{key}__q8"], dtype=np.int8).reshape(-1).astype(np.float32)[:count]
        sc = np.asarray(weights[f"{key}__sc"], dtype=np.float32).reshape(-1)
        pad = (-count) % group
        if pad:
            q = np.pad(q, (0, pad))
        deq = (q.reshape(-1, group) * sc[:, None]).reshape(-1)[:count]
        return np.ascontiguousarray(deq.reshape(expected_shape), dtype=np.float32)
    raise KeyError(f"Missing weight tensor {key!r} (or quantized {key}__q4/{key}__q8)")


def export_npz_weights(
    source_path: str | Path,
    out_path: str | Path,
    *,
    dtype: str = "float16",
    quant: str = "fp16",
    compressed: bool = False,
    vocal_gate_path: str | Path | None = None,
    vgate_quant: str = "q8",
) -> Path:
    """Convert an offline .onnx, .pt/.pth, or .npz student checkpoint into a standalone .npz weight archive.

    quant: "fp16" (~6.50 MiB), "q8" (~3.43 MiB), or "q4" (~1.85 MiB, Q4_g64 on pw1/pw2 matrices).
    """
    src = Path(source_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = src.suffix.lower()
    already_quantized = False

    if suffix == ".npz":
        with np.load(str(src), allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files}
        already_quantized = any("__q4" in k or "__q8" in k for k in weights if not k.startswith("vg_"))
    elif suffix == ".onnx":
        weights = extract_weights_from_onnx(src, dtype=dtype)
    elif suffix in (".pt", ".pth"):
        import torch

        ckpt = torch.load(str(src), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        if int(cfg.get("gru_layers", 0)) != 0:
            raise ValueError("Pure-NumPy backend requires gru_layers=0")
        dilations = tuple(int(d) for d in cfg.get("dilations", DEFAULT_DILATIONS))
        lookahead = int(cfg.get("lookahead_frames", DEFAULT_LOOKAHEAD))
        weights = extract_weights_from_state_dict(
            state,
            dilations=dilations,
            lookahead_frames=lookahead,
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unsupported weight source {src.suffix!r}; expected .onnx, .pt, .pth, or .npz")

    if not already_quantized:
        if quant in ("q4", "q8"):
            packed_weights: dict[str, np.ndarray] = {}
            for k, v in weights.items():
                if not k.startswith("vg_") and ("pw1_w" in k or "pw2_w" in k) and v.ndim == 2:
                    q_arr, sc_arr = _quantize_pw_array(v, quant=quant, group=64)
                    packed_weights[f"{k}__{quant}"] = q_arr
                    packed_weights[f"{k}__sc"] = sc_arr
                else:
                    packed_weights[k] = v
            weights = packed_weights
        elif quant != "fp16":
            raise ValueError(f"Unsupported quant mode {quant!r}; expected 'fp16', 'q8', or 'q4'")

    if vocal_gate_path is not None:
        weights.update(_load_vgate_weights_from_path(vocal_gate_path, dtype=dtype, quant=vgate_quant))

    if compressed:
        np.savez_compressed(str(out), **weights)
    else:
        np.savez(str(out), **weights)
    return out


def export_ls2d_weights(
    source_path: str | Path,
    out_path: str | Path,
    *,
    quant: str = "fp16",
    vocal_gate_path: str | Path | None = None,
    vgate_quant: str = "q8",
) -> Path:
    """Pack CausalConvNeXt weights (.onnx, .pt, or .npz) into compact .ls2d binary for SIMD128 WASM.

    quant:
      - "fp16": full FP16 (~6.50 MiB, <1e-3 parity vs FP32)
      - "q8":   FP16 stem/dw/heads + Q8_g64 pointwise (~3.43 MiB)
      - "q4":   FP16 stem/dw/heads + Q4_g64 pointwise (~1.85 MiB)
    """
    src = Path(source_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    qmap = {"fp16": 0, "q4": 1, "q8": 2}
    if quant not in qmap:
        raise ValueError(f"Unsupported quant mode {quant!r}; expected one of {tuple(qmap)}")
    qmode = qmap[quant]

    suffix = src.suffix.lower()
    if suffix == ".npz":
        with np.load(str(src), allow_pickle=False) as data:
            d = {k: data[k] for k in data.files}
    elif suffix == ".onnx":
        d = extract_weights_from_onnx(src, dtype="float16")
    elif suffix in (".pt", ".pth"):
        import torch

        ckpt = torch.load(str(src), map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        dilations = tuple(int(x) for x in cfg.get("dilations", DEFAULT_DILATIONS))
        lookahead = int(cfg.get("lookahead_frames", DEFAULT_LOOKAHEAD))
        d = extract_weights_from_state_dict(state, dilations=dilations, lookahead_frames=lookahead, dtype="float16")
    else:
        raise ValueError(f"Unsupported weight source {src.suffix!r}")

    dilations = [int(x) for x in np.asarray(d["dilations"]).reshape(-1).tolist()]
    n_blocks = len(dilations)
    lookahead = int(np.asarray(d["lookahead_frames"]).item()) if "lookahead_frames" in d else DEFAULT_LOOKAHEAD
    buf = bytearray()
    buf += b"LS2D"
    buf += struct.pack("<6I", 1, n_blocks, 288, 576, lookahead, qmode)
    buf += struct.pack(f"<{n_blocks}I", *dilations)

    def _write_f16(arr: np.ndarray) -> None:
        buf.extend(np.ascontiguousarray(arr, dtype="<f2").tobytes())

    def _write_pw(arr: np.ndarray) -> None:
        if qmode == 0:
            _write_f16(arr)
            return
        flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
        n = flat.size
        grp = 64
        pad = (-n) % grp
        fp = np.pad(flat, (0, pad)) if pad else flat
        g = fp.reshape(-1, grp)
        qmax = 7.0 if qmode == 1 else 127.0
        mx = np.max(np.abs(g), axis=1, keepdims=True)
        sc = np.where(mx > 0, mx / qmax, 1.0).astype("<f2")
        buf.extend(sc.tobytes())
        if qmode == 1:
            q = np.clip(np.round(g / sc.astype(np.float32)), -8, 7).astype(np.int16) + 8
            q_flat = q.reshape(-1)[:n].astype(np.uint8)
            if n % 2 == 1:
                q_flat = np.pad(q_flat, (0, 1))
            packed = (q_flat[0::2] & 0x0F) | ((q_flat[1::2] & 0x0F) << 4)
            buf.extend(packed.tobytes())
        else:
            q = np.clip(np.round(g / sc.astype(np.float32)), -127, 127).astype(np.int8)
            buf.extend(q.reshape(-1)[:n].tobytes())

    def _write_pw_key(key: str, shape: tuple[int, int]) -> None:
        if qmode == 1 and f"{key}__q4" in d and f"{key}__sc" in d:
            buf.extend(np.ascontiguousarray(d[f"{key}__sc"], dtype="<f2").tobytes())
            buf.extend(np.ascontiguousarray(d[f"{key}__q4"], dtype=np.uint8).tobytes())
            return
        if qmode == 2 and f"{key}__q8" in d and f"{key}__sc" in d:
            buf.extend(np.ascontiguousarray(d[f"{key}__sc"], dtype="<f2").tobytes())
            buf.extend(np.ascontiguousarray(d[f"{key}__q8"], dtype=np.int8).tobytes())
            return
        _write_pw(_dequantize_pw_array(d, key, shape))

    _write_f16(d["stem_w"]); _write_f16(d["stem_b"]); _write_f16(d["stem_ln_w"]); _write_f16(d["stem_ln_b"])
    for b in range(n_blocks):
        _write_f16(d[f"b{b}_dw_w"]); _write_f16(d[f"b{b}_dw_b"])
        _write_f16(d[f"b{b}_ln_w"]); _write_f16(d[f"b{b}_ln_b"])
        _write_pw_key(f"b{b}_pw1_w", (288, 576)); _write_f16(d[f"b{b}_pw1_b"])
        _write_pw_key(f"b{b}_pw2_w", (576, 288)); _write_f16(d[f"b{b}_pw2_b"])
        _write_f16(d[f"b{b}_gamma"])
    _write_f16(d["out_ln_w"]); _write_f16(d["out_ln_b"])
    _write_f16(d["v15_w"]); _write_f16(d["v15_b"])
    _write_f16(d["r9_w"]); _write_f16(d["r9_b"])
    _write_f16(d["mc_w"]); _write_f16(d["mc_b"])

    if vocal_gate_path is not None:
        d = {**d, **_load_vgate_weights_from_path(vocal_gate_path, dtype="float16", quant=vgate_quant)}

    if "vg_dilations" in d:
        vg_dils = [int(x) for x in np.asarray(d["vg_dilations"]).reshape(-1).tolist()]
        vg_nb = len(vg_dils)
        vg_c = int(np.asarray(d["vg_stem_b"]).shape[0])
        vg_h = int(np.asarray(d["vg_b0_pw1_b"]).shape[0])
        vg_la = int(np.asarray(d["vg_lookahead"]).item()) if "vg_lookahead" in d else DEFAULT_LOOKAHEAD
        if vgate_quant not in qmap:
            raise ValueError(f"Unsupported VocalGate quant mode {vgate_quant!r}")
        vg_qm = qmap[vgate_quant]

        def _write_vg_pw(key: str, shape: tuple[int, int]) -> None:
            if vg_qm == 1 and f"{key}__q4" in d and f"{key}__sc" in d:
                buf.extend(np.ascontiguousarray(d[f"{key}__sc"], dtype="<f2").tobytes())
                buf.extend(np.ascontiguousarray(d[f"{key}__q4"], dtype=np.uint8).tobytes())
                return
            if vg_qm == 2 and f"{key}__q8" in d and f"{key}__sc" in d:
                buf.extend(np.ascontiguousarray(d[f"{key}__sc"], dtype="<f2").tobytes())
                buf.extend(np.ascontiguousarray(d[f"{key}__q8"], dtype=np.int8).tobytes())
                return
            arr = _dequantize_pw_array(d, key, shape)
            if vg_qm == 0:
                _write_f16(arr)
                return
            q_arr, sc_arr = _quantize_pw_array(arr, quant=vgate_quant, group=64)
            buf.extend(sc_arr.tobytes())
            buf.extend(q_arr.tobytes())

        buf += b"VGAT"
        buf += struct.pack("<6I", 1, vg_nb, vg_c, vg_h, vg_la, vg_qm)
        buf += struct.pack(f"<{vg_nb}I", *vg_dils)
        _write_f16(d["vg_stem_w"]); _write_f16(d["vg_stem_b"]); _write_f16(d["vg_stem_ln_w"]); _write_f16(d["vg_stem_ln_b"])
        for b in range(vg_nb):
            _write_f16(d[f"vg_b{b}_dw_w"]); _write_f16(d[f"vg_b{b}_dw_b"])
            _write_f16(d[f"vg_b{b}_ln_w"]); _write_f16(d[f"vg_b{b}_ln_b"])
            _write_vg_pw(f"vg_b{b}_pw1_w", (vg_c, vg_h)); _write_f16(d[f"vg_b{b}_pw1_b"])
            _write_vg_pw(f"vg_b{b}_pw2_w", (vg_h, vg_c)); _write_f16(d[f"vg_b{b}_pw2_b"])
            _write_f16(d[f"vg_b{b}_gamma"])
        _write_f16(d["vg_out_ln_w"]); _write_f16(d["vg_out_ln_b"])
        _write_f16(d["vg_head_w"]); _write_f16(d["vg_head_b"])

    out.write_bytes(buf)
    return out


class NumpyLipSyncModel:
    """Vectorized pure-NumPy CausalConvNeXt inference engine (zero onnxruntime/torch/scipy)."""

    def __init__(self, weights: dict[str, np.ndarray]) -> None:
        dil_arr = weights.get("dilations")
        self.dilations: tuple[int, ...] = (
            tuple(int(d) for d in np.asarray(dil_arr).reshape(-1))
            if dil_arr is not None
            else DEFAULT_DILATIONS
        )
        la_arr = weights.get("lookahead_frames")
        self.lookahead_frames: int = int(np.asarray(la_arr).item()) if la_arr is not None else DEFAULT_LOOKAHEAD

        self.stem_w = np.ascontiguousarray(weights["stem_w"], dtype=np.float32)
        self.stem_b = np.ascontiguousarray(weights["stem_b"], dtype=np.float32)
        self.stem_ln_w = np.ascontiguousarray(weights["stem_ln_w"], dtype=np.float32)
        self.stem_ln_b = np.ascontiguousarray(weights["stem_ln_b"], dtype=np.float32)

        c_dim = int(self.stem_b.shape[0])
        self.blocks: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for i, dilation in enumerate(self.dilations):
            pw1_b = np.ascontiguousarray(weights[f"b{i}_pw1_b"], dtype=np.float32)
            h_dim = int(pw1_b.shape[0])
            self.blocks.append(
                (
                    dilation,
                    np.ascontiguousarray(weights[f"b{i}_dw_w"], dtype=np.float32),
                    np.ascontiguousarray(weights[f"b{i}_dw_b"], dtype=np.float32),
                    np.ascontiguousarray(weights[f"b{i}_ln_w"], dtype=np.float32),
                    np.ascontiguousarray(weights[f"b{i}_ln_b"], dtype=np.float32),
                    _dequantize_pw_array(weights, f"b{i}_pw1_w", (c_dim, h_dim)),
                    pw1_b,
                    _dequantize_pw_array(weights, f"b{i}_pw2_w", (h_dim, c_dim)),
                    np.ascontiguousarray(weights[f"b{i}_pw2_b"], dtype=np.float32),
                    np.ascontiguousarray(weights[f"b{i}_gamma"], dtype=np.float32),
                )
            )

        self.out_ln_w = np.ascontiguousarray(weights["out_ln_w"], dtype=np.float32)
        self.out_ln_b = np.ascontiguousarray(weights["out_ln_b"], dtype=np.float32)
        self.v15_w = np.ascontiguousarray(weights["v15_w"], dtype=np.float32)
        self.v15_b = np.ascontiguousarray(weights["v15_b"], dtype=np.float32)
        self.r9_w = np.ascontiguousarray(weights["r9_w"], dtype=np.float32)
        self.r9_b = np.ascontiguousarray(weights["r9_b"], dtype=np.float32)
        self.mc_w = np.ascontiguousarray(weights["mc_w"], dtype=np.float32)
        self.mc_b = np.ascontiguousarray(weights["mc_b"], dtype=np.float32)

        self.has_vocal_gate: bool = "vg_dilations" in weights
        if self.has_vocal_gate:
            self.vg_dilations = tuple(int(d) for d in np.asarray(weights["vg_dilations"]).reshape(-1))
            vg_la_arr = weights.get("vg_lookahead")
            self.vg_lookahead = int(np.asarray(vg_la_arr).item()) if vg_la_arr is not None else DEFAULT_LOOKAHEAD
            self.vg_stem_w = np.ascontiguousarray(weights["vg_stem_w"], dtype=np.float32)
            self.vg_stem_b = np.ascontiguousarray(weights["vg_stem_b"], dtype=np.float32)
            self.vg_stem_ln_w = np.ascontiguousarray(weights["vg_stem_ln_w"], dtype=np.float32)
            self.vg_stem_ln_b = np.ascontiguousarray(weights["vg_stem_ln_b"], dtype=np.float32)
            vg_c = int(self.vg_stem_b.shape[0])
            self.vg_blocks: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for i, d in enumerate(self.vg_dilations):
                pw1_b = np.ascontiguousarray(weights[f"vg_b{i}_pw1_b"], dtype=np.float32)
                vg_h = int(pw1_b.shape[0])
                self.vg_blocks.append(
                    (
                        d,
                        np.ascontiguousarray(weights[f"vg_b{i}_dw_w"], dtype=np.float32),
                        np.ascontiguousarray(weights[f"vg_b{i}_dw_b"], dtype=np.float32),
                        np.ascontiguousarray(weights[f"vg_b{i}_ln_w"], dtype=np.float32),
                        np.ascontiguousarray(weights[f"vg_b{i}_ln_b"], dtype=np.float32),
                        _dequantize_pw_array(weights, f"vg_b{i}_pw1_w", (vg_c, vg_h)),
                        pw1_b,
                        _dequantize_pw_array(weights, f"vg_b{i}_pw2_w", (vg_h, vg_c)),
                        np.ascontiguousarray(weights[f"vg_b{i}_pw2_b"], dtype=np.float32),
                        np.ascontiguousarray(weights[f"vg_b{i}_gamma"], dtype=np.float32),
                    )
                )
            self.vg_out_ln_w = np.ascontiguousarray(weights["vg_out_ln_w"], dtype=np.float32)
            self.vg_out_ln_b = np.ascontiguousarray(weights["vg_out_ln_b"], dtype=np.float32)
            self.vg_head_w = np.ascontiguousarray(weights["vg_head_w"], dtype=np.float32)
            self.vg_head_b = np.ascontiguousarray(weights["vg_head_b"], dtype=np.float32)

    @classmethod
    def from_npz(cls, path: str | Path) -> NumpyLipSyncModel:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Weight archive not found: {p}")
        with np.load(str(p), allow_pickle=False) as data:
            weights = {k: data[k] for k in data.files}
        return cls(weights)

    def forward(self, mel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run offline CausalConvNeXt forward pass on [T_10ms, 80] Mel frames."""
        arr = np.asarray(mel, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 or 2D [T, {N_MELS}], got {arr.shape}")
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != N_MELS:
            raise ValueError(f"Expected Mel shape [T, {N_MELS}], got {arr.shape}")

        if arr.shape[0] < 2:
            return (
                np.zeros((0, self.v15_b.shape[0]), dtype=np.float32),
                np.zeros((0, self.r9_b.shape[0]), dtype=np.float32),
                np.zeros((0, self.mc_b.shape[0]), dtype=np.float32),
            )

        la = self.lookahead_frames
        if la > 0:
            padded = np.pad(arr, ((0, la * 2), (0, 0)), mode="constant")
        else:
            padded = arr
        t_even = (padded.shape[0] // 2) * 2
        if t_even <= la * 2:
            return (
                np.zeros((0, self.v15_b.shape[0]), dtype=np.float32),
                np.zeros((0, self.r9_b.shape[0]), dtype=np.float32),
                np.zeros((0, self.mc_b.shape[0]), dtype=np.float32),
            )

        pair = np.ascontiguousarray(padded[:t_even].reshape(t_even // 2, N_MELS * 2))
        x = pair @ self.stem_w + self.stem_b
        x = _gelu_f32(_layer_norm_f32(x, self.stem_ln_w, self.stem_ln_b))

        t_steps = x.shape[0]
        for dilation, dw_w, dw_b, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma in self.blocks:
            k_len = dw_w.shape[0]
            pad_left = (k_len - 1) * dilation
            xp = np.pad(x, ((pad_left, 0), (0, 0)), mode="constant")
            h = xp[0:t_steps] * dw_w[0]
            for j in range(1, k_len):
                off = j * dilation
                h += xp[off : off + t_steps] * dw_w[j]
            h += dw_b
            h = _layer_norm_f32(h, ln_w, ln_b)
            h = _gelu_f32(h @ pw1_w + pw1_b)
            h = h @ pw2_w + pw2_b
            x = x + h * gamma

        feat = _layer_norm_f32(x[la:] if la > 0 else x, self.out_ln_w, self.out_ln_b)
        v15_logits = (feat @ self.v15_w + self.v15_b).astype(np.float32, copy=False)
        r9_logits = (feat @ self.r9_w + self.r9_b).astype(np.float32, copy=False)
        mouth_curves = _sigmoid_f32(feat @ self.mc_w + self.mc_b).astype(np.float32, copy=False)
        return v15_logits, r9_logits, mouth_curves

    def forward_vocal_gate(self, raw_mel: np.ndarray) -> np.ndarray | None:
        """Run optional causal VocalGate on raw fixed-norm [T_10ms, 80] Log-Mel -> 50 Hz vocal probs."""
        if not self.has_vocal_gate:
            return None
        arr = np.asarray(raw_mel, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != N_MELS:
            raise ValueError(f"Expected Mel shape [T, {N_MELS}], got {arr.shape}")
        if arr.shape[0] < 2:
            return np.zeros((0,), dtype=np.float32)

        la = self.vg_lookahead
        padded = np.pad(arr, ((0, la * 2), (0, 0)), mode="constant") if la > 0 else arr
        t_even = (padded.shape[0] // 2) * 2
        if t_even <= la * 2:
            return np.zeros((0,), dtype=np.float32)

        pair = np.ascontiguousarray(padded[:t_even].reshape(t_even // 2, N_MELS * 2))
        x = pair @ self.vg_stem_w + self.vg_stem_b
        x = _gelu_f32(_layer_norm_f32(x, self.vg_stem_ln_w, self.vg_stem_ln_b))

        t_steps = x.shape[0]
        for dilation, dw_w, dw_b, ln_w, ln_b, pw1_w, pw1_b, pw2_w, pw2_b, gamma in self.vg_blocks:
            k_len = dw_w.shape[0]
            pad_left = (k_len - 1) * dilation
            xp = np.pad(x, ((pad_left, 0), (0, 0)), mode="constant")
            h = xp[0:t_steps] * dw_w[0]
            for j in range(1, k_len):
                off = j * dilation
                h += xp[off : off + t_steps] * dw_w[j]
            h += dw_b
            h = _layer_norm_f32(h, ln_w, ln_b)
            h = _gelu_f32(h @ pw1_w + pw1_b)
            h = h @ pw2_w + pw2_b
            x = x + h * gamma

        feat = _layer_norm_f32(x[la:] if la > 0 else x, self.vg_out_ln_w, self.vg_out_ln_b)
        logits = (feat @ self.vg_head_w + self.vg_head_b).reshape(-1)
        return _sigmoid_f32(logits).astype(np.float32, copy=False)

    def __call__(self, mel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.forward(mel)


def load_wav_mono_np(path: str | Path) -> tuple[np.ndarray, int]:
    """Pure-Python/NumPy RIFF WAV decoder (PCM 8/16/24/32-bit, IEEE float32/64, EXTENSIBLE)."""
    raw = Path(path).read_bytes()
    if len(raw) < 12 or raw[0:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Unsupported or corrupt WAV file: {path}")

    pos = 12
    fmt_tag: int | None = None
    channels = 1
    sample_rate = SAMPLE_RATE
    bits_per_sample = 16
    data_chunk: bytes | None = None

    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        chunk_size = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        body_end = min(len(raw), body_start + chunk_size)
        if chunk_id == b"fmt ":
            if body_end - body_start < 16:
                raise ValueError(f"Truncated WAV fmt chunk: {path}")
            fmt_tag, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, body_start
            )
            if fmt_tag == 0xFFFE:
                if body_end - body_start < 40:
                    raise ValueError(f"Truncated WAVE_FORMAT_EXTENSIBLE chunk: {path}")
                subformat = raw[body_start + 24 : body_start + 40]
                if subformat == _GUID_PCM:
                    fmt_tag = 1
                elif subformat == _GUID_IEEE_FLOAT:
                    fmt_tag = 3
                else:
                    raise ValueError(f"Unsupported WAVE_FORMAT_EXTENSIBLE subformat in {path}")
        elif chunk_id == b"data":
            data_chunk = raw[body_start:body_end]
            if fmt_tag is not None:
                break
        pos = body_start + chunk_size + (chunk_size & 1)

    if fmt_tag is None or data_chunk is None:
        raise ValueError(f"Missing fmt or data chunk in WAV file: {path}")
    if channels < 1 or sample_rate < 1:
        raise ValueError(f"Invalid WAV header (channels={channels}, sample_rate={sample_rate}): {path}")

    bytes_per_sample = bits_per_sample // 8
    frame_bytes = bytes_per_sample * channels
    if bytes_per_sample < 1 or frame_bytes < 1:
        raise ValueError(f"Unsupported bits_per_sample={bits_per_sample} in {path}")

    n_frames = len(data_chunk) // frame_bytes
    if n_frames == 0:
        return np.zeros((0,), dtype=np.float32), int(sample_rate)
    trimmed = memoryview(data_chunk)[: n_frames * frame_bytes]

    if fmt_tag == 1:
        if bits_per_sample == 8:
            arr = (np.frombuffer(trimmed, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif bits_per_sample == 16:
            arr = np.frombuffer(trimmed, dtype="<i2").astype(np.float32) / 32768.0
        elif bits_per_sample == 24:
            b = np.frombuffer(trimmed, dtype=np.uint8).reshape(-1, 3)
            i32 = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            i32 = (i32 << 8) >> 8
            arr = i32.astype(np.float32) / 8388608.0
        elif bits_per_sample == 32:
            arr = np.frombuffer(trimmed, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM bit depth {bits_per_sample} in {path}")
    elif fmt_tag == 3:
        if bits_per_sample == 32:
            arr = np.frombuffer(trimmed, dtype="<f4").astype(np.float32)
        elif bits_per_sample == 64:
            arr = np.frombuffer(trimmed, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth {bits_per_sample} in {path}")
    else:
        raise ValueError(f"Unsupported WAV format tag {fmt_tag} (only PCM and IEEE float supported): {path}")

    if channels > 1:
        arr = arr.reshape(n_frames, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32), int(sample_rate)


def resample_audio_np(audio: np.ndarray, orig_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Anti-aliased Kaiser-windowed sinc resampler in pure NumPy (zero scipy)."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if orig_sr == target_sr or wav.size == 0:
        return wav.copy()
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError(f"Invalid sample rates: orig_sr={orig_sr}, target_sr={target_sr}")

    ratio = float(target_sr) / float(orig_sr)
    out_len = max(1, int(round(wav.shape[0] * ratio)))
    cutoff = min(1.0, ratio)
    half_width = 16
    scale = cutoff if cutoff < 1.0 else 1.0
    eff_half = int(math.ceil(half_width / scale))
    beta = 5.0
    kaiser_den = float(np.i0(beta))

    taps = np.arange(-eff_half, eff_half + 1, dtype=np.float64)
    padded = np.pad(wav.astype(np.float64), (eff_half, eff_half), mode="constant")
    out = np.empty(out_len, dtype=np.float32)
    chunk_size = 16384

    for start in range(0, out_len, chunk_size):
        end = min(out_len, start + chunk_size)
        pos = np.arange(start, end, dtype=np.float64) / ratio
        center = np.floor(pos).astype(np.int64)
        frac = pos - center  # [0, 1)
        dx = taps[None, :] - frac[:, None]  # [B, K]
        u = dx / float(eff_half)
        win = np.where(np.abs(u) <= 1.0, np.i0(beta * np.sqrt(np.maximum(0.0, 1.0 - u * u))) / kaiser_den, 0.0)
        kernel = np.sinc(dx * scale) * win
        k_sum = np.sum(kernel, axis=1, keepdims=True)
        kernel = np.where(np.abs(k_sum) > 1e-12, kernel / k_sum, kernel)
        idx = center[:, None] + taps[None, :].astype(np.int64) + eff_half
        idx = np.clip(idx, 0, padded.shape[0] - 1)
        out[start:end] = np.sum(padded[idx] * kernel, axis=1).astype(np.float32)

    return out


def load_wav_mono_16k_np(path: str | Path) -> tuple[np.ndarray, float]:
    """Load any PCM/float WAV as mono 16 kHz float32 waveform and return (audio, duration_s)."""
    wav, sr = load_wav_mono_np(path)
    duration = float(wav.shape[0]) / float(sr)
    if sr != SAMPLE_RATE and wav.size > 0:
        wav = resample_audio_np(wav, sr, SAMPLE_RATE)
    return wav, duration


def analyze_audio_np(
    model: NumpyLipSyncModel,
    wav_16k: np.ndarray,
    duration: float | None = None,
    *,
    denoise: DenoiseMode = "auto",
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
) -> AnalysisResult:
    """Run full pure-NumPy lip-sync pipeline on 16 kHz mono float audio."""
    wav = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
    dur = float(wav.shape[0]) / float(SAMPLE_RATE) if duration is None else float(duration)
    wav_norm = normalize_speech_rms(wav)
    robust = extract_robust_log_mel_np(wav_norm, denoise=denoise, norm="fixed", causal=True)
    if robust.mel.shape[0] < 2:
        return AnalysisResult(
            cues=[],
            viseme15_probs=np.zeros((0, 15), dtype=np.float32),
            rhubarb9_probs=np.zeros((0, 9), dtype=np.float32),
            mouth_curves=np.zeros((0, 3), dtype=np.float32),
            duration=dur,
            denoise_strength=robust.denoise_strength,
            clip_snr_db=robust.clip_snr_db,
            anime_cues=[],
            openness4_cues=[],
            openness3_cues=[],
        )

    rms_db = compute_frame_energy_db(wav_norm, frame_ms=20)
    v15_logits, r9_logits, curves = model.forward(robust.mel)
    n_frames = r9_logits.shape[0]
    soft_aligned = robust.soft_non_speech[:n_frames]
    hard_aligned = robust.hard_non_speech[:n_frames]
    r9_adj = apply_noise_aware_silence_prior(
        r9_logits,
        denoise_strength=robust.denoise_strength,
        soft_non_speech=soft_aligned,
    )
    v15_adj = apply_noise_aware_silence_prior(
        v15_logits,
        denoise_strength=robust.denoise_strength,
        soft_non_speech=soft_aligned,
    )
    v15_probs = _softmax(v15_adj).astype(np.float32)
    r9_probs = _softmax(r9_adj).astype(np.float32)
    rms_aligned = rms_db[:n_frames] if rms_db.size > 0 else None
    vg_closed = None
    if denoise != "off" and model.has_vocal_gate:
        raw_mel = robust.raw_mel if robust.raw_mel is not None else robust.mel
        vg_probs = model.forward_vocal_gate(raw_mel)
        if vg_probs is not None:
            vg_closed = compute_vocal_gate_closed(vg_probs[:n_frames])
    cues = decode_cues(
        r9_probs,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        audio_rms_db=rms_aligned,
        hard_non_speech=hard_aligned,
        vocal_gate_closed=vg_closed,
        denoise_strength=robust.denoise_strength,
        total_duration=dur,
    )
    anime_cues = decode_anime_cues(
        v15_probs,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        audio_rms_db=rms_aligned,
        hard_non_speech=hard_aligned,
        vocal_gate_closed=vg_closed,
        denoise_strength=robust.denoise_strength,
        total_duration=dur,
    )
    curves_aligned = curves[:n_frames]
    openness4_cues = decode_openness_cues(
        v15_probs,
        mouth_curves=curves_aligned,
        levels=4,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        audio_rms_db=rms_aligned,
        hard_non_speech=hard_aligned,
        vocal_gate_closed=vg_closed,
        denoise_strength=robust.denoise_strength,
        total_duration=dur,
    )
    openness3_cues = decode_openness_cues(
        v15_probs,
        mouth_curves=curves_aligned,
        levels=3,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
        audio_rms_db=rms_aligned,
        hard_non_speech=hard_aligned,
        vocal_gate_closed=vg_closed,
        denoise_strength=robust.denoise_strength,
        total_duration=dur,
    )
    return AnalysisResult(
        cues=cues,
        viseme15_probs=v15_probs,
        rhubarb9_probs=r9_probs,
        mouth_curves=curves_aligned,
        duration=dur,
        denoise_strength=robust.denoise_strength,
        clip_snr_db=robust.clip_snr_db,
        anime_cues=anime_cues,
        openness4_cues=openness4_cues,
        openness3_cues=openness3_cues,
    )


def analyze_wav_np(
    model: NumpyLipSyncModel,
    wav_path: str | Path,
    *,
    denoise: DenoiseMode = "auto",
    switch_penalty: float = DEFAULT_SWITCH_PENALTY,
    min_duration_ms: float = 40.0,
) -> AnalysisResult:
    """Load a WAV file and run pure-NumPy lip-sync analysis."""
    wav, duration = load_wav_mono_16k_np(wav_path)
    return analyze_audio_np(
        model,
        wav,
        duration,
        denoise=denoise,
        switch_penalty=switch_penalty,
        min_duration_ms=min_duration_ms,
    )
