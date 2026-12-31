"""Rhubarb-compatible CLI entrypoint (single-file + batch folder mode) for lipsync-2d."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from lipsync_2d.decode import (
    DEFAULT_SWITCH_PENALTY,
    apply_noise_aware_silence_prior,
    compute_vocal_gate_closed,
    decode_anime_cues,
    decode_cues,
    decode_openness_cues,
)
from lipsync_2d.numpy_infer import NumpyLipSyncModel, load_wav_mono_16k_np
from lipsync_2d.performance import (
    PerformanceConfig,
    export_performance_aviutl2_object,
    export_performance_blender_py,
    export_performance_motion3_json,
    load_score_performance,
)
from lipsync_2d.scores import SCORE_EXTENSIONS, is_score_file, load_score_file
from lipsync_2d.exporters import (
    export_after_effects_jsx,
    export_blender_py,
    export_godot_tres,
    export_live2d_json,
    export_live2d_motion3_json,
    export_moho_dat,
    export_psdtoolkit_lab,
    export_rhubarb_json,
    export_rhubarb_tsv,
    export_rhubarb_xml,
    export_spine_json,
    export_unity_anim,
)
from lipsync_2d.features import (
    SAMPLE_RATE,
    DenoiseMode,
    compute_frame_energy_db,
    extract_robust_log_mel_np,
    normalize_speech_rms,
)

SUPPORTED_FORMATS: tuple[str, ...] = (
    "json",
    "tsv",
    "xml",
    "dat",
    "ae",
    "spine",
    "unity",
    "live2d",
    "motion3",
    "lab",
    "godot",
    "blender",
)

FORMAT_EXTENSIONS: dict[str, str] = {
    "json": ".json",
    "tsv": ".tsv",
    "xml": ".xml",
    "dat": ".dat",
    "ae": ".jsx",
    "spine": "_spine.json",
    "unity": ".anim",
    "live2d": "_live2d.json",
    "motion3": ".motion3.json",
    "lab": ".lab",
    "godot": ".tres",
    "blender": "_blender.py",
}


def _emit_machine_event(enabled: bool, event_type: str, **fields: object) -> None:
    if not enabled:
        return
    # Exact Rhubarb --machineReadable format parsed by OpenToonz/Tahoma2D autolipsyncpopup.cpp:
    # { "type": "progress", "value": 0.50 } / { "type": "success" } / { "type": "failure", "reason": "..." }
    parts = [f'"type": {json.dumps(event_type)}']
    for k, v in fields.items():
        if isinstance(v, float):
            parts.append(f'{json.dumps(k)}: {v:.2f}')
        else:
            parts.append(f'{json.dumps(k)}: {json.dumps(v)}')
    sys.stderr.write("{ " + ", ".join(parts) + " }\n")
    sys.stderr.flush()


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def load_wav_mono_16k(path: str | Path) -> tuple[np.ndarray, float]:
    """Load a WAV file as float32 mono 16 kHz waveform and return (audio, duration_s)."""
    try:
        from scipy.io import wavfile
        from scipy.signal import resample_poly

        sr, data = wavfile.read(str(path))
        arr = np.asarray(data)
        if arr.dtype == np.uint8:
            wav = (arr.astype(np.float32) - 128.0) / 128.0
        elif np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            scale = float(max(abs(info.min), info.max))
            wav = arr.astype(np.float32) / scale
        else:
            wav = arr.astype(np.float32)

        if wav.ndim == 2:
            wav = wav.mean(axis=1, dtype=np.float32)

        duration = float(wav.shape[0]) / float(sr)
        if sr != SAMPLE_RATE:
            g = int(np.gcd(sr, SAMPLE_RATE))
            wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
        return wav, duration
    except (ImportError, ValueError):
        return load_wav_mono_16k_np(path)


def _load_model_runner(model_path: str | Path):
    """Load a pure-NumPy .npz, ONNX, or PyTorch model once and return (mel -> (v15, r9, curves))."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    if path.suffix.lower() == ".npz":
        return NumpyLipSyncModel.from_npz(path)

    if path.suffix.lower() == ".onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

        def _run_onnx(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            v15_logits, r9_logits, curves = session.run(None, {"mel": mel[None, :, :].astype(np.float32)})
            return v15_logits[0], r9_logits[0], curves[0]

        return _run_onnx

    if path.suffix.lower() in (".pt", ".pth"):
        import torch
        from lipsync_2d.model import LipSyncStudent, ModelConfig

        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        cfg = ModelConfig(**ckpt["config"]) if isinstance(ckpt, dict) and "config" in ckpt else ModelConfig()
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model = LipSyncStudent(cfg).eval()
        model.load_state_dict(state)

        def _run_torch(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            with torch.no_grad():
                v15_logits, r9_logits, curves = model(torch.from_numpy(mel[None, :, :].astype(np.float32)))
            return v15_logits[0].numpy(), r9_logits[0].numpy(), curves[0].numpy()

        return _run_torch

    raise ValueError(f"Unsupported model extension {path.suffix!r}; expected .npz, .onnx, .pt, or .pth")


def run_inference(
    model_path: str | Path,
    mel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run offline ONNX or PyTorch checkpoint inference on [T_10ms, 80] Mel frames."""
    runner = _load_model_runner(model_path)
    v15_logits, r9_logits, curves = runner(mel)
    return _softmax(v15_logits), _softmax(r9_logits), curves


def resolve_model_path(model_arg: Path | None, repo_id: str, variant: str = "fp16") -> Path:
    """Resolve explicit --model path, LIPSYNC_2D_MODEL env var, or auto-download from HF Hub."""
    if model_arg is not None:
        return model_arg
    env_path = os.environ.get("LIPSYNC_2D_MODEL")
    if env_path:
        return Path(env_path)
    filename = f"onnx/lipsync_student_offline_{variant}.onnx"
    try:
        from huggingface_hub import hf_hub_download

        try:
            hf_hub_download(repo_id=repo_id, filename="config.json", repo_type="model")
        except Exception:
            pass
        downloaded = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="model")
        return Path(downloaded)
    except Exception as exc:
        raise FileNotFoundError(
            f"No --model specified and auto-download of {repo_id}/{filename} failed ({exc}). "
            "Pass --model path/to/lipsync_student_offline_fp16.onnx or set LIPSYNC_2D_MODEL."
        ) from exc


def _normalize_mouth_set(raw: str) -> str:
    if raw == "kuchipaku":
        return "openness4"
    if raw == "kuchipaku3":
        return "openness3"
    return raw


def _format_output(
    fmt: str,
    cues,
    v15_probs: np.ndarray,
    r9_probs: np.ndarray,
    curves: np.ndarray,
    sound_name: str,
    duration: float,
    fps: float,
    dat_preston_blair: bool,
    mouth_set: str = "rhubarb",
    live2d_vowels: bool = False,
    anime_cues=None,
    openness_cues=None,
) -> str:
    stem = Path(sound_name).stem or "lipsync"
    eff_set = _normalize_mouth_set(mouth_set)
    eff_anime = anime_cues if anime_cues is not None else cues
    eff_cues = (
        openness_cues
        if eff_set in ("openness4", "openness3") and openness_cues is not None
        else (eff_anime if eff_set == "anime" and fmt in ("dat", "ae") else cues)
    )
    if fmt == "json":
        return export_rhubarb_json(eff_cues if eff_set in ("openness4", "openness3") else cues, sound_name, duration)
    if fmt == "tsv":
        return export_rhubarb_tsv(eff_cues if eff_set in ("openness4", "openness3") else cues)
    if fmt == "xml":
        return export_rhubarb_xml(eff_cues if eff_set in ("openness4", "openness3") else cues, sound_name, duration)
    if fmt == "dat":
        return export_moho_dat(
            eff_cues,
            fps=fps,
            use_preston_blair=dat_preston_blair,
            mouth_set=eff_set,
        )
    if fmt == "ae":
        return export_after_effects_jsx(
            eff_cues,
            fps=fps,
            mouth_set=eff_set,
        )
    if fmt == "spine":
        return export_spine_json(cues, animation_name=stem)
    if fmt == "unity":
        return export_unity_anim(cues, mouth_curves=curves, fps=fps, clip_name=stem)
    if fmt == "live2d":
        return export_live2d_json(v15_probs, r9_probs, curves)
    if fmt == "motion3":
        return export_live2d_motion3_json(
            v15_probs,
            curves,
            cues=cues,
            fps=fps,
            include_vowel_params=live2d_vowels,
        )
    if fmt == "lab":
        return export_psdtoolkit_lab(eff_anime)
    if fmt == "godot":
        return export_godot_tres(cues, mouth_curves=curves, anim_name=stem)
    if fmt == "blender":
        return export_blender_py(cues, viseme15_probs=v15_probs, mouth_curves=curves, fps=fps)
    raise ValueError(f"Unsupported format: {fmt}")


def _analyze_wav(
    runner,
    wav_path: Path,
    denoise: DenoiseMode,
    switch_penalty: float,
    min_duration_ms: float,
):
    wav, duration = load_wav_mono_16k(wav_path)
    wav_norm = normalize_speech_rms(wav)
    robust = extract_robust_log_mel_np(wav_norm, denoise=denoise, norm="fixed", causal=True)
    if robust.mel.shape[0] < 2:
        empty_v15 = np.zeros((0, 15), dtype=np.float32)
        empty_r9 = np.zeros((0, 9), dtype=np.float32)
        empty_curves = np.zeros((0, 3), dtype=np.float32)
        return [], empty_v15, empty_r9, empty_curves, duration, robust, None, None

    rms_db = compute_frame_energy_db(wav_norm, frame_ms=20)
    v15_logits, r9_logits, curves = runner(robust.mel)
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
    v15_probs = _softmax(v15_adj)
    r9_probs = _softmax(r9_adj)
    rms_aligned = rms_db[:n_frames] if rms_db.size > 0 else None
    vg_closed = None
    if denoise != "off" and isinstance(runner, NumpyLipSyncModel) and runner.has_vocal_gate:
        raw_mel = robust.raw_mel if robust.raw_mel is not None else robust.mel
        vg_probs = runner.forward_vocal_gate(raw_mel)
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
        total_duration=duration,
    )
    return cues, v15_probs, r9_probs, curves[:n_frames], duration, robust, rms_aligned, vg_closed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipsync-2d",
        description="Real-time multilingual 2D lip-sync and vocal-synth score converter (or 'lipsync-2d batch ...').",
    )
    parser.add_argument(
        "input_wav",
        type=Path,
        help="Input audio (.wav) or vocal-synth score (.ustx, .svp, .ust, .vsqx, .lab)",
    )
    parser.add_argument(
        "-f",
        "--exportFormat",
        dest="export_format",
        choices=SUPPORTED_FORMATS,
        default="json",
        help="Output format (json, tsv, xml, dat, ae, spine, unity, live2d, motion3, lab, godot, blender)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output file path (default: stdout)")
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Path to .npz, .onnx, or .pt student model (omit to auto-download from Hugging Face Hub)",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=os.environ.get("LIPSYNC_2D_HF_REPO", "Lumonopolis/lipsync-2d"),
        help="Hugging Face model repo ID for auto-download when --model is omitted",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16", "int8", "fp32"),
        default="fp16",
        help="Model precision to auto-download when --model is omitted",
    )
    parser.add_argument(
        "--denoise",
        choices=("auto", "on", "off"),
        default="auto",
        help="Adaptive speech-band BGM/noise suppression (default: auto)",
    )
    parser.add_argument("--switch-penalty", type=float, default=DEFAULT_SWITCH_PENALTY, help="Viterbi transition switch penalty")
    parser.add_argument("--min-duration-ms", type=float, default=40.0, help="Minimum non-plosive cue duration (ms)")
    parser.add_argument(
        "--fps",
        "--datFrameRate",
        dest="fps",
        type=float,
        default=24.0,
        help="Target scene FPS for DAT/AE/Unity/Live2D/Blender exports",
    )
    parser.add_argument(
        "--dat-preston-blair",
        "--datUsePrestonBlair",
        dest="dat_preston_blair",
        action="store_true",
        help="Use Preston Blair phoneme names (rest, MBP, etc, E, AI, O, U, FV, L) for Moho/OpenToonz .dat export",
    )
    parser.add_argument(
        "--mouth-set",
        choices=("rhubarb", "anime", "openness4", "openness3", "kuchipaku", "kuchipaku3"),
        default="rhubarb",
        help="Mouth preset: rhubarb (X, A-H), anime (N, a-o), openness4/kuchipaku (closed/small/mid/open), or openness3/kuchipaku3 (closed/half/open)",
    )
    parser.add_argument(
        "--live2d-vowels",
        action="store_true",
        help="Include 5-vowel ParamA/ParamI/ParamU/ParamE/ParamO curves in -f motion3 output",
    )
    parser.add_argument(
        "--track",
        type=str,
        default=None,
        help="Track index or name for multi-track vocal-synth scores (.ustx, .svp, .vsqx)",
    )
    parser.add_argument(
        "--machineReadable",
        dest="machine_readable",
        action="store_true",
        help="Emit Rhubarb-compatible JSON progress events on stderr (OpenToonz / Tahoma2D drop-in)",
    )
    # Rhubarb CLI compatibility options accepted cleanly for drop-in use in OpenToonz / Tahoma2D
    parser.add_argument("-d", "--dialogFile", dest="dialog_file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--extendedShapes", dest="extended_shapes", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("-r", "--recognizer", dest="recognizer", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def build_batch_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipsync-2d batch",
        description="Batch-process a folder of WAV audio and/or vocal-synth score files.",
    )
    parser.add_argument("input_dir", type=Path, help="Input directory containing .wav or vocal-synth score files")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="Output directory for exported files")
    parser.add_argument(
        "-f",
        "--exportFormat",
        dest="export_format",
        choices=(*SUPPORTED_FORMATS, "all"),
        default="json",
        help="Export format or 'all' to emit every supported format per file",
    )
    parser.add_argument("-m", "--model", type=Path, default=None, help="Path to .npz, .onnx, or .pt model")
    parser.add_argument(
        "--repo-id",
        type=str,
        default=os.environ.get("LIPSYNC_2D_HF_REPO", "Lumonopolis/lipsync-2d"),
    )
    parser.add_argument("--precision", choices=("fp16", "int8", "fp32"), default="fp16")
    parser.add_argument("--denoise", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--switch-penalty", type=float, default=DEFAULT_SWITCH_PENALTY)
    parser.add_argument("--min-duration-ms", type=float, default=40.0)
    parser.add_argument("--fps", "--datFrameRate", dest="fps", type=float, default=24.0)
    parser.add_argument("--dat-preston-blair", "--datUsePrestonBlair", dest="dat_preston_blair", action="store_true")
    parser.add_argument(
        "--mouth-set",
        choices=("rhubarb", "anime", "openness4", "openness3", "kuchipaku", "kuchipaku3"),
        default="rhubarb",
    )
    parser.add_argument("--live2d-vowels", action="store_true")
    parser.add_argument("--track", type=str, default=None)
    parser.add_argument("--recursive", action="store_true", help="Scan subdirectories recursively")
    return parser


def _run_batch(argv: list[str]) -> int:
    parser = build_batch_parser()
    args = parser.parse_args(argv)
    if not args.input_dir.is_dir():
        print(f"Error: input directory not found: {args.input_dir}", file=sys.stderr)
        return 2

    root_resolved = args.input_dir.resolve()
    candidates = args.input_dir.rglob("*") if args.recursive else args.input_dir.iterdir()
    allowed_exts = {".wav", *SCORE_EXTENSIONS}
    input_files = sorted(
        p
        for p in candidates
        if p.is_file() and p.suffix.lower() in allowed_exts and p.resolve().is_relative_to(root_resolved)
    )
    if not input_files:
        print(f"Error: no .wav or vocal score files found in {args.input_dir}", file=sys.stderr)
        return 2

    formats = list(SUPPORTED_FORMATS) if args.export_format == "all" else [args.export_format]
    needs_model = any(not is_score_file(p) for p in input_files)
    runner = None
    if needs_model:
        try:
            model_path = resolve_model_path(args.model, args.repo_id, args.precision)
            runner = _load_model_runner(model_path)
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_items: list[dict[str, object]] = []
    t_batch = time.perf_counter()
    failures = 0

    for src_path in input_files:
        rel = src_path.relative_to(args.input_dir)
        out_base_dir = args.output_dir / rel.parent
        out_base_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            if is_score_file(src_path):
                tl = load_score_file(src_path, track=args.track)
                cues, v15_probs, r9_probs, curves, duration = (
                    tl.cues,
                    tl.viseme15_probs,
                    tl.rhubarb9_probs,
                    tl.mouth_curves,
                    tl.duration,
                )
                denoise_strength = 0.0
                clip_snr_db = 0.0
                rms_aligned = None
                hard_aligned = None
                vg_closed = None
            else:
                cues, v15_probs, r9_probs, curves, duration, robust, rms_aligned, vg_closed = _analyze_wav(
                    runner,
                    src_path,
                    denoise=args.denoise,
                    switch_penalty=args.switch_penalty,
                    min_duration_ms=args.min_duration_ms,
                )
                denoise_strength = robust.denoise_strength
                clip_snr_db = robust.clip_snr_db
                hard_aligned = robust.hard_non_speech[: len(v15_probs)]
            eff_mouth_set = _normalize_mouth_set(args.mouth_set)
            anime_cues = None
            if (eff_mouth_set == "anime" or "lab" in formats) and len(v15_probs) > 0 and not is_score_file(src_path):
                anime_cues = decode_anime_cues(
                    v15_probs,
                    switch_penalty=args.switch_penalty,
                    min_duration_ms=args.min_duration_ms,
                    audio_rms_db=rms_aligned,
                    hard_non_speech=hard_aligned,
                    vocal_gate_closed=vg_closed,
                    denoise_strength=denoise_strength,
                    total_duration=duration,
                )
            openness_cues = None
            if eff_mouth_set in ("openness4", "openness3") and len(v15_probs) > 0:
                openness_cues = decode_openness_cues(
                    v15_probs,
                    mouth_curves=curves,
                    levels=4 if eff_mouth_set == "openness4" else 3,
                    switch_penalty=args.switch_penalty,
                    min_duration_ms=args.min_duration_ms,
                    audio_rms_db=rms_aligned,
                    hard_non_speech=hard_aligned,
                    vocal_gate_closed=vg_closed,
                    denoise_strength=denoise_strength,
                    total_duration=duration,
                )
            written: list[str] = []
            for fmt in formats:
                text = _format_output(
                    fmt,
                    cues,
                    v15_probs,
                    r9_probs,
                    curves,
                    src_path.name,
                    duration,
                    args.fps,
                    args.dat_preston_blair,
                    mouth_set=eff_mouth_set,
                    live2d_vowels=args.live2d_vowels,
                    anime_cues=anime_cues,
                    openness_cues=openness_cues,
                )
                out_path = out_base_dir / f"{src_path.stem}{FORMAT_EXTENSIONS[fmt]}"
                out_path.write_text(text, encoding="utf-8")
                written.append(str(out_path.relative_to(args.output_dir)))
            report_items.append(
                {
                    "input": str(rel),
                    "status": "ok",
                    "duration_s": round(duration, 4),
                    "cues": len(cues),
                    "denoise_strength": round(denoise_strength, 3),
                    "clip_snr_db": round(clip_snr_db, 2),
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "outputs": written,
                }
            )
        except Exception as exc:
            failures += 1
            report_items.append({"input": str(rel), "status": "error", "error": str(exc)})

    report = {
        "input_dir": str(args.input_dir),
        "output_dir": str(args.output_dir),
        "formats": formats,
        "denoise": args.denoise,
        "fps": args.fps,
        "total_files": len(input_files),
        "succeeded": len(input_files) - failures,
        "failed": failures,
        "total_elapsed_ms": round((time.perf_counter() - t_batch) * 1000.0, 2),
        "files": report_items,
    }
    (args.output_dir / "batch_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0 if failures == 0 else 1


def build_perf_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipsync-2d perf",
        description="Export full vocal-synth score performance curves (.svp / .ustx) to Live2D, Blender 5.2, or AviUtl2.",
    )
    parser.add_argument("input_score", type=Path, help="Input vocal-synth score (.svp, .ustx, .ust, .vsqx, .lab)")
    parser.add_argument(
        "-f",
        "--exportFormat",
        dest="export_format",
        choices=("motion3", "blender", "aviutl2"),
        default="motion3",
        help="Output format (motion3, blender, aviutl2)",
    )
    parser.add_argument("-o", "--output", type=Path, default=None, help="Output file path (default: stdout)")
    parser.add_argument("--fps", type=float, default=30.0, help="Target scene FPS (default: 30)")
    parser.add_argument("--track", type=str, default=None, help="Track index or name for multi-track scores")
    parser.add_argument("--intensity", type=float, default=1.0, help="Expression amplitude multiplier (default: 1.0)")
    parser.add_argument("--object-name", type=str, default="CharacterHead", help="Target Blender object name")
    parser.add_argument("--apply-transform", action="store_true", help="Also key Blender rotation_euler X/Y")
    parser.add_argument("--linear", action="store_true", help="Use Linear segments instead of Bezier in motion3")
    return parser


def _run_perf(argv: list[str]) -> int:
    parser = build_perf_parser()
    args = parser.parse_args(argv)
    if not args.input_score.exists():
        print(f"Error: input score not found: {args.input_score}", file=sys.stderr)
        return 2
    try:
        cfg = PerformanceConfig(intensity=float(args.intensity))
        perf = load_score_performance(args.input_score, track=args.track, config=cfg)
        if args.export_format == "motion3":
            text = export_performance_motion3_json(perf, fps=args.fps, use_bezier=not args.linear)
        elif args.export_format == "blender":
            text = export_performance_blender_py(
                perf,
                fps=args.fps,
                object_name=args.object_name,
                apply_transform=bool(args.apply_transform),
            )
        else:
            text = export_performance_aviutl2_object(perf, fps=args.fps)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "batch":
        return _run_batch(raw_argv[1:])
    if raw_argv and raw_argv[0] == "perf":
        return _run_perf(raw_argv[1:])

    parser = build_parser()
    args = parser.parse_args(raw_argv)

    if not args.input_wav.exists():
        msg = f"Input file not found: {args.input_wav}"
        _emit_machine_event(args.machine_readable, "failure", reason=msg)
        if not args.machine_readable:
            print(f"Error: {msg}", file=sys.stderr)
        return 2

    try:
        _emit_machine_event(args.machine_readable, "progress", value=0.0)
        if is_score_file(args.input_wav):
            tl = load_score_file(args.input_wav, track=args.track)
            _emit_machine_event(args.machine_readable, "progress", value=0.6)
            cues, v15_probs, r9_probs, curves, duration = (
                tl.cues,
                tl.viseme15_probs,
                tl.rhubarb9_probs,
                tl.mouth_curves,
                tl.duration,
            )
            denoise_strength = 0.0
            rms_aligned = None
            hard_aligned = None
            vg_closed = None
        else:
            model_path = resolve_model_path(args.model, args.repo_id, args.precision)
            runner = _load_model_runner(model_path)
            _emit_machine_event(args.machine_readable, "progress", value=0.25)
            cues, v15_probs, r9_probs, curves, duration, robust, rms_aligned, vg_closed = _analyze_wav(
                runner,
                args.input_wav,
                denoise=args.denoise,
                switch_penalty=args.switch_penalty,
                min_duration_ms=args.min_duration_ms,
            )
            denoise_strength = robust.denoise_strength
            hard_aligned = robust.hard_non_speech[: len(v15_probs)]
            _emit_machine_event(args.machine_readable, "progress", value=0.85)
        eff_mouth_set = _normalize_mouth_set(args.mouth_set)
        anime_cues = None
        if (eff_mouth_set == "anime" or args.export_format == "lab") and len(v15_probs) > 0 and not is_score_file(args.input_wav):
            anime_cues = decode_anime_cues(
                v15_probs,
                switch_penalty=args.switch_penalty,
                min_duration_ms=args.min_duration_ms,
                audio_rms_db=rms_aligned,
                hard_non_speech=hard_aligned,
                vocal_gate_closed=vg_closed,
                denoise_strength=denoise_strength,
                total_duration=duration,
            )
        openness_cues = None
        if eff_mouth_set in ("openness4", "openness3") and len(v15_probs) > 0:
            openness_cues = decode_openness_cues(
                v15_probs,
                mouth_curves=curves,
                levels=4 if eff_mouth_set == "openness4" else 3,
                switch_penalty=args.switch_penalty,
                min_duration_ms=args.min_duration_ms,
                audio_rms_db=rms_aligned,
                hard_non_speech=hard_aligned,
                vocal_gate_closed=vg_closed,
                denoise_strength=denoise_strength,
                total_duration=duration,
            )
        text = _format_output(
            args.export_format,
            cues,
            v15_probs,
            r9_probs,
            curves,
            args.input_wav.name,
            duration,
            args.fps,
            args.dat_preston_blair,
            mouth_set=eff_mouth_set,
            live2d_vowels=args.live2d_vowels,
            anime_cues=anime_cues,
            openness_cues=openness_cues,
        )

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        _emit_machine_event(args.machine_readable, "progress", value=1.0)
        _emit_machine_event(args.machine_readable, "success")
    except Exception as exc:
        _emit_machine_event(args.machine_readable, "failure", reason=str(exc))
        if not args.machine_readable:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
