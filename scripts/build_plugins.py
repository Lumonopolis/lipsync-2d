#!/usr/bin/env python3
"""Build self-contained universal (<2 MB Q4_g64 default) Blender 4.3-5.2+ and Krita 5.x plugin ZIPs.

Copies the pure-NumPy core modules verbatim from python/lipsync_2d/ and bundles
CausalConvNeXt weights (.npz; Q4_g64 default ~1.8 MB, or Q8_g64 / FP16) so neither
Blender nor Krita requires pip, onnxruntime, scipy, torch, or network downloads.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from lipsync_2d.numpy_infer import export_npz_weights

CORE_FILES = ("visemes.py", "features.py", "decode.py", "numpy_infer.py", "scores.py")
VERSION = "0.5.0"


def _resolve_or_build_npz(
    weights_arg: Path | None,
    repo_id: str,
    cache_dir: Path,
    quant: str = "fp16",
    vocal_gate_arg: Path | None = None,
) -> Path:
    out_name = f"lipsync_student_{quant}.npz"
    if weights_arg is not None:
        if not weights_arg.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_arg}")
        if weights_arg.suffix.lower() == ".npz" and vocal_gate_arg is None:
            return weights_arg
        out_npz = cache_dir / out_name
        return export_npz_weights(
            weights_arg,
            out_npz,
            dtype="float16",
            quant=quant,
            compressed=False,
            vocal_gate_path=vocal_gate_arg,
        )

    env_npz = os.environ.get("LIPSYNC_2D_NPZ")
    if env_npz and Path(env_npz).exists():
        return Path(env_npz)

    hf_npz_name: str | None = None
    if vocal_gate_arg is None:
        if quant in ("q4", "q4_g64"):
            hf_npz_name = "lipsync_student_q4.npz"
        elif quant == "fp16":
            hf_npz_name = "lipsync_student_fp16.npz"

    # Check local HF cache first before hitting network (prefer prebuilt VocalGate-embedded .npz)
    hf_root = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if hf_root.is_dir():
        if hf_npz_name is not None:
            for cand in sorted(hf_root.glob(f"*/{hf_npz_name}")):
                return cand
        for cand in sorted(hf_root.glob("*/onnx/lipsync_student_offline_fp16.onnx")):
            out_npz = cache_dir / out_name
            return export_npz_weights(
                cand, out_npz, dtype="float16", quant=quant, compressed=False, vocal_gate_path=vocal_gate_arg
            )

    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(repo_id=repo_id, filename="config.json", repo_type="model")
    except Exception:
        pass
    if hf_npz_name is not None:
        try:
            return Path(hf_hub_download(repo_id=repo_id, filename=hf_npz_name, repo_type="model"))
        except Exception:
            pass
    onnx_path = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename="onnx/lipsync_student_offline_fp16.onnx",
            repo_type="model",
        )
    )
    out_npz = cache_dir / out_name
    return export_npz_weights(
        onnx_path, out_npz, dtype="float16", quant=quant, compressed=False, vocal_gate_path=vocal_gate_arg
    )


def _copy_core_package(dst_core_dir: Path) -> None:
    dst_core_dir.mkdir(parents=True, exist_ok=True)
    (dst_core_dir / "__init__.py").write_text('"""Bundled pure-NumPy lipsync-2d core."""\n', encoding="utf-8")
    src_root = REPO_ROOT / "python" / "lipsync_2d"
    for name in CORE_FILES:
        shutil.copy2(src_root / name, dst_core_dir / name)


def _zip_directory(src_dir: Path, out_zip: Path, *, root_prefix: str = "") -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for path in sorted(src_dir.rglob("*")):
            if "__pycache__" in path.parts or path.suffix == ".pyc" or path.name == ".DS_Store":
                continue
            rel = path.relative_to(src_dir).as_posix()
            arcname = f"{root_prefix}/{rel}" if root_prefix else rel
            if path.is_dir():
                # Krita's PluginImporter requires explicit trailing-slash directory entries in ZIPs.
                zf.writestr(arcname.rstrip("/") + "/", b"")
            else:
                zf.write(path, arcname)
    return out_zip


def _find_blender_binary(explicit: str | None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() else None
    for cand in (
        shutil.which("blender"),
        "/Applications/Blender.app/Contents/MacOS/Blender",
    ):
        if cand and Path(cand).exists():
            return cand
    return None


def _bundled_weight_filename(npz_path: Path) -> str:
    """Return canonical bundled weight name matching the archive's actual quantization."""
    with zipfile.ZipFile(npz_path, "r") as zf:
        names = zf.namelist()
    if any("__q4.npy" in n for n in names):
        return "lipsync_student_q4.npz"
    if any("__q8.npy" in n for n in names):
        return "lipsync_student_q8.npz"
    return "lipsync_student_fp16.npz"


def build_blender_zip(
    npz_path: Path,
    out_dir: Path,
    *,
    version: str = VERSION,
    blender_bin: str | None = None,
) -> Path:
    src_plugin = REPO_ROOT / "plugins" / "blender-lipsync-2d"
    out_zip = out_dir / f"blender-lipsync-2d-v{version}.zip"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lipsync_blender_stage_") as td:
        stage = Path(td) / "lipsync_2d"
        shutil.copytree(
            src_plugin,
            stage,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
        )
        _copy_core_package(stage / "core")
        (stage / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz_path, stage / "weights" / _bundled_weight_filename(npz_path))

        blender = _find_blender_binary(blender_bin)
        if blender:
            if out_zip.exists():
                out_zip.unlink()
            cmd = [
                blender,
                "--command",
                "extension",
                "build",
                "--source-dir",
                str(stage),
                "--output-filepath",
                str(out_zip),
            ]
            subprocess.run(cmd, check=True)
            # Re-pack at maximum deflate level if Blender built uncompressed/default level,
            # keeping the exact manifest & archive paths Blender validated.
            with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tf:
                repacked = Path(tf.name)
            try:
                with zipfile.ZipFile(out_zip, "r") as zin, zipfile.ZipFile(
                    repacked, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
                ) as zout:
                    for info in zin.infolist():
                        zout.writestr(info.filename, zin.read(info.filename))
                shutil.move(str(repacked), str(out_zip))
                os.chmod(out_zip, 0o644)
            finally:
                if repacked.exists():
                    repacked.unlink()
        else:
            _zip_directory(stage, out_zip, root_prefix="")

    return out_zip


def compile_krita_native_lib(dst_dir: Path) -> Path | None:
    """Compile plugins/krita-lipsync-2d/csrc/lipsync2d_native.c for the host platform."""
    src = REPO_ROOT / "plugins" / "krita-lipsync-2d" / "csrc" / "lipsync2d_native.c"
    if not src.exists():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    sys_name = platform.system().lower()
    machine = platform.machine().lower()

    if sys_name == "darwin":
        cc = shutil.which("clang")
        if not cc:
            return None
        out = dst_dir / "liblipsync2d.dylib"
        cmd = [
            cc, "-O3", "-std=c11", "-fPIC", "-shared",
            "-mmacosx-version-min=11.0",
            "-arch", "arm64", "-arch", "x86_64",
            "-framework", "Accelerate",
            str(src), "-o", str(out), "-lm",
        ]
        subprocess.run(cmd, check=True)
        return out

    if sys_name == "windows":
        out = dst_dir / "lipsync2d.dll"
        if shutil.which("cl"):
            subprocess.run(["cl", "/O2", "/std:c11", "/LD", str(src), f"/Fe:{out}"], check=True)
            return out
        cc = shutil.which("clang") or shutil.which("gcc")
        if cc:
            subprocess.run([cc, "-O3", "-std=c11", "-shared", str(src), "-o", str(out), "-lm"], check=True)
            return out
        return None

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    out = dst_dir / f"liblipsync2d_{machine}.so"
    subprocess.run([cc, "-O3", "-std=c11", "-fPIC", "-shared", str(src), "-o", str(out), "-lm"], check=True)
    return out


def build_krita_zip(
    npz_path: Path,
    out_dir: Path,
    *,
    version: str = VERSION,
    native_libs_dir: Path | None = None,
) -> Path:
    src_plugin = REPO_ROOT / "plugins" / "krita-lipsync-2d"
    out_zip = out_dir / f"krita-lipsync-2d-v{version}.zip"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lipsync_krita_stage_") as td:
        stage = Path(td) / "stage"
        shutil.copytree(
            src_plugin,
            stage,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "csrc"),
        )
        pkg_dir = stage / "krita_lipsync_2d"
        _copy_core_package(pkg_dir / "core")
        (pkg_dir / "weights").mkdir(parents=True, exist_ok=True)
        shutil.copy2(npz_path, pkg_dir / "weights" / _bundled_weight_filename(npz_path))

        native_dir = pkg_dir / "native"
        native_dir.mkdir(parents=True, exist_ok=True)
        copied_any = False
        if native_libs_dir is not None and native_libs_dir.is_dir():
            for lib_file in sorted(native_libs_dir.iterdir()):
                if lib_file.is_file() and lib_file.suffix in (".dylib", ".so", ".dll"):
                    shutil.copy2(lib_file, native_dir / lib_file.name)
                    copied_any = True
        if not copied_any:
            compile_krita_native_lib(native_dir)

        _zip_directory(stage, out_zip)

    return out_zip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build universal Blender and Krita LipSync 2D plugin ZIPs.")
    parser.add_argument("--weights", type=Path, default=None, help="Path to .npz, .onnx, or .pt weights")
    parser.add_argument("--vocal-gate", type=Path, default=None, help="Optional VocalGate .pt/.npz weights to bundle")
    parser.add_argument("--quant", choices=("fp16", "q8", "q4"), default="q4", help="Bundled weight precision (q4 ~1.8 MB default, q8 ~3.4 MB, fp16 ~6.4 MB)")
    parser.add_argument("--repo-id", type=str, default="Lumonopolis/lipsync-2d")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--version", type=str, default=VERSION)
    parser.add_argument("--blender-bin", type=str, default=None)
    parser.add_argument("--native-libs-dir", type=Path, default=None, help="Directory of prebuilt cross-platform native libs for Krita ZIP")
    parser.add_argument("--blender", action="store_true", help="Build Blender extension ZIP only")
    parser.add_argument("--krita", action="store_true", help="Build Krita docker ZIP only")
    args = parser.parse_args(argv)

    do_blender = args.blender or (not args.blender and not args.krita)
    do_krita = args.krita or (not args.blender and not args.krita)

    with tempfile.TemporaryDirectory(prefix="lipsync_npz_") as td:
        npz_path = _resolve_or_build_npz(
            args.weights, args.repo_id, Path(td), quant=args.quant, vocal_gate_arg=args.vocal_gate
        )
        if do_blender:
            bz = build_blender_zip(npz_path, args.out_dir, version=args.version, blender_bin=args.blender_bin)
            print(f"BUILT BLENDER: {bz} ({bz.stat().st_size / 1e6:.2f} MB / {bz.stat().st_size / (1024*1024):.2f} MiB)")
        if do_krita:
            kz = build_krita_zip(npz_path, args.out_dir, version=args.version, native_libs_dir=args.native_libs_dir)
            print(f"BUILT KRITA:   {kz} ({kz.stat().st_size / 1e6:.2f} MB / {kz.stat().st_size / (1024*1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
