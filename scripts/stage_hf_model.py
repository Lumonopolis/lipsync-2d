#!/usr/bin/env python3
"""Assemble and verify a local Hugging Face Hub upload folder for Lumonopolis/lipsync-2d."""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_WEIGHT_FILES = (
    "lipsync_student_q4.ls2d",
    "lipsync_student_q8.ls2d",
    "lipsync_student_fp16.ls2d",
    "lipsync_student_q4.npz",
    "lipsync_student_fp16.npz",
    "onnx/lipsync_student_offline_fp16.onnx",
    "onnx/lipsync_student_offline_int8.onnx",
    "onnx/lipsync_student_offline_fp32.onnx",
    "onnx/lipsync_student_streaming_fp16.onnx",
    "onnx/lipsync_student_streaming_int8.onnx",
    "onnx/lipsync_student_streaming_fp32.onnx",
)

OPTIONAL_ARTIFACT_FILES = (
    "eval_report_v05.json",
)

REQUIRED_ROOT_FILES = (
    "README.md",
    "config.json",
    "LICENSE",
    "BENCHMARKS.md",
)


def _assert_onnx_library_card(card_text: str) -> None:
    m = re.match(r"^---\n(.*?)\n---\n", card_text, flags=re.DOTALL)
    if not m or not re.search(r"^library_name:\s*onnx\s*$", m.group(1), flags=re.MULTILINE):
        raise ValueError("MODEL_CARD.md YAML frontmatter must declare 'library_name: onnx'")


def stage_hf_model(artifacts_dir: Path, out_dir: Path, *, repo_root: Path = REPO_ROOT) -> list[str]:
    """Copy verified card, root config.json, docs, and weights into a clean local HF upload directory."""
    model_card = repo_root / "MODEL_CARD.md"
    card_text = model_card.read_text(encoding="utf-8")
    _assert_onnx_library_card(card_text)

    cfg_src = artifacts_dir / "config.json"
    if not cfg_src.is_file():
        cfg_src = repo_root / "config.json"
    if not cfg_src.is_file():
        raise FileNotFoundError(f"Missing required root config.json in {artifacts_dir} and {repo_root}")
    cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
    if cfg.get("model_type") != "lipsync-2d":
        raise ValueError(f"Unexpected config.json model_type: {cfg.get('model_type')!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    staged: list[str] = []

    (out_dir / "README.md").write_text(card_text, encoding="utf-8")
    staged.append("README.md")

    shutil.copy2(cfg_src, out_dir / "config.json")
    staged.append("config.json")

    for doc_name in ("LICENSE", "BENCHMARKS.md"):
        src = repo_root / doc_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required repo file: {src}")
        shutil.copy2(src, out_dir / doc_name)
        staged.append(doc_name)

    missing = [rel for rel in REQUIRED_WEIGHT_FILES if not (artifacts_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required weight artifacts in {artifacts_dir}: {missing}")
    for rel in REQUIRED_WEIGHT_FILES:
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(artifacts_dir / rel, dst)
        staged.append(rel)

    for rel in OPTIONAL_ARTIFACT_FILES:
        src = artifacts_dir / rel
        if src.is_file():
            dst = out_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            staged.append(rel)

    for req in REQUIRED_ROOT_FILES:
        if not (out_dir / req).is_file():
            raise RuntimeError(f"Staged HF folder missing required root file: {req}")
    return staged


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage local Hugging Face Hub folder for Lumonopolis/lipsync-2d")
    ap.add_argument("--artifacts-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    staged = stage_hf_model(args.artifacts_dir, args.out_dir)
    print(f"Staged {len(staged)} HF files in {args.out_dir}: {', '.join(staged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
