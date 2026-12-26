#!/usr/bin/env python3
"""Film the built lip-sync Studio with its real ONNX cues and demo tracks."""

from __future__ import annotations

import functools
import http.server
import json
import socketserver
import struct
import subprocess
import tempfile
import threading
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from playwright.sync_api import sync_playwright
from scipy.signal import firwin, resample_poly

ROOT = Path(__file__).resolve().parents[1]
WEB_DIST = ROOT / "web" / "dist"
SAMPLES_DIR = ROOT / "web" / "public" / "samples"
OUT_MP4 = ROOT / "docs" / "assets" / "lipsync-2d-showcase.mp4"

FPS = 30
SR_OUT = 48000
WIDTH = 1280
HEIGHT = 720
DURATION = 28.60
POSTER = OUT_MP4.with_name("studio-preview.png")
CLIPS = [
    ("hello_studio.wav", 1.50, 0),
    ("hello_studio.wav", 10.70, 1.40),
    ("ja_demo.wav", 14.80, 0),
    ("es_demo.wav", 21.80, 0),
]


class StudioHTTPHandler(http.server.SimpleHTTPRequestHandler):
    model_map: dict[str, Path] = {}

    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        clean_path = self.path.split("?", 1)[0]
        if clean_path in self.model_map:
            data = self.model_map[clean_path].read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        return


def start_server() -> tuple[socketserver.TCPServer, int]:
    offline_onnx = Path(
        hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_offline_fp16.onnx", repo_type="model")
    )
    stream_onnx = Path(
        hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_streaming_fp16.onnx", repo_type="model")
    )

    class Handler(StudioHTTPHandler):
        model_map = {
            "/models/lipsync2d.onnx": offline_onnx,
            "/models/lipsync2d_stream.onnx": stream_onnx,
        }

    handler_cls = functools.partial(Handler, directory=str(WEB_DIST))
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler_cls)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def score() -> tuple[np.ndarray, list[dict]]:
    track = np.zeros(round(DURATION * SR_OUT), dtype=np.float32)
    clips, marks = {}, []
    for name, at, offset in CLIPS:
        if name not in clips:
            source, rate = sf.read(SAMPLES_DIR / name, dtype="float32")
            assert rate == 16000 and source.ndim == 1
            kernel = firwin(193, 1 / 3, window=("kaiser", 10), scale=False)
            pcm = resample_poly(source, 3, 1, window=kernel).astype(np.float32)
            pcm[::3] = source
            clips[name] = pcm
        clip = clips[name][round(offset * SR_OUT):]
        start = round(at * SR_OUT)
        stop = start + len(clip)
        track[start:stop] = clip
        marks.append(dict(name=name, at=at, offset=offset, end=stop / SR_OUT))
    return np.column_stack((track, track)), marks


def verify_faststart_atoms(mp4_path: Path) -> tuple[int, int]:
    data = mp4_path.read_bytes()
    pos = 0
    moov_off = -1
    mdat_off = -1
    while pos + 8 <= len(data):
        size, kind = struct.unpack(">I4s", data[pos : pos + 8])
        if size == 1 and pos + 16 <= len(data):
            size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
        elif size == 0:
            size = len(data) - pos
        if kind == b"moov":
            moov_off = pos
        elif kind == b"mdat":
            mdat_off = pos
        if size < 8:
            break
        pos += size
    assert moov_off >= 0 and mdat_off >= 0 and moov_off < mdat_off, (
        f"MP4 not faststart: moov={moov_off}, mdat={mdat_off}"
    )
    return moov_off, mdat_off


def capture(url: str, clips: list[dict], work: Path, output) -> dict:
    camera = Path(__file__).with_name("showcase_camera.js").read_text()
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": 900})
        errors, downloads = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda req: errors.append(f"{req.url} {req.failure}"))
        page.on("download", downloads.append)
        page.add_init_script("""document.addEventListener('animationstart', event => {
            if (event.target.matches('#xsheet .notation')) {
                for (const a of event.target.getAnimations()) a.pause();
            }
        })""")
        page.goto(url + "?localModel=1")
        page.wait_for_function("""() => {
            const s = window.__lipsyncStudioState;
            return s?.modelStatus === 'ready' && !s.isAnalyzing && s.cuesCount;
        }""", timeout=30000)
        page.evaluate("document.fonts.ready")
        plan = page.evaluate(camera, dict(fps=FPS, clips=clips, duration=DURATION))
        review = set(plan["review"] + plan["edit"])
        preview = sorted(review.union(plan["actions"]))
        png = None
        for i in range(round(FPS * DURATION)) if output else preview:
            action = page.evaluate("i => film(i)", i)
            if drag := action.get("drag"):
                page.mouse.move(*drag)
                if action.get("down"):
                    page.mouse.down()
                if action.get("up"):
                    page.mouse.up()
                    page.mouse.move(1279, 719)
            if point := action.get("export"):
                with page.expect_download() as exported:
                    page.mouse.click(*point)
                page.mouse.move(1279, 719)
                download = exported.value
                assert download.suggested_filename == "es_demo_ae.jsx" and download.path().stat().st_size
            if errors:
                raise RuntimeError(f"Capture failed at frame {i}: {errors}")
            if output or i in review:
                if action["changed"] or png is None or not output:
                    png = page.screenshot(type="png", clip={"x": 0, "y": 0, "width": WIDTH, "height": HEIGHT})
                if i == plan["review"][-1]:
                    (work / POSTER.name).write_bytes(png)
                if output:
                    output.write(png)
                else:
                    (work / f"{i}.png").write_bytes(png)
            if output and i % 100 == 0:
                print(f"Captured frame {i}", flush=True)
        assert len(downloads) == 1
        plan["checks"] = page.evaluate("film.checks")
        browser.close()
    return plan


def review(work: Path, dest: Path, plan: dict, video: Path | None):
    from PIL import Image, ImageDraw, ImageFont

    dest.mkdir(parents=True, exist_ok=True)
    (dest / "film.json").write_text(json.dumps(plan, indent=2))
    frames = sorted(set(plan["review"] + plan["edit"]))
    if video:
        select = "+".join(f"eq(n,{i})" for i in frames)
        subprocess.run([
            "ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select='{select}'",
            "-fps_mode", "passthrough", "-start_number", "0", str(work / "shot-%d.png"),
        ], check=True)
    font = ImageFont.load_default(size=16)
    w, h = 560, 315
    for name, picks, cols in [("shots", plan["review"], 3), ("edit", plan["edit"], 3)]:
        rows = (len(picks) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (w + 4), rows * (h + 30)), "#15191B")
        draw = ImageDraw.Draw(sheet)
        for j, i in enumerate(picks):
            path = work / (f"shot-{frames.index(i)}.png" if video else f"{i}.png")
            x, y = j % cols * (w + 4), j // cols * (h + 30)
            with Image.open(path) as image:
                sheet.paste(image.resize((w, h), Image.Resampling.LANCZOS), (x, y))
                image.save(dest / f"frame-{i}.png")
            n = sum(start <= i for start in plan["cuts"])
            label = f"Shot {n:02}    |    {i / FPS:05.2f} s    |    Frame {i}"
            draw.text((x + 4, y + h + 5), label, font=font, fill="#F7F8F4")
        sheet.save(dest / f"{name}.jpg", quality=95, subsampling=0)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, help="Save timed shots and editing frames (requires Pillow)")
    parser.add_argument("--preview", action="store_true", help="Capture review frames only")
    args = parser.parse_args()
    if args.preview and not args.review_dir:
        parser.error("--preview requires --review-dir")
    assert (WEB_DIST / "index.html").exists(), f"Build the Studio first: {WEB_DIST}"
    audio, clips = score()
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT_MP4.parent) as tmp:
        work = Path(tmp)
        video = work / OUT_MP4.name
        wav = work / "showcase.wav"
        sf.write(wav, audio, SR_OUT, subtype="FLOAT")
        httpd, port = start_server()
        url = f"http://127.0.0.1:{port}/"
        try:
            if args.preview:
                plan = capture(url, clips, work, None)
            else:
                with subprocess.Popen([
                    "ffmpeg", "-v", "error", "-f", "image2pipe", "-vcodec", "png", "-framerate", str(FPS),
                    "-i", "-", "-i", str(wav), "-c:v", "libx264", "-profile:v", "main", "-level:v", "4.0",
                    "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-c:a", "aac", "-b:a", "224k",
                    "-ar", str(SR_OUT), "-movflags", "+faststart", str(video),
                ], stdin=subprocess.PIPE) as ff:
                    plan = capture(url, clips, work, ff.stdin)
                    ff.stdin.close()
                    if ff.wait(timeout=120):
                        raise RuntimeError(f"FFmpeg exited with status {ff.returncode}")
                verify_faststart_atoms(video)
        finally:
            httpd.shutdown()
            httpd.server_close()
        if args.review_dir:
            review(work, args.review_dir, plan, None if args.preview else video)
        if not args.preview:
            video.replace(OUT_MP4)
            (work / POSTER.name).replace(POSTER)
        print(json.dumps(plan["checks"], indent=2))


if __name__ == "__main__":
    main()
