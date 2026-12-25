#!/usr/bin/env python3
"""Render deterministic frame-exact synced Browser Studio showcase video for lipsync-2d v0.2.0.

Captures the REAL built Browser Studio (web/dist/) in Playwright Chromium at 1280x720 @ 30 fps
with exact 1:1 sample-locked 48 kHz stereo AAC audio (real EN, JA, ES speech) and faststart MP4.

Output: docs/assets/lipsync-2d-showcase.mp4
"""

from __future__ import annotations

import functools
import http.server
import math
import socketserver
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download
from playwright.sync_api import sync_playwright
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
WEB_DIST = ROOT / "web" / "dist"
SAMPLES_DIR = ROOT / "web" / "public" / "samples"
OUT_MP4 = ROOT / "docs" / "assets" / "lipsync-2d-showcase.mp4"

FPS = 30
SR_OUT = 48000
WIDTH = 1280
HEIGHT = 720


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


def load_48k_mono(path: Path, target_rms: float = 0.14) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=-1)
    if sr != SR_OUT:
        g = math.gcd(sr, SR_OUT)
        y = resample_poly(y, SR_OUT // g, sr // g).astype(np.float32)
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
    y = y * (target_rms / rms)
    pk = float(np.max(np.abs(y)))
    if pk > 0.90:
        y = y * (0.90 / pk)
    return y.astype(np.float32)


def place_audio(track: np.ndarray, clip: np.ndarray, start_sec: float, src_start: float = 0.0, src_end: float | None = None, gain: float = 1.0, fade_ms: float = 10.0) -> None:
    s0 = int(round(src_start * SR_OUT))
    s1 = len(clip) if src_end is None else min(len(clip), int(round(src_end * SR_OUT)))
    seg = clip[s0:s1].copy() * gain
    if len(seg) == 0:
        return
    fade_n = min(int(round(fade_ms * SR_OUT / 1000.0)), len(seg) // 2)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        seg[:fade_n] *= ramp
        seg[-fade_n:] *= ramp[::-1]
    dst0 = int(round(start_sec * SR_OUT))
    dst1 = min(len(track), dst0 + len(seg))
    if dst1 > dst0:
        track[dst0:dst1] += seg[: dst1 - dst0]


def make_soft_tick(freq_hz: float = 980.0, dur_ms: float = 28.0, gain: float = 0.07) -> np.ndarray:
    n = int(round(dur_ms * SR_OUT / 1000.0))
    t = np.arange(n, dtype=np.float32) / SR_OUT
    env = np.exp(-t * 110.0) * (1.0 - np.exp(-t * 900.0))
    return (np.sin(2.0 * math.pi * freq_hz * t) * env * gain).astype(np.float32)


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


def wait_ready(page: Any) -> dict[str, Any]:
    page.wait_for_function(
        "() => window.__lipsyncStudioState && window.__lipsyncStudioState.modelStatus === 'ready' && !window.__lipsyncStudioState.isAnalyzing && window.__lipsyncStudioState.cuesCount > 0",
        timeout=30000,
    )
    return page.evaluate("() => window.__lipsyncStudioState")


def main() -> None:
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    en_audio = load_48k_mono(SAMPLES_DIR / "hello_studio.wav", target_rms=0.145)
    ja_audio = load_48k_mono(SAMPLES_DIR / "ja_demo.wav", target_rms=0.145)
    es_audio = load_48k_mono(SAMPLES_DIR / "es_demo.wav", target_rms=0.145)

    en_dur = len(en_audio) / SR_OUT  # 4.090 s
    ja_dur = len(ja_audio) / SR_OUT  # 3.931 s
    es_dur = len(es_audio) / SR_OUT  # 2.945 s

    # Choreograph exact frame-quantized timeline segments (total ~27.8 s)
    def nf(sec: float) -> int:
        return int(round(sec * FPS))

    # Scene 1: EN Editorial Rig full playback
    s1_lead = nf(0.25)
    s1_play = nf(en_dur)
    s1_tail = nf(0.25)

    # Scene 2: Live Animator Cue Edit on EN cue [20] ('es-ca-' -> D) & boundary [21] ('p' in escape)
    s2_select = nf(0.80)
    s2_swap = nf(1.10)
    s2_drag = nf(1.40)
    s2_undo = nf(0.85)
    s2_redo = nf(0.85)
    s2_replay_start_t = 1.40
    s2_replay_dur = en_dur - s2_replay_start_t  # ~2.69 s ("help your brother to escape, but he would not go")
    s2_replay = nf(s2_replay_dur)
    s2_tail = nf(0.30)

    # Scene 3: JA Indie Rig full playback
    s3_lead = nf(0.30)
    s3_play = nf(ja_dur)
    s3_tail = nf(0.30)

    # Scene 4: ES Custom Kitsune Sprite Rig + Mouth Placement + 11-Export Tour
    s4_lead = nf(0.30)
    s4_play1 = nf(es_dur)
    s4_rig_pop = nf(1.20)
    s4_play2 = nf(es_dur)
    s4_outro = nf(1.20)

    total_frames = (
        s1_lead + s1_play + s1_tail
        + s2_select + s2_swap + s2_drag + s2_undo + s2_redo + s2_replay + s2_tail
        + s3_lead + s3_play + s3_tail
        + s4_lead + s4_play1 + s4_rig_pop + s4_play2 + s4_outro
    )
    total_sec = total_frames / FPS
    print(f"Rendering {total_frames} frames ({total_sec:.2f}s @ {FPS} fps, {WIDTH}x{HEIGHT})...")

    # Pre-build exact sample-locked 48 kHz audio track matching the exact frame offsets!
    audio_mono = np.zeros(int(math.ceil(total_sec * SR_OUT)) + SR_OUT // 4, dtype=np.float32)
    f_cursor = 0

    # Scene 1 audio
    place_audio(audio_mono, en_audio, (f_cursor + s1_lead) / FPS)
    f_cursor += s1_lead + s1_play + s1_tail

    # Scene 2 audio (soft UI ticks + edited replay audio; zero clipped speech blips)
    tick_hi = make_soft_tick(1120.0, 24.0, 0.055)
    tick_lo = make_soft_tick(760.0, 26.0, 0.055)
    place_audio(audio_mono, tick_lo, f_cursor / FPS, fade_ms=3.0)
    place_audio(audio_mono, tick_hi, (f_cursor + s2_select) / FPS, fade_ms=3.0)
    # 3 subtle 24fps snap ticks during boundary drag
    for step_i in range(3):
        t_tick = (f_cursor + s2_select + s2_swap + int((step_i + 1) * s2_drag / 3.4)) / FPS
        place_audio(audio_mono, tick_lo, t_tick, fade_ms=2.0)
    place_audio(audio_mono, tick_lo, (f_cursor + s2_select + s2_swap + s2_drag) / FPS, fade_ms=3.0)
    place_audio(audio_mono, tick_hi, (f_cursor + s2_select + s2_swap + s2_drag + s2_undo) / FPS, fade_ms=3.0)
    replay_frame_start = f_cursor + s2_select + s2_swap + s2_drag + s2_undo + s2_redo
    place_audio(audio_mono, en_audio, replay_frame_start / FPS, src_start=s2_replay_start_t, src_end=en_dur)
    f_cursor += s2_select + s2_swap + s2_drag + s2_undo + s2_redo + s2_replay + s2_tail

    # Scene 3 audio (Japanese)
    place_audio(audio_mono, ja_audio, (f_cursor + s3_lead) / FPS)
    f_cursor += s3_lead + s3_play + s3_tail

    # Scene 4 audio (Spanish on Kitsune Custom Rig, twice: raw rig + export highlight tour)
    place_audio(audio_mono, es_audio, (f_cursor + s4_lead) / FPS)
    place_audio(audio_mono, tick_hi, (f_cursor + s4_lead + s4_play1) / FPS, fade_ms=3.0)
    place_audio(audio_mono, es_audio, (f_cursor + s4_lead + s4_play1 + s4_rig_pop) / FPS)

    audio_mono = np.clip(audio_mono[: int(round(total_sec * SR_OUT))], -0.96, 0.96)
    audio_stereo = np.stack([audio_mono, audio_mono], axis=1)

    httpd, port = start_server()
    base_url = f"http://127.0.0.1:{port}/?localModel=1"

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        audio_wav = tmp_dir / "showcase_audio.wav"
        sf.write(audio_wav, audio_stereo, SR_OUT, subtype="PCM_16")

        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-framerate", str(FPS),
            "-i", "-",
            "-i", str(audio_wav),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-profile:v", "main",
            "-level:v", "4.0",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-preset", "medium",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", str(SR_OUT),
            "-movflags", "+faststart",
            "-shortest",
            str(OUT_MP4),
        ]
        ff = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert ff.stdin is not None

        def grab_frame(page: Any) -> None:
            page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            png_bytes = page.screenshot(type="png")
            ff.stdin.write(png_bytes)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(
                viewport={"width": WIDTH, "height": HEIGHT},
                color_scheme="dark",
                device_scale_factor=1,
            )
            page = ctx.new_page()
            # Disable random eye blinks during deterministic capture? Keep subtle natural blinks disabled only if distracting — actually leaving them natural is fine!
            page.goto(base_url, wait_until="networkidle")
            st_en = wait_ready(page)
            page.evaluate("() => { window.__LIPSYNC_STUDIO_DEMO__.setTheme('dark'); window.__LIPSYNC_STUDIO_DEMO__.setStyle('editorial'); window.__LIPSYNC_STUDIO_DEMO__.setFps(24); }")

            # --- SCENE 1: English Real Speech (Editorial Rig) ---
            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'EN', title: 'Real Speech · Local ONNX · 24 fps', tone: 'accent' })")
            page.evaluate("() => { window.__LIPSYNC_STUDIO_DEMO__.setTime(0); window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false); }")
            for _ in range(s1_lead):
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(true)")
            for i in range(s1_play):
                t = min(en_dur, i / FPS)
                page.evaluate(f"() => window.__LIPSYNC_STUDIO_DEMO__.setTime({t:.6f})")
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false)")
            for _ in range(s1_tail):
                grab_frame(page)

            # --- SCENE 2: Live Animator Cue Timeline Edit ---
            cues_en = st_en["cues"]
            # Target wide cue [20] ('es-ca-' B 2.02-2.36s) right before [21] ('p' A 2.36-2.40s)
            edit_idx = 20 if len(cues_en) > 21 else max(1, len(cues_en) // 2)
            right_idx = edit_idx + 1
            c_edit = cues_en[edit_idx]
            b_orig = cues_en[right_idx]["start"]
            b_target = round(b_orig - 3.0 / 24.0, 4)  # pull boundary left by 3 frames @ 24fps to emphasize 'p' closure
            mid_t = (c_edit["start"] + c_edit["end"]) / 2.0

            # 2a. Select cue
            page.evaluate(
                f"() => {{ window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({{ badge: 'EDIT', title: 'Click Cue · Swap Shape · 24 fps Snap', tone: 'warn' }}); window.__LIPSYNC_STUDIO_DEMO__.selectCue({edit_idx}); window.__LIPSYNC_STUDIO_DEMO__.setTime({mid_t:.6f}); }}"
            )
            for _ in range(s2_select):
                grab_frame(page)

            # 2b. Swap shape B -> D (wide open vowel right before 'p' closure!)
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'SWAP', title: 'Cue #21 · B → D (Live Stage & Export)', tone: 'warn' }); window.__LIPSYNC_STUDIO_DEMO__.swapSelectedCue('D'); }"
            )
            for _ in range(s2_swap):
                grab_frame(page)

            # 2c. Drag boundary left 3 frames snapped to 24 fps
            page.evaluate(
                "() => window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'DRAG', title: 'Drag Boundary · Snapped to 24 fps', tone: 'warn' })"
            )
            for i in range(s2_drag):
                frac = i / max(1, s2_drag - 1)
                cur_b = b_orig + (b_target - b_orig) * frac
                commit = "true" if i == s2_drag - 1 else "false"
                page.evaluate(
                    f"() => {{ window.__LIPSYNC_STUDIO_DEMO__.moveBoundary({right_idx}, {cur_b:.6f}, {commit}); window.__LIPSYNC_STUDIO_DEMO__.setTime({cur_b:.6f}); }}"
                )
                grab_frame(page)

            # 2d. Undo -> Redo
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'UNDO', title: 'Cmd+Z Undo · Full Edit Stack', tone: 'warn' }); window.__LIPSYNC_STUDIO_DEMO__.undo(); }"
            )
            for _ in range(s2_undo):
                grab_frame(page)

            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'REDO', title: 'Cmd+Shift+Z Redo · Propagates to All 11 Exports', tone: 'warn' }); window.__LIPSYNC_STUDIO_DEMO__.redo(); }"
            )
            for _ in range(s2_redo):
                grab_frame(page)

            # 2e. Live replay of edited line
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.selectCue(null); window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'EN · EDITED', title: 'Instant Replay With Edited Cue', tone: 'accent' }); window.__LIPSYNC_STUDIO_DEMO__.setPlaying(true); }"
            )
            for i in range(s2_replay):
                t = min(en_dur, s2_replay_start_t + i / FPS)
                page.evaluate(f"() => window.__LIPSYNC_STUDIO_DEMO__.setTime({t:.6f})")
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false)")
            for _ in range(s2_tail):
                grab_frame(page)

            # --- SCENE 3: Japanese Real Speech (Indie Rig) ---
            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.loadSample('ja')")
            wait_ready(page)
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setStyle('indie'); window.__LIPSYNC_STUDIO_DEMO__.setTime(0); window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false); window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'JA', title: 'Language-Agnostic · Indie Rig', tone: 'accent' }); }"
            )
            for _ in range(s3_lead):
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(true)")
            for i in range(s3_play):
                t = min(ja_dur, i / FPS)
                page.evaluate(f"() => window.__LIPSYNC_STUDIO_DEMO__.setTime({t:.6f})")
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false)")
            for _ in range(s3_tail):
                grab_frame(page)

            # --- SCENE 4: Spanish Real Speech on Custom PNG Sprite Rig + 11 DCC Exports ---
            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.loadSample('es')")
            wait_ready(page)
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setStyle('custom'); window.__LIPSYNC_STUDIO_DEMO__.setTime(0); window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false); window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'ES · CUSTOM RIG', title: 'Drop Your Character PNG + 9-Mouth Sheet', tone: 'green' }); }"
            )
            for _ in range(s4_lead):
                grab_frame(page)

            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setPlaying(true)")
            for i in range(s4_play1):
                t = min(es_dur, i / FPS)
                page.evaluate(f"() => window.__LIPSYNC_STUDIO_DEMO__.setTime({t:.6f})")
                grab_frame(page)

            # Animate mouth X/Y/Size controls LIVE while paused on open mouth frame
            page.evaluate("() => { window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false); window.__LIPSYNC_STUDIO_DEMO__.setTime(1.10); }")
            page.get_by_role("button", name="Adjust mouth position and scale").click()
            page.evaluate(
                "() => window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: 'CUSTOM RIG', title: 'Drag Mouth Placement & Scale Live', tone: 'green' })"
            )
            for i in range(s4_rig_pop):
                ang = (i / max(1, s4_rig_pop - 1)) * 2.0 * math.pi
                mx = int(round(50 + 3.0 * math.sin(ang)))
                my = int(round(66 - 3.0 * math.sin(ang)))
                ms = int(round(26 + 7.0 * math.sin(ang)))
                page.evaluate(f"() => window.__LIPSYNC_STUDIO_DEMO__.setCustomRigPlacement({mx}, {my}, {ms})")
                grab_frame(page)
            page.evaluate("() => window.__LIPSYNC_STUDIO_DEMO__.setCustomRigPlacement(50, 66, 26)")
            page.get_by_role("button", name="Adjust mouth position and scale").click()

            # Replay Spanish while sweeping crisp blue glow down the 11 production DCC exports!
            export_cycle = ["png-zip", "ae", "moho", "spine", "unity", "godot", "blender", "live2d"]
            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setDemoBar({ badge: '11 EXPORTS', title: 'PNG .zip · AE · Moho · Spine · Unity · Blender · Godot', tone: 'green' }); window.__LIPSYNC_STUDIO_DEMO__.setPlaying(true); }"
            )
            for i in range(s4_play2):
                t = min(es_dur, i / FPS)
                exp_key = export_cycle[min(len(export_cycle) - 1, int(i / max(1, s4_play2 / len(export_cycle))))]
                page.evaluate(
                    f"() => {{ window.__LIPSYNC_STUDIO_DEMO__.setTime({t:.6f}); window.__LIPSYNC_STUDIO_DEMO__.highlightExport('{exp_key}'); }}"
                )
                grab_frame(page)

            page.evaluate(
                "() => { window.__LIPSYNC_STUDIO_DEMO__.setPlaying(false); window.__LIPSYNC_STUDIO_DEMO__.setTime(0.0); window.__LIPSYNC_STUDIO_DEMO__.highlightExport('png-zip'); }"
            )
            for _ in range(s4_outro):
                grab_frame(page)

            ctx.close()
            browser.close()

        ff.stdin.close()
        stderr = ff.stderr.read().decode("utf-8", errors="replace") if ff.stderr else ""
        rc = ff.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}):\n{stderr}")

    httpd.shutdown()

    moov_off, mdat_off = verify_faststart_atoms(OUT_MP4)
    size_mb = OUT_MP4.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_MP4} ({size_mb:.2f} MB, faststart moov={moov_off} < mdat={mdat_off})")

    # Extract 6 representative keyframes for firsthand visual inspection
    kf_dir = Path("/tmp/ls2d_keyframes")
    kf_dir.mkdir(parents=True, exist_ok=True)
    for idx, ts in enumerate([1.6, 5.8, 7.6, 15.2, 20.1, 24.5], start=1):
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(OUT_MP4), "-frames:v", "1", str(kf_dir / f"kf_{idx}_{ts:.1f}s.png")],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,size:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,sample_rate", "-of", "json", str(OUT_MP4)],
        text=True,
    )
    print(probe)
    print("SHOWCASE_VIDEO_RENDER_PASS")


if __name__ == "__main__":
    main()
