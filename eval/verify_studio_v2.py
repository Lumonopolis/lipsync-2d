#!/usr/bin/env python3
"""Exercise the production Studio with local models, real downloads and Chromium test devices."""

from __future__ import annotations

import functools
import hashlib
import http.server
import io
import json
import math
import socketserver
import tempfile
import threading
import wave
import zipfile
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
WEB_DIST = ROOT / "web" / "dist"
QA_DIR = ROOT / "qa"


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
            p = self.model_map[clean_path]
            data = p.read_bytes()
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
    import os
    import sys

    sys.path.insert(0, str(ROOT / "python"))
    from lipsync_2d.numpy_infer import export_ls2d_weights

    env_offline = os.environ.get("LIPSYNC_2D_OFFLINE_ONNX")
    env_stream = os.environ.get("LIPSYNC_2D_STREAM_ONNX")
    env_ls2d = os.environ.get("LIPSYNC_2D_LS2D")

    offline_onnx = (
        Path(env_offline)
        if env_offline and Path(env_offline).exists()
        else Path(hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_offline_fp16.onnx", repo_type="model"))
    )
    stream_onnx = (
        Path(env_stream)
        if env_stream and Path(env_stream).exists()
        else Path(hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_streaming_fp16.onnx", repo_type="model"))
    )
    if env_ls2d and Path(env_ls2d).exists():
        ls2d_cache = Path(env_ls2d)
    else:
        ls2d_cache = Path(tempfile.gettempdir()) / "lipsync2d_qa_q4.ls2d"
        if not ls2d_cache.exists():
            export_ls2d_weights(offline_onnx, ls2d_cache, quant="q4")

    class Handler(StudioHTTPHandler):
        model_map = {
            "/models/lipsync2d.ls2d": ls2d_cache,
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


def build_test_sprites(tmp_dir: Path) -> tuple[Path, Path]:
    base_path = tmp_dir / "hero_char.png"
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((44, 34, 212, 206), fill=(250, 215, 185, 255), outline=(30, 30, 36, 255), width=5)
    draw.ellipse((86, 94, 108, 116), fill=(25, 25, 35, 255))
    draw.ellipse((148, 94, 170, 116), fill=(25, 25, 35, 255))
    img.save(base_path)

    sheet_path = tmp_dir / "mouths_9x1.png"
    sheet = Image.new("RGBA", (9 * 64, 64), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sheet)
    for idx in range(9):
        ox = idx * 64 + 32
        ry = 4 + (idx % 4) * 5
        sd.ellipse((ox - 20, 32 - ry, ox + 20, 32 + ry), fill=(110, 30, 45, 255), outline=(25, 25, 30, 255), width=3)
    sheet.save(sheet_path)
    return base_path, sheet_path


def layout(page: Page, mobile: bool) -> dict:
    result = page.evaluate("""() => {
      const doc = document.documentElement, clippedButtons = [], blocked = [], targets = {}
      const elements = document.querySelectorAll('button, [role=slider], [role=grid], [role=button]')
      const original = scrollY
      for (const el of elements) {
        if (!el.checkVisibility() || !el.getClientRects().length) continue
        el.scrollIntoView({block:'center',behavior:'instant'})
        const {x,y,width,height,right,bottom} = el.getBoundingClientRect()
        const key = el.id || Object.entries(el.dataset).flat().join('-') || el.innerText
        targets[key] = [Math.floor(width), Math.floor(height)]
        if (x < 0 || right > innerWidth || y < 0 || bottom > innerHeight) clippedButtons.push(key)
        const dx = Math.min(20, width/2-3), dy = Math.min(20, height/2-3)
        const probes = [[0,0],[dx,0],[-dx,0],[0,dy],[0,-dy]]
        if (!el.disabled && probes.some(([a,b]) =>
          !el.contains(document.elementFromPoint(x+width/2+a, y+height/2+b)))) blocked.push(key)
      }
      scrollTo(0,original)
      return {scrollWidth:doc.scrollWidth, height:doc.scrollHeight, horizontalOverflow:doc.scrollWidth > innerWidth,
              clippedButtons,blocked,targets}
    }""")
    assert not result["horizontalOverflow"] and not result["clippedButtons"] and not result["blocked"], result
    if mobile:
        small = {k: v for k, v in result["targets"].items() if min(v) < 44}
        assert not small, small
    return result


def drag(page: Page, selector: str, dx: float, dy: float, mobile: bool, x_frac: float = .5) -> None:
    el = page.locator(selector)
    el.evaluate("el => el.scrollIntoView({block:'center', behavior:'instant'})")
    r = el.bounding_box()
    x, y = r["x"] + r["width"] * x_frac, r["y"] + r["height"] / 2
    if mobile:
        cdp = page.context.new_cdp_session(page)
        for i in range(7):
            cdp.send("Input.dispatchTouchEvent", {
                "type": "touchMove" if i else "touchStart",
                "touchPoints": [dict(x=x + dx * i / 6, y=y + dy * i / 6)],
            })
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        cdp.detach()
    else:
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + dx, y + dy, steps=6)
        page.mouse.up()


def verify_exports(page: Page, activate) -> dict:
    exports = {}
    types = {"png-zip": ".zip", "ae": ".jsx", "moho": ".dat", "spine": ".json", "unity": ".anim",
             "godot": ".tres", "blender": ".py", "motion3": ".motion3.json", "lab": ".lab",
             "json": ".json", "tsv": ".tsv", "xml": ".xml"}
    live_cues = page.evaluate("window.__lipsyncStudioState.cues")
    c2 = live_cues[2]
    c3 = live_cues[3]
    s2 = round(float(c2["start"]), 2)
    e2 = round(float(c2["end"]), 2)
    s2_4 = round(float(c2["start"]), 4)
    e2_4 = round(float(c2["end"]), 4)
    f2_24 = int(round(float(c2["start"]) * 24)) + 1
    edit = {"start": s2, "end": e2, "value": "G"}
    for key, ext in types.items():
        with page.expect_download(timeout=60_000) as event:
            activate(f"[data-export='{key}']")
        dl = event.value
        raw = dl.path().read_bytes()
        assert dl.suggested_filename.endswith(ext) and len(raw) > 40, key
        assert page.text_content("#sent").strip() == dl.suggested_filename
        exports[key] = dict(file=dl.suggested_filename, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        if key == "png-zip":
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                assert zf.testzip() is None
                assert json.loads(zf.read("cues.json"))["mouthCues"][2] == edit
                frames = [name for name in zf.namelist() if name.endswith(".png")]
                assert len(frames) == math.ceil(4.09 * 24)
                for name in (frames[0], frames[12]):
                    with Image.open(io.BytesIO(zf.read(name))) as img:
                        assert img.size == (512, 512) and img.mode == "RGBA"
                        assert img.getpixel((0, 0))[3] == 0 and img.getchannel("A").getextrema()[1] == 255
                assert zf.read(frames[12]) != zf.read(frames[0])
                exports[key].update(frames=len(frames), rgba_transparent=True)
            continue
        txt = raw.decode("utf-8")
        if key == "ae":
            assert "app.beginUndoGroup" in txt and "KeyframeInterpolationType.HOLD" in txt
            assert f'[{s2_4:g}, {e2_4:g}, 7, "G"]' in txt, (s2_4, e2_4, txt[:500])
        elif key == "moho":
            assert txt.startswith("MohoSwitch1\n1 X\n") and f"\n{f2_24} G\n" in txt, (f2_24, txt[:200])
        elif key == "spine":
            sp = json.loads(txt)
            assert sp["skeleton"]["spine"].startswith("4.")
            keys = next(iter(sp["animations"].values()))["slots"]["mouth"]["attachment"]
            assert keys[2] == {"name": "mouth_G", "time": s2_4}
        elif key == "unity":
            assert "%YAML 1.1" in txt and "AnimationClip:" in txt and f"time: {s2_4:g}\n        value: 7" in txt
        elif key == "godot":
            vals = [c["value"] for c in live_cues[:4]]
            assert '[gd_resource type="Animation"' in txt and f'"values": {json.dumps(vals)[:-1]}' in txt
        elif key == "blender":
            assert "import bpy" in txt and f'({f2_24}, 7, "G")' in txt
        elif key == "motion3":
            motion = json.loads(txt)
            assert motion["Version"] == 3 and motion["Meta"]["CurveCount"] == 3
            assert [c["Id"] for c in motion["Curves"]] == ["LipSync", "ParamMouthOpenY", "ParamMouthForm"]
            assert motion["UserData"][2] == {"Time": s2_4, "Value": "G"}
        elif key == "lab":
            lines = [ln for ln in txt.strip().splitlines() if ln.strip()]
            assert lines[0].endswith(" pau") and any(ln.endswith(" u") for ln in lines)
        elif key == "json":
            assert json.loads(txt)["mouthCues"][2] == edit
        elif key == "tsv":
            assert f"{s2:.2f}\tG\n{round(float(c3['start']), 2):.2f}\t{c3['value']}" in txt
        elif key == "xml":
            assert f'<mouthCue start="{s2:.2f}" end="{e2:.2f}">G</mouthCue>' in txt
    return exports


def exercise(page: Page, url: str, directory: Path, mobile: bool) -> tuple[dict, dict, dict, dict]:
    name = "mobile" if mobile else "desktop"
    steps, screens, errors, resources = [], [], [], []
    inference = {}
    activate = page.tap if mobile else page.click
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("requestfailed", lambda r: errors.append(f"{r.url}: {r.failure}"))
    page.on("response", lambda r: resources.append((r.url, r.status)))
    page.set_default_timeout(30_000)

    def record(action, *assertions, **observed):
        print(name, action, flush=True)
        steps.append(dict(action=action, assertions=list(assertions), status="pass", **observed))

    def capture(suffix="", full=False):
        page.evaluate("scrollTo(0,0)")
        path = QA_DIR / f"{name}{suffix}.png"
        page.screenshot(path=path, full_page=full, animations="disabled")
        screens.append(path.relative_to(ROOT).as_posix())

    def state(predicate="true"):
        page.wait_for_function(f"() => {{const s = window.__lipsyncStudioState; return s && ({predicate})}}")
        return page.evaluate("window.__lipsyncStudioState")

    def read(key, filename, mode="auto"):
        s = state(f"s.modelStatus==='ready' && s.audioFileName==='{filename}' && s.denoiseMode==='{mode}'"
                  " && !s.isAnalyzing && s.cuesCount > 0")
        cues = s["cues"]
        assert len(cues) == s["cuesCount"] and abs(cues[-1]["end"] - s["duration"]) < .02, s
        data = json.dumps(cues, sort_keys=True, separators=(",", ":")).encode()
        inference[key] = dict(file=filename, cues=len(cues), mode=mode, sha256=hashlib.sha256(data).hexdigest())
        return s

    def upload(button, input_id, files):
        with page.expect_file_chooser() as chooser:
            activate(button)
        assert chooser.value.element.get_attribute("id") == input_id
        chooser.value.set_files(files)

    page.goto(url, wait_until="networkidle")
    initial = read("en", "hello_studio.wav")
    page.evaluate("document.fonts.ready")
    assert initial["fps"] == 24 and initial["cuesCount"] >= 25, initial
    n0 = initial["cuesCount"]
    assert not [url for url, status in resources if status >= 400]
    for path in ("lipsync2d.ls2d", "lipsync2d_simd.wasm"):
        assert any(url.endswith(path) and status == 200 for url, status in resources), (path, resources)
    footer_txt = page.inner_text("#sheet footer")
    assert "WASM-SIMD" in footer_txt.upper(), footer_txt
    import os as _os
    import re as _re
    max_ms_per_frame = float(_os.environ.get("LIPSYNC_2D_MAX_MS_PER_FRAME", "0.70"))
    m_lat = _re.search(r"([0-9.]+)\s*ms/frame", footer_txt)
    assert m_lat and float(m_lat.group(1)) <= max_ms_per_frame, f"Expected <={max_ms_per_frame:.2f} ms/frame in Browser WASM-SIMD, got: {footer_txt}"
    initial_layout = layout(page, mobile)
    if not mobile:
        assert initial_layout["height"] <= 900, initial_layout
    if mobile:
        chart = page.locator("#chart").bounding_box()
        assert chart["y"] + chart["height"] <= 844
        capture("-first")
    capture(full=mobile)
    record("Open EN with local models", "Offline, streaming and WASM resources loaded",
           f"{n0} cues", "Controls visible without horizontal scrolling")

    activate('[aria-label="Next frame"]')
    assert abs(state("s.currentTime>0")["currentTime"] - 1 / 24) < .001
    activate('[aria-label="Previous frame"]')
    state("s.currentTime===0")
    activate("#play")
    state("s.isPlaying && s.currentTime>.25")
    activate("#play")
    state("!s.isPlaying && s.currentTime>0")
    for fps in [12, 30, 24]:
        activate(f"[data-fps='{fps}']")
        state(f"s.fps==={fps}")
        assert page.locator("[data-column]").count() == 3
        assert page.locator("[data-frame]").count() == 5 * fps
        letters = page.locator("#xsheet [data-cue] text:visible").all_text_contents()
        assert letters == [c["value"] for c in initial["cues"]], (fps, letters)
    record("Step forward, back, play, pause and set 12, 30, 24 fps",
           "One frame at 24 fps", "Three columns with 20, 50 and 40 rows", f"All {n0} cue letters at every rate")

    def cue(index):
        activate(f"[data-cue='{index}']")
        state(f"s.selectedCueIdx==={index}")

    activate("#scrub")
    assert page.get_attribute("#scrub","aria-pressed") == "false"
    activate("#scrub")
    assert page.get_attribute("#scrub","aria-pressed") == "true"
    row = page.locator("[data-frame='23']").bounding_box()["height"]
    drag(page, "[data-frame='2']", 0, 3 * row, mobile, .15)
    assert round(state()["currentTime"] * 24) == 5, state()["currentTime"]
    # Pick a mid-clip cue whose start sits well inside the sheet (>= 1.0s)
    mid_idx = min(20, n0 - 2)
    b_idx = mid_idx + 1
    orig_b_start = initial["cues"][b_idx]["start"]
    cue(mid_idx)
    activate("[data-shape=D]")
    state(f"s.cues[{mid_idx}].value==='D' && s.isEdited && s.canUndo")
    assert page.get_attribute("[data-shape=D]", "aria-pressed") == "true"
    if mobile:
        activate("#prev")
        state(f"s.selectedCueIdx==={mid_idx - 1}")
        activate("#next")
        state(f"s.selectedCueIdx==={mid_idx}")
        activate("#next")
        state(f"s.selectedCueIdx==={b_idx}")
        activate("#earlier")
        state(f"s.cues[{b_idx}].start<{orig_b_start - 0.01:.4f}")
        activate("#later")
        state(f"s.cues[{b_idx}].start>{orig_b_start - 0.02:.4f}")
    else:
        drag(page, f"[data-boundary='{b_idx}']", 0, -2 * row, mobile)
        moved = state(f"s.cues[{b_idx}].start<{orig_b_start - 0.02:.4f}")["cues"]
        assert moved[mid_idx]["end"] == moved[b_idx]["start"]
        capture("-edit")
    activate("#reset")
    assert state("!s.isEdited")["cues"] == initial["cues"]
    record(f"Toggle scrub twice, change cue {mid_idx} to D, move boundary {b_idx} and reset",
           "Active D card", "Start nudges" if mobile else "Two rows earlier", "Original cues restored")

    cue(2)
    activate("[data-shape=G]")
    swapped = state("s.cues[2].value==='G' && s.isEdited && s.canUndo")
    orig_c3 = swapped["cues"][3]["start"]
    drag(page, "[data-cue='3']", 0, row, mobile)
    moved = state(f"Math.abs(s.cues[3].start - {orig_c3:.4f}) > 0.01")
    assert moved["cues"][2]["end"] == moved["cues"][3]["start"]
    assert abs(moved["cues"][3]["start"] - orig_c3) > .01
    # Scrub to midpoint of a sufficiently long cue (>0.16s) before splitting
    split_cue = next(c for c in moved["cues"][4:] if (c["end"] - c["start"]) >= 0.16)
    split_frame = max(1, int(round(((split_cue["start"] + split_cue["end"]) / 2.0) * 24)))
    drag(page, f"[data-frame='{max(0, split_frame - 3)}']", 0, 3 * row, mobile, .25)
    activate("#split")
    state(f"s.cuesCount==={n0 + 1}")
    activate("#merge")
    state(f"s.cuesCount==={n0}")
    if mobile:
        activate("#undo")
    else:
        page.keyboard.press("Meta+z")
    state(f"s.cuesCount==={n0 + 1} && s.canRedo")
    if mobile:
        activate("#redo")
    else:
        page.keyboard.press("Meta+Shift+z")
    state(f"s.cuesCount==={n0} && s.cues[2].value==='G'")
    record("Select cue 2, swap to G, drag boundary 3, scrub, split, merge, undo and redo",
           "Contiguous boundary", f"{n0} to {n0 + 1} to {n0} cues", "Redo preserves edit",
           boundary=[round(orig_c3, 4), round(moved["cues"][3]["start"], 4)])

    activate("[data-style=custom]")
    state("s.vectorStyle==='custom'")
    page.wait_for_function("""() => ['.rig-base','.rig-mouth'].every(sel => {
      const img = document.querySelector(sel)
      return img && img.complete && img.naturalWidth > 0
    })""")
    custom_layout = layout(page, mobile)
    labels = page.locator(".rig-tabs [id^=load-]").all_text_contents()
    assert labels == ["Base PNG", "Mouth files", "Mouth sheet"], labels
    assert page.locator(".rig-tabs button:visible").evaluate_all(
        "els=>els.every(e=>e.scrollWidth<=e.clientWidth && e.scrollHeight<=e.clientHeight)"
    )
    assert page.get_attribute("#guide", "aria-pressed") == "true" and page.is_visible("#guide i")
    capture("-custom", full=mobile)

    def position():
        return page.evaluate("""() => {
          const {x,y} = document.querySelector('#cross').dataset
          return [+x,+y,+document.querySelector('#scale-handle').getAttribute('aria-valuenow')]
        }""")

    x, y, size = position()
    drag(page, "#cross", -27, -22, mobile)
    left, top, _ = position()
    assert left < x and top < y
    page.press("#cross", "ArrowRight")
    assert abs(position()[0] - left - 1) < .01
    drag(page, "#scale-handle", 21, 15, mobile)
    resized = position()[2]
    assert resized > size, (size, resized)
    if mobile:
        activate("#size-minus")
        assert abs(position()[2] - resized + 1) < .01
        activate("#size-plus")
        assert position()[2] == resized
    activate("#guide")
    assert not page.is_visible("#field") and page.get_attribute("#guide", "aria-pressed") == "false"
    activate("#restore-rig")
    assert position() == [x, y, size] and page.get_attribute("#guide", "aria-pressed") == "true"
    record("Select Yours, drag the registration cross and scale handle, hide guide and restore",
           "Kitsune artwork loaded", "Position and size changed", "Guide toggled", "Original placement restored", labels=labels)

    char, sheet = build_test_sprites(directory)
    upload("#load-base", "base-file", char)
    state("s.customRigName==='hero_char'")
    page.wait_for_function("document.querySelector('.rig-base').naturalWidth===256")
    mouth = page.locator(".rig-mouth")
    original = mouth.get_attribute("src")
    cur_shape = state()["activeShape"] or "X"
    sprite = directory / f"mouth_{cur_shape}.png"
    sprite.write_bytes(char.read_bytes())
    upload("#load-sprites", "sprites-file", sprite)
    page.wait_for_function("src=>document.querySelector('.rig-mouth').src!==src", arg=original)
    upload("#load-sheet", "sheet-file", sheet)
    page.wait_for_function("document.querySelector('.rig-mouth').naturalWidth===64")
    record("Load base character, individual X sprite, then nine-mouth PNG strip",
           "Custom name hero_char", "Individual sprite replaced", "64 px cells decoded")
    assert page.locator("#sent").count() == 0, "SENT output should be hidden before first export"
    if not mobile:
        dl_heights = page.locator(".formats .dl").evaluate_all("els => els.map(e => e.getBoundingClientRect().height)")
        assert dl_heights and max(dl_heights) <= 30, f"Desktop Deliver buttons wrapped: {dl_heights}"
    exports = verify_exports(page, activate)
    record("Download each of the twelve formats (incl. Live2D .motion3.json & AviUtl .lab)", "SENT hidden initially then updates", "G edit in cue-based formats",
           "99-frame transparent ZIP and CRC", "Cubism v3 motion3 curves and 100ns PSDToolKit lab", formats=list(exports))

    # Exercise vocal-synth .ustx score upload directly through Load audio / score -> instant cues on xsheet
    ustx_file = directory / "miku_chorus.ustx"
    ustx_file.write_text(
        "name: Miku\nresolution: 480\ntempos:\n  - position: 0\n    bpm: 120\n"
        "voice_parts:\n  - name: Lead\n    track_no: 0\n    position: 0\n    notes:\n"
        '      - position: 0\n        duration: 480\n        lyric: "ま"\n'
        '      - position: 480\n        duration: 480\n        lyric: "お"\n',
        encoding="utf-8",
    )
    upload("#load", "track-file", ustx_file)
    score_state = state("s.audioFileName==='miku_chorus.ustx' && s.cuesCount===3")
    assert [c["value"] for c in score_state["cues"]] == ["A", "D", "E"], score_state["cues"]
    assert page.locator("#xsheet [data-cue]").count() == 3, "Score cues should render on xsheet without audio"
    record("Load OpenUtau .ustx vocal score via Load audio / score", "Instant zero-audio cues A, D, E rendered on xsheet",
           cues=[c["value"] for c in score_state["cues"]])

    # Confirm plain mouth-preset label (zero rival 'Rhubarb' naming on mode toggle)
    mouth_9_label = page.locator("[data-mouth-set=rhubarb]").inner_text().strip()
    assert "rhubarb" not in mouth_9_label.lower() and "9-shape" in mouth_9_label.lower(), mouth_9_label
    assert "rhubarb" in (page.locator("[data-export=json]").get_attribute("title") or "").lower()

    # Exercise CC-BY Japanese UTAU singing sample + あいうえお 5-vowel anime mode round-trip & edit preservation
    activate("[data-style=indie]")
    state("s.vectorStyle==='indie'")
    activate("[data-sample=sing]")
    sing_9_fresh = read("sing", "sing_demo.wav")
    sing_9_cues = state("s.mouthSet==='rhubarb' && !s.isEdited && s.cuesCount>0")["cues"]
    assert page.locator("#sent").count() == 0, "DELIVER SENT receipt must clear on scene switch"
    assert page.inner_text("#notes").strip() == "", f"NOTES must clear on scene switch, got: {page.inner_text('#notes')!r}"
    activate("[data-mouth-set=anime]")
    sing_anime_state = state("s.mouthSet==='anime' && s.cuesCount>0")
    assert not sing_anime_state["isEdited"], "Preset switch to anime must not mark cues as manually edited"
    assert page.is_disabled("#reset"), "#reset must remain disabled after unedited preset switch"
    sing_anime_cues = sing_anime_state["cues"]
    assert sing_anime_cues != sing_9_cues, "Anime mode should decode distinct vowel timings from 9-Rhubarb"
    assert page.locator("#chart button").count() == 6, "Anime mode should show 6 kana flashcards"
    kana_texts = page.locator("#chart .letter.kana").all_text_contents()
    assert kana_texts == ["ん", "あ", "い", "う", "え", "お"], kana_texts
    if not mobile:
        sing_footer = page.inner_text("#sheet footer")
        m_sing_lat = _re.search(r"([0-9.]+)\s*ms/frame", sing_footer)
        assert m_sing_lat and float(m_sing_lat.group(1)) <= max_ms_per_frame, f"SING expected <={max_ms_per_frame:.2f} ms/frame, got: {sing_footer}"
        capture("-anime-sing", full=False)
    activate("[data-mouth-set=rhubarb]")
    sing_9_back = state("s.mouthSet==='rhubarb'")
    assert not sing_9_back["isEdited"], "Returning to 9-Rhubarb must not mark cues as edited"
    assert sing_9_back["cues"] == sing_9_cues, (
        f"Returning sing_demo from anime to 9-Rhubarb kept stale timings: {len(sing_9_back['cues'])} vs {len(sing_9_cues)}"
    )
    assert page.locator("#chart button").count() == 9

    # Verify both directions on ja_demo.wav (9 -> anime -> 9 AND fresh anime load -> 9 -> anime)
    activate("[data-sample=ja]")
    read("ja-roundtrip", "ja_demo.wav")
    ja_9_fresh = state("s.mouthSet==='rhubarb' && !s.isEdited && s.cuesCount>0")["cues"]
    activate("[data-mouth-set=anime]")
    ja_anime_switched = state("s.mouthSet==='anime' && !s.isEdited && s.cuesCount>0")["cues"]
    assert ja_anime_switched != ja_9_fresh, "ja_demo anime timings should differ from 9-Rhubarb"
    activate("[data-mouth-set=rhubarb]")
    ja_9_restored = state("s.mouthSet==='rhubarb' && !s.isEdited")["cues"]
    assert ja_9_restored == ja_9_fresh, (
        f"Returning ja_demo from anime to 9-Rhubarb kept stale timings: {len(ja_9_restored)} vs {len(ja_9_fresh)}"
    )
    # Reverse direction: start in anime, load ja_demo fresh, confirm match against switched anime, then switch to 9
    activate("[data-mouth-set=anime]")
    state("s.mouthSet==='anime' && !s.isEdited")
    activate("[data-sample=sing]")
    sing_anime_fresh = state("s.audioFileName==='sing_demo.wav' && !s.isAnalyzing && s.mouthSet==='anime' && !s.isEdited")["cues"]
    assert sing_anime_fresh == sing_anime_cues, "Fresh anime load must match switched anime timings"
    activate("[data-mouth-set=rhubarb]")
    sing_9_from_fresh_anime = state("s.mouthSet==='rhubarb' && !s.isEdited")["cues"]
    assert sing_9_from_fresh_anime == sing_9_cues, "Switching from fresh anime load to 9-Rhubarb must match fresh 9-Rhubarb"

    # Genuine manual user edits must stay preserved across 9 -> anime -> 9, and Reset must restore the active preset
    cue(2)
    orig_val = state()["cues"][2]["value"]
    target_val = "G" if orig_val != "G" else "A"
    activate(f"[data-shape={target_val}]")
    edited_9 = state(f"s.cues[2].value==='{target_val}' && s.isEdited")["cues"]
    activate("[data-mouth-set=anime]")
    kept_in_anime = state("s.mouthSet==='anime'")
    assert kept_in_anime["isEdited"] and kept_in_anime["cues"] == edited_9, "Manual edit lost switching 9 -> anime"
    activate("[data-mouth-set=rhubarb]")
    kept_in_9 = state("s.mouthSet==='rhubarb'")
    assert kept_in_9["isEdited"] and kept_in_9["cues"] == edited_9, "Manual edit lost switching anime -> 9"
    activate("#reset")
    reset_9 = state("!s.isEdited")
    assert reset_9["cues"] == sing_9_cues, "Reset in 9-Rhubarb must restore clean 9-Rhubarb cues"

    # Also verify Reset in anime mode restores clean anime cues (not 9-Rhubarb)
    activate("[data-mouth-set=anime]")
    state("s.mouthSet==='anime' && !s.isEdited")
    cue(1)
    orig_a = state()["cues"][1]["value"]
    target_a = "D" if orig_a != "D" else "E"
    activate(f"[data-shape={target_a}]")
    state(f"s.cues[1].value==='{target_a}' && s.isEdited")
    activate("#reset")
    reset_anime = state("!s.isEdited")
    assert reset_anime["cues"] == sing_anime_cues, "Reset in anime mode must restore clean anime cues"
    activate("[data-mouth-set=rhubarb]")
    state("s.mouthSet==='rhubarb' && !s.isEdited")
    assert sing_9_fresh["cues"] == sing_9_cues
    record("Load CC-BY Japanese UTAU singing & JA demos, verify 9 <-> あいうえお round-trip, manual edit preservation, and per-preset Reset",
           "DELIVER SENT and NOTES cleared on scene switch", "6 Japanese kana flashcards rendered",
           f"SING <={max_ms_per_frame:.2f} ms/frame on desktop",
           f"sing_demo {len(sing_9_cues)} -> {len(sing_anime_cues)} -> {len(sing_9_back['cues'])} and ja_demo {len(ja_9_fresh)} -> {len(ja_anime_switched)} -> {len(ja_9_restored)} restored exactly",
           "Manual edits preserved across preset switches; Reset restores active preset")

    activate("[data-sample=en]")
    read("en-post-score", "hello_studio.wav")
    state("!s.isEdited")
    for mode in ("on", "off", "auto"):
        activate(f"[data-noise={mode}]")
        read("en-" + mode, "hello_studio.wav", mode)
    assert inference["en"] == inference["en-auto"] and inference["en-on"]["sha256"] != inference["en-off"]["sha256"]
    for key, filename in [("ja","ja_demo.wav"), ("es","es_demo.wav"), ("sweep","phoneme_sweep.wav"), ("en","hello_studio.wav")]:
        activate(f"[data-sample={key}]")
        read(key, filename)
    for style in ("indie", "editorial"):
        activate(f"[data-style={style}]")
        state(f"s.vectorStyle==='{style}'")
    record("Toggle noise on, off, auto. Select JA, ES, SWEEP, EN, Mira and Otto",
           "Each scene analyzed", "Auto restores initial cue signature")

    page.evaluate("""() => {
      navigator.mediaDevices.getUserMedia = async () => {
        const ctx = new AudioContext()
        const track = ctx.createBufferSource()
        const out = ctx.createMediaStreamDestination()
        await ctx.resume()
        track.buffer = await ctx.decodeAudioData(await (await fetch('/samples/hello_studio.wav')).arrayBuffer())
        track.loop = true
        track.connect(out)
        track.start()
        out.stream.oninactive = () => ctx.close()
        return out.stream
      }
    }""")
    activate("#mic")
    page.wait_for_function("document.querySelector('#mic').getAttribute('aria-pressed')==='true'")
    meters = page.locator("#curves [role=meter]")
    before = meters.evaluate_all("els=>els.map(el=>el.getAttribute('aria-valuenow'))")
    assert len(before) == 3
    page.wait_for_function("""a=>[...document.querySelectorAll('#curves [role=meter]')].every(
      (e,i)=>e.getAttribute('aria-valuenow')!==a[i])""", arg=before)
    activate("#mic")
    page.wait_for_function("document.querySelector('#mic').getAttribute('aria-pressed')==='false'")
    record("Start and stop live mic with a simulated microphone playing hello_studio.wav",
           "AudioWorklet and streaming inference", "All three mouth curves respond")

    upload("#load", "track-file", dict(name="bad.wav", mimeType="audio/wav", buffer=b"invalid"))
    page.wait_for_function("/fail|decode|invalid|error|readable/i.test(document.querySelector('#notes').textContent)")
    long_track = directory / "take-8-dialogue-animation-multiple-exposure-sheets.wav"
    with wave.open(str(WEB_DIST / "samples/hello_studio.wav")) as src, wave.open(str(long_track), "wb") as dst:
        dst.setparams(src.getparams())
        dst.writeframes(src.readframes(src.getnframes()) * 2)
    upload("#load", "track-file", long_track)
    state(f"s.audioFileName==='{long_track.name}' && s.cuesCount>0 && !s.isAnalyzing && s.duration>8")
    drag(page, "[data-frame='110']", 0, 4 * row, mobile, .25)
    state("s.currentTime>4.6 && s.currentTime<5")
    activate("#play")
    state("s.currentTime>=5 && s.isPlaying")
    page.wait_for_selector("[data-frame='120']")
    activate("#play")
    activate("#page-prev")
    page.wait_for_selector("[data-frame='0']")
    activate("#page-next")
    page.wait_for_selector("[data-frame='120']")
    activate("#page-prev")
    page.wait_for_selector("[data-frame='0']")
    layout(page, mobile)
    record("Reject corrupt WAV, load a long take, cross five seconds in playback, turn a sheet and return",
           "Decode error in notes", "Second sheet starts on frame 120", "Long filename fits")
    assert not errors, errors
    bad = [(url, code) for url, code in resources if code >= 400]
    assert not bad, bad
    summary = dict(layout=initial_layout, custom_layout=custom_layout, console_errors=0, page_errors=0,
                   failed_requests=0, exports_verified=len(exports))
    flow = dict(name=name, route="/?localModel=1", viewport=page.viewport_size, dpr=page.evaluate("devicePixelRatio"),
                input="touch and keyboard" if mobile else "mouse and keyboard", steps=steps, screenshots=screens,
                status="pass")
    return summary, flow, inference, exports


def main() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    httpd, port = start_server()
    report = dict(schema_version=1, runner="playwright", target="local-static-dist", flows=[])
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--disable-webgpu", "--use-fake-device-for-media-stream"])
            for name, w, h in [("desktop", 1280, 900), ("mobile", 390, 844)]:
                mobile = name == "mobile"
                page = browser.new_page(viewport=dict(width=w,height=h), has_touch=mobile, is_mobile=mobile,
                                        device_scale_factor=3 if mobile else 1, accept_downloads=True)
                with tempfile.TemporaryDirectory() as td:
                    result, flow, signatures, exports = exercise(page, f"http://127.0.0.1:{port}/?localModel=1", Path(td), mobile)
                assert report.setdefault("exports", exports) == exports, exports
                assert report.setdefault("inference", signatures) == signatures, signatures
                report[name] = result
                report["flows"].append(flow)
                page.close()
            browser.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
    report["identical_exports_and_cues_across_viewports"] = True
    (QA_DIR / "frontend-review.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Studio desktop and mobile passed. See qa/frontend-review.json")


if __name__ == "__main__":
    main()
