"""Tests for native Blender 4.3-5.2+ Extension and Krita 5.x Lip-Sync Docker plugins."""

from __future__ import annotations

import configparser
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "plugins" / "krita-lipsync-2d"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from build_plugins import build_blender_zip, build_krita_zip, compile_krita_native_lib  # type: ignore[import-not-found]
from krita_lipsync_2d.document import (  # type: ignore[import-not-found]
    MouthSource,
    apply_cues_to_document,
    dedupe_cues_to_frames,
    detect_document_audio,
    detect_group_mode,
    find_mouth_sources,
    is_anime_source,
    match_group_children,
    normalize_mouth_name,
    same_node,
)
from krita_lipsync_2d.engine import (  # type: ignore[import-not-found]
    ANIME_VOWEL_TO_RHUBARB,
    MouthCue,
    NativeLipSyncEngine,
    OPENNESS3_TO_RHUBARB,
    OPENNESS4_TO_RHUBARB,
    RHUBARB_SHAPES,
    _load_native_lib,
    analyze_wav_native,
)
from lipsync_2d.model import LipSyncStudent, VocalGate, VocalGateConfig
from lipsync_2d.numpy_infer import NumpyLipSyncModel, analyze_wav_np, export_ls2d_weights, export_npz_weights


class _FreshWrapperNode:
    """Test double that mimics Krita 5.3.3 returning fresh wrapper objects per call (a is not b)."""

    def __init__(self, state: dict) -> None:
        self._s = state

    def uniqueId(self) -> str:
        return self._s["uid"]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _FreshWrapperNode) and self._s["uid"] == other._s["uid"]

    def name(self) -> str:
        return self._s["name"]

    def type(self) -> str:
        return self._s["type"]

    def animated(self) -> bool:
        return bool(self._s["animated"])

    def enableAnimation(self) -> None:
        self._s["animated"] = True

    def setVisible(self, vis: bool) -> None:
        self._s["visible"] = bool(vis)

    def parentNode(self) -> _FreshWrapperNode | None:
        p = self._s.get("parent")
        return _FreshWrapperNode(p) if p is not None else None

    def childNodes(self) -> list[_FreshWrapperNode]:
        return [_FreshWrapperNode(c) for c in self._s["children"]]

    def addChildNode(self, node: _FreshWrapperNode, above: _FreshWrapperNode | None) -> None:
        node._s["parent"] = self._s
        node._s["doc"] = self._s["doc"]
        children = self._s["children"]
        if above is None:
            children.insert(0, node._s)
        else:
            idx = next(i for i, c in enumerate(children) if c["uid"] == above._s["uid"])
            children.insert(idx + 1, node._s)

    def removeChildNode(self, node: _FreshWrapperNode) -> None:
        self._s["children"] = [c for c in self._s["children"] if c["uid"] != node._s["uid"]]

    def hasKeyframeAtTime(self, t: int) -> bool:
        return int(t) in self._s["frames"]

    def pixelData(self, x: int, y: int, w: int, h: int) -> bytes:
        doc = self._s["doc"]
        if self._s["animated"]:
            return self.pixelDataAtTime(x, y, w, h, doc.currentTime())
        return self._s["frames"].get(0, bytes(w * h * 4))

    def projectionPixelData(self, x: int, y: int, w: int, h: int) -> bytes:
        return self.pixelData(x, y, w, h)

    def pixelDataAtTime(self, x: int, y: int, w: int, h: int, t: int) -> bytes:
        frames = self._s["frames"]
        keys = [k for k in frames.keys() if k <= int(t)]
        if not keys:
            return bytes(w * h * 4)
        return frames[max(keys)][: w * h * 4]

    def setPixelData(self, data: bytes, x: int, y: int, w: int, h: int) -> None:
        doc = self._s["doc"]
        t = doc.currentTime() if self._s["animated"] else 0
        self._s["frames"][t] = bytes(data)


class _MockKritaDoc:
    def __init__(self, w: int = 32, h: int = 32, fps: int = 24, file_name: str = "") -> None:
        self._w = w
        self._h = h
        self._fps = fps
        self._time = 0
        self._end = 10
        self._file = file_name
        self._audio: list[str] = []
        self._uid_seq = 0
        self._root_state = self._make_state("root", "grouplayer")
        self._active_state: dict | None = None
        self.refreshed = False

    def _make_state(self, name: str, ntype: str) -> dict:
        self._uid_seq += 1
        return {
            "uid": f"node-{self._uid_seq}",
            "name": name,
            "type": ntype,
            "animated": False,
            "visible": True,
            "parent": None,
            "children": [],
            "frames": {},
            "doc": self,
        }

    def width(self) -> int: return self._w
    def height(self) -> int: return self._h
    def framesPerSecond(self) -> int: return self._fps
    def fileName(self) -> str: return self._file
    def audioTracks(self) -> list[str]: return list(self._audio)
    def setAudioTracks(self, tracks: list[str]) -> None: self._audio = list(tracks)
    def currentTime(self) -> int: return self._time
    def setCurrentTime(self, t: int) -> None: self._time = int(t)
    def fullClipRangeEndTime(self) -> int: return self._end
    def setFullClipRangeEndTime(self, t: int) -> None: self._end = int(t)
    def waitForDone(self) -> None: pass
    def refreshProjection(self) -> None: self.refreshed = True
    def rootNode(self) -> _FreshWrapperNode: return _FreshWrapperNode(self._root_state)
    def activeNode(self) -> _FreshWrapperNode | None:
        return _FreshWrapperNode(self._active_state) if self._active_state is not None else None
    def setActiveNode(self, node: _FreshWrapperNode) -> None:
        self._active_state = node._s
    def createNode(self, name: str, ntype: str) -> _FreshWrapperNode:
        return _FreshWrapperNode(self._make_state(name, ntype))


def test_krita_mouth_matching_and_fresh_wrapper_safety(tmp_path: Path) -> None:
    assert normalize_mouth_name("mouth_A") == "A"
    assert normalize_mouth_name("viseme_G") == "G"
    assert normalize_mouth_name("MBP") == "A"
    assert normalize_mouth_name("rest") == "X"

    wav_file = tmp_path / "line.wav"
    wav_file.write_bytes(b"RIFF")

    # Test .kra maindoc.xml audio auto-detection fallback
    kra_path = tmp_path / "scene.kra"
    with zipfile.ZipFile(kra_path, "w") as zf:
        zf.writestr("maindoc.xml", '<DOC><IMAGE><animation><audio masterChannelPath="line.wav"/></animation></IMAGE></DOC>')
    doc_kra = _MockKritaDoc(file_name=str(kra_path))
    assert detect_document_audio(doc_kra) == str(wav_file)

    # Test native doc.audioTracks() detection + fresh wrapper node comparison safety
    doc = _MockKritaDoc(w=16, h=16, fps=24)
    doc.setAudioTracks([str(wav_file)])
    assert detect_document_audio(doc) == str(wav_file)

    root = doc.rootNode()
    bg = doc.createNode("Background", "paintlayer")
    root.addChildNode(bg, None)
    doc.setActiveNode(bg)
    # Prove our mock exhibits the exact Krita 5.3.3 fresh-wrapper behavior
    assert doc.activeNode() is not doc.activeNode()
    assert same_node(doc.activeNode(), doc.activeNode())

    # 7-shape Preston Blair group with 'lip_' prefix (missing H/G to verify clean fallback & prefix strip!)
    pb_grp = doc.createNode("PB Mouths", "grouplayer")
    root.addChildNode(pb_grp, bg)
    pb_colors = {
        "lip_rest": bytes([10, 10, 10, 255]),
        "lip_MBP": bytes([200, 10, 10, 255]),
        "lip_etc": bytes([10, 200, 10, 255]),
        "lip_E": bytes([10, 10, 200, 255]),
        "lip_AI": bytes([200, 200, 10, 255]),
        "lip_O": bytes([200, 10, 200, 255]),
        "lip_U": bytes([10, 200, 200, 255]),
    }
    for name, px in pb_colors.items():
        n = doc.createNode(name, "paintlayer")
        pb_grp.addChildNode(n, None)
        n.setPixelData(px * (16 * 16), 0, 0, 16, 16)

    pb_map = match_group_children(pb_grp)
    assert len(pb_map) == 7 and pb_map["C"].name() == "lip_E"
    sources = find_mouth_sources(doc)
    assert len(sources) == 1 and sources[0].kind == "group"

    cues = [
        MouthCue(0.0, 0.1, "X"),
        MouthCue(0.1, 0.25, "A"),
        MouthCue(0.25, 0.4, "D"),
        MouthCue(0.4, 0.5, "G"),  # omitted in 7-shape rig -> falls back cleanly to F ("lip_U")
        MouthCue(0.5, 0.7, "X"),
    ]
    allocated: list[int] = []
    n_keys = apply_cues_to_document(
        doc,
        cues,
        sources[0],
        start_frame=0,
        duration_s=0.7,
        add_blank_frame_fn=lambda: allocated.append(doc.currentTime()),
    )
    assert n_keys == 5
    assert allocated == [f for f, _ in dedupe_cues_to_frames(cues, fps=24.0)]
    assert doc.refreshed is True
    assert same_node(doc.activeNode(), bg)
    assert doc.currentTime() == 0

    out_node = [c for c in doc.rootNode().childNodes() if c.name() == "Mouth (LipSync)"][0]
    assert out_node.animated() is True
    assert out_node.pixelDataAtTime(0, 0, 1, 1, 0) == pb_colors["lip_rest"]
    assert out_node.pixelDataAtTime(0, 0, 1, 1, 2) == pb_colors["lip_MBP"]
    assert out_node.pixelDataAtTime(0, 0, 1, 1, 6) == pb_colors["lip_AI"]
    assert out_node.pixelDataAtTime(0, 0, 1, 1, 10) == pb_colors["lip_U"]  # G -> F fallback

    # 9-frame animated reference mouth layer detection & baking
    anim_src = doc.createNode("Mouth Ref", "paintlayer")
    anim_src.enableAnimation()
    root.addChildNode(anim_src, None)
    for i in range(9):
        doc.setCurrentTime(i)
        anim_src.setPixelData(bytes([i * 20, 100, 50, 255]) * (16 * 16), 0, 0, 16, 16)
    doc.setCurrentTime(0)
    anim_sources = [s for s in find_mouth_sources(doc) if s.kind == "animated"]
    assert len(anim_sources) == 1 and len(anim_sources[0].matched_shapes) == 9
    n_anim_keys = apply_cues_to_document(doc, cues[:3], anim_sources[0], start_frame=24, duration_s=0.4)
    assert n_anim_keys == 3


def test_plugin_zip_builds_and_c11_parity(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = LipSyncStudent().eval()
    pt_path = tmp_path / "student.pt"
    torch.save({"config": model.config.__dict__, "model_state_dict": model.state_dict()}, pt_path)
    npz_fp32 = export_npz_weights(pt_path, tmp_path / "fp32.npz", dtype="float32")
    npz_fp16 = export_npz_weights(pt_path, tmp_path / "fp16.npz", dtype="float16")

    # Verify both plugin ZIP builders produce valid <7 MB self-contained archives
    out_dir = tmp_path / "dist"
    b_zip = build_blender_zip(npz_fp16, out_dir, version="0.4.0", blender_bin="")
    k_zip = build_krita_zip(npz_fp16, out_dir, version="0.4.0")

    assert b_zip.stat().st_size < 7 * 1024 * 1024
    assert k_zip.stat().st_size < 7 * 1024 * 1024

    with zipfile.ZipFile(b_zip, "r") as zf:
        names = set(zf.namelist())
        assert {"blender_manifest.toml", "__init__.py", "bake.py", "core_bridge.py", "core/numpy_infer.py", "core/scores.py", "weights/lipsync_student_fp16.npz"}.issubset(names)

    with zipfile.ZipFile(k_zip, "r") as zf:
        names = set(zf.namelist())
        # Krita PluginImporter strictly requires the explicit trailing-slash package dir entry!
        assert "krita_lipsync_2d/" in names
        assert "krita_lipsync_2d/__init__.py" in names
        assert "krita_lipsync_2d.desktop" in names
        assert "krita_lipsync_2d/core/scores.py" in names
        assert "krita_lipsync_2d/weights/lipsync_student_fp16.npz" in names
        cfg = configparser.ConfigParser()
        cfg.read_string(zf.read("krita_lipsync_2d.desktop").decode("utf-8"))
        assert cfg["Desktop Entry"]["X-KDE-Library"] == "krita_lipsync_2d"

    # Compile C11 native lib and verify <1e-5 parity vs pure-NumPy model
    native_dir = tmp_path / "native"
    compiled = compile_krita_native_lib(native_dir)
    if compiled is not None:
        import os

        old_env = os.environ.get("LIPSYNC_2D_NATIVE_LIB")
        os.environ["LIPSYNC_2D_NATIVE_LIB"] = str(compiled)
        try:
            lib = _load_native_lib()
            assert lib is not None
            eng = NativeLipSyncEngine(lib, npz_fp32)
            np_model = NumpyLipSyncModel.from_npz(npz_fp32)

            rng = np.random.default_rng(5)
            mel = (rng.standard_normal((80, 80)) * 0.5).astype(np.float32)
            v15_np, r9_np, mc_np = np_model.forward(mel)

            from array import array
            mel_arr = array("f", mel.reshape(-1).tolist())
            v15_c, r9_c, mc_c, n_out = eng.forward(mel_arr, 80)
            assert n_out == v15_np.shape[0]
            assert float(np.max(np.abs(np.asarray(v15_c).reshape(n_out, 15) - v15_np))) < 1e-5
            assert float(np.max(np.abs(np.asarray(r9_c).reshape(n_out, 9) - r9_np))) < 1e-5
            assert float(np.max(np.abs(np.asarray(mc_c).reshape(n_out, 3) - mc_np))) < 1e-5

            sample_wav = REPO_ROOT / "web" / "public" / "samples" / "phoneme_sweep.wav"
            if sample_wav.exists():
                c_c11, _ = analyze_wav_native(eng, sample_wav, denoise="auto")
                res_np = analyze_wav_np(np_model, sample_wav, denoise="auto")
                assert [(c.start, c.end, c.value) for c in c_c11] == [(c.start, c.end, c.value) for c in res_np.cues]
                a_c11, _ = analyze_wav_native(eng, sample_wav, denoise="auto", anime=True)
                assert res_np.anime_cues is not None
                assert [(c.start, c.end, c.value) for c in a_c11] == [
                    (c.start, c.end, ANIME_VOWEL_TO_RHUBARB[c.value]) for c in res_np.anime_cues
                ]
            eng.close()
        finally:
            if old_env is None:
                os.environ.pop("LIPSYNC_2D_NATIVE_LIB", None)
            else:
                os.environ["LIPSYNC_2D_NATIVE_LIB"] = old_env

    # If Blender binary is installed locally, validate the Blender extension ZIP directly
    blender_bin = shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
    if Path(blender_bin).exists():
        proc = subprocess.run([blender_bin, "--command", "extension", "validate", str(b_zip)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Blender extension validation failed:\n{proc.stdout}\n{proc.stderr}"


def test_krita_c11_edge_cases_and_validation(tmp_path: Path) -> None:
    import os
    import struct
    from array import array
    from krita_lipsync_2d.engine import load_wav_mono_f32  # type: ignore[import-not-found]

    # Malformed WAV with sample_rate=0, channels=0, or bits=4 must raise ValueError
    for tag, bad_hdr in (
        ("sr0", struct.pack("<HHIIHH", 1, 1, 0, 0, 2, 16)),
        ("ch0", struct.pack("<HHIIHH", 1, 0, 16000, 0, 0, 16)),
        ("b4", struct.pack("<HHIIHH", 1, 1, 16000, 8000, 0, 4)),
    ):
        bad_wav = tmp_path / f"{tag}.wav"
        bad_wav.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(bad_hdr) + 8 + 4) + b"WAVE" + b"fmt " + struct.pack("<I", len(bad_hdr)) + bad_hdr + b"data" + struct.pack("<I", 4) + b"\x00\x00\x00\x00")
        try:
            load_wav_mono_f32(bad_wav)
            raise AssertionError(f"Expected ValueError for {tag} WAV")
        except ValueError:
            pass

    # Valid 48 kHz 24-bit stereo WAV round-trip + C11 resampler + short-input guard
    sr = 48000
    t = np.arange(4800, dtype=np.float64) / sr
    sig = 0.4 * np.sin(2.0 * np.pi * 440.0 * t)
    i24 = np.round(sig * 8388607.0).astype(np.int32)
    raw24 = np.stack([(i24 & 0xFF).astype(np.uint8), ((i24 >> 8) & 0xFF).astype(np.uint8), ((i24 >> 16) & 0xFF).astype(np.uint8)], axis=1)
    st24 = np.concatenate([raw24, raw24], axis=1).tobytes()
    fmt24 = struct.pack("<HHIIHH", 1, 2, sr, sr * 6, 6, 24)
    wav24 = tmp_path / "st24_48k.wav"
    wav24.write_bytes(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt24) + 8 + len(st24)) + b"WAVE" + b"fmt " + struct.pack("<I", len(fmt24)) + fmt24 + b"data" + struct.pack("<I", len(st24)) + st24)
    mono, got_sr = load_wav_mono_f32(wav24)
    assert got_sr == sr and len(mono) == 4800 and abs(max(mono) - 0.4) < 1e-3

    # Invalid .npz weight shapes must raise ValueError cleanly before reaching C11
    compiled = compile_krita_native_lib(tmp_path / "native")
    if compiled is not None:
        old_env = os.environ.get("LIPSYNC_2D_NATIVE_LIB")
        os.environ["LIPSYNC_2D_NATIVE_LIB"] = str(compiled)
        try:
            lib = _load_native_lib()
            assert lib is not None
            bad_npz = tmp_path / "bad_shape.npz"
            np.savez(bad_npz, stem_w=np.zeros((10, 10), dtype=np.float16))
            try:
                NativeLipSyncEngine(lib, bad_npz)
                raise AssertionError("Expected ValueError on invalid .npz weight shape")
            except ValueError:
                pass

            # Valid model: t_10ms < 2 and empty audio return cleanly without crashing
            pt_path = tmp_path / "s.pt"
            m = LipSyncStudent().eval()
            torch.save({"config": m.config.__dict__, "model_state_dict": m.state_dict()}, pt_path)
            npz_ok = export_npz_weights(pt_path, tmp_path / "ok.npz", dtype="float16")
            eng = NativeLipSyncEngine(lib, npz_ok)
            v15, r9, mc, n_out = eng.forward(array("f", [0.0] * 80), 1)
            assert n_out == 0 and len(v15) == 0 and len(r9) == 0 and len(mc) == 0
            rs = eng.resample_16k(mono, sr)
            assert abs(len(rs) - 1600) <= 2
            # C11 STFT guard: win_len > 512 must return -1 safely (no stack overflow!)
            import ctypes
            dummy = (ctypes.c_float * 600)()
            assert lib.ls2d_stft_power_512(dummy, 600, 0, 600, 160, dummy, dummy) == -1
            eng.close()
        finally:
            if old_env is None:
                os.environ.pop("LIPSYNC_2D_NATIVE_LIB", None)
            else:
                os.environ["LIPSYNC_2D_NATIVE_LIB"] = old_env


def test_blender_bake_timing_slot_isolation_and_filter_clearing() -> None:
    import importlib.util
    import types

    # Load blender bake module directly with a stubbed relative core_bridge (no bpy required!)
    pkg_name = "_blender_lipsync_test_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT / "plugins" / "blender-lipsync-2d")]
    sys.modules[pkg_name] = pkg
    spec_cb = importlib.util.spec_from_file_location(f"{pkg_name}.core_bridge", REPO_ROOT / "plugins" / "blender-lipsync-2d" / "core_bridge.py")
    mod_cb = importlib.util.module_from_spec(spec_cb)
    sys.modules[f"{pkg_name}.core_bridge"] = mod_cb
    spec_cb.loader.exec_module(mod_cb)
    spec_bk = importlib.util.spec_from_file_location(f"{pkg_name}.bake", REPO_ROOT / "plugins" / "blender-lipsync-2d" / "bake.py")
    bake = importlib.util.module_from_spec(spec_bk)
    sys.modules[f"{pkg_name}.bake"] = bake
    spec_bk.loader.exec_module(bake)

    # 1. Extended-left VSE SoundStrip (negative left_handle_offset = -10 frames at 24 fps)
    class _Strip:
        left_handle = 10.0
        right_handle = 70.0
        left_handle_offset = -10.0
        content_trim_start = 0.0
        sound_offset = 0.0

    sf, t0, t1 = bake._strip_timing(_Strip(), fps=24.0)
    assert sf == 20 and t0 == 0.0 and abs(t1 - (50.0 / 24.0)) < 1e-6

    # Positive trim
    class _TrimStrip:
        left_handle = 15.0
        right_handle = 63.0
        left_handle_offset = 12.0
        content_trim_start = 0.0
        sound_offset = 0.5

    sf2, t02, t12 = bake._strip_timing(_TrimStrip(), fps=24.0)
    assert sf2 == 15 and abs(t02 - 1.0) < 1e-6 and abs(t12 - 3.0) < 1e-6

    # 2. Slotted Actions isolation + scoped interpolation + unconditional tree_node_filter clearing
    class _KP:
        def __init__(self, x: float, y: float, interp: str = "BEZIER") -> None:
            self.co = [x, y]
            self.interpolation = interp

    class _KPs(list):
        def remove(self, item, fast: bool = False) -> None:
            super().remove(item)

    class _FC:
        def __init__(self, path: str, kps: list[_KP]) -> None:
            self.data_path = path
            self.keyframe_points = _KPs(kps)
        def update(self) -> None: pass

    slot_a = types.SimpleNamespace(handle=1)
    slot_b = types.SimpleNamespace(handle=2)
    fc_a = _FC('modifiers["LipSync"].offset', [_KP(1, 1, "BEZIER"), _KP(5, 2, "BEZIER"), _KP(100, 9, "BEZIER")])
    fc_b = _FC('modifiers["LipSync"].offset', [_KP(5, 7, "BEZIER")])
    action = types.SimpleNamespace(
        layers=[types.SimpleNamespace(strips=[types.SimpleNamespace(channelbags=[
            types.SimpleNamespace(slot=slot_a, slot_handle=1, fcurves=[fc_a]),
            types.SimpleNamespace(slot=slot_b, slot_handle=2, fcurves=[fc_b]),
        ])])]
    )

    class _Mod:
        name = "LipSync"
        type = "GREASE_PENCIL_TIME"
        mode = "NORMAL"
        tree_node_filter = "Mouth"
        offset = 1
        def keyframe_insert(self, data_path: str, frame: int) -> None:
            fc_a.keyframe_points.append(_KP(float(frame), float(self.offset), "BEZIER"))

    mod = _Mod()
    mods = {"LipSync": mod}
    obj = types.SimpleNamespace(
        name="CharA",
        type="GREASEPENCIL",
        modifiers=mods,
        animation_data=types.SimpleNamespace(action=action, action_slot=slot_a),
    )
    from lipsync_2d.decode import MouthCue as CoreCue
    from lipsync_2d.numpy_infer import AnalysisResult
    res = AnalysisResult(
        cues=[CoreCue(0.0, 0.25, "A"), CoreCue(0.25, 0.5, "D")],
        viseme15_probs=np.zeros((25, 15), dtype=np.float32),
        rhubarb9_probs=np.zeros((25, 9), dtype=np.float32),
        mouth_curves=np.zeros((25, 3), dtype=np.float32),
        duration=0.5,
        denoise_strength=0.0,
        clip_snr_db=40.0,
    )
    n_k = bake.bake_grease_pencil(obj, res, fps=24.0, start_frame=1, layer_filter="")
    assert n_k == 2
    assert mod.tree_node_filter == ""  # cleared unconditionally!
    # Slot B untouched!
    assert len(fc_b.keyframe_points) == 1 and fc_b.keyframe_points[0].interpolation == "BEZIER"
    # Slot A keyframe at frame 100 outside baked range kept BEZIER, baked range [1..13] set CONSTANT!
    k100 = [kp for kp in fc_a.keyframe_points if kp.co[0] == 100.0][0]
    assert k100.interpolation == "BEZIER"
    baked = [kp for kp in fc_a.keyframe_points if kp.co[0] <= 20.0]
    assert len(baked) == 2 and all(kp.interpolation == "CONSTANT" for kp in baked)

    # Slotted Action with action_slot=None must return [] and NEVER touch other objects' channelbags!
    obj_unassigned = types.SimpleNamespace(
        name="CharC",
        animation_data=types.SimpleNamespace(action=action, action_slot=None),
    )
    assert bake._iter_owner_fcurves(obj_unassigned) == []
    assert bake._rna_escape('Mouth "Main" \\ 1') == 'Mouth \\"Main\\" \\\\ 1'

    # 3. Anime 5-vowel Shape Keys decode directly from viseme15_probs (not Rhubarb B -> i collapse)
    class _KB:
        def __init__(self, name: str) -> None:
            self.name = name
            self.value = 0.0
            self.keys: list[tuple[int, float]] = []

        def keyframe_insert(self, data_path: str, frame: int) -> None:
            self.keys.append((int(frame), float(self.value)))

    kbs = {ch: _KB(ch) for ch in ("ん", "あ", "い", "う", "え", "お")}
    sk_obj = types.SimpleNamespace(
        name="AnimeMesh",
        type="MESH",
        data=types.SimpleNamespace(shape_keys=types.SimpleNamespace(key_blocks=kbs, animation_data=None)),
    )
    # Deliberately make Rhubarb cues all 'B' while viseme15_probs has sil -> aa -> ih -> sil
    v15 = np.full((20, 15), 1e-4, dtype=np.float32)
    v15[0:4, 0] = 0.95    # sil -> N
    v15[4:10, 10] = 0.92  # aa  -> a
    v15[10:16, 12] = 0.92 # ih  -> i
    v15[16:20, 0] = 0.95  # sil -> N
    v15 /= v15.sum(axis=-1, keepdims=True)
    res_anime = AnalysisResult(
        cues=[CoreCue(0.0, 0.4, "B")],
        viseme15_probs=v15,
        rhubarb9_probs=np.zeros((20, 9), dtype=np.float32),
        mouth_curves=np.zeros((20, 3), dtype=np.float32),
        duration=0.4,
        denoise_strength=0.0,
        clip_snr_db=40.0,
    )
    n_sk = bake.bake_shape_keys(sk_obj, res_anime, fps=24.0, start_frame=1, include_curves=False)
    assert n_sk == 4
    active_seq = [
        next(ch for ch, kb in kbs.items() if kb.keys[idx][1] == 1.0)
        for idx in range(len(kbs["あ"].keys))
    ]
    assert active_seq == ["ん", "あ", "い", "ん"]


def test_krita_anime_5vowel_group_and_score_input(tmp_path: Path) -> None:
    from krita_lipsync_2d.engine import analyze_audio_file  # type: ignore[import-not-found]

    doc = _MockKritaDoc(w=8, h=8, fps=24)
    root = doc.rootNode()
    grp = doc.createNode("アニメ口パク", "grouplayer")
    root.addChildNode(grp, None)
    colors = {
        "ん": bytes([1, 1, 1, 255]),
        "あ": bytes([200, 10, 10, 255]),
        "い": bytes([10, 200, 10, 255]),
        "う": bytes([10, 10, 200, 255]),
        "え": bytes([200, 200, 10, 255]),
        "お": bytes([200, 10, 200, 255]),
    }
    for name, px in colors.items():
        n = doc.createNode(name, "paintlayer")
        grp.addChildNode(n, None)
        n.setPixelData(px * 64, 0, 0, 8, 8)

    matched = match_group_children(grp)
    assert matched["X"].name() == "ん" and matched["A"].name() == "ん"
    assert matched["D"].name() == "あ" and matched["E"].name() == "お" and matched["F"].name() == "う"

    ust_path = tmp_path / "miku.ust"
    ust_path.write_text("[#SETTING]\nTempo=120\n[#0000]\nLength=480\nLyric=ま\n[#0001]\nLength=480\nLyric=お\n", encoding="utf-8")
    cues, dur = analyze_audio_file(ust_path)
    assert [c.value for c in cues] == ["A", "D", "E"]
    assert abs(dur - 1.0) < 0.01
    sources = find_mouth_sources(doc)
    assert len(sources) == 1
    assert is_anime_source(sources[0]) is True
    assert apply_cues_to_document(doc, cues, sources[0], duration_s=dur) == 3

    # Direct anime=True score decoding maps through viseme15 (N->X, a->D, o->E)
    cues_anime, dur_anime = analyze_audio_file(ust_path, anime=True)
    assert [c.value for c in cues_anime] == ["X", "D", "E"]
    assert abs(dur_anime - 1.0) < 0.01


def test_vocal_gate_npz_ls2d_and_c11_parity(tmp_path: Path) -> None:
    import os
    from array import array

    torch.manual_seed(17)
    student = LipSyncStudent().eval()
    st_pt = tmp_path / "student.pt"
    torch.save({"config": student.config.__dict__, "model_state_dict": student.state_dict()}, st_pt)

    vg_cfg = VocalGateConfig(channels=48, dilations=(1, 2, 4, 8, 16, 32), lookahead_frames=2, dropout=0.0)
    vg = VocalGate(vg_cfg).eval()
    vg_pt = tmp_path / "vgate.pt"
    torch.save({"config": vg_cfg.__dict__, "model_state_dict": vg.state_dict()}, vg_pt)

    npz_vg = export_npz_weights(st_pt, tmp_path / "student_vg_q4.npz", quant="q4", vocal_gate_path=vg_pt, vgate_quant="q8")
    ls2d_vg = export_ls2d_weights(npz_vg, tmp_path / "student_vg_q4.ls2d", quant="q4", vgate_quant="q8")
    assert b"VGAT" in ls2d_vg.read_bytes()

    np_model = NumpyLipSyncModel.from_npz(npz_vg)
    assert np_model.has_vocal_gate

    rng = np.random.default_rng(7)
    mel = (rng.standard_normal((80, 80)) * 0.5).astype(np.float32)
    pv_np = np_model.forward_vocal_gate(mel)
    assert pv_np is not None and pv_np.shape == (40,)

    compiled = compile_krita_native_lib(tmp_path / "native_vg")
    if compiled is not None:
        old_env = os.environ.get("LIPSYNC_2D_NATIVE_LIB")
        os.environ["LIPSYNC_2D_NATIVE_LIB"] = str(compiled)
        try:
            lib = _load_native_lib()
            assert lib is not None
            eng = NativeLipSyncEngine(lib, npz_vg)
            assert eng.has_vocal_gate
            pv_c, n_vg = eng.forward_vgate(array("f", mel.reshape(-1).tolist()), 80)
            assert n_vg == 40
            assert float(np.max(np.abs(np.asarray(pv_c, dtype=np.float32) - pv_np))) < 1e-5
            eng.close()
        finally:
            if old_env is None:
                os.environ.pop("LIPSYNC_2D_NATIVE_LIB", None)
            else:
                os.environ["LIPSYNC_2D_NATIVE_LIB"] = old_env


def test_krita_kuchipaku_openness_detection_tsukuyomi_ymm4_and_c11_parity(tmp_path: Path) -> None:
    import os
    from krita_lipsync_2d.engine import analyze_audio_file  # type: ignore[import-not-found]

    doc = _MockKritaDoc(w=8, h=8, fps=24)
    root = doc.rootNode()

    # 1. Tsukuyomi-chan / PSDTool 4-level group with '*' radio prefixes + expressive distractors
    tyc_grp = doc.createNode("!口", "grouplayer")
    root.addChildNode(tyc_grp, None)
    tyc_layers = {
        "*閉": bytes([10, 10, 10, 255]),
        "*小": bytes([60, 120, 60, 255]),
        "*中": bytes([180, 180, 40, 255]),
        "*大": bytes([240, 60, 60, 255]),
        "*ほほえみ": bytes([100, 100, 200, 255]),
        "*むっ": bytes([200, 100, 200, 255]),
    }
    for name, px in tyc_layers.items():
        n = doc.createNode(name, "paintlayer")
        tyc_grp.addChildNode(n, None)
        n.setPixelData(px * 64, 0, 0, 8, 8)
    assert detect_group_mode(tyc_grp) == "openness4"
    tyc_map = match_group_children(tyc_grp)
    assert tyc_map["X"].name() == "*閉"
    assert tyc_map["B"].name() == "*小"
    assert tyc_map["C"].name() == "*中"
    assert tyc_map["D"].name() == "*大"

    # 2. Parenthesized Japanese PSDTool names: 通常（閉）..通常（大）
    par_grp = doc.createNode("口（笑顔）", "grouplayer")
    root.addChildNode(par_grp, None)
    for nm in ("01_通常（閉）", "02_通常（小）", "03_通常（中）", "04_通常（大）"):
        par_grp.addChildNode(doc.createNode(nm, "paintlayer"), None)
    assert detect_group_mode(par_grp) == "openness4"

    # 3. 3-level classic Japanese anime timesheet (閉 / 半開 / 開)
    ani3_grp = doc.createNode("口パク3枚", "grouplayer")
    root.addChildNode(ani3_grp, None)
    for nm in ("閉", "半開", "開"):
        ani3_grp.addChildNode(doc.createNode(nm, "paintlayer"), None)
    assert detect_group_mode(ani3_grp) == "openness3"
    m3 = match_group_children(ani3_grp)
    assert m3["X"].name() == "閉" and m3["C"].name() == "半開" and m3["D"].name() == "開"

    # 4. YMM4 dot-indexed + bare-stem open convention inside a mouth group (通常.0, 通常.1, 通常.2, 通常)
    ymm4_grp = doc.createNode("口", "grouplayer")
    root.addChildNode(ymm4_grp, None)
    for nm in ("通常.0.png", "通常.1.png", "通常.2.png", "通常.png"):
        ymm4_grp.addChildNode(doc.createNode(nm, "paintlayer"), None)
    assert detect_group_mode(ymm4_grp) == "openness4"
    my4 = match_group_children(ymm4_grp)
    assert my4["X"].name() == "通常.0.png" and my4["B"].name() == "通常.1.png" and my4["C"].name() == "通常.2.png" and my4["D"].name() == "通常.png"

    # 5. Full-width numeric layers inside mouth group vs unrelated numbered Background group (must NOT false-trigger!)
    num_mouth = doc.createNode("mouth", "grouplayer")
    root.addChildNode(num_mouth, None)
    for nm in ("００", "０１", "０２"):
        num_mouth.addChildNode(doc.createNode(nm, "paintlayer"), None)
    assert detect_group_mode(num_mouth) == "openness3"

    bg_grp = doc.createNode("Background", "grouplayer")
    root.addChildNode(bg_grp, None)
    for nm in ("00", "01", "02", "03"):
        bg_grp.addChildNode(doc.createNode(nm, "paintlayer"), None)
    assert match_group_children(bg_grp) == {}

    sources = find_mouth_sources(doc)
    modes_by_label = {s.label: s.mode for s in sources}
    assert modes_by_label["!口"] == "openness4"
    assert modes_by_label["口（笑顔）"] == "openness4"
    assert modes_by_label["口パク3枚"] == "openness3"
    assert modes_by_label["口"] == "openness4"
    assert modes_by_label["mouth"] == "openness3"
    assert "Background" not in modes_by_label

    # 6. C11 bit-exact openness4 & openness3 parity vs Python NumPy on real Japanese demo WAV
    sample_wav = REPO_ROOT / "web" / "public" / "samples" / "ja_demo.wav"
    compiled = compile_krita_native_lib(tmp_path / "native_open")
    if compiled is not None and sample_wav.exists():
        torch.manual_seed(19)
        st = LipSyncStudent().eval()
        pt = tmp_path / "st_open.pt"
        torch.save({"config": st.config.__dict__, "model_state_dict": st.state_dict()}, pt)
        npz = export_npz_weights(pt, tmp_path / "st_open.npz", dtype="float32")
        old_env = os.environ.get("LIPSYNC_2D_NATIVE_LIB")
        os.environ["LIPSYNC_2D_NATIVE_LIB"] = str(compiled)
        try:
            lib = _load_native_lib()
            assert lib is not None
            eng = NativeLipSyncEngine(lib, npz)
            np_model = NumpyLipSyncModel.from_npz(npz)
            res_np = analyze_wav_np(np_model, sample_wav, denoise="auto")
            assert res_np.openness4_cues is not None and res_np.openness3_cues is not None

            c4_c11, _ = analyze_wav_native(eng, sample_wav, denoise="auto", mode="openness4")
            c3_c11, _ = analyze_wav_native(eng, sample_wav, denoise="auto", mode="openness3")
            assert [(c.start, c.end, c.value) for c in c4_c11] == [
                (c.start, c.end, OPENNESS4_TO_RHUBARB[c.value]) for c in res_np.openness4_cues
            ]
            assert [(c.start, c.end, c.value) for c in c3_c11] == [
                (c.start, c.end, OPENNESS3_TO_RHUBARB[c.value]) for c in res_np.openness3_cues
            ]

            tyc_src = next(s for s in sources if s.label == "!口")
            n_k = apply_cues_to_document(doc, c4_c11, tyc_src, duration_s=res_np.duration)
            assert n_k >= 1
            eng.close()
        finally:
            if old_env is None:
                os.environ.pop("LIPSYNC_2D_NATIVE_LIB", None)
            else:
                os.environ["LIPSYNC_2D_NATIVE_LIB"] = old_env

    # Score input works with openness4 & openness3
    ust = tmp_path / "kuchi.ust"
    ust.write_text("[#SETTING]\nTempo=120\n[#0000]\nLength=480\nLyric=ま\n[#0001]\nLength=480\nLyric=き\n[#0002]\nLength=480\nLyric=お\n", encoding="utf-8")
    sc4, _ = analyze_audio_file(ust, mode="openness4")
    sc3, _ = analyze_audio_file(ust, mode="openness3")
    assert set(c.value for c in sc4).issubset({"X", "B", "C", "D"})
    assert set(c.value for c in sc3).issubset({"X", "C", "D"})


def test_blender_kuchipaku_openness_shape_keys_and_gp() -> None:
    import importlib.util
    import types

    pkg_name = "_blender_lipsync_openness_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(REPO_ROOT / "plugins" / "blender-lipsync-2d")]
    sys.modules[pkg_name] = pkg
    spec_cb = importlib.util.spec_from_file_location(f"{pkg_name}.core_bridge", REPO_ROOT / "plugins" / "blender-lipsync-2d" / "core_bridge.py")
    mod_cb = importlib.util.module_from_spec(spec_cb)
    sys.modules[f"{pkg_name}.core_bridge"] = mod_cb
    spec_cb.loader.exec_module(mod_cb)
    spec_bk = importlib.util.spec_from_file_location(f"{pkg_name}.bake", REPO_ROOT / "plugins" / "blender-lipsync-2d" / "bake.py")
    bake = importlib.util.module_from_spec(spec_bk)
    sys.modules[f"{pkg_name}.bake"] = bake
    spec_bk.loader.exec_module(bake)

    class _KB:
        def __init__(self, name: str) -> None:
            self.name = name
            self.value = 0.0
            self.keys: list[tuple[int, float]] = []

        def keyframe_insert(self, data_path: str, frame: int) -> None:
            self.keys.append((int(frame), float(self.value)))

    v15 = np.full((24, 15), 1e-4, dtype=np.float32)
    v15[0:4, 0] = 0.95    # sil -> closed
    v15[4:9, 12] = 0.92   # ih  -> small (4L) / half (3L)
    v15[9:14, 11] = 0.92  # E   -> mid (4L)   / half (3L)
    v15[14:19, 10] = 0.92 # aa  -> open (4L)  / open (3L)
    v15[19:24, 0] = 0.95  # sil -> closed
    v15 /= v15.sum(axis=-1, keepdims=True)
    mc = np.zeros((24, 3), dtype=np.float32)
    mc[4:9, 0] = 0.30
    mc[9:14, 0] = 0.55
    mc[14:19, 0] = 0.92

    from lipsync_2d.decode import MouthCue as CoreCue
    from lipsync_2d.numpy_infer import AnalysisResult

    res = AnalysisResult(
        cues=[CoreCue(0.0, 0.48, "B")],
        viseme15_probs=v15,
        rhubarb9_probs=np.zeros((24, 9), dtype=np.float32),
        mouth_curves=mc,
        duration=0.48,
        denoise_strength=0.0,
        clip_snr_db=40.0,
    )

    # 4-level Japanese Shape Keys (閉/小/中/大)
    kbs4 = {nm: _KB(nm) for nm in ("口_閉", "口_小", "口_中", "口_大")}
    obj4 = types.SimpleNamespace(
        name="Tsukuyomi4",
        type="MESH",
        data=types.SimpleNamespace(shape_keys=types.SimpleNamespace(key_blocks=kbs4, animation_data=None)),
    )
    assert bake.bake_shape_keys(obj4, res, fps=24.0, start_frame=1, include_curves=False) == 5
    seq4 = [next(nm for nm, kb in kbs4.items() if kb.keys[i][1] == 1.0) for i in range(len(kbs4["口_閉"].keys))]
    assert seq4 == ["口_閉", "口_小", "口_中", "口_大", "口_閉"]

    # 3-level Japanese Shape Keys (閉/半開/開)
    kbs3 = {nm: _KB(nm) for nm in ("閉", "半開", "開")}
    obj3 = types.SimpleNamespace(
        name="Anime3",
        type="MESH",
        data=types.SimpleNamespace(shape_keys=types.SimpleNamespace(key_blocks=kbs3, animation_data=None)),
    )
    assert bake.bake_shape_keys(obj3, res, fps=24.0, start_frame=1, include_curves=False) == 4
    seq3 = [next(nm for nm, kb in kbs3.items() if kb.keys[i][1] == 1.0) for i in range(len(kbs3["閉"].keys))]
    assert seq3 == ["閉", "半開", "開", "閉"]

    # GPv3 Grease Pencil bake in openness4 mode (frames 1..4)
    gp_keys: list[tuple[int, int]] = []
    class _GPMod:
        name = "LipSync"
        type = "GREASE_PENCIL_TIME"
        mode = "NORMAL"
        tree_node_filter = ""
        offset = 1
        def keyframe_insert(self, data_path: str, frame: int) -> None:
            gp_keys.append((int(frame), int(self.offset)))

    gp_obj = types.SimpleNamespace(
        name="TsukuyomiGP",
        type="GREASEPENCIL",
        modifiers={"LipSync": _GPMod()},
        animation_data=None,
    )
    assert bake.bake_grease_pencil(gp_obj, res, fps=24.0, start_frame=1, mouth_set="openness4") == 5
    assert [off for _, off in gp_keys] == [1, 2, 3, 4, 1]


def test_krita_extends_clip_range_before_writing_and_verifies_readback() -> None:
    """Regression for Krita 5.3.3 KisAnimUtils clip-end truncation past default 0–100 frame range."""
    doc = _MockKritaDoc(w=8, h=8, fps=24)
    doc.setFullClipRangeEndTime(100)  # Fresh Krita 5.3.3 default
    root = doc.rootNode()
    grp = doc.createNode("口", "grouplayer")
    root.addChildNode(grp, None)
    colors = {
        "閉": bytes([10, 10, 10, 255]),
        "小": bytes([50, 180, 50, 255]),
        "中": bytes([200, 180, 30, 255]),
        "大": bytes([240, 40, 40, 255]),
    }
    for name, px in colors.items():
        n = doc.createNode(name, "paintlayer")
        grp.addChildNode(n, None)
        n.setPixelData(px * 64, 0, 0, 8, 8)
    src = find_mouth_sources(doc)[0]
    assert src.mode == "openness4"

    # Build a 21.78s timeline (522 frames at 24 fps) extending far beyond default end=100
    cues = [
        MouthCue(0.0, 2.5, "X"),
        MouthCue(2.5, 4.5, "D"),
        MouthCue(4.5, 6.0, "B"),
        MouthCue(6.0, 9.0, "C"),
        MouthCue(9.0, 14.0, "X"),
        MouthCue(14.0, 16.5, "D"),
        MouthCue(16.5, 19.0, "C"),
        MouthCue(19.0, 21.78, "X"),
    ]

    # Enforce Krita 5.3.3 invariant: add_blank_frame refuses frames beyond fullClipRangeEndTime()!
    saw_end_before_first_write: list[int] = []
    def strict_add_blank() -> None:
        t = doc.currentTime()
        saw_end_before_first_write.append(doc.fullClipRangeEndTime())
        assert t <= doc.fullClipRangeEndTime(), f"Krita KisAnimUtils SAFE ASSERT: t={t} > end={doc.fullClipRangeEndTime()}"

    n_written = apply_cues_to_document(
        doc, cues, src, start_frame=0, duration_s=21.78, add_blank_frame_fn=strict_add_blank
    )
    assert n_written == 8
    assert saw_end_before_first_write[0] >= 523
    out_node = next(c for c in root.childNodes() if c.name() == "Mouth (LipSync)")
    expected_frames = dedupe_cues_to_frames(cues, fps=24.0, start_frame=0)
    assert len(expected_frames) == 8
    for fr, shp in expected_frames:
        assert out_node.hasKeyframeAtTime(fr), f"Missing keyframe at frame {fr}"
        expected_px = {"X": colors["閉"], "B": colors["小"], "C": colors["中"], "D": colors["大"]}[shp]
        assert out_node.pixelDataAtTime(0, 0, 1, 1, fr) == expected_px


def test_krita_releases_child_nodes_wrappers_for_clean_shutdown() -> None:
    """Regression for Krita 5.3.3 macOS KisTileDataStore SIGABRT when Node.childNodes() wrappers leak."""
    from krita_lipsync_2d.document import release_mouth_sources  # type: ignore[import-not-found]

    spawned: list[_WrapperNode] = []

    class _WrapperNode:
        def __init__(self, target: _MockKritaNode, *, from_children: bool = False) -> None:
            self._t = target
            self.from_children = from_children
            self.deleted = False
            if from_children:
                spawned.append(self)

        def deleteLater(self) -> None:
            self.deleted = True

        def childNodes(self) -> list[_WrapperNode]:
            return [_WrapperNode(c, from_children=True) for c in self._t.childNodes()]

        def __getattr__(self, name: str):
            return getattr(self._t, name)

    doc = _MockKritaDoc(w=4, h=4, fps=24)
    root = doc.rootNode()
    bg = doc.createNode("Background", "paintlayer")
    root.addChildNode(bg, None)
    grp = doc.createNode("口", "grouplayer")
    root.addChildNode(grp, None)
    for name in ("閉", "小", "中", "大", "extra_note"):
        n = doc.createNode(name, "paintlayer")
        grp.addChildNode(n, None)
        n.setPixelData(bytes([20, 40, 60, 255]) * 16, 0, 0, 4, 4)

    orig_root_fn = doc.rootNode
    doc.rootNode = lambda: _WrapperNode(orig_root_fn(), from_children=False)  # type: ignore[method-assign]
    sources = find_mouth_sources(doc)
    kept_ids = {id(s.node) for s in sources}
    assert spawned, "Expected childNodes() wrappers to be created"
    assert all(w.deleted for w in spawned if id(w) not in kept_ids)
    assert all(not w.deleted for w in spawned if id(w) in kept_ids)

    cues = [MouthCue(0.0, 0.5, "X"), MouthCue(0.5, 1.0, "D")]
    n_written = apply_cues_to_document(doc, cues, sources[0], start_frame=0, duration_s=1.0)
    assert n_written == 2
    release_mouth_sources(sources)
    assert all(w.deleted for w in spawned), "Unreleased childNodes() wrapper leaked!"




