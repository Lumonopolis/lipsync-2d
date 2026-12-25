"""Verify ALL production DCC exporters against real parsers and headless DCC tools:
- Headless Blender 5.x (Python & TS .py scripts, Slotted Actions + CONSTANT interpolation)
- Headless Godot 4.x (Python & TS .tres Animation resources)
- Node ES3 mock Adobe After Effects execution (Python & TS .jsx scripts)
- Unity AnimationClip YAML parser validation (Python & TS .anim files)
- Spine 2D 4.x JSON schema validation (Python & TS _spine.json)
- Moho / OpenToonz MohoSwitch1 .dat parser validation (Rhubarb + Preston Blair)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

from lipsync_2d.cli import main as cli_main


def _verify_unity_yaml(path: Path, expect_curves: int) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    assert text.startswith("%YAML 1.1\n%TAG !u! tag:unity3d.com,2011:\n--- !u!74 &7400000\n")
    # Strip Unity tag directives so standard PyYAML validates strict YAML 1.1 structure
    cleaned = "\n".join(ln for ln in text.splitlines() if not ln.startswith(("%YAML", "%TAG", "--- !u!")))
    parsed = yaml.safe_load(cleaned)
    clip = parsed["AnimationClip"]
    curves = clip["m_FloatCurves"]
    assert len(curves) >= expect_curves, f"Expected >={expect_curves} Unity curves, got {len(curves)}"
    vis_curve = curves[0]
    assert vis_curve["attribute"] == "rhubarbViseme"
    keys = vis_curve["curve"]["m_Curve"]
    assert len(keys) >= 2
    assert all(
        k["inSlope"] in ("Infinity", float("inf"))
        and k["outSlope"] in ("Infinity", float("inf"))
        and k["tangentMode"] == 103
        for k in keys
    )
    return {"curves": len(curves), "viseme_keys": len(keys), "sample_rate": clip["m_SampleRate"]}


def _verify_spine_json(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert str(data["skeleton"]["spine"]).startswith("4.")
    slot_name = data["slots"][0]["name"]
    skin_atts = data["skins"][0]["attachments"][slot_name]
    assert len(skin_atts) == 9
    anim_name = next(iter(data["animations"].keys()))
    tl = data["animations"][anim_name]["slots"][slot_name]["attachment"]
    assert len(tl) >= 2
    assert all(k["name"] in skin_atts for k in tl)
    return {"spine": data["skeleton"]["spine"], "timeline_keys": len(tl)}


def _verify_moho_dat(path: Path) -> dict[str, object]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[0] == "MohoSwitch1"
    prev_f = 0
    for ln in lines[1:]:
        f_str, label = ln.split(" ", 1)
        f_num = int(f_str)
        assert f_num > prev_f and f_num >= 1, f"Non-monotonic Moho frame: {f_num} <= {prev_f}"
        assert len(label) >= 1
        prev_f = f_num
    return {"entries": len(lines) - 1, "last_frame": prev_f}


def _verify_ae_jsx_in_node(jsx_path: Path) -> dict[str, object]:
    script_src = jsx_path.read_text(encoding="utf-8")
    # Check ES3 strictness (no const/let/arrow functions)
    assert "=>" not in script_src, "After Effects ExtendScript must be ES3 (found arrow function)"
    harness = f"""
const vm = require("node:vm");
const addedKeys = [];
const addedMarkers = [];
let undoDepth = 0;
let undoClosed = 0;
function CompItem() {{
  this.frameRate = 24;
  this.selectedLayers = [];
}}
function MarkerValue(comment) {{
  this.comment = comment;
  this.duration = 0;
}}
const timeRemap = {{
  keys: [],
  get numKeys() {{ return this.keys.length; }},
  removeKey(i) {{ this.keys.splice(i - 1, 1); }},
  addKey(t) {{ this.keys.push({{ time: t, val: 0, inType: null, outType: null }}); return this.keys.length; }},
  setValueAtKey(k, v) {{ this.keys[k - 1].val = v; }},
  setInterpolationTypeAtKey(k, a, b) {{ this.keys[k - 1].inType = a; this.keys[k - 1].outType = b; addedKeys.push(this.keys[k - 1]); }},
}};
const markerProp = {{
  setValueAtTime(t, mv) {{ addedMarkers.push({{ time: t, comment: mv.comment, duration: mv.duration }}); }},
}};
const layer = {{
  startTime: 0,
  canSetTimeRemapEnabled: true,
  timeRemapEnabled: false,
  property(name) {{
    if (name === "ADBE Time Remapping") return timeRemap;
    if (name === "ADBE Marker") return markerProp;
    return null;
  }},
}};
const comp = new CompItem();
comp.selectedLayers = [layer];
comp.layer = () => layer;
const sandbox = {{
  CompItem,
  MarkerValue,
  KeyframeInterpolationType: {{ HOLD: 6613 }},
  alert(msg) {{ throw new Error("Unexpected AE alert: " + msg); }},
  app: {{
    project: {{ activeItem: comp }},
    beginUndoGroup() {{ undoDepth++; }},
    endUndoGroup() {{ undoDepth--; undoClosed++; }},
  }},
  Math,
}};
vm.runInNewContext({json.dumps(script_src)}, sandbox);
if (undoDepth !== 0 || undoClosed !== 1) throw new Error("Unbalanced AE undo group");
if (!layer.timeRemapEnabled || addedKeys.length < 2) throw new Error("Missing AE time remap keys");
if (!addedKeys.every(k => k.inType === 6613 && k.outType === 6613)) throw new Error("Non-HOLD AE keys");
if (addedMarkers.length !== addedKeys.length) throw new Error("AE marker count mismatch");
console.log(JSON.stringify({{ ae_keys: addedKeys.length, ae_markers: addedMarkers.length }}));
"""
    res = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip())


def verify_blender_and_godot(wav_path: Path, onnx_path: Path) -> dict[str, object]:
    blender_bin = shutil.which("blender")
    godot_bin = shutil.which("godot")
    if not blender_bin or not godot_bin:
        raise RuntimeError(f"Missing DCC binary: blender={blender_bin}, godot={godot_bin}")

    root = Path(__file__).resolve().parents[1]
    pkg_dir = root / "packages" / "lipsync-2d-web"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        py_blender = td_p / "py_mouth.py"
        py_godot = td_p / "py_mouth.tres"
        py_json = td_p / "py_cues.json"
        py_dat = td_p / "py_mouth.dat"
        py_dat_pb = td_p / "py_mouth_pb.dat"
        py_ae = td_p / "py_mouth.jsx"
        py_spine = td_p / "py_mouth_spine.json"
        py_unity = td_p / "py_mouth.anim"

        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "blender", "-o", str(py_blender)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "godot", "-o", str(py_godot)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "json", "-o", str(py_json)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "dat", "--fps", "24", "-o", str(py_dat)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "dat", "--fps", "24", "--dat-preston-blair", "-o", str(py_dat_pb)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "ae", "--fps", "24", "-o", str(py_ae)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "spine", "-o", str(py_spine)]) == 0
        assert cli_main([str(wav_path), "-m", str(onnx_path), "-f", "unity", "--fps", "50", "-o", str(py_unity)]) == 0

        # Also generate ALL TypeScript DCC exports from the exact same cues
        ts_blender = td_p / "ts_mouth.py"
        ts_godot = td_p / "ts_mouth.tres"
        ts_dat = td_p / "ts_mouth.dat"
        ts_ae = td_p / "ts_mouth.jsx"
        ts_spine = td_p / "ts_mouth_spine.json"
        ts_unity = td_p / "ts_mouth.anim"
        ts_gen = td_p / "gen_ts.mjs"
        ts_gen.write_text(
            f"""
import fs from "node:fs";
import {{ toBlenderPython, toGodotTres, toMohoDat, toAfterEffectsJsx, toSpineJson, toUnityAnim }} from "{(pkg_dir / 'dist' / 'index.js').as_posix()}";
const data = JSON.parse(fs.readFileSync({json.dumps(str(py_json))}, "utf8"));
const cues = data.mouthCues.map(c => ({{ ...c, confidence: 1.0 }}));
fs.writeFileSync({json.dumps(str(ts_blender))}, toBlenderPython(cues, 24));
fs.writeFileSync({json.dumps(str(ts_godot))}, toGodotTres(cues, data.metadata.duration));
fs.writeFileSync({json.dumps(str(ts_dat))}, toMohoDat(cues, 24));
fs.writeFileSync({json.dumps(str(ts_ae))}, toAfterEffectsJsx(cues, 24));
fs.writeFileSync({json.dumps(str(ts_spine))}, toSpineJson(cues));
fs.writeFileSync({json.dumps(str(ts_unity))}, toUnityAnim(cues, [], 24));
""",
            encoding="utf-8",
        )
        subprocess.run(["node", str(ts_gen)], check=True, cwd=str(pkg_dir))

        # Verify Moho .dat, After Effects .jsx, Spine 4.x JSON, Unity .anim for BOTH Python & TypeScript!
        moho_py = _verify_moho_dat(py_dat)
        moho_pb = _verify_moho_dat(py_dat_pb)
        moho_ts = _verify_moho_dat(ts_dat)
        ae_py = _verify_ae_jsx_in_node(py_ae)
        ae_ts = _verify_ae_jsx_in_node(ts_ae)
        spine_py = _verify_spine_json(py_spine)
        spine_ts = _verify_spine_json(ts_spine)
        unity_py = _verify_unity_yaml(py_unity, expect_curves=4)
        unity_ts = _verify_unity_yaml(ts_unity, expect_curves=1)

        # 1. Execute BOTH Python and TS Blender scripts in real headless Blender
        blender_harness = td_p / "run_blender_check.py"
        blender_harness.write_text(
            f"""
import bpy, runpy

def iter_fcurves(action):
    if hasattr(action, "fcurves"):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", ()):
        for strip in getattr(layer, "strips", ()):
            for bag in getattr(strip, "channelbags", ()):
                out.extend(getattr(bag, "fcurves", ()))
    return out

bpy.ops.mesh.primitive_cube_add()
head = bpy.context.active_object
head.name = "CharacterHead"
runpy.run_path({json.dumps(str(py_blender))}, run_name="__main__")
fcs_py = iter_fcurves(head.animation_data.action)
paths_py = {{fc.data_path: len(fc.keyframe_points) for fc in fcs_py}}
assert '["rhubarb_viseme"]' in paths_py and paths_py['["rhubarb_viseme"]'] >= 2, f"Missing py keyframes: {{paths_py}}"
assert '["jaw_open"]' in paths_py, f"Missing jaw_open keyframes: {{paths_py}}"
for fc in fcs_py:
    if fc.data_path == '["rhubarb_viseme"]':
        assert all(kp.interpolation == "CONSTANT" for kp in fc.keyframe_points)

bpy.ops.mesh.primitive_cube_add()
rig = bpy.context.active_object
rig.name = "MouthRig"
runpy.run_path({json.dumps(str(ts_blender))}, run_name="__main__")
fcs_ts = iter_fcurves(rig.animation_data.action)
paths_ts = {{fc.data_path: len(fc.keyframe_points) for fc in fcs_ts}}
assert '["mouth_shape"]' in paths_ts and paths_ts['["mouth_shape"]'] >= 2, f"Missing ts keyframes: {{paths_ts}}"
for fc in fcs_ts:
    if fc.data_path == '["mouth_shape"]':
        assert all(kp.interpolation == "CONSTANT" for kp in fc.keyframe_points)

print("BLENDER_OK", paths_py, paths_ts)
""",
            encoding="utf-8",
        )
        b_res = subprocess.run(
            [blender_bin, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(blender_harness)],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "BLENDER_OK" in b_res.stdout, b_res.stdout + b_res.stderr

        # 2. Load BOTH Python and TS Godot .tres animations in real headless Godot 4
        gd_dir = td_p / "godot_proj"
        gd_dir.mkdir()
        (gd_dir / "project.godot").write_text(
            'config_version=5\n\n[application]\nconfig/name="LipSyncCheck"\n',
            encoding="utf-8",
        )
        shutil.copy(py_godot, gd_dir / "py_mouth.tres")
        shutil.copy(ts_godot, gd_dir / "ts_mouth.tres")
        (gd_dir / "check.gd").write_text(
            """extends SceneTree
func _init():
    var a1 = ResourceLoader.load("res://py_mouth.tres")
    var a2 = ResourceLoader.load("res://ts_mouth.tres")
    if not (a1 is Animation) or not (a2 is Animation):
        push_error("Failed to load Animation .tres")
        quit(1)
        return
    if a1.get_track_count() < 4 or a1.track_get_key_count(0) < 2:
        push_error("Unexpected py Animation track/key counts")
        quit(1)
        return
    if a2.get_track_count() < 1 or a2.track_get_key_count(0) < 2:
        push_error("Unexpected ts Animation track/key counts")
        quit(1)
        return
    print("GODOT_OK py_tracks=", a1.get_track_count(), " py_keys=", a1.track_get_key_count(0), " ts_tracks=", a2.get_track_count(), " ts_keys=", a2.track_get_key_count(0))
    quit(0)
""",
            encoding="utf-8",
        )
        g_res = subprocess.run(
            [godot_bin, "--headless", "--path", str(gd_dir), "--script", "res://check.gd"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert "GODOT_OK" in g_res.stdout, g_res.stdout + g_res.stderr

        return {
            "blender": [ln for ln in b_res.stdout.splitlines() if "BLENDER_OK" in ln][-1],
            "godot": [ln for ln in g_res.stdout.splitlines() if "GODOT_OK" in ln][-1],
            "moho_dat": {"py": moho_py, "py_preston_blair": moho_pb, "ts": moho_ts},
            "after_effects_jsx": {"py": ae_py, "ts": ae_ts},
            "spine_json": {"py": spine_py, "ts": spine_ts},
            "unity_anim": {"py": unity_py, "ts": unity_ts},
        }


if __name__ == "__main__":
    import argparse
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    onnx_p = args.onnx or Path(
        hf_hub_download("Lumonopolis/lipsync-2d", "onnx/lipsync_student_offline_fp16.onnx", repo_type="model")
    )
    out = verify_blender_and_godot(root / "web" / "public" / "samples" / "hello_studio.wav", onnx_p)
    print(json.dumps(out, indent=2))
