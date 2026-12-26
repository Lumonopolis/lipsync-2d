# lipsync-2d-web

Real-time 2D lip-sync inference (`onnxruntime-web` WASM/WebGPU), adaptive BGM/noise suppression, interactive cue-timeline editing helpers, and 10 export formats (After Effects, Moho, Spine, Unity, Godot, Blender, Live2D, and Rhubarb JSON/TSV/XML; the Browser Studio adds PNG sequence `.zip`).

- **Live Browser Studio (HF Space):** https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio
- **ONNX Weights (Apache-2.0):** https://huggingface.co/Lumonopolis/lipsync-2d
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lipsync-2d

## Install

Download `lipsync-2d-web-0.3.0.tgz` from [GitHub Releases](https://github.com/Lumonopolis/lipsync-2d/releases) (`npm` currently hosts `0.1.0`):

```bash
npm install ./lipsync-2d-web-0.3.0.tgz
```

Serve the matching `onnxruntime-web` `.mjs` and `.wasm` runtime files at `wasmPaths` (for example `/ort/`; see [`web/scripts/copy-ort-wasm.mjs`](../../web/scripts/copy-ort-wasm.mjs) for the Studio copy step). The offline and streaming FP16 ONNX models are separate downloads.

## Usage

```ts
import {
  LipSyncEngine,
  moveCueBoundary,
  setCueShape,
  toAfterEffectsJsx,
  toMohoDat,
  toRhubarbJson,
  toSpineJson,
  toUnityAnim,
} from "lipsync-2d-web";

const engine = new LipSyncEngine({ wasmPaths: "/ort/" });
await engine.loadModel(
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_offline_fp16.onnx",
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_streaming_fp16.onnx",
);

const result = await engine.analyzeAudio(audioBuffer, audioBuffer.sampleRate, { denoise: "auto" });
const edited = moveCueBoundary(setCueShape(result.rhubarbCues, 2, "A"), 3, 0.5, 24);
const aeJsx = toAfterEffectsJsx(edited, 24);
const mohoDat = toMohoDat(edited, 24);
const spineJson = toSpineJson(edited, "dialogue");
const unityAnim = toUnityAnim(edited, result.frames, 24, "dialogue");
const rhubarbJson = toRhubarbJson(edited, result.duration, "voice.wav");
```

The offline FP16 model is `6.55 MiB`. The separate streaming FP16 model processes a `20 ms` frame in about `1.5 ms` in browser WASM across 7 languages (`en, es, fr, de, zh, ko, ja`), matching the Python `lipsync-2d` package.
