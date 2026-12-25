# lipsync-2d-web

Real-time 2D lip-sync inference (`onnxruntime-web` WASM/WebGPU), adaptive BGM/noise causal 80-bin Log-Mel frontend, Viterbi cue decoder, interactive cue-timeline editing helpers, and 10 production DCC exporters.

- **Live Browser Studio (HF Space):** https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio
- **ONNX Weights (Apache-2.0):** https://huggingface.co/Lumonopolis/lipsync-2d
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lipsync-2d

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

Runs a `6.55 MB` FP16 ONNX model across 7 languages (`en, es, fr, de, zh, ko, ja`) at `~1.5 ms`/frame (`11–16×` real-time) in browser WASM with `<1e-5` Python↔TypeScript parity.
