# lipsync-2d-web

Real-time 2D lip-sync in the browser for 7-language speech and Vocaloid or anime singing. It ships a `35.3 KiB` (`36.2 KB`) zero-dependency SIMD128 WebAssembly kernel (`lipsync2d_simd.wasm`) that runs `1.93 MiB` `Q4_g64` + `VocalGate v4e` `.ls2d` weights at `0.38–0.47 ms` per 20 ms frame (`42–53×` real-time), with an optional `onnxruntime-web` fallback for older browsers. The package also bundles adaptive BGM and noise suppression, vocal-synth score parsers (`.ustx`, `.svp`, `.ust`, `.vsqx`, `.lab`), direct 5-vowel anime (`ん あ い う え お`) and Japanese kuchipaku openness decoding, interactive cue editing helpers, and 12 production exporters.

- **Live Browser Studio:** https://huggingface.co/spaces/Lumonopolis/lipsync-2d-studio
- **Weights (Apache-2.0):** https://huggingface.co/Lumonopolis/lipsync-2d
- **Repository & Benchmarks:** https://github.com/Lumonopolis/lipsync-2d

## Install

```bash
npm install lipsync-2d-web
```

## Fast path: 35.3 KiB SIMD128 WASM + 1.93 MiB `.ls2d` weights

Copy `node_modules/lipsync-2d-web/wasm/lipsync2d_simd.wasm` into your static assets (for example `/wasm/lipsync2d_simd.wasm`) and load the compact `v0.5` `.ls2d` archive directly. You don't need to serve the 29 MB `onnxruntime-web` WASM bundle when using `.ls2d`.

```ts
import {
  LipSyncEngine,
  parseScoreText,
  toAfterEffectsJsx,
  toLive2DMotion3Json,
  toPsdToolkitLab,
} from "lipsync-2d-web";

const engine = new LipSyncEngine({ simdWasmUrl: "/wasm/lipsync2d_simd.wasm" });
await engine.loadSimdModel(
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/lipsync_student_q4.ls2d",
);

const result = await engine.analyzeAudio(audioBuffer, audioBuffer.sampleRate, { denoise: "auto" });
const live2dMotion = toLive2DMotion3Json(result.frames, result.rhubarbCues, 30, true, true);
const aviutlLab = toPsdToolkitLab(result.rhubarbCues, true);
const aeJsx = toAfterEffectsJsx(result.rhubarbCues, 24);

// Or convert an OpenUtau / SynthV / UTAU / VOCALOID score directly with zero audio inference
const score = parseScoreText(ustxText, "vocal.ustx");
```

## Optional ONNX Runtime Web fallback

If you need WebGPU or prefer standard `.onnx` weights, serve the matching `onnxruntime-web` runtime files at `wasmPaths` (see [`web/scripts/copy-ort-wasm.mjs`](../../web/scripts/copy-ort-wasm.mjs)) and pass `.onnx` URLs to `engine.loadModel(...)`.

```ts
const engine = new LipSyncEngine({ wasmPaths: "/ort/" });
await engine.loadModel(
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_offline_fp16.onnx",
  "https://huggingface.co/Lumonopolis/lipsync-2d/resolve/main/onnx/lipsync_student_streaming_fp16.onnx",
);
```
