import { N_MELS } from "./constants.js";

export interface SimdWasmOutputs {
  viseme15Logits: Float32Array;
  rhubarb9Logits: Float32Array;
  mouthCurves: Float32Array;
  frames: number;
}

interface SimdExports extends WebAssembly.Exports {
  memory: WebAssembly.Memory;
  ls2d_get_io_ptr: () => number;
  ls2d_load_ls2d: (srcPtr: number, byteLen: number) => number;
  ls2d_forward_offline: (
    melPtr: number,
    t10: number,
    v15Ptr: number,
    r9Ptr: number,
    mcPtr: number,
    scratchPtr: number,
  ) => number;
  ls2d_stream_reset: () => void;
  ls2d_stream_step: (
    melPtr: number,
    t10: number,
    v15Ptr: number,
    r9Ptr: number,
    mcPtr: number,
  ) => number;
  ls2d_has_vgate?: () => number;
  ls2d_vgate_offline?: (
    rawMelPtr: number,
    t10: number,
    probsPtr: number,
    scratchPtr: number,
  ) => number;
}

export function isLs2dBuffer(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 64 &&
    bytes[0] === 0x4c && // 'L'
    bytes[1] === 0x53 && // 'S'
    bytes[2] === 0x32 && // '2'
    bytes[3] === 0x44    // 'D'
  );
}

/**
 * Zero-dependency 27 KB WebAssembly SIMD128 inference runner for compact .ls2d weights.
 * Runs offline & O(1) ring-buffer streaming at ~0.38-0.47 ms/frame without onnxruntime-web.
 */
export class SimdWasmRunner {
  private exports: SimdExports | null = null;
  private ioBase = 0;

  isLoaded(): boolean {
    return this.exports !== null;
  }

  hasVocalGate(): boolean {
    return this.exports?.ls2d_has_vgate !== undefined && this.exports.ls2d_has_vgate() !== 0;
  }

  private ensureMemory(requiredBytes: number): void {
    const ex = this.exports;
    if (!ex) return;
    const cur = ex.memory.buffer.byteLength;
    if (cur < requiredBytes) {
      const pages = Math.ceil((requiredBytes - cur) / 65536);
      ex.memory.grow(pages);
    }
  }

  async load(wasmBytes: Uint8Array, ls2dBytes: Uint8Array): Promise<void> {
    if (!isLs2dBuffer(ls2dBytes)) {
      throw new Error("Invalid .ls2d weight archive (missing LS2D header).");
    }
    const instantiated = await WebAssembly.instantiate(
      wasmBytes as unknown as BufferSource,
      {},
    );
    const ex = instantiated.instance.exports as SimdExports;
    this.exports = ex;

    const loadPtr = ex.ls2d_get_io_ptr();
    // Reserve raw buffer + unpacked ~15 MiB FP32 arena + streaming ring buffers
    this.ensureMemory(loadPtr + ls2dBytes.byteLength + 20 * 1024 * 1024);
    new Uint8Array(ex.memory.buffer, loadPtr, ls2dBytes.byteLength).set(ls2dBytes);

    const rc = ex.ls2d_load_ls2d(loadPtr, ls2dBytes.byteLength);
    if (rc !== 0) {
      this.exports = null;
      throw new Error(`lipsync2d SIMD WASM failed to load .ls2d weights (code ${rc})`);
    }
    this.ioBase = ex.ls2d_get_io_ptr();
    // 16-frame warmup triggers V8 Liftoff->TurboFan tier-up before the first real clip
    const warmMel = new Float32Array(32 * N_MELS);
    this.forwardOffline(warmMel, 32);
    ex.ls2d_stream_reset();
  }

  forwardOffline(mel: Float32Array, t10: number): SimdWasmOutputs {
    const ex = this.exports;
    if (!ex) {
      throw new Error("SimdWasmRunner is not loaded.");
    }
    if (t10 < 2) {
      return {
        viseme15Logits: new Float32Array(0),
        rhubarb9Logits: new Float32Array(0),
        mouthCurves: new Float32Array(0),
        frames: 0,
      };
    }

    const t50 = Math.floor(t10 / 2);
    const melBytes = t10 * N_MELS * 4;
    const v15Bytes = t50 * 15 * 4;
    const r9Bytes = t50 * 9 * 4;
    const mcBytes = t50 * 3 * 4;
    const scratchBytes = (t50 + 4) * (160 + 288 + 288 + 576) * 4 + 65536;

    const melPtr = this.ioBase;
    const v15Ptr = (melPtr + melBytes + 15) & ~15;
    const r9Ptr = (v15Ptr + v15Bytes + 15) & ~15;
    const mcPtr = (r9Ptr + r9Bytes + 15) & ~15;
    const scratchPtr = (mcPtr + mcBytes + 15) & ~15;

    this.ensureMemory(scratchPtr + scratchBytes);
    new Float32Array(ex.memory.buffer, melPtr, t10 * N_MELS).set(mel.subarray(0, t10 * N_MELS));

    const nOut = ex.ls2d_forward_offline(melPtr, t10, v15Ptr, r9Ptr, mcPtr, scratchPtr);
    if (nOut < 0) {
      throw new Error(`SIMD WASM offline forward failed (code ${nOut})`);
    }

    return {
      viseme15Logits: new Float32Array(ex.memory.buffer, v15Ptr, nOut * 15).slice(),
      rhubarb9Logits: new Float32Array(ex.memory.buffer, r9Ptr, nOut * 9).slice(),
      mouthCurves: new Float32Array(ex.memory.buffer, mcPtr, nOut * 3).slice(),
      frames: nOut,
    };
  }

  forwardVocalGateOffline(rawMel: Float32Array, t10: number): Float32Array {
    const ex = this.exports;
    if (!ex || !ex.ls2d_vgate_offline || !this.hasVocalGate() || t10 < 2) {
      return new Float32Array(0);
    }
    const t50 = Math.floor(t10 / 2);
    const melBytes = t10 * N_MELS * 4;
    const outBytes = t50 * 4;
    const scratchBytes = (t50 + 8) * (160 + 256 + 256 + 512) * 4 + 65536;

    const melPtr = this.ioBase;
    const outPtr = (melPtr + melBytes + 15) & ~15;
    const scratchPtr = (outPtr + outBytes + 15) & ~15;

    this.ensureMemory(scratchPtr + scratchBytes);
    new Float32Array(ex.memory.buffer, melPtr, t10 * N_MELS).set(rawMel.subarray(0, t10 * N_MELS));

    const nOut = ex.ls2d_vgate_offline(melPtr, t10, outPtr, scratchPtr);
    if (nOut < 0) {
      throw new Error(`SIMD WASM VocalGate offline forward failed (code ${nOut})`);
    }
    return new Float32Array(ex.memory.buffer, outPtr, nOut).slice();
  }

  streamReset(): void {
    this.exports?.ls2d_stream_reset();
  }

  streamStep(mel: Float32Array, t10: number): SimdWasmOutputs {
    const ex = this.exports;
    if (!ex) {
      throw new Error("SimdWasmRunner is not loaded.");
    }
    if (t10 < 2) {
      return {
        viseme15Logits: new Float32Array(0),
        rhubarb9Logits: new Float32Array(0),
        mouthCurves: new Float32Array(0),
        frames: 0,
      };
    }

    const t50 = Math.floor(t10 / 2);
    const melBytes = t10 * N_MELS * 4;
    const v15Bytes = t50 * 15 * 4;
    const r9Bytes = t50 * 9 * 4;
    const mcBytes = t50 * 3 * 4;

    const melPtr = this.ioBase;
    const v15Ptr = (melPtr + melBytes + 15) & ~15;
    const r9Ptr = (v15Ptr + v15Bytes + 15) & ~15;
    const mcPtr = (r9Ptr + r9Bytes + 15) & ~15;

    this.ensureMemory(mcPtr + mcBytes + 4096);
    new Float32Array(ex.memory.buffer, melPtr, t10 * N_MELS).set(mel.subarray(0, t10 * N_MELS));

    const nOut = ex.ls2d_stream_step(melPtr, t10, v15Ptr, r9Ptr, mcPtr);
    if (nOut < 0) {
      throw new Error(`SIMD WASM stream step failed (code ${nOut})`);
    }

    return {
      viseme15Logits: new Float32Array(ex.memory.buffer, v15Ptr, nOut * 15).slice(),
      rhubarb9Logits: new Float32Array(ex.memory.buffer, r9Ptr, nOut * 9).slice(),
      mouthCurves: new Float32Array(ex.memory.buffer, mcPtr, nOut * 3).slice(),
      frames: nOut,
    };
  }

  dispose(): void {
    this.exports = null;
    this.ioBase = 0;
  }
}
