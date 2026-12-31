import {
  CAUSAL_LEFT_PAD,
  DEFAULT_EMA_DECAY,
  DEFAULT_MEL_MEAN,
  DEFAULT_MEL_STD,
  DEFAULT_MEL_VAR,
  F_MAX,
  F_MIN,
  HOP_LENGTH,
  MEL_EPS,
  N_FFT,
  N_FREQ_BINS,
  N_MELS,
  SAMPLE_RATE,
  WIN_LENGTH,
} from "./constants.js";

export type MelStandardization = "fixed" | "causal" | "utterance" | "none";
export type DenoiseMode = "auto" | "on" | "off";

export interface MelExtractionOptions {
  causal?: boolean;
  standardize?: MelStandardization;
  eps?: number;
}

export interface MelSpectrogramResult {
  data: Float32Array;
  frames: number;
  bins: number;
}

export interface RobustMelResult extends MelSpectrogramResult {
  hardNonSpeech: Uint8Array;
  softNonSpeech: Uint8Array;
  denoiseStrength: number;
  clipSnrDb: number;
  rawData?: Float32Array | undefined;
}

const SLANEY_F_SP = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ = 1000.0;
const SLANEY_MIN_LOG_MEL = SLANEY_MIN_LOG_HZ / SLANEY_F_SP;
const SLANEY_LOGSTEP = Math.log(6.4) / 27.0;

export function hzToMelSlaney(hz: number): number {
  if (hz < SLANEY_MIN_LOG_HZ) {
    return hz / SLANEY_F_SP;
  }
  return SLANEY_MIN_LOG_MEL + Math.log(hz / SLANEY_MIN_LOG_HZ) / SLANEY_LOGSTEP;
}

export function melToHzSlaney(mel: number): number {
  if (mel < SLANEY_MIN_LOG_MEL) {
    return mel * SLANEY_F_SP;
  }
  return SLANEY_MIN_LOG_HZ * Math.exp(SLANEY_LOGSTEP * (mel - SLANEY_MIN_LOG_MEL));
}

function sinc(x: number): number {
  if (Math.abs(x) < 1e-12) {
    return 1.0;
  }
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

function lanczosKernel(x: number, lobes = 3): number {
  const ax = Math.abs(x);
  if (ax >= lobes) {
    return 0.0;
  }
  return sinc(x) * sinc(x / lobes);
}

/**
 * Downmix multi-channel audio to mono and resample to 16,000 Hz using a
 * Lanczos-3 windowed-sinc filter with anti-aliasing cutoff scaling.
 */
export function resampleTo16kMono(
  input: Float32Array | readonly Float32Array[],
  sourceSampleRate: number,
  targetSampleRate = SAMPLE_RATE,
): Float32Array {
  if (sourceSampleRate <= 0 || !Number.isFinite(sourceSampleRate)) {
    throw new RangeError(`Invalid sourceSampleRate: ${sourceSampleRate}`);
  }

  let mono: Float32Array;
  if (input instanceof Float32Array) {
    mono = input;
  } else {
    if (input.length === 0) {
      return new Float32Array(0);
    }
    const len = input[0]?.length ?? 0;
    mono = new Float32Array(len);
    const chCount = input.length;
    for (let c = 0; c < chCount; c++) {
      const ch = input[c];
      if (!ch) continue;
      for (let i = 0; i < len; i++) {
        mono[i] = (mono[i] ?? 0) + (ch[i] ?? 0);
      }
    }
    const inv = 1 / chCount;
    for (let i = 0; i < len; i++) {
      mono[i] = (mono[i] ?? 0) * inv;
    }
  }

  if (mono.length === 0) {
    return new Float32Array(0);
  }
  if (sourceSampleRate === targetSampleRate) {
    return new Float32Array(mono);
  }

  const ratio = sourceSampleRate / targetSampleRate;
  const outLength = Math.max(1, Math.round(mono.length / ratio));
  const out = new Float32Array(outLength);
  const lobes = 3;
  const filterScale = ratio > 1 ? 1 / ratio : 1;
  const radius = Math.ceil(lobes / filterScale);

  for (let i = 0; i < outLength; i++) {
    const center = i * ratio;
    const start = Math.max(0, Math.floor(center) - radius);
    const end = Math.min(mono.length - 1, Math.ceil(center) + radius);
    let acc = 0;
    let weightSum = 0;
    for (let j = start; j <= end; j++) {
      const w = lanczosKernel((center - j) * filterScale, lobes);
      if (w !== 0) {
        acc += (mono[j] ?? 0) * w;
        weightSum += w;
      }
    }
    out[i] = weightSum !== 0 ? acc / weightSum : 0;
  }

  return out;
}

/**
 * Periodic Hann window matching torch.hann_window(length, periodic=True).
 */
export function createHannWindow(length = WIN_LENGTH): Float32Array {
  const win = new Float32Array(length);
  for (let n = 0; n < length; n++) {
    win[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / length));
  }
  return win;
}

/**
 * Build an [nMels, nFft / 2 + 1] row-major Slaney Mel filterbank matching
 * librosa.filters.mel(..., norm="slaney", htk=False) and Python features.py.
 */
export function createSlaneyMelFilterbank(
  sampleRate = SAMPLE_RATE,
  nFft = N_FFT,
  nMels = N_MELS,
  fMin = F_MIN,
  fMax = F_MAX,
): Float32Array {
  const nBins = Math.floor(nFft / 2) + 1;
  const weights = new Float32Array(nMels * nBins);

  const melMin = hzToMelSlaney(fMin);
  const melMax = hzToMelSlaney(fMax);
  const melPoints = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    const mel = melMin + ((melMax - melMin) * i) / (nMels + 1);
    melPoints[i] = melToHzSlaney(mel);
  }

  const fftFreqs = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    fftFreqs[k] = (k * sampleRate) / nFft;
  }

  for (let m = 0; m < nMels; m++) {
    const fLower = melPoints[m]!;
    const fCenter = melPoints[m + 1]!;
    const fUpper = melPoints[m + 2]!;
    const denomLower = fCenter - fLower;
    const denomUpper = fUpper - fCenter;
    const enorm = 2.0 / (fUpper - fLower);
    const rowOffset = m * nBins;

    for (let k = 0; k < nBins; k++) {
      const f = fftFreqs[k]!;
      const lowerSlope = denomLower > 0 ? (f - fLower) / denomLower : 0;
      const upperSlope = denomUpper > 0 ? (fUpper - f) / denomUpper : 0;
      const val = Math.max(0, Math.min(lowerSlope, upperSlope)) * enorm;
      weights[rowOffset + k] = val;
    }
  }

  return weights;
}

/**
 * Precomputed radix-2 Cooley-Tukey 512-point real-to-power-spectrum FFT.
 */
export class Radix2PowerFFT {
  readonly size: number;
  readonly nBins: number;
  private readonly bitRev: Uint16Array;
  private readonly cosTable: Float64Array;
  private readonly sinTable: Float64Array;
  private readonly re: Float64Array;
  private readonly im: Float64Array;

  constructor(size = N_FFT) {
    if ((size & (size - 1)) !== 0 || size < 2) {
      throw new RangeError(`FFT size must be a power of 2, got ${size}`);
    }
    this.size = size;
    this.nBins = size / 2 + 1;
    this.bitRev = new Uint16Array(size);
    const log2 = Math.round(Math.log2(size));
    for (let i = 0; i < size; i++) {
      let rev = 0;
      for (let b = 0; b < log2; b++) {
        rev = (rev << 1) | ((i >> b) & 1);
      }
      this.bitRev[i] = rev;
    }

    const half = size / 2;
    this.cosTable = new Float64Array(half);
    this.sinTable = new Float64Array(half);
    for (let k = 0; k < half; k++) {
      const angle = (-2 * Math.PI * k) / size;
      this.cosTable[k] = Math.cos(angle);
      this.sinTable[k] = Math.sin(angle);
    }

    this.re = new Float64Array(size);
    this.im = new Float64Array(size);
  }

  computePowerSpectrum(frame: Float32Array, outPower: Float32Array): void {
    const n = this.size;
    const re = this.re;
    const im = this.im;
    const bitRev = this.bitRev;

    for (let i = 0; i < n; i++) {
      const r = bitRev[i]!;
      re[i] = r < frame.length ? frame[r]! : 0;
      im[i] = 0;
    }

    for (let len = 2; len <= n; len <<= 1) {
      const half = len >> 1;
      const step = n / len;
      for (let start = 0; start < n; start += len) {
        for (let k = 0; k < half; k++) {
          const twIdx = k * step;
          const wr = this.cosTable[twIdx]!;
          const wi = this.sinTable[twIdx]!;
          const evenIdx = start + k;
          const oddIdx = evenIdx + half;
          const oddRe = re[oddIdx]!;
          const oddIm = im[oddIdx]!;
          const tr = wr * oddRe - wi * oddIm;
          const ti = wr * oddIm + wi * oddRe;
          re[oddIdx] = re[evenIdx]! - tr;
          im[oddIdx] = im[evenIdx]! - ti;
          re[evenIdx] = re[evenIdx]! + tr;
          im[evenIdx] = im[evenIdx]! + ti;
        }
      }
    }

    for (let k = 0; k < this.nBins; k++) {
      const rk = re[k]!;
      const ik = im[k]!;
      outPower[k] = rk * rk + ik * ik;
    }
  }
}

export class LogMelExtractor {
  readonly sampleRate = SAMPLE_RATE;
  readonly winLength = WIN_LENGTH;
  readonly hopLength = HOP_LENGTH;
  readonly nFft = N_FFT;
  readonly nMels = N_MELS;
  readonly nBins = N_FREQ_BINS;

  private readonly window: Float32Array;
  private readonly melBank: Float32Array;
  private readonly fft: Radix2PowerFFT;
  private readonly paddedFrame: Float32Array;
  private readonly powerBuf: Float32Array;

  constructor() {
    this.window = createHannWindow(WIN_LENGTH);
    this.melBank = createSlaneyMelFilterbank(SAMPLE_RATE, N_FFT, N_MELS, F_MIN, F_MAX);
    this.fft = new Radix2PowerFFT(N_FFT);
    this.paddedFrame = new Float32Array(N_FFT);
    this.powerBuf = new Float32Array(N_FREQ_BINS);
  }

  /**
   * Compute log(mel + eps) for a single 400-sample frame (unstandardized).
   */
  computeFrameLogMel(
    samples: Float32Array,
    offset: number,
    outMel: Float32Array,
    outOffset = 0,
    eps = MEL_EPS,
  ): void {
    this.paddedFrame.fill(0);
    for (let i = 0; i < WIN_LENGTH; i++) {
      this.paddedFrame[i] = (samples[offset + i] ?? 0) * this.window[i]!;
    }
    this.fft.computePowerSpectrum(this.paddedFrame, this.powerBuf);

    for (let m = 0; m < N_MELS; m++) {
      const bankRow = m * N_FREQ_BINS;
      let energy = 0;
      for (let k = 0; k < N_FREQ_BINS; k++) {
        energy += this.melBank[bankRow + k]! * this.powerBuf[k]!;
      }
      outMel[outOffset + m] = Math.log(Math.max(0, energy) + eps);
    }
  }

  /**
   * Extract [T_10ms, 80] Log-Mel spectrogram from 16 kHz mono PCM matching
   * Python's `extract_log_mel_np` bit-for-bit.
   */
  extract(pcm16k: Float32Array, options: MelExtractionOptions = {}): MelSpectrogramResult {
    const causal = options.causal ?? true;
    const standardize = options.standardize ?? "fixed";
    const eps = options.eps ?? MEL_EPS;

    if (pcm16k.length === 0) {
      return { data: new Float32Array(0), frames: 0, bins: N_MELS };
    }

    const cleanPcm = sanitizeFinitePcm(pcm16k);
    let padded: Float32Array;
    if (causal) {
      padded = new Float32Array(CAUSAL_LEFT_PAD + cleanPcm.length);
      padded.set(cleanPcm, CAUSAL_LEFT_PAD);
    } else {
      const half = Math.floor(N_FFT / 2);
      padded = new Float32Array(cleanPcm.length + 2 * half);
      padded.set(cleanPcm, half);
    }

    if (padded.length < WIN_LENGTH) {
      return { data: new Float32Array(0), frames: 0, bins: N_MELS };
    }

    const numFrames = 1 + Math.floor((padded.length - WIN_LENGTH) / HOP_LENGTH);
    if (numFrames <= 0) {
      return { data: new Float32Array(0), frames: 0, bins: N_MELS };
    }

    const out = new Float32Array(numFrames * N_MELS);
    for (let t = 0; t < numFrames; t++) {
      this.computeFrameLogMel(padded, t * HOP_LENGTH, out, t * N_MELS, eps);
    }

    if (standardize === "fixed") {
      standardizeFixedInPlace(out);
    } else if (standardize === "causal") {
      standardizeCausalEmaInPlace(out, numFrames, N_MELS);
    } else if (standardize === "utterance") {
      standardizeUtteranceInPlace(out, numFrames, N_MELS);
    }

    return { data: out, frames: numFrames, bins: N_MELS };
  }

  /**
   * Extract Log-Mel spectrogram with adaptive speech-band HPF + dual-floor Mel-Wiener suppressor
   * matching Python's `extract_robust_log_mel_np` to <1e-5.
   */
  extractRobust(
    pcm16k: Float32Array,
    denoise: DenoiseMode = "auto",
    options: MelExtractionOptions = {},
  ): RobustMelResult {
    const causal = options.causal ?? true;
    const standardize = options.standardize ?? "fixed";
    const eps = options.eps ?? MEL_EPS;

    if (pcm16k.length === 0) {
      return {
        data: new Float32Array(0),
        frames: 0,
        bins: N_MELS,
        hardNonSpeech: new Uint8Array(0),
        softNonSpeech: new Uint8Array(0),
        denoiseStrength: 0,
        clipSnrDb: 60,
      };
    }

    if (denoise === "off") {
      const cleanPcm = sanitizeFinitePcm(pcm16k);
      const base = this.extract(cleanPcm, options);
      const n50 = Math.floor(base.frames / 2);
      return {
        ...base,
        hardNonSpeech: new Uint8Array(n50),
        softNonSpeech: new Uint8Array(n50),
        denoiseStrength: 0,
        clipSnrDb: 60,
        rawData: standardize === "fixed" ? base.data : undefined,
      };
    }

    const cleanInput = sanitizeFinitePcm(pcm16k);
    let padded: Float32Array;
    if (causal) {
      padded = new Float32Array(CAUSAL_LEFT_PAD + cleanInput.length);
      padded.set(cleanInput, CAUSAL_LEFT_PAD);
    } else {
      const half = Math.floor(N_FFT / 2);
      padded = new Float32Array(cleanInput.length + 2 * half);
      padded.set(cleanInput, half);
    }

    if (padded.length < WIN_LENGTH) {
      return {
        data: new Float32Array(0),
        frames: 0,
        bins: N_MELS,
        hardNonSpeech: new Uint8Array(0),
        softNonSpeech: new Uint8Array(0),
        denoiseStrength: 0,
        clipSnrDb: 60,
      };
    }

    const nT = 1 + Math.floor((padded.length - WIN_LENGTH) / HOP_LENGTH);
    const power = new Float32Array(nT * N_FREQ_BINS);
    for (let t = 0; t < nT; t++) {
      this.paddedFrame.fill(0);
      const off = t * HOP_LENGTH;
      for (let i = 0; i < WIN_LENGTH; i++) {
        this.paddedFrame[i] = (padded[off + i] ?? 0) * this.window[i]!;
      }
      this.fft.computePowerSpectrum(this.paddedFrame, this.powerBuf);
      power.set(this.powerBuf, t * N_FREQ_BINS);
    }

    const speechBinIdx: number[] = [];
    const subBinIdx: number[] = [];
    const hpMask = new Float32Array(N_FREQ_BINS);
    for (let k = 0; k < N_FREQ_BINS; k++) {
      const f = (k * SAMPLE_RATE) / N_FFT;
      if (f >= 250 && f <= 3800) speechBinIdx.push(k);
      if (f >= 40 && f < 220) subBinIdx.push(k);
      const r = Math.min(1, Math.max(0, (f - 95) / 75));
      hpMask[k] = r * r;
    }

    const melMin = hzToMelSlaney(F_MIN);
    const melMax = hzToMelSlaney(F_MAX);
    const formantMelIdx: number[] = [];
    for (let m = 0; m < N_MELS; m++) {
      const fc = melToHzSlaney(melMin + ((melMax - melMin) * (m + 1)) / (N_MELS + 1));
      if (fc >= 250 && fc <= 3600) formantMelIdx.push(m);
    }
    const nFormant = formantMelIdx.length;
    const logNFormant = Math.log(nFormant);

    const rawMel = new Float32Array(nT * N_MELS);
    const sbPow = new Float64Array(nT);
    const subPow = new Float64Array(nT);
    const specEnt = new Float32Array(nT);
    const sbSubDb = new Float32Array(nT);
    const sbLog = new Float64Array(nT);

    for (let t = 0; t < nT; t++) {
      const pBase = t * N_FREQ_BINS;
      let sbAcc = 0;
      for (let i = 0; i < speechBinIdx.length; i++) sbAcc += power[pBase + speechBinIdx[i]!]!;
      sbPow[t] = sbAcc / speechBinIdx.length;

      let subAcc = 0;
      for (let i = 0; i < subBinIdx.length; i++) subAcc += power[pBase + subBinIdx[i]!]!;
      subPow[t] = subAcc / subBinIdx.length;
      sbSubDb[t] = 10 * Math.log10((sbPow[t]! + 1e-12) / (subPow[t]! + 1e-12));

      const mBase = t * N_MELS;
      for (let m = 0; m < N_MELS; m++) {
        const bRow = m * N_FREQ_BINS;
        let e = 0;
        for (let k = 0; k < N_FREQ_BINS; k++) e += this.melBank[bRow + k]! * power[pBase + k]!;
        rawMel[mBase + m] = e;
      }

      let fSum = 0;
      for (let i = 0; i < nFormant; i++) fSum += rawMel[mBase + formantMelIdx[i]!]! + 1e-12;
      let ent = 0;
      for (let i = 0; i < nFormant; i++) {
        const p = (rawMel[mBase + formantMelIdx[i]!]! + 1e-12) / fSum;
        ent -= p * Math.log(p);
      }
      specEnt[t] = ent / logNFormant;
      sbLog[t] = Math.log(fSum / nFormant + 1e-9);
    }

    const pLow = linearQuantile(sbPow, 0.03);
    const pHi = linearQuantile(sbPow, 0.9);
    const clipSnrDb = 10 * Math.log10((pHi + 1e-12) / (pLow + 1e-12));

    const fluxRaw = new Float32Array(nT);
    for (let t = 1; t < nT; t++) fluxRaw[t] = Math.abs(sbLog[t]! - sbLog[t - 1]!);

    const fluxSm = smooth11Edge(fluxRaw);
    const entSm = smooth11Edge(specEnt);
    const sbsSm = smooth11Edge(sbSubDb);

    const subHardDb = -14.0;
    const subExtremeDb = -24.0;
    const isSubBgm10ms = (t: number): boolean =>
      sbsSm[t]! < subExtremeDb || (sbsSm[t]! < subHardDb + 1.0 && fluxSm[t]! < 0.22);
    let strength: number;
    if (denoise === "on") {
      strength = 1.0;
    } else {
      const snrS = Math.min(1, Math.max(0, (25.0 - clipSnrDb) / 10.0));
      let actCount = 0;
      let bgmCount = 0;
      for (let t = 0; t < nT; t++) {
        if (sbPow[t]! > pHi * 0.1) {
          actCount++;
          if (isSubBgm10ms(t) || (entSm[t]! < 0.36 && fluxSm[t]! < 0.2)) {
            bgmCount++;
          }
        }
      }
      const bgmFrac = actCount > 0 ? bgmCount / actCount : 0;
      const bgmS = clipSnrDb >= 28.0 ? 0 : Math.min(1, Math.max(0, (bgmFrac - 0.35) / 0.3));
      strength = Math.max(snrS, bgmS);
    }

    let cleanMel: Float32Array;
    if (strength > 0.01) {
      const effHp = new Float32Array(N_FREQ_BINS);
      for (let k = 0; k < N_FREQ_BINS; k++) effHp[k] = 1 - strength + strength * hpMask[k]!;

      const melE = new Float32Array(nT * N_MELS);
      for (let t = 0; t < nT; t++) {
        const pBase = t * N_FREQ_BINS;
        const mBase = t * N_MELS;
        for (let m = 0; m < N_MELS; m++) {
          const bRow = m * N_FREQ_BINS;
          let e = 0;
          for (let k = 0; k < N_FREQ_BINS; k++) {
            e += this.melBank[bRow + k]! * power[pBase + k]! * effHp[k]!;
          }
          melE[mBase + m] = e;
        }
      }

      const kQ = Math.min(nT, Math.max(3, Math.round(nT * 0.18)));
      const order = Array.from({ length: nT }, (_, i) => i).sort((a, b) => sbPow[a]! - sbPow[b]! || a - b);
      const quietIdx = order.slice(0, kQ);
      const nGlob = new Float32Array(N_MELS);
      const colBuf = new Float64Array(kQ);
      for (let m = 0; m < N_MELS; m++) {
        for (let i = 0; i < kQ; i++) colBuf[i] = melE[quietIdx[i]! * N_MELS + m]!;
        nGlob[m] = linearQuantile(colBuf, 0.5);
      }

      const noiseMel = new Float32Array(nT * N_MELS);
      if (nT >= 20) {
        const step = 10;
        const halfW = 40;
        for (let t0 = 0; t0 < nT; t0 += step) {
          const lo = Math.max(0, t0 - halfW);
          const hi = Math.min(nT, t0 + step + halfW);
          const tEnd = Math.min(nT, t0 + step);
          const wLen = hi - lo;
          const wBuf = new Float64Array(wLen);
          for (let m = 0; m < N_MELS; m++) {
            for (let j = 0; j < wLen; j++) wBuf[j] = melE[(lo + j) * N_MELS + m]!;
            const floorVal = Math.max(nGlob[m]!, 0.35 * linearQuantile(wBuf, 0.18));
            for (let t = t0; t < tEnd; t++) noiseMel[t * N_MELS + m] = floorVal;
          }
        }
      } else {
        for (let t = 0; t < nT; t++) noiseMel.set(nGlob, t * N_MELS);
      }

      cleanMel = new Float32Array(nT * N_MELS);
      for (let t = 0; t < nT; t++) {
        const mBase = t * N_MELS;
        const hasNeighbors = nT >= 3 && t > 0 && t < nT - 1;
        for (let m = 0; m < N_MELS; m++) {
          const cur = melE[mBase + m]!;
          const mSm = hasNeighbors
            ? 0.25 * melE[(t - 1) * N_MELS + m]! + 0.5 * cur + 0.25 * melE[(t + 1) * N_MELS + m]!
            : cur;
          const g = Math.min(1, Math.max(0.16, 1 - 0.9 * (noiseMel[mBase + m]! / (mSm + 1e-12))));
          cleanMel[mBase + m] = cur * (1 - strength + strength * g);
        }
      }

      const speechIdx: number[] = [];
      for (let t = 0; t < nT; t++) {
        if (!isSubBgm10ms(t) && entSm[t]! >= 0.36 && entSm[t]! <= 0.87) speechIdx.push(t);
      }
      if (speechIdx.length >= Math.max(5, Math.floor(0.08 * nT)) && clipSnrDb > 3.5) {
        const rawVals = new Float64Array(speechIdx.length);
        const clnVals = new Float64Array(speechIdx.length);
        for (let i = 0; i < speechIdx.length; i++) {
          const t = speechIdx[i]!;
          const mBase = t * N_MELS;
          let rAcc = 0;
          let cAcc = 0;
          for (let j = 0; j < nFormant; j++) {
            const idx = mBase + formantMelIdx[j]!;
            rAcc += rawMel[idx]!;
            cAcc += cleanMel[idx]!;
          }
          rawVals[i] = rAcc / nFormant;
          clnVals[i] = cAcc / nFormant;
        }
        const rawHi = linearQuantile(rawVals, 0.9);
        const clnHi = linearQuantile(clnVals, 0.9);
        if (clnHi > 1e-10) {
          const scale = Math.min(2.8, Math.max(1.0, Math.max(rawHi, 0.03) / clnHi));
          const mul = 1 + strength * (scale - 1);
          for (let i = 0; i < cleanMel.length; i++) cleanMel[i] = cleanMel[i]! * mul;
        }
      }
    } else {
      cleanMel = rawMel;
    }

    const out = new Float32Array(nT * N_MELS);
    for (let i = 0; i < out.length; i++) {
      out[i] = Math.log(Math.max(0, cleanMel[i]!) + eps);
    }
    if (standardize === "fixed") {
      standardizeFixedInPlace(out);
    } else if (standardize === "causal") {
      standardizeCausalEmaInPlace(out, nT, N_MELS);
    } else if (standardize === "utterance") {
      standardizeUtteranceInPlace(out, nT, N_MELS);
    }

    const n50 = Math.floor(nT / 2);
    const hardNonSpeech = new Uint8Array(n50);
    const softNonSpeech = new Uint8Array(n50);
    if (strength > 0.1 && n50 > 0) {
      const relDb = new Float32Array(n50);
      for (let t = 0; t < n50; t++) {
        const sb50 = 0.5 * (sbPow[2 * t]! + sbPow[2 * t + 1]!);
        relDb[t] = 10 * Math.log10((sb50 + 1e-12) / (pLow + 1e-12));
      }
      for (let t = 0; t < n50; t++) {
        let sylMax = -1e9;
        for (let d = -2; d <= 2; d++) {
          const idx = Math.min(n50 - 1, Math.max(0, t + d));
          if (relDb[idx]! > sylMax) sylMax = relDb[idx]!;
        }
        const ent50 = 0.5 * (entSm[2 * t]! + entSm[2 * t + 1]!);
        const flx50 = 0.5 * (fluxSm[2 * t]! + fluxSm[2 * t + 1]!);
        const sbs50 = 0.5 * (sbsSm[2 * t]! + sbsSm[2 * t + 1]!);
        if (
          sbs50 < subExtremeDb ||
          (sbs50 < subHardDb && flx50 < 0.22) ||
          (ent50 < 0.36 && flx50 < 0.2 && sylMax < 6.0) ||
          (ent50 > 0.87 && flx50 < 0.2)
        ) {
          hardNonSpeech[t] = 1;
        }
        if (
          sylMax < 4.0 * strength ||
          sbs50 < subExtremeDb + 2.0 ||
          (sbs50 < subHardDb + 3.0 && flx50 < 0.22)
        ) {
          softNonSpeech[t] = 1;
        }
      }
    }

    let rawData: Float32Array;
    if (strength <= 0.01 && standardize === "fixed") {
      rawData = out;
    } else {
      rawData = new Float32Array(nT * N_MELS);
      for (let i = 0; i < rawData.length; i++) {
        rawData[i] = Math.log(Math.max(0, rawMel[i]!) + eps);
      }
      standardizeFixedInPlace(rawData);
    }

    return {
      data: out,
      frames: nT,
      bins: N_MELS,
      hardNonSpeech,
      softNonSpeech,
      denoiseStrength: strength,
      clipSnrDb,
      rawData,
    };
  }
}

function linearQuantile(vals: Float64Array, q: number): number {
  const n = vals.length;
  if (n === 0) return 0;
  const sorted = Float64Array.from(vals).sort();
  const pos = q * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  const frac = pos - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

function smooth11Edge(arr: Float32Array): Float32Array {
  const n = arr.length;
  const out = new Float32Array(n);
  for (let t = 0; t < n; t++) {
    let acc = 0;
    for (let d = -5; d <= 5; d++) {
      const idx = t + d < 0 ? 0 : t + d >= n ? n - 1 : t + d;
      acc += arr[idx]!;
    }
    out[t] = acc / 11;
  }
  return out;
}

/**
 * Stateless fixed normalization matching Python norm="fixed": (logMel + 6.0) / 4.0.
 */
export function standardizeFixedInPlace(
  data: Float32Array,
  mean = DEFAULT_MEL_MEAN,
  std = DEFAULT_MEL_STD,
): void {
  const invStd = 1.0 / std;
  for (let i = 0; i < data.length; i++) {
    data[i] = (data[i]! - mean) * invStd;
  }
}

export function standardizeUtteranceInPlace(data: Float32Array, frames: number, bins = N_MELS): void {
  if (frames === 0) return;
  for (let m = 0; m < bins; m++) {
    let mean = 0;
    for (let t = 0; t < frames; t++) {
      mean += data[t * bins + m]!;
    }
    mean /= frames;

    let varSum = 0;
    for (let t = 0; t < frames; t++) {
      const d = data[t * bins + m]! - mean;
      varSum += d * d;
    }
    const std = Math.max(Math.sqrt(varSum / frames), 1e-4);
    const invStd = 1 / std;
    for (let t = 0; t < frames; t++) {
      const idx = t * bins + m;
      data[idx] = (data[idx]! - mean) * invStd;
    }
  }
}

/**
 * Strictly causal per-bin EMA normalization matching Python `_causal_ema_normalize_np`.
 */
export function standardizeCausalEmaInPlace(
  data: Float32Array,
  frames: number,
  bins = N_MELS,
  alpha = DEFAULT_EMA_DECAY,
  initMean = DEFAULT_MEL_MEAN,
  initVar = DEFAULT_MEL_VAR,
): void {
  if (frames === 0) return;
  const mean = new Float32Array(bins).fill(initMean);
  const variance = new Float32Array(bins).fill(initVar);
  const oneMinus = 1.0 - alpha;

  for (let t = 0; t < frames; t++) {
    const base = t * bins;
    for (let m = 0; m < bins; m++) {
      const x = data[base + m]!;
      const delta = x - mean[m]!;
      mean[m] = oneMinus * mean[m]! + alpha * x;
      variance[m] = oneMinus * variance[m]! + alpha * (delta * (x - mean[m]!));
      data[base + m] = (x - mean[m]!) / Math.sqrt(Math.max(variance[m]!, 1e-4));
    }
  }
}

/**
 * Compute 50 Hz (20 ms) frame RMS energy in dB matching Python `compute_frame_energy_db`.
 */
export function computeFrameEnergyDb(pcm16k: Float32Array, frameMs = 20): Float32Array {
  const hop = Math.floor((SAMPLE_RATE * frameMs) / 1000);
  const nFrames = Math.floor(pcm16k.length / hop);
  const out = new Float32Array(nFrames);
  for (let f = 0; f < nFrames; f++) {
    let sumSq = 0;
    const base = f * hop;
    for (let i = 0; i < hop; i++) {
      const s = pcm16k[base + i]!;
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / hop + 1e-12);
    out[f] = 20 * Math.log10(rms);
  }
  return out;
}

/**
 * Stateful streaming 10 ms Log-Mel extractor with causal 240-sample left-padding
 * matching offline `extract(..., { causal: true, standardize })` bit-for-bit.
 */
export class StreamingMelExtractor {
  private readonly extractor = new LogMelExtractor();
  private readonly standardize: MelStandardization;
  private buffer = new Float32Array(CAUSAL_LEFT_PAD);
  private readonly runningMean = new Float32Array(N_MELS).fill(DEFAULT_MEL_MEAN);
  private readonly runningVar = new Float32Array(N_MELS).fill(DEFAULT_MEL_VAR);
  private readonly alpha = DEFAULT_EMA_DECAY;

  constructor(standardize: MelStandardization = "fixed") {
    this.standardize = standardize;
  }

  reset(): void {
    this.buffer = new Float32Array(CAUSAL_LEFT_PAD);
    this.runningMean.fill(DEFAULT_MEL_MEAN);
    this.runningVar.fill(DEFAULT_MEL_VAR);
  }

  /**
   * Push 16 kHz mono samples and emit newly available standardized [T_new, 80] frames.
   */
  push(pcm16k: Float32Array): MelSpectrogramResult {
    if (pcm16k.length === 0) {
      return { data: new Float32Array(0), frames: 0, bins: N_MELS };
    }

    const merged = new Float32Array(this.buffer.length + pcm16k.length);
    merged.set(this.buffer, 0);
    merged.set(pcm16k, this.buffer.length);

    if (merged.length < WIN_LENGTH) {
      this.buffer = merged;
      return { data: new Float32Array(0), frames: 0, bins: N_MELS };
    }

    const numFrames = 1 + Math.floor((merged.length - WIN_LENGTH) / HOP_LENGTH);
    const out = new Float32Array(numFrames * N_MELS);
    const oneMinus = 1.0 - this.alpha;

    for (let t = 0; t < numFrames; t++) {
      const offset = t * HOP_LENGTH;
      this.extractor.computeFrameLogMel(merged, offset, out, t * N_MELS);

      const base = t * N_MELS;
      if (this.standardize === "fixed") {
        for (let m = 0; m < N_MELS; m++) {
          out[base + m] = (out[base + m]! - DEFAULT_MEL_MEAN) / DEFAULT_MEL_STD;
        }
      } else if (this.standardize === "causal") {
        for (let m = 0; m < N_MELS; m++) {
          const x = out[base + m]!;
          const delta = x - this.runningMean[m]!;
          this.runningMean[m] = oneMinus * this.runningMean[m]! + this.alpha * x;
          this.runningVar[m] =
            oneMinus * this.runningVar[m]! + this.alpha * (delta * (x - this.runningMean[m]!));
          out[base + m] =
            (x - this.runningMean[m]!) / Math.sqrt(Math.max(this.runningVar[m]!, 1e-4));
        }
      }
    }

    const consumed = numFrames * HOP_LENGTH;
    this.buffer = merged.slice(consumed);
    return { data: out, frames: numFrames, bins: N_MELS };
  }

}

function sanitizeFinitePcm(pcm: Float32Array): Float32Array {
  let allFinite = true;
  for (let i = 0; i < pcm.length; i++) {
    if (!Number.isFinite(pcm[i]!)) {
      allFinite = false;
      break;
    }
  }
  if (allFinite) return pcm;
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i]!;
    out[i] = Number.isFinite(v) ? v : 0;
  }
  return out;
}

/**
 * Speech-gated RMS normalization matching Python normalize_speech_rms (-18 dBFS target,
 * -46 dBFS noise gate so silence/room-noise is never amplified).
 */
export function normalizeSpeechRms(pcm: Float32Array): Float32Array {
  if (pcm.length === 0) return pcm;
  const clean = sanitizeFinitePcm(pcm);
  let sumSq = 0;
  for (let i = 0; i < clean.length; i++) {
    const v = clean[i]!;
    sumSq += v * v;
  }
  const rms = Math.sqrt(sumSq / clean.length);
  if (rms <= 0.005) return clean;
  const gain = Math.min(10.0, 0.125 / rms);
  if (Math.abs(gain - 1.0) < 1e-3) return clean;
  const out = new Float32Array(clean.length);
  for (let i = 0; i < clean.length; i++) {
    const scaled = clean[i]! * gain;
    out[i] = scaled < -1 ? -1 : scaled > 1 ? 1 : scaled;
  }
  return out;
}

/**
 * Stateful fractional-phase streaming resampler preventing clock drift and
 * block-boundary discontinuities across 128-sample AudioWorklet quanta.
 */
export class StreamingResampler {
  private readonly ratio: number;
  private carry: Float32Array = new Float32Array(0);
  private phase = 0;

  constructor(sourceRate: number, targetRate = SAMPLE_RATE) {
    this.ratio = sourceRate / targetRate;
  }

  reset(): void {
    this.carry = new Float32Array(0);
    this.phase = 0;
  }

  push(chunk: Float32Array): Float32Array {
    if (chunk.length === 0) return new Float32Array(0);
    if (Math.abs(this.ratio - 1) < 1e-6) {
      return chunk;
    }

    const input = new Float32Array(this.carry.length + chunk.length);
    input.set(this.carry, 0);
    input.set(chunk, this.carry.length);

    if (input.length < 2) {
      this.carry = input;
      return new Float32Array(0);
    }

    const maxPos = input.length - 1;
    const count = this.phase < maxPos ? Math.floor((maxPos - this.phase) / this.ratio) + 1 : 0;
    const out = new Float32Array(count);
    let pos = this.phase;
    for (let i = 0; i < count; i++) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = input[idx]!;
      const b = input[idx + 1] ?? a;
      out[i] = a + (b - a) * frac;
      pos += this.ratio;
    }

    const drop = Math.min(input.length - 1, Math.floor(pos));
    this.phase = pos - drop;
    this.carry = input.slice(drop);
    return out;
  }
}

export interface DecodedWavPcm {
  pcm: Float32Array;
  sampleRate: number;
}

const WAV_GUID_PCM = [0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];
const WAV_GUID_FLOAT = [0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];

function bytesMatch(u8: Uint8Array, offset: number, expected: readonly number[]): boolean {
  if (offset + expected.length > u8.length) return false;
  for (let i = 0; i < expected.length; i++) {
    if (u8[offset + i] !== expected[i]) return false;
  }
  return true;
}

/**
 * Direct RIFF WAV parser (PCM 8/16/24/32-bit, IEEE float 32/64-bit, EXTENSIBLE) returning exact
 * mono float32 PCM + original sample rate without browser AudioContext hardware resampling drift.
 * Returns null for non-WAV buffers (e.g. MP3/OGG/M4A) so callers can fall back to decodeAudioData.
 */
export function tryDecodeWavPcm(buffer: ArrayBuffer | Uint8Array): DecodedWavPcm | null {
  const u8 = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (u8.byteLength < 12) return null;
  if (
    u8[0] !== 0x52 || u8[1] !== 0x49 || u8[2] !== 0x46 || u8[3] !== 0x46 || // "RIFF"
    u8[8] !== 0x57 || u8[9] !== 0x41 || u8[10] !== 0x56 || u8[11] !== 0x45   // "WAVE"
  ) {
    return null;
  }

  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = 12;
  let fmtTag: number | null = null;
  let channels = 1;
  let sampleRate = SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (pos + 8 <= u8.byteLength) {
    const c0 = u8[pos]!;
    const c1 = u8[pos + 1]!;
    const c2 = u8[pos + 2]!;
    const c3 = u8[pos + 3]!;
    const chunkSize = dv.getUint32(pos + 4, true);
    const bodyStart = pos + 8;
    const bodyEnd = Math.min(u8.byteLength, bodyStart + chunkSize);

    if (c0 === 0x66 && c1 === 0x6d && c2 === 0x74 && c3 === 0x20) {
      // "fmt "
      if (bodyEnd - bodyStart < 16) return null;
      fmtTag = dv.getUint16(bodyStart, true);
      channels = dv.getUint16(bodyStart + 2, true);
      sampleRate = dv.getUint32(bodyStart + 4, true);
      bitsPerSample = dv.getUint16(bodyStart + 14, true);
      if (fmtTag === 0xfffe) {
        if (bodyEnd - bodyStart < 40) return null;
        if (bytesMatch(u8, bodyStart + 24, WAV_GUID_PCM)) {
          fmtTag = 1;
        } else if (bytesMatch(u8, bodyStart + 24, WAV_GUID_FLOAT)) {
          fmtTag = 3;
        } else {
          return null;
        }
      }
    } else if (c0 === 0x64 && c1 === 0x61 && c2 === 0x74 && c3 === 0x61) {
      // "data"
      dataOffset = bodyStart;
      dataSize = bodyEnd - bodyStart;
      if (fmtTag !== null) break;
    }
    pos = bodyStart + chunkSize + (chunkSize & 1);
  }

  if (fmtTag === null || dataOffset < 0 || channels < 1 || sampleRate < 1) return null;
  if (fmtTag !== 1 && fmtTag !== 3) return null;
  const bytesPerSample = Math.floor(bitsPerSample / 8);
  const frameBytes = bytesPerSample * channels;
  if (bytesPerSample < 1 || frameBytes < 1) return null;

  const nFrames = Math.floor(dataSize / frameBytes);
  const out = new Float32Array(nFrames);
  if (nFrames === 0) return { pcm: out, sampleRate };
  const invCh = 1 / channels;

  for (let i = 0; i < nFrames; i++) {
    let acc = 0;
    const frameOff = dataOffset + i * frameBytes;
    for (let c = 0; c < channels; c++) {
      const off = frameOff + c * bytesPerSample;
      if (fmtTag === 1) {
        if (bitsPerSample === 8) {
          acc += (u8[off]! - 128) / 128;
        } else if (bitsPerSample === 16) {
          acc += dv.getInt16(off, true) / 32768;
        } else if (bitsPerSample === 24) {
          let v = u8[off]! | (u8[off + 1]! << 8) | (u8[off + 2]! << 16);
          if (v & 0x800000) v -= 0x1000000;
          acc += v / 8388608;
        } else if (bitsPerSample === 32) {
          acc += dv.getInt32(off, true) / 2147483648;
        } else {
          return null;
        }
      } else {
        if (bitsPerSample === 32) {
          acc += dv.getFloat32(off, true);
        } else if (bitsPerSample === 64) {
          acc += dv.getFloat64(off, true);
        } else {
          return null;
        }
      }
    }
    out[i] = acc * invCh;
  }

  return { pcm: out, sampleRate };
}
