0000/**
 * Audio Feature Extraction for Respiratory Disease Model
 * ========================================================
 *
 * Replicates librosa's feature extraction in TypeScript to match
 * the Python training pipeline (cnn copy_250.ipynb).
 *
 * FEATURE ORDER (166 total) - MUST MATCH TRAINING:
 * ------------------------------------------------
 * Index [0-39]   : 40 MFCCs mean     (librosa.feature.mfcc, n_mfcc=40)
 * Index [40-79]  : 40 MFCCs std      (np.std over time axis)
 * Index [80-119] : 40 Delta MFCCs    (librosa.feature.delta)
 * Index [120-159]: 40 Mel bins mean  (librosa.feature.melspectrogram, n_mels=40)
 * Index [160]    : Spectral Centroid (librosa.feature.spectral_centroid)
 * Index [161]    : Spectral Bandwidth(librosa.feature.spectral_bandwidth)
 * Index [162]    : Spectral Rolloff  (librosa.feature.spectral_rolloff)
 * Index [163]    : Spectral Flatness (librosa.feature.spectral_flatness)
 * Index [164]    : Zero Crossing Rate(librosa.feature.zero_crossing_rate)
 * Index [165]    : RMS Energy        (librosa.feature.rms)
 *
 * Model Input Shape: [1, 166, 1]
 *
 * IMPORTANT: Features must be normalized using StandardScaler before inference.
 * The scaler parameters should match the training scaler (feature_scaler.pkl).
 *
 * Python equivalent:
 * ```python
 * def extract_enhanced_features(filepath):
 *     sound, sr = librosa.load(filepath, sr=22050)
 *     if len(sound) < sr * 2:
 *         sound = np.pad(sound, (0, sr * 2 - len(sound)))
 *
 *     features = []
 *     mfccs = librosa.feature.mfcc(y=sound, sr=sr, n_mfcc=40)
 *     features.extend(np.mean(mfccs, axis=1))      # 40
 *     features.extend(np.std(mfccs, axis=1))       # 40
 *     delta_mfccs = librosa.feature.delta(mfccs)
 *     features.extend(np.mean(delta_mfccs, axis=1)) # 40
 *     mel = librosa.feature.melspectrogram(y=sound, sr=sr, n_mels=40)
 *     features.extend(np.mean(mel, axis=1))        # 40
 *     features.append(np.mean(librosa.feature.spectral_centroid(y=sound, sr=sr)))
 *     features.append(np.mean(librosa.feature.spectral_bandwidth(y=sound, sr=sr)))
 *     features.append(np.mean(librosa.feature.spectral_rolloff(y=sound, sr=sr)))
 *     features.append(np.mean(librosa.feature.spectral_flatness(y=sound)))
 *     features.append(np.mean(librosa.feature.zero_crossing_rate(sound)))
 *     features.append(np.mean(librosa.feature.rms(y=sound)))
 *     return np.array(features)  # 166 total
 * ```
 */

import FFT from "fft.js";

/**
 * WAV file header information
 */
export interface WavInfo {
  sampleRate: number;
  numChannels: number;
  bitsPerSample: number;
  dataOffset: number;
  dataSize: number;
}

/**
 * Parse WAV file header to extract audio parameters
 * Returns null if not a valid WAV file
 */
export function parseWavHeader(buffer: ArrayBuffer): WavInfo | null {
  const view = new DataView(buffer);

  // Check RIFF header
  const riff = String.fromCharCode(
    view.getUint8(0),
    view.getUint8(1),
    view.getUint8(2),
    view.getUint8(3)
  );
  if (riff !== "RIFF") {
    console.warn("Not a RIFF file");
    return null;
  }

  // Check WAVE format
  const wave = String.fromCharCode(
    view.getUint8(8),
    view.getUint8(9),
    view.getUint8(10),
    view.getUint8(11)
  );
  if (wave !== "WAVE") {
    console.warn("Not a WAVE file");
    return null;
  }

  // Search for fmt chunk
  let offset = 12;
  let fmtFound = false;
  let numChannels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;

  while (offset < buffer.byteLength - 8) {
    const chunkId = String.fromCharCode(
      view.getUint8(offset),
      view.getUint8(offset + 1),
      view.getUint8(offset + 2),
      view.getUint8(offset + 3)
    );
    const chunkSize = view.getUint32(offset + 4, true);

    if (chunkId === "fmt ") {
      numChannels = view.getUint16(offset + 10, true);
      sampleRate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
      fmtFound = true;
    } else if (chunkId === "data") {
      if (!fmtFound) {
        console.warn("Data chunk found before fmt chunk");
        return null;
      }
      return {
        sampleRate,
        numChannels,
        bitsPerSample,
        dataOffset: offset + 8,
        dataSize: chunkSize,
      };
    }

    offset += 8 + chunkSize;
    // Ensure even alignment
    if (chunkSize % 2 !== 0) {
      offset += 1;
    }
  }

  console.warn("Data chunk not found");
  return null;
}

// Constants matching librosa defaults
const DEFAULT_SAMPLE_RATE = 22050;
const N_FFT = 2048;
const HOP_LENGTH = 512;
const N_MELS = 40; // Changed from 128 to match training
const N_MFCC = 40;
const F_MIN = 0;
const F_MAX = 11025; // sr / 2

/**
 * Convert frequency to Mel scale
 */
function hzToMel(hz: number): number {
  return 2595 * Math.log10(1 + hz / 700);
}

/**
 * Convert Mel scale to frequency
 */
function melToHz(mel: number): number {
  return 700 * (Math.pow(10, mel / 2595) - 1);
}

/**
 * Create Mel filterbank matrix
 * Matches librosa's mel filterbank with norm='slaney' (default)
 */
function createMelFilterbank(
  sampleRate: number,
  nFft: number,
  nMels: number,
  fMin: number,
  fMax: number
): number[][] {
  const melMin = hzToMel(fMin);
  const melMax = hzToMel(fMax);

  // Create mel points (nMels + 2 points for nMels filters)
  const melPoints: number[] = [];
  for (let i = 0; i <= nMels + 1; i++) {
    melPoints.push(melMin + (i * (melMax - melMin)) / (nMels + 1));
  }

  // Convert to Hz
  const hzPoints = melPoints.map(melToHz);

  // Convert to FFT bin indices
  const binPoints = hzPoints.map((hz) =>
    Math.floor(((nFft + 1) * hz) / sampleRate)
  );

  // Create filterbank
  const nBins = Math.floor(nFft / 2) + 1;
  const filterbank: number[][] = [];

  for (let m = 0; m < nMels; m++) {
    const filter = new Array(nBins).fill(0);

    const startBin = binPoints[m];
    const centerBin = binPoints[m + 1];
    const endBin = binPoints[m + 2];

    // Rising slope
    for (let k = startBin; k < centerBin; k++) {
      if (k < nBins && centerBin !== startBin) {
        filter[k] = (k - startBin) / (centerBin - startBin);
      }
    }

    // Falling slope
    for (let k = centerBin; k < endBin; k++) {
      if (k < nBins && endBin !== centerBin) {
        filter[k] = (endBin - k) / (endBin - centerBin);
      }
    }

    // Apply Slaney normalization (librosa default: norm='slaney')
    // Each filter is normalized by 2 / (hzPoints[m+2] - hzPoints[m])
    const enorm = 2.0 / (hzPoints[m + 2] - hzPoints[m]);
    for (let k = 0; k < nBins; k++) {
      filter[k] *= enorm;
    }

    filterbank.push(filter);
  }

  return filterbank;
}

/**
 * Apply Hann window to audio frame
 */
function hannWindow(length: number): number[] {
  const window: number[] = [];
  for (let i = 0; i < length; i++) {
    window.push(0.5 * (1 - Math.cos((2 * Math.PI * i) / (length - 1))));
  }
  return window;
}

/**
 * Compute Short-Time Fourier Transform (STFT)
 */
function computeSTFT(
  audioData: number[],
  nFft: number,
  hopLength: number
): number[][] {
  const fft = new FFT(nFft);
  const window = hannWindow(nFft);
  const nBins = Math.floor(nFft / 2) + 1;
  const nFrames = Math.floor((audioData.length - nFft) / hopLength) + 1;

  const stftMagnitude: number[][] = [];

  for (let frame = 0; frame < nFrames; frame++) {
    const start = frame * hopLength;

    // Extract and window the frame
    const frameData = new Array(nFft).fill(0);
    for (let i = 0; i < nFft; i++) {
      if (start + i < audioData.length) {
        frameData[i] = audioData[start + i] * window[i];
      }
    }

    // Compute FFT
    const complexOut = fft.createComplexArray();
    fft.realTransform(complexOut, frameData);
    fft.completeSpectrum(complexOut);

    // Compute magnitude spectrum
    const magnitude: number[] = [];
    for (let i = 0; i < nBins; i++) {
      const real = complexOut[2 * i];
      const imag = complexOut[2 * i + 1];
      magnitude.push(Math.sqrt(real * real + imag * imag));
    }

    stftMagnitude.push(magnitude);
  }

  return stftMagnitude;
}

/**
 * Compute Mel spectrogram from STFT magnitude
 * Matches librosa.feature.melspectrogram with power=2.0 (default)
 */
function computeMelSpectrogram(
  stftMagnitude: number[][],
  filterbank: number[][]
): number[][] {
  const melSpec: number[][] = [];

  for (const frame of stftMagnitude) {
    const melFrame: number[] = [];

    for (const filter of filterbank) {
      let sum = 0;
      for (let i = 0; i < filter.length; i++) {
        // Power spectrum: magnitude squared, then apply filter
        const power = frame[i] * frame[i];
        sum += power * filter[i];
      }
      // Add small epsilon to avoid log(0) issues later
      melFrame.push(Math.max(sum, 1e-10));
    }

    melSpec.push(melFrame);
  }

  return melSpec;
}

/**
 * Compute DCT (Type-II) for MFCC computation
 */
function dctTypeII(input: number[], nCoeffs: number): number[] {
  const n = input.length;
  const output: number[] = [];

  for (let k = 0; k < nCoeffs; k++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += input[i] * Math.cos((Math.PI * k * (2 * i + 1)) / (2 * n));
    }
    output.push(sum * Math.sqrt(2 / n));
  }

  // Normalize first coefficient
  if (output.length > 0) {
    output[0] *= Math.sqrt(0.5);
  }

  return output;
}

/**
 * Convert power spectrogram to dB scale (matching librosa.power_to_db)
 * librosa.feature.mfcc uses power_to_db(S, ref=np.max) internally
 * which normalizes to the maximum value in the spectrogram
 */
function powerToDb(melSpec: number[][], topDb: number = 80.0): number[][] {
  // Find global max across entire spectrogram (matching librosa's ref=np.max)
  let globalMax = 1e-10;
  for (const frame of melSpec) {
    for (const val of frame) {
      if (val > globalMax) globalMax = val;
    }
  }

  const logSpec: number[][] = [];
  for (const frame of melSpec) {
    const logFrame = frame.map((x) => {
      // 10 * log10(S / ref) where ref = globalMax
      const db = 10 * Math.log10(Math.max(x, 1e-10) / globalMax);
      // Clip to topDb below max (which is 0 after normalization)
      return Math.max(db, -topDb);
    });
    logSpec.push(logFrame);
  }

  return logSpec;
}

/**
 * Compute MFCCs from Mel spectrogram
 * librosa.feature.mfcc uses power_to_db(S, ref=np.max) internally
 * This normalizes the spectrogram relative to its maximum value before DCT
 */
function computeMFCC(melSpec: number[][], nMfcc: number): number[][] {
  // Convert to dB with ref=max (matching librosa's mfcc default)
  const logMelSpec = powerToDb(melSpec);

  const mfccs: number[][] = [];
  for (const frame of logMelSpec) {
    // Apply DCT
    const mfcc = dctTypeII(frame, nMfcc);
    mfccs.push(mfcc);
  }

  return mfccs;
}

/**
 * Average features over time axis (like np.mean(..., axis=1))
 */
function averageOverTime(features: number[][]): number[] {
  if (features.length === 0) return [];

  const nFeatures = features[0].length;
  const averaged = new Array(nFeatures).fill(0);

  for (const frame of features) {
    for (let i = 0; i < nFeatures; i++) {
      averaged[i] += frame[i];
    }
  }

  return averaged.map((x) => x / features.length);
}

/**
 * Compute standard deviation over time axis
 */
function stdOverTime(features: number[][]): number[] {
  if (features.length === 0) return [];

  const nFeatures = features[0].length;
  const mean = averageOverTime(features);
  const variance = new Array(nFeatures).fill(0);

  for (const frame of features) {
    for (let i = 0; i < nFeatures; i++) {
      const diff = frame[i] - mean[i];
      variance[i] += diff * diff;
    }
  }

  return variance.map((x) => Math.sqrt(x / features.length));
}

/**
 * Compute delta (first derivative) of features
 * Simplified version of librosa.feature.delta using simple finite difference
 */
function computeDelta(features: number[][]): number[][] {
  if (features.length < 3) return features;

  const delta: number[][] = [];

  for (let t = 0; t < features.length; t++) {
    const deltaFrame: number[] = [];
    for (let f = 0; f < features[t].length; f++) {
      // Simple finite difference (width=1)
      const prev = t > 0 ? features[t - 1][f] : features[t][f];
      const next =
        t < features.length - 1 ? features[t + 1][f] : features[t][f];
      deltaFrame.push((next - prev) / 2);
    }
    delta.push(deltaFrame);
  }

  return delta;
}

/**
 * Compute spectral centroid (center of mass of spectrum)
 */
function computeSpectralCentroid(
  stftMag: number[][],
  sampleRate: number
): number {
  const nBins = stftMag[0].length;
  const freqs = Array.from(
    { length: nBins },
    (_, i) => (i * sampleRate) / (2 * (nBins - 1))
  );

  let totalCentroid = 0;
  for (const frame of stftMag) {
    const sum = frame.reduce((a, b) => a + b, 0) + 1e-10;
    let centroid = 0;
    for (let i = 0; i < nBins; i++) {
      centroid += freqs[i] * frame[i];
    }
    totalCentroid += centroid / sum;
  }
  return totalCentroid / stftMag.length;
}

/**
 * Compute spectral bandwidth
 */
function computeSpectralBandwidth(
  stftMag: number[][],
  sampleRate: number,
  centroid: number
): number {
  const nBins = stftMag[0].length;
  const freqs = Array.from(
    { length: nBins },
    (_, i) => (i * sampleRate) / (2 * (nBins - 1))
  );

  let totalBandwidth = 0;
  for (const frame of stftMag) {
    const sum = frame.reduce((a, b) => a + b, 0) + 1e-10;
    let bandwidth = 0;
    for (let i = 0; i < nBins; i++) {
      bandwidth += frame[i] * Math.pow(freqs[i] - centroid, 2);
    }
    totalBandwidth += Math.sqrt(bandwidth / sum);
  }
  return totalBandwidth / stftMag.length;
}

/**
 * Compute spectral rolloff (frequency below which 85% of energy is contained)
 */
function computeSpectralRolloff(
  stftMag: number[][],
  sampleRate: number,
  rollPercent: number = 0.85
): number {
  const nBins = stftMag[0].length;
  const freqs = Array.from(
    { length: nBins },
    (_, i) => (i * sampleRate) / (2 * (nBins - 1))
  );

  let totalRolloff = 0;
  for (const frame of stftMag) {
    const totalEnergy = frame.reduce((a, b) => a + b, 0);
    const threshold = totalEnergy * rollPercent;
    let cumEnergy = 0;
    let rolloffFreq = freqs[nBins - 1];

    for (let i = 0; i < nBins; i++) {
      cumEnergy += frame[i];
      if (cumEnergy >= threshold) {
        rolloffFreq = freqs[i];
        break;
      }
    }
    totalRolloff += rolloffFreq;
  }
  return totalRolloff / stftMag.length;
}

/**
 * Compute spectral flatness (how noise-like vs tonal the sound is)
 */
function computeSpectralFlatness(stftMag: number[][]): number {
  let totalFlatness = 0;
  for (const frame of stftMag) {
    const n = frame.length;
    // Geometric mean
    let logSum = 0;
    for (const val of frame) {
      logSum += Math.log(val + 1e-10);
    }
    const geometricMean = Math.exp(logSum / n);
    // Arithmetic mean
    const arithmeticMean = frame.reduce((a, b) => a + b, 0) / n + 1e-10;
    totalFlatness += geometricMean / arithmeticMean;
  }
  return totalFlatness / stftMag.length;
}

/**
 * Compute zero crossing rate
 */
function computeZeroCrossingRate(audio: number[]): number {
  let crossings = 0;
  for (let i = 1; i < audio.length; i++) {
    if (
      (audio[i] >= 0 && audio[i - 1] < 0) ||
      (audio[i] < 0 && audio[i - 1] >= 0)
    ) {
      crossings++;
    }
  }
  return crossings / audio.length;
}

/**
 * Compute RMS energy
 */
function computeRMS(audio: number[]): number {
  let sumSquared = 0;
  for (const sample of audio) {
    sumSquared += sample * sample;
  }
  return Math.sqrt(sumSquared / audio.length);
}

/**
 * Main feature extraction function
 * Matches the Python extract_enhanced_features() function in the notebook
 *
 * Features (166 total):
 * - 40 MFCCs mean
 * - 40 MFCCs std
 * - 40 Delta MFCCs mean
 * - 40 Mel spectrogram bins mean
 * - 6 Spectral features
 */
export function extractFeatures(
  audioData: Float32Array | number[],
  sampleRate: number = DEFAULT_SAMPLE_RATE
): Float32Array {
  // Convert to number array if needed
  const audio = Array.from(audioData);

  console.log(
    `[FeatureExtraction] Audio length: ${audio.length}, Sample rate: ${sampleRate}`
  );

  // Ensure minimum length (2 seconds)
  const minLength = sampleRate * 2;
  let processedAudio = audio;
  if (audio.length < minLength) {
    processedAudio = [...audio, ...new Array(minLength - audio.length).fill(0)];
    console.log(
      `[FeatureExtraction] Padded audio to ${processedAudio.length} samples`
    );
  }

  // Compute STFT
  const stftMag = computeSTFT(processedAudio, N_FFT, HOP_LENGTH);
  console.log(`[FeatureExtraction] STFT frames: ${stftMag.length}`);

  // Create Mel filterbank (40 bins to match training)
  const filterbank = createMelFilterbank(
    sampleRate,
    N_FFT,
    N_MELS,
    F_MIN,
    F_MAX
  );

  // Compute Mel spectrogram
  const melSpec = computeMelSpectrogram(stftMag, filterbank);

  // Compute MFCCs
  const mfccs = computeMFCC(melSpec, N_MFCC);

  // 1. MFCCs mean (40 features)
  const mfccsMean = averageOverTime(mfccs);

  // 2. MFCCs std (40 features)
  const mfccsStd = stdOverTime(mfccs);

  // 3. Delta MFCCs mean (40 features)
  const deltaMfccs = computeDelta(mfccs);
  const deltaMfccsMean = averageOverTime(deltaMfccs);

  // 4. Mel spectrogram mean (40 features)
  const melMean = averageOverTime(melSpec);

  // 5. Spectral features (6 features)
  const spectralCentroid = computeSpectralCentroid(stftMag, sampleRate);
  const spectralBandwidth = computeSpectralBandwidth(
    stftMag,
    sampleRate,
    spectralCentroid
  );
  const spectralRolloff = computeSpectralRolloff(stftMag, sampleRate);
  const spectralFlatness = computeSpectralFlatness(stftMag);
  const zcr = computeZeroCrossingRate(processedAudio);
  const rms = computeRMS(processedAudio);

  // Debug: Log feature statistics for verification against Python output
  console.log(
    `[FeatureExtraction] MFCCs mean [0:5]: [${mfccsMean
      .slice(0, 5)
      .map((x) => x.toFixed(2))
      .join(", ")}]`
  );
  console.log(
    `[FeatureExtraction] MFCCs std [0:5]: [${mfccsStd
      .slice(0, 5)
      .map((x) => x.toFixed(2))
      .join(", ")}]`
  );
  console.log(
    `[FeatureExtraction] Delta MFCCs [0:5]: [${deltaMfccsMean
      .slice(0, 5)
      .map((x) => x.toFixed(4))
      .join(", ")}]`
  );
  console.log(
    `[FeatureExtraction] Mel mean [0:5]: [${melMean
      .slice(0, 5)
      .map((x) => x.toExponential(2))
      .join(", ")}]`
  );
  console.log(
    `[FeatureExtraction] Spectral: centroid=${spectralCentroid.toFixed(
      1
    )}, bw=${spectralBandwidth.toFixed(1)}, rolloff=${spectralRolloff.toFixed(
      1
    )}, flat=${spectralFlatness.toExponential(2)}, zcr=${zcr.toFixed(
      4
    )}, rms=${rms.toFixed(4)}`
  );

  // Concatenate features in EXACT order matching Python training
  // Total: 40 + 40 + 40 + 40 + 6 = 166 features
  const features = [
    ...mfccsMean, // Index [0-39]   : 40 MFCCs mean
    ...mfccsStd, // Index [40-79]  : 40 MFCCs std
    ...deltaMfccsMean, // Index [80-119] : 40 Delta MFCCs mean
    ...melMean, // Index [120-159]: 40 Mel spectrogram mean
    spectralCentroid, // Index [160]    : Spectral Centroid
    spectralBandwidth, // Index [161]    : Spectral Bandwidth
    spectralRolloff, // Index [162]    : Spectral Rolloff
    spectralFlatness, // Index [163]    : Spectral Flatness
    zcr, // Index [164]    : Zero Crossing Rate
    rms, // Index [165]    : RMS Energy
  ];

  // Validate feature count
  if (features.length !== EXPECTED_FEATURES) {
    console.error(
      `[FeatureExtraction] ERROR: Expected ${EXPECTED_FEATURES} features, got ${features.length}`
    );
  }

  console.log(`[FeatureExtraction] Total features: ${features.length}`);

  return new Float32Array(features);
}

/**
 * Prepare features for model input
 * Reshapes to [1, 166, 1] as expected by the TFLite model
 */
export function prepareModelInput(features: Float32Array): Float32Array {
  // Features are already flat [166], model expects [1, 166, 1]
  // TFLite takes flat array, shape is handled by model
  return features;
}

/**
 * Decode PCM audio data to float samples
 * Supports both 16-bit and 24-bit PCM
 */
export function decodePCM16(
  pcmData: ArrayBuffer,
  normalize: boolean = true
): Float32Array {
  // Default to 16-bit for backwards compatibility
  return decodePCM(pcmData, 16, normalize);
}

/**
 * Decode PCM audio data to float samples with specified bit depth
 */
export function decodePCM(
  pcmData: ArrayBuffer,
  bitsPerSample: number,
  normalize: boolean = true
): Float32Array {
  const view = new DataView(pcmData);
  const bytesPerSample = bitsPerSample / 8;
  const numSamples = Math.floor(pcmData.byteLength / bytesPerSample);
  const samples = new Float32Array(numSamples);

  if (bitsPerSample === 16) {
    const maxVal = 32768;
    for (let i = 0; i < numSamples; i++) {
      const sample = view.getInt16(i * 2, true); // Little endian
      samples[i] = normalize ? sample / maxVal : sample;
    }
  } else if (bitsPerSample === 24) {
    // 24-bit samples: 3 bytes per sample, little endian
    const maxVal = 8388608; // 2^23
    for (let i = 0; i < numSamples; i++) {
      const offset = i * 3;
      // Read 3 bytes (little endian) and sign-extend
      const byte0 = view.getUint8(offset);
      const byte1 = view.getUint8(offset + 1);
      const byte2 = view.getUint8(offset + 2);

      // Combine bytes into 24-bit signed integer
      let sample = byte0 | (byte1 << 8) | (byte2 << 16);
      // Sign extend from 24-bit to 32-bit
      if (sample & 0x800000) {
        sample |= 0xff000000;
      }
      // Convert to signed 32-bit
      sample = sample | 0;

      samples[i] = normalize ? sample / maxVal : sample;
    }
  } else if (bitsPerSample === 8) {
    const maxVal = 128;
    for (let i = 0; i < numSamples; i++) {
      // 8-bit PCM is unsigned, centered at 128
      const sample = view.getUint8(i) - 128;
      samples[i] = normalize ? sample / maxVal : sample;
    }
  } else if (bitsPerSample === 32) {
    // 32-bit could be int or float, assume float for now
    for (let i = 0; i < numSamples; i++) {
      samples[i] = view.getFloat32(i * 4, true);
    }
  } else {
    throw new Error(`Unsupported bits per sample: ${bitsPerSample}`);
  }

  return samples;
}

/**
 * Resample audio to target sample rate (simple linear interpolation)
 */
export function resample(
  audioData: Float32Array,
  originalSampleRate: number,
  targetSampleRate: number = DEFAULT_SAMPLE_RATE
): Float32Array {
  if (originalSampleRate === targetSampleRate) {
    return audioData;
  }

  const ratio = originalSampleRate / targetSampleRate;
  const newLength = Math.floor(audioData.length / ratio);
  const resampled = new Float32Array(newLength);

  for (let i = 0; i < newLength; i++) {
    const srcIndex = i * ratio;
    const srcIndexFloor = Math.floor(srcIndex);
    const srcIndexCeil = Math.min(srcIndexFloor + 1, audioData.length - 1);
    const fraction = srcIndex - srcIndexFloor;

    resampled[i] =
      audioData[srcIndexFloor] * (1 - fraction) +
      audioData[srcIndexCeil] * fraction;
  }

  return resampled;
}

export const DISEASE_LABELS: Record<number, string> = {
  0: "COPD",
  1: "Healthy",
  2: "URTI",
  3: "Bronchiectasis",
  4: "Pneumonia",
  5: "Bronchiolitis",
};

export const EXPECTED_FEATURES = 166;
export const MODEL_INPUT_SHAPE = [1, 166, 1];

// ==============================================================================
// FEATURE SCALING (StandardScaler)
// ==============================================================================

/**
 * StandardScaler parameters (mean and std for each of 166 features)
 * These values MUST be extracted from the trained scaler (feature_scaler.pkl)
 *
 * To extract these values from Python:
 * ```python
 * import pickle
 * import json
 *
 * with open('feature_scaler.pkl', 'rb') as f:
 *     scaler = pickle.load(f)
 *
 * scaler_params = {
 *     "mean": scaler.mean_.tolist(),
 *     "scale": scaler.scale_.tolist()
 * }
 * print(json.dumps(scaler_params, indent=2))
 * ```
 *
 * Then replace SCALER_MEAN and SCALER_SCALE arrays below.
 */

// PLACEHOLDER: Replace these with actual values from feature_scaler.pkl
// These are temporary values that will NOT produce correct predictions!
// You MUST extract the actual scaler parameters from your trained model.
let SCALER_MEAN: number[] | null = null;
let SCALER_SCALE: number[] | null = null;

/**
 * Set the scaler parameters extracted from feature_scaler.pkl
 * Call this during app initialization with the actual scaler values
 */
export function setScalerParams(mean: number[], scale: number[]): void {
  if (mean.length !== EXPECTED_FEATURES || scale.length !== EXPECTED_FEATURES) {
    throw new Error(
      `Scaler parameters must have ${EXPECTED_FEATURES} values each. ` +
        `Got mean: ${mean.length}, scale: ${scale.length}`
    );
  }
  SCALER_MEAN = mean;
  SCALER_SCALE = scale;
  console.log("[Scaler] Parameters set successfully");
}

/**
 * Check if scaler parameters are loaded
 */
export function isScalerReady(): boolean {
  return SCALER_MEAN !== null && SCALER_SCALE !== null;
}

/**
 * Apply StandardScaler transformation to features
 * Formula: scaled = (features - mean) / std
 *
 * This matches sklearn.preprocessing.StandardScaler.transform()
 */
export function scaleFeatures(features: Float32Array): Float32Array {
  if (!SCALER_MEAN || !SCALER_SCALE) {
    console.warn(
      "[Scaler] WARNING: Scaler parameters not set! " +
        "Features will NOT be scaled. Predictions may be incorrect. " +
        "Call setScalerParams() with values from feature_scaler.pkl"
    );
    return features;
  }

  const scaled = new Float32Array(features.length);
  for (let i = 0; i < features.length; i++) {
    // Avoid division by zero
    const std = SCALER_SCALE[i] !== 0 ? SCALER_SCALE[i] : 1e-10;
    scaled[i] = (features[i] - SCALER_MEAN[i]) / std;
  }

  return scaled;
}

/**
 * Extract features AND apply scaling in one call
 * This is the recommended function to use for inference
 */
export function extractAndScaleFeatures(
  audioData: Float32Array | number[],
  sampleRate: number = DEFAULT_SAMPLE_RATE
): Float32Array {
  const features = extractFeatures(audioData, sampleRate);
  return scaleFeatures(features);
}
