/**
 * On-Device TFLite Inference Service
 * Runs the respiratory disease model directly on the device
 */

import { loadTensorflowModel, TensorflowModel } from "react-native-fast-tflite";
import {
  extractFeatures,
  prepareModelInput,
  resample,
  scaleFeatures,
  isScalerReady,
  DISEASE_LABELS,
  EXPECTED_FEATURES,
} from "./audio-processor";

let model: TensorflowModel | null = null;
let modelLoaded = false;

export interface PredictionResult {
  predictions: Record<string, number>;
  top_prediction: string;
  confidence: number;
  inferenceTimeMs: number;
}

/**
 * Load the TFLite model from assets
 */
export async function loadModel(): Promise<boolean> {
  if (modelLoaded && model) {
    return true;
  }

  try {
    // Load model using react-native-fast-tflite with require()
    // The require() must be passed directly to loadTensorflowModel
    model = await loadTensorflowModel(
      require("../assets/respiratory_disease_model.tflite")
    );

    modelLoaded = true;
    console.log("TFLite model loaded successfully");
    return true;
  } catch (error) {
    console.error("Failed to load TFLite model:", error);
    modelLoaded = false;
    return false;
  }
}

/**
 * Check if model is loaded and ready
 */
export function isModelReady(): boolean {
  return modelLoaded && model !== null;
}

/**
 * Run inference on audio data
 */
export async function runInference(
  audioData: Float32Array,
  sampleRate: number = 22050
): Promise<PredictionResult> {
  if (!model) {
    throw new Error("Model not loaded. Call loadModel() first.");
  }

  const startTime = performance.now();

  // Resample to 22050 Hz if needed (librosa default)
  const resampledAudio = resample(audioData, sampleRate, 22050);

  // Extract features
  const features = extractFeatures(resampledAudio, 22050);

  if (features.length !== EXPECTED_FEATURES) {
    throw new Error(
      `Feature extraction error: expected ${EXPECTED_FEATURES} features, got ${features.length}`
    );
  }

  // Apply StandardScaler transformation (CRITICAL for correct predictions)
  if (!isScalerReady()) {
    console.warn(
      "[Inference] WARNING: Scaler not initialized! " +
        "Predictions may be incorrect. Call setScalerParams() first."
    );
  }
  const scaledFeatures = scaleFeatures(features);

  // Prepare input for model
  const inputData = prepareModelInput(scaledFeatures);

  // Run inference
  const output = await model.run([inputData]);

  const inferenceTimeMs = performance.now() - startTime;

  // Process output
  const probabilities = output[0] as Float32Array;

  // Create predictions object
  const predictions: Record<string, number> = {};
  let maxProb = 0;
  let maxIdx = 0;

  for (let i = 0; i < probabilities.length; i++) {
    const prob = probabilities[i];
    const label = DISEASE_LABELS[i] || `Class_${i}`;
    predictions[label] = prob;

    if (prob > maxProb) {
      maxProb = prob;
      maxIdx = i;
    }
  }

  return {
    predictions,
    top_prediction: DISEASE_LABELS[maxIdx] || `Class_${maxIdx}`,
    confidence: maxProb,
    inferenceTimeMs,
  };
}

/**
 * Process audio file and run inference
 */
export async function predictFromAudioFile(
  audioUri: string,
  sampleRate: number = 44100
): Promise<PredictionResult> {
  // This will be implemented based on how audio is loaded
  // For now, this is a placeholder that should be connected to
  // the audio loading mechanism
  throw new Error("Use predictFromAudioData with decoded audio samples");
}

/**
 * Run inference on raw audio samples
 */
export async function predictFromAudioData(
  audioData: Float32Array,
  sampleRate: number
): Promise<PredictionResult> {
  return runInference(audioData, sampleRate);
}

/**
 * Cleanup model resources
 */
export function unloadModel(): void {
  if (model) {
    // Model cleanup if needed
    model = null;
    modelLoaded = false;
  }
}
