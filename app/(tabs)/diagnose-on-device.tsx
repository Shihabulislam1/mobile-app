import React, { useState } from "react";
import {
  View,
  Text,
  StyleSheet,
  TouchableOpacity,
  ScrollView,
  Alert,
  Platform,
  ActivityIndicator,
} from "react-native";
import * as DocumentPicker from "expo-document-picker";
import * as FileSystem from "expo-file-system/legacy";
import { useOnDevicePrediction } from "../../hooks/use-on-device-prediction";
import { PredictionResults } from "../../components/prediction-results";
import { decodePCM16, resample, parseWavHeader } from "../../services/audio-processor";

export default function DiagnoseOnDeviceScreen() {
  const [processingStatus, setProcessingStatus] = useState<string>("");
  const [selectedFileName, setSelectedFileName] = useState<string>("");

  const {
    isLoading,
    isModelLoading,
    error,
    result,
    isModelReady,
    predict,
    reset,
    reloadModel,
  } = useOnDevicePrediction();

  const pickAudioFile = async () => {
    try {
      reset();
      setSelectedFileName("");

      const pickerResult = await DocumentPicker.getDocumentAsync({
        type: ["audio/*"],
        copyToCacheDirectory: true,
      });

      if (!pickerResult.canceled && pickerResult.assets[0]) {
        const asset = pickerResult.assets[0];
        setSelectedFileName(asset.name);
        await processAudioFile(asset.uri);
      }
    } catch (err) {
      Alert.alert("Error", "Failed to pick audio file");
      console.error("Failed to pick file:", err);
    }
  };

  const processAudioFile = async (uri: string) => {
    try {
      setProcessingStatus("Reading audio file...");

      // Read the audio file as base64
      const base64Audio = await FileSystem.readAsStringAsync(uri, {
        encoding: "base64",
      });

      setProcessingStatus("Decoding audio...");

      // Convert base64 to ArrayBuffer
      const binaryString = atob(base64Audio);
      const bytes = new Uint8Array(binaryString.length);
      for (let i = 0; i < binaryString.length; i++) {
        bytes[i] = binaryString.charCodeAt(i);
      }
      const arrayBuffer = bytes.buffer;

      // Parse WAV header to get actual sample rate and data location
      const wavInfo = parseWavHeader(arrayBuffer);
      if (!wavInfo) {
        throw new Error("Invalid WAV file format");
      }

      console.log(`WAV Info: ${wavInfo.sampleRate}Hz, ${wavInfo.numChannels}ch, ${wavInfo.bitsPerSample}bit`);

      // Extract PCM data using parsed offset
      const pcmData = arrayBuffer.slice(wavInfo.dataOffset, wavInfo.dataOffset + wavInfo.dataSize);

      setProcessingStatus("Processing audio features...");

      // Decode PCM to float samples
      let audioSamples = decodePCM16(pcmData);

      // Handle stereo to mono conversion if needed
      if (wavInfo.numChannels === 2) {
        const monoSamples = new Float32Array(audioSamples.length / 2);
        for (let i = 0; i < monoSamples.length; i++) {
          // Average left and right channels
          monoSamples[i] = (audioSamples[i * 2] + audioSamples[i * 2 + 1]) / 2;
        }
        audioSamples = monoSamples;
      }

      // Resample to 22050 Hz (librosa default) using actual sample rate from file
      const resampledAudio = resample(audioSamples, wavInfo.sampleRate, 22050);

      setProcessingStatus("Running inference...");

      // Run prediction
      await predict(resampledAudio, 22050);

      setProcessingStatus("");
    } catch (err) {
      console.error("Audio processing error:", err);
      setProcessingStatus("");
      Alert.alert(
        "Error",
        `Failed to process audio: ${err instanceof Error ? err.message : "Unknown error"}`
      );
    }
  };

  const isButtonDisabled = !isModelReady || isLoading || isModelLoading;

  return (
    <ScrollView style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>Respiratory Analysis</Text>
        <Text style={styles.subtitle}>On-Device AI</Text>
        <View
          style={[
            styles.modelStatus,
            {
              backgroundColor: isModelReady
                ? "#4CAF50"
                : isModelLoading
                  ? "#FF9800"
                  : "#F44336",
            },
          ]}
        >
          <Text style={styles.modelStatusText}>
            {isModelLoading
              ? "Loading Model..."
              : isModelReady
                ? "Model Ready"
                : "Model Error"}
          </Text>
        </View>
      </View>

      {/* Model Loading Indicator */}
      {isModelLoading && (
        <View style={styles.loadingContainer}>
          <ActivityIndicator size="large" color="#007AFF" />
          <Text style={styles.loadingText}>Loading AI model...</Text>
        </View>
      )}

      {/* Model Error with Retry */}
      {!isModelLoading && !isModelReady && (
        <View style={styles.errorContainer}>
          <Text style={styles.errorText}>Failed to load AI model</Text>
          <TouchableOpacity style={styles.retryButton} onPress={reloadModel}>
            <Text style={styles.retryButtonText}>Retry</Text>
          </TouchableOpacity>
        </View>
      )}

      <View style={styles.instructions}>
        <Text style={styles.instructionsTitle}>How to use:</Text>
        <Text style={styles.instructionsText}>
          1. Upload a respiratory audio file (WAV format){"\n"}
          2. Wait for AI analysis{"\n"}
          3. View the diagnosis results
        </Text>
      </View>

      {/* Upload Section */}
      <View style={styles.uploadSection}>
        {processingStatus !== "" && (
          <View style={styles.processingIndicator}>
            <ActivityIndicator size="small" color="#007AFF" />
            <Text style={styles.processingText}>{processingStatus}</Text>
          </View>
        )}

        {selectedFileName !== "" && processingStatus === "" && (
          <Text style={styles.selectedFile}>📄 {selectedFileName}</Text>
        )}

        <TouchableOpacity
          style={[
            styles.uploadButton,
            isButtonDisabled && styles.buttonDisabled,
          ]}
          onPress={pickAudioFile}
          disabled={isButtonDisabled}
        >
          <Text style={styles.uploadButtonText}>📁 Upload Audio File</Text>
        </TouchableOpacity>

        <Text style={styles.supportedFormats}>Supported: WAV files</Text>
      </View>

      {/* Results Section */}
      <PredictionResults result={result} isLoading={isLoading} error={error} />

      {/* Inference Time */}
      {result?.inferenceTimeMs && (
        <View style={styles.inferenceTime}>
          <Text style={styles.inferenceTimeText}>
            ⚡ Inference time: {result.inferenceTimeMs.toFixed(0)}ms
          </Text>
        </View>
      )}

      {/* Privacy Notice */}
      <View style={styles.privacyNotice}>
        <Text style={styles.privacyText}>
          🔒 All audio is processed locally on the device and never uploaded.
        </Text>
      </View>

      {/* Disclaimer */}
      <View style={styles.disclaimer}>
        <Text style={styles.disclaimerText}>
          Developed by MD. ABUL HASAN and TAHMINA NISHI.
        </Text>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: "#f5f5f5",
  },
  header: {
    padding: 20,
    paddingTop: Platform.OS === "ios" ? 60 : 40,
    backgroundColor: "#007AFF",
  },
  title: {
    fontSize: 28,
    fontWeight: "bold",
    color: "#fff",
  },
  subtitle: {
    fontSize: 14,
    color: "rgba(255,255,255,0.8)",
    marginBottom: 8,
  },
  modelStatus: {
    alignSelf: "flex-start",
    paddingHorizontal: 12,
    paddingVertical: 4,
    borderRadius: 12,
  },
  modelStatusText: {
    color: "#fff",
    fontSize: 12,
    fontWeight: "600",
  },
  loadingContainer: {
    alignItems: "center",
    padding: 40,
  },
  loadingText: {
    marginTop: 12,
    fontSize: 16,
    color: "#666",
  },
  errorContainer: {
    alignItems: "center",
    padding: 20,
    margin: 16,
    backgroundColor: "#FFEBEE",
    borderRadius: 12,
  },
  errorText: {
    fontSize: 16,
    color: "#C62828",
    marginBottom: 12,
  },
  retryButton: {
    backgroundColor: "#007AFF",
    paddingHorizontal: 24,
    paddingVertical: 10,
    borderRadius: 20,
  },
  retryButtonText: {
    color: "#fff",
    fontWeight: "600",
  },
  instructions: {
    backgroundColor: "#E3F2FD",
    margin: 16,
    padding: 16,
    borderRadius: 12,
  },
  instructionsTitle: {
    fontSize: 16,
    fontWeight: "600",
    color: "#1565C0",
    marginBottom: 8,
  },
  instructionsText: {
    fontSize: 14,
    color: "#333",
    lineHeight: 22,
  },
  uploadSection: {
    alignItems: "center",
    padding: 20,
  },
  uploadButton: {
    backgroundColor: "#007AFF",
    paddingHorizontal: 32,
    paddingVertical: 16,
    borderRadius: 30,
    minWidth: 200,
    alignItems: "center",
    marginBottom: 16,
  },
  uploadButtonText: {
    color: "#fff",
    fontSize: 18,
    fontWeight: "600",
  },
  selectedFile: {
    backgroundColor: "#E3F2FD",
    padding: 12,
    borderRadius: 8,
    marginBottom: 16,
    width: "100%",
  },
  selectedFileName: {
    fontSize: 14,
    color: "#1565C0",
    textAlign: "center",
  },
  analyzeButton: {
    backgroundColor: "#4CAF50",
    paddingHorizontal: 32,
    paddingVertical: 16,
    borderRadius: 30,
    minWidth: 200,
    alignItems: "center",
  },
  analyzeButtonText: {
    color: "#fff",
    fontSize: 18,
    fontWeight: "600",
  },
  processingIndicator: {
    flexDirection: "row",
    alignItems: "center",
    marginBottom: 16,
  },
  processingText: {
    fontSize: 14,
    color: "#666",
    marginLeft: 8,
  },
  supportedFormats: {
    marginTop: 12,
    padding: 8,
  },
  supportedFormatsText: {
    fontSize: 12,
    color: "#666",
    textAlign: "center",
  },
  buttonDisabled: {
    opacity: 0.5,
  },
  inferenceTime: {
    alignItems: "center",
    marginTop: -8,
    marginBottom: 8,
  },
  inferenceTimeText: {
    fontSize: 12,
    color: "#4CAF50",
  },
  privacyNotice: {
    margin: 16,
    marginTop: 0,
    padding: 12,
    backgroundColor: "#E8F5E9",
    borderRadius: 12,
  },
  privacyText: {
    fontSize: 12,
    color: "#2E7D32",
    textAlign: "center",
  },
  disclaimer: {
    margin: 16,
    marginTop: 0,
    padding: 16,
    backgroundColor: "#FFF3E0",
    borderRadius: 12,
    marginBottom: 32,
  },
  disclaimerText: {
    fontSize: 12,
    color: "#E65100",
    textAlign: "center",
  },
});
