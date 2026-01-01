# Respiratory Disease Prediction - Mobile App Setup

## Architecture Overview (On-Device)

```
┌─────────────────────────────────────────────────────────────┐
│                    React Native App                          │
│                                                              │
│  ┌─────────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │   Record    │ -> │   Extract    │ -> │   TFLite      │  │
│  │   Audio     │    │   Features   │    │   Inference   │  │
│  │  (expo-av)  │    │  (JS/FFT)    │    │  (on-device)  │  │
│  └─────────────┘    └──────────────┘    └───────────────┘  │
│                                                              │
│  🔒 100% On-Device - No data leaves your phone              │
└─────────────────────────────────────────────────────────────┘
```

## Key Features

- ✅ **Fully offline** - No internet required after install
- ✅ **Privacy-first** - Audio never leaves the device
- ✅ **Fast inference** - Results in milliseconds
- ✅ **Cross-platform** - iOS and Android support

## Setup Instructions

### 1. Install Dependencies

```bash
cd mobile-app
npm install
```

### 2. Add the TFLite Model

The model should be at `assets/respiratory_disease_model.tflite`.

```bash
# Windows
copy ..\respiratory_disease_model.tflite assets\

# macOS/Linux
cp ../respiratory_disease_model.tflite assets/
```

### 3. Build and Run (Development Build Required)

```bash
npx expo prebuild
npx expo run:android  # or run:ios
```

## Feature Extraction (168 Features)

| Feature         | Count | Description                         |
| --------------- | ----- | ----------------------------------- |
| MFCCs           | 40    | Mel-frequency cepstral coefficients |
| Mel Spectrogram | 128   | Mel-scale spectrogram bins          |

## Disease Classes

| Index | Condition      |
| ----- | -------------- |
| 0     | COPD           |
| 1     | Healthy        |
| 2     | URTI           |
| 3     | Bronchiectasis |
| 4     | Pneumonia      |
| 5     | Bronchiolitis  |

| Feature         | Count   | Description                         |
| --------------- | ------- | ----------------------------------- |
| MFCCs           | 40      | Mel-frequency cepstral coefficients |
| Mel Spectrogram | 128     | Mel-scale spectrogram bins          |
| **Total**       | **168** | Input shape: `(1, 168, 1)`          |

## Alternative: On-Device Preprocessing (Advanced)

If you need fully offline inference, you have these options:

### Option A: React Native Audio API (Experimental)

```bash
npm install react-native-audio-api
```

You'd need to implement FFT, Mel filterbanks, and DCT manually - this is complex and may not match librosa exactly.

### Option B: TensorFlow.js with Audio Preprocessing

Convert your full pipeline (preprocessing + model) to TensorFlow.js, but this requires modifying your model architecture.

### Option C: Native Modules

Write native iOS (Swift) and Android (Kotlin) modules using platform audio APIs. Libraries like Essentia or TarsosDSP can help.

**Recommendation:** Stick with the server approach for reliability and consistency with your trained model.

```bash
npx eas build --platform android --profile development
npx expo start --dev-client

```

Prepared Test Audio Samples:
  COPD:
    - 186_3b3_Tc_mc_AKGC417L.wav
    - 213_1p2_Pr_mc_AKGC417L.wav
  Healthy:
    - 159_1b1_Ar_sc_Meditron.wav
    - 214_1b1_Ar_sc_Meditron.wav
  URTI:
    - 188_1b1_Pl_sc_Meditron.wav
    - 188_1b1_Tc_sc_Meditron.wav
  Bronchiectasis:
    - 116_1b2_Tc_sc_Meditron.wav
    - 169_1b2_Ll_sc_Meditron.wav
  Pneumonia:
    - 219_2b2_Tc_mc_LittC2SE.wav
    - 226_1b1_Ll_sc_Meditron.wav
  Bronchiolitis:
    - 149_1b1_Al_sc_Meditron.wav
    - 167_1b1_Al_sc_Meditron.wav