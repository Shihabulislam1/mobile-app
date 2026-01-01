import React from "react";
import {
  View,
  Text,
  StyleSheet,
  ActivityIndicator,
  ScrollView,
} from "react-native";

interface PredictionResult {
  predictions: Record<string, number>;
  top_prediction: string;
  confidence: number;
  inferenceTimeMs?: number;
}

interface Props {
  result: PredictionResult | null;
  isLoading: boolean;
  error: string | null;
}

const DISEASE_COLORS: Record<string, string> = {
  Healthy: "#4CAF50",
  COPD: "#F44336",
  URTI: "#FF9800",
  Bronchiectasis: "#9C27B0",
  Pneumonia: "#E91E63",
  Bronchiolitis: "#2196F3",
};

const DISEASE_ADVICE: Record<string, string[]> = {
  Healthy: [
    "Continue maintaining good respiratory health with regular exercise",
    "Stay hydrated and maintain a balanced diet rich in fruits and vegetables",
    "Avoid smoking and exposure to secondhand smoke",
    "Practice deep breathing exercises to strengthen lung capacity",
    "Get regular health check-ups to monitor your respiratory health",
  ],
  COPD: [
    "Quit smoking immediately if you haven't already - it's the most important step",
    "Use prescribed inhalers and medications as directed by your doctor",
    "Engage in pulmonary rehabilitation programs to improve breathing",
    "Avoid air pollutants, dust, and chemical fumes",
    "Get vaccinated against flu and pneumonia to prevent complications",
  ],
  URTI: [
    "Rest adequately and get plenty of sleep to help your body recover",
    "Stay well-hydrated with water, warm soups, and herbal teas",
    "Use saline nasal sprays to relieve congestion",
    "Gargle with warm salt water to soothe a sore throat",
    "Consult a doctor if symptoms persist beyond 10 days or worsen",
  ],
  Bronchiectasis: [
    "Perform airway clearance techniques daily as recommended by your doctor",
    "Take prescribed antibiotics to manage and prevent infections",
    "Stay up-to-date with vaccinations, especially flu and pneumonia",
    "Exercise regularly to improve lung function and overall fitness",
    "Avoid respiratory irritants like smoke, dust, and strong fumes",
  ],
  Pneumonia: [
    "Seek immediate medical attention - pneumonia requires professional treatment",
    "Complete the full course of prescribed antibiotics even if feeling better",
    "Rest as much as possible to allow your body to fight the infection",
    "Stay hydrated to help loosen mucus and prevent dehydration",
    "Monitor symptoms closely and return to doctor if breathing worsens",
  ],
  Bronchiolitis: [
    "Keep the airways clear using a bulb syringe for nasal suction if needed",
    "Use a cool-mist humidifier to add moisture to the air",
    "Ensure adequate fluid intake to prevent dehydration",
    "Monitor breathing closely - seek emergency care if breathing becomes labored",
    "Wash hands frequently to prevent spreading the infection to others",
  ],
};

export function PredictionResults({ result, isLoading, error }: Props) {
  if (isLoading) {
    return (
      <View style={styles.container}>
        <ActivityIndicator size="large" color="#007AFF" />
        <Text style={styles.loadingText}>Analyzing audio...</Text>
      </View>
    );
  }

  if (error) {
    return (
      <View style={styles.container}>
        <Text style={styles.errorText}>❌ {error}</Text>
      </View>
    );
  }

  if (!result) {
    return (
      <View style={styles.container}>
        <Text style={styles.placeholderText}>
          Record or upload audio to get predictions
        </Text>
      </View>
    );
  }

  const sortedPredictions = Object.entries(result.predictions).sort(
    ([, a], [, b]) => b - a
  );

  const advice = DISEASE_ADVICE[result.top_prediction] || [];

  return (
    <View style={styles.container}>
      {/* Top Prediction */}
      <View
        style={[
          styles.topPrediction,
          { backgroundColor: DISEASE_COLORS[result.top_prediction] || "#666" },
        ]}
      >
        <Text style={styles.topLabel}>Predicted Condition</Text>
        <Text style={styles.topDisease}>{result.top_prediction}</Text>
        <Text style={styles.topConfidence}>
          {(result.confidence * 100).toFixed(1)}% confidence
        </Text>
      </View>

      {/* Health Advice Section */}
      {advice.length > 0 && (
        <View style={styles.adviceSection}>
          <Text style={styles.sectionTitle}>💡 Health Advice</Text>
          {advice.map((tip, index) => (
            <View key={index} style={styles.adviceItem}>
              <Text style={styles.adviceNumber}>{index + 1}</Text>
              <Text style={styles.adviceText}>{tip}</Text>
            </View>
          ))}
        </View>
      )}

      {/* All Predictions */}
      <Text style={styles.sectionTitle}>All Predictions</Text>
      {sortedPredictions.map(([disease, probability]) => (
        <View key={disease} style={styles.predictionRow}>
          <View style={styles.predictionInfo}>
            <View
              style={[
                styles.colorDot,
                { backgroundColor: DISEASE_COLORS[disease] || "#666" },
              ]}
            />
            <Text style={styles.diseaseName} numberOfLines={1}>
              {disease}
            </Text>
          </View>
          <View style={styles.probabilityBarContainer}>
            <View
              style={[
                styles.probabilityBar,
                {
                  width: `${probability * 100}%`,
                  backgroundColor: DISEASE_COLORS[disease] || "#666",
                },
              ]}
            />
          </View>
          <Text style={styles.probabilityText}>
            {(probability * 100).toFixed(1)}%
          </Text>
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    padding: 16,
    backgroundColor: "#fff",
    borderRadius: 12,
    margin: 16,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 3,
  },
  loadingText: {
    textAlign: "center",
    marginTop: 12,
    color: "#666",
    fontSize: 16,
  },
  errorText: {
    color: "#F44336",
    textAlign: "center",
    fontSize: 16,
  },
  placeholderText: {
    color: "#999",
    textAlign: "center",
    fontSize: 16,
  },
  topPrediction: {
    padding: 20,
    borderRadius: 12,
    alignItems: "center",
    marginBottom: 20,
  },
  topLabel: {
    color: "rgba(255,255,255,0.8)",
    fontSize: 14,
  },
  topDisease: {
    color: "#fff",
    fontSize: 28,
    fontWeight: "bold",
    marginVertical: 8,
  },
  topConfidence: {
    color: "rgba(255,255,255,0.9)",
    fontSize: 18,
  },
  sectionTitle: {
    fontSize: 18,
    fontWeight: "600",
    marginBottom: 12,
    color: "#333",
  },
  predictionRow: {
    flexDirection: "row",
    alignItems: "center",
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: "#f0f0f0",
  },
  predictionInfo: {
    flexDirection: "row",
    alignItems: "center",
    width: 120,
  },
  colorDot: {
    width: 12,
    height: 12,
    borderRadius: 6,
    marginRight: 8,
    flexShrink: 0,
  },
  diseaseName: {
    fontSize: 13,
    color: "#333",
    flex: 1,
  },
  probabilityBarContainer: {
    flex: 1,
    height: 8,
    backgroundColor: "#E0E0E0",
    borderRadius: 4,
    marginHorizontal: 8,
    overflow: "hidden",
  },
  probabilityBar: {
    height: 8,
    borderRadius: 4,
  },
  probabilityText: {
    fontSize: 13,
    color: "#666",
    width: 50,
    textAlign: "right",
  },
  adviceSection: {
    backgroundColor: "#F5F5F5",
    borderRadius: 12,
    padding: 16,
    marginBottom: 20,
  },
  adviceItem: {
    flexDirection: "row",
    marginBottom: 12,
  },
  adviceNumber: {
    width: 24,
    height: 24,
    borderRadius: 12,
    backgroundColor: "#007AFF",
    color: "#fff",
    textAlign: "center",
    lineHeight: 24,
    fontSize: 14,
    fontWeight: "600",
    marginRight: 12,
  },
  adviceText: {
    flex: 1,
    fontSize: 14,
    color: "#333",
    lineHeight: 20,
  },
});
