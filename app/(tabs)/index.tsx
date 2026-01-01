import React from "react";
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  Platform,
  TouchableOpacity,
} from "react-native";
import { useRouter } from "expo-router";

export default function HomeScreen() {
  const router = useRouter();

  return (
    <ScrollView style={styles.container}>
      <View style={styles.header}>
        <Text style={styles.title}>🫁 Respiratory</Text>
        <Text style={styles.title}>Disease Detector</Text>
        <Text style={styles.subtitle}>AI-Powered Analysis</Text>
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>How It Works</Text>
        <View style={styles.step}>
          <Text style={styles.stepNumber}>1</Text>
          <View style={styles.stepContent}>
            <Text style={styles.stepTitle}>Upload Audio</Text>
            <Text style={styles.stepText}>
              Select a WAV audio file containing respiratory sounds (breathing,
              coughing)
            </Text>
          </View>
        </View>
        <View style={styles.step}>
          <Text style={styles.stepNumber}>2</Text>
          <View style={styles.stepContent}>
            <Text style={styles.stepTitle}>AI Analysis</Text>
            <Text style={styles.stepText}>
              Our on-device AI model analyzes the audio patterns
            </Text>
          </View>
        </View>
        <View style={styles.step}>
          <Text style={styles.stepNumber}>3</Text>
          <View style={styles.stepContent}>
            <Text style={styles.stepTitle}>Get Results</Text>
            <Text style={styles.stepText}>
              View probability scores for different respiratory conditions
            </Text>
          </View>
        </View>
      </View>

      <View style={styles.card}>
        <Text style={styles.cardTitle}>Detectable Conditions</Text>
        <View style={styles.conditionList}>
          {[
            { name: "Healthy", color: "#4CAF50" },
            { name: "COPD", color: "#F44336" },
            { name: "URTI", color: "#FF9800" },
            { name: "Bronchiectasis", color: "#9C27B0" },
            { name: "Pneumonia", color: "#E91E63" },
            { name: "Bronchiolitis", color: "#2196F3" },
          ].map((condition) => (
            <View key={condition.name} style={styles.conditionItem}>
              <View
                style={[
                  styles.conditionDot,
                  { backgroundColor: condition.color },
                ]}
              />
              <Text style={styles.conditionName}>{condition.name}</Text>
            </View>
          ))}
        </View>
      </View>

      <TouchableOpacity
        style={styles.startButton}
        onPress={() => router.push("/(tabs)/diagnose-on-device")}
      >
        <Text style={styles.startButtonText}>Start Analysis →</Text>
      </TouchableOpacity>

      <View style={styles.privacyCard}>
        <Text style={styles.privacyText}>
          🔒 All audio is processed locally on the device and never uploaded.
        </Text>
      </View>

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
    padding: 24,
    paddingTop: Platform.OS === "ios" ? 60 : 40,
    backgroundColor: "#007AFF",
    alignItems: "center",
  },
  title: {
    fontSize: 28,
    fontWeight: "bold",
    color: "#fff",
    textAlign: "center",
  },
  subtitle: {
    fontSize: 16,
    color: "rgba(255,255,255,0.8)",
    marginTop: 8,
  },
  card: {
    backgroundColor: "#fff",
    margin: 16,
    marginBottom: 8,
    padding: 20,
    borderRadius: 16,
    shadowColor: "#000",
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 8,
    elevation: 3,
  },
  cardTitle: {
    fontSize: 18,
    fontWeight: "600",
    color: "#333",
    marginBottom: 16,
  },
  step: {
    flexDirection: "row",
    marginBottom: 16,
  },
  stepNumber: {
    width: 28,
    height: 28,
    borderRadius: 14,
    backgroundColor: "#007AFF",
    color: "#fff",
    textAlign: "center",
    lineHeight: 28,
    fontWeight: "bold",
    marginRight: 12,
  },
  stepContent: {
    flex: 1,
  },
  stepTitle: {
    fontSize: 16,
    fontWeight: "600",
    color: "#333",
    marginBottom: 4,
  },
  stepText: {
    fontSize: 14,
    color: "#666",
    lineHeight: 20,
  },
  conditionList: {
    flexDirection: "row",
    flexWrap: "wrap",
  },
  conditionItem: {
    flexDirection: "row",
    alignItems: "center",
    width: "50%",
    marginBottom: 12,
  },
  conditionDot: {
    width: 12,
    height: 12,
    borderRadius: 6,
    marginRight: 8,
  },
  conditionName: {
    fontSize: 14,
    color: "#333",
  },
  startButton: {
    backgroundColor: "#4CAF50",
    margin: 16,
    marginTop: 8,
    padding: 18,
    borderRadius: 30,
    alignItems: "center",
  },
  startButtonText: {
    color: "#fff",
    fontSize: 18,
    fontWeight: "600",
  },
  privacyCard: {
    backgroundColor: "#E8F5E9",
    margin: 16,
    marginTop: 0,
    padding: 16,
    borderRadius: 12,
  },
  privacyTitle: {
    fontSize: 16,
    fontWeight: "600",
    color: "#2E7D32",
    marginBottom: 8,
  },
  privacyText: {
    fontSize: 14,
    color: "#2E7D32",
    lineHeight: 20,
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
    lineHeight: 18,
  },
});
