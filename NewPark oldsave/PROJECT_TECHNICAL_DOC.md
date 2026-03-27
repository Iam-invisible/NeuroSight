# NeuroSight: Technical Project Rundown

This document provides a detailed technical overview of the **NeuroSight** multi-modal Parkinson's detection system.

## 1. System Architecture
NeuroSight follows a **Modular Multi-Modal Architecture**. The project is split into two primary layers to ensure high maintainability and scalability.

- **`core/` (The Brain)**: Contains all mathematical, signal processing, and neural network logic.
    - `vocal.py`: Consolidates models and preprocessing for audio signals.
    - `retinal.py`: Consolidates models and image processing for fundus scans.
- **`ui/` (The Interface)**: Handles the presentation layer using Streamlit.
    - `vocal.py` & `retinal.py`: Specialized dashboards for individual modality deep-dives.
    - `unified.py`: The "Integrated Diagnosis" hub that fuses both data streams.
    - `styles.py`: Centralized CSS for premium aesthetics.

---

## 2. Vocal Biomarker Analysis
The vocal module detects early signs of Parkinson's via subtle tremors and resonance instabilities in speech.

### A. Model Architecture: Hybrid CNN-RNN
- **CNN Backbone**: MobileNetV3-Small pre-trained on ImageNet, adapted to process Mel-Spectrograms (visual representations of sound frequencies over time).
- **RNN Layer**: A 2-layer Bidirectional LSTM (Long Short-Term Memory) that processes 20-dimensional MFCCs (Mel-frequency cepstral coefficients) to capture temporal patterns.
- **Fusion Layer**: A custom `VocalFusionLayer` with learnable weights that merges the CNN spectral features with the RNN temporal features.
- **Classifier**: A Multi-Layer Perceptron (MLP) with Dropout (0.3) for final probability estimation.

### B. Signal Processing & Biomarkers
- **Jitter**: Measures frequency instability (cycle-to-cycle variation in pitch).
- **Shimmer**: Measures amplitude instability (cycle-to-cycle variation in loudness).
- **HNR (Harmonic-to-Noise Ratio)**: Quantifies the "purity" of the voice vs. hoarseness or breathiness.
- **Mel-Spectrograms**: Resized to 224x224 for the CNN.
- **Spectral Explainability (Grad-CAM)**: Generates a heatmap over the Mel-spectrogram to visualize which frequency bands and temporal segments the AI is prioritizing for Parkinson's detection (e.g., focus on micro-tremors in specific frequency ranges).
- **Integration**: Uses `librosa` for spectral features and `parselmouth` (Praat) for clinical-grade jitter/shimmer calculations.

---

## 3. Retinal Neuro-Vascular Analysis
The retinal module uses the eye as a "window to the brain" to detect neurodegeneration via vascular patterns.

### A. Model Architecture: Sequential Dual-Stream
1. **Segmentation**: A custom **U-Net** architecture extracts the vascular map (blood vessel network) from the raw fundus image.
2. **Classifier**: A hybrid **EfficientNet-B0** classifier. Instead of 3-channel RGB, it takes a **4-channel input**: (Red, Green, Blue + The Vessel Map). This forces the AI to focus on vascular thinning.

### B. Computational Biomarkers
- **Fractal Dimension ($D_f$)**: Measures the complexity and "health" of the branching vessel network. Parkinson's is associated with a decrease in $D_f$ (vascular thinning).
- **Tortuosity**: Calculated via region-prop bounding boxes on skeletonized vessels.
- **Vessel Density**: The ratio of vessel-positive pixels to total pixels.
- **Explainability (Grad-CAM)**: Generates a diagnostic heatmap showing exactly where the AI sees neuro-vascular abnormalities.

---

## 4. Multi-Modal Fusion Engine
The most advanced part of the project is the **Integrated Diagnosis** tab.

### A. The 60/40 Research Baseline
Based on comparative research, vocal biomarkers show slightly higher raw sensitivity (0.97 AUC) than retinal imaging (0.92 AUC). As such, the system uses a **60% Vocal / 40% Retinal** baseline weight.

### B. Dynamic Confidence-Weighted Fusion
The system calculates a "Certainty" score for every scan/recording:
- **Certainty ($C$)** = $|Probability - 0.5| \times 2$.
    - If the result is 99% or 1%, Certainty is 1.0 (High).
    - If the result is 51%, Certainty is 0.02 (Low).

The final **Unified Score** is fused on-the-spot:
$$Unified = \frac{(Prob_v \times C_v \times 0.6) + (Prob_r \times C_r \times 0.4)}{(C_v \times 0.6) + (C_r \times 0.4)}$$

This ensures that if the voice signal is muddy but the eye scan is crystal clear, the system automatically prioritizes the eye scan for that specific patient.

---

## 5. UI Features & UX Design
- **Live Recording**: Fully integrated `mic_recorder` on both vocal and unified pages.
- **Synthetic Data Generation**: Simulates healthy vs. PD Parkinsonian audio (frequency jitter) for demonstration.
- **Premium Design**: Custom CSS with HSL color-shifting cards (Green for stable, Red for high risk).
- **Cross-Platform Compatibility**: Path handling for macOS (ffmpeg/Homebrew) and SSL certificate fixes for secure data handling.
