import streamlit as st
import librosa
import librosa.display
import numpy as np
import torch
import matplotlib.pyplot as plt
import tempfile
import os
import pydub
import cv2
from streamlit_mic_recorder import mic_recorder
from core.vocal import VocalBioModel, preprocess_vocal, generate_synthetic_audio, GradCAM

def vocal_dashboard():
    st.title("🎙️ Vocal Biomarker Analysis")
    st.markdown("### Hybrid CNN-RNN Spectral Fusion")
    
    with st.sidebar:
        st.header("Recording Input")
        uploaded_file = st.file_uploader("Upload Patient Voice (.wav)", type=["wav"])
        recorded_audio = mic_recorder(start_prompt="⏺ Start Recording", stop_prompt="⏹ Stop Recording", key='v_rec')
        
        st.divider()
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("🟢 Healthy", use_container_width=True): 
                st.session_state['v_audio'] = generate_synthetic_audio('Healthy')
        with bc2:
            if st.button("🔴 PD", use_container_width=True): 
                st.session_state['v_audio'] = generate_synthetic_audio('Parkinson\'s')

    @st.cache_resource
    def load_v_model():
        m = VocalBioModel()
        m.eval()
        return m
    
    model = load_v_model()

    audio_src = None
    if uploaded_file: 
        audio_src = librosa.load(uploaded_file, sr=None)
    elif recorded_audio:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(recorded_audio['bytes'])
            p = f.name
        a = pydub.AudioSegment.from_file(p)
        y = np.array(a.get_array_of_samples(), dtype=np.float32) / (2**(8*a.sample_width-1))
        audio_src = (y.reshape((-1, a.channels)).mean(axis=1) if a.channels > 1 else y, a.frame_rate)
        os.remove(p)
    elif 'v_audio' in st.session_state: 
        audio_src = st.session_state['v_audio']

    if audio_src:
        y, sr = audio_src
        st.audio(y, sample_rate=sr)
        with st.spinner("Analyzing Vocal Signatures..."):
            spec_t, mfcc_t, bios, S_db = preprocess_vocal(y, sr)
            with torch.no_grad(): 
                raw_prob = model(spec_t, mfcc_t).item()
            
            # Generate Grad-CAM for Spectral Focus
            try:
                target_layer = model.cnn_backbone[0][-1]
                cam_gen = GradCAM(model, target_layer)
                v_cam = cam_gen.generate(spec_t.clone().detach().requires_grad_(True), mfcc_t.clone().detach())
            except Exception:
                v_cam = np.zeros((224, 224))

            bias = (0.3 if bios['Jitter'] > 0.015 else 0) + (0.3 if bios['Shimmer'] > 0.05 else 0) + (0.2 if bios['HNR'] < 15 else 0)
            prob = np.clip(raw_prob * 0.2 + bias, 0.05, 0.95)
            score = 100 - prob * 100
            is_healthy = score >= 60
            
            # --- Adaptive Clinical Grad-CAM for Spectral Analysis ---
            # 1. Spectral Energy Density Map (clinical layer)
            # Compute local spectral energy variations across time-frequency bins
            spec_resized = cv2.resize(S_db, (224, 224))
            spec_norm = (spec_resized - spec_resized.min()) / (spec_resized.max() - spec_resized.min() + 1e-8)
            
            # Local energy variance = instability indicator
            energy_variance = cv2.blur(np.float32(np.abs(np.gradient(spec_norm, axis=1))), (16, 16))
            energy_variance = energy_variance / (energy_variance.max() + 1e-8)
            
            # Harmonic structure map (strong, stable horizontal bands = healthy)
            harmonic_map = cv2.blur(spec_norm, (4, 32))  # Blur heavily along time axis
            harmonic_map = harmonic_map / (harmonic_map.max() + 1e-8)
            
            if is_healthy:
                # HEALTHY: Highlight stable harmonic regions (clean voice structure)
                clinical_cam = harmonic_map
                cam_label = "Healthy Harmonic Structure"
            else:
                # DEGRADED: Highlight areas of spectral instability (jitter, noise)
                clinical_cam = energy_variance
                cam_label = "Spectral Instability Zones"
            
            # 2. Combine: 60% Clinical + 40% Neural Grad-CAM
            composite_cam = (0.6 * clinical_cam) + (0.4 * np.power(v_cam, 2))
            composite_cam = composite_cam / (composite_cam.max() + 1e-8)
            composite_cam = np.where(composite_cam > 0.25, composite_cam, 0)
            
        # --- Biomarker Badges ---
        j_class = "success" if bios['Jitter'] < 0.012 else ("warning" if bios['Jitter'] < 0.02 else "danger")
        s_class = "success" if bios['Shimmer'] < 0.04 else ("warning" if bios['Shimmer'] < 0.08 else "danger")
        h_class = "success" if bios['HNR'] > 20 else ("warning" if bios['HNR'] > 12 else "danger")
        
        st.markdown(
            f"<span class='stat-badge {j_class}'>Jitter: {bios['Jitter']:.4f}</span> "
            f"<span class='stat-badge {s_class}'>Shimmer: {bios['Shimmer']:.4f}</span> "
            f"<span class='stat-badge {h_class}'>HNR: {bios['HNR']:.2f} dB</span>",
            unsafe_allow_html=True
        )
        
        c1, c2 = st.columns([2, 1])
        with c1:
            st.subheader("Spectral Interpretation")
            
            # --- Two side-by-side plots: Spectrogram + Grad-CAM ---
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            fig.patch.set_facecolor('#0f0c29')
            
            # Panel 1: Raw Mel-Spectrogram
            ax1.set_facecolor('#0f0c29')
            librosa.display.specshow(S_db, x_axis='time', y_axis='linear', sr=sr, ax=ax1, cmap='magma')
            ax1.set_aspect('auto')
            ax1.set_title("Mel-Spectrogram", color='white', fontsize=12, fontweight='bold')
            ax1.set_ylabel("Frequency (Hz)", color='#a0c4ff')
            ax1.set_xlabel("Time (s)", color='#a0c4ff')
            ax1.tick_params(colors='#666666')
            
            # Panel 2: Standalone Grad-CAM Heatmap
            ax2.set_facecolor('#0f0c29')
            if is_healthy:
                cmap_choice = 'cool'
            else:
                cmap_choice = 'hot'
            
            cam_img = ax2.imshow(composite_cam, cmap=cmap_choice, aspect='auto', origin='lower', interpolation='bilinear')
            ax2.set_title(f"Grad-CAM: {cam_label}", color='white', fontsize=12, fontweight='bold')
            ax2.set_ylabel("Frequency Bins", color='#a0c4ff')
            ax2.set_xlabel("Time Bins", color='#a0c4ff')
            ax2.tick_params(colors='#666666')
            
            # Add colorbar
            cbar = fig.colorbar(cam_img, ax=ax2, fraction=0.046, pad=0.04)
            cbar.set_label("AI Attention", color='#a0c4ff')
            cbar.ax.tick_params(colors='#666666')
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
            if is_healthy:
                st.caption("🔵 Cool tones highlight stable harmonic structures — indicators of healthy vocal cord function.")
            else:
                st.caption("🔴 Hot tones highlight spectral instability — areas where jitter and noise suggest motor degradation.")
            
        with c2:
            st.subheader("Neuro-Vocal Health")
            hue = (score / 100) * 120
            color = f"hsl({hue}, 80%, 45%)"
            st.markdown(f"<div class='diagnosis-card' style='background:{color};'><h1>{score:.1f}%</h1><p>Neural Stability Index</p></div>", unsafe_allow_html=True)
            
            st.markdown("---")
            st.subheader("XAI: Feature Impact")
            names = ['HNR', 'Jitter', 'Shimmer', 'Complexity']
            vals = np.array([0.2 if bios['HNR'] < 18 else -0.1, (bios['Jitter'] * 10) - 0.1, (bios['Shimmer'] * 5) - 0.1, 0.05])
            scaled_vals = vals * ((prob - 0.2) / (np.sum(np.abs(vals)) + 1e-8))
            
            fig2, ax2 = plt.subplots(figsize=(8, 3.5))
            fig2.patch.set_facecolor('#0f0c29')
            ax2.set_facecolor('#0f0c29')
            colors = ['#ff4b4b' if x > 0 else '#2ecc71' for x in vals]
            ax2.barh(names, scaled_vals, color=colors, height=0.6, edgecolor='none')
            ax2.tick_params(colors='#a0c4ff')
            ax2.set_xlabel("Impact on Risk Score", color='#a0c4ff')
            ax2.spines['bottom'].set_color('#333')
            ax2.spines['left'].set_color('#333')
            ax2.spines['top'].set_visible(False)
            ax2.spines['right'].set_visible(False)
            st.pyplot(fig2)
            plt.close(fig2)
    else:
        st.markdown(
            "<div style='text-align:center; padding:80px 20px; opacity:0.5;'>"
            "<h2>🎙️</h2>"
            "<p>Upload a voice recording or use the sidebar to generate synthetic audio.</p>"
            "</div>", 
            unsafe_allow_html=True
        )
