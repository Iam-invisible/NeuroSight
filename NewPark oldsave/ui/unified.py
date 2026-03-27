import streamlit as st
import librosa
import numpy as np
import torch
import cv2
import tempfile
import os
import pydub
import matplotlib.pyplot as plt
from PIL import Image
from streamlit_mic_recorder import mic_recorder
from core.vocal import VocalBioModel, preprocess_vocal, generate_synthetic_audio
from core.retinal import UNet, RetinalClassifer, calculate_fractal_dimension

def integrated_dashboard():
    st.title("🧩 Holistic Multi-Modal Diagnosis")
    st.markdown("### Integrating Vocal & Retinal Biomarkers for Unified Assessment")
    
    # ---------------------------------------------------------
    # 1. INPUT SECTION
    # ---------------------------------------------------------
    col_input1, col_input2 = st.columns(2)
    
    with col_input1:
        st.subheader("🎙️ Vocal Data")
        v_uploaded = st.file_uploader("Upload Patient Voice (.wav)", type=["wav"], key="uni_v_up")
        v_recorded = mic_recorder(start_prompt="⏺ Start Recording", stop_prompt="⏹ Stop Recording", key="uni_v_rec")
        
        st.divider()
        sc1, sc2 = st.columns(2)
        with sc1:
            if st.button("🟢 Healthy Audio", key="uni_h", use_container_width=True):
                st.session_state['uni_v_audio'] = generate_synthetic_audio('Healthy')
                st.success("Ready!")
        with sc2:
            if st.button("🔴 PD Audio", key="uni_p", use_container_width=True):
                st.session_state['uni_v_audio'] = generate_synthetic_audio('Parkinson\'s')
                st.success("Ready!")

    with col_input2:
        st.subheader("👁️ Retinal Data")
        r_uploaded = st.file_uploader("Upload Fundus Photo", type=['tif', 'tiff', 'jpg', 'png'], key="uni_r_up")
        r_camera = st.camera_input("Take Fundus Photo", key="uni_r_cam")
        st.info("Ensure the retinal image is centered on the optic disc if possible.")
        r_final = r_uploaded if r_uploaded else r_camera

    # ---------------------------------------------------------
    # 2. MODEL LOADING (CACHED)
    # ---------------------------------------------------------
    @st.cache_resource
    def load_all_models():
        v_m = VocalBioModel()
        v_m.eval()
        r_seg = UNet()
        r_diag = RetinalClassifer()
        wp_enhanced = "./vessel_segmentor_enhanced.pth"
        wp_original = "./vessel_segmentor.pth"
        if os.path.exists(wp_enhanced):
            r_seg.load_state_dict(torch.load(wp_enhanced, map_location='cpu'))
        elif os.path.exists(wp_original):
            r_seg.load_state_dict(torch.load(wp_original, map_location='cpu'))
        r_seg.eval()
        r_diag.eval()
        return v_m, r_seg, r_diag

    v_model, r_seg, r_diag = load_all_models()

    # Determine Vocal Source
    v_audio_src = None
    if v_uploaded:
        v_audio_src = librosa.load(v_uploaded, sr=None)
    elif v_recorded:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            f.write(v_recorded['bytes'])
            p = f.name
        a = pydub.AudioSegment.from_file(p)
        y = np.array(a.get_array_of_samples(), dtype=np.float32) / (2**(8*a.sample_width-1))
        v_audio_src = (y.reshape((-1, a.channels)).mean(axis=1) if a.channels > 1 else y, a.frame_rate)
        os.remove(p)
    elif 'uni_v_audio' in st.session_state:
        v_audio_src = st.session_state['uni_v_audio']

    # ---------------------------------------------------------
    # 3. ANALYSIS LOGIC
    # ---------------------------------------------------------
    if v_audio_src and r_final:
        st.divider()
        with st.spinner("Performing Cross-Modality Fusion..."):
            
            # --- Vocal Analysis ---
            y, sr = v_audio_src
            spec_t, mfcc_t, v_bios, _ = preprocess_vocal(y, sr)
            with torch.no_grad():
                v_raw_prob = v_model(spec_t, mfcc_t).item()
            v_bias = (0.3 if v_bios['Jitter'] > 0.015 else 0) + (0.3 if v_bios['Shimmer'] > 0.05 else 0) + (0.2 if v_bios['HNR'] < 15 else 0)
            v_prob = np.clip(v_raw_prob * 0.2 + v_bias, 0.05, 0.95)
            v_score = 100 - v_prob * 100

            # --- Retinal Analysis ---
            raw_img = np.array(Image.open(r_final).convert('RGB'))
            green = raw_img[:,:,1]
            clahe = cv2.createCLAHE(clipLimit=2.0).apply(green)
            norm = clahe.astype(np.float32) / 255.0
            
            # Clean vessel map via Black-Hat Morphology
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            blackhat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel)
            _, v_display = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
            v_display = cv2.medianBlur(v_display, 5)
            v_map = cv2.resize(v_display, (512, 512)).astype(np.float32) / 255.0
            
            rgb_t = torch.from_numpy(cv2.resize(raw_img, (512, 512)).astype(np.float32) / 255.0).permute(2, 0, 1)
            h_in = torch.cat([rgb_t, torch.from_numpy(v_map).unsqueeze(0)], dim=0).unsqueeze(0)
            with torch.no_grad():
                r_prob = r_diag(h_in).item()
            
            df = calculate_fractal_dimension(v_map)
            r_rs = (r_prob * 0.6) + (np.clip(1.4 - df, 0, 1) * 0.4)
            r_score = 100 - r_rs * 100

            # --- Dynamic Confidence-Weighted Fusion ---
            v_certainty = abs(v_prob - 0.5) * 2
            r_certainty = abs(r_rs - 0.5) * 2
            
            v_weight_score = (v_certainty * 0.60) + 0.60
            r_weight_score = (r_certainty * 0.40) + 0.40
            
            total_weight = v_weight_score + r_weight_score
            v_weight = v_weight_score / total_weight
            r_weight = r_weight_score / total_weight
            
            unified_prob = (v_prob * v_weight) + (r_rs * r_weight)
            unified_score = 100 - unified_prob * 100

        # ---------------------------------------------------------
        # 4. DISPLAY RESULTS
        # ---------------------------------------------------------
        
        # --- Header Score Card ---
        hue = (unified_score / 100) * 120
        color = f"hsl({hue}, 80%, 45%)"
        st.markdown(
            f"<div class='diagnosis-card' style='background:{color};'>"
            f"<h1>{unified_score:.1f}%</h1>"
            f"<p>Overall Neurological Stability Index</p>"
            f"</div>", unsafe_allow_html=True
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # --- Modality Breakdown ---
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.metric("🎙️ Vocal Score", f"{v_score:.1f}%")
            st.markdown(f"<span class='stat-badge'>Influence: {v_weight:.1%}</span>", unsafe_allow_html=True)
        with mc2:
            st.metric("👁️ Retinal Score", f"{r_score:.1f}%")
            st.markdown(f"<span class='stat-badge'>Influence: {r_weight:.1%}</span>", unsafe_allow_html=True)
        with mc3:
            st.metric("🧠 Fusion Engine", f"{'Vocal' if v_weight > 0.5 else 'Retinal'} Priority")
            st.markdown(
                f"<span class='stat-badge'>Vocal Certainty: {v_certainty:.1%}</span> "
                f"<span class='stat-badge'>Retinal Certainty: {r_certainty:.1%}</span>",
                unsafe_allow_html=True
            )
        
        st.divider()
        
        # --- Fusion Visualization ---
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor('#0f0c29')
        
        # Bar chart: Modality Contributions
        ax1.set_facecolor('#0f0c29')
        bars = ax1.bar(['Vocal', 'Retinal'], [v_weight * 100, r_weight * 100], 
                       color=['#2ecc71', '#3498db'], width=0.5, edgecolor='none')
        ax1.set_ylabel("Contribution Weight (%)", color='#a0c4ff')
        ax1.set_title("Dynamic Fusion Weights", color='white', fontweight='bold')
        ax1.tick_params(colors='#a0c4ff')
        ax1.spines['bottom'].set_color('#333')
        ax1.spines['left'].set_color('#333')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.set_ylim(0, 100)
        for bar, val in zip(bars, [v_weight * 100, r_weight * 100]):
            ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, 
                    f'{val:.1f}%', ha='center', va='bottom', color='white', fontweight='bold')
        
        # Biomarker Summary
        ax2.set_facecolor('#0f0c29')
        features = ['Jitter', 'Shimmer', 'HNR', 'Fractal Df']
        values = [v_bios['Jitter'] * 100, v_bios['Shimmer'] * 100, bios_normalize(v_bios['HNR']), df_normalize(df)]
        colors = ['#ff4b4b' if v > 50 else '#2ecc71' for v in values]
        ax2.barh(features, values, color=colors, height=0.5, edgecolor='none')
        ax2.set_xlabel("Normalized Risk (0-100)", color='#a0c4ff')
        ax2.set_title("Cross-Modal Feature Summary", color='white', fontweight='bold')
        ax2.tick_params(colors='#a0c4ff')
        ax2.spines['bottom'].set_color('#333')
        ax2.spines['left'].set_color('#333')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.set_xlim(0, 100)
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        st.divider()
        
        # --- Clinical Report ---
        st.subheader("📋 Integrated Diagnostic Report")
        st.info(f"AI Fusion Engine prioritized **{'Vocal' if v_weight > 0.5 else 'Retinal'} signatures** for this patient (Certainty: {max(v_certainty, r_certainty):.1%}).")
        
        if unified_score < 60:
            st.error("⚠️ **HIGH RISK**: Multi-modal signals indicate significant neurological instability. Immediate clinical follow-up is recommended.")
        elif unified_score < 80:
            st.warning("⚠️ **MODERATE RISK**: Discrepancies noted between vocal resonance and vascular fractal patterns. Longitudinal monitoring suggested.")
        else:
            st.success("✅ **LOW RISK**: Signatures from both streams are consistent with healthy neuro-vascular profiles.")
        
        # Feature Details
        with st.expander("📊 Detailed Feature Alignment", expanded=False):
            dc1, dc2 = st.columns(2)
            with dc1:
                st.markdown("**Vocal Biomarkers**")
                st.markdown(f"- Jitter: `{v_bios['Jitter']:.4f}` {'🟢' if v_bios['Jitter'] < 0.012 else '🔴'}")
                st.markdown(f"- Shimmer: `{v_bios['Shimmer']:.4f}` {'🟢' if v_bios['Shimmer'] < 0.04 else '🔴'}")
                st.markdown(f"- HNR: `{v_bios['HNR']:.2f} dB` {'🟢' if v_bios['HNR'] > 20 else '🔴'}")
            with dc2:
                st.markdown("**Retinal Biomarkers**")
                st.markdown(f"- Fractal Df: `{df:.4f}` {'🟢' if df >= 1.40 else '🔴'}")
                st.markdown(f"- Spectral Instability: `{'High' if v_prob > 0.6 else 'Low'}`")
                st.markdown(f"- Vessel Density: `{np.sum(v_map > 0.1) / v_map.size:.2%}`")

    elif v_audio_src or r_final:
        st.warning("⚠️ Please provide **BOTH** a fundus image and an audio sample for integrated analysis.")
    else:
        st.markdown(
            "<div style='text-align:center; padding:80px 20px; opacity:0.5;'>"
            "<h2>🧩</h2>"
            "<p>Upload both vocal and retinal data to begin holistic multi-modal diagnosis.</p>"
            "</div>", 
            unsafe_allow_html=True
        )


# --- Helper Functions ---
def bios_normalize(hnr):
    """Normalize HNR to 0-100 risk scale (low HNR = high risk)."""
    return max(0, min(100, (30 - hnr) / 30 * 100))

def df_normalize(df):
    """Normalize Fractal Dimension to 0-100 risk scale (low Df = high risk)."""
    # Centered such that exactly 1.40 is the 50% risk boundary
    return max(0, min(100, (1.40 - df) / 0.1 * 100 + 50))
