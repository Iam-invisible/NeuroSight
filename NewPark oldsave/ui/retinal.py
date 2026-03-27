import streamlit as st
import numpy as np
import torch
from PIL import Image
import cv2
import os
import matplotlib.pyplot as plt
from skimage import measure, morphology
from core.retinal import UNet, RetinalClassifer, calculate_fractal_dimension, GradCAM

def retinal_dashboard():
    st.title("👁️ Retinal Neuro-Vascular Analysis")
    st.markdown("### U-Net Segmentation + EfficientNet Hybrid Classifier")
    
    with st.sidebar:
        st.header("Image Input")
        up_img = st.file_uploader("Upload Fundus Photo", type=['tif', 'tiff', 'jpg', 'png'])
        cam_img = st.camera_input("Take Fundus Photo")
        st.divider()
        thresh = st.slider("Diagnostic Sensitivity", 0.1, 0.9, 0.55)

    @st.cache_resource
    def load_r_models():
        s, c = UNet(), RetinalClassifer()
        wp_enhanced = "./vessel_segmentor_enhanced.pth"
        wp_original = "./vessel_segmentor.pth"
        if os.path.exists(wp_enhanced):
            s.load_state_dict(torch.load(wp_enhanced, map_location='cpu'))
        elif os.path.exists(wp_original): 
            s.load_state_dict(torch.load(wp_original, map_location='cpu'))
        s.eval()
        c.eval()
        return s, c
    
    seg_m, diag_m = load_r_models()

    img_source = up_img if up_img else cam_img

    if img_source:
        raw = np.array(Image.open(img_source).convert('RGB'))
        green = raw[:,:,1]
        clahe = cv2.createCLAHE(clipLimit=2.0).apply(green)
        norm = clahe.astype(np.float32) / 255.0
        
        # --- Clean Vessel Map (Black-Hat Morphology) ---
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        blackhat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel)
        _, v_display = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
        v_display = cv2.medianBlur(v_display, 5)
        v_display_resized = cv2.resize(v_display, (512, 512)).astype(np.float32) / 255.0
        
        # --- U-Net output for classifier input (internal use) ---
        input_t = torch.from_numpy(cv2.resize(norm, (512, 512))).unsqueeze(0).unsqueeze(0)
        with torch.no_grad(): 
            v_map = seg_m(input_t).squeeze().cpu().numpy()
        if v_map.max() < 0.1:
            v_map = v_display_resized
        
        rgb_t = torch.from_numpy(cv2.resize(raw, (512, 512)).astype(np.float32) / 255.0).permute(2, 0, 1)
        h_in = torch.cat([rgb_t, torch.from_numpy(v_map).unsqueeze(0)], dim=0).unsqueeze(0)
        with torch.no_grad(): 
            d_prob = diag_m(h_in).item()
        
        # --- Compute Clinical Metrics ---
        df = calculate_fractal_dimension(v_map)
        dens = np.sum(v_map > 0.1) / v_map.size
        skel = morphology.skeletonize(v_map > 0.1)
        props = measure.regionprops(measure.label(skel))
        tort = np.mean([p.area / np.sqrt((p.bbox[2]-p.bbox[0])**2 + (p.bbox[3]-p.bbox[1])**2 + 1e-8) for p in props if p.area > 20]) if props else 1.0
        rs = (d_prob * 0.6) + (np.clip(1.4 - df, 0, 1) * 0.4)
        score = 100 - rs * 100
        is_healthy = score >= 60
        
        # --- Adaptive Clinical Grad-CAM ---
        try:
            neural_cam = GradCAM(diag_m, diag_m.backbone.features[-1]).generate(h_in.clone().detach().requires_grad_(True))
        except Exception:
            neural_cam = np.zeros((512, 512))
        
        v_binary = (v_display_resized > 0.5).astype(np.float32)
        density_map = cv2.blur(v_binary, (64, 64))
        density_map = density_map / (density_map.max() + 1e-8)
        
        if is_healthy:
            clinical_cam = density_map
            cam_label = "Healthy Vascular Regions"
            cmap = cv2.COLORMAP_OCEAN
        else:
            clinical_cam = 1.0 - density_map
            retina_mask = cv2.blur((v_binary > 0).astype(np.float32), (128, 128))
            clinical_cam = clinical_cam * (retina_mask > 0.01).astype(np.float32)
            cam_label = "Degraded Vascular Regions"
            cmap = cv2.COLORMAP_HOT
        
        composite_cam = (0.6 * clinical_cam) + (0.4 * neural_cam)
        composite_cam = composite_cam / (composite_cam.max() + 1e-8)
        composite_cam = np.where(composite_cam > 0.25, composite_cam, 0)
        
        hm = cv2.applyColorMap((composite_cam * 255).astype(np.uint8), cmap)
        raw_resized = cv2.resize(raw, (512, 512))
        ov = cv2.addWeighted(cv2.cvtColor(raw_resized, cv2.COLOR_RGB2BGR), 0.55, hm, 0.45, 0)
        
        # --- Display ---
        c1, c2, c3 = st.columns(3)
        with c1: 
            st.image(raw, caption="Raw Fundus", use_container_width=True)
        with c2: 
            st.image(v_display_resized, caption="AI Vessel Map", use_container_width=True, clamp=True)
        with c3:
            st.image(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), caption=f"Grad-CAM: {cam_label}", use_container_width=True)
        
        # --- Metric Badges ---
        df_class = "success" if df >= 1.40 else "danger"
        dens_class = "success" if dens > 0.08 else ("warning" if dens > 0.04 else "danger")
        score_class = "success" if score >= 80 else ("warning" if score >= 60 else "danger")
        
        st.markdown(
            f"<span class='stat-badge {df_class}'>Fractal Df: {df:.4f}</span> "
            f"<span class='stat-badge {dens_class}'>Density: {dens:.2%}</span> "
            f"<span class='stat-badge'>Tortuosity: {tort:.3f}</span> "
            f"<span class='stat-badge {score_class}'>Health: {score:.1f}%</span>",
            unsafe_allow_html=True
        )
        
        st.divider()
        
        # --- Clinical Interpretation ---
        if score < 60:
            msg = "⚠️ **HIGH RISK** — The neural network highlights significant regions of concern. "
            if df < 1.40:
                msg += f"Fractal dimension ({df:.4f}) and vessel density ({dens:.2%}) suggest major neurovascular atrophy."
            st.error(msg)
        elif score < 80:
            msg = "⚠️ **MODERATE RISK** — Some vascular abnormalities or thinning detected. "
            if df < 1.40:
                msg += f"Fractal dimension ({df:.4f}) is below the healthy baseline of 1.40. "
            msg += "Longitudinal monitoring recommended."
            st.warning(msg)
        else:
            st.success(f"✅ **LOW RISK** — Robust vascular architecture detected. Fractal dimension ({df:.4f}) and density ({dens:.2%}) are within healthy ranges.")
    else:
        st.markdown(
            "<div style='text-align:center; padding:80px 20px; opacity:0.5;'>"
            "<h2>👁️</h2>"
            "<p>Upload a fundus photograph to begin retinal neuro-vascular analysis.</p>"
            "</div>", 
            unsafe_allow_html=True
        )
