import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import numpy as np
import cv2
from PIL import Image

BASE = "/Users/shail/NewPark"

def load_thumb(path, size=90):
    try:
        img = np.array(Image.open(path).convert('RGB'))
        h, w = img.shape[:2]
        scale = size / max(h, w)
        return cv2.resize(img, (int(w*scale), int(h*scale)))
    except:
        return np.zeros((size, size, 3), dtype=np.uint8)

def img(ax, path, x, y, z=0.35):
    im = OffsetImage(load_thumb(path, 100), zoom=z)
    ab = AnnotationBbox(im, (x, y), frameon=True,
                        bboxprops=dict(edgecolor='#aaa', lw=1, boxstyle='round,pad=0.08'), zorder=5)
    ax.add_artist(ab)

def bx(ax, x, y, w, h, text, color, fs=7.5, bold=False):
    b = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.08",
                        facecolor=color, edgecolor='#444', lw=0.8, alpha=0.9, zorder=2)
    ax.add_patch(b)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', zorder=3, linespacing=1.15)

def ar(ax, x1, y1, x2, y2, c='#666', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw), zorder=1)

def tag(ax, x, y, text, color):
    ax.text(x, y, text, ha='center', va='center', fontsize=9, fontweight='bold',
            color='white', bbox=dict(boxstyle='round,pad=0.3', facecolor=color, edgecolor='none', alpha=0.85), zorder=4)

def generate():
    fig, ax = plt.subplots(figsize=(28, 12))
    ax.set_xlim(0, 28)
    ax.set_ylim(0, 12)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # Title
    ax.text(14, 11.5, "NeuroSight — End-to-End Multi-Modal Pipeline", ha='center', fontsize=18, fontweight='bold', color='#1a2a6c')

    # ========== COL 1: HARDWARE ==========
    tag(ax, 2.5, 10.5, " HARDWARE ", '#8e44ad')
    
    bx(ax, 2.5, 9.2, 2.2, 0.45, "Raspberry Pi 4B", '#d2b4de', bold=True)
    ar(ax, 2.5, 8.95, 2.5, 8.45)
    bx(ax, 2.5, 8.15, 2.2, 0.45, "NoIR Camera + 20D Lens", '#d2b4de', bold=True)
    ar(ax, 2.5, 7.9, 2.5, 7.4)
    bx(ax, 2.5, 7.1, 2.2, 0.45, "MEMS Microphone", '#d2b4de', bold=True)
    ar(ax, 2.5, 6.85, 2.5, 6.35)
    bx(ax, 2.5, 6.05, 2.2, 0.45, "Sync Dual-Trigger", '#c39bd3', bold=True)
    
    # Split outputs
    ar(ax, 2.5, 5.8, 2.5, 5.0, '#3498db', 1.5)
    bx(ax, 2.5, 4.6, 1.8, 0.4, "Fundus Image", '#aed6f1', fs=7, bold=True)
    bx(ax, 2.5, 3.5, 1.8, 0.4, "Voice (.wav)", '#abebc6', fs=7, bold=True)
    
    # Fundus thumbnail
    img(ax, f"{BASE}/02_test.png", 2.5, 2.3, 0.28)

    # ========== COL 2: RETINAL PREPROCESS ==========
    ar(ax, 3.4, 4.6, 4.6, 4.6, '#2980b9', 1.5)
    tag(ax, 6.5, 10.5, " RETINAL PROCESSING ", '#2980b9')
    
    bx(ax, 5.5, 4.6, 1.6, 0.4, "Green Ch.\nExtraction", '#aed6f1', fs=6.5)
    ar(ax, 6.3, 4.6, 7.2, 4.6, '#2980b9')
    bx(ax, 8, 4.6, 1.5, 0.4, "CLAHE +\nBlack-Hat", '#aed6f1', fs=6.5)
    ar(ax, 8.75, 4.6, 9.6, 4.6, '#2980b9')
    bx(ax, 10.5, 4.6, 1.5, 0.4, "U-Net\nSegmentation", '#85c1e9', fs=6.5, bold=True)
    ar(ax, 10.5, 4.35, 10.5, 3.7, '#2980b9')
    bx(ax, 10.5, 3.4, 1.6, 0.4, "Vessel Map\n(512x512)", '#5dade2', fs=6.5, bold=True)
    
    # ========== COL 3: VOCAL PREPROCESS ==========
    ar(ax, 3.4, 3.5, 4.6, 3.5, '#27ae60', 1.5)
    tag(ax, 6.5, 1.5, " VOCAL PROCESSING ", '#27ae60')
    
    bx(ax, 5.5, 3.5, 1.6, 0.4, "Mel-Spec\n(128 Bands)", '#abebc6', fs=6.5)
    ar(ax, 6.3, 3.5, 7.2, 3.5, '#27ae60')
    bx(ax, 8, 3.5, 1.5, 0.4, "MFCC\n(20 Coeff)", '#abebc6', fs=6.5)
    ar(ax, 8.75, 3.5, 9.6, 3.5, '#27ae60')
    bx(ax, 10.5, 3.5, 1.5, 0.4, "Parselmouth\nJitter/Shimmer", '#82e0aa', fs=6, bold=True)
    ar(ax, 10.5, 3.25, 10.5, 2.6, '#27ae60')
    bx(ax, 10.5, 2.3, 1.6, 0.4, "HNR + Biomarker\nVector", '#58d68d', fs=6.5, bold=True)

    # ========== COL 4: MODELS ==========
    tag(ax, 14, 10.5, " MODEL INFERENCE ", '#e67e22')
    
    # Retinal model
    ar(ax, 11.3, 3.4, 12.5, 4.6, '#e67e22', 1.5)
    ar(ax, 11.3, 4.6, 12.2, 4.6, '#e67e22', 1.5)
    bx(ax, 13.5, 4.6, 2.2, 0.5, "EfficientNet-B0\n(4-Ch: RGB+Vessels)", '#f0b27a', bold=True)
    ar(ax, 14.6, 4.6, 15.4, 4.6, '#e67e22')
    bx(ax, 16.3, 4.6, 1.5, 0.4, "Fractal Df\n+ Density", '#f5cba7', fs=6.5)
    
    # Vocal model
    ar(ax, 11.3, 2.3, 12.2, 2.3, '#16a085', 1.5)
    ar(ax, 11.3, 3.5, 12.2, 2.8, '#16a085', 1.5)
    bx(ax, 13.5, 2.8, 2.2, 0.5, "MobileNetV3 + BiLSTM\n(Hybrid CNN-RNN)", '#76d7c4', bold=True)
    ar(ax, 14.6, 2.8, 15.4, 2.8, '#16a085')
    bx(ax, 16.3, 2.8, 1.5, 0.4, "Fusion Layer\n+ MLP", '#48c9b0', fs=6.5, bold=True)
    
    # Grad-CAMs
    ar(ax, 16.3, 4.3, 16.3, 3.15, '#e67e22', 0.8)
    bx(ax, 16.3, 3.7, 1.4, 0.35, "Grad-CAM", '#eb984e', fs=6.5, bold=True)
    
    # Scores out
    ar(ax, 17.05, 4.6, 18.2, 4.2, '#e67e22', 1.5)
    ar(ax, 17.05, 2.8, 18.2, 3.2, '#16a085', 1.5)
    bx(ax, 19, 4.2, 1.5, 0.35, "Retinal\nScore %", '#e67e22', fs=7, bold=True)
    bx(ax, 19, 3.2, 1.5, 0.35, "Vocal\nScore %", '#16a085', fs=7, bold=True)

    # ========== COL 5: FUSION ==========
    tag(ax, 21, 10.5, " FUSION ", '#c0392b')
    
    ar(ax, 19.75, 4.2, 20.5, 3.9, '#c0392b', 1.5)
    ar(ax, 19.75, 3.2, 20.5, 3.5, '#c0392b', 1.5)
    
    bx(ax, 21.5, 3.7, 2.0, 0.7, "Certainty-Weighted\n60/40 Fusion", '#e74c3c', fs=7.5, bold=True)

    # ========== COL 6: OUTPUT ==========
    tag(ax, 25.5, 10.5, " OUTPUT ", '#1a5276')
    
    ar(ax, 22.5, 3.7, 23.8, 3.7, '#1a5276', 1.8)
    
    bx(ax, 25.5, 4.8, 2.8, 0.45, "LOW RISK (>= 80%)", '#abebc6', bold=True)
    bx(ax, 25.5, 3.7, 2.8, 0.55, "Health Index\nScore (%)", '#1a5276', fs=9, bold=True)
    bx(ax, 25.5, 2.6, 2.8, 0.45, "HIGH RISK (< 60%)", '#f5b7b1', bold=True)
    
    ar(ax, 25.5, 4.15, 25.5, 4.55, '#1a5276')
    ar(ax, 25.5, 3.4, 25.5, 2.85, '#1a5276')
    
    # Embedded images along the bottom
    img(ax, f"{BASE}/retinal_analysis_panels.png", 8, 9.2, 0.2)
    img(ax, f"{BASE}/vocal_analysis_panels.png", 14, 9.2, 0.2)
    img(ax, f"{BASE}/roc_curves.png", 20, 9.2, 0.2)
    img(ax, f"{BASE}/confusion_matrices.png", 25.5, 9.2, 0.2)
    
    # Labels under images
    ax.text(8, 8.1, "Vessel Segmentation", ha='center', fontsize=7, color='#555')
    ax.text(14, 8.1, "Vocal Spectrogram", ha='center', fontsize=7, color='#555')
    ax.text(20, 8.1, "ROC Performance", ha='center', fontsize=7, color='#555')
    ax.text(25.5, 8.1, "Confusion Matrices", ha='center', fontsize=7, color='#555')

    plt.tight_layout()
    plt.savefig(f"{BASE}/methodology/assets/NeuroSight_Full_Flowchart.png", dpi=200, bbox_inches='tight')
    plt.close()
    print("Done!")

if __name__ == "__main__":
    generate()
