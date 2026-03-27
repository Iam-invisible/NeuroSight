import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

def bx(ax, x, y, w, h, text, color, fs=8, bold=False):
    b = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.08",
                        facecolor=color, edgecolor='#444', lw=0.9, alpha=0.92, zorder=2)
    ax.add_patch(b)
    ax.text(x, y, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', zorder=3, linespacing=1.15)

def ar(ax, x1, y1, x2, y2, c='#555', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=c, lw=lw), zorder=1)

def retinal():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis('off')
    fig.patch.set_facecolor('white')

    ax.text(7, 5.6, "Retinal Analysis Pipeline", ha='center', fontsize=15, fontweight='bold', color='#1a2a6c')

    # Row 1: Preprocessing
    bx(ax, 1.5, 4.2, 2.0, 0.5, "Fundus Image\n(RGB)", '#dce6f1', bold=True)
    ar(ax, 2.5, 4.2, 3.5, 4.2, '#2980b9')
    bx(ax, 4.5, 4.2, 2.0, 0.5, "Green Channel\n+ CLAHE", '#aed6f1')
    ar(ax, 5.5, 4.2, 6.5, 4.2, '#2980b9')
    bx(ax, 7.5, 4.2, 2.0, 0.5, "Black-Hat\nMorphology", '#aed6f1')
    ar(ax, 8.5, 4.2, 9.5, 4.2, '#2980b9')
    bx(ax, 10.5, 4.2, 2.0, 0.5, "U-Net\nSegmentation", '#85c1e9', bold=True)
    ar(ax, 11.5, 4.2, 12.0, 4.2, '#2980b9')
    bx(ax, 12.8, 4.2, 1.5, 0.5, "Vessel\nMap", '#5dade2', bold=True)

    # Row 2: Classification
    ar(ax, 1.5, 3.9, 1.5, 2.85, '#e67e22')
    ar(ax, 12.8, 3.9, 12.8, 2.85, '#e67e22')
    
    bx(ax, 1.5, 2.5, 1.5, 0.5, "RGB\n(3-Ch)", '#fdebd0')
    bx(ax, 12.8, 2.5, 1.5, 0.5, "Vessel\n(1-Ch)", '#fdebd0')
    
    ar(ax, 2.25, 2.5, 4.5, 2.5, '#e67e22')
    ar(ax, 12.05, 2.5, 9.5, 2.5, '#e67e22')
    
    bx(ax, 7, 2.5, 4.5, 0.55, "4-Channel Tensor  [R, G, B, Vessels]", '#fadbd8', bold=True)
    
    ar(ax, 7, 2.2, 7, 1.35, '#c0392b', 1.5)
    bx(ax, 7, 1.0, 2.5, 0.5, "EfficientNet-B0\nClassifier", '#f1948a', bold=True)
    
    ar(ax, 8.25, 1.0, 10.5, 1.0, '#c0392b')
    bx(ax, 11.5, 1.0, 2.0, 0.5, "Health Score %\n+ Grad-CAM", '#e74c3c', bold=True)

    # Biomarkers
    ar(ax, 12.8, 2.2, 3.5, 1.0, '#16a085')
    bx(ax, 3, 1.0, 2.2, 0.4, "Fractal Df + Density", '#a3e4d7')

    plt.tight_layout()
    plt.savefig("/Users/shail/NewPark/how_section/retinal_model_flowchart.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("1/2 Retinal done")

def vocal():
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6); ax.axis('off')
    fig.patch.set_facecolor('white')

    ax.text(7, 5.6, "Vocal Analysis Pipeline", ha='center', fontsize=15, fontweight='bold', color='#145a32')

    # Input
    bx(ax, 1.5, 3.5, 2.0, 0.5, "Voice Recording\n(.wav)", '#d5f5e3', bold=True)

    # Branch 1: CNN (top)
    ar(ax, 2.5, 3.7, 3.5, 4.5, '#2980b9', 1.3)
    bx(ax, 4.5, 4.5, 2.0, 0.5, "Mel-Spectrogram\n(224 x 224)", '#aed6f1')
    ar(ax, 5.5, 4.5, 6.5, 4.5, '#2980b9')
    bx(ax, 7.5, 4.5, 2.0, 0.5, "MobileNetV3\n(CNN)", '#85c1e9', bold=True)

    # Branch 2: RNN (middle)
    ar(ax, 2.5, 3.5, 3.5, 3.5, '#16a085', 1.3)
    bx(ax, 4.5, 3.5, 2.0, 0.5, "MFCC\n(20 Coefficients)", '#d1f2eb')
    ar(ax, 5.5, 3.5, 6.5, 3.5, '#16a085')
    bx(ax, 7.5, 3.5, 2.0, 0.5, "Bi-LSTM\n(2-Layer RNN)", '#76d7c4', bold=True)

    # Branch 3: Clinical (bottom)
    ar(ax, 2.5, 3.3, 3.5, 2.5, '#e67e22', 1.3)
    bx(ax, 4.5, 2.5, 2.0, 0.5, "Parselmouth\n(Praat Engine)", '#fdebd0')
    ar(ax, 5.5, 2.5, 6.5, 2.5, '#e67e22')
    bx(ax, 7.5, 2.5, 2.0, 0.5, "Jitter / Shimmer\n/ HNR", '#f9e79f', bold=True)

    # Fusion
    ar(ax, 8.5, 4.5, 9.5, 3.7, '#2980b9')
    ar(ax, 8.5, 3.5, 9.5, 3.5, '#16a085')
    bx(ax, 10.2, 3.5, 1.5, 0.55, "Fusion\nLayer", '#58d68d', bold=True)

    # Classifier
    ar(ax, 10.95, 3.5, 11.5, 3.5, '#1e8449')
    ar(ax, 8.5, 2.5, 12.2, 3.2, '#e67e22', 0.8)
    bx(ax, 12.2, 3.5, 1.5, 0.55, "MLP\nClassifier", '#2ecc71', bold=True)

    # Output
    ar(ax, 12.2, 3.2, 12.2, 2.35, '#1e8449', 1.3)
    bx(ax, 12.2, 2.0, 1.8, 0.5, "Vocal Score %\n+ Grad-CAM", '#1e8449', bold=True)

    plt.tight_layout()
    plt.savefig("/Users/shail/NewPark/how_section/vocal_model_flowchart.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("2/2 Vocal done")

if __name__ == "__main__":
    retinal()
    vocal()
