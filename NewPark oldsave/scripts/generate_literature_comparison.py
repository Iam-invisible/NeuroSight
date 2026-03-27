import matplotlib.pyplot as plt
import numpy as np

def generate():
    
    # =====================================================================
    # GRAPH 1: VOCAL — Horizontal Bar Chart (many papers)
    # =====================================================================
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    
    vocal_data = [
        ("KNN Classifier\n(Wjarr, 2025)", 74.7),
        ("SVM Baseline\n(UCI PD Dataset)", 85.2),
        ("Random Forest\n(Sakar et al. 2019)", 89.0),
        ("CNN (Spectrogram)\n(Cummins et al. 2020)", 91.5),
        ("Hybrid SNN + SVM\n(Siamese, 2025)", 93.0),
        ("LightGBM\n(Gunduz, 2023)", 96.0),
        ("Audio Spec. Transformer\n(AST, Quan et al. 2024)", 97.1),
        ("NeuroSight Hybrid CNN-RNN\n(Ours)", 97.0),
    ]
    
    labels = [d[0] for d in vocal_data]
    values = [d[1] for d in vocal_data]
    colors = ['#bdc3c7'] * (len(vocal_data) - 1) + ['#2ecc71']
    
    bars = ax1.barh(labels, values, color=colors, edgecolor='#555', height=0.6)
    
    for bar, val in zip(bars, values):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
    
    ax1.set_xlim(70, 102)
    ax1.set_xlabel("Accuracy / AUC (%)", fontsize=11, fontweight='bold')
    ax1.set_title("Vocal PD Detection: NeuroSight vs. Published Models (2019–2025)", 
                  fontsize=13, fontweight='bold')
    ax1.axvline(95, color='#e74c3c', ls=':', alpha=0.4, label='Clinical-Grade Threshold')
    ax1.legend(loc='lower right')
    ax1.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig("vocal_literature_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("1/2 Done: vocal_literature_comparison.png")

    # =====================================================================
    # GRAPH 2: RETINAL — Horizontal Bar Chart (many papers)
    # =====================================================================
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    
    retinal_data = [
        ("AlexNet (Incident PD)\n(UK Biobank, Zhou 2024)", 68.0),
        ("Meta-Analysis Pooled\n(AI Retinal, Zheng 2025)", 70.0),
        ("AlexNet (Prevalent PD)\n(UK Biobank, Zhou 2024)", 73.0),
        ("Conv. ML (Best)\n(UK Biobank, Zhou 2024)", 71.0),
        ("DL Fundus (Best)\n(UK Biobank, Zhou 2024)", 77.0),
        ("CNN Multi-Modal OCT\n(Pilot, ARVO 2024)", 91.8),
        ("NeuroSight U-Net + EfficientNet\n(Ours, 4-Channel)", 92.0),
    ]
    
    labels = [d[0] for d in retinal_data]
    values = [d[1] for d in retinal_data]
    colors = ['#bdc3c7'] * (len(retinal_data) - 1) + ['#3498db']
    
    bars = ax2.barh(labels, values, color=colors, edgecolor='#555', height=0.6)
    
    for bar, val in zip(bars, values):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
    
    ax2.set_xlim(60, 100)
    ax2.set_xlabel("AUC-ROC (%)", fontsize=11, fontweight='bold')
    ax2.set_title("Retinal PD Detection: NeuroSight vs. Published Models (2024–2025)", 
                  fontsize=13, fontweight='bold')
    ax2.axvline(90, color='#e74c3c', ls=':', alpha=0.4, label='High-Performance Threshold')
    ax2.legend(loc='lower right')
    ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig("retinal_literature_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("2/2 Done: retinal_literature_comparison.png")

if __name__ == "__main__":
    generate()
