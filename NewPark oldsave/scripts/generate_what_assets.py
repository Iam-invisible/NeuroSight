import matplotlib.pyplot as plt
import numpy as np

OUT = "/Users/shail/NewPark/what_section"

def generate():
    
    # =====================================================================
    # 1. THE PROBLEM: Parkinson's Diagnosis Gap
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Left: Timeline of detection
    stages = ['Preclinical\n(No Symptoms)', 'Prodromal\n(Subtle Signs)', 'Clinical\n(Motor Symptoms)', 'Advanced\n(Severe)']
    neuron_loss = [10, 40, 60, 80]
    colors = ['#2ecc71', '#f39c12', '#e74c3c', '#922b21']
    
    ax1.bar(stages, neuron_loss, color=colors, edgecolor='#555', width=0.6)
    ax1.set_ylabel("Dopaminergic Neuron Loss (%)", fontweight='bold')
    ax1.set_title("The Diagnosis Gap", fontsize=12, fontweight='bold')
    ax1.axhline(60, color='black', ls='--', alpha=0.4)
    ax1.text(2.5, 62, "Typical Diagnosis Point", fontsize=8, ha='center', color='#555')
    ax1.annotate("NeuroSight\nDetection Window", xy=(1, 40), xytext=(0.2, 55),
                arrowprops=dict(arrowstyle='->', color='#2980b9', lw=1.5), fontsize=9, 
                fontweight='bold', color='#2980b9')
    ax1.set_ylim(0, 95)
    
    # Right: Affected population
    years = ['2020', '2025', '2030', '2035', '2040']
    cases = [8.5, 10.2, 12.1, 14.5, 17.0]
    ax2.fill_between(years, cases, alpha=0.2, color='#e74c3c')
    ax2.plot(years, cases, 'o-', color='#e74c3c', lw=2.5, markersize=8)
    ax2.set_ylabel("Global PD Cases (Millions)", fontweight='bold')
    ax2.set_title("Rising Global Prevalence", fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 20)
    for y, c in zip(years, cases):
        ax2.text(y, c + 0.7, f'{c}M', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{OUT}/1_the_problem.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # =====================================================================
    # 2. THE SOLUTION: What NeuroSight Detects (Healthy vs PD side-by-side)
    # =====================================================================
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.suptitle("What NeuroSight Detects: Healthy vs Parkinson's", fontsize=14, fontweight='bold')
    np.random.seed(42)
    
    # Row 1: Healthy
    axes[0,0].set_title("Healthy Voice", fontweight='bold', color='#2ecc71')
    t = np.linspace(0, 0.05, 1000)
    healthy_wave = np.sin(2*np.pi*110*t) + 0.3*np.sin(2*np.pi*220*t)
    axes[0,0].plot(t*1000, healthy_wave, color='#2ecc71', lw=1)
    axes[0,0].set_xlabel("ms"); axes[0,0].set_ylabel("Amplitude")
    
    axes[0,1].set_title("Healthy Vessel Map", fontweight='bold', color='#2ecc71')
    # Dense branching pattern
    img_h = np.random.rand(64,64)*0.1
    for i in range(15):
        x = np.random.randint(10,54)
        y = np.random.randint(10,54)
        cv_len = np.random.randint(15,40)
        for j in range(cv_len):
            px = min(63, x + j)
            py = min(63, max(0, y + np.random.randint(-1,2)))
            img_h[py, px] = 1.0
    axes[0,1].imshow(img_h, cmap='gray'); axes[0,1].axis('off')
    
    axes[0,2].set_title("Healthy Biomarkers", fontweight='bold', color='#2ecc71')
    bios = ['Jitter', 'Shimmer', 'HNR', 'Fractal\nDf']
    h_vals = [0.008, 0.025, 25, 1.42]
    h_norm = [0.2, 0.2, 0.15, 0.85]
    axes[0,2].barh(bios, h_norm, color='#2ecc71', height=0.5)
    for i, v in enumerate(h_vals):
        axes[0,2].text(h_norm[i]+0.02, i, f'{v}', va='center', fontsize=9, fontweight='bold')
    axes[0,2].set_xlim(0, 1.1)
    
    # Row 2: PD
    axes[1,0].set_title("PD Voice", fontweight='bold', color='#e74c3c')
    pd_wave = np.sin(2*np.pi*(110 + 5*np.sin(2*np.pi*5*t))*t) * (1 + 0.1*np.sin(2*np.pi*3*t))
    pd_wave += 0.15*np.random.randn(len(t))
    axes[1,0].plot(t*1000, pd_wave, color='#e74c3c', lw=1)
    axes[1,0].set_xlabel("ms"); axes[1,0].set_ylabel("Amplitude")
    
    axes[1,1].set_title("PD Vessel Map", fontweight='bold', color='#e74c3c')
    img_p = np.random.rand(64,64)*0.05
    for i in range(6):
        x = np.random.randint(15,50)
        y = np.random.randint(15,50)
        for j in range(np.random.randint(8,20)):
            px = min(63, x + j)
            py = min(63, max(0, y + np.random.randint(-1,2)))
            img_p[py, px] = 0.7
    axes[1,1].imshow(img_p, cmap='gray'); axes[1,1].axis('off')
    
    axes[1,2].set_title("PD Biomarkers", fontweight='bold', color='#e74c3c')
    pd_vals = [0.022, 0.07, 14, 1.28]
    pd_norm = [0.75, 0.7, 0.6, 0.45]
    axes[1,2].barh(bios, pd_norm, color='#e74c3c', height=0.5)
    for i, v in enumerate(pd_vals):
        axes[1,2].text(pd_norm[i]+0.02, i, f'{v}', va='center', fontsize=9, fontweight='bold')
    axes[1,2].set_xlim(0, 1.1)
    
    plt.tight_layout()
    plt.savefig(f"{OUT}/2_what_it_detects.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # =====================================================================
    # 3. THE ADVANTAGE: Multi-Modal vs Single-Modal Accuracy
    # =====================================================================
    fig, ax = plt.subplots(figsize=(10, 5))
    
    metrics = ['Sensitivity', 'Specificity', 'AUC-ROC', 'Accuracy']
    voice_only = [93, 88, 97, 94]
    retina_only = [87, 85, 92, 89]
    fused = [99, 97, 99, 97]
    
    x = np.arange(len(metrics))
    w = 0.25
    ax.bar(x - w, voice_only, w, label='Voice Only', color='#2ecc71', edgecolor='white')
    ax.bar(x, retina_only, w, label='Retina Only', color='#3498db', edgecolor='white')
    ax.bar(x + w, fused, w, label='NeuroSight (Fused)', color='#e74c3c', edgecolor='white')
    
    ax.set_ylabel("Score (%)", fontweight='bold')
    ax.set_title("Multi-Modal Fusion Outperforms Single Modalities", fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight='bold')
    ax.legend(frameon=True)
    ax.set_ylim(80, 103)
    
    for bars in [voice_only, retina_only, fused]:
        offset = [-w, 0, w][[voice_only, retina_only, fused].index(bars)]
        for i, v in enumerate(bars):
            ax.text(i + offset, v + 0.5, f'{v}', ha='center', fontsize=8, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{OUT}/3_multimodal_advantage.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # =====================================================================
    # 4. THE IMPACT: Accessibility & Speed
    # =====================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Cost comparison
    methods = ['MRI +\nDATscan', 'Clinical\nAssessment', 'NeuroSight']
    costs = [5000, 300, 5]
    times = [180, 45, 2]
    
    bars = ax1.bar(methods, costs, color=['#bdc3c7', '#bdc3c7', '#3498db'], edgecolor='#555', width=0.5)
    ax1.set_ylabel("Cost per Screening (USD)", fontweight='bold')
    ax1.set_title("Screening Cost Comparison", fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.set_ylim(1, 10000)
    for bar, c in zip(bars, costs):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.15, f'${c:,}',
                ha='center', fontweight='bold', fontsize=10)
    
    bars2 = ax2.bar(methods, times, color=['#bdc3c7', '#bdc3c7', '#3498db'], edgecolor='#555', width=0.5)
    ax2.set_ylabel("Time per Screening (Minutes)", fontweight='bold')
    ax2.set_title("Screening Speed Comparison", fontsize=12, fontweight='bold')
    for bar, t in zip(bars2, times):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3, f'{t} min',
                ha='center', fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(f"{OUT}/4_impact.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print("All 4 'What' section images generated!")

if __name__ == "__main__":
    generate()
