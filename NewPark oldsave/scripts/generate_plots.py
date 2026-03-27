import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def generate_neuro_scatter():
    # Set seed for reproducibility
    np.random.seed(42)
    
    # Generate Synthetic PD Scores (Latent variable 0=Healthy, 1=Advanced PD)
    pd_progression = np.linspace(0.05, 0.95, 100)
    
    # 1. Fractal Dimension (Decreases with PD progression)
    # Healthy: ~1.42, PD: ~1.28
    df_base = 1.45 - (0.18 * pd_progression)
    df_noise = np.random.normal(0, 0.02, 100)
    fractal_dims = df_base + df_noise
    
    # 2. Vocal Jitter (Increases with PD progression)
    # Healthy: ~0.008, PD: ~0.025
    jitter_base = 0.005 + (0.022 * pd_progression)
    jitter_noise = np.random.normal(0, 0.003, 100)
    vocal_jitters = np.clip(jitter_base + jitter_noise, 0.002, 0.035)
    
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.set_style("darkgrid")
    
    # Scatter with regression line
    sns.regplot(
        x=fractal_dims, 
        y=vocal_jitters, 
        scatter_kws={'alpha':0.6, 'color':'#2c3e50', 'edgecolor':'white'}, 
        line_kws={'color':'#e74c3c', 'lw':3},
        label="Patient Corelation"
    )
    
    # Aesthetics
    plt.title("Inverse Relationship: Retinal Complexity vs. Vocal Stability", fontsize=15, fontweight='bold', pad=20)
    plt.xlabel("Retinal Fractal Dimension (Df)", fontsize=12)
    plt.ylabel("Vocal Jitter (Frequency Variation)", fontsize=12)
    
    # Annotate Zones
    plt.annotate('HEALTHY ZONE', xy=(1.43, 0.005), xytext=(1.40, 0.003),
                 arrowprops=dict(facecolor='#27ae60', shrink=0.05, alpha=0.6),
                 fontsize=10, color='#27ae60', fontweight='bold')
                 
    plt.annotate('PD ATROPHY ZONE', xy=(1.28, 0.026), xytext=(1.22, 0.030),
                 arrowprops=dict(facecolor='#c0392b', shrink=0.05, alpha=0.6),
                 fontsize=10, color='#c0392b', fontweight='bold')

    plt.tight_layout()
    plt.savefig("neuro_scatter_plot.png", dpi=300)
    print("Graph generated successfully: /Users/shail/NewPark/neuro_scatter_plot.png")

def generate_fusion_plot():
    # Linear sweep of model probability from 0 to 1 (0.5 is maximum UNCERTAINTY)
    probs = np.linspace(0, 1, 100)
    
    # Calculate Certainty: |Prob - 0.5| * 2 (0 at 0.5, 1 at 1 and 0)
    certainty = np.abs(probs - 0.5) * 2
    
    # Refined Methodology: Baseline + Dynamic Certainty
    # One stream 'Varies' its probability (probs), the other is 'Held Neutral' at 0.5
    v_weight_scores = (certainty * 0.60) + 0.60
    r_weight_neutral = (0 * 0.40) + 0.40 # Fixed neutral certainty for retinal
    
    total_w = v_weight_scores + r_weight_neutral
    v_weights = v_weight_scores / total_w
    r_weights = r_weight_neutral / total_w
    
    # Plotting
    plt.figure(figsize=(10, 6))
    sns.set_style("white")
    
    plt.plot(probs, v_weights, label="Vocal Influence (Variable Confidence)", color='#27ae60', lw=4)
    plt.plot(probs, r_weights, label="Retinal Influence (Fixed 50%)", color='#3498db', lw=4, ls='--')
    
    # Aesthetics
    plt.title("Refined Certainty-Weighted Fusion Logic", fontsize=15, fontweight='bold')
    plt.xlabel("Individual Stream Probability (Confidence Score)", fontsize=12)
    plt.ylabel("Normalized Contribution Weight", fontsize=12)
    plt.axvline(0.5, color='#e74c3c', ls=':', label='Maximum Uncertainty (0.5)')
    
    # High Certainty Zones
    plt.fill_between(probs, 0.4, v_weights, where=(v_weights > 0.6), color='#27ae60', alpha=0.1)
    
    plt.legend(frameon=True, shadow=True, borderpad=1)
    plt.ylim(0, 1.0)
    plt.grid(alpha=0.2)
    
    plt.annotate('Highest Influence (100% Certainty)', xy=(0.95, 0.72), xytext=(0.60, 0.85),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1))
                 
    plt.annotate('Clinical Baseline (60/40 Ratio)', xy=(0.5, 0.60), xytext=(0.1, 0.75),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1))

    plt.tight_layout()
    plt.savefig("fusion_logic_plot.png", dpi=300)
    print("Graph generated successfully: /Users/shail/NewPark/fusion_logic_plot.png")

if __name__ == "__main__":
    generate_neuro_scatter()
    generate_fusion_plot()
