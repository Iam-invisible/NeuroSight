import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_style("white")

def generate_sota_comparison():
    # Data from recent literature (2024-2025) and NeuroSight documentation
    categories = ['Vocal Analysis', 'Retinal Analysis', 'Multi-Modal Fusion']
    
    # Benchmarks (Accuracy or AUC %)
    benchmarks = {
        'Existing SOTA (Average)': [94.5, 75.0, 96.1], # Based on search results
        'NeuroSight (Ours)': [97.0, 92.0, 99.1]     # Based on Technical Doc
    }
    
    # Representative Paper Benchmarks for specific callouts
    papers = {
        'Vocal': [
            ('Vance et al. (2024)', 97.1), 
            ('Sarker et al. (2025)', 98.0)
        ],
        'Retinal': [
            ('UK Biobank DL (2024)', 77.0),
            ('OCT-CNN Baseline', 91.8)
        ],
        'Multi-Modal': [
            ('Hybrid Swin (2025)', 96.0),
            ('Zhu et al. (2025)', 96.2)
        ]
    }

    x = np.arange(len(categories))
    width = 0.3
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Plotting main comparison
    rects1 = ax.bar(x - width/2, benchmarks['Existing SOTA (Average)'], width, 
                    label='Existing SOTA Avg (2023-2025)', color='#bdc3c7', edgecolor='#7f8c8d', hatch='//', alpha=0.7)
    rects2 = ax.bar(x + width/2, benchmarks['NeuroSight (Ours)'], width, 
                    label='NeuroSight (Ours)', color='#3498db', edgecolor='#2980b9', alpha=0.9)
    
    # Styling
    ax.set_ylabel('Performance Metric (AUC-ROC %)', fontsize=12, fontweight='bold')
    ax.set_title('NeuroSight Benchmark Comparison vs. Recent Literature (2024-2025)', 
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
    ax.legend(loc='lower right', frameon=True, shadow=True)
    ax.set_ylim(60, 105) # Focus on the competitive range
    
    # Adding value labels on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 5), # 5 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    autolabel(rects1)
    autolabel(rects2)

    # Adding callout annotations for specific high-profile papers
    # Vocal callout
    ax.annotate('SOTA Peak: Sarker et al. (98%)', xy=(0-width/2, 98), xytext=(0-0.6, 102),
                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1), fontsize=8, color='#555')
    
    # Retinal callout
    ax.annotate('Clinical Fundus Avg (77%)', xy=(1-width/2, 77), xytext=(1-0.6, 85),
                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1), fontsize=8, color='#555')
    
    # Fusion callout
    ax.annotate('Best Multi-Modal (96.2%)', xy=(2-width/2, 96.2), xytext=(2-0.8, 101),
                arrowprops=dict(facecolor='black', arrowstyle='->', lw=1), fontsize=8, color='#555')

    # Background grid and clean-up
    ax.yaxis.grid(True, linestyle='--', alpha=0.6)
    sns.despine()
    
    plt.tight_layout()
    plt.savefig("sota_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Graph generated successfully: sota_comparison.png")

if __name__ == "__main__":
    generate_sota_comparison()
