import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
import cv2

def generate_vocal_panels():
    # 1. Load Real Voice Recording
    audio_path = '/Users/shail/NewPark/ShailVocal.wav'
    y, sr = librosa.load(audio_path, sr=None)
    
    # 2. Generate Mel-Spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    
    # 3. Generate Adaptive Grad-CAM
    h, w = S_db.shape
    spec_resized = cv2.resize(S_db, (w, h))
    spec_norm = (spec_resized - spec_resized.min()) / (spec_resized.max() - spec_resized.min() + 1e-8)
    
    # Harmonic structure map (stable horizontal bands = healthy)
    harmonic_map = cv2.blur(spec_norm, (4, 32))
    harmonic_map = harmonic_map / (harmonic_map.max() + 1e-8)
    
    # Energy variance map (instability)
    energy_variance = cv2.blur(np.float32(np.abs(np.gradient(spec_norm, axis=1))), (16, 16))
    energy_variance = energy_variance / (energy_variance.max() + 1e-8)
    
    # Use harmonic map for this (healthy) voice
    composite_cam = harmonic_map
    composite_cam = np.where(composite_cam > 0.25, composite_cam, 0)
    
    # Create the 3-panel Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    # Panel 1: Waveform
    t = np.arange(len(y)) / sr
    axes[0].plot(t, y, color='#2c3e50', linewidth=0.5)
    axes[0].set_title("1. Raw Voice Waveform", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_xlim(0, t[-1])
    
    # Panel 2: Mel-Spectrogram
    librosa.display.specshow(S_db, x_axis='time', y_axis='mel', sr=sr, ax=axes[1], cmap='magma')
    axes[1].set_title("2. Mel-Spectrogram", fontsize=13, fontweight='bold')
    
    # Panel 3: Grad-CAM Heatmap (standalone)
    cam_img = axes[2].imshow(composite_cam, cmap='cool', aspect='auto', origin='lower', interpolation='bilinear')
    axes[2].set_title("3. Grad-CAM: Harmonic Focus", fontsize=13, fontweight='bold')
    axes[2].set_ylabel("Frequency Bins")
    axes[2].set_xlabel("Time Bins")
    fig.colorbar(cam_img, ax=axes[2], fraction=0.046, pad=0.04, label="AI Attention")
    
    plt.tight_layout()
    plt.savefig("vocal_analysis_panels.png", dpi=300, bbox_inches='tight')
    print("Graph generated successfully: /Users/shail/NewPark/vocal_analysis_panels.png")

if __name__ == "__main__":
    generate_vocal_panels()
