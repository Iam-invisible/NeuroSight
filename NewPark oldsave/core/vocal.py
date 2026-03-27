import torch
import torch.nn as nn
from torchvision import models
import torch.nn.functional as F
import numpy as np
import librosa
import parselmouth
from parselmouth.praat import call
from scipy.signal import resample
import cv2

# ==========================================
# VOCAL MODELS
# ==========================================

class VocalFusionLayer(nn.Module):
    def __init__(self, cnn_feat_dim, rnn_feat_dim):
        super(VocalFusionLayer, self).__init__()
        self.weights = nn.Parameter(torch.ones(2))
        self.cnn_proj = nn.Linear(cnn_feat_dim, 128)
        self.rnn_proj = nn.Linear(rnn_feat_dim, 128)
        
    def forward(self, cnn_feat, rnn_feat):
        w = torch.softmax(self.weights, dim=0)
        return w[0] * self.cnn_proj(cnn_feat) + w[1] * self.rnn_proj(rnn_feat)

class VocalBioModel(nn.Module):
    def __init__(self, num_classes=1):
        super(VocalBioModel, self).__init__()
        mobilenet = models.mobilenet_v3_small(weights='DEFAULT')
        self.cnn_backbone = nn.Sequential(*list(mobilenet.children())[:-1])
        self.cnn_fc = nn.Linear(576, 256)
        self.rnn = nn.LSTM(input_size=20, hidden_size=64, num_layers=2, batch_first=True, bidirectional=True)
        self.fusion = VocalFusionLayer(256, 128)
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), 
            nn.ReLU(), 
            nn.Dropout(0.3), 
            nn.Linear(64, num_classes), 
            nn.Sigmoid()
        )
        
    def forward(self, spectrogram, time_series_features):
        cnn_feat = self.cnn_fc(torch.flatten(self.cnn_backbone(spectrogram), 1))
        rnn_out, _ = self.rnn(time_series_features)
        return self.classifier(self.fusion(cnn_feat, rnn_out[:, -1, :]))

# ==========================================
# VOCAL PROCESSING
# ==========================================

def extract_vocal_biomarkers(audio, sr):
    sound = parselmouth.Sound(audio, sr)
    pitch = sound.to_pitch()
    pulses = parselmouth.praat.call([sound, pitch], "To PointProcess (cc)")
    jitter = parselmouth.praat.call(pulses, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    shimmer = parselmouth.praat.call([sound, pulses], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    harmonicity = sound.to_harmonicity()
    hnr = parselmouth.praat.call(harmonicity, "Get mean", 0, 0)
    return {
        'Jitter': jitter if not np.isnan(jitter) else 0.0, 
        'Shimmer': shimmer if not np.isnan(shimmer) else 0.0, 
        'HNR': hnr if not np.isnan(hnr) else 0.0
    }

def preprocess_vocal(y, sr):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_db = librosa.power_to_db(S, ref=np.max)
    spec_img = resample(resample(S_db, 224, axis=0), 224, axis=1)
    spec_img = (spec_img - spec_img.min()) / (spec_img.max() - spec_img.min())
    spec_tensor = torch.tensor(spec_img).unsqueeze(0).repeat(3, 1, 1).float().unsqueeze(0)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_tensor = torch.tensor(mfccs.T).float().unsqueeze(0)
    return spec_tensor, mfcc_tensor, extract_vocal_biomarkers(y, sr), S_db

def generate_synthetic_audio(condition='Healthy'):
    duration, sr = 3.0, 22050
    t = np.linspace(0, duration, int(sr * duration))
    f0 = 110.0 if condition == 'Healthy' else 115.0
    y = np.sin(2 * np.pi * f0 * t)
    if condition == 'Parkinson\'s':
        jitter_noise = 0.5 * np.sin(2 * np.pi * 5 * t)
        y = np.sin(2 * np.pi * (f0 + jitter_noise) * t)
        y *= (1.0 + 0.1 * np.sin(2 * np.pi * 3 * t))
        y += 0.2 * np.random.normal(0, 1, len(y))
    else: 
        y += 0.01 * np.random.normal(0, 1, len(y))
    return y / np.max(np.abs(y)), sr

class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.target_layer = model, target_layer
        self.gradients, self.activations = None, None
        self.target_layer.register_forward_hook(self.save_a)
        self.target_layer.register_full_backward_hook(self.save_g)
        
    def save_a(self, m, i, o): 
        self.activations = o
        
    def save_g(self, m, gi, go): 
        self.gradients = go[0]
        
    def generate(self, x_spec, x_mfcc):
        self.model.zero_grad()
        # Ensure we're targeting the output related to the CNN features
        # Note: VocalBioModel takes (spectrogram, time_series_features)
        output = self.model(x_spec, x_mfcc)
        output.sum().backward()
        
        if self.gradients is None: 
            return np.zeros((x_spec.shape[2], x_spec.shape[3]))
        
        w = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = F.relu(torch.sum(w * self.activations, dim=1).squeeze()).detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8) if cam.max() != cam.min() else cam
        return cv2.resize(cam, (x_spec.shape[3], x_spec.shape[2]))

