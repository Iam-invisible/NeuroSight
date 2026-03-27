import torch
import torch.nn as nn
import torch.optim as optim
import cv2
import numpy as np
import os
from torch.utils.data import Dataset, DataLoader
from core.retinal import UNet

class EnhancedVesselDataset(Dataset):
    """
    This dataset automatically generates the 'beautiful' vessel masks 
    on-the-fly using the Black-Hat morphological technique as the target (ground truth).
    This forces the U-Net to learn this exact, high-quality vessel extraction pattern.
    """
    def __init__(self, image_dir, img_size=(256, 256)):
        self.image_dir = image_dir
        self.img_size = img_size
        self.image_names = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png', '.tif', '.tiff'))]
        
    def __len__(self):
        return len(self.image_names)
        
    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_names[idx])
        raw_img = cv2.imread(img_path)
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        # 1. Input Image Preprocessing
        green = raw_img[:,:,1]
        clahe = cv2.createCLAHE(clipLimit=2.0).apply(green)
        norm_img = clahe.astype(np.float32) / 255.0
        norm_img = cv2.resize(norm_img, self.img_size)
        inputs = torch.from_numpy(norm_img).unsqueeze(0) # [1, H, W]
        
        # 2. Ground Truth Generation (The Target)
        # We use the Morphological Black-Hat to create the perfect target mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        blackhat = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel)
        _, vessel_mask = cv2.threshold(blackhat, 15, 255, cv2.THRESH_BINARY)
        vessel_mask = cv2.medianBlur(vessel_mask, 5) # Clean mask
        vessel_mask = cv2.resize(vessel_mask, self.img_size)
        
        targets = torch.from_numpy(vessel_mask.astype(np.float32) / 255.0).unsqueeze(0) # [1, H, W]
        
        return inputs, targets

def train_unet():
    # Example Directory setup
    train_dir = "data/retinal_images/train"
    if not os.path.exists(train_dir):
        print(f"Please put your raw retinal images in: {train_dir}")
        os.makedirs(train_dir, exist_ok=True)
        return
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")
    
    # Initialize Model, Loss, Optimizer
    model = UNet().to(device)
    criterion = nn.BCELoss() # Binary Cross Entropy for mask generation
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    dataset = EnhancedVesselDataset(train_dir)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    epochs = 20
    print("Starting training to replicate Black-Hat morphology...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f}")
        
    # Save the specialized weights
    torch.save(model.state_dict(), "vessel_segmentor_enhanced.pth")
    print("Training Complete! Saved as: vessel_segmentor_enhanced.pth")

if __name__ == "__main__":
    train_unet()
