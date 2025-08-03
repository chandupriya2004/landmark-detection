import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import cv2

# Load dataset
data = pd.read_csv("facial-keypoints.csv")  # Update with your CSV path
data = data.dropna()
data['Image'] = data['Image'].apply(lambda im: np.fromstring(im, sep=' ').reshape(96, 96))

class FaceLandmarkDataset(Dataset):
    def _init_(self, df):
        self.X = np.stack(df['Image'].values)
        self.y = df.drop("Image", axis=1).values
        self.X = self.X / 255.0  # Normalize
        self.transform = transforms.ToTensor()

    def _len_(self):
        return len(self.X)

    def _getitem_(self, idx):
        image = self.X[idx]
        keypoints = self.y[idx]
        image = np.expand_dims(image, axis=0)  # (1, 96, 96)
        return torch.tensor(image, dtype=torch.float32), torch.tensor(keypoints, dtype=torch.float32)

# Load dataset
dataset = FaceLandmarkDataset(data)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

# Build model
class LandmarkModel(nn.Module):
    def _init_(self):
        super()._init_()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*10*10, 500),
            nn.ReLU(),
            nn.Linear(500, 30)  # 15 (x, y) keypoints
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x

# Train model
model = LandmarkModel()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):  # Train for 5 epochs
    for imgs, keypoints in dataloader:
        preds = model(imgs)
        loss = criterion(preds, keypoints)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"Epoch {epoch+1} Loss: {loss.item():.4f}")

# Visualize prediction
model.eval()
sample_img, sample_kp = dataset[10]
with torch.no_grad():
    pred_kp = model(sample_img.unsqueeze(0)).view(-1).numpy()

img = sample_img.squeeze().numpy()
plt.imshow(img, cmap='gray')
plt.scatter(pred_kp[0::2], pred_kp[1::2], c='red')  # Predicted
plt.scatter(sample_kp[0::2], sample_kp[1::2], c='green')  # Actual
plt.title("Red: Predicted, Green: Actual")
plt.show()