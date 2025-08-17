# PotatoBot 64x64 Pixel Art Demo
# Requirements: torch, torchvision, transformers, PIL

import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer
import os

# -------------------------------
# CONFIG
IMG_SIZE = 64          # tiny pixel art
BATCH_SIZE = 2
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_FOLDER = "generated_images"
os.makedirs(SAVE_FOLDER, exist_ok=True)

# 16-color palette
PALETTE = torch.tensor([
    [0,0,0],[255,255,255],[128,0,0],[0,128,0],
    [0,0,128],[128,128,0],[128,0,128],[0,128,128],
    [192,192,192],[128,128,128],[255,0,0],[0,255,0],
    [0,0,255],[255,255,0],[255,0,255],[0,255,255]
], dtype=torch.float32)
NUM_COLORS = PALETTE.shape[0]

# -------------------------------
# SYNTHETIC PIXEL ART DATASET
class PixelArtDataset(Dataset):
    def __init__(self, images, captions):
        self.images = images
        self.captions = captions
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        return self.images[idx], self.captions[idx]

def create_synthetic_images():
    images = []
    captions = ["Red square", "Green square", "Blue square", "Yellow square"]
    colors = [[255,0,0],[0,255,0],[0,0,255],[255,255,0]]
    for color in colors:
        img = torch.tensor(color, dtype=torch.float32).view(3,1,1).expand(3, IMG_SIZE, IMG_SIZE)/255
        images.append(img)
    return images, captions

def image_to_palette_indices(img_tensor):
    pixels = (img_tensor*255).permute(1,2,0).reshape(-1,3)
    dists = torch.cdist(pixels, PALETTE)
    nearest = torch.argmin(dists, dim=1)
    return nearest.reshape(img_tensor.shape[1], img_tensor.shape[2])

# -------------------------------
# POTATOBOT MODEL
class PotatoBotPalette(nn.Module):
    def __init__(self, text_emb_dim=512, img_size=IMG_SIZE, num_colors=NUM_COLORS):
        super().__init__()
        self.fc = nn.Linear(text_emb_dim, img_size*img_size*num_colors)
        self.img_size = img_size
        self.num_colors = num_colors
    def forward(self, text_emb):
        x = self.fc(text_emb)
        return x.view(-1, self.num_colors, self.img_size, self.img_size)

# -------------------------------
# INIT MODELS
tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
model = PotatoBotPalette().to(DEVICE)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

# -------------------------------
# LOAD DATA
images, captions = create_synthetic_images()
dataset = PixelArtDataset(images, captions)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# -------------------------------
# TRAINING LOOP
for epoch in range(EPOCHS):
    for imgs, texts in loader:
        imgs = imgs.to(DEVICE)
        labels = torch.stack([image_to_palette_indices(img) for img in imgs]).to(DEVICE)
        tokens = tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True).to(DEVICE)
        text_emb = text_encoder(**tokens).last_hidden_state[:,0,:]
        optimizer.zero_grad()
        logits = model(text_emb)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {loss.item():.4f}")

# -------------------------------
# GENERATE & SAVE PIXEL ART
def generate(text, filename=None):
    tokens = tokenizer(text, return_tensors="pt").to(DEVICE)
    text_emb = text_encoder(**tokens).last_hidden_state[:,0,:]
    with torch.no_grad():
        logits = model(text_emb)
        palette_indices = torch.argmax(logits, dim=1)[0]
        img_rgb = PALETTE[palette_indices.cpu()]
        img_pil = Image.fromarray(img_rgb.numpy().astype('uint8'))
        img_pil = img_pil.resize((IMG_SIZE*8, IMG_SIZE*8), Image.NEAREST)
        
        # Save file
        if filename is None:
            # simple naming: potatobot_<text>_<timestamp>.png
            import time
            safe_text = text.replace(" ", "_").lower()
            filename = f"potatobot_{safe_text}_{int(time.time())}.png"
        save_path = os.path.join(SAVE_FOLDER, filename)
        img_pil.save(save_path)
        print(f"Saved: {save_path}")
        img_pil.show()

# -------------------------------
# EXAMPLES
generate("Red square")          # generates and saves
generate("Blue square")         # generates and saves
generate("Tiny potato robot")   # generates and saves
