# Quick Architecture Reference for Streamlit

## Copy these to your Streamlit app

### 1. U-Net Denoising Autoencoder

```python
class UNetDenoisingAutoencoder(nn.Module):
    """U-Net DAE with skip connections"""
    def __init__(self):
        super(UNetDenoisingAutoencoder, self).__init__()
        
        # Encoder
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)
        self.enc4 = self.conv_block(256, 512)
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)
        
        # Decoder
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        self.out_conv = nn.Conv2d(64, 3, 1)
        self.pool = nn.MaxPool2d(2, 2)
    
    def conv_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        bottleneck = self.bottleneck(self.pool(enc4))
        
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)
        
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        return torch.sigmoid(self.out_conv(dec1))
```

### 2. Improved GAN Generator

```python
class SelfAttention(nn.Module):
    def __init__(self, in_channels):
        super(SelfAttention, self).__init__()
        self.query = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv2d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        B, C, H, W = x.size()
        query = self.query(x).view(B, -1, H * W).permute(0, 2, 1)
        key = self.key(x).view(B, -1, H * W)
        attention = torch.softmax(torch.bmm(query, key), dim=2)
        value = self.value(x).view(B, -1, H * W)
        out = torch.bmm(value, attention.permute(0, 2, 1)).view(B, C, H, W)
        return self.gamma * out + x


class ImprovedGenerator(nn.Module):
    def __init__(self, noise_dim=100, num_classes=5):
        super(ImprovedGenerator, self).__init__()
        self.noise_dim = noise_dim
        
        self.label_embed = nn.Embedding(num_classes, 50)
        
        self.fc = nn.Sequential(
            nn.Linear(noise_dim + 50, 512 * 7 * 7),
            nn.BatchNorm1d(512 * 7 * 7),
            nn.ReLU(True)
        )
        
        self.layer1 = self._make_layer(512, 512, True)
        self.layer2 = self._make_layer(512, 256, True)
        self.attn1 = SelfAttention(256)
        self.layer3 = self._make_layer(256, 128, True)
        self.layer4 = self._make_layer(128, 64, True)
        self.attn2 = SelfAttention(64)
        self.layer5 = self._make_layer(64, 32, True)
        
        self.output = nn.Sequential(
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Tanh()
        )
    
    def _make_layer(self, in_ch, out_ch, upsample=True):
        layers = []
        if upsample:
            layers.append(nn.Upsample(scale_factor=2, mode='nearest'))
        layers.extend([
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True)
        ])
        return nn.Sequential(*layers)
    
    def forward(self, noise, labels):
        label_embed = self.label_embed(labels)
        x = torch.cat([noise, label_embed], dim=1)
        x = self.fc(x).view(-1, 512, 7, 7)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.attn1(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn2(x)
        x = self.layer5(x)
        return self.output(x)
```

### 3. Loading in Streamlit

```python
import torch
from pathlib import Path

# Load DAE
@st.cache_resource
def load_dae():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dae = UNetDenoisingAutoencoder()
    checkpoint = torch.load('models/dae_unet.pth', map_location=device, weights_only=False)
    dae.load_state_dict(checkpoint['model_state_dict'])
    dae.eval()
    return dae.to(device)

# Load GAN
@st.cache_resource
def load_gan():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = ImprovedGenerator(noise_dim=100, num_classes=5)
    checkpoint = torch.load('models/gan_generator.pth', map_location=device, weights_only=False)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.eval()
    return generator.to(device)
```

### 4. Use DAE for Denoising

```python
def denoise_image(dae_model, image, device):
    """Denoise a fundus image"""
    # Preprocess
    img_tensor = preprocess_image(image)  # Use your existing preprocessing
    img_tensor = img_tensor.to(device)
    
    # Denoise
    with torch.no_grad():
        denoised = dae_model(img_tensor)
    
    # Postprocess
    denoised = denoised.cpu().squeeze(0).permute(1, 2, 0).numpy()
    denoised = (denoised * 255).astype(np.uint8)
    return Image.fromarray(denoised)
```

### 5. Generate GAN Samples

```python
def generate_samples(generator, class_idx, num_samples=5, device='cpu'):
    """Generate synthetic fundus images"""
    with torch.no_grad():
        noise = torch.randn(num_samples, 100).to(device)
        labels = torch.full((num_samples,), class_idx).to(device)
        
        fake_images = generator(noise, labels)
        fake_images = (fake_images + 1) / 2  # Denormalize
        
        images = []
        for img in fake_images:
            img_np = img.cpu().permute(1, 2, 0).numpy()
            img_np = (img_np * 255).astype(np.uint8)
            images.append(Image.fromarray(img_np))
    
    return images
```

### 6. Display GAN Gallery in Streamlit

```python
# In your Streamlit app
st.header("🎨 GAN-Generated Synthetic Samples")

CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
gan_samples_dir = Path("models/gan_samples")

for class_idx, class_name in enumerate(CLASS_NAMES):
    with st.expander(f"📸 {class_name} Samples (10)"):
        cols = st.columns(5)
        for i in range(10):
            col_idx = i % 5
            img_path = gan_samples_dir / f"{class_name}_{i+1}.png"
            if img_path.exists():
                cols[col_idx].image(str(img_path), caption=f"Sample {i+1}")
```

### 7. Add Denoising Tab

```python
tab1, tab2, tab3 = st.tabs(["Classification", "Denoising", "GAN Samples"])

with tab2:
    st.header("🧹 Image Denoising (U-Net)")
    
    uploaded = st.file_uploader("Upload fundus image", type=['jpg', 'png'])
    
    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Original Image")
        
        with col2:
            with st.spinner("Denoising..."):
                dae = load_dae()
                denoised = denoise_image(dae, image, device)
            st.image(denoised, caption="Denoised (U-Net)")
```

---

## Complete Example

```python
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import numpy as np

# Add the architecture classes above

# Load models
dae = load_dae()
gan = load_gan()

# App
st.title("DR Classification + DAE + GAN")

tab1, tab2, tab3 = st.tabs(["Classify", "Denoise", "GAN Gallery"])

with tab1:
    # Your existing classification code
    pass

with tab2:
    uploaded = st.file_uploader("Upload image")
    if uploaded:
        img = Image.open(uploaded)
        col1, col2 = st.columns(2)
        col1.image(img, caption="Original")
        denoised = denoise_image(dae, img, device)
        col2.image(denoised, caption="Denoised")

with tab3:
    class_name = st.selectbox("Select class", CLASS_NAMES)
    if st.button("Generate"):
        samples = generate_samples(gan, CLASS_NAMES.index(class_name), 5, device)
        cols = st.columns(5)
        for col, img in zip(cols, samples):
            col.image(img)
```

---

🎉 **Ready to integrate!**
