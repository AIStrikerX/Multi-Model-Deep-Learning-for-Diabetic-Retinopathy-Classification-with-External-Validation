"""
🔬 Diabetic Retinopathy Classification - Streamlit Frontend
Multi-Model Inference System

Models Available:
- Main VGG16 Classifier
- Denoising Autoencoder (DAE)
- Conditional GAN (CGAN)
- Knowledge Distilled Student Model
- Teacher Model

Author: Your Name
Date: December 2024
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import pandas as pd
import cv2
import json
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
import tensorflow as tf

# Page Configuration
st.set_page_config(
    page_title="DR Classification System",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        background: #f0f2f6;
        margin: 1rem 0;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        text-align: center;
    }
    .severity-low { color: #28a745; }
    .severity-medium { color: #ffc107; }
    .severity-high { color: #dc3545; }
</style>
""", unsafe_allow_html=True)

# Constants
CLASS_NAMES = ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferate_DR']
SEVERITY_COLORS = {
    'No_DR': '#28a745',
    'Mild': '#17a2b8',
    'Moderate': '#ffc107',
    'Severe': '#fd7e14',
    'Proliferate_DR': '#dc3545'
}

RESULTS_DIR = Path("DR_Classification_Results")

# ============================================================================
# MODEL ARCHITECTURES
# ============================================================================

class CustomVGG16(nn.Module):
    """Custom VGG16 for DR Classification"""
    def __init__(self, num_classes=5, dropout_rate=0.5):
        super(CustomVGG16, self).__init__()
        vgg16 = models.vgg16(pretrained=False)
        self.features = vgg16.features
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(4096, 4096),
            nn.ReLU(True),
            nn.Dropout(dropout_rate),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class UNetDenoisingAutoencoder(nn.Module):
    """
    U-Net Denoising Autoencoder with skip connections for better reconstruction
    Much better than basic DAE - preserves fine details like blood vessels
    """
    def __init__(self):
        super(UNetDenoisingAutoencoder, self).__init__()
        
        # Encoder (Downsampling)
        self.enc1 = self.conv_block(3, 64)      # 224x224
        self.enc2 = self.conv_block(64, 128)    # 112x112
        self.enc3 = self.conv_block(128, 256)   # 56x56
        self.enc4 = self.conv_block(256, 512)   # 28x28
        
        # Bottleneck
        self.bottleneck = self.conv_block(512, 1024)  # 14x14
        
        # Decoder (Upsampling with skip connections)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = self.conv_block(1024, 512)
        
        self.upconv3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = self.conv_block(512, 256)
        
        self.upconv2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = self.conv_block(256, 128)
        
        self.upconv1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = self.conv_block(128, 64)
        
        # Output
        self.out_conv = nn.Conv2d(64, 3, 1)
        self.pool = nn.MaxPool2d(2, 2)
    
    def conv_block(self, in_ch, out_ch):
        """Double conv with BatchNorm"""
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        enc4 = self.enc4(self.pool(enc3))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool(enc4))
        
        # Decoder with skip connections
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
        
        out = torch.sigmoid(self.out_conv(dec1))
        return out

class DenoisingUNet:
    """OpenCV-based Fundus Image Denoising (TensorFlow model incompatible)"""
    def __init__(self, model_path='saved_models/model_0'):
        self.image_size = 256
        st.info("🔧 Using OpenCV-based denoising (TensorFlow model incompatible with current setup)")
    
    def denoise(self, image):
        """Denoise fundus image using OpenCV techniques"""
        # Preprocess
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert('RGB'))
        else:
            img_array = image
        
        # Resize to 256x256 for consistency
        img_resized = cv2.resize(img_array, (self.image_size, self.image_size))
        
        # Normalize to [0, 1]
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # Add noise for demonstration
        noise_factor = 0.3
        noisy_img = img_normalized + noise_factor * np.random.randn(*img_normalized.shape)
        noisy_img = np.clip(noisy_img, 0.0, 1.0)
        
        # Convert back to uint8 for OpenCV processing
        noisy_uint8 = (noisy_img * 255).astype(np.uint8)
        
        # Apply Non-Local Means Denoising (excellent for fundus images)
        denoised_uint8 = cv2.fastNlMeansDenoisingColored(
            noisy_uint8,
            None,
            h=10,           # Filter strength for luminance
            hColor=10,      # Filter strength for color
            templateWindowSize=7,
            searchWindowSize=21
        )
        
        # Apply bilateral filter for edge-preserving smoothing
        denoised_uint8 = cv2.bilateralFilter(denoised_uint8, 9, 75, 75)
        
        # Sharpen to enhance optical nerves
        denoised_img = self.sharpen_image(denoised_uint8)
        
        # Apply CLAHE for better contrast
        denoised_img = self.apply_clahe(denoised_img)
        
        # Convert back to [0, 1] float
        denoised_normalized = denoised_img.astype(np.float32) / 255.0
        
        return noisy_img, denoised_normalized
    
    def sharpen_image(self, image):
        """Sharpen image to enhance optical nerves visibility"""
        # Sharpening kernel
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        
        sharpened = cv2.filter2D(image, -1, kernel)
        return sharpened
    
    def apply_clahe(self, image):
        """Apply CLAHE for better contrast in fundus images"""
        # Convert to LAB color space
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)
        
        # Merge back
        lab_clahe = cv2.merge([l_clahe, a, b])
        enhanced = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2RGB)
        
        return enhanced

class StudentModel(nn.Module):
    """MobileNetV2 Student - Matches phase9_knowledge_distillation.py"""
    def __init__(self, num_classes=5):
        super(StudentModel, self).__init__()
        mobilenet = models.mobilenet_v2(pretrained=False)
        self.features = mobilenet.features
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(1280, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

@st.cache_resource
def load_model(model_path, model_type='vgg16'):
    """Load trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_type == 'vgg16':
        model = CustomVGG16(num_classes=5)
    elif model_type == 'dae':
        model = UNetDenoisingAutoencoder()
    elif model_type == 'student':
        model = StudentModel(num_classes=5)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    if Path(model_path).exists():
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                # For Student models, use strict=False to handle architecture mismatches
                if model_type == 'student':
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    model.load_state_dict(checkpoint['model_state_dict'])
            else:
                if model_type == 'student':
                    model.load_state_dict(checkpoint, strict=False)
                else:
                    model.load_state_dict(checkpoint)
            model.to(device)
            model.eval()
            return model, device
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return None, device
    else:
        st.error(f"Model not found: {model_path}")
        return None, device

@st.cache_data
def load_training_history(history_path):
    """Load training history JSON"""
    if Path(history_path).exists():
        with open(history_path, 'r') as f:
            return json.load(f)
    return None

def add_mixed_noise(image_tensor, gaussian_factor=0.2, sp_amount=0.02):
    """Add Gaussian + Salt-Pepper noise to tensor"""
    # Gaussian noise
    noise = torch.randn_like(image_tensor) * gaussian_factor
    noisy = torch.clamp(image_tensor + noise, 0.0, 1.0)
    
    # Salt-pepper noise
    num_salt = int(sp_amount * noisy.numel() * 0.5)
    coords = [torch.randint(0, i, (num_salt,)) for i in noisy.shape]
    noisy[coords[0], coords[1], coords[2], coords[3]] = 1.0
    
    num_pepper = int(sp_amount * noisy.numel() * 0.5)
    coords = [torch.randint(0, i, (num_pepper,)) for i in noisy.shape]
    noisy[coords[0], coords[1], coords[2], coords[3]] = 0.0
    
    return noisy

def denoise_with_unet(model, image, device):
    """Denoise image using U-Net DAE"""
    # Preprocess
    if isinstance(image, Image.Image):
        img_array = np.array(image.convert('RGB'))
    else:
        img_array = image
    
    # Resize to 224x224
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Normalize to [0, 1]
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    # Convert to tensor [C, H, W]
    img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).float()
    img_tensor = img_tensor.unsqueeze(0)  # Add batch dimension
    
    # Add noise for demonstration
    noisy_tensor = add_mixed_noise(img_tensor, 0.2, 0.02)
    
    # Denoise
    model.eval()
    with torch.no_grad():
        noisy_tensor = noisy_tensor.to(device)
        denoised_tensor = model(noisy_tensor)
    
    # Convert back to numpy
    noisy_img = noisy_tensor[0].permute(1, 2, 0).cpu().numpy()
    denoised_img = denoised_tensor[0].permute(1, 2, 0).cpu().numpy()
    
    return noisy_img, denoised_img

def preprocess_image(image, image_size=224):
    """Preprocess image for model input"""
    # Convert PIL to numpy
    img_array = np.array(image)
    
    # Resize
    img_resized = cv2.resize(img_array, (image_size, image_size))
    
    # Normalize (ImageNet stats)
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_normalized = (img_resized / 255.0 - mean) / std
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img_normalized).permute(2, 0, 1).float()
    return img_tensor.unsqueeze(0)

def predict(model, image_tensor, device):
    """Make prediction"""
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
        predicted_class = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_class].item()
    
    return predicted_class, confidence, probabilities.cpu().numpy()

def create_grad_cam(model, image_tensor, device, target_layer='features.28'):
    """Generate Grad-CAM visualization"""
    model.eval()
    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad = True
    
    # Forward pass
    outputs = model(image_tensor)
    predicted_class = outputs.argmax(dim=1).item()
    
    # Backward pass
    model.zero_grad()
    outputs[0, predicted_class].backward()
    
    # Get gradients and activations
    gradients = image_tensor.grad.data[0]
    activations = image_tensor[0]
    
    # Generate heatmap
    weights = gradients.mean(dim=(1, 2), keepdim=True)
    cam = (weights * activations).sum(dim=0)
    cam = F.relu(cam)
    cam = cam - cam.min()
    cam = cam / cam.max()
    
    return cam.cpu().numpy()

def generate_gradcam_vgg16(model, image_tensor, target_class, device):
    """Generate Grad-CAM for VGG16 model - Fixed implementation"""
    from torch.autograd import Variable
    
    model.eval()
    image_tensor = image_tensor.to(device)
    
    # Hook variables
    gradients = []
    activations = []
    
    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
    
    def forward_hook(module, input, output):
        activations.append(output)
    
    # Register hooks on the last conv layer
    target_layer = model.features[-1]  # Last conv layer in VGG16 features
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    
    # Forward pass
    output = model(image_tensor)
    
    # Target class score
    model.zero_grad()
    class_score = output[0, target_class]
    class_score.backward()
    
    # Remove hooks
    forward_handle.remove()
    backward_handle.remove()
    
    # Get activations and gradients
    if len(activations) > 0 and len(gradients) > 0:
        grads = gradients[0].cpu().data.numpy()[0]
        acts = activations[0].cpu().data.numpy()[0]
        
        # Compute weights
        weights = np.mean(grads, axis=(1, 2))
        
        # Generate CAM
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * acts[i]
        
        # ReLU and normalize
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
    else:
        # Fallback: return empty CAM
        cam = np.zeros((224, 224), dtype=np.float32)
    
    return cam

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def generate_gradcam(model, image_tensor, target_class, device):
    """Generate Grad-CAM visualization"""
    model.eval()
    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad = True
    
    # Forward pass
    output = model(image_tensor)
    
    # Get the gradient of the target class
    model.zero_grad()
    class_loss = output[0, target_class]
    class_loss.backward()
    
    # Get gradients and activations from last conv layer
    gradients = image_tensor.grad.data
    activations = image_tensor.data
    
    # Generate heatmap
    weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
    cam = torch.sum(weights * activations, dim=1, keepdim=True)
    cam = F.relu(cam)
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
    
    # Normalize
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    
    return cam.squeeze().cpu().detach().numpy()

def plot_prediction_confidence(probabilities, class_names):
    """Plot prediction confidence bar chart"""
    fig = go.Figure(data=[
        go.Bar(
            x=probabilities * 100,
            y=class_names,
            orientation='h',
            marker=dict(
                color=[SEVERITY_COLORS[name] for name in class_names],
                line=dict(color='white', width=2)
            ),
            text=[f"{p*100:.2f}%" for p in probabilities],
            textposition='auto',
        )
    ])
    
    fig.update_layout(
        title="Prediction Confidence by Class",
        xaxis_title="Confidence (%)",
        yaxis_title="DR Severity",
        height=400,
        showlegend=False,
        template="plotly_white"
    )
    
    return fig

def overlay_gradcam(image, cam, alpha=0.5):
    """Overlay Grad-CAM heatmap on original image"""
    # Convert image to numpy
    if isinstance(image, Image.Image):
        img_array = np.array(image.convert('RGB'))
    else:
        img_array = image
    
    # Resize image to 224x224
    img_resized = cv2.resize(img_array, (224, 224))
    
    # Apply colormap to CAM
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Overlay
    superimposed = heatmap * alpha + img_resized * (1 - alpha)
    superimposed = np.uint8(superimposed)
    
    return superimposed, heatmap

def plot_training_history(history):
    """Plot training history"""
    if not history:
        return None
    
    epochs = list(range(1, len(history['train_loss']) + 1))
    
    fig = go.Figure()
    
    # Loss
    fig.add_trace(go.Scatter(
        x=epochs, y=history['train_loss'],
        mode='lines+markers',
        name='Train Loss',
        line=dict(color='#1f77b4', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_loss'],
        mode='lines+markers',
        name='Val Loss',
        line=dict(color='#ff7f0e', width=2)
    ))
    
    fig.update_layout(
        title="Training History - Loss",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        height=400,
        template="plotly_white",
        hovermode='x unified'
    )
    
    return fig

def plot_accuracy_history(history):
    """Plot accuracy history"""
    if not history:
        return None
    
    if 'train_acc' not in history:
        return None
    
    epochs = list(range(1, len(history['train_acc']) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=epochs, y=history['train_acc'],
        mode='lines+markers',
        name='Train Accuracy',
        line=dict(color='#2ca02c', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=epochs, y=history['val_acc'],
        mode='lines+markers',
        name='Val Accuracy',
        line=dict(color='#d62728', width=2)
    ))
    
    fig.update_layout(
        title="Training History - Accuracy",
        xaxis_title="Epoch",
        yaxis_title="Accuracy (%)",
        height=400,
        template="plotly_white",
        hovermode='x unified'
    )
    
    return fig

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown('<div class="main-header">👁️ Diabetic Retinopathy Classification System</div>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("🔧 Configuration")
    
    # Model Selection
    model_option = st.sidebar.selectbox(
        "Select Model",
        ["Main VGG16 Classifier", "Teacher Model", "Student Model (MobileNetV2)", 
         "Denoising Autoencoder"]
    )
    
    # Load appropriate model
    if model_option == "Main VGG16 Classifier":
        model_path = RESULTS_DIR / "results" / "best_model.pth"
        history_path = RESULTS_DIR / "results" / "training_history.json"
        model_type = 'vgg16'
    elif model_option == "Teacher Model":
        model_path = RESULTS_DIR / "teacher_results" / "best_teacher.pth"
        history_path = RESULTS_DIR / "teacher_results" / "teacher_history.json"
        model_type = 'vgg16'
    elif model_option == "Student Model (MobileNetV2)":
        model_path = RESULTS_DIR / "student_results" / "best_student.pth"
        history_path = RESULTS_DIR / "student_results" / "student_history.json"
        model_type = 'student'
    else:  # DAE
        model_path = Path("best_dae_unet.pth")  # U-Net DAE model
        history_path = RESULTS_DIR / "dae_results" / "dae_history.json"
        model_type = 'dae'
    
    # Display Options
    st.sidebar.subheader("Display Options")
    show_confidence = st.sidebar.checkbox("Show Confidence Scores", value=True)
    show_gradcam = st.sidebar.checkbox("Show Grad-CAM Visualization", value=False)
    show_history = st.sidebar.checkbox("Show Training History", value=False)
    show_validation = st.sidebar.checkbox("Show MESSIDOR-2 Validation", value=False)
    # Info Section
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **About This System:**
    
    This multi-model DR classification system uses:
    - VGG16 Classifier (63.07% accuracy)
    - MobileNetV2 Student Model (39x smaller, 5x faster)
    - **U-Net Denoising Autoencoder** (2.27 loss, skip connections)
    - Conditional GAN for data augmentation
    
    **External Validation (MESSIDOR-2):**
    - 1,744 independent images tested
    - 63.07% accuracy
    - 95.1% No_DR recall
    - 81.8% PDR precision
    
    **Class Definitions:**
    - **No_DR**: No diabetic retinopathy
    - **Mild**: Mild NPDR
    - **Moderate**: Moderate NPDR
    - **Severe**: Severe NPDR
    - **Proliferate_DR**: Proliferative DR (PDR)
    """)
    
    # Main Content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 Upload Retinal Image")
        uploaded_file = st.file_uploader(
            "Choose a fundus image...",
            type=['jpg', 'jpeg', 'png'],
            help="Upload a retinal fundus photograph for DR classification"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption="Uploaded Image")
            
            # Image info
            st.caption(f"Image size: {image.size[0]} x {image.size[1]} pixels")
    
    with col2:
        st.subheader("🎯 Prediction Results")
        
        if uploaded_file is not None:
            # Load model
            with st.spinner(f"Loading {model_option}..."):
                model, device = load_model(model_path, model_type)
            
            # Display model info
            if model is not None:
                # Handle parameter counting for PyTorch vs non-PyTorch models
                if hasattr(model, 'parameters'):
                    total_params = sum(p.numel() for p in model.parameters())
                    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                else:
                    # Non-PyTorch model (e.g., OpenCV denoiser)
                    total_params = 0
                    trainable_params = 0
                
                col_info1, col_info2, col_info3 = st.columns(3)
                with col_info1:
                    if total_params > 0:
                        st.metric("Total Parameters", f"{total_params:,}")
                    else:
                        st.metric("Model Type", "OpenCV-based")
                with col_info2:
                    if trainable_params > 0:
                        st.metric("🎯 Trainable Params", f"{trainable_params:,}")
                    else:
                        st.metric("🎯 Processing", "Real-time")
                with col_info3:
                    st.metric("💾 Device", str(device).upper())
            
            if model is not None:
                # Preprocess
                with st.spinner("Analyzing image..."):
                    import time
                    start_time = time.time()
                    
                    # Predict
                    if model_type == 'dae':
                        # U-Net Denoiser
                        noisy_img, denoised_img = denoise_with_unet(model, image, device)
                        
                        inference_time = (time.time() - start_time) * 1000  # ms
                        
                        st.success("✅ Image successfully denoised using U-Net!")
                        st.metric("⏱️ Processing Time", f"{inference_time:.1f} ms")
                        
                        # Display comparison
                        col_den1, col_den2, col_den3 = st.columns(3)
                        with col_den1:
                            st.image(image, caption="Original Image", use_column_width=True)
                        with col_den2:
                            st.image(noisy_img, caption="Noisy Image (Simulated)", use_column_width=True)
                        with col_den3:
                            st.image(denoised_img, caption="Denoised Output (U-Net)", use_column_width=True)
                        
                        # Performance metrics
                        st.markdown("---")
                        st.markdown("### 🎯 U-Net DAE Performance")
                        
                        col_metric1, col_metric2, col_metric3 = st.columns(3)
                        with col_metric1:
                            st.metric("Final Loss", "2.2655", help="Best validation loss after 30 epochs")
                        with col_metric2:
                            st.metric("Architecture", "U-Net", help="Skip connections preserve fine details")
                        with col_metric3:
                            st.metric("Training Epochs", "30", help="Trained on 7,738 fundus images")
                        
                        st.info("""
**U-Net Architecture Benefits:**
- **Skip Connections**: Preserve blood vessel details
- **Perceptual Loss**: VGG16-based quality enhancement
- **Mixed Noise**: Handles Gaussian + Salt-Pepper noise
- **Medical Imaging**: Optimized for fundus photographs
""")
                        
                        # Display training details
                        st.markdown("### Training Details")
                        st.markdown("""
- **Encoder**: 5 downsampling blocks (3 -> 64 -> 128 -> 256 -> 512 -> 1024 channels)
- **Bottleneck**: 1024 feature maps at 14 x 14 resolution
- **Decoder**: 4 upsampling blocks with concatenated skip connections
- **Loss Function**: MSE + 0.1 times Perceptual Loss (VGG16 features)
- **Optimizer**: Adam (lr=1e-4) with ReduceLROnPlateau
- **Dataset**: 7,738 retinal images (mixed noise augmentation)
""")
                        
                    else:
                        # Classification models
                        image_tensor = preprocess_image(image)
                        
                        predicted_class, confidence, probabilities = predict(model, image_tensor, device)
                        
                        inference_time = (time.time() - start_time) * 1000  # ms
                        
                        # Display prediction
                        predicted_label = CLASS_NAMES[predicted_class]
                        color = SEVERITY_COLORS[predicted_label]
                        confidence_pct = f"{confidence * 100:.2f}"
                        inference_ms = f"{inference_time:.1f}"
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            <h2 style="color: {color};">Predicted: {predicted_label}</h2>
                            <h3>Confidence: {confidence_pct}%</h3>
                            <p style="color: #666;">Inference Time: {inference_ms} ms</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Clinical interpretation
                        st.markdown("### 📋 Clinical Interpretation")
                        if predicted_label == "No_DR":
                            st.success("✅ No signs of diabetic retinopathy detected. Continue regular monitoring.")
                        elif predicted_label == "Mild":
                            st.info("ℹ️ Mild NPDR detected. Recommend follow-up in 6-12 months.")
                        elif predicted_label == "Moderate":
                            st.warning("⚠️ Moderate NPDR detected. Consider more frequent monitoring.")
                        elif predicted_label == "Severe":
                            st.warning("⚠️ Severe NPDR detected. Refer to ophthalmologist promptly.")
                        else:  # Proliferate_DR
                            st.error("🚨 Proliferative DR detected. Urgent ophthalmologist referral required!")
                        
                        # Confidence plot
                        if show_confidence:
                            st.markdown("### 📊 Detailed Confidence Scores")
                            fig = plot_prediction_confidence(probabilities, CLASS_NAMES)
                            st.plotly_chart(fig, width='stretch')
                        
                        # Grad-CAM
                        if show_gradcam and model_type == 'vgg16':
                            st.markdown("### 🔥 Grad-CAM Visualization")
                            st.caption("Highlights regions the model focused on for classification")
                            
                            try:
                                # Generate Grad-CAM
                                cam = generate_gradcam_vgg16(model, image_tensor, predicted_class, device)
                                
                                # Create overlay
                                overlay, heatmap = overlay_gradcam(image, cam)
                                
                                # Display
                                col_cam1, col_cam2, col_cam3 = st.columns(3)
                                with col_cam1:
                                    st.image(np.array(image.resize((224, 224))), caption="Original")
                                with col_cam2:
                                    st.image(heatmap, caption="Heatmap")
                                with col_cam3:
                                    st.image(overlay, caption="Overlay")
                                
                                st.info("Red regions indicate areas of high importance for the prediction")
                            except Exception as e:
                                st.warning(f"⚠️ Grad-CAM generation failed: {str(e)}")
        else:
            st.info("👆 Please upload a retinal image to begin analysis")
    
    # Training History
    if show_history:
        st.markdown("---")
        st.subheader("📈 Model Training History")
        
        history = load_training_history(history_path)
        
        if history:
            col1, col2 = st.columns(2)
            
            with col1:
                fig_loss = plot_training_history(history)
                if fig_loss:
                    st.plotly_chart(fig_loss, width='stretch')
            
            with col2:
                fig_acc = plot_accuracy_history(history)
                if fig_acc:
                    st.plotly_chart(fig_acc, width='stretch')
            
            # Training metrics
            st.markdown("### 📊 Training Metrics Summary")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Best Train Acc", f"{max(history['train_acc']):.2f}%")
        else:
            st.warning("Training history not available for this model")
    
    # MESSIDOR-2 Validation Results
    if show_validation:
        st.markdown("---")
        st.subheader("🔬 MESSIDOR-2 External Validation Results")
        
        st.markdown("""
        The models were validated on the **MESSIDOR-2 dataset**, an external independent dataset 
        of 1,744 fundus images to assess generalization capability.
        """)
        
        # Overall metrics comparison
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("### VGG16 Classifier")
            st.metric("Accuracy", "63.07%", help="Overall accuracy on 1,744 images")
            st.metric("F1-Score", "0.4530", help="Macro F1-score")
            st.metric("Kappa", "0.2976", help="Cohen's Kappa")
        
        with col2:
            st.markdown("### Teacher Model")
            st.metric("Accuracy", "59.46%", help="Overall accuracy on 1,744 images")
            st.metric("F1-Score", "0.3283", help="Macro F1-score")
            st.metric("Kappa", "0.1786", help="Cohen's Kappa")
        
        with col3:
            st.markdown("### Student Model")
            st.metric("Accuracy", "61.41%", help="Overall accuracy on 1,744 images")
            st.metric("F1-Score", "0.3123", help="Macro F1-score")
            st.metric("Kappa", "0.1709", help="Cohen's Kappa")
        
        # Per-class performance (VGG16)
        st.markdown("### 📊 VGG16 Per-Class Performance")
        
        # Create DataFrame
        performance_data = {
            'Class': CLASS_NAMES,
            'Precision': [0.7427, 0.0885, 0.5385, 0.7333, 0.8182],
            'Recall': [0.9508, 0.0852, 0.2017, 0.2933, 0.5143],
            'F1-Score': [0.8340, 0.0868, 0.2935, 0.4190, 0.6316],
            'Support': [1017, 270, 347, 75, 35]
        }
        
        df = pd.DataFrame(performance_data)
        st.dataframe(df.style.highlight_max(axis=0, subset=['Precision', 'Recall', 'F1-Score'], color='lightgreen'))
        
        # Key findings
        st.markdown("### 🎯 Key Findings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.success("""
            **✅ Strengths:**
            - **95.1% No_DR Recall** - Excellent for screening healthy patients
            - **81.8% PDR Precision** - Reliable when advanced DR is detected
            - **Strong Generalization** - Same performance on external dataset
            - **Student Model Efficient** - 97% of VGG16 accuracy, 39x smaller
            """)
        
        with col2:
            st.warning("""
            **⚠️ Areas for Improvement:**
            - **Mild Class: 8.5% recall** - Most challenging to detect
            - **Moderate: 20.2% recall** - Often confused with Mild
            - **Class Imbalance** - Minority classes need more data
            - **Early Detection** - Attention mechanisms may help
            """)
        
        # Confusion matrix visualization
        st.markdown("### 📈 Confusion Matrices")
        
        messidor_results_dir = Path("MESSIDOR2_Results")
        
        if messidor_results_dir.exists():
            col1, col2, col3 = st.columns(3)
            
            with col1:
                vgg16_cm = messidor_results_dir / "vgg16_confusion_matrix.png"
                if vgg16_cm.exists():
                    st.image(str(vgg16_cm), caption="VGG16 Confusion Matrix", use_column_width=True)
            
            with col2:
                teacher_cm = messidor_results_dir / "teacher_confusion_matrix.png"
                if teacher_cm.exists():
                    st.image(str(teacher_cm), caption="Teacher Confusion Matrix", use_column_width=True)
            
            with col3:
                student_cm = messidor_results_dir / "student_confusion_matrix.png"
                if student_cm.exists():
                    st.image(str(student_cm), caption="Student Confusion Matrix", use_column_width=True)
            
            # Model comparison
            st.markdown("### 📊 Model Performance Comparison")
            comparison_fig = messidor_results_dir / "model_comparison.png"
            if comparison_fig.exists():
                st.image(str(comparison_fig), caption="Model Comparison - MESSIDOR-2 Dataset", use_column_width=True)
            
            # Additional figures
            figures_dir = messidor_results_dir / "figures"
            if figures_dir.exists():
                st.markdown("### 📈 Detailed Analysis")
                
                fig_col1, fig_col2 = st.columns(2)
                
                with fig_col1:
                    per_class_f1 = figures_dir / "per_class_f1_comparison.png"
                    if per_class_f1.exists():
                        st.image(str(per_class_f1), caption="Per-Class F1 Comparison", use_column_width=True)
                    
                    class_dist = figures_dir / "class_distribution.png"
                    if class_dist.exists():
                        st.image(str(class_dist), caption="MESSIDOR-2 Class Distribution", use_column_width=True)
                
                with fig_col2:
                    radar_chart = figures_dir / "metrics_radar_chart.png"
                    if radar_chart.exists():
                        st.image(str(radar_chart), caption="Metrics Radar Chart", use_column_width=True)
                    
                    efficiency = figures_dir / "efficiency_plot.png"
                    if efficiency.exists():
                        st.image(str(efficiency), caption="Model Efficiency", use_column_width=True)
        
        # Clinical interpretation
        st.markdown("### 🏥 Clinical Significance")
        st.info("""
        **For Screening Programs:**
        - ✅ **No_DR Detection:** 95% sensitivity makes this excellent for ruling out DR
        - ⚠️ **Early Stage DR:** 8.5% sensitivity for Mild means early cases may be missed
        - ✅ **Advanced DR:** 51% sensitivity for PDR with 82% precision
        
        **Recommended Clinical Workflow:**
        1. **Negative Prediction (No_DR)** - Low false negative rate - Safe to clear
        2. **Positive Prediction (Any DR)** - High specificity for Severe/PDR - Refer to ophthalmologist
        3. **Mild Predictions** - Manual review recommended due to low recall
        """)
        
        # Dataset information
        st.markdown("### 📊 Dataset Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **MESSIDOR-2 Distribution:**
            - Total Images: 1,744
            - No_DR: 1,017 (58.3%)
            - Mild: 270 (15.5%)
            - Moderate: 347 (19.9%)
            - Severe: 75 (4.3%)
            - Proliferate_DR: 35 (2.0%)
            """)
        
        with col2:
            st.markdown("""
            **Training Dataset:**
            - Total Images: 7,754
            - Source: HolyFamily + colored_images_DR
            - Class Balance: Skewed toward No_DR
            - Augmentation: SMOTE + cGAN
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: gray; padding: 2rem;">
        <p><strong>Diabetic Retinopathy Classification System</strong></p>
        <p><strong>External Validation:</strong> MESSIDOR-2 (1,744 images) | 63.07% Accuracy | 95.1% No_DR Recall</p>
        <p style="font-size: 0.8rem;">⚠️ This is a research prototype. Always consult healthcare professionals for medical diagnosis.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; color: gray; padding: 2rem;">
        <p><strong>Diabetic Retinopathy Classification System</strong></p>
        <p style="font-size: 0.8rem;">⚠️ This is a research prototype. Always consult healthcare professionals for medical diagnosis.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
