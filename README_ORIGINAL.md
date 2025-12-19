# 🔬 DR Classification System - Demo Package

## 🚀 Quick Start (2 Steps!)

### Windows:
```cmd
1. setup.bat
2. run_app.bat
```

### Linux/Mac:
```bash
chmod +x setup.sh run_app.sh
1. ./setup.sh
2. ./run_app.sh
```

**Open browser:** http://localhost:8501

---

## 📦 What's Included

```
DR_Classification_Demo_Package/
├── setup.bat / setup.sh           ← Run this first!
├── run_app.bat / run_app.sh       ← Run app (basic)
├── run_advanced.bat / run_advanced.sh  ← Run app (advanced)
│
├── app_dr_classification.py       ← Main Streamlit app
├── app_dr_advanced.py             ← Advanced multi-model app
├── requirements.txt               ← Dependencies list
│
├── DR_Classification_Results/     ← Trained models (3)
│   ├── results/best_model.pth     (VGG16 - 63% accuracy)
│   ├── teacher_results/
│   └── student_results/
│
├── MESSIDOR2_Results/             ← Validation results
│   ├── confusion matrices
│   └── figures/ (5 visualizations)
│
├── Notebooks/                     ← Jupyter notebooks (2)
│   ├── kaggle-train-merged-datasets_RUN.ipynb
│   └── retinalitenet-holy-family-color111111.ipynb
│
├── Documentation/                 ← All guides
│   ├── START_HERE.md
│   ├── MESSIDOR2_VALIDATION_COMPLETE.md
│   └── Other .md files
│
└── Sample_Images/                 ← Demo fundus images
```

---

## 🎯 Demo Features

### App #1: Basic (app_dr_classification.py)
- ✅ Single image classification
- ✅ Confidence scores
- ✅ Grad-CAM visualization
- ✅ Training history plots
- ✅ 3 models (VGG16, Teacher, Student)

### App #2: Advanced (app_dr_advanced.py)
- ✅ All features from App #1
- ✅ Batch processing
- ✅ Model comparison charts
- ✅ Export reports (HTML)
- ✅ Performance metrics

---

## 📊 Model Performance

### MESSIDOR-2 Validation (1,744 images):
| Model | Accuracy | Speed | Size |
|-------|----------|-------|------|
| **VGG16** | **63.07%** | 1× | 138M |
| Teacher | 59.46% | 1× | 138M |
| Student | 61.41% | 5× | 3.5M |

### Key Metrics (VGG16):
- **No_DR Detection:** 95.1% recall ✅
- **PDR Precision:** 81.8% ✅
- **F1-Score:** 0.4530
- **Kappa:** 0.2976

---

## 💻 System Requirements

- **Python:** 3.8 or higher
- **RAM:** 8GB minimum
- **Disk:** 10GB free space
- **Internet:** Required for setup only
- **GPU:** Not required (runs on CPU)

---

## 🔧 Troubleshooting

### "Python not found"
1. Install Python from https://www.python.org/
2. Check "Add Python to PATH" during installation
3. Restart terminal

### "Port 8501 already in use"
```bash
# Use different port
streamlit run app_dr_classification.py --server.port 8502
```

### "Module not found"
```bash
# Re-run setup
setup.bat   # Windows
./setup.sh  # Linux/Mac
```

---

## 📝 Running Notebooks

### Start Jupyter:
```bash
# Windows
venv\Scripts\activate
jupyter notebook

# Linux/Mac
source venv/bin/activate
jupyter notebook
```

### Key Notebooks:
1. **kaggle-train-merged-datasets_RUN.ipynb**
   - Complete training pipeline
   - VGG16, DAE, GAN training
   - 160 KB (ready for Kaggle upload)

2. **retinalitenet-holy-family-color111111.ipynb**
   - Advanced architectures
   - Experimental models

---

## 🎬 Demo Workflow

### 5-Minute Demo:
1. **Start app** (`run_app.bat`)
2. **Upload No_DR image** → Show 95% confidence
3. **Upload Moderate DR** → Show disease detection  
4. **Enable Grad-CAM** → Explain AI attention
5. **Switch to Advanced** (`run_advanced.bat`)
6. **Batch upload** → Process 5 images
7. **Model comparison** → VGG16 vs Student

### Key Points to Mention:
- ✅ Validated on 1,744 external images
- ✅ 95% sensitivity for healthy screening
- ✅ 81% precision for severe cases
- ✅ Student model 39× smaller, only 2% accuracy drop

---

## 📚 Documentation

### Essential Files:
- **START_HERE.md** - Detailed getting started
- **MESSIDOR2_VALIDATION_COMPLETE.md** - Full validation report
- **KAGGLE_NOTEBOOK_UPDATE.md** - Training details
- **STREAMLIT_INTEGRATION_GUIDE.md** - Frontend docs

---

## ⚠️ Important Notice

**This is a research prototype for educational purposes.**
- ❌ Not FDA approved
- ❌ Not for clinical diagnosis
- ✅ Always consult healthcare professionals

---

## 🎉 Good Luck with Your Demo!

**Need help?** Check `Documentation/` folder for detailed guides.

**Questions?** See troubleshooting section above.

**Ready?** Run `setup.bat` (Windows) or `./setup.sh` (Linux/Mac)!
