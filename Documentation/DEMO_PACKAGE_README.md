# 🔬 DR Classification System - Demo Package

## 📦 Package Contents

This package contains everything needed to run the DR Classification System demo on any computer.

### Folder Structure:
```
DR_Classification_Demo/
├── app_dr_classification.py          # Main Streamlit app
├── app_dr_advanced.py                 # Advanced multi-model app
├── setup.bat                          # Windows setup script
├── setup.sh                           # Linux/Mac setup script
├── run_streamlit_app.bat             # Windows run script
├── run_streamlit_app.sh              # Linux/Mac run script
├── requirements.txt                   # Python dependencies
│
├── DR_Classification_Results/        # Trained models
│   ├── results/
│   │   └── best_model.pth            # VGG16 classifier
│   ├── teacher_results/
│   │   └── best_teacher.pth          # Teacher model
│   └── student_results/
│       └── best_student.pth          # Student model
│
├── MESSIDOR2_Results/                 # Validation results
│   ├── messidor2_results.json
│   ├── confusion matrices (3)
│   └── figures/ (5 visualizations)
│
├── Notebooks/                         # Jupyter notebooks
│   ├── kaggle-train-merged-datasets_RUN.ipynb
│   └── Other training notebooks
│
├── Documentation/                     # All markdown files
│   ├── MESSIDOR2_VALIDATION_COMPLETE.md
│   ├── KAGGLE_NOTEBOOK_UPDATE.md
│   ├── START_HERE.md
│   └── Other guides
│
└── Sample_Images/                     # Demo images
    └── (fundus images for testing)
```

## 🚀 Quick Start

### Windows:
1. **Install Dependencies:**
   ```cmd
   setup.bat
   ```

2. **Run the App:**
   ```cmd
   run_streamlit_app.bat
   ```

3. **Open Browser:**
   - Go to `http://localhost:8501`

### Linux/Mac:
1. **Make scripts executable:**
   ```bash
   chmod +x setup.sh run_streamlit_app.sh
   ```

2. **Install Dependencies:**
   ```bash
   ./setup.sh
   ```

3. **Run the App:**
   ```bash
   ./run_streamlit_app.sh
   ```

4. **Open Browser:**
   - Go to `http://localhost:8501`

## 📋 Prerequisites

- **Python 3.8+** (Download from https://www.python.org/)
- **10 GB free disk space** (for models and dependencies)
- **Internet connection** (for first-time setup only)

## 🎯 Demo Features

### 1. Single Image Classification
- Upload fundus image
- Get DR severity prediction
- View confidence scores
- See Grad-CAM visualization

### 2. Batch Processing
- Upload multiple images
- Process in bulk
- Export results to CSV

### 3. Model Comparison
- Compare VGG16, Teacher, Student models
- Side-by-side performance
- Detailed metrics

## 📊 Available Models

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| **VGG16 Classifier** | 138M | 1× | 63.07% |
| **Teacher Model** | 138M | 1× | 59.46% |
| **Student Model** | 3.5M | 5× | 61.41% |

## 🧪 Test Data

**MESSIDOR-2 Dataset Validation:**
- 1,744 external images tested
- 95% sensitivity for No_DR detection
- 81.8% precision for PDR detection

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
   - DAE, GAN, VGG16 training
   - Ready to run on Kaggle

2. **retinalitenet-holy-family-color111111.ipynb**
   - Advanced architectures
   - Experimental models

## 🔧 Troubleshooting

### Issue: "Python not found"
**Solution:** Install Python 3.8+ and add to PATH

### Issue: "CUDA out of memory"
**Solution:** Models run on CPU by default (no GPU needed)

### Issue: "Module not found"
**Solution:** Run setup script again:
```bash
setup.bat  # Windows
./setup.sh # Linux/Mac
```

### Issue: Port 8501 already in use
**Solution:** Stop other Streamlit apps or use different port:
```bash
streamlit run app_dr_classification.py --server.port 8502
```

## 📊 Performance Notes

- **CPU Mode:** Models run efficiently on CPU (no GPU required)
- **RAM Required:** Minimum 8GB recommended
- **First Run:** May take 1-2 minutes to load models
- **Subsequent Runs:** Much faster (models cached)

## 🎓 Demo Tips

### For Best Results:
1. **Use High-Quality Images:** Clear fundus photographs
2. **Proper Lighting:** Well-illuminated images
3. **Centered Fundus:** Optical disc and macula visible
4. **File Format:** JPG or PNG

### Demo Workflow:
1. Start with **No_DR** sample → Show 95% confidence
2. Upload **Moderate DR** → Show disease detection
3. Enable **Grad-CAM** → Explain AI attention regions
4. Switch to **Batch Mode** → Demo multiple images
5. Show **Model Comparison** → Explain Student vs VGG16

## 📈 Results Summary

### Training Dataset:
- **Total:** 7,754 images
- **Source:** HolyFamily + colored_images_DR (merged)
- **Classes:** No_DR, Mild, Moderate, Severe, PDR

### Validation (MESSIDOR-2):
- **Total:** 1,744 external images
- **VGG16 Accuracy:** 63.07%
- **F1-Score:** 0.4530
- **Kappa:** 0.2976

## 📄 Documentation

### Essential Guides:
- **START_HERE.md** - Quick start guide
- **MESSIDOR2_VALIDATION_COMPLETE.md** - Validation results
- **KAGGLE_NOTEBOOK_UPDATE.md** - Training details
- **STREAMLIT_INTEGRATION_GUIDE.md** - Frontend integration

## 🌐 Online Resources

- **Project Repository:** [Your GitHub URL]
- **Research Paper:** [Your Paper Link]
- **Dataset Sources:**
  - MESSIDOR-2: https://www.adcis.net/en/third-party/messidor2/
  - Kaggle DR: https://www.kaggle.com/c/diabetic-retinopathy-detection

## ⚠️ Important Notes

1. **Research Prototype:** This is for educational/research purposes
2. **Not FDA Approved:** Not for clinical diagnosis
3. **Always Consult Professionals:** Medical decisions require expert review
4. **Privacy:** Do not upload patient-identifiable data

## 🎯 Demo Checklist

Before your presentation:
- [ ] Run setup.bat/setup.sh
- [ ] Test app with sample image
- [ ] Check all models load correctly
- [ ] Prepare 3-5 demo images
- [ ] Review key metrics (63% accuracy, 95% No_DR recall)
- [ ] Familiarize with Grad-CAM visualization
- [ ] Test batch processing mode
- [ ] Check internet connection (not required after setup)

## 🆘 Support

For issues during demo:
1. Check `setup.bat` ran successfully
2. Ensure Python 3.8+ installed
3. Verify all files in correct folders
4. Restart terminal/command prompt
5. Re-run setup script

## 📞 Contact

- **Developer:** [Your Name]
- **Email:** [Your Email]
- **Institution:** [Your University]
- **Date:** December 2025

---

**Good luck with your demo! 🎉**
