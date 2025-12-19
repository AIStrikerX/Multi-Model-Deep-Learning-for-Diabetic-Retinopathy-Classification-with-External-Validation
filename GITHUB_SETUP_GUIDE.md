# 🚀 GitHub Repository Setup Guide

## Prerequisites

### Install Git (Required)

#### Windows:
1. Download Git from: https://git-scm.com/download/win
2. Run the installer
3. Use default settings (recommended)
4. Restart your terminal/PowerShell

#### Verify Installation:
```bash
git --version
```

---

## 📦 Step-by-Step GitHub Setup

### Step 1: Initialize Git Repository

```bash
cd C:\Users\Strik\Downloads\DR_Classifcation

# Initialize git
git init

# Configure git (first time only)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### Step 2: Rename README Files

```bash
# Rename the comprehensive GitHub README
mv README_GITHUB.md README.md

# Keep the original as backup
mv README.md README_ORIGINAL.md
mv README_GITHUB.md README.md
```

Or using PowerShell:
```powershell
# Backup original README
Rename-Item README.md README_ORIGINAL.md

# Use GitHub README
Rename-Item README_GITHUB.md README.md
```

### Step 3: Create GitHub Repository

1. Go to https://github.com/new
2. Repository name: `DR-Classification-System`
3. Description: `Multi-Model Deep Learning for Diabetic Retinopathy Classification with External Validation`
4. Choose: **Public** or **Private**
5. **DO NOT** check "Initialize with README" (we already have one)
6. Click "Create repository"

### Step 4: Add Files to Git

```bash
# Add all files
git add .

# Check what will be committed
git status

# Commit with message
git commit -m "Initial commit: Multi-model DR classification system with external validation"
```

### Step 5: Connect to GitHub

Replace `yourusername` with your actual GitHub username:

```bash
# Add remote repository
git remote add origin https://github.com/yourusername/DR-Classification-System.git

# Verify remote
git remote -v
```

### Step 6: Push to GitHub

```bash
# Push to main branch
git branch -M main
git push -u origin main
```

If prompted for credentials:
- **Username:** Your GitHub username
- **Password:** Use a Personal Access Token (not your GitHub password)

---

## 🔑 Creating GitHub Personal Access Token (PAT)

Since GitHub requires tokens instead of passwords:

1. Go to: https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Give it a name: "DR Classification Project"
4. Select scopes:
   - ✅ `repo` (all)
   - ✅ `workflow`
5. Click "Generate token"
6. **COPY THE TOKEN** (you won't see it again!)
7. Use this token as your password when pushing

---

## 📋 Complete Setup Commands (Copy-Paste)

```bash
# Navigate to project directory
cd C:\Users\Strik\Downloads\DR_Classifcation

# Initialize git
git init

# Configure git (replace with your details)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Rename README
mv README.md README_ORIGINAL.md
mv README_GITHUB.md README.md

# Add all files
git add .

# Check status
git status

# Commit
git commit -m "Initial commit: Multi-model DR classification system with external validation"

# Add remote (replace yourusername)
git remote add origin https://github.com/yourusername/DR-Classification-System.git

# Push to GitHub
git branch -M main
git push -u origin main
```

---

## 🔄 Alternative: Using GitHub Desktop

If you prefer a GUI:

1. Download GitHub Desktop: https://desktop.github.com/
2. Install and sign in
3. File → Add Local Repository
4. Choose: `C:\Users\Strik\Downloads\DR_Classifcation`
5. Click "Publish repository"
6. Choose name and visibility
7. Click "Publish"

---

## 📁 What Will Be Uploaded

### ✅ Included Files:
- ✅ Source code (`.py` files)
- ✅ Configuration files (`.bat`, `.sh`)
- ✅ Requirements files
- ✅ Documentation (`.md` files)
- ✅ Notebooks (`.ipynb`)
- ✅ Model checkpoints (`.pth` files) - **Note: Large files**
- ✅ Results and figures
- ✅ README.md (comprehensive)
- ✅ LICENSE
- ✅ .gitignore

### ❌ Excluded (via .gitignore):
- ❌ Virtual environment (`venv/`)
- ❌ Python cache (`__pycache__/`)
- ❌ Temporary files
- ❌ OS-specific files
- ❌ Large datasets (CSV, images)

---

## ⚠️ Large Files Warning

Your `.pth` model files are large (100MB+). Options:

### Option 1: Use Git LFS (Recommended for models)
```bash
# Install Git LFS: https://git-lfs.github.com/
git lfs install

# Track large model files
git lfs track "*.pth"
git add .gitattributes
git commit -m "Configure Git LFS for model files"
```

### Option 2: Exclude Models (Store Separately)
Edit `.gitignore` to exclude all `.pth` files:
```
# In .gitignore
*.pth
```

Then host models on:
- Google Drive
- Dropbox
- HuggingFace Model Hub
- GitHub Releases (up to 2GB per file)

### Option 3: Use GitHub Releases
1. Push code without models
2. Go to GitHub repository → Releases
3. Create new release
4. Upload model files as assets

---

## 🔍 Verify Upload

After pushing, check:
1. Go to: https://github.com/yourusername/DR-Classification-System
2. Verify all files are present
3. Check if README displays correctly
4. Test clone: `git clone https://github.com/yourusername/DR-Classification-System.git`

---

## 📝 Future Updates

To update your repository:

```bash
# Make changes to files

# Stage changes
git add .

# Commit with descriptive message
git commit -m "Update: Description of changes"

# Push to GitHub
git push
```

---

## 🆘 Troubleshooting

### "Git not recognized"
- Install Git from https://git-scm.com/
- Restart terminal after installation

### "Permission denied (publickey)"
- Use HTTPS instead of SSH
- Create Personal Access Token
- Use token as password

### "Large file error"
- Install Git LFS
- Or exclude large files
- Or use GitHub Releases

### "Failed to push"
- Check internet connection
- Verify GitHub credentials
- Try: `git pull origin main --rebase` then `git push`

---

## 📞 Need Help?

- **Git Documentation:** https://git-scm.com/doc
- **GitHub Guides:** https://guides.github.com/
- **Git LFS:** https://git-lfs.github.com/

---

## ✅ Success Checklist

- [ ] Git installed and configured
- [ ] README renamed to README.md
- [ ] GitHub repository created
- [ ] Git initialized locally
- [ ] Files added and committed
- [ ] Remote repository connected
- [ ] Code pushed to GitHub
- [ ] Repository visible on GitHub
- [ ] README displays correctly
- [ ] Large files handled (LFS or excluded)

---

**Ready to push? Follow the steps above! 🚀**
