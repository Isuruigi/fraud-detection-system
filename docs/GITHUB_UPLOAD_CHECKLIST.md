# Pre-GitHub Upload Security Checklist

**Before uploading to GitHub, verify these items:**

## ✅ Personal Data Removed

- [ ] No Kaggle API credentials in repository
  - Kaggle credentials should only be in `~/.kaggle/kaggle.json` (outside repo)
  - `.gitignore` excludes `.kaggle/` and `kaggle.json`

- [ ] No API keys or tokens in code
  - Check all `.py`, `.md`, `.json` files
  - Use `.env.example` for templates, never `.env`

- [ ] No personal information in code comments
  - Remove full names, emails, phone numbers
  - GitHub username is OK

- [ ] No sensitive paths
  - Use relative paths only
  - No `C:\Users\YourName\...` in code

## ✅ Large Files Handled

- [ ] Raw data files excluded (`data/raw/*.csv`)
- [ ] Processed data excluded (`data/processed/*.parquet`)
- [ ] Model files excluded (`artifacts/models/*.pkl`)
- [ ] MLflow runs excluded (`mlruns/`)
- [ ] Virtual environment excluded (`venv/`)

## ✅ Documentation Updated

- [ ] README.md has setup instructions
- [ ] No personal notes in public docs
- [ ] GitHub repo URL updated (if applicable)

## ✅ Git Configuration

Before first commit:
```powershell
# Set user (use GitHub username/email)
git config user.name "Isuruigi"
git config user.email "your-email@example.com"  # Replace with your actual email

# Verify no cached credentials
git credential-cache exit 2>$null
```

## 📝 Safe Upload Commands

```powershell
# 1. Initialize repo (if not done)
cd "d:\Zuu crew\Projects\Hackathon project\fraud-detection-system"
git init

# 2. Create GitHub repo first (on github.com)
# - Go to github.com → New Repository
# - Name: fraud-detection-system
# - Public or Private
# - Do NOT initialize with README (we have one)

# 3. Add remote
git remote add origin https://github.com/Isuruigi/fraud-detection-system.git

# 4. Check what will be committed
git status
git add .
git status

# Review files - Make sure NO sensitive data!

# 5. Commit
git commit -m "Initial commit: Complete fraud detection system with ML pipeline, testing, and documentation"

# 6. Push
git push -u origin main
# Or if it's 'master' branch:
# git push -u origin master
```

## ⚠️ CRITICAL CHECKS

**DO NOT COMMIT if you find:**
- ❌ `kaggle.json` file
- ❌ `.env` file with real credentials
- ❌ Large CSV files (>100MB)
- ❌ Personal email/name in comments
- ❌ Sensitive file paths

**Safe to commit:**
- ✅ Source code (`.py` files)
- ✅ Tests (`tests/`)
- ✅ Documentation (`docs/`, `README.md`)
- ✅ Config templates (`.env.example`)
- ✅ Docker configs
- ✅ Requirements (`requirements.txt`)
- ✅ Notebooks (`notebooks/README.md`)
- ✅ Small sample data (optional, <1MB)

## 🔍 Final Verification

```powershell
# Check repository size before push
git count-objects -vH

# Should be < 50MB

# List all files that will be committed
git ls-files

# Review output - should NOT include:
# - venv/, mlruns/, data/raw/
# - .env, kaggle.json, credentials
```

## 📦 After Upload

1. **Add Repo Description** on GitHub
2. **Add Topics/Tags**: machine-learning, fraud-detection, mlflow, xgboost
3. **Enable Issues** (if you want feedback)
4. **Add License** (MIT recommended for portfolio)
5. **Update README** with repo link

## ✨ Clean Repository Benefits

- ✅ Fast cloning
- ✅ No security risks
- ✅ Professional presentation
- ✅ Easy to share
- ✅ GitHub Actions ready

---

**Status**: Review completed, safe to upload ✅
