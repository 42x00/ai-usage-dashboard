# Deployment Instructions for Streamlit Cloud

## 📋 Prerequisites

1. A GitHub account
2. A Streamlit Cloud account (free at https://streamlit.io/cloud)

## 🚀 Step-by-Step Deployment

### 1. Upload to GitHub

1. Create a new repository on GitHub
2. Upload all files from this folder to the repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit - AI Model Usage Dashboard"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git push -u origin main
   ```

### 2. Deploy on Streamlit Cloud

1. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud)
2. Sign in with your GitHub account
3. Click "New app"
4. Fill in the deployment settings:
   - **Repository**: Select your repository
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Click "Deploy"

### 3. Wait for Deployment

- The initial deployment takes 2-5 minutes
- Streamlit Cloud will:
  - Install all dependencies from `requirements.txt`
  - Load the precomputed data files
  - Start your app

### 4. Access Your Dashboard

- Once deployed, you'll get a URL like: `https://your-app-name.streamlit.app`
- Share this URL with others to access your dashboard

## 📁 Files Included

| File | Purpose | Size |
|------|---------|------|
| `app.py` | Main dashboard application | 24 KB |
| `precomputed_data.pkl` | Complete dataset | 2.1 MB |
| `daily_tokens.parquet` | Token usage time series | 388 KB |
| `daily_revenue.parquet` | Revenue calculations | 124 KB |
| `requirements.txt` | Python dependencies | 77 B |
| `README.md` | Documentation | 3.2 KB |
| `.streamlit/config.toml` | Streamlit configuration | 1.0 KB |
| `.gitignore` | Git ignore rules | 358 B |
| `.python-version` | Python version spec | 5 B |

**Total size: ~2.6 MB** (well within GitHub and Streamlit Cloud limits)

## 🔧 Configuration Options

### Custom Domain (Optional)
You can set a custom domain in Streamlit Cloud settings after deployment.

### Environment Variables (If Needed)
Add any secrets/environment variables in Streamlit Cloud:
1. Go to your app settings
2. Click "Secrets"
3. Add variables in TOML format

### Resource Limits
Free tier includes:
- 1 GB RAM
- 1 GB storage
- Unlimited public apps

## 🐛 Troubleshooting

### If the app doesn't start:
1. Check the logs in Streamlit Cloud dashboard
2. Ensure all files were uploaded correctly
3. Verify Python version compatibility (3.11 recommended)

### If data doesn't load:
1. Ensure `.pkl` and `.parquet` files were uploaded
2. Check file paths are relative (not absolute)
3. Verify file permissions

### Performance issues:
1. The app uses precomputed data for fast loading
2. If slow, consider upgrading to Streamlit Cloud paid tier

## 📊 Data Updates

To update the data:
1. Run the precomputation script locally with new data
2. Replace the `.pkl` and `.parquet` files
3. Commit and push to GitHub
4. Streamlit Cloud will automatically redeploy

## 🔒 Security Notes

- The app contains aggregated usage data only
- No sensitive information is included
- All data is read-only
- Consider making the repo private if needed

## 📧 Support

For Streamlit Cloud issues: https://docs.streamlit.io/
For app-specific issues: Open an issue on your GitHub repository

## ✅ Checklist Before Deployment

- [ ] All files are in the repository
- [ ] `requirements.txt` includes all dependencies
- [ ] Data files are under 100 MB each (GitHub limit)
- [ ] Python version specified in `.python-version`
- [ ] README.md describes the project
- [ ] No hardcoded paths in `app.py`
- [ ] No sensitive data in the files

Good luck with your deployment! 🚀
