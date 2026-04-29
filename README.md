# 📄 ResumeIQ v2.0 — AI-Powered Resume Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=for-the-badge&logo=streamlit)
![Gemini AI](https://img.shields.io/badge/Google_Gemini-AI-4285F4?style=for-the-badge&logo=google)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An end-to-end AI pipeline that classifies resumes into 25 job categories and provides deep career insights powered by Google Gemini AI.**

[🚀 Features](#-features) • [📸 Screenshots](#-screenshots) • [⚙️ Installation](#️-installation) • [🛠️ Tech Stack](#️-tech-stack) • [📁 Structure](#-project-structure)

</div>

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🤖 **ML Classification** | KNN classifier with TF-IDF vectorization — **98.44% accuracy** |
| 📊 **ATS Score** | Matches resume against job descriptions for match percentage |
| 🧠 **AI Career Insights** | Personalized feedback and career advice via Google Gemini AI |
| 🛠️ **Skills Visualization** | Interactive radar charts for technical and professional skills |
| 🎤 **Interview Prep** | 5 tailored interview questions generated from resume content |
| 📋 **Structure Analysis** | Automated check for resume formatting and essential sections |
| 📥 **Report Export** | Export the complete AI analysis as a professional TXT report |

---

## 📸 Screenshots

### 1. Main Dashboard
![Main UI](https://via.placeholder.com/800x450?text=ResumeIQ+Main+Dashboard)
*Clean, modern SaaS-style interface with real-time API connection monitoring.*

### 2. AI Analysis Results
![Analysis Results](https://via.placeholder.com/800x450?text=ResumeIQ+Analysis+Results)
*Categorized feedback, interactive skills radar, and tailored interview prep.*

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Aditya121raj/ResumeIQ.git
cd ResumeIQ
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux
```

### 3. Install Dependencies & Set Up Key
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 4. Train & Run
```bash
python train_model.py
streamlit run app.py
```

---

## 🧠 Technical Highlights

- **Unified API Pipeline**: Optimized Gemini API usage by consolidating multiple requests into a single, structured JSON call.
- **Robust Model Discovery**: Implemented auto-detection logic to identify available Gemini models (Flash/Pro) based on API key permissions.
- **Hybrid Architecture**: Combines traditional Machine Learning (KNN) for lightning-fast classification with LLMs (Gemini) for deep content analysis.
- **Session-State Caching**: Implemented intelligent caching to prevent redundant API calls for the same resume, optimizing quota usage.

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit (with Custom CSS Injection)
- **AI/LLM**: Google Gemini AI (`gemini-1.5-flash`)
- **Machine Learning**: scikit-learn (KNN + TF-IDF)
- **Data Viz**: Plotly (Radar Charts)
- **PDF Extraction**: PyPDF2

---

## 📁 Project Structure

```
ResumeIQ/
├── app.py                # Main Streamlit UI & Logic
├── gemini_helper.py      # AI Pipeline & Retry Logic
├── train_model.py        # ML Training Script
├── knn_model.pkl         # Trained Classifier
├── tfidf_vectorizer.pkl  # Fitted Vectorizer
├── requirements.txt      # Dependencies
└── .env                  # Environment Variables
```

---

<div align="center">
Developed by <b>Aditya Raj</b> (adiraj1603@gmail.com)
</div>
