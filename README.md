# 📄 ResumeIQ v2.0 — AI-Powered Resume Classifier

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=for-the-badge&logo=streamlit)
![Gemini AI](https://img.shields.io/badge/Google_Gemini-AI-4285F4?style=for-the-badge&logo=google)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**An end-to-end AI pipeline that classifies resumes into 25 job categories and provides deep career insights powered by Google Gemini AI.**

[🚀 Features](#-features) • [📸 Demo](#-demo) • [⚙️ Installation](#️-installation) • [🛠️ Tech Stack](#️-tech-stack) • [📁 Project Structure](#-project-structure)

</div>

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🤖 **ML Classification** | KNN classifier with TF-IDF vectorization — **98.44% accuracy** on 1,000+ resumes |
| 📊 **ATS Score** | Matches your resume against a job description and gives a match percentage |
| 🧠 **AI Career Insights** | Personalized feedback and career advice via Google Gemini AI |
| 🛠️ **Skills Visualization** | Extracts skills and renders an interactive radar chart |
| 🎤 **Interview Prep** | Generates role-specific interview questions tailored to your resume |
| 📋 **Structure Analysis** | Checks resume formatting and completeness |
| 📥 **Report Download** | Download a full analysis report as a TXT file |

---

## 📸 Demo

> Upload any resume (PDF or TXT) → Get instant AI-powered analysis across 5 dimensions.

![ResumeIQ Screenshot](https://via.placeholder.com/900x500?text=ResumeIQ+v2.0+Demo)

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/ResumeIQ.git
cd ResumeIQ
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

```bash
# Copy the example env file
cp .env.example .env
```

Then open `.env` and add your **Google Gemini API key**:

```
GEMINI_API_KEY=your_gemini_api_key_here
```

> 🔑 Get your free Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

### 5. Train the ML Model

```bash
python train_model.py
```

This will generate `knn_model.pkl` and `tfidf_vectorizer.pkl`.

### 6. Run the App

```bash
streamlit run app.py
```

Open your browser at → **http://localhost:8501**

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| **Python 3.10+** | Core language |
| **Streamlit** | Web UI framework |
| **Google Gemini AI** | AI insights, ATS scoring, interview prep |
| **scikit-learn** | KNN classifier + TF-IDF vectorization |
| **Plotly** | Interactive radar charts |
| **PyPDF2** | PDF text extraction |
| **pandas / NumPy** | Data processing |
| **python-dotenv** | Environment variable management |

---

## 📁 Project Structure

```
ResumeIQ/
│
├── app.py                    # Main Streamlit application
├── gemini_helper.py          # Google Gemini AI integration
├── train_model.py            # ML model training script
├── pdf_generator.py          # PDF report generator
│
├── knn_model.pkl             # Trained KNN classifier
├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── UpdatedResumeDataSet.csv  # Training dataset (1000+ resumes)
│
├── .env.example              # Environment variables template
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🎯 How It Works

```
Resume Upload (PDF/TXT)
        ↓
  Text Extraction
        ↓
  TF-IDF Vectorization
        ↓
  KNN Classification → Predicted Job Category
        ↓
  Google Gemini AI (4 parallel analyses)
  ├── Career Insights & Feedback
  ├── Skills Extraction → Radar Chart
  ├── ATS Score vs Job Description
  └── Resume Structure Analysis
        ↓
  Interactive Dashboard + Downloadable Report
```

---

## 📦 Requirements

```
streamlit
google-generativeai
scikit-learn
pandas
numpy
PyPDF2
plotly
python-dotenv
reportlab
```

---

## 🔒 Security Note

- **Never commit your `.env` file** to GitHub.
- The `.gitignore` already excludes `.env` to keep your API key safe.
- Always use `.env.example` as a template for other users.

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

## 📝 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
Made with ❤️ using Python, Streamlit & Google Gemini AI
</div>
