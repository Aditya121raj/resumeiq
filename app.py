"""
app.py
======
ResumeIQ v2.0 — SaaS-style Streamlit UI
Dark theme · Orange gradient accents · One API call per analysis
"""

import streamlit as st
import pickle
import os
import PyPDF2
import plotly.graph_objects as go
import pandas as pd
from dotenv import load_dotenv

from train_model import clean_resume_text
import gemini_helper

# ---------------------------------------------------------------------------
# Page config (MUST be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResumeIQ AI — Smart Resume Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Global CSS — Dark SaaS theme
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
/* ── Base ──────────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0E1117;
    color: #F0F2F6;
}

/* ── Hide default Streamlit chrome ─────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Scrollbar ─────────────────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #1A1D27; }
::-webkit-scrollbar-thumb { background: #FF6B00; border-radius: 3px; }

/* ── Hero section ──────────────────────────────────────────────────── */
.hero-container {
    background: linear-gradient(135deg, #1A1D27 0%, #12141E 60%, #1C1008 100%);
    border: 1px solid rgba(255,107,0,0.15);
    border-radius: 20px;
    padding: 64px 40px 56px;
    text-align: center;
    margin-bottom: 40px;
    position: relative;
    overflow: hidden;
}
.hero-container::before {
    content: "";
    position: absolute;
    top: -80px; left: 50%;
    transform: translateX(-50%);
    width: 600px; height: 300px;
    background: radial-gradient(ellipse, rgba(255,107,0,0.18) 0%, transparent 70%);
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,107,0,0.12);
    border: 1px solid rgba(255,107,0,0.35);
    color: #FF8C42;
    border-radius: 50px;
    padding: 6px 18px;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 22px;
}
.hero-title {
    font-size: clamp(36px, 5vw, 62px);
    font-weight: 800;
    background: linear-gradient(90deg, #FFFFFF 30%, #FF8C42 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 16px;
}
.hero-subtitle {
    font-size: 18px;
    color: rgba(240,242,246,0.6);
    font-weight: 400;
    max-width: 560px;
    margin: 0 auto 12px;
    line-height: 1.6;
}
.hero-byline {
    font-size: 13px;
    color: rgba(240,242,246,0.35);
    margin-top: 18px;
    letter-spacing: 0.5px;
}
.hero-byline a {
    color: #FF8C42;
    text-decoration: none;
    font-weight: 500;
}
.hero-byline a:hover { text-decoration: underline; }
/* ── Sidebar developer card ─────────────────────────────────────────── */
.dev-card {
    background: rgba(255,107,0,0.05);
    border: 1px solid rgba(255,107,0,0.15);
    border-radius: 12px;
    padding: 16px;
    margin-top: 24px;
}
.dev-card-title {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: rgba(255,140,66,0.7);
    margin-bottom: 12px;
}
.dev-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: rgba(240,242,246,0.6);
    margin-bottom: 7px;
    line-height: 1.4;
}
.dev-row a { color: #FF8C42; text-decoration: none; }
.dev-row a:hover { text-decoration: underline; }
/* ── Footer ─────────────────────────────────────────────────────────── */
.app-footer {
    text-align: center;
    padding: 32px 0 16px;
    font-size: 12px;
    color: rgba(240,242,246,0.25);
    border-top: 1px solid rgba(255,255,255,0.05);
    margin-top: 40px;
}
.app-footer a { color: rgba(255,140,66,0.55); text-decoration: none; }
.app-footer a:hover { color: #FF8C42; }
/* ── Analysis tag ───────────────────────────────────────────────────── */
.analysis-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    color: rgba(240,242,246,0.3);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 50px;
    padding: 4px 14px;
    margin-bottom: 18px;
}

/* ── Feature cards ─────────────────────────────────────────────────── */
.feature-card {
    background: #1A1D27;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px;
    padding: 28px 24px;
    transition: border-color .25s ease, transform .25s ease, box-shadow .25s ease;
    height: 100%;
}
.feature-card:hover {
    border-color: rgba(255,107,0,0.45);
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(255,107,0,0.12);
}
.feature-icon {
    font-size: 32px;
    margin-bottom: 14px;
    display: block;
}
.feature-title {
    font-size: 16px;
    font-weight: 700;
    color: #FFFFFF;
    margin-bottom: 8px;
}
.feature-desc {
    font-size: 13px;
    color: rgba(240,242,246,0.5);
    line-height: 1.6;
}

/* ── Upload zone ───────────────────────────────────────────────────── */
.upload-zone {
    background: #1A1D27;
    border: 2px dashed rgba(255,107,0,0.35);
    border-radius: 16px;
    padding: 36px 24px;
    text-align: center;
    margin: 24px 0;
    transition: border-color .2s;
}
.upload-zone:hover { border-color: rgba(255,107,0,0.65); }

/* ── Result cards ──────────────────────────────────────────────────── */
.result-card {
    background: #1A1D27;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 28px 26px;
    margin-bottom: 18px;
}
.result-card-title {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 1px;
    text-transform: uppercase;
    color: #FF8C42;
    margin-bottom: 14px;
}

/* ── Metric pill ───────────────────────────────────────────────────── */
.metric-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: linear-gradient(135deg, #FF6B00, #FF8C42);
    border-radius: 50px;
    padding: 10px 26px;
    font-size: 28px;
    font-weight: 800;
    color: #fff;
    box-shadow: 0 4px 24px rgba(255,107,0,0.35);
}

/* ── Question item ─────────────────────────────────────────────────── */
.q-item {
    display: flex;
    gap: 14px;
    align-items: flex-start;
    padding: 14px 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
}
.q-num {
    background: linear-gradient(135deg, #FF6B00, #FF8C42);
    color: #fff;
    font-size: 11px;
    font-weight: 700;
    border-radius: 6px;
    min-width: 28px;
    height: 28px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.q-text { font-size: 14px; color: rgba(240,242,246,0.85); line-height: 1.5; }

/* ── Skill chip ────────────────────────────────────────────────────── */
.skill-chips { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }
.skill-chip {
    background: rgba(255,107,0,0.1);
    border: 1px solid rgba(255,107,0,0.3);
    color: #FF8C42;
    border-radius: 50px;
    padding: 6px 16px;
    font-size: 13px;
    font-weight: 500;
}

/* ── Category badge ────────────────────────────────────────────────── */
.category-badge {
    display: inline-block;
    background: linear-gradient(135deg, #FF6B00, #FF8C42);
    color: #fff;
    border-radius: 50px;
    padding: 10px 32px;
    font-size: 18px;
    font-weight: 700;
    box-shadow: 0 4px 20px rgba(255,107,0,0.30);
    margin: 12px 0 24px;
}

/* ── Section divider ───────────────────────────────────────────────── */
.section-divider {
    border: none;
    border-top: 1px solid rgba(255,255,255,0.07);
    margin: 32px 0;
}

/* ── Streamlit widget overrides ────────────────────────────────────── */
div[data-testid="stFileUploader"] {
    background: #1A1D27;
    border: 2px dashed rgba(255,107,0,0.35) !important;
    border-radius: 14px;
    padding: 16px;
}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    background: #1A1D27;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(255,255,255,0.07);
}
div[data-testid="stTabs"] [data-baseweb="tab"] {
    border-radius: 9px;
    color: rgba(240,242,246,0.55) !important;
    font-weight: 500;
    font-size: 14px;
    padding: 8px 20px;
}
div[data-testid="stTabs"] [aria-selected="true"] {
    background: linear-gradient(135deg, #FF6B00, #FF8C42) !important;
    color: #fff !important;
    font-weight: 600;
}
div[data-testid="stSidebar"] {
    background: #12141E;
    border-right: 1px solid rgba(255,255,255,0.06);
}
div.stButton > button {
    background: linear-gradient(135deg, #FF6B00, #FF8C42);
    color: #fff;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 15px;
    padding: 12px 32px;
    transition: opacity .2s, transform .15s;
    width: 100%;
}
div.stButton > button:hover { opacity: .88; transform: translateY(-1px); }
div.stButton > button:active { transform: translateY(0); }
div.stButton > button:disabled { opacity: .4; cursor: not-allowed; }
div[data-testid="stTextArea"] textarea {
    background: #1A1D27 !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 10px !important;
    color: #F0F2F6 !important;
    font-size: 13px;
}
div[data-testid="stAlert"] {
    border-radius: 10px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@st.cache_resource
def load_models():
    try:
        with open("knn_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("tfidf_vectorizer.pkl", "rb") as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        return None, None


def extract_text_from_pdf(file) -> str:
    pdf_reader = PyPDF2.PdfReader(file)
    return "".join(page.extract_text() or "" for page in pdf_reader.pages)


def build_radar_chart(skills: list):
    if not skills:
        return None
    fig = go.Figure(
        go.Scatterpolar(
            r=[100] * len(skills),
            theta=skills,
            fill="toself",
            fillcolor="rgba(255,107,0,0.18)",
            line=dict(color="#FF6B00", width=2),
            marker=dict(color="#FF8C42", size=7),
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#1A1D27",
            radialaxis=dict(visible=False, range=[0, 120]),
            angularaxis=dict(
                tickfont=dict(size=12, color="#F0F2F6"),
                linecolor="rgba(255,255,255,0.08)",
            ),
        ),
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        margin=dict(t=20, b=20, l=20, r=20),
        showlegend=False,
        height=320,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> tuple[str, bool]:
    """Render sidebar. Returns (job_description, api_ok)."""
    with st.sidebar:
        st.markdown(
            "<div style='padding:12px 0 24px'>"
            "<span style='font-size:22px;font-weight:800;background:linear-gradient(90deg,#fff,#FF8C42);-webkit-background-clip:text;-webkit-text-fill-color:transparent'>📄 ResumeIQ</span>"
            "<span style='display:block;font-size:11px;color:rgba(240,242,246,0.4);margin-top:4px;letter-spacing:1px'>v2.0 · Powered by Gemini AI</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        # ── Real API status check (cached per session) ──────────────────
        if "api_status" not in st.session_state:
            with st.spinner("Checking API…"):
                api_ok, status_text = gemini_helper.check_api_connection()
            st.session_state["api_status"] = (api_ok, status_text)
        else:
            api_ok, status_text = st.session_state["api_status"]

        status_color = "#22C55E" if api_ok else "#EF4444"
        dot_shadow = "0 0 6px rgba(34,197,94,0.6)" if api_ok else "0 0 6px rgba(239,68,68,0.6)"
        st.markdown(
            f"<div style='background:#1A1D27;border:1px solid rgba(255,255,255,0.07);"
            f"border-radius:10px;padding:12px 16px;margin-bottom:24px;display:flex;"
            f"align-items:center;gap:10px'>"
            f"<span style='width:8px;height:8px;border-radius:50%;background:{status_color};"
            f"box-shadow:{dot_shadow};display:inline-block;flex-shrink:0'></span>"
            f"<span style='font-size:13px;color:rgba(240,242,246,0.75)'>{status_text}</span>"
            f"</div>",
            unsafe_allow_html=True,
        )

        if not api_ok:
            st.warning(
                f"⚠️ {status_text}. Check your `.env` GEMINI_API_KEY.",
                icon="🔑",
            )

        # Recheck button — clears cache so next render retests the API
        if st.button("🔄 Recheck API", key="recheck_api"):
            st.session_state.pop("api_status", None)
            st.rerun()


        st.markdown(
            "<p style='font-size:11px;font-weight:600;letter-spacing:1px;"
            "text-transform:uppercase;color:rgba(240,242,246,0.4);margin-bottom:8px'>"
            "ATS Match (Optional)</p>",
            unsafe_allow_html=True,
        )
        job_desc = st.text_area(
            label="job_description",
            label_visibility="collapsed",
            placeholder="Paste the target job description here to get an ATS match score…",
            height=200,
            key="job_desc_input",
        )

        st.markdown("<hr style='border-color:rgba(255,255,255,0.06);margin:20px 0'>", unsafe_allow_html=True)
        st.markdown(
            "<p style='font-size:11px;color:rgba(240,242,246,0.3);line-height:1.6'>"
            "Upload a PDF or TXT resume, optionally add a job description, "
            "then click <b style='color:#FF8C42'>Analyze Resume</b>.</p>",
            unsafe_allow_html=True,
        )

        # ── Developer card ──────────────────────────────────────────────
        st.markdown(
            "<div class='dev-card'>"
            "<div class='dev-card-title'>Developer</div>"
            "<div class='dev-row'>👨‍💻 <span><b style='color:rgba(240,242,246,0.85)'>Aditya Raj</b></span></div>"
            "<div class='dev-row'>📧 <a href='mailto:adiraj1603@gmail.com'>adiraj1603@gmail.com</a></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    return job_desc, api_ok


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    job_description, api_ok = render_sidebar()

    # ── Hero ──────────────────────────────────────────────────────────────
    st.markdown(
        """
<div class="hero-container">
  <div class="hero-badge">✦ AI-Powered Career Tool</div>
  <div class="hero-title">ResumeIQ AI</div>
  <div class="hero-subtitle">
    Upload your resume and get instant AI analysis — ATS scoring, skill insights,
    interview prep, and more. Powered by Google Gemini.
  </div>
  <div class="hero-byline">
    Built by <b>Aditya Raj</b>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── Feature cards ──────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    cards = [
        ("💡", "Career Insights", "Personalised feedback on strengths and skill gaps for your target role."),
        ("📊", "Skills Radar", "Visual breakdown of your top technical & professional skills."),
        ("🎤", "Interview Prep", "5 tailored interview questions generated from your actual resume."),
        ("🎯", "ATS Scoring", "See how well your resume matches a specific job description."),
    ]
    for col, (icon, title, desc) in zip([c1, c2, c3, c4], cards):
        with col:
            st.markdown(
                f"<div class='feature-card'>"
                f"<span class='feature-icon'>{icon}</span>"
                f"<div class='feature-title'>{title}</div>"
                f"<div class='feature-desc'>{desc}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

    # ── Upload ─────────────────────────────────────────────────────────────
    st.markdown(
        "<p style='font-size:13px;font-weight:600;letter-spacing:1px;"
        "text-transform:uppercase;color:rgba(240,242,246,0.4);margin-bottom:10px'>"
        "Upload Resume</p>",
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        label="upload_resume",
        label_visibility="collapsed",
        type=["pdf", "txt"],
        help="Supports PDF and plain-text (.txt) files.",
    )

    resume_text = ""
    if uploaded_file:
        try:
            if uploaded_file.type == "application/pdf":
                resume_text = extract_text_from_pdf(uploaded_file)
            else:
                resume_text = uploaded_file.read().decode("utf-8", errors="ignore")

            st.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;background:#162014;"
                f"border:1px solid rgba(34,197,94,0.3);border-radius:10px;padding:12px 18px;"
                f"margin:12px 0;font-size:13px;color:#22C55E'>"
                f"✅ <b>{uploaded_file.name}</b> uploaded successfully — ready to analyse."
                f"</div>",
                unsafe_allow_html=True,
            )
        except Exception as e:
            st.error(f"Could not read file: {e}")

    # Disable button if no file OR api not connected
    analyze_disabled = not bool(resume_text) or not api_ok
    if not uploaded_file:
        st.markdown(
            "<p style='font-size:13px;color:rgba(240,242,246,0.35);margin:8px 0 20px'>"
            "👆 Upload a resume above to enable analysis.</p>",
            unsafe_allow_html=True,
        )
    elif not api_ok:
        st.markdown(
            "<p style='font-size:13px;color:#EF4444;margin:8px 0 20px'>"
            "🔴 API not connected — fix your Gemini API key in <code>.env</code> to run analysis.</p>",
            unsafe_allow_html=True,
        )

    col_btn, _ = st.columns([1, 3])
    with col_btn:
        btn_label = "🔍 Analyze Resume" if api_ok else "🔴 API Not Connected"
        analyze_clicked = st.button(
            btn_label,
            disabled=analyze_disabled,
            key="analyze_btn",
        )

    # ── Analysis ───────────────────────────────────────────────────────────
    if analyze_clicked and resume_text:
        with st.spinner("🤖 AI is analyzing your resume — this may take a moment…"):
            try:
                # ML classification
                cleaned_text = clean_resume_text(resume_text)
                model, vectorizer = load_models()
                if model is None or vectorizer is None:
                    st.error("❌ Model files not found. Run `python train_model.py` first.")
                    return

                vectorized = vectorizer.transform([cleaned_text]).toarray()
                prediction = model.predict(vectorized)[0]

                # Single Gemini call
                ai = gemini_helper.get_full_analysis(
                    resume_text=resume_text,
                    predicted_category=prediction,
                    job_description=job_description,
                )

                st.session_state["results"] = {
                    "prediction": prediction,
                    "ai": ai,
                }

            except Exception as e:
                st.error(f"An error occurred: {e}")

    # ── Results ────────────────────────────────────────────────────────────
    if "results" in st.session_state:
        res = st.session_state["results"]
        ai = res["ai"]
        pred = res["prediction"]

        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)

        # AI analysis tag
        st.markdown(
            "<span class='analysis-tag'>🤖 AI Analysis by ResumeIQ &nbsp;·&nbsp; by Aditya Raj</span>",
            unsafe_allow_html=True,
        )

        # Category header
        st.markdown(
            "<p style='font-size:12px;font-weight:600;letter-spacing:1.5px;"
            "text-transform:uppercase;color:rgba(240,242,246,0.4)'>Predicted Category</p>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='category-badge'>🎯 {pred}</div>",
            unsafe_allow_html=True,
        )

        # Tabs
        tab1, tab2, tab3, tab4 = st.tabs(
            ["💡 Career Insights", "📊 Skills & ATS", "🎤 Interview Prep", "📋 Structure Check"]
        )

        # ── Tab 1: Career Insights ─────────────────────────────────────────
        with tab1:
            st.markdown(
                f"<div class='result-card'>"
                f"<div class='result-card-title'>Personalised AI Feedback</div>"
                f"<div style='font-size:14px;line-height:1.75;color:rgba(240,242,246,0.82)'>{ai.get('insights','')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # ── Tab 2: Skills & ATS ────────────────────────────────────────────
        with tab2:
            left, right = st.columns(2, gap="large")

            with left:
                skills = ai.get("skills", [])
                st.markdown(
                    "<div class='result-card'>"
                    "<div class='result-card-title'>Extracted Skills</div>",
                    unsafe_allow_html=True,
                )
                if skills:
                    fig = build_radar_chart(skills)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                    chips_html = "".join(
                        f"<span class='skill-chip'>{s}</span>" for s in skills
                    )
                    st.markdown(
                        f"<div class='skill-chips'>{chips_html}</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("No skills extracted.")
                st.markdown("</div>", unsafe_allow_html=True)

            with right:
                ats = ai.get("ats", {})
                score = ats.get("score", 0)
                reasoning = ats.get("reasoning", "")
                st.markdown(
                    "<div class='result-card'>"
                    "<div class='result-card-title'>ATS Match Score</div>",
                    unsafe_allow_html=True,
                )
                if score > 0:
                    st.markdown(
                        f"<div style='margin:16px 0'><span class='metric-pill'>🎯 {score}%</span></div>",
                        unsafe_allow_html=True,
                    )
                    # Score bar
                    bar_color = "#22C55E" if score >= 70 else "#EAB308" if score >= 45 else "#EF4444"
                    st.markdown(
                        f"<div style='background:rgba(255,255,255,0.07);border-radius:50px;height:8px;overflow:hidden;margin:12px 0 18px'>"
                        f"<div style='width:{score}%;height:100%;background:{bar_color};border-radius:50px;transition:width .6s'></div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<p style='font-size:13px;color:rgba(240,242,246,0.65);line-height:1.6'>{reasoning}</p>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        "<p style='font-size:13px;color:rgba(240,242,246,0.4)'>"
                        "Paste a job description in the sidebar and click <b style='color:#FF8C42'>Analyze Resume</b> again to get your ATS score.</p>",
                        unsafe_allow_html=True,
                    )
                st.markdown("</div>", unsafe_allow_html=True)

        # ── Tab 3: Interview Prep ──────────────────────────────────────────
        with tab3:
            questions = ai.get("questions", [])
            st.markdown(
                f"<div class='result-card'>"
                f"<div class='result-card-title'>Interview Questions for {pred}</div>",
                unsafe_allow_html=True,
            )
            if isinstance(questions, list) and questions:
                qs_html = ""
                for i, q in enumerate(questions, 1):
                    qs_html += (
                        f"<div class='q-item'>"
                        f"<div class='q-num'>Q{i}</div>"
                        f"<div class='q-text'>{q}</div>"
                        f"</div>"
                    )
                st.markdown(qs_html, unsafe_allow_html=True)
            else:
                st.write(questions if questions else "No questions generated.")
            st.markdown("</div>", unsafe_allow_html=True)

        # ── Tab 4: Structure Check ─────────────────────────────────────────
        with tab4:
            st.markdown(
                f"<div class='result-card'>"
                f"<div class='result-card-title'>Resume Structure Analysis</div>"
                f"<div style='font-size:14px;line-height:1.75;color:rgba(240,242,246,0.82)'>{ai.get('structure','')}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # ── Download report ────────────────────────────────────────────────
        st.markdown("<hr class='section-divider'>", unsafe_allow_html=True)
        report_lines = [
            "ResumeIQ v2.0 — Analysis Report",
            "=" * 50,
            f"\nPredicted Category: {pred}",
        ]
        if ats.get("score", 0):
            report_lines += [
                f"\nATS Match Score: {ats['score']}/100",
                f"Reasoning: {ats.get('reasoning','')}",
            ]
        report_lines += [
            f"\n--- Career Insights ---\n{ai.get('insights','')}",
            f"\n--- Skills ---\n{', '.join(ai.get('skills',[]))}",
            f"\n--- Resume Structure ---\n{ai.get('structure','')}",
            "\n--- Interview Questions ---",
        ]
        qs = ai.get("questions", [])
        if isinstance(qs, list):
            report_lines += [f"{i}. {q}" for i, q in enumerate(qs, 1)]
        else:
            report_lines.append(str(qs))

        col_dl, _ = st.columns([1, 3])
        with col_dl:
            st.download_button(
                label="📥 Download Report (TXT)",
                data="\n".join(report_lines),
                file_name="ResumeIQ_Report.txt",
                mime="text/plain",
            )

    # ── Footer ─────────────────────────────────────────────────────────
    st.markdown(
        "<div class='app-footer'>"
        "Made with ❤️ by <b>Aditya Raj</b>"
        " &nbsp;·&nbsp; ResumeIQ v2.0 &nbsp;·&nbsp; Powered by Google Gemini AI"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
