import streamlit as st
import pickle
import os
import PyPDF2
import plotly.express as px
import pandas as pd
from dotenv import load_dotenv

from train_model import clean_resume_text
import gemini_helper

# Configuration
st.set_page_config(page_title="ResumeIQ v2.0 - AI Classifier", page_icon="📄", layout="wide")
load_dotenv(override=True)

@st.cache_resource
def load_models():
    try:
        with open('knn_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Model files not found. Please run `python train_model.py` first.")
        return None, None

def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text

def main():
    st.title("📄 ResumeIQ v2.0 - Advanced AI Classifier")
    st.markdown("Upload your resume and get ATS scoring, skill visualizations, and interview prep powered by Google Gemini AI.")
    
    # Sidebar
    st.sidebar.title("Configuration")
    api_key_check = "✅ Configured" if os.getenv("GEMINI_API_KEY") else "❌ Missing GEMINI_API_KEY"
    st.sidebar.info(f"Gemini API: {api_key_check}")
    
    st.sidebar.markdown("---")
    job_description = st.sidebar.text_area("Target Job Description (Optional)", height=250, placeholder="Paste the job description here for ATS matching...")
    
    uploaded_file = st.file_uploader("Upload Resume (PDF or TXT)", type=['pdf', 'txt'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.type == "application/pdf":
                resume_text = extract_text_from_pdf(uploaded_file)
            else:
                resume_text = uploaded_file.read().decode('utf-8', errors='ignore')
                
            st.success("Resume uploaded successfully!")
            
            if st.button("Analyze Resume", type="primary"):
                with st.spinner("Analyzing resume and consulting Gemini AI..."):
                    # ML Classification
                    cleaned_text = clean_resume_text(resume_text)
                    model, vectorizer = load_models()
                    if not model or not vectorizer:
                        return
                        
                    vectorized_text = vectorizer.transform([cleaned_text]).toarray()
                    prediction = model.predict(vectorized_text)[0]
                    
                    # Gemini Calls
                    insights = gemini_helper.get_career_insights(resume_text, prediction)
                    skills = gemini_helper.extract_skills(resume_text)
                    questions = gemini_helper.generate_interview_questions(resume_text, prediction)
                    structure = gemini_helper.check_resume_structure(resume_text)
                    
                    ats_data = {}
                    if job_description:
                        ats_data = gemini_helper.get_ats_score(resume_text, job_description)
                        
                    # Save results in session state so tabs don't rerun
                    st.session_state['results'] = {
                        'prediction': prediction,
                        'insights': insights,
                        'skills': skills,
                        'questions': questions,
                        'structure': structure,
                        'ats_data': ats_data
                    }
                    
        except Exception as e:
            st.error(f"An error occurred during analysis: {e}")
            
    # Display Results if they exist
    if 'results' in st.session_state:
        res = st.session_state['results']
        
        st.markdown("---")
        st.header(f"🎯 Predicted Category: **{res['prediction']}**")
        
        # Tabs for UI
        tab1, tab2, tab3, tab4 = st.tabs(["💡 Career Insights", "📊 Skills & ATS Match", "📝 Interview Prep", "📄 Structure Check"])
        
        with tab1:
            st.subheader("Personalized AI Feedback")
            st.write(res['insights'])
            
        with tab2:
            col1, col2 = st.columns([1, 1])
            with col1:
                st.subheader("Extracted Skills")
                if res['skills'] and isinstance(res['skills'], list):
                    # Create a simple Radar/Polar chart if skills exist
                    df_skills = pd.DataFrame(dict(
                        Skill=res['skills'],
                        Proficiency=[100]*len(res['skills']) # Dummy value just to draw radar
                    ))
                    fig = px.line_polar(df_skills, r='Proficiency', theta='Skill', line_close=True, markers=True, 
                                        color_discrete_sequence=['#00CC96'])
                    fig.update_layout(polar=dict(radialaxis=dict(visible=False)))
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.write("No skills extracted.")
                    
            with col2:
                st.subheader("ATS Match Score")
                if 'score' in res['ats_data']:
                    score = res['ats_data']['score']
                    st.metric(label="Match Percentage", value=f"{score}%")
                    st.write("**Reasoning:**", res['ats_data'].get('reasoning', ''))
                else:
                    st.info("Paste a Job Description in the sidebar and re-analyze to get an ATS Match score.")
                    
        with tab3:
            st.subheader(f"Interview Questions for {res['prediction']}")
            if isinstance(res['questions'], list):
                for idx, q in enumerate(res['questions'], 1):
                    st.markdown(f"**Q{idx}.** {q}")
            else:
                st.write(res['questions'])
                
        with tab4:
            st.subheader("Resume Formatting Analysis")
            st.write(res['structure'])
            
        st.markdown("---")
        
        # Create a simple text report
        report_text = f"ResumeIQ Analysis Report\n"
        report_text += f"========================\n\n"
        report_text += f"Predicted Category: {res['prediction']}\n\n"
        
        if 'score' in res['ats_data']:
            report_text += f"ATS Match Score: {res['ats_data']['score']}/100\n"
            report_text += f"Reasoning: {res['ats_data'].get('reasoning', '')}\n\n"
            
        report_text += f"Career Insights:\n{res['insights']}\n\n"
        report_text += f"Structure Check:\n{res['structure']}\n\n"
        
        report_text += "Interview Questions:\n"
        if isinstance(res['questions'], list):
            for idx, q in enumerate(res['questions'], 1):
                report_text += f"{idx}. {q}\n"
        else:
            report_text += f"{res['questions']}\n"
            
        st.download_button(
            label="📥 Download Analysis Report (TXT)",
            data=report_text,
            file_name="ResumeIQ_Report.txt",
            mime="text/plain"
        )

if __name__ == '__main__':
    main()
