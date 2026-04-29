import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

def get_gemini_model():
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None
    genai.configure(api_key=api_key)
    return genai.GenerativeModel('gemini-flash-latest')

def get_career_insights(resume_text: str, predicted_category: str) -> str:
    model = get_gemini_model()
    if not model:
        return "Gemini API is not configured. Please set GEMINI_API_KEY in your .env file."
        
    prompt = f"""
    You are an expert career counselor. 
    A candidate's resume has been categorized as: {predicted_category}.
    
    Resume Text:
    ---
    {resume_text[:3000]}
    ---
    
    Provide brief, actionable feedback (max 3 short paragraphs):
    1. Acknowledge their strengths.
    2. Identify potential skill gaps for a {predicted_category} role.
    3. Provide a quick tip for improvement.
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error generating insights: {e}"

def get_ats_score(resume_text: str, job_description: str) -> dict:
    model = get_gemini_model()
    if not model:
        return {"score": 0, "reasoning": "Gemini API not configured."}
    
    prompt = f"""
    You are an advanced ATS (Applicant Tracking System).
    Calculate the match score (0-100) between this resume and the job description.
    
    Job Description:
    {job_description[:1500]}
    
    Resume:
    {resume_text[:2500]}
    
    Respond STRICTLY with a JSON object containing two keys: "score" (integer) and "reasoning" (string, max 2 sentences). Do not include any other text or markdown formatting outside the JSON.
    """
    try:
        response = model.generate_content(prompt)
        result_text = response.text.strip()
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        return json.loads(result_text)
    except Exception as e:
        return {"score": 0, "reasoning": f"Error calculating ATS score: {e}"}

def extract_skills(resume_text: str) -> list:
    model = get_gemini_model()
    if not model:
        return []
        
    prompt = f"""
    Extract the top 6 to 8 technical or professional skills from this resume.
    Respond STRICTLY with a JSON list of strings. Example: ["Python", "Machine Learning", "Communication"]
    
    Resume:
    {resume_text[:2500]}
    """
    try:
        response = model.generate_content(prompt)
        result_text = response.text.strip()
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        return json.loads(result_text)
    except Exception as e:
        return []

def generate_interview_questions(resume_text: str, category: str) -> list:
    model = get_gemini_model()
    if not model:
        return ["Gemini API not configured."]
        
    prompt = f"""
    Based on this resume for a {category} role, generate 5 tailored interview questions.
    Include a mix of technical and behavioral questions.
    Respond STRICTLY with a JSON list of strings.
    
    Resume:
    {resume_text[:2500]}
    """
    try:
        response = model.generate_content(prompt)
        result_text = response.text.strip()
        if result_text.startswith('```json'):
            result_text = result_text[7:]
        if result_text.endswith('```'):
            result_text = result_text[:-3]
        return json.loads(result_text)
    except Exception as e:
        return [f"Error generating questions: {e}"]

def check_resume_structure(resume_text: str) -> str:
    model = get_gemini_model()
    if not model:
        return "Gemini API not configured."
        
    prompt = f"""
    Analyze the structure of this resume. Check if it contains standard sections like Contact Info, Education, Experience, and Skills.
    Provide a very brief checklist style feedback on what is missing or well-structured.
    
    Resume:
    {resume_text[:2500]}
    """
    try:
        response = model.generate_content(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error checking structure: {e}"
