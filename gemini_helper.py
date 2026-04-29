"""
gemini_helper.py
================
Unified Gemini AI integration for ResumeIQ v2.0.
- Real API connection validation (not just key-exists check).
- Single API call for all analyses (career insights, skills, interview questions,
  resume structure, ATS score).
- Retry logic on 429 quota errors (waits 30 seconds before retrying).
- Safe JSON parsing with fallback defaults.
- Streamlit-level caching to avoid duplicate API calls.
"""

import os
import json
import time
import hashlib
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv

# Preferred model keywords in priority order
_MODEL_PRIORITY = ["flash", "pro"]


def _resolve_model(api_key: str) -> str | None:
    """
    Use genai.list_models() to discover models the key can access.
    If listing fails or returns nothing, probe gemini-1.5-flash directly.
    """
    genai.configure(api_key=api_key)
    available = []
    try:
        available = [
            m.name
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
    except Exception as e:
        # If listing fails, it might be a permission issue. We'll try a direct probe below.
        pass

    if available:
        # Pick best: prefer gemini-1.5-flash, then any flash, then any pro
        for keyword in ["gemini-1.5-flash", "flash", "gemini-1.5-pro", "pro"]:
            for name in available:
                if keyword in name.lower():
                    return name.replace("models/", "")
        return available[0].replace("models/", "")

    # Direct probe fallback: if listing failed or was empty, try a test call
    for name in ["gemini-1.5-flash", "gemini-pro"]:
        try:
            m = genai.GenerativeModel(name)
            m.generate_content("Hi", generation_config={"max_output_tokens": 5})
            return name
        except Exception:
            continue

    return None


def _get_model() -> genai.GenerativeModel | None:
    """Configure and return the best available Gemini model."""
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    genai.configure(api_key=api_key)
    # Use cached model name if already resolved in this process
    model_name = os.environ.get("_RESUMEIQ_MODEL")
    if not model_name:
        model_name = _resolve_model(api_key)
        if not model_name:
            return None
        os.environ["_RESUMEIQ_MODEL"] = model_name
    return genai.GenerativeModel(model_name)


# ---------------------------------------------------------------------------
# Real API connection check
# ---------------------------------------------------------------------------

def check_api_connection() -> tuple[bool, str]:
    """
    Discover available models to validate the API key.

    Returns:
        (True,  "API Connected")   — key valid, at least one model accessible
        (False, "<reason>")        — key missing, invalid, or quota hit
    """
    load_dotenv(override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not api_key:
        return False, "API Key Missing"
    if api_key == "your_gemini_api_key_here":
        return False, "Placeholder Key — Update .env"

    try:
        genai.configure(api_key=api_key)
        model_name = _resolve_model(api_key)
        if model_name:
            os.environ["_RESUMEIQ_MODEL"] = model_name
            return True, "API Connected"
        
        # If we got here, it means _resolve_model returned None.
        # Let's try one last simple call to get a descriptive error.
        try:
            m = genai.GenerativeModel("gemini-1.5-flash")
            m.generate_content("Hi")
        except Exception as e:
            err = str(e)
            if "API_KEY_INVALID" in err or "API key not valid" in err:
                return False, "API Key Invalid"
            if "429" in err or "quota" in err.lower():
                return False, "Quota Exceeded — Try Later"
            short = err.split("\n")[0][:60]
            return False, f"Error: {short}"
            
        return False, "No Accessible Model Found"
    except Exception as e:
        err = str(e)
        short = err.split("\n")[0][:60]
        return False, f"Error: {short}"



# ---------------------------------------------------------------------------
# Safe JSON parsing
# ---------------------------------------------------------------------------

def _safe_json(text: str, fallback):
    """Strip markdown fences and parse JSON; return fallback on failure."""
    text = text.strip()
    # Remove ```json ... ``` or ``` ... ``` wrappers
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]  # drop first fence line
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        return fallback


# ---------------------------------------------------------------------------
# Cache key helper
# ---------------------------------------------------------------------------

def _make_cache_key(resume_text: str, category: str, job_description: str) -> str:
    """Create a short hash key for Streamlit session-state caching."""
    raw = f"{resume_text[:2000]}|{category}|{job_description[:500]}"
    return hashlib.md5(raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Core analysis function  (ONE API call)
# ---------------------------------------------------------------------------

def get_full_analysis(
    resume_text: str,
    predicted_category: str,
    job_description: str = "",
    max_retries: int = 2,
    retry_wait: int = 30,
) -> dict:
    """
    Call Gemini ONCE and return a structured dict with all analyses.

    Returned structure:
    {
        "insights":  str,
        "skills":    list[str],
        "questions": list[str],
        "structure": str,
        "ats": {
            "score":     int,
            "reasoning": str
        }
    }
    """

    # ---- session-state cache -----------------------------------------------
    cache_key = _make_cache_key(resume_text, predicted_category, job_description)
    if "gemini_cache" not in st.session_state:
        st.session_state["gemini_cache"] = {}

    if cache_key in st.session_state["gemini_cache"]:
        return st.session_state["gemini_cache"][cache_key]

    # ---- fallback defaults --------------------------------------------------
    fallback = {
        "insights": "Could not generate insights.",
        "skills": [],
        "questions": [],
        "structure": "Could not analyse structure.",
        "ats": {"score": 0, "reasoning": "ATS score unavailable."},
    }

    model = _get_model()
    if model is None:
        fallback["insights"] = (
            "⚠️ Gemini API key not found. Please set GEMINI_API_KEY in your .env file."
        )
        return fallback

    # ---- build prompt -------------------------------------------------------
    ats_instruction = (
        f"""
  "ats": {{
    "score": <integer 0-100 matching resume to the job description below>,
    "reasoning": "<2 sentences explaining the score>"
  }}

Job Description:
{job_description[:1500]}
"""
        if job_description.strip()
        else """
  "ats": {
    "score": 0,
    "reasoning": "No job description provided."
  }
"""
    )

    prompt = f"""
You are an expert career coach, ATS system, and technical interviewer.
Analyse the resume below (categorised as **{predicted_category}**) and return ONLY
a single valid JSON object — no markdown, no extra text.

Resume (first 3 000 chars):
---
{resume_text[:3000]}
---

Return this exact JSON schema:
{{
  "insights": "<3 short paragraphs: strengths, skill gaps for {predicted_category}, one improvement tip>",
  "skills": ["<skill1>", "<skill2>", "... up to 8 skills>"],
  "questions": ["<Q1>", "<Q2>", "<Q3>", "<Q4>", "<Q5>"],
  "structure": "<brief checklist-style feedback on resume sections: Contact, Education, Experience, Skills, Summary>",
  {ats_instruction.strip()}
}}

Rules:
- Output ONLY raw JSON. No code fences.
- "skills" must be a JSON array of strings (max 8).
- "questions" must be a JSON array of 5 strings.
- "ats.score" must be an integer.
"""

    # ---- API call with retry ------------------------------------------------
    for attempt in range(1, max_retries + 1):
        try:
            response = model.generate_content(prompt)
            result = _safe_json(response.text, fallback)

            # Validate top-level keys; fill gaps with fallback values
            for key in fallback:
                if key not in result:
                    result[key] = fallback[key]

            # Ensure ats sub-keys exist
            ats = result.get("ats", {})
            if not isinstance(ats, dict):
                result["ats"] = fallback["ats"]
            else:
                result["ats"].setdefault("score", 0)
                result["ats"].setdefault("reasoning", "")

            # Cache and return
            st.session_state["gemini_cache"][cache_key] = result
            return result

        except Exception as e:
            err_str = str(e)
            # 429 quota error → wait and retry
            if "429" in err_str and attempt < max_retries:
                time.sleep(retry_wait)
                continue
            # Any other error → return fallback
            fallback["insights"] = f"⚠️ Gemini API error: {err_str}"
            return fallback

    # Exhausted retries
    fallback["insights"] = "⚠️ Gemini quota limit reached. Please wait and try again."
    return fallback
