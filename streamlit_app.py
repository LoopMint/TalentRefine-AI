import streamlit as st
import requests
import sqlite3
from datetime import datetime
from PyPDF2 import PdfReader
import json

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Agentic AI SaaS", layout="wide")
st.title("🧠 Agentic AI SaaS (Gemini 2.5 / 3.x Ready)")

API_KEY = st.secrets["GEMINI_API_KEY"]

# -----------------------------
# UNIVERSAL GEMINI CALLER
# -----------------------------
def call_ai(prompt, model="models/gemini-2.5-flash"):
    """
    Universal Gemini REST caller.
    Uses v1 API and any valid model from ListModels.
    Falls back safely if a model is unavailable.
    """

    payload = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ]
    }

    # 1️⃣ Primary call (v1, chosen model)
    url = f"https://generativelanguage.googleapis.com/v1/{model}:generateContent?key={API_KEY}"
    res = requests.post(url, json=payload)
    data = res.json()

    # 2️⃣ If model not found or other error → fallback to gemini-2.5-flash
    if "error" in data:
        fallback = "models/gemini-2.5-flash"
        url_fb = f"https://generativelanguage.googleapis.com/v1/{fallback}:generateContent?key={API_KEY}"
        res = requests.post(url_fb, json=payload)
        data = res.json()

    try:
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return json.dumps(data, indent=2)


# -----------------------------
# DATABASE
# -----------------------------
conn = sqlite3.connect("agent_saas.db", check_same_thread=False)
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    resume TEXT,
    job TEXT,
    output TEXT,
    created_at TEXT
)
""")
conn.commit()

# -----------------------------
# PDF LOADER
# -----------------------------
def extract_pdf(file):
    reader = PdfReader(file)
    return "\n".join([p.extract_text() or "" for p in reader.pages])

# -----------------------------
# 🧠 AGENT 1: EXTRACTOR
# -----------------------------
def agent_extractor(resume):
    return call_ai(f"""
You are Agent 1: Resume Extractor.

Convert resume into structured JSON:
{{
  "summary": "",
  "skills": [],
  "experience": [],
  "education": []
}}

Resume:
{resume}
""", model="models/gemini-2.5-flash")

# -----------------------------
# 🧠 AGENT 2: ANALYST
# -----------------------------
def agent_analyst(structured):
    return call_ai(f"""
You are Agent 2: Resume Analyst.

Return JSON:
{{
  "strengths": [],
  "weaknesses": [],
  "ats_score": 0,
  "impact_score": 0
}}

Resume:
{structured}
""", model="models/gemini-2.5-pro")

# -----------------------------
# 🧠 AGENT 3: JOB MATCHER
# -----------------------------
def agent_matcher(structured, job):
    return call_ai(f"""
You are Agent 3: Job Matching Agent.

Return JSON:
{{
  "match_score": 0,
  "matched_skills": [],
  "missing_skills": [],
  "recommendations": []
}}

Resume:
{structured}

Job:
{job}
""", model="models/gemini-2.5-flash")

# -----------------------------
# 🧠 AGENT 4: CAREER STRATEGIST
# -----------------------------
def agent_strategy(structured, analysis, match):
    return call_ai(f"""
You are Agent 4: Career Strategy Agent.

Return JSON:
{{
  "career_plan": "",
  "improvement_steps": [],
  "role_suggestions": []
}}

Resume:
{structured}

Analysis:
{analysis}

Match:
{match}
""", model="models/gemini-2.5-pro")

# -----------------------------
# UI INPUT
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    file = st.file_uploader("Upload Resume PDF")

with col2:
    job_desc = st.text_area("Job Description (optional)", height=200)

resume_text = ""

if file:
    resume_text = extract_pdf(file)
    st.success("Resume loaded")

# -----------------------------
# RUN PIPELINE
# -----------------------------
if st.button("🚀 Run Agentic Analysis"):

    if not resume_text:
        st.error("Upload resume first")
        st.stop()

    with st.spinner("Agents are working..."):

        extracted = agent_extractor(resume_text)
        analysis = agent_analyst(extracted)
        match = agent_matcher(extracted, job_desc) if job_desc else "{}"
        strategy = agent_strategy(extracted, analysis, match)

        result = {
            "extracted": extracted,
            "analysis": analysis,
            "match": match,
            "strategy": strategy
        }

        st.session_state["result"] = result

        # SAVE
        c.execute("""
            INSERT INTO history (resume, job, output, created_at)
            VALUES (?, ?, ?, ?)
        """, (
            resume_text[:2000],
            job_desc,
            json.dumps(result),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        conn.commit()

# -----------------------------
# DISPLAY RESULTS
# -----------------------------
if "result" in st.session_state:

    r = st.session_state["result"]

    tab1, tab2, tab3, tab4 = st.tabs([
        "Extractor", "Analysis", "Match", "Strategy"
    ])

    with tab1:
        st.code(r["extracted"], language="json")

    with tab2:
        st.code(r["analysis"], language="json")

    with tab3:
        st.code(r["match"], language="json")

    with tab4:
        st.code(r["strategy"], language="json")

# -----------------------------
# HISTORY
# -----------------------------
st.markdown("---")
st.subheader("📚 History")

rows = c.execute("SELECT * FROM history ORDER BY id DESC").fetchall()

for row in rows:
    st.write("🕒", row[3])

    with st.expander("View Output"):
        st.code(row[2])

    if st.button(f"Delete {row[0]}"):
        c.execute("DELETE FROM history WHERE id=?", (row[0],))
        conn.commit()
        st.rerun()

    st.download_button(
        "Download Report",
        row[2],
        file_name=f"agent_report_{row[0]}.txt"
    )
