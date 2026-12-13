import re

import pdfplumber
import streamlit as st
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "sql", "nosql",
    "html", "css", "react", "angular", "vue", "node.js", "django", "flask", "fastapi", "spring",
    "machine learning", "deep learning", "nlp", "computer vision", "data analysis",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "keras", "tableau", "power bi",
    "excel", "statistics", "data visualization", "etl", "spark", "hadoop", "kafka",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd", "jenkins", "git", "linux",
    "mongodb", "postgresql", "mysql", "redis", "rest api", "graphql", "microservices",
    "agile", "scrum", "jira", "communication", "leadership", "problem solving", "teamwork",
    "project management", "testing", "selenium", "devops", "cybersecurity", "llm", "generative ai",
]

SECTIONS = {
    "Summary/Objective": ["summary", "objective", "profile"],
    "Experience": ["experience", "employment", "work history", "internship"],
    "Education": ["education", "academic"],
    "Skills": ["skills", "technologies", "tech stack"],
    "Projects": ["projects", "project"],
    "Certifications": ["certification", "certifications", "courses"],
}

ACTION_VERBS = [
    "built", "developed", "designed", "led", "created", "implemented", "improved", "optimized",
    "managed", "launched", "automated", "reduced", "increased", "delivered", "analyzed",
]


def extract_text(file) -> str:
    name = file.name.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    if name.endswith(".docx"):
        return "\n".join(p.text for p in Document(file).paragraphs)
    return file.read().decode("utf-8", errors="ignore")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def find_skills(text: str) -> set:
    t = " " + normalize(text) + " "
    found = set()
    for s in SKILLS:
        pattern = r"(?<![a-z0-9+#])" + re.escape(s) + r"(?![a-z0-9+#])"
        if re.search(pattern, t):
            found.add(s)
    return found


def tfidf_similarity(resume: str, jd: str) -> float:
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    m = vec.fit_transform([normalize(resume), normalize(jd)])
    return float(cosine_similarity(m[0], m[1])[0][0])


def ats_checks(resume: str) -> dict:
    t = normalize(resume)
    words = len(t.split())
    return {
        "Email found": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume)),
        "Phone found": bool(re.search(r"(\+?\d[\d\s\-().]{8,}\d)", resume)),
        "LinkedIn/GitHub link": ("linkedin.com" in t) or ("github.com" in t),
        "Length OK (200-900 words)": 200 <= words <= 900,
        "Has numbers/metrics": len(re.findall(r"\d+%|\$\d+|\b\d{2,}\b", resume)) >= 3,
        "Uses action verbs": sum(v in t for v in ACTION_VERBS) >= 4,
    }


def section_check(resume: str) -> dict:
    t = normalize(resume)
    return {name: any(k in t for k in keys) for name, keys in SECTIONS.items()}


def analyze(resume: str, jd: str) -> dict:
    r_sk, j_sk = find_skills(resume), find_skills(jd)
    matched, missing = sorted(r_sk & j_sk), sorted(j_sk - r_sk)
    sim = tfidf_similarity(resume, jd)
    skill_score = len(matched) / len(j_sk) if j_sk else sim
    overall = round((0.4 * sim + 0.6 * skill_score) * 100)
    ats = ats_checks(resume)
    sections = section_check(resume)
    return {
        "overall": min(overall, 100),
        "similarity": round(sim * 100),
        "skill_score": round(skill_score * 100),
        "matched": matched,
        "missing": missing,
        "extra": sorted(r_sk - j_sk),
        "ats": ats,
        "sections": sections,
    }


def suggestions(res: dict) -> list:
    tips = []
    if res["missing"]:
        tips.append("Add these job-required skills if you truly have them: " + ", ".join(res["missing"][:8]) + ".")
    for k, ok in res["sections"].items():
        if not ok:
            tips.append(f"Add a clear '{k}' section.")
    for k, ok in res["ats"].items():
        if not ok:
            tips.append(f"Fix: {k}.")
    if res["similarity"] < 30:
        tips.append("Mirror the job description's wording (keywords and phrases) in your bullets.")
    return tips or ["Great resume! Only fine-tune wording for each job."]


# ------------------------- STYLE -------------------------
CSS = """
<style>
.stApp{background:radial-gradient(circle at 10% 0%,#134e4a 0%,#0b2b2a 45%,#021615 100%);}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:2rem;max-width:1100px;}
[data-testid="stWidgetLabel"] p{color:#e2e8f0;font-weight:600;}
.hero{padding:34px 36px;border-radius:24px;background:linear-gradient(120deg,#f97316,#f59e0b 55%,#facc15);
 box-shadow:0 20px 50px rgba(249,115,22,.35);margin-bottom:26px;}
.hero h1{margin:0;font-size:2.3rem;font-weight:800;color:#1c1002;}
.hero p{margin:8px 0 0;font-size:1.05rem;color:#3b2a07;}
.card{background:rgba(20,184,166,.09);border:1px solid rgba(45,212,191,.28);border-radius:18px;
 padding:20px 22px;margin-bottom:16px;color:#e2e8f0;}
.card h3{margin:0 0 12px;font-size:1.05rem;color:#fff;}
.ring-wrap{display:flex;align-items:center;gap:22px;}
.ring{width:150px;height:150px;border-radius:50%;display:flex;align-items:center;justify-content:center;flex-shrink:0;}
.ring-in{width:114px;height:114px;border-radius:50%;background:#042f2e;display:flex;flex-direction:column;
 align-items:center;justify-content:center;}
.ring-in b{font-size:2.1rem;color:#fff;line-height:1;}
.ring-in span{font-size:.75rem;color:#94a3b8;}
.verdict{font-size:1.35rem;font-weight:800;color:#fff;margin-bottom:4px;}
.sub{color:#94a3b8;font-size:.92rem;}
.stat{background:rgba(20,184,166,.09);border:1px solid rgba(45,212,191,.28);border-radius:16px;
 padding:16px;text-align:center;margin-bottom:16px;}
.stat b{display:block;font-size:1.8rem;color:#fff;}
.stat span{color:#94a3b8;font-size:.85rem;}
.chip{display:inline-block;padding:6px 14px;margin:4px;border-radius:999px;font-size:.86rem;font-weight:600;}
.ok{background:rgba(34,197,94,.16);color:#4ade80;border:1px solid rgba(34,197,94,.5);}
.bad{background:rgba(239,68,68,.16);color:#f87171;border:1px solid rgba(239,68,68,.5);}
.row{padding:7px 0;border-bottom:1px solid rgba(255,255,255,.07);}
.tip{padding:10px 14px;margin:8px 0;border-left:4px solid #f59e0b;background:rgba(245,158,11,.12);border-radius:8px;}
.muted{color:#94a3b8;}
.stButton>button{background:linear-gradient(90deg,#14b8a6,#0ea5e9);color:#fff;border:0;border-radius:12px;
 padding:.7rem 2.2rem;font-weight:700;font-size:1rem;}
.stButton>button:hover{filter:brightness(1.12);color:#fff;}
.stTextArea textarea{background:rgba(255,255,255,.06);color:#fff;border-radius:14px;}
[data-testid="stFileUploaderDropzone"]{background:rgba(255,255,255,.06);border:2px dashed #2dd4bf;border-radius:16px;}
</style>
"""


def chips(items, cls):
    return "".join(f'<span class="chip {cls}">{s}</span>' for s in items) or '<span class="muted">None</span>'


def rows(d):
    return "".join(f'<div class="row">{"✅" if ok else "⚠️"} {k}</div>' for k, ok in d.items())


def verdict(score):
    if score >= 75:
        return "Excellent match 🚀", "#22c55e"
    if score >= 50:
        return "Good, can improve 👍", "#f59e0b"
    return "Needs work 🛠️", "#ef4444"


# ------------------------- UI -------------------------
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>📄 AI Resume Analyzer</h1>'
    "<p>Upload your resume, paste a job description, and get your match score, missing skills and fixes.</p></div>",
    unsafe_allow_html=True,
)

col1, col2 = st.columns(2)
with col1:
    up = st.file_uploader("Resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])
with col2:
    jd = st.text_area("Job description", height=170, placeholder="Paste the job description here...")

if st.button("✨ Analyze my resume"):
    if not up or not jd.strip():
        st.warning("Please upload a resume and paste a job description.")
        st.stop()
    resume = extract_text(up)
    if len(resume.strip()) < 50:
        st.error("Couldn't read text from this file (scanned PDF?). Try a text-based PDF or DOCX.")
        st.stop()

    res = analyze(resume, jd)
    label, color = verdict(res["overall"])

    left, right = st.columns([3, 2])
    with left:
        st.markdown(
            f'<div class="card"><div class="ring-wrap">'
            f'<div class="ring" style="background:conic-gradient({color} {res["overall"]}%, rgba(255,255,255,.12) 0);">'
            f'<div class="ring-in"><b>{res["overall"]}%</b><span>MATCH</span></div></div>'
            f'<div><div class="verdict">{label}</div>'
            f'<div class="sub">{len(res["matched"])} skills matched, {len(res["missing"])} missing</div></div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with right:
        s1, s2 = st.columns(2)
        s1.markdown(f'<div class="stat"><b>{res["skill_score"]}%</b><span>Skill match</span></div>', unsafe_allow_html=True)
        s2.markdown(f'<div class="stat"><b>{res["similarity"]}%</b><span>Keyword fit</span></div>', unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        st.markdown(f'<div class="card"><h3>✅ Matched skills</h3>{chips(res["matched"], "ok")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><h3>❌ Missing skills</h3>{chips(res["missing"], "bad")}</div>', unsafe_allow_html=True)
    with b:
        st.markdown(f'<div class="card"><h3>🤖 ATS checks</h3>{rows(res["ats"])}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><h3>📑 Sections</h3>{rows(res["sections"])}</div>', unsafe_allow_html=True)

    tips = "".join(f'<div class="tip">{t}</div>' for t in suggestions(res))
    st.markdown(f'<div class="card"><h3>💡 Suggestions</h3>{tips}</div>', unsafe_allow_html=True)

    with st.expander("Extracted resume text"):
        st.text(resume)
