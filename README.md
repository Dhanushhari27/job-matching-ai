# Job Description Matching System - AI Resume

A web app to match resumes against job descriptions using **TF-IDF**, **weighted overlap**, and **semantic similarity**.

## Features
- Save a job description.
- Upload multiple resumes (PDF, DOCX, TXT).
- Compute match percentage with **Strong/Moderate/Weak** decisions.
- View KPIs: total resumes, average match, strong matches.
## Tech & Setup
- Python 3, Flask, scikit-learn, python-docx, PyPDF2
- Install: `pip install -r requirements.txt`
- Run: `python app.py` → [http://127.0.0.1:5000](http://127.0.0.1:5000)

