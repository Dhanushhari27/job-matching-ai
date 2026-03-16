from flask import Flask, render_template, request, session
from matcher import match_resumes, evaluate_results
from document_parser import extract_text
import os

app = Flask(__name__)
app.secret_key = "secure-key-for-session"

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "GET":
        session.pop("job_description", None)

    results = None
    kpis = None

    if "save_job" in request.form:
        session["job_description"] = request.form["job_description"]

    if "match_resumes" in request.form:

        job_text = session.get("job_description")

        resume_files = request.files.getlist("resumes")

        resumes_text = []
        resume_names = []

        for f in resume_files:

            text = extract_text(f)

            resumes_text.append(text)

            name = os.path.splitext(f.filename)[0]

            resume_names.append(name)

        results = match_resumes(job_text, resumes_text)

        # Terminal evaluation metrics
        evaluate_results(results)

        for i, r in enumerate(results):

            r["resume_name"] = resume_names[r["resume_id"] - 1]

        avg_score = round(
            sum(r["match_percentage"] for r in results) / len(results), 2
        )

        strong_matches = sum(
            1 for r in results if r["decision"] == "Strong Match"
        )

        kpis = {
            "total_resumes": len(results),
            "average_match": avg_score,
            "strong_matches": strong_matches
        }

    return render_template(
        "index.html",
        results=results,
        kpis=kpis,
        job_saved="job_description" in session,
        job_description=session.get("job_description", "")
    )


if __name__ == "__main__":
    app.run(debug=True)