from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import numpy as np

#preprocessing
CUSTOM_STOPWORDS = {
    "responsible","responsibilities","role","roles",
    "involves","involving","expected","expectations",
    "including","include","included",
    "such","using","used","use",
    "ability","abilities","will","may",
    "required","requirement","requirements",
    "preferred","plus","nice",
    "knowledge","understanding",
    "experience","experiences",
    "skills","skillset",
    "work","working","worked",
    "support","supporting",
    "assist","assisting",
    "help","helping",
    "ensure","ensuring",
    "manage","managing","managed",
    "perform","performing",
    "develop","developing",
    "maintain","maintaining",
    "collaborate","collaborating",
    "strong","excellent","good",
    "high","capable",
    "various","multiple",
    "professional","proven",
    "demonstrated","track",
    "background","hands"
}

def preprocess_tokens(text):
    if not text:
        return []
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    return [w for w in words if w not in CUSTOM_STOPWORDS and len(w) > 2]

# Extract important job terms
def extract_job_terms(job_text, top_n=60):
    if not job_text:
        return []

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1,2),
        max_features=top_n
    )
    vectorizer.fit([job_text])
    return list(vectorizer.get_feature_names_out())

# Weighted keyword overlap
def job_weighted_overlap(job_terms, resume_text):
    resume_tokens = set(preprocess_tokens(resume_text))
    if not job_terms:
        return 0.0

    total_fraction = 0.0
    for term in job_terms:
        term_tokens = preprocess_tokens(term)
        if not term_tokens:
            continue
        matched = sum(1 for t in term_tokens if t in resume_tokens)
        fraction = matched / len(term_tokens)
        weight = 1.0 + 0.2 * (len(term_tokens) - 1)
        total_fraction += fraction * weight

    max_possible = sum(
        1.0 + 0.2 * (len(preprocess_tokens(t)) - 1)
        for t in job_terms if preprocess_tokens(t)
    )
    return total_fraction / max_possible if max_possible > 0 else 0.0

# Semantic similarity (TF-IDF cosine)
def semantic_similarity_job_resume(job_text, resume_text):
    if not resume_text:
        return 0.0
    try:
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1,2),
            sublinear_tf=True,
            max_features=5000
        )
        vec.fit([job_text])
        job_vec = vec.transform([job_text])
        resume_vec = vec.transform([resume_text])
        cos = cosine_similarity(job_vec, resume_vec).flatten()
        return float(np.clip(cos[0],0.0,1.0)) if len(cos) > 0 else 0.0
    except Exception:
        return 0.0

# Main matching logic
def match_resumes(job_text, resumes, overlap_weight=0.70, semantic_weight=0.30):
    if not job_text:
        raise ValueError("Job text must be provided.")

    total_w = overlap_weight + semantic_weight
    overlap_w = overlap_weight / total_w
    semantic_w = semantic_weight / total_w

    job_terms = extract_job_terms(job_text)
    results = []

    for idx, resume_text in enumerate(resumes):
        semantic_raw = semantic_similarity_job_resume(job_text, resume_text)
        overlap = job_weighted_overlap(job_terms, resume_text)
        final_score = round((overlap_w * overlap + semantic_w * semantic_raw) * 100, 2)

        matched_terms = []
        resume_token_set = set(preprocess_tokens(resume_text))
        for t in job_terms:
            term_tokens = preprocess_tokens(t)
            if any(tok in resume_token_set for tok in term_tokens):
                matched_terms.append(t)

        if final_score >= 70:
            decision = "Strong Match"
        elif final_score >= 50:
            decision = "Moderate Match"
        else:
            decision = "Weak Match"

        results.append({
            "resume_id": idx+1,
            "match_percentage": final_score,
            "decision": decision,
            "semantic_score": round(semantic_raw*100,2),
            "overlap_score": round(overlap*100,2),
            "matched_terms": matched_terms
        })

    return sorted(results, key=lambda x:(x["match_percentage"],-x["resume_id"]), reverse=True)

# Evaluation metrics
def evaluate_results(results):
    if not results:
        print("No results to evaluate.")
        return

    avg_semantic = np.mean([r.get("semantic_score",0) for r in results])
    avg_overlap = np.mean([r.get("overlap_score",0) for r in results])

    print("\n================ AI MATCHING EVALUATION ================\n")
    print(f"Total Resumes Processed: {len(results)}")
    print(f"Average Semantic Score (TF-IDF Cosine Similarity): {avg_semantic:.2f}")
    print(f"Average Overlap Score (Keyword Matching): {avg_overlap:.2f}")
    print("\n========================================================\n")