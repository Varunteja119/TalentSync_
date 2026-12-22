"""Reproducible, synthetic multi-label role-ranking benchmark.

Labels are intended roles for these constructed candidate profiles, not
independent human relevance judgements. Candidate role titles are withheld.
Run python ranking_evaluation.py after installing sentence-transformers.
"""
import json
import math
from statistics import mean
from unittest.mock import patch

# Explicit, multi-label relevance sets defined before scoring.
CASES = [
    ("bi", ["data analysis", "dashboard design", "data visualization", "statistical analysis"], ["SQL", "Excel", "Power BI", "Tableau"], ["Data Analyst", "Junior Data Analyst", "Business Systems Analyst"]),
    ("backend", ["api development", "REST APIs", "data structures", "unit testing"], ["Python", "FastAPI", "PostgreSQL", "Git"], ["Backend Developer", "Software Engineer", "Software Developer"]),
    ("frontend/full stack", ["backend development", "web development", "api development", "software engineering"], ["JavaScript", "React", "Node.js", "Git"], ["Full Stack Developer", "Software Engineer", "Software Developer"]),
    ("infra", ["CI/CD", "containerization", "system monitoring", "technical troubleshooting"], ["Docker", "Linux", "Kubernetes", "Terraform"], ["DevOps Engineer", "Technical Support Engineer"]),
    ("machine learning", ["machine learning", "data analysis", "deep learning", "statistics"], ["Python", "PyTorch", "TensorFlow"], ["Machine Learning Engineer", "Data Scientist", "AI Engineer", "AI Research Engineer"]),
    ("generative AI", ["rag", "llm integration", "prompt engineering", "api development", "workflow automation"], ["Python", "FastAPI", "LangChain"], ["Generative AI Engineer", "LLM Application Engineer", "AI Automation Engineer"]),
    ("language models", ["natural language processing", "machine learning", "deep learning", "semantic search"], ["Python", "PyTorch", "Transformers"], ["NLP Engineer", "AI Engineer", "Machine Learning Engineer", "AI Research Engineer"]),
    ("accounting", ["accounts payable", "account reconciliation", "general ledger accounting", "budgeting"], ["Excel", "SAP"], ["Accounts Executive", "Finance Operations Analyst"]),
    ("risk", ["risk analysis", "audit", "risk assessment", "compliance", "documentation"], ["Excel"], ["Risk & Audit Analyst", "Compliance Analyst", "Risk Manager", "Compliance Officer"]),
    ("logistics", ["supply chain management", "logistics", "coordination", "operations", "leadership"], ["Excel"], ["Logistics Manager", "Supply Chain Manager", "Operations Manager"]),
    ("project delivery", ["project management", "coordination", "leadership", "team management"], ["Jira", "Excel"], ["Project Operations Coordinator", "Project Coordinator", "Program Manager", "Team Lead"]),
    ("systems support", ["technical troubleshooting", "system monitoring", "network communication", "communication systems"], ["Linux", "Wireshark"], ["Technical Support Engineer", "Network Engineer"]),
]


# Artificial descriptions, independent of private resume content. Compare
# identical profile skills/tools alone versus including explicit work evidence.
EVIDENCE_CASES = [
    ("appointment automation", {
        "skills": ["LLM integration", "prompt engineering", "RAG", "Python"],
        "tools": ["FastAPI", "Celery", "Redis"],
        "experience": [{"role": "Generative AI Intern", "description": "Built an appointment automation platform with scheduled jobs."}],
        "projects": [{"name": "Calendar API", "description": "Implemented internal REST APIs and created task queues."}],
    }, ["AI Automation Engineer", "Generative AI Engineer", "LLM Application Engineer"]),
    ("document assistant", {
        "skills": ["RAG", "prompt engineering", "LLM integration", "semantic search"],
        "tools": ["Python", "ChromaDB"],
        "experience": [{"role": "Generative AI Intern", "description": "Created a document question answering assistant."}],
    }, ["Generative AI Engineer", "LLM Application Engineer"]),
    ("tool viewer", {
        "skills": ["data analysis", "dashboard design"],
        "tools": ["Excel", "SQL", "FastAPI", "Celery", "n8n"],
        "experience": [{"role": "Data Analyst Intern", "description": "Built a dashboard consuming REST APIs."}],
    }, ["Data Analyst", "AI Automation Engineer"]),
]


def evaluate_evidence():
    import role_matcher as matcher
    from competency_evidence import profile_matching_inputs
    rows = []
    for name, profile, roles in EVIDENCE_CASES:
        baseline = matcher.match_roles(profile["skills"], [], profile["tools"])
        updated = matcher.match_roles(*profile_matching_inputs(profile))
        def pick(results, role):
            for row in results:
                if row["role"] == role:
                    return {k: row[k] for k in ("final_score", "semantic_similarity", "skill_overlap", "role_bonus", "core_matched", "core_total")}
            return None
        rows.append({"case": name, "roles": {role: {
            "skills_and_tools_only": pick(baseline, role),
            "with_work_evidence": pick(updated, role),
        } for role in roles}})
    return rows


def ranking_metrics(ranked, relevant, k=3):
    relevant = set(relevant)
    # A role can contribute at most once.
    ranked = list(dict.fromkeys(ranked))
    hits = [int(role in relevant) for role in ranked[:k]]
    dcg = sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    rr = next((1 / i for i, role in enumerate(ranked, 1) if role in relevant), 0)
    return {
        f"Precision@{k}": sum(hits) / k,
        f"Recall@{k}": sum(hits) / len(relevant) if relevant else 0,
        f"nDCG@{k}": dcg / ideal if ideal else 0,
        f"Hit@{k}": float(any(hits)),
        "MRR": rr,
    }


def evaluate():
    import role_matcher as matcher
    all_results = {}
    for variant in ("legacy_skills_only", "skills_and_tools"):
        rows = []
        for name, skills, tools, relevant in CASES:
            if not set(relevant) <= matcher.ROLE_PROFILES.keys():
                raise ValueError(f"Unknown gold role in {name}")
            if variant == "legacy_skills_only":
                # Reproduce the old exact-overlap component while retaining
                # the same semantic embeddings, roles, and score weights.
                overlap = matcher.compute_skill_overlap
                with patch.object(matcher, "compute_skill_overlap", side_effect=lambda _, profile: overlap(skills, profile)):
                    results = matcher.match_roles(skills, [], tools)
            else:
                results = matcher.match_roles(skills, [], tools)
            ranked = [row["role"] for row in results]
            rows.append({"case": name, "relevant": relevant, "top5": ranked[:5],
                         **ranking_metrics(ranked, relevant)})
        metric_keys = ranking_metrics([], ["example"])
        all_results[variant] = {
            "macro_average": {k: mean(row[k] for row in rows) for k in metric_keys},
            "cases": rows,
        }
    return {"dataset": "12 synthetic skill/tool profiles, fixed multi-label relevance", "results": all_results, "work_evidence_examples": evaluate_evidence()}


if __name__ == "__main__":
    report = evaluate()
    with open("ranking_results.json", "w", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
    print(json.dumps({**{name: result["macro_average"] for name, result in report["results"].items()},
                      "work_evidence_examples": report["work_evidence_examples"]}, indent=2))
