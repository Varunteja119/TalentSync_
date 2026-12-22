"""Conservative evidence rules for skills described as work, not just keywords."""
import re


_ACTION = r"\b(?:built|developed|engineered|implemented|designed|created|deployed|configured|automated|wrote|exposed|exposing|orchestrated)\b"
_NEGATIVE = re.compile(r"\b(?:no experience|not experienced|not familiar|never used|interested in|currently learning|planning to learn)\b", re.I)
_API_PROOF = (
    r"\b(?:rest(?:ful)?\s+)?api\s+(?:development|design|implementation|engineering)\b",
    r"\b(?:fastapi|flask|django|express(?:\.js)?)\s+(?:backends?|servers?|api\s+endpoints?)\b",
    r"\b(?:built|developed|engineered|implemented|designed|created|wrote|exposed)\s+(?:(?:a|an|the|new|secure|scalable|production|production-grade|public|internal|custom|multiple|several|\d+)\s+){0,5}(?:rest(?:ful)?\s+apis?|apis?|api\s+endpoints?|backend\s+apis?|api\s+services?)\b",
    r"\b(?:exposed|exposing|served|serving)\b[^.;]{0,90}\b(?:via|through|using|with)\s+(?:fastapi|flask|django|express(?:\.js)?)\b",
)
_WORKFLOW_PROOF = (
    r"\b(?:workflow orchestration|workflow automation|process automation|automated workflows?)\b",
    r"\b(?:automation (?:pipelines?|platforms?|workflows?|systems?)|automated (?:pipelines?|workflows?))\b",
)
_TASK_PROOF = (
    r"\b(?:task automation|asynchronous task processing|background task processing|task scheduling|job scheduling|automated tasks)\b",
    r"\b(?:task queues?|background jobs?|scheduled jobs?|independent queues?|celery workers?)\b",
)


def extract_applied_competencies(text):
    """Require explicit competency phrases or action + implementation evidence.

    A standalone library/tool list does not establish API development or
    automation proficiency. This augments, rather than replaces, extraction.
    """
    if not isinstance(text, str):
        return set()
    skills = set()
    # PDF soft line breaks are joined, but distinct bullets/paragraphs stay
    # separate so an action in one project cannot lend credit to another.
    for block in re.split(r"[•●▪▫◦\uf0b7]|\n\s*\n|\n\s*[-*]\s+", text):
        clause = re.sub(r"\s+", " ", block).strip().lower()
        if not clause or _NEGATIVE.search(clause):
            continue
        action = bool(re.search(_ACTION, clause))
        if any(re.search(pattern, clause) for pattern in _API_PROOF):
            skills.add("api development")
        if re.search(_WORKFLOW_PROOF[0], clause) or (action and re.search(_WORKFLOW_PROOF[1], clause)):
            skills.add("workflow automation")
        if re.search(_TASK_PROOF[0], clause) or (action and re.search(_TASK_PROOF[1], clause)):
            skills.add("task automation")
        # A pipeline is not necessarily automated; only credit this when
        # construction and a data-pipeline function are both evidenced.
        if action and re.search(r"\b(?:data (?:collection |processing |ingestion |analytics )?pipelines?|etl pipelines?)\b", clause):
            skills.add("data pipelines")
    return skills


def _description_text(value):
    return "\n".join(str(v) for v in value) if isinstance(value, list) else str(value or "")


def profile_matching_inputs(profile):
    """Recover competency evidence from already-saved, user-editable profiles."""
    skills = list(profile.get("skills") or [])
    roles = list(profile.get("roles") or [])
    tools = list(profile.get("tools") or [])
    evidence = [str(profile.get("summary") or "")]
    for item in profile.get("experience") or []:
        if isinstance(item, dict):
            if item.get("role"):
                roles.append(str(item["role"]))
            evidence.append(_description_text(item.get("description")))
    for item in profile.get("projects") or []:
        if isinstance(item, dict):
            evidence.append(_description_text(item.get("description")))
            technologies = item.get("technologies") or []
            if isinstance(technologies, str):
                technologies = re.split(r"[,;]", technologies)
            tools.extend(technologies)
    # Each description line is already an achievement after project extraction.
    skills.extend(sorted(extract_applied_competencies("\n\n".join(evidence))))

    def unique(values):
        result = {}
        for value in values:
            clean = str(value).strip()
            if clean:
                result.setdefault(clean.casefold(), clean)
        return list(result.values())

    return unique(skills), unique(roles), unique(tools)
