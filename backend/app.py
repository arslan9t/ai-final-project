"""
app.py — Flask Summarization API with Inline NLP Processing Layer
Provides: intent detection, entity extraction, keyword scoring,
          question classification, prompt enrichment, and Gemini summarization.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from youtube_transcript_api import YouTubeTranscriptApi
import fitz
import google.genai as genai
from dotenv import load_dotenv
import os
import re
from collections import Counter
from dataclasses import dataclass, field

load_dotenv()

app = Flask(__name__)
CORS(app, origins=["http://localhost:3000"])

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("❌ GEMINI_API_KEY not found. Check your .env file!")

client = genai.Client(api_key=api_key)


# ══════════════════════════════════════════════════════════════════
#  NLP PROCESSING LAYER
# ══════════════════════════════════════════════════════════════════

# ──────────────────────────────────────────────
# Data container
# ──────────────────────────────────────────────

@dataclass
class NLPResult:
    intent: str                          # detected intent label
    entities: dict                       # {type: [values]}
    keywords: list[str]                  # top keywords by TF weight
    questions: list[str]                 # extracted questions
    language_hints: dict                 # tone/domain hints for prompt shaping
    enriched_prompt_suffix: str = ""     # extra instructions injected into prompt
    warnings: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────
# Intent Detection
# ──────────────────────────────────────────────

INTENT_PATTERNS = {
    "summary_request":  [r"\bsummar\w+\b", r"\boverview\b", r"\bbrief\b", r"\btldr\b"],
    "question_answer":  [r"\bwho\b", r"\bwhat\b", r"\bwhen\b", r"\bwhere\b", r"\bwhy\b", r"\bhow\b"],
    "timeline_focused": [r"\bchronolog\w+\b", r"\btimeline\b", r"\bsequence\b", r"\border of events\b"],
    "cause_effect":     [r"\bcause[sd]?\b", r"\beffect[s]?\b", r"\bimpact\b", r"\bconsequen\w+\b", r"\bled to\b"],
    "biography":        [r"\bwho (was|is|were)\b", r"\blife of\b", r"\bbiograph\w+\b"],
    "comparison":       [r"\bcompar\w+\b", r"\bdifferen\w+\b", r"\bversus\b", r"\bvs\.?\b"],
    "definition":       [r"\bdefin\w+\b", r"\bmean(ing|s)?\b", r"\bwhat is\b"],
    "general":          [],  # fallback
}

def detect_intent(text: str) -> str:
    text_lower = text.lower()
    scores = {intent: 0 for intent in INTENT_PATTERNS}
    for intent, patterns in INTENT_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, text_lower):
                scores[intent] += 1
    scores.pop("general")
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "general"


# ──────────────────────────────────────────────
# Named Entity Extraction (rule-based, no spaCy)
# ──────────────────────────────────────────────

ENTITY_PATTERNS = {
    "YEAR":        r"\b(1[0-9]{3}|20[0-2][0-9])\b",
    "DATE":        r"\b(\d{1,2}[\s/-]\w+[\s/-]\d{2,4}|\w+ \d{1,2},? \d{4})\b",
    "PERCENTAGE":  r"\b\d+(\.\d+)?%",
    "MONEY":       r"\$[\d,]+(\.\d{2})?|\b\d+\s*(million|billion|trillion)\b",
    "PROPER_NOUN": r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b",
    "COUNTRY":     r"\b(India|USA|United States|England|France|Germany|China|Russia|Japan|Britain|Europe|Africa|Asia)\b",
    "TREATY_LAW":  r"\b(Treaty|Act|Bill|Constitution|Convention|Agreement|Accord)\s+of\s+\w+|\b\w+\s+(Treaty|Act|Bill)\b",
}

def extract_entities(text: str) -> dict:
    entities = {}
    for label, pattern in ENTITY_PATTERNS.items():
        matches = re.findall(pattern, text)
        flat = [m if isinstance(m, str) else m[0] for m in matches]
        seen = set()
        unique = [x for x in flat if not (x in seen or seen.add(x))]
        if unique:
            entities[label] = unique[:10]
    return entities


# ──────────────────────────────────────────────
# Keyword Extraction (TF-based, stopword filtered)
# ──────────────────────────────────────────────

STOPWORDS = {
    "the","a","an","and","or","but","in","on","at","to","for","of","with",
    "is","was","were","are","be","been","being","have","has","had","do","does",
    "did","will","would","could","should","may","might","shall","that","this",
    "it","he","she","they","we","you","i","its","their","our","your","his","her",
    "from","by","as","into","through","during","before","after","above","below",
    "between","out","off","over","under","again","then","once","here","there",
    "when","where","why","how","all","both","each","few","more","most","other",
    "some","such","no","not","only","same","so","than","too","very","just","also",
    "which","who","whom","what","these","those","am","about","up","if","while"
}

def extract_keywords(text: str, top_n: int = 10) -> list[str]:
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    freq = Counter(filtered)
    return [word for word, _ in freq.most_common(top_n)]


# ──────────────────────────────────────────────
# Question Extraction
# ──────────────────────────────────────────────

def extract_questions(text: str) -> list[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if s.strip().endswith("?")]


# ──────────────────────────────────────────────
# Language / Domain Hints
# ──────────────────────────────────────────────

DOMAIN_SIGNALS = {
    "history":   [r"\b(war|empire|revolution|dynasty|battle|colonial|medieval|ancient)\b"],
    "science":   [r"\b(theory|experiment|hypothesis|molecule|cell|evolution|physics)\b"],
    "economics": [r"\b(gdp|trade|inflation|market|economy|debt|tariff|currency)\b"],
    "politics":  [r"\b(government|parliament|democracy|election|policy|constitution|senate)\b"],
    "biography": [r"\b(born|died|life|childhood|early years|legacy|career)\b"],
}

TONE_SIGNALS = {
    "academic":  [r"\b(furthermore|hence|thus|wherein|herein|pursuant|notwithstanding)\b"],
    "narrative": [r"\b(story|tale|journey|adventure|struggle|triumph)\b"],
    "technical": [r"\b(algorithm|protocol|specification|implementation|framework)\b"],
    "informal":  [r"\b(gonna|wanna|kinda|sorta|yeah|nope|ok|okay)\b"],
}

def detect_language_hints(text: str) -> dict:
    text_lower = text.lower()
    hints = {"domain": [], "tone": []}
    for domain, patterns in DOMAIN_SIGNALS.items():
        if any(re.search(p, text_lower) for p in patterns):
            hints["domain"].append(domain)
    for tone, patterns in TONE_SIGNALS.items():
        if any(re.search(p, text_lower) for p in patterns):
            hints["tone"].append(tone)
    return hints


# ──────────────────────────────────────────────
# Prompt Enrichment
# ──────────────────────────────────────────────

def build_enriched_suffix(nlp: NLPResult) -> str:
    parts = []
    domains = nlp.language_hints.get("domain", [])
    if "history" in domains:
        parts.append("Prioritize historical accuracy, cite specific dates where available.")
    if "economics" in domains:
        parts.append("Include economic figures and statistics where present in the text.")
    if "science" in domains:
        parts.append("Maintain scientific precision; avoid oversimplification of technical concepts.")

    if nlp.intent == "cause_effect":
        parts.append("Give extra emphasis to the Causality section.")
    elif nlp.intent == "timeline_focused":
        parts.append("Expand the Timeline section with all available dates.")
    elif nlp.intent == "biography":
        parts.append("Focus on Key Figures and their individual contributions.")
    elif nlp.intent == "comparison":
        parts.append("Where possible, contrast differing perspectives or outcomes side-by-side.")

    if nlp.entities.get("YEAR"):
        years = ", ".join(nlp.entities["YEAR"][:5])
        parts.append(f"Key years detected in the text: {years}. Ensure these appear in the Timeline.")

    if nlp.keywords:
        kw_str = ", ".join(nlp.keywords[:6])
        parts.append(f"Focus on these recurring concepts: {kw_str}.")

    tones = nlp.language_hints.get("tone", [])
    if "academic" in tones:
        parts.append("Maintain a formal, academic register throughout.")
    elif "informal" in tones:
        parts.append("The source text is informal — elevate language in the summary.")

    return "\n".join(parts)


# ──────────────────────────────────────────────
# Validation / Warnings
# ──────────────────────────────────────────────

def validate_input(text: str) -> list[str]:
    warnings = []
    word_count = len(text.split())
    if word_count < 50:
        warnings.append("Text is very short (<50 words); summary quality may be limited.")
    if word_count > 15000:
        warnings.append("Text is very long (>15,000 words); consider chunking for best results.")
    if not re.search(r'[A-Za-z]', text):
        warnings.append("Text appears to contain no readable characters.")
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
    if ascii_ratio < 0.6:
        warnings.append("Text may be non-English or contain significant non-ASCII content.")
    return warnings


# ──────────────────────────────────────────────
# Main NLP entry point
# ──────────────────────────────────────────────

def nlp_process(text: str) -> NLPResult:
    intent     = detect_intent(text)
    entities   = extract_entities(text)
    keywords   = extract_keywords(text)
    questions  = extract_questions(text)
    lang_hints = detect_language_hints(text)
    warnings   = validate_input(text)

    result = NLPResult(
        intent=intent,
        entities=entities,
        keywords=keywords,
        questions=questions,
        language_hints=lang_hints,
        warnings=warnings,
    )
    result.enriched_prompt_suffix = build_enriched_suffix(result)
    return result


def nlp_to_dict(nlp: NLPResult) -> dict:
    return {
        "intent":         nlp.intent,
        "entities":       nlp.entities,
        "keywords":       nlp.keywords,
        "questions":      nlp.questions,
        "language_hints": nlp.language_hints,
        "warnings":       nlp.warnings,
    }


# ══════════════════════════════════════════════════════════════════
#  GEMINI SUMMARIZATION
# ══════════════════════════════════════════════════════════════════

BASE_PROMPT = """Your task is to summarize the following excerpt from a history textbook.
Structure your response using these specific sections:
The Event: A concise title and a 1-sentence 'Big Picture' summary.
Timeline: List the key dates and milestones in chronological order.
Key Figures: Identify the major individuals or groups involved and their specific roles.
Causality: Briefly explain the 'Causes' (why it happened) and the 'Consequences' (the short and long-term impact on history).
Historical Significance: Why is this event still studied today?
Constraints:
Maintain an objective, academic tone.
If the text contains conflicting dates or theories, mention the uncertainty.
Use bolding for names and specific terminology.
Output length: less than 1/3 of the original text.
No asterisks
{enrichment}
Textbook Excerpt:\n\n{text}"""


def build_prompt(text: str, nlp: NLPResult) -> str:
    suffix = nlp.enriched_prompt_suffix
    enrichment = f"\nAdditional instructions based on content analysis:\n{suffix}\n" if suffix else ""
    return BASE_PROMPT.format(enrichment=enrichment, text=text)


def get_summary(prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        return f"⚠️ Gemini Error: {str(e)}"


# ══════════════════════════════════════════════════════════════════
#  ROUTES
# ══════════════════════════════════════════════════════════════════

@app.route("/summarize/text", methods=["POST"])
def summarize_text():
    data = request.get_json()
    text = data.get("text", "")

    nlp     = nlp_process(text)
    prompt  = build_prompt(text, nlp)
    summary = get_summary(prompt)

    return jsonify({
        "summary": summary,
        "nlp":     nlp_to_dict(nlp),
    })


@app.route("/summarize/pdf", methods=["POST"])
def summarize_pdf():
    file = request.files["file"]
    doc  = fitz.open(stream=file.read(), filetype="pdf")
    text = "".join([page.get_text() for page in doc])

    nlp     = nlp_process(text)
    prompt  = build_prompt(text, nlp)
    summary = get_summary(prompt)

    return jsonify({
        "summary": summary,
        "nlp":     nlp_to_dict(nlp),
    })


# @app.route("/summarize/youtube", methods=["POST"])
# def summarize_youtube():
#     data = request.get_json()
#     url = data["url"]
#     video_id = url.split("v=")[1]
#     transcript = YouTubeTranscriptApi.get_transcript(video_id)
#     text = " ".join([entry["text"] for entry in transcript])
#     nlp     = nlp_process(text)
#     prompt  = build_prompt(text, nlp)
#     summary = get_summary(prompt)
#     return jsonify({"summary": summary, "nlp": nlp_to_dict(nlp)})


if __name__ == "__main__":
    app.run(debug=True)
