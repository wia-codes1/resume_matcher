# backend/app/services/parser.py
from __future__ import annotations
import io
import re
from typing import Dict, Optional, List, Tuple
from collections import Counter

# PDF / DOCX parsing
import pdfplumber
from docx import Document

# --- Optional name helpers ---
try:
    from nameparser import HumanName
    NAMEPARSER_AVAILABLE = True
except Exception:
    NAMEPARSER_AVAILABLE = False

try:
    import spacy
    NLP = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    NLP = None
    SPACY_AVAILABLE = False

# --- Regexes & constants ---
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{2,4}\)?[\s\-]?)?\d{3,4}[\s\-]?\d{3,4}")
URL_RE   = re.compile(r"(https?://[^\s)]+|www\.[^\s)]+)")

SECTION_HINTS = [
    "experience", "work experience", "education", "projects", "skills",
    "publications", "certifications", "summary", "objective", "awards"
]

NOISE_WORDS = {
    "resume", "curriculum", "vitae", "profile", "experience", "contact", "skills",
    "linkedin", "github", "phone", "address", "email", "objective", "summary",
    "associate", "manager", "engineer", "developer", "analyst", "intern", "consultant"
}

CAPITAL_WORD_RE = re.compile(r"^[A-Z][a-z]+(?:[ \-'][A-Z][a-z]+)*$")


# -------------------------
# Text normalization utils
# -------------------------
def _normalize_whitespace(text: str) -> str:
    text = text.replace("\xa0", " ")
    # fix hyphenation at line breaks: "machine-\nlearning" -> "machinelearning"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # join wrapped lines where a line ends without punctuation
    text = re.sub(r"[ \t]*\n(?!\n)", " ", text)
    # collapse multi-blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    # collapse spaces
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _strip_repeating_headers_footers(lines: List[str]) -> List[str]:
    """
    crude heuristic: drop short lines that repeat on many pages (likely headers/footers)
    """
    short = [l.strip() for l in lines if len(l.strip()) <= 80 and l.strip()]
    cnt = Counter(short)
    to_drop = {k for k, v in cnt.items() if v >= 3 and len(k) >= 3}
    if not to_drop:
        return lines
    return [l for l in lines if l.strip() not in to_drop]


# -------------------------
# Parsing functions
# -------------------------
def extract_text_from_pdf(data: bytes) -> str:
    buf = io.BytesIO(data)
    out_lines: List[str] = []
    with pdfplumber.open(buf) as pdf:
        for page in pdf.pages:
            txt = (page.extract_text() or "")
            out_lines.extend(txt.splitlines())
    out_lines = _strip_repeating_headers_footers(out_lines)
    return _normalize_whitespace("\n".join(out_lines))


def extract_text_from_docx(data: bytes) -> str:
    buf = io.BytesIO(data)
    doc = Document(buf)
    lines = [p.text for p in doc.paragraphs]
    return _normalize_whitespace("\n".join(lines))


def detect_filetype(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        return "pdf"
    if name.endswith(".docx"):
        return "docx"
    # naive magic sniff
    return "pdf" if data[:5] == b"%PDF-" else "docx"


# -------------------------
# Entity extraction
# -------------------------
def _extract_entities(text: str) -> Dict[str, List[str]]:
    emails = list(dict.fromkeys(EMAIL_RE.findall(text)))
    phones = list(dict.fromkeys(PHONE_RE.findall(text)))
    urls = list(dict.fromkeys(URL_RE.findall(text)))
    return {"emails": emails, "phones": phones, "links": urls}


# -------------------------
# Name detection helpers
# -------------------------
def _clean_line_for_name(line: str) -> str:
    s = line.strip()
    s = s.replace("·", " ").replace("•", " ")
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\|.*$", "", s)  # drop trailing pipe columns
    return s.strip()


def _looks_like_name_candidate(s: str) -> bool:
    words = s.split()
    if len(words) < 1 or len(words) > 6:
        return False
    # avoid lines that are mostly digits or contact-like
    if re.search(r"\d", s) and not re.search(r"[A-Za-z]", s):
        return False
    if re.search(r"@", s) or re.search(r"https?://", s):
        return False
    lower = s.lower()
    if any(w in lower for w in NOISE_WORDS):
        return False
    # neat capitalization heuristic: each token capitalized or initials
    if all(re.fullmatch(r"[A-Z][a-z\-']+|[A-Z]\.", tok) for tok in words):
        return True
    if words and words[0] and words[0][0].isupper():
        return True
    return False


def _name_from_nameparser(s: str) -> Optional[str]:
    if not NAMEPARSER_AVAILABLE:
        return None
    try:
        hn = HumanName(s)
        candidate = str(hn).strip()
        if hn.first or hn.last:
            # basic validation: avoid returning things that look like titles
            if any(t.lower() in NOISE_WORDS for t in candidate.split()):
                return None
            return candidate
    except Exception:
        return None
    return None


def _name_from_spacy(top_text: str) -> Optional[str]:
    if not SPACY_AVAILABLE or NLP is None:
        return None
    try:
        doc = NLP(top_text)
        persons = [ent.text.strip() for ent in doc.ents if ent.label_ == "PERSON"]
        if persons:
            return persons[0]
    except Exception:
        return None
    return None


def improved_guess_name(first_lines: List[str], whole_text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Returns (name, method) where method is one of: "heuristic", "nameparser", "spacy", or None.
    """
    candidates: List[str] = []
    for line in first_lines:
        s = _clean_line_for_name(line)
        if not s:
            continue
        if _looks_like_name_candidate(s):
            candidates.append(s)

    # Try nameparser on candidates first (cleaning)
    for c in candidates:
        parsed = _name_from_nameparser(c)
        if parsed:
            return parsed, "nameparser"
        if CAPITAL_WORD_RE.match(c):
            return c, "heuristic"

    # spaCy fallback on the top of doc (if available)
    if SPACY_AVAILABLE:
        top_segment = "\n".join(first_lines) + "\n" + whole_text[:2000]
        spacy_name = _name_from_spacy(top_segment)
        if spacy_name:
            return spacy_name, "spacy"

    # last resort: return first candidate if any
    if candidates:
        return candidates[0], "heuristic"

    return None, None


# -------------------------
# Main parse function
# -------------------------
def parse_resume(file_bytes: bytes, filename: str) -> Dict:
    kind = detect_filetype(filename, file_bytes)
    if kind == "pdf":
        text = extract_text_from_pdf(file_bytes)
    else:
        text = extract_text_from_docx(file_bytes)

    entities = _extract_entities(text)
    first_block = text.splitlines()[:8]
    name, method = improved_guess_name(first_block, text)

    # rough section splitting to help later features
    lower = text.lower()
    sections = {}
    for hint in SECTION_HINTS:
        idx = lower.find(hint)
        if idx != -1:
            sections[hint] = idx
    ordered = dict(sorted(sections.items(), key=lambda kv: kv[1]))
    section_text = {}
    if ordered:
        keys = list(ordered.keys())
        for i, k in enumerate(keys):
            start = ordered[k]
            end = ordered[keys[i + 1]] if i + 1 < len(keys) else len(text)
            section_text[k] = text[start:end].strip()

    return {
        "filename": filename,
        "filetype": kind,
        "detected_name": name,
        "detected_name_method": method,
        "entities": entities,
        "text": text,
        "sections": section_text,
    }
