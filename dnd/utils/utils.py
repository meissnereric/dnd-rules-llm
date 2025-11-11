from dnd.utils.settings import Settings
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import re
import unicodedata
from typing import List, Tuple
import pdfplumber

def clean_pdf_text(raw: str) -> str:
    s = unicodedata.normalize("NFC", raw or "")
    s = s.replace("\xa0", " ").replace("\r", "")
    s = s.replace("\xad", "")
    s = s.expandtabs(1)
    # Map pseudo-space glyphs to spaces before any further processing
    # Many PDFs (including SRD variants) render spaces as '!' or '$'; and sometimes ')' between words
    s = s.replace("!", " ")
    s = s.replace("$", " ")
    # Per request: aggressively drop stray right-parens as spaces to avoid artifacts
    s = s.replace(")", " ")
    # Heuristic: some pages use '(' as a spacer repeatedly (tables/headings). Fix per-line when it's dominant.
    fixed_lines = []
    for line in s.split("\n"):
        if line.count("(") >= 3 and line.count(")") <= max(1, line.count("(") // 3):
            line = line.replace("(", " ")
        fixed_lines.append(line)
    s = "\n".join(fixed_lines)
    # Replace apostrophes used as separators in TitleCase sequences: Ability'Score'Increase -> Ability Score Increase
    s = re.sub(r"\b([A-Z][a-z]+)[’']([A-Z][a-z]+)\b", r"\1 \2", s)
    s = re.sub(r"(?<=\w)\)(?=\w)", " ", s)
    lines = s.split("\n")
    kept = []
    header1 = re.compile(r"^\s*System\s+Reference\s+Document\s+5\.1\b", re.I)
    pagenum = re.compile(r"^\s*\d+\s*$")
    resale = re.compile(r"^\s*Not\s+for\s+resale\.", re.I)
    errline = re.compile(r"note any errors in this document", re.I)
    for line in lines:
        # Drop common headers/footers
        if header1.match(line) or pagenum.match(line) or resale.match(line) or ("System Reference Document 5.1" in line) or errline.search(line):
            continue
        kept.append(line)
    s = "\n".join(kept)
    # Remove any remaining furniture if it survived merges
    s = re.sub(r"System\s+Reference\s+Document\s+5\.1\s*\d*", " ", s, flags=re.I)
    s = re.sub(r"Not\s+for\s+resale\.[^\n]*", " ", s, flags=re.I)
    s = re.sub(r"([A-Za-z])-\n\s*([A-Za-z])", r"\1\2", s)
    s = re.sub(r"(?<![\.\?!:])\n(?!\s*[-*•0-9])", " ", s)
    # Ensure bullets/numbered items start a new paragraph
    s = re.sub(r"(?m)(?<!\n)\n?\s*(?=(?:[-*•]\s+|\d+\.\s+))", "\n", s)
    # Promote headings appearing mid-line (e.g., "Gnome Traits", "Half-Elf Traits")
    s = re.sub(r"(?<!\n)\s((?:[A-Z][\w-]+(?:\s+[A-Z][\w-]+){0,3})\s+Traits\b)", r"\n\n\1", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s

# --------------- Chunking helpers (moved from embed.py) -----------------
HEADING_PAT = re.compile(
    r"^(?:[A-Z][\w'\-]+(?:\s+[A-Z][\w'\-]+){0,6}|[A-Z][A-Z\s'\-]{3,})$|(?:\b(?:Traits|Features|Spellcasting|Equipment|Proficiencies|Actions|Feats|Spells)\b)$",
    re.MULTILINE,
)

def split_sections(text: str) -> List[Tuple[str, str]]:
    paras = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    sections: List[Tuple[str, List[str]]] = []
    current_title = None
    current: List[str] = []
    for p in paras:
        if len(p) <= 120 and HEADING_PAT.search(p):
            if current:
                sections.append((current_title or "", current))
                current = []
            current_title = p
        else:
            current.append(p)
    if current:
        sections.append((current_title or "", current))
    return [(title, "\n\n".join(body)) for title, body in sections]

def sentence_split_keep_delims(text: str) -> List[str]:
    parts = re.split(r"([\.!?][\)\"'\]]*)\s+(?=[A-Z\(\[\"'])", text)
    if len(parts) <= 1:
        return [text]
    out: List[str] = []
    left = parts[0]
    for i in range(1, len(parts), 2):
        delim = parts[i]
        right = parts[i+1] if i + 1 < len(parts) else ""
        sent = (left + delim).strip()
        if sent:
            out.append(sent)
        left = right
    if left.strip():
        out.append(left.strip())
    return out

def pack_sentences(text: str, chunk_size: int, overlap: int) -> List[str]:
    sents = [s.strip() for s in sentence_split_keep_delims(text) if s.strip()]
    if len(sents) <= max(2, len(text) // (chunk_size * 2)):
        chunks: List[str] = []
        i = 0
        while i < len(text):
            end = min(len(text), i + chunk_size)
            j = end
            while j > i and j < len(text) and not text[j].isspace():
                j -= 1
            if j <= i:
                j = end
            chunk = text[i:j].strip()
            if chunk:
                chunks.append(chunk)
            i = max(j - overlap, i + 1)
        return chunks
    chunks: List[str] = []
    buf: List[str] = []
    buf_len = 0
    for s in sents:
        if len(s) > chunk_size:
            parts = re.split(r"(?<=[,;:\-•])\s+", s)
            for part in parts:
                p = part.strip()
                if not p:
                    continue
                if len(p) > chunk_size:
                    k = 0
                    while k < len(p):
                        sub = p[k:k+chunk_size]
                        if sub:
                            if buf:
                                chunks.append(" ".join(buf)); buf, buf_len = [], 0
                            chunks.append(sub)
                        k += chunk_size - overlap if overlap < chunk_size else chunk_size
                    continue
                if not buf:
                    buf, buf_len = [p], len(p)
                elif buf_len + 1 + len(p) <= chunk_size:
                    buf.append(p); buf_len += 1 + len(p)
                else:
                    chunks.append(" ".join(buf)); buf, buf_len = [p], len(p)
            continue
        if not buf:
            buf = [s]; buf_len = len(s); continue
        if buf_len + 1 + len(s) <= chunk_size:
            buf.append(s); buf_len += 1 + len(s)
        else:
            chunks.append(" ".join(buf))
            if overlap > 0:
                kept: List[str] = []
                total = 0
                for prev in reversed(buf):
                    if total + len(prev) + 1 > overlap and kept:
                        break
                    kept.insert(0, prev)
                    total += len(prev) + 1
                buf = kept + [s]
                buf_len = sum(len(x) for x in kept) + (len(kept) - 1 if kept else 0) + (1 if kept else 0) + len(s)
            else:
                buf = [s]; buf_len = len(s)
    if buf:
        chunks.append(" ".join(buf))
    return chunks

def smart_chunk_text(text: str, chunk_size: int, overlap: int) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    total_len = len(text)
    sections = split_sections(text)
    if not sections:
        for ch in pack_sentences(text, chunk_size, overlap):
            out.append(("", ch))
        if len(out) < max(3, total_len // (chunk_size * 2)):
            out = [("", c) for c in pack_sentences(text, chunk_size, overlap)]
        return out
    for title, body in sections:
        for ch in pack_sentences(body, chunk_size, overlap):
            out.append((title, ch))
    if len(out) < max(3, total_len // (chunk_size * 2)):
        out = [("", c) for c in pack_sentences(text, chunk_size, overlap)]
    return out

def chunk_by_chars(text: str, chunk_size: int, overlap: int) -> List[str]:
    chunks: List[str] = []
    i = 0
    n = len(text)
    if chunk_size <= 0:
        return [text] if text else []
    while i < n:
        end = min(n, i + chunk_size)
        j = end
        while j > i and j < n and not text[j].isspace():
            j -= 1
        if j <= i:
            j = end
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j >= n:
            break
        i = max(j - overlap, i + 1)
    return chunks

def load_pdf_pages(path: str, x_tolerance: float = 2.0, y_tolerance: float = 3.0, use_text_flow: bool = True) -> List[str]:
    out: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            txt = page.extract_text(x_tolerance=x_tolerance, y_tolerance=y_tolerance, use_text_flow=use_text_flow) or ""
            out.append(txt)
    return out

def extract_pages_with_headings(path: str, size_boost: float = 1.25) -> List[str]:
    pages_text: List[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(extra_attrs=["size", "fontname", "top", "bottom", "x0", "x1"]) or []
            if not words:
                pages_text.append(page.extract_text() or "")
                continue
            # Determine body font size as the mode of rounded sizes
            sizes = [round(w.get("size", 0)) for w in words if w.get("size")]
            body = max(set(sizes), key=sizes.count) if sizes else 10
            # Group words into lines by top coordinate
            lines = {}
            for w in words:
                top = int(round(float(w.get("top", 0))))
                lines.setdefault(top, []).append(w)
            out_lines: List[str] = []
            for top in sorted(lines.keys()):
                ws = sorted(lines[top], key=lambda w: float(w.get("x0", 0)))
                # Geometry-aware join: avoid inserting spaces between tight glyphs (prevents s p a c e d text)
                line_parts: List[str] = []
                prev_x1: float | None = None
                for w in ws:
                    t = w.get("text", "")
                    x0 = float(w.get("x0", 0) or 0)
                    x1 = float(w.get("x1", 0) or 0)
                    if prev_x1 is None:
                        line_parts.append(t)
                    else:
                        gap = x0 - prev_x1
                        if gap < 1.0:
                            # No space if glyphs are essentially touching
                            line_parts.append(t)
                        else:
                            line_parts.append(" "+t)
                    prev_x1 = x1
                text = ("".join(line_parts)).strip()
                if not text:
                    continue
                avg_size = sum(float(w.get("size", body)) for w in ws) / len(ws)
                # Treat short, large-size lines as headings
                if len(text) <= 120 and avg_size >= body * size_boost:
                    out_lines.append("")
                    out_lines.append(text)
                    out_lines.append("")
                else:
                    out_lines.append(text)
            pages_text.append("\n".join(out_lines))
    return pages_text

def stitch_page_runs(pages: List[str]) -> str:
    def ends_mid_sentence(text: str) -> bool:
        t = text.rstrip()
        if not t:
            return False
        # If ends with hyphen or no terminal punctuation, treat as mid-sentence
        if t.endswith("-"):
            return True
        # Ends with terminal punctuation (optionally followed by closing ) ] or quotes)
        return not re.search(r"[\.\?!][\)\]\"'\s]*$", t)

    def starts_continuation(text: str) -> bool:
        t = text.lstrip()
        if not t:
            return False
        return bool(re.match(r"^[a-z\(\[\"'—-]", t))

    buf: List[str] = []
    for i, raw in enumerate(pages):
        s = (raw or "").strip()
        if not buf:
            buf.append(s)
            continue
        prev = buf[-1]
        if ends_mid_sentence(prev) or starts_continuation(s):
            # Join with space and fix hyphen-through-page
            prev = re.sub(r"-\s*$", "", prev)
            s = re.sub(r"^[\s-]+", "", s)
            buf[-1] = prev + " " + s
        else:
            buf.append(s)
    return "\n\n".join(buf)

# --- LLM factory -----------------------------------------------
def get_llm(settings: Settings):
    if settings.llm_provider.lower() == "ollama":
        return ChatOllama(model=settings.ollama_model, temperature=0.7)
    elif settings.llm_provider.lower() == "openai":
        return ChatOpenAI(model=settings.openai_model, temperature=0.4)
    else:
        raise RuntimeError("Unsupported LLM_PROVIDER")
