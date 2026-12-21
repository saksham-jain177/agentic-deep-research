import streamlit as st
from main import run_research  # Import run_research from main.py
from draft_agent import format_citation, STYLE_TEMPLATES  # Add this import
from cost_estimator import estimate_research_cost  # Cost estimation
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, HRFlowable,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER
import io
import json
import html
import requests
import datetime
import logging
import re
import os
import time
from dotenv import load_dotenv
from docx import Document

# Explicit opt-in only. When enabled, the Streamlit app skips every provider
# status/model/key-validation request and serves only deterministic demo data.
WEBAPP_MOCK_MODE = os.getenv("WEBAPP_MOCK_MODE", "false").strip().lower() in {
    "1", "true", "yes", "on"
}
from docx.shared import Pt, Inches

# Set up logging
logging.basicConfig(filename="research_agent.log", level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Redact API-key-shaped secrets from everything written to the log
from log_redaction import install_redaction_filter
install_redaction_filter()

# Initialize all session state variables at the top
if "research_data" not in st.session_state:
    st.session_state.research_data = None
if "response" not in st.session_state:
    st.session_state.response = None
if "pdf_buffer" not in st.session_state:
    st.session_state.pdf_buffer = None
if "word_buffer" not in st.session_state:
    st.session_state.word_buffer = None
if "writing_style" not in st.session_state:
    st.session_state.writing_style = "Academic"
if "language" not in st.session_state:
    st.session_state.language = "English"
if "citation_format" not in st.session_state:
    st.session_state.citation_format = "APA"
if "target_word_count" not in st.session_state:
    st.session_state.target_word_count = 1000  # Default value
if "__busy__" not in st.session_state:
    st.session_state["__busy__"] = False
if "__trigger__" not in st.session_state:
    st.session_state["__trigger__"] = False

# Inject custom CSS for improved readability and aesthetics
st.markdown("""
    <style>
    /* Base styling - Futuristic Dark Theme */
    .stApp {
        background-color: #0d1117;
        color: #e6edf3;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        line-height: 1.6;
    }
    
    /* Typography */
    h1 {
        color: #58a6ff;
        font-size: 2.5rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin-bottom: 1.5rem;
        padding-bottom: 0.6rem; /* Removed bottom border to avoid double line */
        text-shadow: 0 0 15px rgba(88, 166, 255, 0.5);
    }
    
    h2 {
        color: #79c0ff;
        font-size: 1.8rem;
        font-weight: 600;
        margin-top: 1.8rem;
        margin-bottom: 1rem;
    }
    
    h3 {
        color: #a5d6ff;
        font-size: 1.4rem;
        font-weight: 500;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }
    
    p, li {
        font-size: 1rem;
        color: #c9d1d9;
        line-height: 1.7;
    }
    
    /* Text input styling */
    .stTextInput > div > input {
        background-color: #161b22;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 8px;
        box-shadow: 0 0 5px rgba(31, 111, 235, 0.2);
        padding: 12px 16px;
        font-size: 1rem;
        transition: all 0.2s ease;
    }
    
    .stTextInput > div > input:focus {
        border-color: #1f6feb;
        box-shadow: 0 0 10px rgba(31, 111, 235, 0.4);
        outline: none;
    }
    
    /* Button styling (Clean & Modern) */
    .stButton > button {
        background-color: #1f6feb;
        color: white;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.5rem 1.5rem;
        border: 1px solid rgba(255,255,255,0.1);
        transition: background-color 0.2s;
        overflow: hidden; /* Prevent pseudo-elements from leaking into background */
        position: relative;
    }
    
    .stButton > button:hover {
        background-color: #388bfd;
    }
    
    .stButton > button:disabled {
        background-color: #21262d !important;
        color: #8b949e !important;
        border-color: #30363d !important;
    }
    
    .stButton > button::after {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: rgba(255, 255, 255, 0.1);
        transform: rotate(30deg);
        transition: transform 0.3s ease;
    }
    
    .stButton > button:hover::after {
        transform: rotate(30deg) translate(-10%, -10%);
    }
    
    /* Download button styling (for Downloading PDF... 📄 button) */
    .stDownloadButton > button {
        background: linear-gradient(45deg, #065f46, #0ea5e9);
        color: white;
        font-weight: 600;
        padding: 0.7rem 2rem;
        border-radius: 8px;
        border: none;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 0 15px rgba(14, 165, 233, 0.5);
        position: relative;
        overflow: hidden; /* Prevent pseudo-elements from leaking into background */
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 1rem;
        margin-top: 0.5rem;
    }
    
    .stDownloadButton > button:hover {
        box-shadow: 0 0 25px rgba(14, 165, 233, 0.7);
        background: linear-gradient(45deg, #0ea5e9, #065f46);
    }
    
    .stDownloadButton > button:active {
        box-shadow: 0 0 10px rgba(14, 165, 233, 0.3);
    }
    
    .stDownloadButton > button::after {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: rgba(255, 255, 255, 0.1);
        transform: rotate(30deg);
        transition: transform 0.3s ease;
    }
    
    .stDownloadButton > button:hover::after {
        transform: rotate(30deg) translate(-10%, -10%);
    }
    
    /* Custom Selectbox styling */
    .custom-select-wrapper {
        position: relative;
        width: 100%;
        font-size: 1rem;
    }
    
    .custom-select {
        background: linear-gradient(45deg, #065f46, #0ea5e9);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 8px;
        padding: 10px;
        font-size: 1rem;
        transition: all 0.3s ease;
        box-shadow: 0 0 10px rgba(14, 165, 233, 0.3);
        width: 100%;
        cursor: pointer;
        appearance: none;
        -webkit-appearance: none;
        -moz-appearance: none;
    }
    
    .custom-select:hover {
        box-shadow: 0 0 15px rgba(14, 165, 233, 0.5);
        transform: translateY(-2px) scale(1.02);
        background: linear-gradient(45deg, #0ea5e9, #065f46);
    }
    
    .custom-select:focus {
        outline: none;
        box-shadow: 0 0 15px rgba(14, 165, 233, 0.5);
    }
    
    /* Custom arrow for the dropdown */
    .custom-select-wrapper::after {
        content: '\\25BC'; /* Unicode for down arrow */
        position: absolute;
        right: 15px;
        top: 50%;
        transform: translateY(-50%);
        color: white;
        font-size: 1rem;
        pointer-events: none;
    }
    
    /* Dropdown menu styling */
    .custom-select option {
        background: #161b22;
        color: #ffffff;
        font-weight: 500;
        border: 1px solid #1f6feb;
        border-radius: 8px;
        box-shadow: 0 0 5px rgba(14, 165, 233, 0.2);
        padding: 10px;
    }
    
    .custom-select option:hover {
        background: linear-gradient(45deg, #0ea5e9, #065f46);
        color: white;
        box-shadow: 0 0 10px rgba(14, 165, 233, 0.3);
    }
    
    /* Ensure selectboxes are visible (we use native Streamlit controls) */
    .stSelectbox { display: block !important; }
    
    /* Sidebar styling */
    .stSidebar {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    .stSidebar .stMarkdown {
        color: #c9d1d9 !important;
    }
    
    .stSidebar h2 {
        color: #58a6ff;
        font-size: 1.4rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #30363d;
        text-shadow: 0 0 10px rgba(88, 166, 255, 0.3);
    }
    
    /* Status indicators in sidebar */
    .stSidebar .stSuccess {
        background: linear-gradient(90deg, #033a2c, #065f46) !important;
        color: #ecfdf5 !important;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 500;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        box-shadow: 0 0 10px rgba(6, 95, 70, 0.4);
        border-left: 3px solid #10b981;
    }
    
    .stSidebar .stError {
        background: linear-gradient(90deg, #770b0b, #9a1515) !important;
        color: #fee2e2 !important;
        padding: 10px 15px;
        border-radius: 8px;
        font-weight: 500;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        box-shadow: 0 0 10px rgba(185, 28, 28, 0.4);
        border-left: 3px solid #ef4444;
    }
    
    /* JSON/Code block styling */
    .stCodeBlock {
        background-color: #0d1117;
        color: #c9d1d9;
        border-radius: 8px;
        padding: 1.2rem;
        font-family: 'Fira Code', 'JetBrains Mono', 'Consolas', monospace;
        font-size: 0.9rem;
        line-height: 1.6;
        overflow-x: auto;
        border: 1px solid #30363d;
        box-shadow: inset 0 0 10px rgba(0, 0, 0, 0.2);
    }
    
    /* Progress bar - keep Streamlit defaults for correct fill behavior */
    .stProgress > div > div { height: 0.6rem !important; border-radius: 1rem; }
    .stProgress > div > div > div { border-radius: 1rem; }
    
    /* Notification messages */
    .stSuccess {
        background-color: rgba(6, 95, 70, 0.2) !important;
        color: #34d399 !important;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #10b981;
        margin: 1rem 0;
        font-size: 1rem;
        box-shadow: 0 0 10px rgba(6, 95, 70, 0.2);
    }
    
    .stInfo {
        background-color: rgba(37, 99, 235, 0.2) !important;
        color: #93c5fd !important;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
        margin: 1rem 0;
        font-size: 1rem;
        box-shadow: 0 0 10px rgba(37, 99, 235, 0.2);
    }
    
    .stWarning {
        background-color: rgba(217, 119, 6, 0.2) !important;
        color: #fbbf24 !important;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #f59e0b;
        margin: 1rem 0;
        font-size: 1rem;
        box-shadow: 0 0 10px rgba(217, 119, 6, 0.2);
    }
    
    .stError {
        background-color: rgba(185, 28, 28, 0.2) !important;
        color: #f87171 !important;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ef4444;
        margin: 1rem 0;
        font-size: 1rem;
        box-shadow: 0 0 10px rgba(185, 28, 28, 0.2);
    }
    
    /* JSON display */
    .stJson {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 1.2rem;
        margin: 1rem 0;
        box-shadow: 0 0 15px rgba(0, 0, 0, 0.2);
    }
    
    /* Download button container */
    .download-btn-container {
        margin-top: 1rem;
        text-align: center;
    }
    
    /* Format description */
    .format-description {
        margin-top: 0.5rem;
        font-size: 0.9rem;
        color: #a5d6ff;
        text-align: center;
        transition: opacity 0.3s ease;
    }
    
    /* Spinner */
    .stSpinner > div {
        border-color: #0ea5e9 !important;
        border-bottom-color: transparent !important;
        filter: drop-shadow(0 0 8px rgba(14, 165, 233, 0.6));
    }
    
    /* Feedback textarea */
    .stTextArea > div > textarea {
        background-color: #161b22;
        color: #c9d1d9;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px;
        font-size: 0.9rem;
        line-height: 1.5;
        resize: vertical;
        box-shadow: 0 0 5px rgba(31, 111, 235, 0.2);
    }
    
    .stTextArea > div > textarea:focus {
        border-color: #1f6feb;
        box-shadow: 0 0 10px rgba(31, 111, 235, 0.4);
        outline: none;
    }
    
    /* General spacing and containers */
    .main .block-container {
        padding: 2rem 1.5rem;
        max-width: 960px;
    }
    
    .stMarkdown {
        margin-bottom: 1.5rem;
    }
    
    /* Custom glowing effects and futuristic touches */
    .stApp::before {
        content: "";
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: radial-gradient(circle at top right, rgba(14, 165, 233, 0.05), transparent 60%);
        pointer-events: none;
        z-index: -1;
    }
    
    /* Title underline animation */
    h1::after {
        content: '';
        display: block;
        position: relative; /* Changed from absolute to prevent overlap */
        height: 2px;
        width: 100px;
        max-width: 100%;
        background: #1f6feb;
        margin-top: 5px;
        background: linear-gradient(90deg, #1f6feb, transparent);
    }
    
    /* Limit size of headings inside results to prevent "Huge Bold" looks */
    .stExpander h1, .stExpander h2, .stExpander h3 {
        font-size: 1.2rem !important;
        margin-top: 1rem !important;
        margin-bottom: 0.5rem !important;
        border: none !important;
    }
    
    .stExpander strong {
        color: #58a6ff;
    }
    </style>
    """, unsafe_allow_html=True)

def _clean_analysis_text(text):
    """Deep cleaning for Analysis sections to handle LLM artifacts."""
    if not isinstance(text, str):
        return ""
    t = text.strip()
    
    # Aggressive: Strip outer bolding that wraps EVERYTHING
    # Sometimes LLMs do: ** \n content \n **
    if (t.startswith("**") and t.endswith("**")) or (t.startswith("__") and t.endswith("__")):
        # Only strip if it's a long block, otherwise it might be a legitimate single-word bold
        if len(t) > 100:
            t = t[2:-2].strip()

    # Remove redundant headings that repeat the section title (H1, H2, H3)
    # Often the LLM starts with "# Analysis" or "## Discussion"
    t = re.sub(r'^(#|##|###)\s+[^\n]+\n*', '', t) 
    
    # Fix mashed-together tables: "Text | Col1 | Col2 |" -> "Text\n\n| Col1 | Col2 |"
    # Look for sentences ending in punctuation followed by a pipe
    t = re.sub(r'([\.!?。！？])\s*(\|)', r'\1\n\n\2', t)
    
    lines = t.split('\n')
    new_lines = []
    for line in lines:
        line_stripped = line.strip()
        # If a line looks like a table row but has leading text
        if "|" in line_stripped and not line_stripped.startswith("|") and line_stripped.count('|') >= 2:
            parts = re.split(r"(?=\|)", line, 1) # Split at first |
            new_lines.append(parts[0].strip())
            new_lines.append("") # spacer
            new_lines.append(parts[1].strip())
        else:
            new_lines.append(line)
    
    # Repair missing table dividers
    temp_lines = new_lines
    new_lines = []
    i = 0
    while i < len(temp_lines):
        line = temp_lines[i]
        line_stripped = line.strip()
        if line_stripped.startswith('|') and line_stripped.count('|') >= 3:
            # Possible table line
            is_divider = '---' in line_stripped or (line_stripped.count('-') > 5 and '|' in line_stripped)
            new_lines.append(line)
            
            # If this is a header (not a divider) and there's no divider next, inject one
            if not is_divider:
                has_divider = False
                if i + 1 < len(temp_lines):
                    next_line = temp_lines[i+1].strip()
                    if next_line.startswith('|') and ('---' in next_line or '-|' in next_line):
                        has_divider = True
                
                if not has_divider:
                    # Only inject if it looks like a header (3+ pipes)
                    num_col = line_stripped.count('|') - 1
                    divider = "|" + "|".join(["---"] * num_col) + "|"
                    new_lines.append(divider)
        else:
            new_lines.append(line)
        i += 1
        
    t = "\n".join(new_lines)
    
    # Fix BibTeX blocks: isolate them and ensure they are code blocks or clean text
    if "bibtex" in t.lower():
        # If it looks like raw bibtex without code blocks, wrap it
        if "@" in t and "{" in t and "```" not in t:
            t = re.sub(r'(@[a-zA-Z]+\{[^}]+})', r'\n```bibtex\n\1\n```\n', t)

    # Ensure consistent spacing
    t = re.sub(r'\n{3,}', '\n\n', t)
    
    return t.strip()

# Function to check OpenRouter status (cached to avoid a live network call
# on every Streamlit rerun)
@st.cache_data(ttl=120, show_spinner=False)
def check_openrouter_status():
    """Check if OpenRouter API is operational."""
    try:
        response = requests.get("https://openrouter.ai/api/v1/models", timeout=5)
        return response.status_code == 200
    except Exception as e:
        logging.error(f"Failed to check OpenRouter status: {str(e)}")
        return False

# Function to add page numbers to the PDF
def on_page(canvas, doc):
    page_num = canvas.getPageNumber()
    text = f"Page {page_num}"
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(colors.grey)
    canvas.drawRightString(doc.rightMargin + doc.width, doc.bottomMargin - 10, text)
    canvas.restoreState()

def format_reference_for_pdf(ref_text):
    """Normalize one bibliography entry for PDF output.

    Keeps the title and the authoritative [n] marker; drops an empty
    "(n.d.)" placeholder, which reads as broken metadata. Earlier versions
    rebuilt the entry from date+URL alone and silently discarded the title.
    """
    text = " ".join(str(ref_text).split())
    return re.sub(r"^(\[\d+\])\s*\(n\.d\.\)\.\s*", r"\1 ", text)

# Function to generate PDF with proper formatting and cover page
def _pdf_escape(text: str) -> str:
    """Escape XML/HTML special characters for reportlab Paragraph text.

    reportlab parses Paragraph text as mini-HTML, so raw web content
    containing <, >, & or malformed tags breaks rendering or injects
    markup. Escape first, then apply our own <b>/<br/> formatting on top.
    """
    return html.escape(str(text), quote=False)


def _reference_line(number: int, ref) -> str:
    """Render one bibliography entry without printing its number twice.

    draft_agent stamps the authoritative `[n]` on each reference so the
    printed number matches the inline markers in the body. The ordinal prefix
    is kept only as a fallback for styles that carry no marker (BibTeX).
    """
    text = str(ref)
    return text if re.match(r"^\[\d+\]", text) else f"{number}. {text}"


PDF_AUTHOR = "Deep Research AI Agent"


def _pdf_inline(text) -> str:
    """Escape reportlab markup, then apply our own inline markdown.

    Web/LLM content carries **bold**, *italics* and adjacent citation
    markers like [1][2]. Escape first so only tags we add are parsed.
    """
    t = _pdf_escape(text)
    t = re.sub(r"\*{3,4}([^*\n]{1,140}?)\*{3,4}", r"<b>\1</b>", t)
    t = re.sub(r"\*\*([^*\n]{1,140}?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\*)\*([^*\n]{1,140}?)\*(?!\*)", r"<i>\1</i>", t)

    def _merge_citations(match):
        numbers = []
        for number in re.findall(r"\d+", match.group(0)):
            if number not in numbers:
                numbers.append(number)
        return "[" + ", ".join(numbers) + "]"

    # Models emit stacks as [1][2], [1] [2] or [1], [2]; print one group.
    return re.sub(r"\[\d+\](?:\s*[,;]?\s*(?:and\s+)?\[\d+\])+", _merge_citations, t)


def _pdf_source_excerpt(text, limit: int = 600) -> str:
    """One-paragraph source excerpt with scraped markdown artifacts removed."""
    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", str(text))
    s = re.sub(r"(?m)^\s*[-*+]\s+", "• ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + " […]"
    return s


def _pdf_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name="ReportTitle", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=20, leading=25, spaceAfter=4, textColor=colors.HexColor("#111111"),
    ))
    styles.add(ParagraphStyle(
        name="ReportMeta", parent=styles["Normal"], fontSize=10.5, leading=15,
        alignment=TA_CENTER, textColor=colors.HexColor("#333333"),
    ))
    styles.add(ParagraphStyle(
        name="ReportQuery", parent=styles["Normal"], fontSize=12.5, leading=17,
        alignment=TA_CENTER, spaceBefore=10, spaceAfter=2,
        textColor=colors.HexColor("#1f3a5f"),
    ))
    styles.add(ParagraphStyle(
        name="SectionHeading", parent=styles["Heading1"], fontName="Helvetica-Bold",
        fontSize=14, leading=18, spaceBefore=14, spaceAfter=6,
        textColor=colors.HexColor("#1a1a1a"),
    ))
    styles.add(ParagraphStyle(
        name="SubHeading", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=11.5, leading=15, spaceBefore=10, spaceAfter=4,
    ))
    styles.add(ParagraphStyle(
        name="ReportBody", parent=styles["BodyText"], fontSize=10, leading=14,
        spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="ListItem", parent=styles["BodyText"], fontSize=10, leading=14,
        leftIndent=18, bulletIndent=4, spaceAfter=3,
    ))
    styles.add(ParagraphStyle(
        name="NestedListItem", parent=styles["BodyText"], fontSize=9.5, leading=13,
        leftIndent=36, spaceAfter=2, textColor=colors.HexColor("#444444"),
    ))
    styles.add(ParagraphStyle(
        name="Reference", parent=styles["BodyText"], fontSize=9.5, leading=12.5,
        leftIndent=24, firstLineIndent=-24, spaceAfter=8,
    ))
    styles.add(ParagraphStyle(
        name="TableText", parent=styles["BodyText"], fontSize=8.5, leading=11,
        spaceAfter=0,
    ))
    styles.add(ParagraphStyle(
        name="SourceTitle", parent=styles["Normal"], fontName="Helvetica-Bold",
        fontSize=9, leading=12, spaceBefore=6, spaceAfter=2,
    ))
    styles.add(ParagraphStyle(
        name="SourceText", parent=styles["BodyText"], fontSize=8, leading=10.5,
        spaceAfter=4, textColor=colors.HexColor("#444444"),
    ))
    styles.add(ParagraphStyle(
        name="Monospace", parent=styles["BodyText"], fontName="Courier",
        fontSize=8, leading=10, spaceAfter=12,
    ))
    return styles


def _pdf_table(lines, styles, width):
    """Render a pipe-delimited markdown table as a real reportlab table."""
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue
        rows.append(cells)
    if not rows:
        return None
    cols = max(len(r) for r in rows)
    rendered = []
    for idx, cells in enumerate(rows):
        cells = cells + [""] * (cols - len(cells))
        rendered.append([
            Paragraph(_pdf_inline(c), styles["TableText"]) for c in cells
        ])
    table = Table(rendered, colWidths=[width / cols] * cols, repeatRows=1)
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8c8c8")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


# Ordered markers are 1-2 digits so a sentence starting with a year
# ("2026. ...") is body text, not a list item numbered 2026.
_PDF_LIST_RE = re.compile(r"^(\s*)(?:(\d{1,2})[.)]|[-*+•])\s+(.*)$")


def _pdf_add_markdown(story, text, styles, width, skip_heading=None):
    """Append markdown-ish report text as headings, lists, tables, paragraphs."""
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    buffer = []
    heading_seen = False

    def flush():
        if buffer:
            joined = " ".join(buffer).strip()
            if joined:
                story.append(Paragraph(_pdf_inline(joined), styles["ReportBody"]))
            buffer.clear()

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            flush()
            i += 1
            continue
        if re.fullmatch(r"[-*_]{3,}", stripped):
            flush()
            i += 1
            continue

        md_heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if md_heading:
            flush()
            title = md_heading.group(2).strip()
            duplicate = (
                skip_heading and not heading_seen
                and title.lower() == str(skip_heading).lower()
            )
            heading_seen = True
            if title and not duplicate:
                story.append(Paragraph(_pdf_inline(title), styles["SubHeading"]))
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < len(lines) and re.match(
            r"^\|?\s*:?-{2,}", lines[i + 1].strip()
        ):
            flush()
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            table = _pdf_table(block, styles, width)
            if table is not None:
                story.append(table)
                story.append(Spacer(1, 8))
            continue

        list_match = _PDF_LIST_RE.match(lines[i])
        if list_match:
            flush()
            indent, number, content = list_match.groups()
            nested = len(indent.expandtabs(4)) >= 2
            style = styles["NestedListItem"] if nested else styles["ListItem"]
            marker = f"{number}." if number else "•"
            if content.strip():
                story.append(Paragraph(f"{marker} {_pdf_inline(content)}", style))
            i += 1
            continue

        buffer.append(stripped)
        i += 1

    flush()


def _pdf_cover(query, deep_research, styles):
    mode = "Deep Research" if deep_research else "Quick Research"
    title = " ".join(str(query).split()).strip() or "Research Report"
    if len(title) > 140:
        title = title[:137].rstrip() + "..."
    return [
        Spacer(1, 36),
        Paragraph("RESEARCH REPORT", styles["ReportMeta"]),
        Spacer(1, 6),
        Paragraph(_pdf_escape(title), styles["ReportTitle"]),
        HRFlowable(
            width="55%", thickness=0.8, color=colors.HexColor("#8899aa"),
            spaceBefore=6, spaceAfter=14, hAlign="CENTER",
        ),
        Spacer(1, 18),
        Paragraph(
            f"Date: {datetime.date.today().strftime('%B %d, %Y')}",
            styles["ReportMeta"],
        ),
        Paragraph(f"Author: {PDF_AUTHOR}", styles["ReportMeta"]),
        Paragraph(f"Mode: {mode}", styles["ReportMeta"]),
        PageBreak(),
    ]


def _build_report_story(query, data, summary, deep_research, styles, width):
    """Assemble the report flowables: cover, sections, references, appendix."""
    parsed = None
    if isinstance(summary, str) and summary.strip().startswith('{'):
        try:
            parsed = json.loads(summary)
        except json.JSONDecodeError:
            pass

    story = _pdf_cover(query, deep_research, styles)

    references = []
    if parsed:
        for section in parsed.get("sections", []):
            title = str(section.get("title") or "Section").strip()
            content = str(section.get("content") or "")
            if not content.strip():
                continue
            story.append(Paragraph(_pdf_inline(title), styles["SectionHeading"]))
            _pdf_add_markdown(story, content, styles, width, skip_heading=title)
        references = parsed.get("references") or []
    else:
        # Plain-text fallback: **Heading** blocks become section headings and
        # a "References" heading switches the parser to bibliography mode.
        text = summary if isinstance(summary, str) else ""
        current_heading = None
        for block in text.split("\n\n"):
            stripped = block.strip()
            if not stripped:
                continue
            if stripped.startswith("**") and stripped.endswith("**"):
                current_heading = stripped.strip("**").rstrip(":").strip()
                if current_heading.lower() == "references":
                    continue
                story.append(Paragraph(
                    _pdf_inline(current_heading), styles["SectionHeading"]
                ))
            elif current_heading and current_heading.lower() == "references":
                references.extend(
                    line.strip() for line in stripped.split("\n") if line.strip()
                )
            elif current_heading:
                _pdf_add_markdown(
                    story, stripped, styles, width, skip_heading=current_heading
                )

    if references:
        story.append(PageBreak())
        story.append(Paragraph("References", styles["SectionHeading"]))
        for i, ref in enumerate(references, 1):
            formatted_ref = format_reference_for_pdf(str(ref))
            if formatted_ref:
                story.append(Paragraph(
                    _pdf_escape(_reference_line(i, formatted_ref)),
                    styles["Reference"],
                ))

    # Source excerpts belong in an appendix; they are evidence, not prose.
    if data:
        story.append(PageBreak())
        story.append(Paragraph("Appendix: Source Excerpts", styles["SectionHeading"]))
        story.append(Paragraph(
            "Raw extracts from the sources consulted, kept for traceability.",
            styles["SourceText"],
        ))
        for item in data:
            if not isinstance(item, dict):
                continue
            story.append(Paragraph(
                _pdf_inline(str(item.get("title") or "Source")),
                styles["SourceTitle"],
            ))
            excerpt = _pdf_source_excerpt(item.get("content", ""))
            if excerpt:
                story.append(Paragraph(_pdf_escape(excerpt), styles["SourceText"]))
            url = str(item.get("url") or "").strip()
            if url:
                story.append(Paragraph(_pdf_escape(url), styles["SourceText"]))

    return story


def generate_pdf(query, data, summary, deep_research=False):
    """Generate a formatted PDF research report.

    Layout: cover block, one heading per report section, markdown headings /
    lists / tables inside sections rendered as real structure, hanging-indent
    references. Raw source excerpts go to an appendix instead of leading the
    report, so the document reads like a report rather than a scrape dump.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        topMargin=64,
        bottomMargin=64,
        leftMargin=64,
        rightMargin=64,
    )
    doc.title = f"Research report: {query}"[:120]
    doc.author = PDF_AUTHOR
    doc.subject = "Deep research report"
    styles = _pdf_styles()
    story = _build_report_story(
        query, data, summary, deep_research, styles, doc.width
    )

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    buffer.seek(0)
    return buffer

# Helper function to add text with bold formatting to Word paragraphs
def _add_text_with_bold(paragraph, text):
    """Add text to a Word paragraph with bold markdown formatting."""
    import re
    # Split on bold markers, but limit to reasonable length spans
    parts = re.split(r'(\*\*[^*]{1,100}?\*\*)', text)
    for part in parts:
        if part.startswith('**') and part.endswith('**'):
            # Bold text
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part:
            # Regular text
            paragraph.add_run(part)

# Function to generate Word document
def generate_docx(query, data, summary, deep_research=False):
    """Generate a Word document with query, data, and summary."""
    # Parse JSON if needed
    parsed = None
    if isinstance(summary, str) and summary.strip().startswith('{'):
        try:
            parsed = json.loads(summary)
        except json.JSONDecodeError:
            pass
    
    doc = Document()
    doc.add_heading("Deep Research AI Agent Report", 0)
    doc.add_paragraph(f"Query: {query}")
    doc.add_paragraph(f"Date: {datetime.date.today().strftime('%B %d, %Y')}")
    doc.add_paragraph(f"Author: Deep Research AI Agent")
    doc.add_paragraph(f"Mode: {'Deep Research' if deep_research else 'Quick Research'}")
    
    # Research Summary Section
    doc.add_heading("Research Summary", level=1)
    if data:
        for item in data:
            p = doc.add_paragraph()
            p.add_run(f"• {item['title']}").bold = True
            doc.add_paragraph(item['content'])
            doc.add_paragraph(f"Source: {item['url']}")
            doc.add_paragraph()  # Add spacing

    # Process content based on format
    if parsed:
        # Handle JSON format
        for section in parsed.get("sections", []):
            title = section.get("title", "Section")
            content = section.get("content", "")
            
            # Add section heading
            doc.add_heading(title, level=2)
            
            # First normalize **** to ** for consistent handling (limit to reasonable length)
            content = re.sub(r'\*{4}([^*]{1,100}?)\*{4}', r'**\1**', content)
            
            # Split into paragraphs
            paragraphs = content.split('\n\n')
            for para in paragraphs:
                if para.strip():
                    # Clean up any escaped newlines
                    para = para.replace('\\n', ' ')
                    # Check if this is a real numbered list (multiple numbered items)
                    lines = para.split('\n')
                    numbered_lines = [l for l in lines if re.match(r'^\d+\.\s', l.strip())]
                    
                    if len(numbered_lines) >= 2:  # It's a real list
                        # Add each line as a separate paragraph
                        for line in lines:
                            if line.strip():
                                p = doc.add_paragraph()
                                # Parse bold text
                                _add_text_with_bold(p, line.strip())
                                if re.match(r'^\d+\.\s', line.strip()):
                                    p.paragraph_format.space_after = Pt(18)  # Extra spacing for numbered items
                                else:
                                    p.paragraph_format.space_after = Pt(12)
                    else:
                        # Not a list, just a regular paragraph
                        p = doc.add_paragraph()
                        # Parse bold text
                        _add_text_with_bold(p, para.strip())
                        p.paragraph_format.space_after = Pt(12)
        
        # Add references
        refs = parsed.get("references", [])
        if refs:
            doc.add_page_break()
            doc.add_heading("References", level=2)
            for i, ref in enumerate(refs, 1):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.5)
                p.paragraph_format.first_line_indent = Inches(-0.5)
                p.paragraph_format.space_after = Pt(12)
                p.add_run(_reference_line(i, ref))
    else:
        # Fallback to old text processing
        sections = summary.split("\n\n") if isinstance(summary, str) else []
        current_heading = None
        references = []
        
        for section in sections:
            if section.startswith("**") and section.endswith("**"):
                current_heading = section.strip("**").rstrip(":")
                if current_heading != "References":
                    doc.add_heading(current_heading, level=2)
            else:
                if current_heading == "References":
                    refs = section.split("\n")
                    for ref in refs:
                        if ref.strip():
                            references.append(ref.strip())
                elif current_heading:
                    formatted_text = re.sub(r"\*\*(.*?)\*\*", r"\1", section)
                    p = doc.add_paragraph(formatted_text)
                    p.paragraph_format.space_after = Pt(12)

        if references:
            doc.add_page_break()
            doc.add_heading("References", level=2)
            for i, ref in enumerate(references, 1):
                formatted_ref = format_reference_for_pdf(ref)
                if formatted_ref:
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Inches(0.5)
                    p.paragraph_format.first_line_indent = Inches(-0.5)
                    p.paragraph_format.space_after = Pt(12)
                    p.add_run(_reference_line(i, formatted_ref))

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer

# Streamlit app setup
st.title("Deep Research AI Agent")
_top_model_notice = st.empty()
if WEBAPP_MOCK_MODE:
    st.warning(
        "OFFLINE DEMO MODE — this run uses a fixed climate/agriculture sample, "
        "not your query. No API keys, provider calls, or quota are used."
    )
st.write("Enter a query to research and get a detailed response using Tavily and OpenRouter.")

# Load .env dynamically on each run to reflect external changes
try:
    load_dotenv(override=True)
except Exception:
    pass

# Sidebar: Status and Info
st.sidebar.header("OpenRouter Status")
if WEBAPP_MOCK_MODE:
    st.sidebar.info("Skipped in offline demo mode; no provider request was made.")
elif check_openrouter_status():
    st.sidebar.success("Operational", icon="✅")
else:
    st.sidebar.error("Down", icon="❌")

st.sidebar.header("About")
st.sidebar.write("Dual-agent system using Tavily for research and OpenRouter for drafting with the model of your choosing.")
st.sidebar.write("Built with LangChain, LangGraph, and Streamlit.")

# ChromaDB Vector Store Toggle and Stats
st.sidebar.header("🧠 Memory (ChromaDB)")

# Check if vector store is available
try:
    from vector_store import get_vector_store
    vector_store_available = True
except ImportError:
    vector_store_available = False
    st.sidebar.info("Install chromadb and sentence-transformers to enable memory", icon="ℹ️")

if vector_store_available:
    # Toggle for enabling/disabling vector store
    enable_vector = st.sidebar.checkbox(
        "Enable Memory",
        value=os.getenv("ENABLE_VECTOR_STORE", "false").lower() == "true",
        help="Use local vector database to remember past research"
    )
    
    if enable_vector:
        # Set environment variable
        os.environ["ENABLE_VECTOR_STORE"] = "true"
        
        # Get vector store instance
        try:
            from vector_store import get_vector_store
            vs = get_vector_store()
            
            # Get stats for current language
            lang_map = {'English': 'en', 'Spanish': 'es', 'German': 'de'}
            current_lang = st.session_state.get('language', 'English')
            lang_code = lang_map.get(current_lang, 'en')
            
            stats = vs.get_stats(lang_code)
            
            # Display stats
            col1, col2 = st.sidebar.columns(2)
            with col1:
                st.metric("Active", stats['active'])
                st.metric("Sources", stats['sources'])
            with col2:
                st.metric("Expired", stats['expired'])
                st.metric("Summaries", stats['summaries'])
            
            # Show content type breakdown
            st.sidebar.caption(f"📰 News: {stats['news_content']} | 🌲 Evergreen: {stats['evergreen_content']}")
            
            # Management buttons
            col1, col2 = st.sidebar.columns(2)
            with col1:
                if st.button("Clear Expired", use_container_width=True):
                    cleared = vs.clear_expired()
                    st.sidebar.success(f"Cleared {cleared} expired items")
            with col2:
                if st.button("Clear All", use_container_width=True):
                    if vs.clear_all(lang_code):
                        st.sidebar.success("Memory cleared")
                    else:
                        st.sidebar.error("Failed to clear memory")
                        
        except Exception as e:
            st.sidebar.error(f"Vector store error: {str(e)[:100]}")
    else:
        os.environ["ENABLE_VECTOR_STORE"] = "false"


# Light cleanup for raw source content coming from the web
def _clean_source_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Normalize line endings
    t = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip raw HTML tags and flatten Markdown links so scraped pages
    # cannot turn entire snippet paragraphs into giant blue links.
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = t.replace("$", r"\$")
    
    # Drop common 'X min read' fragments
    t = re.sub(r"\b\d+\s*min\s*read\b", "", t, flags=re.IGNORECASE)
    
    # Replace lonely vertical bars used as separators with bullets
    t = re.sub(r"\s*\|\s*", " • ", t)
    
    # Ensure space after punctuation BUT NOT in decimal numbers (e.g. 4.6)
    # Match punctuation followed by non-space, only if not preceded AND followed by digits
    t = re.sub(r"(?<!\d)([\.,;:])(?!\s)|([\.,;:])(?!\s|(?<=\d.)\d)", r"\1\2 ", t)
    
    # Convert lone starting asterisks to proper bullet points for Markdown
    t = re.sub(r"^\s*\*\s*(?!\*)", "• ", t, flags=re.MULTILINE)
    
    # Ensure no outer bolding wraps the entire block
    t = t.strip()
    if (t.startswith("**") and t.endswith("**")) or (t.startswith("__") and t.endswith("__")):
        if len(t) > 100:
            t = t[2:-2].strip()
    
    # Strip leading headers on any line
    t = re.sub(r"^#+\s*", "", t, flags=re.MULTILINE).strip()

    return t


# API Keys gate & configuration
def _missing_api_keys(mock: bool = False):
    """Keys a live run needs; the offline demo makes no provider calls."""
    if mock:
        return []
    missing = []
    tav = os.getenv("TAVILY_API_KEY")
    router = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not tav:
        missing.append("TAVILY_API_KEY")
    if not router:
        missing.append("OPENROUTER_API_KEY or OPENAI_API_KEY")
    return missing

@st.cache_data(ttl=300, show_spinner=False)
def _validate_openrouter_key(key: str) -> bool:
    try:
        if not key:
            return False
        headers = {"Authorization": f"Bearer {key}"}
        r = requests.get("https://openrouter.ai/api/v1/models", headers=headers, timeout=10)
        return r.status_code == 200
    except Exception:
        return False

@st.cache_data(ttl=300, show_spinner=False)
def _validate_tavily_key(key: str) -> bool:
    try:
        if not key:
            return False
        # Format check only — a real search here would burn API credits on
        # every page render (cache miss). Tavily keys are 32-char alphanumeric
        # with the tvly- prefix.
        return key.startswith("tvly-") and len(key) >= 20
    except Exception:
        return False

def _persist_keys_to_env(env_updates: dict) -> bool:
    try:
        current = {}
        if os.path.exists(".env"):
            with open(".env", "r", encoding="utf-8") as f:
                for line in f:
                    if "=" in line and not line.strip().startswith("#"):
                        k, v = line.split("=", 1)
                        current[k.strip()] = v
        for k, v in env_updates.items():
            if v:
                current[k] = f"{k}={v}\n"
        with open(".env", "w", encoding="utf-8") as f:
            for _, line in current.items():
                f.write(line)
        return True
    except Exception as e:
        st.sidebar.error(f"Failed to write .env: {e}")
        return False

missing_keys = _missing_api_keys(mock=WEBAPP_MOCK_MODE)

st.sidebar.header("API Keys")
if WEBAPP_MOCK_MODE:
    st.sidebar.info("Skipped in offline demo mode; no keys required.")
elif missing_keys:
    st.sidebar.warning("Missing: " + ", ".join(missing_keys))
    with st.sidebar.expander("Add API Keys", expanded=True):
        tavily = st.text_input("TAVILY_API_KEY", type="password", key="tavily_key_input")
        router = st.text_input("OPENROUTER_API_KEY or OPENAI_API_KEY", type="password", key="router_key_input")
        persist = st.checkbox("Save to .env", value=False, key="persist_keys_checkbox")
        if st.button("Save API Keys", key="save_keys_btn"):
            if tavily:
                os.environ["TAVILY_API_KEY"] = tavily
            if router:
                # Prefer OpenRouter key name; user can alternatively use OPENAI_API_KEY
                os.environ.setdefault("OPENAI_BASE_URL", os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1")
                os.environ["OPENROUTER_API_KEY"] = router
            if persist:
                updates = {}
                if tavily:
                    updates["TAVILY_API_KEY"] = tavily
                if router:
                    updates["OPENROUTER_API_KEY"] = router
                    updates.setdefault("OPENAI_BASE_URL", os.getenv("OPENAI_BASE_URL") or "https://openrouter.ai/api/v1")
                if _persist_keys_to_env(updates):
                    st.success("Saved to .env. Please rerun.")
            # Secrets hygiene: Streamlit keeps every widget value in
            # st.session_state (under the widget keys). Scrub them so raw API
            # keys never linger in session-state dumps or debug views; keys
            # only live in os.environ / .env from here on.
            for _k in ("tavily_key_input", "router_key_input"):
                st.session_state.pop(_k, None)
            st.success("API keys saved for this session.")
            # Safe rerun across Streamlit versions
            try:
                st.rerun()
            except Exception:
                try:
                    st.experimental_rerun()
                except Exception:
                    pass
else:
    # Validate keys actually work against providers
    tav_ok = _validate_tavily_key(os.getenv("TAVILY_API_KEY",""))
    or_ok = _validate_openrouter_key(os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY",""))
    if tav_ok and or_ok:
        st.sidebar.success("All required API keys detected.")
    else:
        st.sidebar.warning("API keys present but failed validation. Please re-enter.")
        if st.sidebar.button("Clear session API keys"):
            for k in ["TAVILY_API_KEY","OPENROUTER_API_KEY","OPENAI_API_KEY"]:
                if k in os.environ:
                    os.environ.pop(k)
            # Also scrub any key material left in session state
            for _k in ("tavily_key_input", "router_key_input"):
                st.session_state.pop(_k, None)
            try:
                st.rerun()
            except Exception:
                pass

# -------- OpenRouter model selection (live catalog + bounded preflight) --------
from openrouter_models import (
    PREFERRED_FREE_CHAT_MODEL,
    fetch_free_chat_models,
    verify_free_chat_models,
    choose_default_model,
)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_openrouter_models(api_key: str | None) -> list:
    """Cache the current catalog briefly; server restarts begin with a miss."""
    return fetch_free_chat_models(api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def verify_openrouter_models(models: list, api_key: str | None) -> list:
    """Cache only candidates that pass a bounded free completion probe."""
    return verify_free_chat_models(
        models,
        api_key,
        # The free pool rotates weekly; a 3-probe budget missed every live
        # model on 18 Dec 2026 and left the app unusable. Probe more rows.
        max_attempts=10,
        max_verified=5,
    )


def paid_fallback_models(api_key: str | None, limit: int = 4) -> list:
    """Cheapest text-chat models the key can actually pay for.

    Only used when the zero-price pool yields nothing, so a live demo keeps
    working after OpenRouter rotates or throttles its free tier. A single
    research run costs cents on these models. Disable with
    ``OPENROUTER_ALLOW_PAID=0``.
    """
    if not api_key:
        return []
    if os.getenv("OPENROUTER_ALLOW_PAID", "1").strip().lower() in {"0", "false", "no", "off"}:
        return []
    try:
        catalog = requests.get(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=20,
        ).json()
    except Exception:
        return []

    rows = []
    for model in catalog.get("data") or []:
        arch = model.get("architecture") or {}
        modalities = arch.get("input_modalities") or arch.get("modality") or ""
        if isinstance(modalities, list) and "text" not in modalities:
            continue
        if isinstance(modalities, str) and "text" not in modalities:
            continue
        pricing = model.get("pricing") or {}
        try:
            p = float(pricing.get("prompt") or 0)
            c = float(pricing.get("completion") or 0)
        except (TypeError, ValueError):
            continue
        if p <= 0 or c <= 0:
            continue
        rows.append((p, c, model))
    rows.sort(key=lambda r: (r[0], r[1]))

    passed = []
    for p, c, model in rows[: max(limit * 3, 6)]:
        model_id = model.get("id") or ""
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model_id,
                    "messages": [{"role": "user", "content": "Reply exactly OK."}],
                    "max_tokens": 8,
                },
                timeout=20,
            )
            if response.status_code != 200:
                continue
            payload = response.json()
            if (payload.get("choices") or [{}])[0].get("message", {}).get("content"):
                passed.append({
                    "id": model_id,
                    "free": False,
                    "context": model.get("context_length"),
                    "pricing": model.get("pricing") or {},
                })
        except Exception:
            continue
        if len(passed) >= limit:
            break
    return passed


st.sidebar.header("Model")
selected_model = None
api_key_present = os.getenv("OPENROUTER_API_KEY")
free_models_meta = []

if WEBAPP_MOCK_MODE:
    st.sidebar.info("Offline demo mode; no OpenRouter model request was made.")
else:
    if st.sidebar.button("Refresh models", key="refresh_openrouter_models"):
        fetch_openrouter_models.clear()
        verify_openrouter_models.clear()

    with st.spinner("Checking current free OpenRouter chat models..."):
        catalog_models = fetch_openrouter_models(api_key_present)
        preferred_for_probe = (
            st.session_state.get("selected_openrouter_model")
            or os.getenv("OPENROUTER_MODEL")
        )
        # Probe the user's choice first, then OpenRouter's free router: the
        # bounded preflight only checks the first few catalog rows, and most
        # single free models burn their output budget on reasoning.
        catalog_models = sorted(
            catalog_models,
            key=lambda model: (
                model["id"] != preferred_for_probe,
                model["id"] != PREFERRED_FREE_CHAT_MODEL,
            ),
        )
        free_models_meta = verify_openrouter_models(catalog_models, api_key_present)

    free_models = [model["id"] for model in free_models_meta]
    if not free_models:
        # The zero-price pool rotates: on 18 Dec 2026 none of the live free
        # entries answered a probe. Fall back to the cheapest paid text
        # models the key can cover so the demo still runs (cents per run).
        free_models_meta = paid_fallback_models(api_key_present)
        free_models = [model["id"] for model in free_models_meta]
    if free_models:
        preferred_model = (
            st.session_state.get("selected_openrouter_model")
            or os.getenv("OPENROUTER_MODEL")
        )
        default_model = choose_default_model(free_models_meta, preferred_model)
        if st.session_state.get("selected_openrouter_model") not in free_models:
            st.session_state["selected_openrouter_model"] = default_model

        _is_paid = not any(model.get("free", True) for model in free_models_meta)
        selected_model = st.sidebar.selectbox(
            "OpenRouter model (verified live)",
            options=free_models,
            key="selected_openrouter_model",
            help=(
                "Only models that answered a live completion check are listed. "
                "Paid entries appear only when the free pool answered nothing."
            ),
        )
        st.sidebar.caption(
            ("Live check passed. Paid model in use; a run costs cents."
             if _is_paid else
             "Live completion check passed. All report stages use this model.")
        )

        # The single UI choice controls drafting, evidence extraction,
        # verification and contradiction detection; no hidden stale stage model.
        for model_env in (
            "OPENROUTER_MODEL",
            "EVIDENCE_EXTRACTOR_MODEL",
            "VERIFICATION_MODEL",
            "CONTRADICTION_MODEL",
        ):
            os.environ[model_env] = selected_model
        os.environ["OPENROUTER_FALLBACK_MODELS"] = ",".join(
            model_id for model_id in free_models if model_id != selected_model
        )
    else:
        st.sidebar.error(
            "No free text model passed the live availability check. "
            "Refresh the catalog before running research."
        )
        for model_env in (
            "OPENROUTER_MODEL",
            "EVIDENCE_EXTRACTOR_MODEL",
            "VERIFICATION_MODEL",
            "CONTRADICTION_MODEL",
            "OPENROUTER_FALLBACK_MODELS",
        ):
            os.environ.pop(model_env, None)

# Quick micro-benchmark for latency/throughput
def _bench_accumulate_chunk(chunk: dict, completion_chars: int, usage_tokens):
    """Fold one SSE JSON chunk into the running (completion_chars, usage_tokens) tally."""
    if chunk.get("usage"):
        usage_tokens = chunk["usage"].get("completion_tokens")
    for choice in chunk.get("choices") or []:
        completion_chars += len(choice.get("delta", {}).get("content") or "")
    return completion_chars, usage_tokens

def _bench_summary(latency_s: float, completion_chars: int, usage_tokens, gen_time: float):
    """Build a benchmark result from whatever the provider actually reported.

    Returns None when the stream contained neither a usage block nor any
    content delta - some providers emit only keep-alives in that case, and
    reporting "1 token" would fabricate a throughput number rather than say
    we have no data.
    """
    if usage_tokens:
        tokens = usage_tokens
    elif completion_chars:
        tokens = max(1, round(completion_chars / 4))
    else:
        return None
    return {
        "latency_s": round(latency_s, 3),
        "throughput_tps": round(tokens / max(gen_time, 1e-6), 1),
        "tokens": tokens,
    }


@st.cache_data(ttl=900, show_spinner=False)
def benchmark_model(model_id: str, max_new_tokens: int = 64) -> dict | None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:8501",
        "X-Title": "Deep Research AI Agent"
    }
    body = {
        "model": model_id,
        "stream": True,
        "messages": [{"role": "user", "content": "Write a short sentence (~64 tokens)."}],
        "max_tokens": max_new_tokens,
        "temperature": 0.2,
        # Ask OpenAI-compatible providers for exact completion token usage;
        # providers that omit it fall back to the chars/4 estimate below.
        "stream_options": {"include_usage": True}
    }
    t0 = time.perf_counter()
    try:
        with requests.post(url, headers=headers, json=body, stream=True, timeout=60) as r:
            r.raise_for_status()
            ttfb = None
            completion_chars = 0
            usage_tokens = None
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                if not ttfb:
                    ttfb = time.perf_counter() - t0
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                completion_chars, usage_tokens = _bench_accumulate_chunk(chunk, completion_chars, usage_tokens)
        total = time.perf_counter() - t0
        gen_time = max(total - (ttfb or 0), 1e-6)
        # Exact provider usage when offered, else ~4 chars/token; None when the
        # stream carried neither.
        return _bench_summary(ttfb or total, completion_chars, usage_tokens, gen_time)
    except Exception:
        return None

# Show model metrics UI
meta_map = {m["id"]: m for m in free_models_meta}
ctx_len = meta_map.get(selected_model, {}).get("context")
clicked_benchmark = st.sidebar.button(
    "Benchmark model",
    help="Measures time to first token and tokens/sec (short run).",
    disabled=not selected_model or WEBAPP_MOCK_MODE,
)
bench = benchmark_model(selected_model) if clicked_benchmark else None
if bench:
    st.sidebar.metric("Latency", f"{bench['latency_s']} s")
    st.sidebar.metric("Throughput", f"{bench['throughput_tps']} tkn/s")
    st.sidebar.caption("Benchmarks are approximate and cached.")
elif ctx_len:
    st.sidebar.caption(f"Context: {ctx_len:,} tokens (reported)")
elif clicked_benchmark and api_key_present:
    st.sidebar.error("Benchmark failed (model/provider refused or network error). Try again or choose another model.")

# User input with Deep Research toggle
query = st.text_input("Research Query", "Latest advancements in quantum computing")
deep_research = st.checkbox("Deep Research Mode", value=False, help="Enable for a detailed, research-paper-style summary (5-6+ pages).")

# Research Settings Header
st.markdown("""
    <h2 style='color: #79c0ff; font-size: 1.8rem; font-weight: 600; margin-top: 1.8rem; margin-bottom: 1rem;'>
        🛠️ Research Settings
    </h2>
""", unsafe_allow_html=True)

# Create three columns for better organization
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("#### Writing Style")
    writing_style = st.radio(
        "Select writing style",
        options=["Academic", "Business", "Technical", "Casual"],
        index=0,
        key="writing_style_radio",
        help="Choose the tone and style of your research"
    )

with col2:
    st.markdown("#### Language")
    language = st.radio(
        "Select language",
        options=["English", "Spanish", "German"],
        index=0,
        key="language_radio",
        help="Choose output language"
    )

with col3:
    st.markdown("#### Citation Format")
    citation_format = st.segmented_control(
        "Select citation style",
        options=["APA", "MLA", "IEEE", "BibTeX"],
        default="APA",
        key="citation_format_select",
        help="APA/MLA/IEEE are standard formats. BibTeX is for researchers using LaTeX."
    )

# Add word count slider below the columns
st.markdown("#### Target Word Count")
target_word_count = st.slider(
    "Select target word count",
    min_value=500,
    max_value=5000,
    value=1000,
    step=100,
    key="word_count_slider",
    help="Choose the approximate length of your research paper"
)

# Update all session state values
st.session_state.writing_style = writing_style
st.session_state.language = language
st.session_state.citation_format = citation_format
st.session_state.target_word_count = target_word_count

# Display current settings
st.markdown("""
    <div style='margin-top: 2rem;'>
        <p style='color: #58a6ff; font-size: 1.1rem; font-weight: 500;'>Current Settings:</p>
        <ul style='list-style-type: none; padding: 0; color: #c9d1d9;'>
            <li>📝 Writing Style: <strong>{}</strong></li>
            <li>📚 Citation Format: <strong>{}</strong></li>
            <li>🌐 Language: <strong>{}</strong></li>
            <li>📊 Target Words: <strong>{}</strong></li>
        </ul>
    </div>
""".format(
    writing_style.title(),
    citation_format,
    language.title(),
    target_word_count
), unsafe_allow_html=True)

# Style descriptions dictionary with capitalized keys
style_descriptions = {
    "Academic": "Formal scholarly writing with rigorous citations",
    "Business": "Professional tone with actionable insights",
    "Technical": "Detailed technical analysis and specifications",
    "Casual": "Accessible, conversational explanation"
}

with st.expander("📋 Writing Style Preview"):
    st.markdown(f"""
        <div style='background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem;'>
            <p style='color: #58a6ff; font-weight: bold;'>{writing_style}</p>
            <p style='color: #c9d1d9;'>{style_descriptions[writing_style]}</p>
        </div>
    """, unsafe_allow_html=True)
    example_citation = {
        "title": "Impact of LLMs on Deep Research",
        "url": "https://arxiv.org/abs/2401.0001",
        "author": "Antigravity AI",
        "publisher": "Research DeepMind",
        "date": "2024"
    }
    st.code(format_citation(example_citation, citation_format))

# Cost Estimation Display
with st.container():
    est = estimate_research_cost(
        query=query, 
        deep_research=deep_research, 
        target_word_count=target_word_count,
        model=selected_model or "unknown"
    )
    
    # Color code confidence
    conf_colors = {"high": "#28a745", "medium": "#ffc107", "low": "#dc3545"}
    conf_color = conf_colors.get(est["confidence"], "#6c757d")
    
    st.markdown(f"""
        <div style='background-color: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 1rem; margin-bottom: 1rem;'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <span style='color: #8b949e; font-size: 0.9rem;'>Estimated Cost</span>
                <span style='color: {conf_color}; font-size: 0.8rem; font-weight: bold; border: 1px solid {conf_color}; padding: 2px 8px; border-radius: 12px;'>
                    {est['confidence'].upper()} CONFIDENCE
                </span>
            </div>
            <div style='font-size: 1.5rem; font-weight: bold; color: #e6edf3; margin: 0.5rem 0;'>
                ${est['cost_usd']['min']:.4f} - ${est['cost_usd']['max']:.4f}
            </div>
            <div style='color: #8b949e; font-size: 0.8rem;'>
                Tokens: {est['tokens']['min']:,} - {est['tokens']['max']:,} | Source: {est['pricing_source']}
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    if est["degradation_reasons"]:
        with st.expander("Why is confidence lower?"):
            for reason in est["degradation_reasons"]:
                st.caption(f"• {reason}")

# Research button logic (disabled if keys missing or busy)
run_disabled = (
    (len(missing_keys) > 0)
    or st.session_state["__busy__"]
    or (not WEBAPP_MOCK_MODE and not selected_model)
)
if not selected_model and not WEBAPP_MOCK_MODE:
    _msg = (
        "No OpenRouter model answered the live availability check, free or "
        "paid. Check that OPENROUTER_API_KEY is set in this app's Secrets and "
        "that the key has credit or free-tier quota left; then press Refresh "
        "models. `WEBAPP_MOCK_MODE=true` serves an offline demo instead."
    )
    _top_model_notice.warning(_msg)
    st.info(_msg)
if len(missing_keys) > 0:
    st.info("Add your API keys to enable research.")

if st.button("Run Research", disabled=run_disabled):
    # Phase 1: mark busy and trigger the job, then rerun to render disabled state immediately
    st.session_state["__busy__"] = True
    st.session_state["__trigger__"] = True
    try:
        st.rerun()
    except Exception:
        pass

# Research execution loop (Granular Progress)
if st.session_state.get("__trigger__"):
    if not query.strip():
        st.error("Please enter a valid research query.")
        st.session_state["__busy__"] = False
        st.session_state["__trigger__"] = False
    else:
        status_box = None
        try:
            if WEBAPP_MOCK_MODE:
                from webapp_mock import stream_mock_web_events

                events = stream_mock_web_events(
                    query,
                    deep_research=deep_research,
                    target_word_count=target_word_count,
                    writing_style=writing_style.lower(),
                    citation_format=citation_format or "APA",
                    language=language.lower(),
                )
            else:
                from main import app as graph_app
                import cost_guard

                # app.py streams the compiled graph directly, so it does not
                # pass through main.run_research and must apply the same
                # pre-run gate itself: refuse before any API call when
                # MAX_RUN_COST_USD is set. The mock demo makes no API calls
                # and is never gated.
                cost_guard.assert_within_cap(
                    query, deep_research=deep_research, target_word_count=target_word_count
                )

                # Prepare inputs
                input_dict = {
                    "query": query,
                    "deep_research": deep_research,
                    "target_word_count": target_word_count,
                    "writing_style": writing_style.lower(),
                    "citation_format": citation_format,
                    "language": language.lower()
                }
                events = graph_app.stream(input_dict)

            status_container = st.container()
            with status_container:
                status_box = st.status("🚀 Initializing research workflow...", expanded=True)

            # Use the same progress loop for live graph events and mock events
            for event in events:
                for node_name, output in event.items():
                    if node_name == "research":
                        num_found = len(output.get("research", []))
                        status_box.write(f"✅ Phase 1/4: Found {num_found} sources.")
                        # Advance status label
                        status_box.update(label="Phase 2/4: Synthesizing & Drafting...", state="running")
                        time.sleep(0.01)
                    elif node_name == "draft":
                        status_box.write("✅ Phase 2/4: Report text drafted.")
                        status_box.update(label="Phase 3/4: Finalizing documents...", state="running")
                        
                        # Store results from output
                        st.session_state.research_data = output.get("research", [])
                        st.session_state.response = output.get("draft", "")
                        
                        # Generate export formats
                        st.session_state.pdf_buffer = generate_pdf(query, st.session_state.research_data, st.session_state.response, deep_research=deep_research)
                        st.session_state.word_buffer = generate_docx(query, st.session_state.research_data, st.session_state.response, deep_research=deep_research)
                        
                        status_box.write("✅ Phase 3/4: PDF & Word reports ready.")
                        status_box.update(label="Phase 4/4: Research Complete!", state="complete", expanded=False)
                        time.sleep(0.01)

            st.toast("Research successfully completed!", icon="🚀")
            st.success("Research completed! Explore your report below. 🎉")

        except Exception as e:
            if status_box is not None:
                status_box.update(label="Research failed", state="error", expanded=False)
            st.error(f"Research failed: {str(e)}")
            logging.error(f"Research failed: {str(e)}")
        finally:
            st.session_state["__busy__"] = False
            st.session_state["__trigger__"] = False

# Display results
if st.session_state.research_data and st.session_state.response and not st.session_state.get("__busy__", False):
    # Re-display the summary that was generated
    try:
        parsed = json.loads(st.session_state.response)
    except Exception:
        parsed = {"sections": [{"title": "Response", "content": st.session_state.response}], "references": []}
    
    st.subheader("Structured Summary 📝")
    if WEBAPP_MOCK_MODE:
        st.caption(
            "Offline demo output — fixed climate/agriculture sample, not "
            "generated from your query; no provider was called."
        )
    
    # Remove duplicate sections by tracking seen titles
    seen_titles = set()
    unique_sections = []
    for section in parsed.get("sections", []):
        title = section.get("title", "")
        if title not in seen_titles:
            seen_titles.add(title)
            unique_sections.append(section)
    
    st.write("### Research Data 📚")
    with st.expander("View External Source Snippets", expanded=True):
        for item in st.session_state.research_data:
            st.markdown(f"#### {item['title']}")
            # Clean and render content
            content = _clean_source_text(item['content'])
            
            # Use a slightly different style for raw snippets to distinguish from analysis
            st.info(content)
            
            st.markdown(f"🔗 [Source]({item['url']})")
            st.markdown("---")
    
    st.write("### Detailed Analysis 📝")
    for section in unique_sections:
        title = section.get("title", "")
        content = section.get("content", "")
        
        with st.expander(f"📖 {title}", expanded=True):
            # Deep clean the content for display
            display_content = _clean_analysis_text(content)
            
            # Normalize asterisk patterns for bolding
            display_content = re.sub(r'\*{4}([^*]{1,100}?)\*{4}', r'**\1**', display_content)
            display_content = re.sub(r'\*{3}([^*]{1,100}?)\*{3}', r'**\1**', display_content)
            
            # Use Streamlit markdown with unsafe HTML for tables if needed 
            # (Streamlit handles standard MD tables fine)
            st.markdown(display_content)

    # Show metadata
    meta = parsed.get("metadata", {})
    if meta.get("model"):
        st.caption(f"Model: {meta['model']} • Style: {meta.get('writing_style','-')} • Lang: {meta.get('language','-')} • Citations: {meta.get('citation_format','-')}")
    
    # Show references
    refs = parsed.get("references", [])
    if refs:
        with st.expander("References", expanded=True):
            for i, ref in enumerate(refs, 1):
                st.markdown(_reference_line(i, ref))
    
    # Show word count info
    # Count the words actually rendered (sections + references), not the raw
    # JSON payload, which inflates the count with keys and escaped markup.
    summary_text = " ".join(str(section.get("content", "")) for section in unique_sections)
    if refs:
        summary_text += " " + " ".join(str(r) for r in refs)
    word_count = len(summary_text.split())
    page_estimate = word_count // 400 + 1
    st.info(f"Summary contains {word_count} words, estimated at {page_estimate} pages.")

# Display download options if research data is available
if st.session_state.research_data and st.session_state.response:
    st.write("### Download Options")
    
    # Modern format selection
    selected_format = st.segmented_control(
        "Select format:",
        ["PDF (Recommended)", "Word", "Markdown", "JSON", "Text", "BibTeX"],
        default="PDF (Recommended)"
    )

    # Show description based on selection
    if selected_format == "PDF (Recommended)":
        st.caption("Download as a PDF file, ideal for printing or sharing with formatted content.")
        st.download_button(
            label="Download PDF 📥",
            data=st.session_state.pdf_buffer,
            file_name="research_report.pdf",
            mime="application/pdf"
        )
    elif selected_format == "BibTeX":
        st.caption("Download research citations in BibTeX format for LaTeX and reference managers.")
        # Generate BibTeX from citation_formatter
        try:
            from citation_formatter import CitationFormatter, Source
            sources = []
            for item in st.session_state.research_data:
                # Basic normalization for Source objects
                sources.append(Source(
                    title=item.get('title', 'Unknown Title'),
                    url=item.get('url', ''),
                    authors=[item.get('author')] if item.get('author') else None,
                    publisher=item.get('publisher'),
                    publication_date=None # We'll let from_dict handle this if needed better
                ))
            
            # CitationFormatter needs the list of sources in __init__
            formatter = CitationFormatter(sources)
            bib_data = formatter.format_bibtex()
        except Exception as e:
            bib_data = f"% Error generating BibTeX: {e}"
            
        st.download_button(
            label="Download BibTeX 📥",
            data=bib_data,
            file_name="citations.bib",
            mime="application/x-bibtex"
        )

    elif selected_format == "Word":
        st.caption("Download as a Word document, perfect for editing and professional documentation.")
        st.download_button(
            label="Download Word 📥",
            data=st.session_state.word_buffer,
            file_name="research_report.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
    elif selected_format == "Markdown":
        st.caption("Download as a Markdown file, great for lightweight formatting and version control.")
        # Convert JSON response to pretty Markdown
        try:
            parsed = json.loads(st.session_state.response)
            lines = []
            lines.append(f"# {query}\n")
            for sec in parsed.get("sections", []):
                title = sec.get("title","Section")
                content = sec.get("content","")
                # Add extra newlines for numbered lists
                if re.search(r'\d+\.\s', content):
                    # Split and rejoin numbered items with double newlines
                    content = re.sub(r'(\d+\.\s)', r'\n\1', content)
                lines.append(f"\n## {title}\n{content}\n")
            refs = parsed.get("references", [])
            if refs:
                lines.append("\n## References\n")
                for i, r in enumerate(refs, 1):
                    lines.append(_reference_line(i, r))
            md_data = "\n".join(lines)
        except Exception:
            md_data = st.session_state.response
        st.download_button(
            label="Download Markdown 📥",
            data=md_data,
            file_name="research_summary.md",
            mime="text/markdown"
        )
    elif selected_format == "JSON":
        st.caption("Download as a JSON file (structured sections & references).")
        st.download_button(
            label="Download JSON 📥",
            data=st.session_state.response,
            file_name="research_summary.json",
            mime="application/json"
        )
    else:  # Text
        st.caption("Download as a plain text file, suitable for simple viewing or copying.")
        # Convert JSON to plain text
        try:
            parsed = json.loads(st.session_state.response)
            text_lines = []
            text_lines.append(f"RESEARCH SUMMARY\n{'='*50}\n")
            text_lines.append(f"Query: {query}\n")
            text_lines.append(f"Date: {datetime.date.today().strftime('%B %d, %Y')}\n")
            
            # Add metadata
            meta = parsed.get("metadata", {})
            if meta:
                text_lines.append(f"\nModel: {meta.get('model', 'N/A')}")
                text_lines.append(f"Writing Style: {meta.get('writing_style', 'N/A')}")
                text_lines.append(f"Language: {meta.get('language', 'N/A')}")
                text_lines.append(f"Citation Format: {meta.get('citation_format', 'N/A')}\n")
            
            text_lines.append(f"\n{'='*50}\n")
            
            # Add sections
            for section in parsed.get("sections", []):
                title = section.get("title", "Section")
                content = section.get("content", "")
                
                text_lines.append(f"\n{title.upper()}\n{'-'*len(title)}\n")
                
                # Clean content from markdown
                content = re.sub(r'\*\*(.*?)\*\*', r'\1', content)
                
                # Format numbered lists properly
                if re.search(r'\d+\.\s', content):
                    # Add newlines before each number
                    content = re.sub(r'(\d+\.\s)', r'\n\1', content)
                
                text_lines.append(content)
                text_lines.append("\n")
            
            # Add references
            refs = parsed.get("references", [])
            if refs:
                text_lines.append(f"\nREFERENCES\n{'-'*10}\n")
                for i, ref in enumerate(refs, 1):
                    text_lines.append(f"{_reference_line(i, ref)}\n")
            
            txt_data = "\n".join(text_lines)
        except Exception:
            # Fallback if JSON parsing fails
            txt_data = st.session_state.response
        
        st.download_button(
            label="Download Text 📥",
            data=txt_data,
            file_name="research_summary.txt",
            mime="text/plain"
        )

# Feedback form in sidebar
# Opt-in: the form emails feedback via Gmail SMTP, so it is only rendered when
# FEEDBACK_ENABLED=true. Default deployments expose no mail relay at all.
FEEDBACK_ENABLED = os.getenv("FEEDBACK_ENABLED", "false").lower() == "true"
if FEEDBACK_ENABLED:
    st.sidebar.header("Feedback")
    feedback = st.sidebar.text_area("How can we improve?", placeholder="Share your thoughts...", max_chars=2000)
    if st.sidebar.button("Submit Feedback"):
        if not feedback or len(feedback.strip()) == 0:
            st.sidebar.error("Please enter your feedback.")
        elif time.time() - st.session_state.get("_last_feedback_ts", 0) < 3600:
            # Rate limit: at most one email per hour per session
            st.sidebar.warning("Feedback already sent recently. Please try again later.")
        else:
            # Send feedback via server-side email
            try:
                import smtplib
                from email.mime.text import MIMEText
                from email.mime.multipart import MIMEMultipart
                
                # Get bot email credentials (sender and receiver are same)
                bot_email = os.getenv("FEEDBACK_BOT_EMAIL", "")
                bot_password = os.getenv("FEEDBACK_BOT_PASSWORD", "")
                
                if bot_email and bot_password:
                    # Create message - bot sends to itself
                    message = MIMEMultipart("alternative")
                    message["Subject"] = f"Deep Research AI - User Feedback [{datetime.datetime.now().strftime('%Y-%m-%d')}]"
                    message["From"] = bot_email
                    message["To"] = bot_email
                    
                    # Create the email body (hard cap on length, defense in depth)
                    text = f"""
                    New feedback received from Deep Research AI Agent
                    
                    ========================================
                    FEEDBACK:
                    ========================================
                    {feedback[:2000]}
                    
                    ========================================
                    Timestamp: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    ========================================
                    """
                    
                    part = MIMEText(text, "plain")
                    message.attach(part)
                    
                    # Send email via Gmail SMTP (bot to itself)
                    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
                        server.login(bot_email, bot_password)
                        server.sendmail(bot_email, bot_email, message.as_string())
                    
                    st.session_state["_last_feedback_ts"] = time.time()
                    st.sidebar.success("Thanks! Your feedback has been sent! 🙏")
                    
                else:
                    # No feedback system configured
                    st.sidebar.warning("Feedback system not available at the moment.")
                    
            except smtplib.SMTPAuthenticationError:
                st.sidebar.error("Feedback system authentication error. Please contact admin.")
            except Exception as e:
                st.sidebar.error(f"Unable to send feedback: {type(e).__name__}. Please try again later.")
