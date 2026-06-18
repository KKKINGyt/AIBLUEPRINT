# =============================================================================
# SciWrite AI  v2.0  —  Flask Production-Grade Research Paper Generator
# =============================================================================
from __future__ import annotations
import os

# Serverless environment overrides for Matplotlib
os.environ["MPLCONFIGDIR"] = "/tmp"

import re
import textwrap
import tempfile
import subprocess
import base64
import io
import zipfile
import time
import xml.etree.ElementTree as ET
import urllib.request
import urllib.parse
from pathlib import Path
from typing import Optional

from flask import Flask, render_template, request, jsonify, send_file, session
import pandas as pd
import jinja2
from google import genai

import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "sciwrite_production_secret_key_123890")

# Note: Vercel Hobby tier has a hard timeout limit of 10 seconds. 
# This sequential pipeline runs over 20-60 seconds and requires Vercel Pro maxDuration limits.
# The variable below registers config properties intended for Pro execution environments.
maxDuration = 60

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS & CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-2.5-flash-lite"

SECTION_TAGS = [
    "ABSTRACT", "INTRODUCTION", "RELATED_WORK", "METHODOLOGY",
    "RESULTS_AND_ANALYSIS", "DISCUSSION", "CONCLUSION", "ACKNOWLEDGEMENTS",
]

WORDS_PER_PAGE_SINGLE = 450
WORDS_PER_PAGE_DOUBLE = 600

SECTION_WEIGHT: dict[str, float] = {
    "ABSTRACT":             0.05,
    "INTRODUCTION":         0.16,
    "RELATED_WORK":         0.14,
    "METHODOLOGY":          0.22,
    "RESULTS_AND_ANALYSIS": 0.20,
    "DISCUSSION":           0.12,
    "CONCLUSION":           0.07,
    "ACKNOWLEDGEMENTS":     0.04,
}

# In-memory storage fallback to simulate absolute state persistency across API roundtrips
# since serverless sessions have structural payload layout constraints.
STATE_STORE = {
    "latex_src": "",
    "zip_payload": b"",
    "sections": {},
    "word_counts": {},
    "total_words": 0
}

# ─────────────────────────────────────────────────────────────────────────────
# CORE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def escape_for_latex(text: str) -> str:
    """Escape special LaTeX chars in user-supplied strings only."""
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("\\", r"\textbackslash{}")
    text = text.replace("&",  r"\&")
    text = text.replace("%",  r"\%")
    text = text.replace("$",  r"\$")
    text = text.replace("#",  r"\\#")
    text = text.replace("_",  r"\_")
    text = text.replace("{",  r"\{")
    text = text.replace("}",  r"\}")
    text = text.replace("~",  r"\textasciitilde{}")
    text = text.replace("^",  r"\textasciicircum{}")
    return text


def compute_section_targets(pages: int, two_col: bool) -> dict[str, int]:
    wpp = WORDS_PER_PAGE_DOUBLE if two_col else WORDS_PER_PAGE_SINGLE
    total = pages * wpp
    return {tag: max(80, int(total * w)) for tag, w in SECTION_WEIGHT.items()}


def fetch_arxiv_literature(query: str, max_results: int = 8) -> tuple[str, str]:
    if not query.strip():
        query = "machine learning"
        
    safe_query = urllib.parse.quote(query)
    url = f"https://export.arxiv.org/api/query?search_query=all:{safe_query}&start=0&max_results={max_results}&sortBy=relevance"
    
    bibtex_entries = []
    abstract_summaries = []
    
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        ns = {'atom': 'http://www.w3.org/2005/Atom'}
        
        for entry in root.findall('atom:entry', ns):
            title_node = entry.find('atom:title', ns)
            summary_node = entry.find('atom:summary', ns)
            pub_node = entry.find('atom:published', ns)
            
            title = title_node.text.replace('\n', ' ').strip() if title_node is not None else "Unknown Title"
            summary = summary_node.text.replace('\n', ' ').strip() if summary_node is not None else ""
            published = pub_node.text[:4] if pub_node is not None else "2026"
            
            authors = [author.find('atom:name', ns).text for author in entry.findall('atom:author', ns) if author.find('atom:name', ns) is not None]
            author_str = " and ".join(authors) if authors else "Unknown"
            
            last_name = authors[0].split()[-1].lower() if authors else "unknown"
            first_word = re.sub(r'[^a-zA-Z0-9]', '', title.split()[0].lower()) if title.split() else "paper"
            cite_key = f"{last_name}{published}{first_word}"
            
            bibtex = textwrap.dedent(f"""
            @article{{{cite_key},
              title={{{title}}},
              author={{{author_str}}},
              journal={{arXiv preprint}},
              year={{{published}}}
            }}
            """).strip()
            
            bibtex_entries.append(bibtex)
            abstract_summaries.append(f"[{cite_key}] {title} ({published}): {summary}")
            
        return "\n\n".join(bibtex_entries), "\n\n".join(abstract_summaries)
        
    except Exception:
        return "", ""

# ─────────────────────────────────────────────────────────────────────────────
# GEMINI ENGINE PIPELINES
# ─────────────────────────────────────────────────────────────────────────────

def call_gemini_with_retry(api_key: str, prompt: str, retries: int = 3) -> str:
    client = genai.Client(api_key=api_key)
    for attempt in range(retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL, 
                contents=prompt,
                config=genai.types.GenerateContentConfig(temperature=0.2)
            )
            return response.text if response.text else ""
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)
                    continue
            raise e
    return ""


def clean_llm_latex_output(raw_output: str) -> str:
    clean_text = raw_output.strip()
    if clean_text.startswith("```"):
        clean_text = re.sub(r'^```[a-zA-Z]*\n', '', clean_text)
        clean_text = re.sub(r'\n```$', '', clean_text)
    return clean_text.strip()


def generate_section_prompt(
    tag: str, title: str, arxiv_context: str, bibtex: str, 
    user_notes: str, previous_sections: dict, target_words: int
) -> str:
    history = ""
    if previous_sections:
        history = "PREVIOUSLY GENERATED SECTIONS:\n"
        for k, v in previous_sections.items():
            history += f"--- {k} ---\n{v[:500]}... [truncated]\n\n"
            
    cite_keys = re.findall(r"@\w+\{(\w+),", bibtex)
    cite_str = ", ".join(cite_keys) if cite_keys else "(none provided)"

    return textwrap.dedent(f"""
    You are an elite academic researcher. You are writing ONE specific section of a research paper.
    
    PAPER TITLE: {title}
    CURRENT SECTION TO WRITE: {tag}
    TARGET WORD COUNT: ~{target_words} words.
    
    REAL LITERATURE CONTEXT (Use these to ground your claims):
    {arxiv_context}
    
    AVAILABLE CITATION KEYS: {cite_str}
    
    USER NOTES FOR THIS PAPER:
    {user_notes}
    
    {history}
    
    INSTRUCTIONS:
    1. Write ONLY the '{tag}' section. Do not write any other sections.
    2. Write in formal, third-person academic LaTeX prose. 
    3. Use \\cite{{key}} frequently and accurately based on the Literature Context provided.
    4. Do not output standard markdown code fences (like ```latex). Output raw text.
    5. Do not output the section header (e.g., no \\section{{{tag}}}), just the body paragraphs.
    6. Ensure the narrative flows logically from the previously generated sections.
    """).strip()


def generate_academic_chart(api_key: str, paper_title: str, results_notes: str, figure_index: int) -> tuple[str, bytes] | None:
    client = genai.Client(api_key=api_key)
    chart_filename = f"generated_chart_{figure_index}.png"
    
    prompt = f"""
    You are an expert Data Scientist and Academic typesetter. Write an isolated Python script using matplotlib to generate a publication-quality chart for a research paper.
    
    PAPER CONTEXT:
    Title: {paper_title}
    Experimental Results Data: {results_notes}
    Target Figure Filename: {chart_filename}
    
    CRITICAL DESIGN REQUIREMENTS:
    1. Aesthetics: Use a clean academic style. Set dark grey or black gridlines, clear legible labels, axis titles, and a descriptive legend if applicable.
    2. Data: Translate the user's unstructured metrics into explicit arrays or dataframes within the script.
    3. Output: The script MUST save the file to the exact path string: '{chart_filename}' using plt.savefig('{chart_filename}', dpi=300, bbox_inches='tight').
    4. Safety: Do NOT use plt.show(). Use plt.close('all') at the absolute end of the execution string.
    5. Formatting: Output ONLY raw executable Python code. No markdown formatting. No ```python blocks. No explanations.
    """
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                temperature=0.1,
                system_instruction="You are an automated Python script generator that outputs raw executable code strings with zero markdown encapsulation."
            )
        )
        
        clean_code = response.text.strip().replace("```python", "").replace("```", "")
        
        local_scope = {
            "plt": plt,
            "pd": pd,
            "re": re
        }
        
        plt.close('all')
        
        # Target /tmp inside Vercel serverless containers safely
        target_path = os.path.join("/tmp", chart_filename)
        clean_code = clean_code.replace(f"'{chart_filename}'", f"r'{target_path}'")
        clean_code = clean_code.replace(f'"{chart_filename}"', f"r'{target_path}'")
        
        exec(clean_code, globals(), local_scope)
        
        if os.path.exists(target_path):
            with open(target_path, "rb") as f:
                img_bytes = f.read()
            os.remove(target_path)
            plt.close('all')
            return chart_filename, img_bytes
            
    except Exception:
        plt.close('all')
        return None
    return None


def generate_overleaf_zip(
    latex_src: str, 
    bibtex_data: str, 
    generated_figs: list[tuple[str, bytes]]
) -> bytes:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        zip_file.writestr("main.tex", latex_src)
        if bibtex_data.strip():
            zip_file.writestr("references.bib", bibtex_data.strip())
        if generated_figs:
            for filename, img_bytes in generated_figs:
                zip_file.writestr(filename, img_bytes)
    zip_buffer.seek(0)
    return zip_buffer.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# JINJA LATEX SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

def make_jinja_env() -> jinja2.Environment:
    return jinja2.Environment(
        block_start_string="[%", block_end_string="%]",
        variable_start_string="[[", variable_end_string="]]",
        comment_start_string="[#", comment_end_string="#]",
        trim_blocks=True, lstrip_blocks=True,
        autoescape=False, undefined=jinja2.Undefined,
    )

LATEX_TMPL = r"""
\documentclass[11pt[% if two_col %],twocolumn[% endif %]]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{amsmath,amssymb,amsfonts,mathtools,bm}
\usepackage[
[% if two_col %]
    letterpaper,top=0.9in,bottom=0.9in,left=0.65in,right=0.65in,columnsep=18pt,
[% else %]
    letterpaper,top=1in,bottom=1in,left=1.1in,right=1.1in,
[% endif %]
]{geometry}
\usepackage{graphicx,booktabs,tabularx,multirow,array,float}
\usepackage[numbers,sort&compress]{natbib}
\usepackage{hyperref,url}
\hypersetup{colorlinks=true,linkcolor=blue!65!black,citecolor=green!55!black,urlcolor=blue!75!black,
    pdftitle={[[ escaped_title ]]},pdfauthor={[[ first_author ]]},pdfkeywords={[[ escaped_kw ]]}}
\usepackage{parskip,setspace,titlesec,abstract,authblk,fancyhdr,xcolor,soul}
\usepackage{algorithm,algpseudocode}
\titleformat{\section}{\large\bfseries\scshape}{}{0em}{}[\vspace{-2pt}\rule{\linewidth}{0.5pt}\vspace{2pt}]
\titleformat{\subsection}{\normalsize\bfseries}{}{0em}{}
\titlespacing*{\section}{0pt}{14pt}{6pt}
\titlespacing*{\subsection}{0pt}{10pt}{4pt}
\pagestyle{fancy}\fancyhf{}
\renewcommand{\headrulewidth}{0.35pt}
\fancyhead[L]{\small\scshape\textcolor{gray}{[[ short_title ]]}}
\fancyhead[R]{\small\textcolor{gray}{\thepage}}
\fancyfoot[C]{\small\textcolor{gray!60}{Generated by SciWrite AI \textperiodcentered{} \today}}
\renewcommand{\abstractname}{\normalsize\bfseries\scshape Abstract}
\setlength{\absleftindent}{0pt}\setlength{\absrightindent}{0pt}
\title{\vspace{-1.5em}\Large\bfseries [[ escaped_title ]]%
[% if kw_raw %]\\\vspace{0.3em}\normalsize\normalfont\textit{Keywords:}\ \small [[ escaped_kw ]][% endif %]}
[% for a in authors %]
\author[[[ loop.index ]]]{\textbf{[[ a.name ]]}[% if a.email %]\thanks{\href{mailto:[[ a.email ]]}{[[ a.email ]]}}\vspace{-0.5em}[% endif %]}
\affil[[[ loop.index ]]]{\small\textit{[[ a.affil ]]}}
[% endfor %]
\date{\today}
\begin{document}
\maketitle\thispagestyle{fancy}
\begin{abstract}\noindent [[ sec.ABSTRACT ]]\end{abstract}
[% if two_col %]\vspace{0.5em}\noindent\rule{\linewidth}{0.3pt}\vspace{0.2em}[% endif %]
\section{Introduction}
[[ sec.INTRODUCTION ]]
\section{Related Work}
[[ sec.RELATED_WORK ]]
\section{Methodology}
[[ sec.METHODOLOGY ]]
[% if figs %]
[% for f in figs %]
\begin{figure}[ht]\centering
\includegraphics[width=0.95\linewidth]{[[ f.fn ]]}
\caption{[[ f.cap ]]}\label{fig:[[ loop.index ]]}
\end{figure}
[% endfor %]
[% endif %]
\section{Results and Analysis}
[[ sec.RESULTS_AND_ANALYSIS ]]
\section{Discussion}
[[ sec.DISCUSSION ]]
\section{Conclusion}
[[ sec.CONCLUSION ]]
\section*{Acknowledgements}
[[ sec.ACKNOWLEDGEMENTS ]]
[% if bibtex %]
\begin{filecontents*}{\jobname.bib}
[[ bibtex ]]
\end{filecontents*}
\bibliographystyle{unsrtnat}
\bibliography{\jobname}
[% endif %]
\end{document}
"""

def render_latex(
    title: str, authors_list: list[dict], two_col: bool,
    keywords: str, sections: dict, bibtex: str,
    figs: list | None = None,
) -> str:
    env  = make_jinja_env()
    tmpl = env.from_string(LATEX_TMPL)
    author_compiled = []
    first_author = ""
    for auth in authors_list:
        name = auth.get("name", "").strip()
        if not name:
            continue
        if not first_author:
            first_author = escape_for_latex(name)
        author_compiled.append({
            "name":  escape_for_latex(name),
            "affil": escape_for_latex(auth.get("affiliation", "")),
            "email": escape_for_latex(auth.get("email", "")),
        })
    short = (title[:52]+"...") if len(title) > 55 else title
    return tmpl.render(
        escaped_title=escape_for_latex(title),
        short_title=escape_for_latex(short),
        first_author=first_author,
        escaped_kw=escape_for_latex(keywords),
        kw_raw=keywords.strip(),
        authors=author_compiled,
        two_col=two_col,
        sec=sections,
        bibtex=bibtex.strip(),
        figs=figs or [],
    )

# ─────────────────────────────────────────────────────────────────────────────
# FLASK ROUTING CONTROLLERS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/generate", methods=["POST"])
def generate():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return jsonify({"success": False, "error": "System GEMINI_API_KEY variable is missing on environment configuration tier."}), 400

    data = request.get_json() or {}
    paper_title = data.get("title", "").strip()
    paper_keywords = data.get("keywords", "").strip()
    layout_mode = data.get("layout", "Single Column")
    two_col = (layout_mode == "Double Column")
    
    # Paper Length management
    length_mode = data.get("length_mode", "Pages")
    if length_mode == "Pages":
        target_pages = int(data.get("target_pages", 8))
    else:
        target_words = int(data.get("target_words", 5000))
        wpp_calc = WORDS_PER_PAGE_DOUBLE if two_col else WORDS_PER_PAGE_SINGLE
        target_pages = max(4, target_words // wpp_calc)

    authors = data.get("authors", [])
    if not paper_title or not authors:
        return jsonify({"success": False, "error": "Missing metadata requirements. Fill titles and author rows."}), 400

    # Research fields notes extraction
    abstract_goals = data.get("abstract_goals", "")
    methodology_notes = data.get("methodology_notes", "")
    intro_bg = data.get("intro_bg", "")
    results_data = data.get("results_data", "")
    extra_notes = data.get("extra_notes", "")
    user_bibtex = data.get("bibtex", "")

    sec_targets = compute_section_targets(target_pages, two_col)
    
    # Step 1: ArXiv Grounding Execution
    search_query = f"{paper_title} {paper_keywords}"
    real_bibtex, arxiv_summaries = fetch_arxiv_literature(search_query, max_results=6)
    combined_bibtex = f"{user_bibtex}\n\n{real_bibtex}".strip()

    # Step 2: Automated Graphics Synthesis via Matplotlib
    generated_charts_list = []
    for idx in range(1, 3):
        chart_asset = generate_academic_chart(api_key, paper_title, results_data, idx)
        if chart_asset:
            generated_charts_list.append(chart_asset)

    # Step 3: Sequential Prose Compilation Loops
    sections_dict = {}
    compiled_user_notes = f"Abstract: {abstract_goals}\nIntro: {intro_bg}\nMethod: {methodology_notes}\nResults: {results_data}\nExtra: {extra_notes}"
    
    try:
        for tag in SECTION_TAGS:
            prompt = generate_section_prompt(
                tag=tag, 
                title=paper_title, 
                arxiv_context=arxiv_summaries, 
                bibtex=combined_bibtex, 
                user_notes=compiled_user_notes, 
                previous_sections=sections_dict, 
                target_words=sec_targets.get(tag, 300)
            )
            section_text = call_gemini_with_retry(api_key, prompt)
            sections_dict[tag] = clean_llm_latex_output(section_text)
            
    except Exception as e:
        return jsonify({"success": False, "error": f"Generation Pipeline Failure: {str(e)}"}), 500

    # Metrics compiling
    wcs = {t: len(v.split()) for t, v in sections_dict.items()}
    total_words = sum(wcs.values())

    # Map Figures Configuration array
    fig_list = []
    for filename, _ in generated_charts_list:
        fig_list.append({"fn": filename, "cap": "Programmatic verification matrix detailing analytical experimental parameters."})

    # Step 4: Render Template Layout Elements
    try:
        latex_src = render_latex(
            title=paper_title, authors_list=authors, two_col=two_col,
            keywords=paper_keywords, sections=sections_dict,
            bibtex=combined_bibtex, figs=fig_list
        )
        zip_payload = generate_overleaf_zip(latex_src, combined_bibtex, generated_charts_list)
        
        # Hydrate Persistent Application States
        STATE_STORE["latex_src"] = latex_src
        STATE_STORE["zip_payload"] = zip_payload
        STATE_STORE["sections"] = sections_dict
        STATE_STORE["word_counts"] = wcs
        STATE_STORE["total_words"] = total_words

    except Exception as je:
        return jsonify({"success": False, "error": f"LaTeX Template Compilation Interrupted: {str(je)}"}), 500

    # Build coverage comparison mapping response matrix
    targets_display = compute_section_targets(target_pages, two_col)
    coverage_report = []
    for tag, wc in wcs.items():
        tgt = targets_display.get(tag, 1)
        coverage_report.append({
            "section": tag.replace("_", " ").title(),
            "written": wc,
            "target": tgt,
            "coverage": f"{min(999, int(wc/max(1, tgt)*100))}%"
        })

    return jsonify({
        "success": True,
        "total_words": total_words,
        "sections_count": len(sections_dict),
        "coverage": coverage_report,
        "sections_preview": {k: v[:2000] + ("..." if len(v) > 2000 else "") for k, v in sections_dict.items()},
        "raw_latex": latex_src
    })


@app.route("/download/tex")
def download_tex():
    if not STATE_STORE["latex_src"]:
        return "No generated manuscript available", 400
    
    mem = io.BytesIO(STATE_STORE["latex_src"].encode("utf-8"))
    return send_file(
        mem,
        mimetype="text/plain",
        as_attachment=True,
        download_name="main.tex"
    )


@app.route("/download/zip")
def download_zip():
    if not STATE_STORE["zip_payload"]:
        return "No package payload bundle found", 400
        
    mem = io.BytesIO(STATE_STORE["zip_payload"])
    return send_file(
        mem,
        mimetype="application/zip",
        as_attachment=True,
        download_name="sciwrite_overleaf_project.zip"
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)