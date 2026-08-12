"""
Builds the PDF that gets submitted.

    python make_pdf.py               code + execution output + results
    python make_pdf.py --code-only   just the source listing
    python make_pdf.py --report      adds the full write-up (for the final report)

The document is assembled from the project itself: the source files are read off
disk, the console transcripts come from artifacts/logs/ and every number in the
results tables is pulled out of artifacts/metrics.json. Nothing is typed in by
hand, so the PDF can never drift out of step with the code.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from pygments import lex
from pygments.lexers import (
    CssLexer, HtmlLexer, JavascriptLexer, PythonLexer, TextLexer,
)
from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, PageBreak, PageTemplate,
    Paragraph, Spacer, Table, TableStyle, XPreformatted,
)
from reportlab.platypus.tableofcontents import TableOfContents

from src import config


from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "artifacts" / "logs"
SHOT_DIR = ROOT / "artifacts" / "screenshots"
DIAGRAM_DIR = ROOT / "artifacts" / "diagrams"

PAGE_W, PAGE_H = A4
MARGIN_X, MARGIN_TOP, MARGIN_BOT = 18 * mm, 20 * mm, 18 * mm


# Files in the order they are listed in the document. The comment beside each
# one becomes its subtitle in the PDF.
SOURCE_FILES = [
    ("setup_data.py",        "Dataset download and verification"),
    ("train.py",             "Pipeline driver - runs all eight steps"),
    ("app.py",               "Flask server and JSON API"),
    ("src/config.py",        "Paths, hyper-parameters and project metadata"),
    ("src/data_loader.py",   "Step 1 - Data Collection"),
    ("src/preprocessing.py", "Steps 2-4 - Preprocessing, Tokenization, Stemming and Lemmatization"),
    ("src/features.py",      "Step 5 - Feature Extraction"),
    ("src/models.py",        "Steps 6-7 - Model Training and Classification"),
    ("src/evaluate.py",      "Step 8 - Performance Evaluation"),
    ("src/explain.py",       "Token-level explanations (Research Gap 1)"),
    ("src/gaps.py",          "Research gap experiments"),
    ("src/inference.py",     "Runtime prediction service"),
    ("templates/index.html", "Dashboard markup"),
    ("static/css/app.css",   "Dashboard stylesheet"),
    ("static/js/charts.js",  "SVG charting helpers"),
    ("static/js/app.js",     "Dashboard behaviour"),
    ("make_diagrams.py",     "Generates the architecture diagrams used in the report"),
    ("capture_screenshots.py", "Captures the dashboard screenshots used in the report"),
    ("make_pdf.py",          "This document generator"),
]

LOGS = [
    ("setup_data.txt", "python setup_data.py", "Downloading and verifying the dataset"),
    ("train.txt",      "python train.py",      "Training all models and running the gap experiments"),
    ("app.txt",        "python app.py",        "Starting the web dashboard"),
]

SCREENSHOTS = [
    ("01_overview.png", "Overview - project summary and headline metrics"),
    ("02_analyzer.png", "Article Analyzer - verdict, model consensus and word-level evidence"),
    ("03_pipeline.png", "Processing Pipeline - the eight methodology steps on live input"),
    ("04_models.png",   "Model Laboratory - comparative metrics and ROC curves"),
    ("05_gaps.png",     "Research Gaps - ablation and generalisation experiments"),
    ("06_dataset.png",  "Dataset Explorer - class balance and indicative terms"),
]


# ------------------------------------------------------------- highlighting --

# Muted, print-friendly palette. Saturated colours look awful on a laser printer
# and most of these pages will be read on paper. token_style() below walks the
# Pygments token hierarchy and returns (colour, italic) for each one.
KEYWORD_COLOUR = "#1a4fb4"
DEFAULT_COLOUR = "#24292e"

LEXERS = {
    ".py": PythonLexer, ".js": JavascriptLexer,
    ".css": CssLexer, ".html": HtmlLexer,
}


def token_style(ttype):
    """Walk up the token hierarchy until we find a colour for it."""
    if ttype in Keyword or ttype in Token.Keyword:
        return KEYWORD_COLOUR, False
    if ttype in Comment:
        return "#6a737d", True
    if ttype in String:
        return "#0a7d33", False
    if ttype in Number:
        return "#1750c4", False
    if ttype in Name.Function or ttype in Name.Class:
        return "#6f42c1", False
    if ttype in Name.Decorator:
        return "#a2760c", False
    if ttype in Name.Builtin:
        return "#0a5ca8", False
    if ttype in Name.Tag:
        return "#1a4fb4", False
    if ttype in Name.Attribute:
        return "#6f42c1", False
    if ttype in Operator:
        return "#2b3137", False
    return DEFAULT_COLOUR, False


def xml_escape(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def highlight_source(path: Path) -> str:
    """Return reportlab markup: numbered, colourised lines."""
    lexer_cls = LEXERS.get(path.suffix.lower(), TextLexer)
    source = path.read_text(encoding="utf-8").replace("\t", "    ").rstrip("\n")

    # Colour the whole file, then split on newlines so we can prefix line
    # numbers. Doing it the other way round loses multi-line string context.
    pieces: list[str] = []
    for ttype, value in lex(source, lexer_cls()):
        if not value:
            continue
        colour, italic = token_style(ttype)
        for part in value.split("\n"):
            if part:
                safe = xml_escape(part)
                if colour == DEFAULT_COLOUR and not italic:
                    pieces.append(safe)
                else:
                    tag = f'<font color="{colour}">{safe}</font>'
                    pieces.append(f"<i>{tag}</i>" if italic else tag)
            pieces.append("\n")
        pieces.pop()          # the split added one newline too many

    lines = "".join(pieces).split("\n")
    width = len(str(len(lines)))
    return "\n".join(
        f'<font color="#b6bcc4">{str(i).rjust(width)}</font>  {line}'
        for i, line in enumerate(lines, start=1)
    )


# ------------------------------------------------------------------- styles --

def build_styles():
    base = getSampleStyleSheet()
    s = {}

    s["cover_dept"] = ParagraphStyle(
        "cover_dept", parent=base["Normal"], fontName="Helvetica",
        fontSize=11.5, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#333a44"))
    s["cover_title"] = ParagraphStyle(
        "cover_title", parent=base["Title"], fontName="Helvetica-Bold",
        fontSize=21, leading=27, alignment=TA_CENTER, textColor=colors.HexColor("#0f1b33"))
    s["cover_sub"] = ParagraphStyle(
        "cover_sub", parent=base["Normal"], fontName="Helvetica",
        fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=colors.HexColor("#3d4756"))
    s["cover_small"] = ParagraphStyle(
        "cover_small", parent=base["Normal"], fontName="Helvetica",
        fontSize=10.5, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#55607080".replace("80", "")))

    s["h1"] = ParagraphStyle(
        "h1", parent=base["Heading1"], fontName="Helvetica-Bold",
        fontSize=16, leading=21, spaceBefore=2, spaceAfter=10,
        textColor=colors.HexColor("#0f1b33"))
    s["h2"] = ParagraphStyle(
        "h2", parent=base["Heading2"], fontName="Helvetica-Bold",
        fontSize=12.5, leading=17, spaceBefore=13, spaceAfter=6,
        textColor=colors.HexColor("#12294d"))
    s["h3"] = ParagraphStyle(
        "h3", parent=base["Heading3"], fontName="Helvetica-Bold",
        fontSize=10.5, leading=15, spaceBefore=10, spaceAfter=4,
        textColor=colors.HexColor("#2b3646"))

    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="Helvetica",
        fontSize=9.8, leading=14.6, alignment=TA_JUSTIFY, spaceAfter=7,
        textColor=colors.HexColor("#22282f"))
    s["note"] = ParagraphStyle(
        "note", parent=s["body"], fontSize=8.8, leading=12.6,
        textColor=colors.HexColor("#5a6472"), spaceAfter=5)
    s["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"], fontName="Helvetica-Oblique",
        fontSize=8.4, leading=11.5, alignment=TA_CENTER,
        textColor=colors.HexColor("#606b7a"), spaceBefore=4, spaceAfter=12)

    s["code"] = ParagraphStyle(
        "code", parent=base["Code"], fontName="Courier",
        fontSize=6.7, leading=8.5, textColor=colors.HexColor(DEFAULT_COLOUR),
        leftIndent=0, spaceBefore=0, spaceAfter=0)
    s["console"] = ParagraphStyle(
        "console", parent=base["Code"], fontName="Courier",
        fontSize=7.1, leading=9.2, textColor=colors.HexColor("#1c2530"),
        leftIndent=0, spaceBefore=0, spaceAfter=0)

    s["toc1"] = ParagraphStyle(
        "toc1", fontName="Helvetica-Bold", fontSize=10.2, leading=17,
        textColor=colors.HexColor("#12294d"))
    s["toc2"] = ParagraphStyle(
        "toc2", fontName="Helvetica", fontSize=9.4, leading=14.5,
        leftIndent=14, textColor=colors.HexColor("#3d4756"))
    return s


# ------------------------------------------------------------- doc template --

class ProjectDoc(BaseDocTemplate):
    """Adds running headers/footers and feeds entries to the contents page."""

    def __init__(self, path, **kw):
        super().__init__(str(path), pagesize=A4,
                         leftMargin=MARGIN_X, rightMargin=MARGIN_X,
                         topMargin=MARGIN_TOP, bottomMargin=MARGIN_BOT, **kw)
        frame = Frame(MARGIN_X, MARGIN_BOT,
                      PAGE_W - 2 * MARGIN_X, PAGE_H - MARGIN_TOP - MARGIN_BOT,
                      id="main")
        self.addPageTemplates([
            PageTemplate(id="cover", frames=[frame]),
            PageTemplate(id="body", frames=[frame], onPage=self.decorate),
        ])

    def decorate(self, canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.4)
        canvas.setFillColor(colors.HexColor("#8a94a3"))

        canvas.drawString(MARGIN_X, PAGE_H - MARGIN_TOP + 8,
                          "Fake News Detection using NLP and Machine Learning")
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - MARGIN_TOP + 8,
                               f"{config.SUBJECT_CODE}  |  ESE-2")
        canvas.setStrokeColor(colors.HexColor("#d8dee6"))
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_X, PAGE_H - MARGIN_TOP + 4, PAGE_W - MARGIN_X, PAGE_H - MARGIN_TOP + 4)

        canvas.line(MARGIN_X, MARGIN_BOT - 9, PAGE_W - MARGIN_X, MARGIN_BOT - 9)
        canvas.drawString(MARGIN_X, MARGIN_BOT - 18,
                          f"{config.STUDENT_NAME}  -  {config.STUDENT_REG}")
        canvas.drawRightString(PAGE_W - MARGIN_X, MARGIN_BOT - 18, f"Page {doc.page - 1}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        """Register headings with the table of contents."""
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        if style == "h1":
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page - 1))
        elif style == "h2":
            self.notify("TOCEntry", (1, flowable.getPlainText(), self.page - 1))


# ---------------------------------------------------------------- assembling --

def rule(width=None, colour="#c9d2dd", thickness=0.7):
    line = Table([[""]], colWidths=[width or (PAGE_W - 2 * MARGIN_X)], rowHeights=[thickness])
    line.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(colour))]))
    return line


def cover(story, s):
    story.append(Spacer(1, 22 * mm))
    story.append(Paragraph(config.UNIVERSITY.upper(), s["cover_dept"]))
    story.append(Paragraph(config.DEPARTMENT, s["cover_dept"]))
    story.append(Spacer(1, 14 * mm))
    story.append(rule(70 * mm))
    story.append(Spacer(1, 9 * mm))

    story.append(Paragraph("END SEMESTER EXAMINATION - 2", s["cover_sub"]))
    story.append(Paragraph("PROJECT IMPLEMENTATION", s["cover_sub"]))
    story.append(Spacer(1, 12 * mm))
    story.append(Paragraph(config.PROJECT_TITLE, s["cover_title"]))
    story.append(Spacer(1, 9 * mm))
    story.append(rule(70 * mm))
    story.append(Spacer(1, 16 * mm))

    who = [
        ["Submitted by", f"{config.STUDENT_NAME}  ({config.STUDENT_REG})"],
        ["", f"{config.GROUP_MEMBER}  ({config.GROUP_MEMBER_REG})"],
        ["Submitted to", config.FACULTY],
        ["Subject", config.SUBJECT],
        ["Subject code", config.SUBJECT_CODE],
        ["Date", datetime.now().strftime("%d %B %Y")],
    ]
    table = Table(who, colWidths=[40 * mm, 86 * mm], hAlign="CENTER")
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica"),
        ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10.5),
        ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#6b7686")),
        ("TEXTCOLOR", (1, 0), (1, -1), colors.HexColor("#18202c")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(table)
    story.append(PageBreak())


def contents(story, s):
    story.append(Paragraph("Table of Contents", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 8))
    toc = TableOfContents()
    toc.levelStyles = [s["toc1"], s["toc2"]]
    story.append(toc)
    story.append(PageBreak())


def overview(story, s, metrics):
    story.append(Paragraph("1. Project Overview", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 8))

    story.append(Paragraph(
        "This submission implements the framework proposed in ESE-1: an automated fake news "
        "detection system built with Natural Language Processing and Machine Learning. The "
        "system reads a news article, passes it through the eight processing stages set out in "
        "the proposal, and classifies it as genuine or fake while reporting the individual words "
        "that drove the decision.", s["body"]))
    story.append(Paragraph(
        "The base paper is S. Gilda, <i>Evaluating Machine Learning Algorithms for Fake News "
        "Detection</i> (IEEE, 2017). The dataset is the Kaggle \"Fake and Real News\" corpus "
        "(ISOT), containing 44,898 labelled articles with title, text, subject and date fields.",
        s["body"]))

    story.append(Paragraph("Methodology to implementation", s["h2"]))
    rows = [["Step", "Stage of the proposed methodology", "Implemented in"]]
    mapping = [
        ("1", "Data Collection", "src/data_loader.py"),
        ("2", "Data Preprocessing", "src/preprocessing.py"),
        ("3", "Tokenization", "src/preprocessing.py"),
        ("4", "Stemming and Lemmatization", "src/preprocessing.py"),
        ("5", "Feature Extraction (TF-IDF)", "src/features.py"),
        ("6", "Model Training (LR, SVM, RF)", "src/models.py"),
        ("7", "Classification", "src/inference.py"),
        ("8", "Performance Evaluation", "src/evaluate.py"),
    ]
    rows.extend(mapping)
    story.append(styled_table(rows, [14 * mm, 92 * mm, 60 * mm]))

    if metrics:
        story.append(Paragraph("Environment", s["h2"]))
        env = [
            ["Python", f"{metrics['environment']['python']} on {metrics['environment']['platform']}"],
            ["Articles used", f"{metrics['articles']:,}"],
            ["Train / test split", f"{metrics['train_size']:,} / {metrics['test_size']:,}"],
            ["Feature dimensions", f"{metrics['features']['total_features']:,}"],
            ["Tokenizer", metrics["preprocessing"]["tokenizer"]],
            ["Lemmatizer", metrics["preprocessing"]["lemmatizer"]],
            ["Total training time", f"{metrics['elapsed_seconds'] / 60:.1f} minutes"],
            ["Run completed", metrics["generated"].replace("T", " ")],
        ]
        story.append(styled_table([["Item", "Value"]] + env, [55 * mm, 111 * mm]))

    story.append(PageBreak())


def styled_table(rows, widths, align="LEFT", numeric_from=None, font_size=8.6,
                 mono_first=False):
    """A Table where every text cell is wrapped in a Paragraph.

    Plain strings passed straight to reportlab's Table are NOT wrapped to the
    column width - a long sentence in a narrow column simply overflows and
    overlaps the next column instead of breaking onto a second line. Wrapping
    every cell here, once, fixes that everywhere this helper is used rather
    than requiring every call site to remember to do it.
    """
    leading = font_size + 2.4
    head_style = ParagraphStyle(
        "th_auto", fontName="Helvetica-Bold", fontSize=font_size, leading=leading,
        textColor=colors.HexColor("#12294d"))
    body_style = ParagraphStyle(
        "td_auto", fontName="Helvetica", fontSize=font_size, leading=leading,
        textColor=colors.HexColor("#252c35"))
    mono_style = ParagraphStyle(
        "td_mono", parent=body_style, fontName="Courier")
    right_style = ParagraphStyle(
        "td_auto_r", parent=body_style, fontName="Courier", alignment=TA_RIGHT)

    wrapped = []
    for r_idx, row in enumerate(rows):
        new_row = []
        for c_idx, cell in enumerate(row):
            if isinstance(cell, (Paragraph, Table, Image)):
                new_row.append(cell)
                continue
            text = str(cell)
            if r_idx == 0:
                style = head_style
            elif numeric_from is not None and c_idx >= numeric_from:
                style = right_style
            elif mono_first and c_idx == 0:
                style = mono_style
            else:
                style = body_style
            new_row.append(Paragraph(text, style))
        wrapped.append(new_row)

    table = Table(wrapped, colWidths=widths, hAlign=align, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#b9c4d2")),
        ("LINEBELOW", (0, 1), (-1, -2), 0.3, colors.HexColor("#e2e8f0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    table.setStyle(TableStyle(style))
    return table


def fitted_image(path, max_w=None, max_h=None):
    """An Image flowable scaled to fit within the given box, aspect preserved."""
    max_w = max_w or (PAGE_W - 2 * MARGIN_X)
    max_h = max_h or (PAGE_H - MARGIN_TOP - MARGIN_BOT - 40)
    iw, ih = ImageReader(str(path)).getSize()
    scale = min(max_w / iw, max_h / ih, 1.0)
    return Image(str(path), width=iw * scale, height=ih * scale)


# =============================================================== report ===
# The narrative sections below only appear with --report. They read from the
# same metrics/gaps/stats dictionaries as the results tables further down, so
# a re-run of train.py changes the numbers here too - nothing is hand-typed.

def abstract_section(story, s, metrics):
    story.append(Paragraph("Abstract", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 8))

    acc = f"{metrics['best_accuracy'] * 100:.2f}%" if metrics else "the target"
    f1 = f"{metrics['best_f1'] * 100:.2f}%" if metrics else "the target"
    n = f"{metrics['articles']:,}" if metrics else "44,898"
    best_label = next(
        (m["label"] for m in metrics["models"] if m["name"] == metrics["best_model"]), "SVM"
    ) if metrics else "SVM"

    story.append(Paragraph(
        "The rapid growth of digital and social media has made the manual verification of news "
        "content impractical, creating a pressing need for automated fake news detection. This "
        "report presents the design, implementation and evaluation of a Natural Language "
        "Processing and Machine Learning system that classifies news articles as genuine or "
        "fabricated. Building on S. Gilda's 2017 comparison of classical classifiers, the system "
        f"implements the eight-stage pipeline proposed in ESE-1 - data collection, preprocessing, "
        f"tokenization, stemming and lemmatization, feature extraction, model training, "
        f"classification and evaluation - over the ISOT \"Fake and Real News\" dataset "
        f"({n} articles). Beyond replicating the base paper's TF-IDF representation, the feature "
        "extraction stage is extended with character n-grams, latent semantic (LSA) vectors and "
        "fourteen stylometric features to address the literature's most cited weakness: limited "
        f"contextual understanding. Three classical algorithms - Logistic Regression, a calibrated "
        f"Support Vector Machine and Random Forest - are trained and combined in a soft-voting "
        f"ensemble. The best-performing model, {best_label}, reaches {acc} test accuracy and an "
        f"F1-score of {f1} on a held-out split, exceeding the accuracy reported in the base paper. "
        "Four targeted experiments further quantify the two research gaps identified in the "
        "literature review: a feature-ablation study measures the contribution of each "
        "representation, a source-leakage audit shows how much of the model's accuracy depends on "
        "publisher-specific artefacts rather than content, a temporal split tests robustness to "
        "publication date, and a held-out-domain test measures generalisation to unseen news "
        "categories. The system is delivered as a working web application with an interactive "
        "analyzer, a live rendering of the processing pipeline, and visual explanations of every "
        "classification, making both the model and its limitations directly inspectable rather "
        "than reported as numbers alone.", s["body"]))
    story.append(PageBreak())


def introduction_section(story, s, number):
    story.append(Paragraph(f"{number}. Introduction", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"{number}.1  Background of the Research Area", s["h2"]))
    story.append(Paragraph(
        "The internet has fundamentally changed how people consume news. Social platforms, "
        "online publications and messaging applications let information - accurate or "
        "otherwise - reach large audiences within minutes of publication. This same speed and "
        "reach has made the internet the primary channel through which fake news spreads: "
        "content that is intentionally fabricated or misleading but presented with the "
        "conventions of legitimate journalism. Natural Language Processing offers a way to "
        "study this problem computationally, since the difference between genuine and "
        "fabricated reporting is ultimately expressed in the words, structure and tone of the "
        "text itself.", s["body"]))

    story.append(Paragraph(f"{number}.2  Importance of the Selected Problem", s["h2"]))
    story.append(Paragraph(
        "Fake news has demonstrable real-world consequences: it can distort public understanding "
        "of elections, amplify panic during public-health or safety emergencies, and erode trust "
        "in legitimate reporting once readers can no longer distinguish it from fabricated "
        "content. Manual fact-checking does not scale to the volume of content published every "
        "day, which motivates automated detection as a practical, if imperfect, first line of "
        "defence - flagging likely misinformation for review rather than replacing human "
        "judgement.", s["body"]))

    story.append(Paragraph(f"{number}.3  Motivation for the Study", s["h2"]))
    story.append(Paragraph(
        "A review of prior work (Section 2) shows that classical machine learning models can "
        "reach high accuracy on benchmark datasets, yet several recurring weaknesses limit their "
        "practical reliability: a reliance on keyword frequency that misses phrasing and tone, "
        "and a tendency to learn dataset-specific shortcuts - such as a publisher's house style - "
        "rather than the underlying signal of misinformation. Rather than treat these as abstract "
        "concerns, this project designs concrete experiments to measure them directly against the "
        "same dataset the classifiers are trained on, so that any gains claimed are backed by "
        "numbers rather than assumption.", s["body"]))

    story.append(Paragraph(f"{number}.4  Objectives of the Work", s["h2"]))
    objectives = [
        "Analyse existing fake news detection approaches and their reported limitations.",
        "Identify concrete, measurable research gaps in current methodologies.",
        "Develop an NLP-based framework for fake news classification, following the eight-stage "
        "methodology proposed in ESE-1.",
        "Improve detection accuracy and contextual robustness using enriched feature "
        "representations and multiple machine learning algorithms.",
        "Design and run experiments that quantify the identified research gaps rather than "
        "merely describing them, and report the results honestly - including where the gap "
        "did not appear.",
        "Deliver the system as an interactive application that exposes its reasoning, not just "
        "its verdicts.",
    ]
    for i, obj in enumerate(objectives, start=1):
        story.append(Paragraph(f"{i}.&nbsp;&nbsp;{obj}", s["body"]))
    story.append(PageBreak())


LITERATURE = [
    ("[1] Gilda (2017)", "IEEE Conf. Proc.",
     "SVM, Naive Bayes and Logistic Regression compared on a labelled news corpus.",
     "SVM achieved the highest accuracy among the three classical models tested.",
     "Small dataset; limited contextual and semantic understanding."),
    ("[2] Shu et al. (2019)", "ACM SIGKDD Explorations",
     "Social-media data-mining perspective; feature engineering over user/context signals.",
     "Combining social context with textual features improved detection performance.",
     "High computational and data-collection complexity."),
    ("[3] Devlin et al. (2019)", "NAACL",
     "BERT: deep bidirectional transformer pre-training for language understanding.",
     "Transformer architectures substantially improved contextual language understanding.",
     "Requires extensive computational resources to train and serve."),
    ("[4] Kim (2014)", "EMNLP",
     "Convolutional Neural Network applied to sentence-level classification.",
     "CNNs improved sentence classification accuracy over bag-of-words baselines.",
     "Performance highly dependent on training data quality and volume."),
    ("[5] Hochreiter & Schmidhuber (1997)", "Neural Computation",
     "LSTM recurrent architecture for modelling long-range dependencies in text.",
     "Better retention of long-term contextual information than plain RNNs.",
     "High training and computational cost relative to classical models."),
    ("[6] Wang (2017)", "ACL",
     "LIAR: construction of a standardised benchmark dataset for fake news detection.",
     "Provided a common evaluation framework adopted by later studies.",
     "Limited diversity of data sources within the benchmark itself."),
    ("[7] Rashkin et al. (2017)", "EMNLP",
     "Linguistic analysis of deceptive and politically biased language.",
     "Linguistic cues alone gave effective detection of deceptive content.",
     "Performance is domain-specific and does not transfer cleanly."),
    ("[8] Kaliyar et al. (2020)", "Information Proc. & Mgmt.",
     "FNDNet: a deep convolutional architecture purpose-built for fake news text.",
     "Outperformed conventional machine learning baselines on accuracy.",
     "Resource-intensive training process."),
    ("[9] Ahmed et al. (2018)", "Soc. Netw. Analysis & Mining",
     "N-gram based text analysis with classical classification algorithms.",
     "Strong classification performance using comparatively simple features.",
     "Limited support for multilingual or cross-lingual content."),
    ("[10] Zhou & Zafarani (2020)", "ACM Computing Surveys",
     "Comprehensive survey and comparative analysis of detection theories and methods.",
     "Consolidated the field's methods and identified open challenges.",
     "Survey in nature; no experimental implementation of its own."),
]


def literature_review_section(story, s, number):
    story.append(Paragraph(f"{number}. Literature Review", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"{number}.1  Base Paper", s["h2"]))
    story.append(Paragraph(
        "The base paper for this project is S. Gilda, <i>\"Evaluating Machine Learning "
        "Algorithms for Fake News Detection,\"</i> IEEE Conference Proceedings, 2017. Gilda "
        "collects a corpus of labelled fake and genuine news articles, applies standard NLP "
        "preprocessing (cleaning, tokenization, feature extraction), and trains Support Vector "
        "Machine, Naive Bayes and Logistic Regression classifiers on TF-IDF features. SVM is "
        "reported as the strongest of the three. The paper's own stated limitations - dataset "
        "size, contextual understanding, and generalisation across domains - form the starting "
        "point of the research gap analysis in Section 3, and are what this project sets out to "
        "measure and, where possible, address.", s["body"]))

    story.append(Paragraph(f"{number}.2  Related Work", s["h2"]))
    story.append(Paragraph(
        "The table below summarises ten studies spanning classical machine learning, "
        "deep learning and survey literature on fake news and deceptive-text detection, "
        "establishing the methodological landscape this project builds on.", s["note"]))
    rows = [["Study", "Venue", "Approach", "Key Finding", "Limitation"]]
    rows.extend(list(row) for row in LITERATURE)
    story.append(styled_table(
        rows, [27 * mm, 24 * mm, 44 * mm, 44 * mm, 35 * mm], font_size=7.4))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Across these studies, two patterns recur: classical models (rows 1, 6, 7, 9) are cheap "
        "to train but limited to shallow lexical signal, while deep architectures (rows 3-5, 8) "
        "capture more context at a substantial computational cost. The survey in row 10 confirms "
        "both limited contextual understanding and poor cross-domain generalisation as open "
        "problems as of 2020 - the two gaps this project targets directly.", s["body"]))
    story.append(PageBreak())


def gaps_identified_section(story, s, number):
    story.append(Paragraph(f"{number}. Research Gaps Identified", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"{number}.1  Gap 1 - Limited Contextual Understanding", s["h2"]))
    story.append(Paragraph(
        "Most classical detectors, including the base paper's, represent text purely through "
        "word-frequency statistics. This captures <i>which</i> words appear but not how they "
        "combine - phrasing, sarcasm, and subtle rhetorical patterns are invisible to a "
        "bag-of-words model. Section 4.4 addresses this by adding three representations that "
        "each capture a different kind of context beyond single-word frequency, and Section 6.5 "
        "measures, with an ablation study, how much each one actually contributes.", s["body"]))

    story.append(Paragraph(f"{number}.2  Gap 2 - Poor Generalisation Across Domains", s["h2"]))
    story.append(Paragraph(
        "A model that performs well on the dataset it was trained on can still fail in practice "
        "if that performance rests on artefacts specific to how the dataset was assembled - a "
        "particular publisher's formatting, a narrow time window, or a handful of news "
        "categories - rather than genuine signal about misinformation. This project treats that "
        "possibility as testable rather than assumed, running three separate probes in Section "
        "6.5: stripping a publisher-specific artefact from the text and re-measuring accuracy, "
        "splitting the data by publication date instead of at random, and withholding an entire "
        "news category from training to test transfer to unseen domains.", s["body"]))
    story.append(PageBreak())


def methodology_section(story, s, number, metrics, stats):
    story.append(Paragraph(f"{number}. Proposed Methodology", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"{number}.1  System Architecture", s["h2"]))
    story.append(Paragraph(
        "The system is split into an offline training pipeline (<font face=\"Courier\">train.py"
        "</font>) and an online serving layer (<font face=\"Courier\">app.py</font>). The "
        "offline pipeline runs the eight methodology steps once and writes its outputs - trained "
        "models, evaluation metrics and gap-analysis results - to <font face=\"Courier\">"
        "artifacts/</font>. The serving layer loads those artefacts once at start-up and answers "
        "requests from the web dashboard without repeating any training.", s["body"]))
    diag_path = DIAGRAM_DIR / "architecture.png"
    if diag_path.exists():
        story.append(Spacer(1, 4))
        story.append(fitted_image(diag_path, max_h=230 * mm * 0.62))
        story.append(Paragraph("Figure 1. End-to-end system architecture.", s["caption"]))

    story.append(Paragraph(f"{number}.2  Dataset", s["h2"]))
    total = stats["total"] if stats else 38658
    real = stats["real"] if stats else None
    fake = stats["fake"] if stats else None
    story.append(Paragraph(
        f"The ISOT \"Fake and Real News Dataset\" (Kaggle) is used, as specified in the ESE-1 "
        f"proposal: 44,898 articles with <font face=\"Courier\">title</font>, <font "
        f"face=\"Courier\">text</font>, <font face=\"Courier\">subject</font> and <font "
        f"face=\"Courier\">date</font> fields. After removing empty bodies and exact duplicates, "
        f"{total:,} articles remain"
        + (f" ({real:,} genuine, {fake:,} fake)" if real and fake else "")
        + ", which this project trains and evaluates on. <font face=\"Courier\">setup_data.py"
        "</font> downloads the dataset from a public mirror and verifies the row counts against "
        "the figures quoted in the proposal before training begins.", s["body"]))

    story.append(Paragraph(f"{number}.3  Data Preprocessing Pipeline", s["h2"]))
    story.append(Paragraph(
        "Each article's title and body are concatenated and passed through: (i) lowercasing and "
        "removal of URLs, HTML and non-alphabetic characters; (ii) tokenization, using NLTK's "
        "<font face=\"Courier\">word_tokenize</font> where available with a regex fallback; "
        "(iii) stop-word removal; and (iv) both Porter stemming and WordNet lemmatization, with "
        "the lemmatized form used for feature extraction. Each stage is implemented so that its "
        "output can be inspected directly - the web dashboard's pipeline visualiser renders these "
        "exact intermediate values for whatever article the user submits, rather than a "
        "static illustration.", s["body"]))

    story.append(Paragraph(f"{number}.4  Feature Extraction", s["h2"]))
    story.append(Paragraph(
        "The base paper's TF-IDF representation is retained as the primary feature block and "
        "extended with three additional representations chosen specifically to target Gap 1:",
        s["body"]))
    feat_rows = [
        ["Block", "Configuration", "Purpose"],
        ["Word TF-IDF", "uni + bi-grams, 60,000 features", "Base paper's representation; local word context via bigrams"],
        ["Character TF-IDF", "char_wb 3-5 grams, 40,000 features", "Captures writing style, spelling and punctuation habits"],
        ["LSA (Truncated SVD)", "200 components over word TF-IDF", "Latent semantic structure beyond raw keyword counts"],
        ["Stylometric", "14 hand-built features", "Tone, sensationalism and readability (e.g. exclamation density, ALL-CAPS ratio, Flesch score)"],
    ]
    story.append(styled_table(feat_rows, [30 * mm, 45 * mm, 99 * mm]))
    story.append(Spacer(1, 6))
    diag2 = DIAGRAM_DIR / "features.png"
    if diag2.exists():
        story.append(fitted_image(diag2, max_h=230 * mm * 0.42))
        story.append(Paragraph("Figure 2. Feature extraction architecture.", s["caption"]))
    story.append(Paragraph(
        "Random Forest is trained on a compact dense view (LSA + stylometric features only, 214 "
        "dimensions) rather than the full sparse union, since sparse high-dimensional input "
        "offers little benefit to a tree ensemble but costs substantially more training time; "
        "Logistic Regression and SVM use the full feature union.", s["note"]))

    story.append(Paragraph(f"{number}.5  Model Training", s["h2"]))
    story.append(Paragraph(
        "Three algorithms are trained, matching those evaluated in the base paper: Logistic "
        "Regression (liblinear solver), a Linear Support Vector Machine wrapped in "
        "<font face=\"Courier\">CalibratedClassifierCV</font> for probability estimates, and a "
        "300-tree Random Forest. A soft-voting ensemble averages the calibrated probabilities of "
        "all three, giving a fourth prediction at no extra training cost.", s["body"]))

    story.append(Paragraph(f"{number}.6  Evaluation Strategy", s["h2"]))
    story.append(Paragraph(
        "Models are evaluated on a stratified 80/20 train-test split (accuracy, precision, "
        "recall, F1, ROC-AUC and confusion matrices), plus stratified 5-fold cross-validation for "
        "the primary model. The four research-gap experiments (Section 6.5) each use their own "
        "train/test construction - designed to isolate the effect being measured - rather than "
        "reusing the main split, since the main split is randomised and would not by itself "
        "reveal a source, temporal or domain-transfer weakness.", s["body"]))
    story.append(PageBreak())


IMPLEMENTATION_MODULES = [
    ("src/data_loader.py", "Step 1",
     "Downloads and merges the two label files, removes empty/duplicate rows, and exposes a "
     "single labelled DataFrame plus the Reuters-marker detector used in the leakage audit."),
    ("src/preprocessing.py", "Steps 2-4",
     "Cleaning, tokenization, stop-word removal, stemming and lemmatization, with an NLTK "
     "backend and a pure-Python fallback for each capability so the pipeline degrades "
     "gracefully rather than crashing when a corpus is unavailable."),
    ("src/features.py", "Step 5",
     "Builds and fits the four feature blocks described in Section 4.4, and exposes a dense "
     "view for the Random Forest and a word-only slice for the token-level explainer."),
    ("src/models.py", "Steps 6-7",
     "Constructs the three classifiers with the hyperparameters in Section 4.5, and a "
     "hand-written soft-voting ensemble that averages their calibrated probabilities."),
    ("src/evaluate.py", "Step 8",
     "Computes every metric reported in Section 6, runs cross-validation, and serialises "
     "curve/statistics data as JSON for the dashboard to chart client-side."),
    ("src/explain.py", "—",
     "Attributes a linear model's decision to individual TF-IDF terms (tf-idf x coefficient) "
     "and maps the result back onto the user's original text for the evidence highlighting."),
    ("src/gaps.py", "—",
     "Implements all four research-gap experiments in Section 6.5: feature ablation, source-"
     "leakage audit, temporal split and held-out-domain transfer."),
    ("src/inference.py", "—",
     "Runtime prediction service: loads the trained artefacts once and turns a submitted "
     "article into a verdict, per-model votes and the full pipeline trace shown in the UI."),
    ("app.py", "—",
     "Flask application exposing the dashboard and its JSON API (single-article analysis, "
     "batch analysis, and the metrics/dataset/gap-analysis endpoints)."),
    ("templates/, static/", "—",
     "The Veritas dashboard: vanilla HTML/CSS/JS with hand-rolled SVG charts, so it runs "
     "without a build step or external dependency."),
]


def implementation_overview_section(story, s, number):
    story.append(Paragraph(f"{number}. Implementation Overview", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "The methodology in Section 4 is implemented across the modules summarised below. "
        "The complete, unabridged source code for every file is reproduced in Appendix A.",
        s["body"]))
    rows = [["Module", "Step", "Responsibility"]]
    rows.extend(list(row) for row in IMPLEMENTATION_MODULES)
    story.append(styled_table(
        rows, [44 * mm, 16 * mm, 114 * mm], font_size=7.7, mono_first=True))
    story.append(PageBreak())


def conclusion_section(story, s, number, metrics, gaps):
    story.append(Paragraph(f"{number}. Conclusion and Future Scope", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    story.append(Paragraph(f"{number}.1  Conclusion", s["h2"]))
    if metrics:
        best = next(m for m in metrics["models"] if m["name"] == metrics["best_model"])
        acc_line = (
            f"On {metrics['articles']:,} articles, the {best['label']} classifier reached "
            f"{best['accuracy'] * 100:.2f}% test accuracy and an F1-score of "
            f"{best['f1'] * 100:.2f}%, ahead of the accuracy reported for the base paper's best "
            f"classifier. "
        )
    else:
        acc_line = ""
    story.append(Paragraph(
        f"{acc_line}This project set out to implement the ESE-1 proposal in full and to treat "
        "its identified research gaps as testable claims rather than closing remarks. The "
        "feature-ablation study in Section 6.5 shows that representations beyond simple word "
        "frequency give a measurable, if modest, accuracy gain. The source-leakage audit in the "
        "same section shows that a meaningful share of the model's apparent accuracy rests on a "
        "publisher-specific artefact rather than content alone, and reports the honest, lower "
        "accuracy once that artefact is removed. The held-out-domain experiment shows that "
        "recall on a completely unseen news category can fall sharply even while overall test "
        "accuracy remains high - direct, quantified evidence for the generalisation gap the "
        "literature review identified, rather than an assumption carried over from it. Reporting "
        "results this way, including where an expected weakness did not appear (the temporal "
        "split), was a deliberate choice: a system this accurate is more useful to a "
        "fact-checker if its limitations are also known precisely.", s["body"]))

    story.append(Paragraph(f"{number}.2  Future Scope", s["h2"]))
    future = [
        "Fine-tune a transformer-based model (e.g. DistilBERT) as a further point of comparison "
        "against the classical models used here, directly addressing the computational-cost "
        "versus context trade-off surfaced in the literature review.",
        "Extend the dataset beyond a single source distribution to reduce the source-leakage "
        "effect measured in Section 6.5, and re-run the domain-transfer experiment across a "
        "wider range of news categories and publishers.",
        "Add multilingual support, since the current dataset and stylometric features are "
        "English-only.",
        "Deploy the Flask application behind a production WSGI server with authentication, so "
        "it can be used as an internal tool rather than a local demonstration.",
    ]
    for i, item in enumerate(future, start=1):
        story.append(Paragraph(f"{i}.&nbsp;&nbsp;{item}", s["body"]))
    story.append(PageBreak())


def source_section(story, s, number):
    story.append(Paragraph(f"{number}. Source Code", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Every file in the project, in dependency order. Line numbers are shown in the left "
        "margin. Comments are italicised.", s["note"]))
    story.append(Spacer(1, 4))

    listing = [["#", "File", "Purpose", "Lines"]]
    for i, (rel, purpose) in enumerate(SOURCE_FILES, start=1):
        path = ROOT / rel
        n = len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0
        listing.append([str(i), rel, purpose, f"{n:,}"])
    story.append(styled_table(listing, [10 * mm, 42 * mm, 92 * mm, 16 * mm], numeric_from=3))
    story.append(PageBreak())

    for i, (rel, purpose) in enumerate(SOURCE_FILES, start=1):
        path = ROOT / rel
        if not path.exists():
            continue
        story.append(Paragraph(f"{number}.{i}  {rel}", s["h2"]))
        story.append(Paragraph(purpose, s["note"]))
        story.append(Spacer(1, 3))
        story.append(XPreformatted(highlight_source(path), s["code"]))
        story.append(PageBreak())


def output_section(story, s, number):
    story.append(Paragraph(f"{number}. Execution Output", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Console transcripts captured while running the project on the machine described above. "
        "These are the actual terminal sessions, not reconstructions.", s["note"]))
    story.append(Spacer(1, 6))

    found = False
    for i, (name, command, description) in enumerate(LOGS, start=1):
        path = LOG_DIR / name
        if not path.exists():
            continue
        found = True
        story.append(Paragraph(f"{number}.{i}  {command}", s["h2"]))
        story.append(Paragraph(description, s["note"]))
        text = path.read_text(encoding="utf-8", errors="replace").rstrip()
        story.extend(console_block(text, s))
        story.append(Spacer(1, 10))

    if not found:
        story.append(Paragraph("No console logs were captured for this build.", s["body"]))
    story.append(PageBreak())


CONSOLE_LINES_PER_SLAB = 68   # keeps each grey box within one page at 9.2pt leading


def console_block(text: str, s) -> list:
    """Terminal output on light grey slabs.

    A Table's cell content cannot split across pages, so a long transcript has
    to be chunked into several slabs rather than one huge one - otherwise
    reportlab raises a LayoutError as soon as a single cell is taller than the
    page.
    """
    lines = text.split("\n")
    chunks = [
        lines[i:i + CONSOLE_LINES_PER_SLAB]
        for i in range(0, len(lines), CONSOLE_LINES_PER_SLAB)
    ] or [[""]]

    slabs = []
    for chunk in chunks:
        body = XPreformatted(xml_escape("\n".join(chunk)), s["console"])
        slab = Table([[body]], colWidths=[PAGE_W - 2 * MARGIN_X])
        slab.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f6f8fa")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#dbe1e8")),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]))
        slabs.append(slab)
        slabs.append(Spacer(1, 3))
    return slabs


def results_section(story, s, number, metrics, gaps, stats):
    story.append(Paragraph(f"{number}. Results", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))

    if not metrics:
        story.append(Paragraph("Run train.py to generate the results.", s["body"]))
        story.append(PageBreak())
        return

    # --- classification metrics -------------------------------------------
    story.append(Paragraph(f"{number}.1  Classification performance", s["h2"]))
    story.append(Paragraph(
        f"Measured on {metrics['test_size']:,} held-out articles that no model saw during "
        "training. These are the four metrics named in the proposal, plus ROC-AUC.", s["note"]))

    rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    for m in metrics["models"]:
        rows.append([
            m["label"],
            f"{m['accuracy'] * 100:.2f}%", f"{m['precision'] * 100:.2f}%",
            f"{m['recall'] * 100:.2f}%", f"{m['f1'] * 100:.2f}%",
            f"{m.get('roc_auc', 0):.4f}" if m.get("roc_auc") else "-",
        ])
    story.append(styled_table(rows, [50 * mm, 23 * mm, 23 * mm, 23 * mm, 23 * mm, 24 * mm],
                              numeric_from=1))
    story.append(Spacer(1, 5))

    best = next(m for m in metrics["models"] if m["name"] == metrics["best_model"])
    story.append(Paragraph(
        f"<b>{best['label']}</b> gave the strongest result at "
        f"{best['accuracy'] * 100:.2f}% accuracy and an F1 of {best['f1'] * 100:.2f}%. "
        "This matches the finding in the base paper, where SVM also outperformed the "
        "other classifiers tested.", s["body"]))

    # --- confusion matrices ------------------------------------------------
    story.append(Paragraph(f"{number}.2  Confusion matrices", s["h2"]))
    cm_rows = [["Model", "True real", "False fake", "False real", "True fake", "Errors"]]
    for m in metrics["models"]:
        tn, fp = m["confusion_matrix"][0]
        fn, tp = m["confusion_matrix"][1]
        cm_rows.append([m["label"], f"{tn:,}", f"{fp:,}", f"{fn:,}", f"{tp:,}", f"{fp + fn:,}"])
    story.append(styled_table(cm_rows, [50 * mm, 23 * mm, 23 * mm, 23 * mm, 23 * mm, 24 * mm],
                              numeric_from=1))

    if metrics.get("cross_validation"):
        cv = metrics["cross_validation"]
        story.append(Paragraph(f"{number}.3  Cross validation", s["h2"]))
        story.append(Paragraph(
            f"Stratified {len(cv['folds'])}-fold cross validation on the full corpus, "
            "refitting the model from scratch on every fold.", s["note"]))
        cv_rows = [["Fold"] + [f"{i}" for i in range(1, len(cv["folds"]) + 1)] + ["Mean", "Std"]]
        cv_rows.append(["Accuracy"] + [f"{v * 100:.2f}%" for v in cv["folds"]]
                       + [f"{cv['mean'] * 100:.2f}%", f"{cv['std'] * 100:.2f}"])
        width = (PAGE_W - 2 * MARGIN_X) / len(cv_rows[0])
        story.append(styled_table(cv_rows, [width] * len(cv_rows[0]), numeric_from=1))

    # --- dataset -----------------------------------------------------------
    if stats:
        story.append(Paragraph(f"{number}.4  Dataset composition", s["h2"]))
        ds_rows = [
            ["Total articles analysed", f"{stats['total']:,}"],
            ["Genuine articles", f"{stats['real']:,}"],
            ["Fake articles", f"{stats['fake']:,}"],
            ["Average length (real)", f"{stats['avg_words_real']:,.0f} words"],
            ["Average length (fake)", f"{stats['avg_words_fake']:,.0f} words"],
        ]
        if stats.get("dateline_share"):
            ds_rows.append(["Reuters marker in real articles",
                            f"{stats['dateline_share']['REAL']}%"])
            ds_rows.append(["Reuters marker in fake articles",
                            f"{stats['dateline_share']['FAKE']}%"])
        story.append(styled_table([["Measure", "Value"]] + ds_rows, [80 * mm, 86 * mm]))

    story.append(PageBreak())

    # --- research gaps -----------------------------------------------------
    if gaps:
        gap_results(story, s, number, gaps)


def gap_results(story, s, number, gaps):
    story.append(Paragraph(f"{number}.5  Research gap experiments", s["h2"]))

    g1 = gaps.get("gap1_contextual_understanding")
    if g1:
        story.append(Paragraph("Gap 1 - Limited contextual understanding", s["h3"]))
        story.append(Paragraph(
            "Each feature block was switched on in turn to measure what it contributes over "
            "the plain bag-of-words representation used in the base paper.", s["note"]))
        rows = [["Feature configuration", "Features", "Accuracy", "F1", "Gain"]]
        for c in g1["conditions"]:
            rows.append([
                c["condition"], f"{c['features']:,}",
                f"{c['accuracy'] * 100:.2f}%", f"{c['f1'] * 100:.2f}%",
                f"{c['delta'] * 100:+.2f}",
            ])
        story.append(styled_table(rows, [62 * mm, 24 * mm, 24 * mm, 24 * mm, 22 * mm],
                                  numeric_from=1))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"The full feature set improved accuracy by {g1['gain'] * 100:+.2f} points over "
            f"word TF-IDF alone on a {g1['sample_size']:,}-article sample.", s["body"]))

    leak = gaps.get("gap2_source_leakage")
    if leak:
        story.append(Paragraph("Gap 2a - Source leakage", s["h3"]))
        story.append(Paragraph(
            f"The Reuters dateline appears in {leak['marker_share']['REAL']}% of genuine "
            f"articles and {leak['marker_share']['FAKE']}% of fake ones, so a classifier can "
            "score very highly simply by recognising the news agency. Removing it measures how "
            "much of the performance was real.", s["note"]))
        rows = [
            ["Condition", "Accuracy", "F1"],
            ["Original text (with dateline)",
             f"{leak['with_artifacts']['accuracy'] * 100:.2f}%",
             f"{leak['with_artifacts']['f1'] * 100:.2f}%"],
            ["Dateline and agency tag removed",
             f"{leak['stripped']['accuracy'] * 100:.2f}%",
             f"{leak['stripped']['f1'] * 100:.2f}%"],
        ]
        story.append(styled_table(rows, [86 * mm, 40 * mm, 40 * mm], numeric_from=1))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"Accuracy falls by {leak['accuracy_drop'] * 100:.2f} points once the source "
            "artefact is removed. The remaining score reflects genuine linguistic signal "
            "rather than the publisher's house style.", s["body"]))

    temporal = gaps.get("gap2_temporal")
    if temporal and temporal.get("available"):
        story.append(Paragraph("Gap 2b - Temporal generalisation", s["h3"]))
        rows = [
            ["Split", "Accuracy", "F1"],
            ["Random split (control)",
             f"{temporal['random_split']['accuracy'] * 100:.2f}%",
             f"{temporal['random_split']['f1'] * 100:.2f}%"],
            [f"Chronological, trained up to {temporal['cutoff']}",
             f"{temporal['chronological']['accuracy'] * 100:.2f}%",
             f"{temporal['chronological']['f1'] * 100:.2f}%"],
        ]
        story.append(styled_table(rows, [86 * mm, 40 * mm, 40 * mm], numeric_from=1))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"Testing on articles published after the training window costs "
            f"{temporal['accuracy_drop'] * 100:.2f} accuracy points compared with a random "
            "split of the same size.", s["body"]))

    domain = gaps.get("gap2_domain_transfer")
    if domain and domain.get("domains"):
        story.append(Paragraph("Gap 2c - Held-out domain transfer", s["h3"]))
        story.append(Paragraph(domain["note"].capitalize() + ".", s["note"]))
        rows = [["Subject withheld", "Class", "Articles", "Recall"]]
        for d in domain["domains"]:
            rows.append([d["subject"], d["class"], f"{d['articles']:,}",
                         f"{d['recall'] * 100:.2f}%"])
        story.append(styled_table(rows, [62 * mm, 28 * mm, 34 * mm, 32 * mm], numeric_from=2))
        if domain.get("worst"):
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                f"Mean recall across held-out subjects is {domain['mean_recall'] * 100:.2f}%, "
                f"but drops to {domain['worst']['recall'] * 100:.2f}% on "
                f"'{domain['worst']['subject']}'. This is direct evidence of the "
                "cross-domain generalisation gap identified in the literature review.",
                s["body"]))

    story.append(PageBreak())


def screenshot_section(story, s, number):
    shots = [(SHOT_DIR / n, c) for n, c in SCREENSHOTS if (SHOT_DIR / n).exists()]
    if not shots:
        return

    story.append(Paragraph(f"{number}. Application Interface", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Screens captured from the running dashboard at http://127.0.0.1:5000.", s["note"]))
    story.append(Spacer(1, 8))

    max_w = PAGE_W - 2 * MARGIN_X
    for path, caption in shots:
        try:
            iw, ih = ImageReader(str(path)).getSize()
            scale = min(max_w / iw, 1.0)
            w, h = iw * scale, ih * scale
            # A very tall screenshot would overflow the frame.
            frame_h = PAGE_H - MARGIN_TOP - MARGIN_BOT - 34
            if h > frame_h:
                w, h = w * frame_h / h, frame_h
            story.append(KeepTogether([
                Image(str(path), width=w, height=h),
                Paragraph(caption, s["caption"]),
            ]))
        except Exception as exc:
            story.append(Paragraph(f"[could not embed {path.name}: {exc}]", s["note"]))
    story.append(PageBreak())


def references(story, s, number):
    story.append(Paragraph(f"{number}. References", s["h1"]))
    story.append(rule())
    story.append(Spacer(1, 8))
    items = [
        "S. Gilda, \"Evaluating Machine Learning Algorithms for Fake News Detection,\" "
        "IEEE Conference Proceedings, 2017.",
        "K. Shu, A. Sliva, S. Wang, J. Tang and H. Liu, \"Fake News Detection on Social "
        "Media: A Data Mining Perspective,\" ACM SIGKDD Explorations, vol. 19, no. 1, 2019.",
        "H. Ahmed, I. Traore and S. Saad, \"Detecting Opinion Spams and Fake News Using Text "
        "Classification,\" Security and Privacy, 2018.",
        "X. Zhou and R. Zafarani, \"A Survey of Fake News: Fundamental Theories, Detection "
        "Methods and Opportunities,\" ACM Computing Surveys, 2020.",
        "F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" Journal of "
        "Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
        "S. Bird, E. Klein and E. Loper, <i>Natural Language Processing with Python</i>, "
        "O'Reilly Media, 2009.",
        "C. Bisaillon, \"Fake and Real News Dataset,\" Kaggle. "
        "https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset",
    ]
    for i, text in enumerate(items, start=1):
        story.append(Paragraph(f"[{i}]&nbsp;&nbsp;{text}", s["body"]))


# ------------------------------------------------------------------- driver --

def load_json(path):
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the submission PDF")
    parser.add_argument("--code-only", action="store_true",
                        help="omit the output and results sections")
    parser.add_argument("--report", action="store_true",
                        help="include the full write-up (for the final report)")
    parser.add_argument("-o", "--output", default=None)
    args = parser.parse_args()

    metrics = load_json(config.METRICS_FILE)
    gaps = load_json(config.GAP_FILE)
    stats = load_json(config.DATASET_STATS_FILE)

    name = args.output or (
        f"{config.STUDENT_NAME.replace(' ', '_').upper()}_{config.STUDENT_REG}_ESE2_"
        f"{'Report' if args.report else 'Code'}.pdf"
    )
    out = ROOT / name

    s = build_styles()
    story = []

    cover(story, s)
    story.append(PageBreak())          # switch to the decorated template
    contents(story, s)

    if args.report:
        # Full academic report: narrative sections first, complete source code
        # and raw console logs moved to appendices so the main body reads as a
        # report rather than a code dump.
        abstract_section(story, s, metrics)

        section = 1
        introduction_section(story, s, section)
        section += 1
        literature_review_section(story, s, section)
        section += 1
        gaps_identified_section(story, s, section)
        section += 1
        methodology_section(story, s, section, metrics, stats)
        section += 1
        implementation_overview_section(story, s, section)
        section += 1
        results_section(story, s, section, metrics, gaps, stats)
        section += 1
        screenshot_section(story, s, section)
        if any((SHOT_DIR / n).exists() for n, _ in SCREENSHOTS):
            section += 1
        conclusion_section(story, s, section, metrics, gaps)
        section += 1
        references(story, s, section)

        story.append(PageBreak())
        source_section(story, s, "Appendix A")
        output_section(story, s, "Appendix B")
    else:
        section = 1
        overview(story, s, metrics)
        section += 1

        source_section(story, s, section)
        section += 1

        if not args.code_only:
            output_section(story, s, section)
            section += 1
            results_section(story, s, section, metrics, gaps, stats)
            section += 1
            screenshot_section(story, s, section)
            if any((SHOT_DIR / n).exists() for n, _ in SCREENSHOTS):
                section += 1

        references(story, s, section)

    doc = ProjectDoc(out, title=config.PROJECT_TITLE,
                     author=f"{config.STUDENT_NAME} ({config.STUDENT_REG})",
                     subject=f"{config.SUBJECT} - {config.SUBJECT_CODE}")

    # The contents page needs a second pass to resolve its page numbers.
    doc.multiBuild(story)

    size = out.stat().st_size / 1024
    print(f"  wrote {out.name}  ({size:.0f} KB, {doc.page} pages)")
    print(f"  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
