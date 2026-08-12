"""
Generates the two architecture diagrams embedded in the full report:
    artifacts/diagrams/architecture.png     end-to-end system architecture
    artifacts/diagrams/features.png         multi-block feature extraction

Print-friendly light theme (matches the report's colour language), high DPI so
it stays crisp when scaled down in the PDF.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parent / "artifacts" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#0f1b33"
SUB = "#5a6472"
LINE = "#c9d2dd"
BG = "#ffffff"

BLUE = "#e8f2fb"
BLUE_LINE = "#3b82c4"
PURPLE = "#efe9fb"
PURPLE_LINE = "#7c5cd0"
TEAL = "#e3f7f1"
TEAL_LINE = "#199e7c"
AMBER = "#fdf1e0"
AMBER_LINE = "#c9820f"
ROSE = "#fdeaee"
ROSE_LINE = "#d63f63"


def box(ax, x, y, w, h, text, sub=None, fill=BLUE, edge=BLUE_LINE, fs=10.2, sub_fs=8.2, bold=True):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.03",
        linewidth=1.3, edgecolor=edge, facecolor=fill,
        mutation_aspect=1,
    )
    ax.add_patch(patch)
    if sub:
        ax.text(x + w / 2, y + h * 0.62, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=INK, family="DejaVu Sans")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=sub_fs, color=SUB, family="DejaVu Sans")
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, fontweight="bold" if bold else "normal", color=INK, family="DejaVu Sans")
    return (x, y, w, h)


def arrow(ax, b1, b2, side1="right", side2="left", colour="#8b95a5", style="-", lw=1.4, curve=0.0):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    pts = {
        "right": (x1 + w1, y1 + h1 / 2), "left": (x1, y1 + h1 / 2),
        "top": (x1 + w1 / 2, y1 + h1), "bottom": (x1 + w1 / 2, y1),
    }
    pts2 = {
        "right": (x2 + w2, y2 + h2 / 2), "left": (x2, y2 + h2 / 2),
        "top": (x2 + w2 / 2, y2 + h2), "bottom": (x2 + w2 / 2, y2),
    }
    a = FancyArrowPatch(pts[side1], pts2[side2],
                        arrowstyle="-|>", mutation_scale=13,
                        linewidth=lw, color=colour, linestyle=style,
                        connectionstyle=f"arc3,rad={curve}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)


def label(ax, x, y, text, fs=8.6, colour=SUB, weight="normal", ha="left"):
    ax.text(x, y, text, fontsize=fs, color=colour, fontweight=weight, ha=ha, family="DejaVu Sans")


# ============================================================= diagram 1 ===
def architecture_diagram():
    fig, ax = plt.subplots(figsize=(11.2, 7.0), dpi=220)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    fig.patch.set_facecolor(BG)

    label(ax, 0.15, 6.75, "SYSTEM ARCHITECTURE", fs=10.5, colour=BLUE_LINE, weight="bold")
    label(ax, 0.15, 6.5, "End-to-end data flow from raw dataset to the served verdict", fs=8.8, colour=SUB)

    # --- data layer ---
    d1 = box(ax, 0.3, 5.5, 2.1, 0.62, "True.csv / Fake.csv", "44,898 articles (Kaggle / ISOT)", fill=BLUE, edge=BLUE_LINE)

    # --- offline pipeline (steps 1-8) ---
    p1 = box(ax, 0.3, 4.35, 2.1, 0.62, "Data Collection", "de-dup, clean -> 38,658 rows", fill=BLUE, edge=BLUE_LINE)
    p2 = box(ax, 0.3, 3.35, 2.1, 0.62, "Preprocessing", "clean -> tokenize -> stem/lemma", fill=PURPLE, edge=PURPLE_LINE)
    p3 = box(ax, 0.3, 2.35, 2.1, 0.62, "Feature Extraction", "TF-IDF + LSA + stylometry", fill=TEAL, edge=TEAL_LINE)
    p4 = box(ax, 0.3, 1.35, 2.1, 0.62, "Model Training", "LogReg / SVM / Random Forest", fill=AMBER, edge=AMBER_LINE)
    p5 = box(ax, 0.3, 0.35, 2.1, 0.62, "Evaluation", "accuracy, F1, ROC-AUC, 5-fold CV", fill=ROSE, edge=ROSE_LINE)

    arrow(ax, d1, p1, "bottom", "top")
    arrow(ax, p1, p2, "bottom", "top")
    arrow(ax, p2, p3, "bottom", "top")
    arrow(ax, p3, p4, "bottom", "top")
    arrow(ax, p4, p5, "bottom", "top")

    label(ax, 0.3, 6.05, "OFFLINE  ·  train.py", fs=8, colour=SUB, weight="bold")

    # --- artifacts ---
    a1 = box(ax, 2.95, 3.35, 1.95, 0.95, "artifacts/",
            "models/*.joblib\nmetrics.json\ngap_analysis.json", fill="#f3f4f7", edge="#9aa4b3", fs=9.6, sub_fs=7.6)
    arrow(ax, p5, a1, "right", "left", curve=0.12)

    # --- gap experiments branch ---
    g1 = box(ax, 2.95, 1.85, 1.95, 0.95, "gaps.py",
            "leakage audit\ntemporal split\nfeature ablation", fill="#f3f4f7", edge="#9aa4b3", fs=9.6, sub_fs=7.6)
    arrow(ax, p3, g1, "right", "left", curve=0.12)
    arrow(ax, g1, a1, "top", "bottom", curve=0.0)

    # --- serving layer ---
    s1 = box(ax, 5.55, 4.35, 2.15, 0.85, "inference.py", "DetectionService\nloads models once", fill=AMBER, edge=AMBER_LINE, fs=9.8, sub_fs=7.8)
    arrow(ax, a1, s1, "right", "left", curve=-0.05)

    s2 = box(ax, 5.55, 3.05, 2.15, 0.85, "app.py", "Flask API\n/api/analyze  /api/batch", fill=ROSE, edge=ROSE_LINE, fs=9.8, sub_fs=7.8)
    arrow(ax, s1, s2, "bottom", "top")

    s3 = box(ax, 5.55, 1.75, 2.15, 0.85, "Veritas Dashboard", "templates/  static/\nHTML + CSS + JS", fill=BLUE, edge=BLUE_LINE, fs=9.8, sub_fs=7.8)
    arrow(ax, s2, s3, "bottom", "top", curve=0.0)
    arrow(ax, s3, s2, "top", "bottom", curve=-0.35)
    label(ax, 5.6, 1.55, "JSON over HTTP (fetch)", fs=7.4, colour=SUB)

    u1 = box(ax, 5.55, 0.35, 2.15, 0.85, "Browser", "faculty / user\nviews the verdict", fill="#eef1f5", edge="#9aa4b3", fs=9.8, sub_fs=7.8)
    arrow(ax, s3, u1, "bottom", "top")

    label(ax, 5.55, 5.35, "ONLINE  ·  app.py", fs=8, colour=SUB, weight="bold")

    # --- outer boundary group labels ---
    ax.add_patch(mpatches.FancyBboxPatch((0.12, 0.15), 5.0, 6.35, boxstyle="round,pad=0.02,rounding_size=0.04",
                                         linewidth=1, edgecolor="#dfe4ea", facecolor="none", linestyle=(0, (4, 3))))
    ax.add_patch(mpatches.FancyBboxPatch((5.35, 0.15), 2.6, 5.35, boxstyle="round,pad=0.02,rounding_size=0.04",
                                         linewidth=1, edgecolor="#dfe4ea", facecolor="none", linestyle=(0, (4, 3))))

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "architecture.png", facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print("wrote architecture.png")


# ============================================================= diagram 2 ===
def features_diagram():
    fig, ax = plt.subplots(figsize=(11.2, 4.6), dpi=220)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    fig.patch.set_facecolor(BG)

    label(ax, 0.15, 4.35, "FEATURE EXTRACTION ARCHITECTURE", fs=10.5, colour=TEAL_LINE, weight="bold")
    label(ax, 0.15, 4.1, "Four representations of the same article, fused into one feature matrix", fs=8.8, colour=SUB)

    src = box(ax, 0.25, 1.7, 1.55, 0.85, "Article", "raw + normalised\ntext", fill="#eef1f5", edge="#9aa4b3", fs=9.5, sub_fs=7.6)

    blocks = [
        (2.35, 3.05, "Word TF-IDF", "uni+bi-grams\n60,000 dims", BLUE, BLUE_LINE),
        (2.35, 2.10, "Char TF-IDF", "3-5 grams (char_wb)\n40,000 dims", PURPLE, PURPLE_LINE),
        (2.35, 1.15, "LSA (SVD)", "200 latent dims\n~15% variance", TEAL, TEAL_LINE),
        (2.35, 0.20, "Stylometry", "14 hand-built\nfeatures", AMBER, AMBER_LINE),
    ]
    made = []
    for x, y, t, sub, fill, edge in blocks:
        b = box(ax, x, y, 2.35, 0.85, t, sub, fill=fill, edge=edge, fs=9.6, sub_fs=7.6)
        made.append(b)
        arrow(ax, src, b, "right", "left", curve=0.0)

    fuse = box(ax, 6.35, 1.7, 1.7, 0.85, "hstack()", "sparse feature\nunion", fill="#f3f4f7", edge="#9aa4b3", fs=9.6, sub_fs=7.6)
    for b in made:
        arrow(ax, b, fuse, "right", "left", curve=0.0)

    out1 = box(ax, 8.75, 2.55, 2.15, 0.7, "LogReg / SVM", "full sparse matrix\n100,214 dims", fill=ROSE, edge=ROSE_LINE, fs=9.3, sub_fs=7.4)
    out2 = box(ax, 8.75, 1.55, 2.15, 0.7, "Random Forest", "dense view only\nLSA + stylometry (214)", fill=ROSE, edge=ROSE_LINE, fs=9.3, sub_fs=7.4)
    arrow(ax, fuse, out1, "right", "left", curve=0.15)
    arrow(ax, fuse, out2, "right", "left", curve=-0.15)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "features.png", facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print("wrote features.png")


if __name__ == "__main__":
    architecture_diagram()
    features_diagram()
