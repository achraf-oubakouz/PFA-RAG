"""
RAG Chunking — Full Pipeline
=============================
Reads your text file, runs 7 chunking methods, computes all metrics,
and displays comparison graphs.

Install dependencies:
    pip install scikit-learn numpy pandas matplotlib

Usage:
    - Set DATA_PATH to the path of your data_cleaned.txt
    - Run in Spyder (or any Python environment)
"""

import matplotlib
matplotlib.use('TkAgg')   # change to 'TkAgg' if Qt5 is not installed

import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from matplotlib.gridspec import GridSpec
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIG  —  update DATA_PATH to wherever your file is
# =============================================================================
DATA_PATH  = "data_cleaned.txt"   # <-- change this if needed

FIXED_SIZE = 500      # chars per block (fixed-size method)
WIN_SIZE   = 600      # window size in chars (sliding window)
OVERLAP    = 100      # overlap in chars (sliding window)
MAX_CHUNKS = 400      # max chunks sent to embedder (memory cap)
K          = 5        # k for Recall@k / Precision@k
SEM_THRESH = 0.25     # cosine similarity threshold (semantic chunking)
SVD_DIMS   = 100      # number of LSA dimensions

print("=" * 65)
print("  RAG CHUNKING — FULL PIPELINE")
print("=" * 65)
text = Path(DATA_PATH).read_text(encoding="utf-8")
print(f"  Corpus loaded : {len(text):,} characters\n")


# =============================================================================
# 1. CHUNKING METHODS
# =============================================================================

def chunk_fixed_size(text, size=FIXED_SIZE):
    """
    Split text into non-overlapping blocks of exactly 'size' characters.
    Simple baseline — no linguistic awareness.
    """
    chunks = []
    for i in range(0, len(text), size):
        piece = text[i:i + size].strip()
        if piece:
            chunks.append(piece)
    return chunks


def chunk_sentences(text, max_chars=600):
    """
    Split on sentence-ending punctuation (. ! ?), then merge consecutive
    sentences until the accumulated length reaches max_chars.
    Preserves sentence boundaries.
    """
    raw = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for sentence in raw:
        if len(current) + len(sentence) < max_chars:
            current += (" " if current else "") + sentence
        else:
            if current.strip():
                chunks.append(current.strip())
            current = sentence
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if len(c) > 30]


def chunk_paragraphs(text):
    """
    Split on blank lines (double newline).
    Natural document structure — works well for academic/structured texts.
    """
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if len(p.strip()) > 50]


def chunk_semantic(text, threshold=SEM_THRESH):
    """
    Semantic similarity chunking using TF-IDF cosine similarity.

    Algorithm:
      1. Split text into sentences.
      2. Embed all sentences with TF-IDF.
      3. For each new sentence, compute cosine similarity with the
         current chunk centroid (mean of its sentence embeddings).
      4. If similarity >= threshold -> append to current chunk.
         Otherwise -> close current chunk, start a new one.

    Result: semantically coherent chunks of variable length.
    """
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text)
                 if len(s.strip()) > 20]
    if len(sentences) < 3:
        return chunk_paragraphs(text)

    vectorizer   = TfidfVectorizer(max_features=8000, sublinear_tf=True)
    tfidf_matrix = vectorizer.fit_transform(sentences).toarray()

    chunks            = []
    current_sentences = [sentences[0]]
    current_indices   = [0]

    for i in range(1, len(sentences)):
        centroid = tfidf_matrix[current_indices].mean(axis=0, keepdims=True)
        sim      = cosine_similarity(centroid, tfidf_matrix[i:i+1])[0, 0]

        if sim >= threshold:
            current_sentences.append(sentences[i])
            current_indices.append(i)
        else:
            chunks.append(" ".join(current_sentences))
            current_sentences = [sentences[i]]
            current_indices   = [i]

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return [c for c in chunks if len(c) > 30]


def chunk_sliding_window(text, window=WIN_SIZE, overlap=OVERLAP):
    """
    Overlapping sliding window over characters.
    step = window - overlap -> consecutive chunks share 'overlap' chars.
    The overlap ensures no context is lost at chunk boundaries.
    """
    step = window - overlap
    chunks = []
    for i in range(0, len(text), step):
        piece = text[i:i + window].strip()
        if len(piece) > 50:
            chunks.append(piece)
    return chunks


def chunk_recursive(text, max_size=500, separators=None):
    """
    Recursive character splitting (inspired by LangChain's
    RecursiveCharacterTextSplitter).

    Tries separators in priority order:
        double newline -> newline -> '. ' -> ' ' -> character level

    Uses the first separator that produces pieces small enough.
    Tiny pieces are merged back together up to max_size.
    """
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(t, seps):
        if len(t) <= max_size:
            return [t] if t.strip() else []
        sep   = seps[0] if seps else ""
        parts = t.split(sep) if sep else list(t)
        result = []
        for part in parts:
            if len(part) <= max_size:
                if part.strip():
                    result.append(part.strip())
            else:
                result.extend(_split(part, seps[1:]))
        return result

    raw_pieces = _split(text, separators)

    merged, buffer = [], ""
    for piece in raw_pieces:
        if len(buffer) + len(piece) < max_size:
            buffer += (" " if buffer else "") + piece
        else:
            if buffer.strip():
                merged.append(buffer.strip())
            buffer = piece
    if buffer.strip():
        merged.append(buffer.strip())

    return [c for c in merged if len(c) > 30]


def chunk_topic_based(text):
    """
    Structure-aware / topic-based chunking.
    Detects structural boundaries via regex:
      - Numbered headings  : '1.2 Introduction', '3. Methods'
      - ALL-CAPS lines     : 'ABSTRACT', 'CONCLUSION'
      - Separator lines    : '---', '==='
    Falls back to paragraph splitting when no headings are found.
    """
    heading_pattern = re.compile(
        r'(?m)^(?:'
        r'\d+(?:\.\d+)*[\s\.\-]+\w'
        r'|[A-ZÀÂÉÈÊÎÏÔÙÛÜŸÆŒ][A-ZÀÂÉÈÊÎÏÔÙÛÜŸÆŒ ]{3,}'
        r'|---+'
        r')'
    )
    positions = [m.start() for m in heading_pattern.finditer(text)]
    if not positions:
        return chunk_paragraphs(text)

    positions = [0] + positions + [len(text)]
    chunks = []
    for i in range(len(positions) - 1):
        piece = text[positions[i]:positions[i + 1]].strip()
        if len(piece) > 50:
            chunks.append(piece)
    return chunks


# =============================================================================
# 2. RUN ALL METHODS
# =============================================================================
print("Running chunking methods ...")
methods = {
    "1. Fixed-size"     : chunk_fixed_size(text),
    "2. Sentences"      : chunk_sentences(text),
    "3. Paragraphs"     : chunk_paragraphs(text),
    "4. Semantic"       : chunk_semantic(text),
    "5. Sliding Window" : chunk_sliding_window(text),
    "6. Recursive"      : chunk_recursive(text),
    "7. Topic/Structure": chunk_topic_based(text),
}
for name, chunks in methods.items():
    print(f"  {name:<22}: {len(chunks):>5} chunks")


# =============================================================================
# 3. EMBEDDINGS  —  TF-IDF + LSA (TruncatedSVD)
# =============================================================================
def build_lsa_embeddings(chunks, n_components=SVD_DIMS, max_n=MAX_CHUNKS):
    """
    Build L2-normalised LSA embeddings for a list of text chunks.

    Pipeline:
        TF-IDF (bigrams, 12k features, sublinear TF scaling)
        -> TruncatedSVD (100 dims = Latent Semantic Analysis)
        -> L2 normalisation

    Capped at max_n chunks for memory efficiency.
    Fully offline — no internet or HuggingFace required.
    """
    sample     = chunks[:max_n]
    vectorizer = TfidfVectorizer(
        max_features=12000,
        sublinear_tf=True,
        ngram_range=(1, 2)
    )
    svd = TruncatedSVD(
        n_components=min(n_components, len(sample) - 1),
        random_state=42
    )
    tfidf = vectorizer.fit_transform(sample)
    lsa   = svd.fit_transform(tfidf)
    norms = np.linalg.norm(lsa, axis=1, keepdims=True) + 1e-9
    return lsa / norms


print("\nBuilding LSA embeddings ...")
all_embeddings = {}
for name, chunks in methods.items():
    all_embeddings[name] = build_lsa_embeddings(chunks)
    print(f"  {name:<22}: shape {all_embeddings[name].shape}")


# =============================================================================
# 4. METRIC FUNCTIONS
# =============================================================================

def metric_nb_chunks(chunks):
    """Total number of chunks produced by the method."""
    return len(chunks)


def metric_avg_length(chunks):
    """Mean character length across all chunks."""
    return float(np.mean([len(c) for c in chunks]))


def metric_std_length(chunks):
    """Standard deviation of chunk character lengths.
    Low std = uniform chunks (fixed-size).
    High std = variable chunks (paragraphs, topic).
    """
    return float(np.std([len(c) for c in chunks]))


def metric_intra_similarity(embeddings):
    """
    Mean pairwise cosine similarity within the chunk set (cohesion).
    Computed over the upper triangle of the cosine matrix.
    Higher = chunks are semantically similar to each other.
    """
    if len(embeddings) < 2:
        return 1.0
    sim_matrix     = cosine_similarity(embeddings)
    n              = len(embeddings)
    upper_triangle = sim_matrix[np.triu_indices(n, k=1)]
    return float(np.mean(upper_triangle))


def metric_inter_similarity(emb_a, emb_b):
    """
    Mean cosine similarity between two different chunk sets.
    Lower = the two methods produce more distinct chunks.
    Used to measure separation between methods.
    """
    if len(emb_a) == 0 or len(emb_b) == 0:
        return 0.0
    return float(np.mean(cosine_similarity(emb_a, emb_b)))


def metric_retrieval(embeddings, k=K):
    """
    Pseudo-retrieval evaluation (no labelled queries needed).

    Protocol:
      1. Sample up to 30 evenly-spaced query chunks.
      2. Relevant set = query chunk + its immediate neighbours (+-1).
         Rationale: adjacent chunks are topically related in any corpus.
      3. Retrieve top-k most similar chunks by cosine similarity
         (the query itself is excluded from results).
      4. Compute Recall@k, Precision@k, F1@k for each query,
         then average over all queries.

    Returns: (recall, precision, f1)
    """
    n = len(embeddings)
    if n < k + 2:
        return 0.0, 0.0, 0.0

    step       = max(1, n // 30)
    query_idxs = list(range(0, n, step))[:30]
    recalls, precisions = [], []

    for qi in query_idxs:
        relevant = {qi}
        if qi > 0:     relevant.add(qi - 1)
        if qi < n - 1: relevant.add(qi + 1)

        sims     = cosine_similarity(embeddings[qi:qi+1], embeddings)[0]
        sims[qi] = -1   # exclude self
        top_k    = set(np.argsort(sims)[::-1][:k])

        hits = len(relevant & top_k)
        recalls.append(hits / len(relevant))
        precisions.append(hits / k)

    r  = float(np.mean(recalls))
    p  = float(np.mean(precisions))
    f1 = 2 * p * r / (p + r + 1e-9)
    return r, p, f1


# =============================================================================
# 5. COMPUTE ALL METRICS
# =============================================================================
print("\nComputing metrics ...")
records = []

for name, chunks in methods.items():
    emb = all_embeddings[name]

    nb      = metric_nb_chunks(chunks)
    avg_len = metric_avg_length(chunks)
    std_len = metric_std_length(chunks)
    intra   = metric_intra_similarity(emb)
    inter   = float(np.mean([
        metric_inter_similarity(emb, all_embeddings[other])
        for other in all_embeddings if other != name
    ]))
    recall, precision, f1 = metric_retrieval(emb)

    records.append({
        "Methode"        : name,
        "Nb_Chunks"      : nb,
        "Avg_Length"     : round(avg_len, 1),
        "Std_Length"     : round(std_len, 1),
        "Sim_Intra"      : round(intra, 4),
        "Sim_Inter"      : round(inter, 4),
        f"Recall_{K}"    : round(recall, 4),
        f"Precision_{K}" : round(precision, 4),
        "F1_score"       : round(f1, 4),
    })
    print(f"  {name:<22}: Recall={recall:.3f}  Precision={precision:.3f}  F1={f1:.3f}")


# =============================================================================
# 6. COMPOSITE SCORE & RANKING
# =============================================================================
df = pd.DataFrame(records)

# Weighted composite score: retrieval quality (80%) + chunk quality (20%)
df["Score_Composite"] = (
    df[f"Recall_{K}"]    * 0.30 +
    df[f"Precision_{K}"] * 0.30 +
    df["F1_score"]       * 0.20 +
    df["Sim_Intra"]      * 0.10 +
    (1 - df["Sim_Inter"]) * 0.10
).round(4)

df = df.sort_values("Score_Composite", ascending=False).reset_index(drop=True)
df.index += 1

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 130)
print("\n" + "=" * 85)
print("  FINAL RANKING")
print("=" * 85)
print(df.to_string())

best = df.iloc[0]
print(f"\n  BEST METHOD   : {best['Methode']}")
print(f"  Composite     : {best['Score_Composite']}")
print(f"  Recall@{K}     : {best[f'Recall_{K}']}")
print(f"  Precision@{K}  : {best[f'Precision_{K}']}")
print(f"  F1-score      : {best['F1_score']}")


# =============================================================================
# 7. VISUALIZATION
# =============================================================================

def clean_label(name):
    name = re.sub(r'^\d+\.\s*', '', name)
    name = name.replace("Sliding Window", "Sliding\nWindow")
    name = name.replace("Topic/Structure", "Topic/\nStructure")
    return name

labels      = [clean_label(m) for m in df["Methode"].tolist()]
nb_vals     = df["Nb_Chunks"].tolist()
avg_vals    = df["Avg_Length"].tolist()
intra_vals  = df["Sim_Intra"].tolist()
inter_vals  = df["Sim_Inter"].tolist()
recall_vals = df[f"Recall_{K}"].tolist()
prec_vals   = df[f"Precision_{K}"].tolist()
f1_vals     = df["F1_score"].tolist()
comp_vals   = df["Score_Composite"].tolist()

x    = np.arange(len(labels))
BEST = 0   # best method is always index 0 after sorting by Score_Composite

C_BLUE   = "#378ADD"
C_GREEN  = "#1D9E75"
C_CORAL  = "#D85A30"
C_AMBER  = "#BA7517"
C_PURPLE = "#7F77DD"
C_GRAY   = "#888780"
C_PINK   = "#D4537E"

BAR_ALPHA   = 0.82
BEST_EDGE   = "#222222"
BEST_LW     = 1.8
GRID_COLOR  = "#e8e6e0"
BG_COLOR    = "#fafafa"
TEXT_COLOR  = "#2c2c2a"
MUTED_COLOR = "#888780"

bar_colors = [C_CORAL if i == BEST else C_GRAY for i in range(len(labels))]


def style_ax(ax, title, ylabel=""):
    ax.set_facecolor(BG_COLOR)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#d0cec8")
    ax.tick_params(colors=MUTED_COLOR, labelsize=8.5)
    ax.set_title(title, fontsize=11, fontweight="bold", color=TEXT_COLOR, pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED_COLOR)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def add_labels(ax, bars, fmt="{:.3f}", offset=0.003):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha="center", va="bottom",
            fontsize=7.5, color=TEXT_COLOR
        )


def highlight_best(ax, bars):
    bars[BEST].set_edgecolor(BEST_EDGE)
    bars[BEST].set_linewidth(BEST_LW)


fig = plt.figure(figsize=(18, 14), facecolor=BG_COLOR)
fig.suptitle(
    "RAG Chunking Methods — Comparative Evaluation",
    fontsize=17, fontweight="bold", color=TEXT_COLOR, y=0.98
)
gs = GridSpec(3, 3, figure=fig, hspace=0.52, wspace=0.38)

# Plot 1 — Composite Score (full-width top row)
ax1 = fig.add_subplot(gs[0, :])
bars = ax1.bar(x, comp_vals, color=bar_colors, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax1, bars)
add_labels(ax1, bars, "{:.4f}")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=9)
ax1.set_ylim(0, max(comp_vals) * 1.25)
style_ax(ax1, "Composite Score  (0.30×Recall + 0.30×Precision + 0.20×F1 + 0.10×Intra + 0.10×(1−Inter))", "Score")
ax1.legend(
    handles=[
        mpatches.Patch(facecolor=C_CORAL, alpha=BAR_ALPHA, edgecolor=BEST_EDGE,
                       lw=BEST_LW, label=f"Best method ({clean_label(best['Methode'])})"),
        mpatches.Patch(facecolor=C_GRAY, alpha=BAR_ALPHA, label="Other methods"),
    ],
    fontsize=8.5, loc="upper right", framealpha=0.9, edgecolor="#cccccc"
)

# Plot 2 — Recall@k
ax2 = fig.add_subplot(gs[1, 0])
bars = ax2.bar(x, recall_vals, color=C_BLUE, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax2, bars)
add_labels(ax2, bars)
ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=7.5)
ax2.set_ylim(0, max(recall_vals) * 1.28)
style_ax(ax2, f"Recall@{K}", "Recall")

# Plot 3 — Precision@k
ax3 = fig.add_subplot(gs[1, 1])
bars = ax3.bar(x, prec_vals, color=C_GREEN, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax3, bars)
add_labels(ax3, bars)
ax3.set_xticks(x); ax3.set_xticklabels(labels, fontsize=7.5)
ax3.set_ylim(0, max(prec_vals) * 1.28)
style_ax(ax3, f"Precision@{K}", "Precision")

# Plot 4 — F1-score
ax4 = fig.add_subplot(gs[1, 2])
bars = ax4.bar(x, f1_vals, color=C_CORAL, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax4, bars)
add_labels(ax4, bars)
ax4.set_xticks(x); ax4.set_xticklabels(labels, fontsize=7.5)
ax4.set_ylim(0, max(f1_vals) * 1.28)
style_ax(ax4, "F1-score", "F1")

# Plot 5 — Number of chunks
ax5 = fig.add_subplot(gs[2, 0])
bars = ax5.bar(x, nb_vals, color=C_AMBER, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax5, bars)
add_labels(ax5, bars, "{:.0f}", offset=10)
ax5.set_xticks(x); ax5.set_xticklabels(labels, fontsize=7.5)
ax5.set_ylim(0, max(nb_vals) * 1.22)
style_ax(ax5, "Number of chunks", "Count")

# Plot 6 — Average chunk length
ax6 = fig.add_subplot(gs[2, 1])
bars = ax6.bar(x, avg_vals, color=C_PURPLE, alpha=BAR_ALPHA, width=0.6, zorder=3)
highlight_best(ax6, bars)
add_labels(ax6, bars, "{:.0f}", offset=8)
ax6.set_xticks(x); ax6.set_xticklabels(labels, fontsize=7.5)
ax6.set_ylim(0, max(avg_vals) * 1.22)
style_ax(ax6, "Average chunk length (chars)", "Chars")

# Plot 7 — Intra vs Inter similarity
ax7 = fig.add_subplot(gs[2, 2])
w = 0.32
bars_intra = ax7.bar(x - w/2, intra_vals, w, color=C_PINK, alpha=BAR_ALPHA, label="Intra-sim", zorder=3)
bars_inter = ax7.bar(x + w/2, inter_vals, w, color=C_GRAY, alpha=BAR_ALPHA, label="Inter-sim", zorder=3)
highlight_best(ax7, bars_intra)
highlight_best(ax7, bars_inter)
ax7.set_xticks(x); ax7.set_xticklabels(labels, fontsize=7.5)
ax7.set_ylim(0, max(max(intra_vals), max(inter_vals)) * 1.35)
style_ax(ax7, "Intra vs Inter similarity", "Cosine similarity")
ax7.legend(fontsize=8, framealpha=0.9, edgecolor="#cccccc")

plt.tight_layout()
plt.savefig("chunking_comparison.png", dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
print("\nChart saved -> chunking_comparison.png")
plt.show()
