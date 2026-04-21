"""
╔══════════════════════════════════════════════════════════════════╗
║          VECTORIAL RAG  —  Bouton I  (Script complet)           ║
║                                                                  ║
║  MODULE A · CHUNKING                                             ║
║    · 7 méthodes de découpage                                     ║
║    · Sélection automatique de la meilleure méthode               ║
║    · Visualisation hiérarchique : Document → Chunks → Sub-Chunks ║
║                                                                  ║
║  MODULE B · EMBEDDINGS FAISS                                     ║
║    · TF-IDF + LSA (offline, rapide)                              ║
║    · Projection PCA 2D — nuage de points colorés par cluster     ║
║    · Filtre de proximité : top-k chunks proches d'une requête    ║
║                                                                  ║
║  MODULE C · RETRIEVAL VECTORIEL RAG                              ║
║    · 5 méthodes : Top-k · Cosine · BM25 · Hybrid · MMR          ║
║    · Sélection automatique de la meilleure méthode               ║
║    · Résumé Récupéré extractif                                   ║
║                                                                  ║
║  INSTALLATION                                                    ║
║    pip install scikit-learn numpy pandas matplotlib scipy        ║
║                                                                  ║
║  USAGE                                                           ║
║    python vectorial_rag.py                          (defaults)   ║
║    python vectorial_rag.py --data mon_corpus.txt                 ║
║    python vectorial_rag.py --query "ma question"                 ║
║    python vectorial_rag.py --out dossier_resultats               ║
╚══════════════════════════════════════════════════════════════════╝
"""

# ── stdlib ─────────────────────────────────────────────────────────────────────
import re, math, argparse, warnings, time
from pathlib import Path
from collections import Counter

# ── third-party ────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless; change to "TkAgg" inside Spyder
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DATA_PATH  = "data_cleaned.txt"
OUTPUT_DIR = "vectorial_rag_results"
QUERY      = "changement climatique Pacifique tropical projections futures"

# Chunking
FIXED_CHARS      = 500    # chars — fixed-size
WINDOW_CHARS     = 600    # chars — sliding window
OVERLAP_CHARS    = 100    # chars — sliding window overlap
SEM_THRESHOLD    = 0.25   # cosine seuil — semantic chunking
RECURSIVE_MAX    = 500    # chars — recursive splitting
SUBCHUNK_DIVIDER = 3      # chaque chunk est divisé en N sub-chunks

# Embeddings
TFIDF_FEATURES   = 12_000
LSA_DIMS         = 100    # TruncatedSVD dimensions
N_CLUSTERS       = 8      # K-Means clusters for PCA plot
TOP_K_PROXIMITY  = 10     # top-k chunks highlighted near query

# Retrieval
TOP_K_RETRIEVAL  = 5
MMR_LAMBDA       = 0.6    # 1=pure relevance, 0=pure diversity
BM25_K1          = 1.5
BM25_B           = 0.75
HYBRID_ALPHA     = 0.5    # weight for dense vs BM25

# Metrics
EVAL_K           = 5      # k for Recall/Precision/MAP/MRR/NDCG

# Palette
PALETTE = ["#4E79A7","#F28E2B","#E15759","#76B7B2",
           "#59A14F","#EDC948","#B07AA1","#FF9DA7"]
BG, GRID_C, TXT, MUT = "#F7F7F5", "#E0DDD8", "#2C2C2A", "#7A7870"


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _tokens(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    return (arr - lo) / (hi - lo + 1e-12)


def _ax_style(ax, title: str, ylabel: str = ""):
    ax.set_facecolor(BG)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CBCAC4")
    ax.tick_params(colors=MUT, labelsize=8)
    ax.set_title(title, fontsize=10, fontweight="bold", color=TXT, pad=7)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5, color=MUT)
    ax.yaxis.grid(True, color=GRID_C, lw=0.6, zorder=0)
    ax.set_axisbelow(True)


def _bar_labels(ax, bars, fmt="{:.3f}", offset=0.01):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + offset,
                fmt.format(h), ha="center", va="bottom",
                fontsize=7.5, color=TXT)


def _save(fig, path: Path, name: str):
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"    ✓ {name}")


def _banner(title: str):
    print(f"\n{'═'*66}")
    print(f"  {title}")
    print(f"{'═'*66}")


# ══════════════════════════════════════════════════════════════════════════════
# MODULE A — 7 MÉTHODES DE CHUNKING
# ══════════════════════════════════════════════════════════════════════════════

def _split_sentences(text: str) -> list[str]:
    """Découpe en phrases sur ponctuation forte suivie d'une majuscule."""
    return [s.strip()
            for s in re.split(r'(?<=[.!?])\s+(?=[A-ZÁÀÂÉÈÊÎÏÔÙÛÜŸ\"\(])', text)
            if len(s.strip()) > 20]


def chunk_fixed_size(text: str) -> list[str]:
    """Blocs de taille fixe (FIXED_CHARS caractères, sans chevauchement)."""
    return [text[i:i + FIXED_CHARS].strip()
            for i in range(0, len(text), FIXED_CHARS)
            if len(text[i:i + FIXED_CHARS].strip()) > 30]


def chunk_sentences(text: str) -> list[str]:
    """
    Regroupe les phrases consécutives jusqu'à 600 caractères par chunk.
    Préserve les frontières de phrases — bon pour le texte narratif.
    """
    sentences = _split_sentences(text)
    chunks, buf = [], ""
    for s in sentences:
        if len(buf) + len(s) < 600:
            buf = f"{buf} {s}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c) > 30]


def chunk_paragraphs(text: str) -> list[str]:
    """
    Sépare sur double saut de ligne.
    Structure naturelle du document — idéal pour les textes académiques.
    """
    return [p.strip()
            for p in re.split(r'\n\s*\n', text)
            if len(p.strip()) > 50]


def chunk_semantic(text: str) -> list[str]:
    """
    Similarité sémantique TF-IDF : agrège les phrases tant que la
    similarité cosinus avec le centroïde du chunk courant ≥ SEM_THRESHOLD.
    Produit des chunks thématiquement cohérents.
    """
    sentences = _split_sentences(text)
    if len(sentences) < 3:
        return chunk_paragraphs(text)

    vec  = TfidfVectorizer(max_features=6000, sublinear_tf=True)
    mat  = vec.fit_transform(sentences).toarray()
    chunks, cur_s, cur_i = [], [sentences[0]], [0]

    for i in range(1, len(sentences)):
        centroid = mat[cur_i].mean(axis=0, keepdims=True)
        sim = cosine_similarity(centroid, mat[i:i+1])[0, 0]
        if sim >= SEM_THRESHOLD:
            cur_s.append(sentences[i]); cur_i.append(i)
        else:
            chunks.append(" ".join(cur_s))
            cur_s, cur_i = [sentences[i]], [i]
    if cur_s:
        chunks.append(" ".join(cur_s))
    return [c for c in chunks if len(c) > 30]


def chunk_sliding_window(text: str) -> list[str]:
    """
    Fenêtre glissante avec chevauchement (OVERLAP_CHARS).
    Garantit qu'aucun contexte n'est perdu aux frontières de chunks.
    """
    step = WINDOW_CHARS - OVERLAP_CHARS
    return [text[i:i + WINDOW_CHARS].strip()
            for i in range(0, len(text), step)
            if len(text[i:i + WINDOW_CHARS].strip()) > 50]


def chunk_recursive(text: str) -> list[str]:
    """
    Découpage récursif (inspiré LangChain RecursiveCharacterTextSplitter).
    Essaie les séparateurs dans l'ordre : \\n\\n → \\n → '. ' → ' '.
    Fusionne ensuite les petits morceaux jusqu'à RECURSIVE_MAX caractères.
    """
    SEPS = ["\n\n", "\n", ". ", " "]

    def _split(t: str, seps: list) -> list[str]:
        if len(t) <= RECURSIVE_MAX or not seps:
            return [t.strip()] if t.strip() else []
        parts = t.split(seps[0])
        out = []
        for p in parts:
            if len(p) <= RECURSIVE_MAX:
                if p.strip(): out.append(p.strip())
            else:
                out.extend(_split(p, seps[1:]))
        return out

    pieces = _split(text, SEPS)
    merged, buf = [], ""
    for p in pieces:
        if len(buf) + len(p) < RECURSIVE_MAX:
            buf = f"{buf} {p}".strip()
        else:
            if buf: merged.append(buf)
            buf = p
    if buf: merged.append(buf)
    return [c for c in merged if len(c) > 30]


def chunk_topic_structure(text: str) -> list[str]:
    """
    Découpage structurel : détecte les titres numérotés, lignes en
    MAJUSCULES et séparateurs horizontaux comme frontières de sections.
    Repli sur paragraphes si aucun titre trouvé.
    """
    pat = re.compile(
        r'(?m)^(?:\d+(?:\.\d+)*[\s.\-]+\w'
        r'|[A-ZÀÂÉÈÊÎÏÔÙÛÜŸÆŒ][A-ZÀÂÉÈÊÎÏÔÙÛÜŸÆŒ ]{3,}'
        r'|---+)'
    )
    positions = [m.start() for m in pat.finditer(text)]
    if not positions:
        return chunk_paragraphs(text)
    positions = [0] + positions + [len(text)]
    return [text[positions[i]:positions[i+1]].strip()
            for i in range(len(positions) - 1)
            if len(text[positions[i]:positions[i+1]].strip()) > 50]


CHUNKING_METHODS: dict[str, callable] = {
    "1.Fixed-size"      : chunk_fixed_size,
    "2.Sentences"       : chunk_sentences,
    "3.Paragraphs"      : chunk_paragraphs,
    "4.Semantic"        : chunk_semantic,
    "5.Sliding-Window"  : chunk_sliding_window,
    "6.Recursive"       : chunk_recursive,
    "7.Topic-Structure" : chunk_topic_structure,
}


# ── Métriques d'évaluation des chunks ────────────────────────────────────────

def _eval_chunks(chunks: list[str]) -> dict:
    """
    Évalue la qualité d'une méthode de chunking avec 5 métriques légères :
      • n_chunks      : nombre de chunks
      • avg_len       : longueur moyenne en caractères
      • std_len       : écart-type des longueurs (uniformité)
      • coverage      : proportion du texte original couverte
      • vocab_density : richesse lexicale (tokens uniques / total tokens)
    """
    if not chunks:
        return dict(n_chunks=0, avg_len=0, std_len=0,
                    coverage=0, vocab_density=0, score=0)
    lens    = np.array([len(c) for c in chunks])
    all_tok = _tokens(" ".join(chunks))
    uniq    = len(set(all_tok))
    density = uniq / max(len(all_tok), 1)

    # Score composite : récompense couverture + densité, pénalise variance
    std_norm = np.std(lens) / (np.mean(lens) + 1e-9)
    score    = 0.5 * density + 0.3 * (1 - min(std_norm, 1)) + 0.2 * min(1, len(chunks) / 200)

    return dict(
        n_chunks      = len(chunks),
        avg_len       = round(float(np.mean(lens)), 1),
        std_len       = round(float(np.std(lens)),  1),
        vocab_density = round(density, 4),
        score         = round(score, 4),
    )


def run_chunking(text: str, out: Path) -> tuple[str, list[str], dict]:
    """
    Exécute les 7 méthodes, évalue chacune, sélectionne la meilleure.
    Retourne (best_name, best_chunks, all_metrics_df).
    """
    _banner("MODULE A — CHUNKING (7 méthodes)")

    results = {}
    print(f"\n  {'Méthode':<22} {'#Chunks':>8} {'AvgLen':>8} "
          f"{'StdLen':>8} {'VocabDens':>10} {'Score':>8}")
    print(f"  {'-'*64}")

    for name, fn in CHUNKING_METHODS.items():
        chunks = fn(text)
        m = _eval_chunks(chunks)
        results[name] = {"chunks": chunks, "metrics": m}
        print(f"  {name:<22} {m['n_chunks']:>8} {m['avg_len']:>8.1f} "
              f"{m['std_len']:>8.1f} {m['vocab_density']:>10.4f} {m['score']:>8.4f}")

    best_name = max(results, key=lambda k: results[k]["metrics"]["score"])
    best_chunks = results[best_name]["chunks"]
    print(f"\n  ★  Meilleure méthode : {best_name}  "
          f"(score={results[best_name]['metrics']['score']:.4f}  "
          f"· {len(best_chunks)} chunks)")

    # ── Figure A1 : Scores comparatifs ────────────────────────────────────────
    names   = list(results.keys())
    scores  = [results[n]["metrics"]["score"]   for n in names]
    avglens = [results[n]["metrics"]["avg_len"]  for n in names]
    stdlens = [results[n]["metrics"]["std_len"]  for n in names]
    nchunks = [results[n]["metrics"]["n_chunks"] for n in names]
    labels  = [re.sub(r'^\d+\.', '', n) for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG)
    fig.suptitle("MODULE A — Comparaison des 7 Méthodes de Chunking",
                 fontsize=13, fontweight="bold", color=TXT, y=1.01)

    best_idx = names.index(best_name)
    colors   = [PALETTE[2] if i == best_idx else "#AAAAAA" for i in range(len(names))]

    for ax, vals, title, ylabel, fmt in [
        (axes[0], scores,  "Score Composite ↑",     "Score",    "{:.3f}"),
        (axes[1], avglens, "Longueur Moyenne (chars)", "Chars", "{:.0f}"),
        (axes[2], nchunks, "Nombre de Chunks",        "Count",  "{:.0f}"),
    ]:
        bars = ax.bar(range(len(names)), vals, color=colors, alpha=0.85,
                      width=0.6, zorder=3)
        bars[best_idx].set_edgecolor(TXT); bars[best_idx].set_linewidth(2)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(labels, fontsize=7.5, rotation=25, ha="right", color=TXT)
        ax.set_ylim(0, max(vals) * 1.28)
        _bar_labels(ax, bars, fmt, offset=max(vals)*0.015)
        _ax_style(ax, title, ylabel)

    axes[0].legend(handles=[
        mpatches.Patch(fc=PALETTE[2], label=f"★ {best_name}"),
        mpatches.Patch(fc="#AAAAAA",  label="Autres méthodes"),
    ], fontsize=8, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    _save(fig, out / "A1_chunking_comparison.png", "A1_chunking_comparison.png")

    # ── Figure A2 : Arbre hiérarchique Document → Chunks → Sub-Chunks ─────────
    _show_hierarchy(text, best_name, best_chunks, out)

    # ── Export CSV ─────────────────────────────────────────────────────────────
    rows = [{"Méthode": n, **v["metrics"]} for n, v in results.items()]
    pd.DataFrame(rows).to_csv(out / "A_chunking_metrics.csv",
                              index=False, encoding="utf-8")

    return best_name, best_chunks, results


def _show_hierarchy(text: str, method_name: str,
                    chunks: list[str], out: Path):
    """
    Construit les sub-chunks et produit la figure hiérarchique.
    Sub-chunk = chaque chunk divisé en SUBCHUNK_DIVIDER parties égales.
    """
    def make_subs(chunk: str) -> list[str]:
        size = max(60, len(chunk) // SUBCHUNK_DIVIDER)
        return [chunk[i:i + size].strip()
                for i in range(0, len(chunk), size)
                if chunk[i:i + size].strip()]

    sub_chunks = [make_subs(c) for c in chunks]

    # ── Console preview (3 premiers chunks) ───────────────────────────────────
    print(f"\n  Hiérarchie Document → Chunks → Sub-Chunks "
          f"({method_name})  [3 premiers]\n")
    print(f"  📄 Document ({len(text):,} chars)")
    for ci in range(min(3, len(chunks))):
        c = chunks[ci]
        print(f"  ├── Chunk {ci+1:02d} ({len(c)} chars)  "
              f"\"{c[:70].replace(chr(10),' ')}…\"")
        for si, sub in enumerate(sub_chunks[ci]):
            sym = "└──" if si == len(sub_chunks[ci]) - 1 else "├──"
            print(f"  │     {sym} Sub {ci+1}.{si+1} ({len(sub)} ch)  "
                  f"\"{sub[:50].replace(chr(10),' ')}…\"")
    if len(chunks) > 3:
        print(f"  │  … ({len(chunks)-3} chunks supplémentaires)")

    # ── Figure A2 ──────────────────────────────────────────────────────────────
    SHOW = min(7, len(chunks))
    fig, ax = plt.subplots(figsize=(14, 6), facecolor=BG)
    ax.axis("off")
    ax.set_title(
        f"Visualisation Hiérarchique — {method_name}\n"
        f"Document → {len(chunks)} Chunks → Sub-Chunks",
        fontsize=11, fontweight="bold", color=TXT, pad=12
    )

    Y_DOC, Y_CHUNK, Y_SUB = 0.88, 0.58, 0.22

    def _node(x, y, txt, fc, ec, fs=8.5):
        ax.text(x, y, txt, transform=ax.transAxes,
                ha="center", va="center", fontsize=fs, color="white",
                bbox=dict(boxstyle="round,pad=0.4", fc=fc, ec=ec, lw=1.3))

    def _arrow(xy, xytext, color):
        ax.annotate("", xy=xy, xytext=xytext,
                    xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0,
                                    connectionstyle="arc3,rad=0"))

    _node(0.5, Y_DOC, f"📄 Document Complet\n{len(text):,} chars",
          "#2C6FAC", "#1A4F7A", fs=9)

    xs = np.linspace(0.06, 0.94, SHOW)
    for ci, (cx, chunk) in enumerate(zip(xs, chunks[:SHOW])):
        _arrow((cx, Y_CHUNK + 0.07), (0.5, Y_DOC - 0.05), "#4E79A7")
        _node(cx, Y_CHUNK, f"Chunk {ci+1}\n{len(chunk)} ch",
              "#59A14F", "#3A7035", fs=7)

        subs = sub_chunks[ci][:3]
        sw   = 0.03 * (len(subs) - 1)
        sxs  = np.linspace(cx - sw, cx + sw, len(subs))
        for si, (sx, sub) in enumerate(zip(sxs, subs)):
            _arrow((sx, Y_SUB + 0.06), (cx, Y_CHUNK - 0.05), "#F28E2B")
            _node(sx, Y_SUB, f"S{ci+1}.{si+1}\n{len(sub)}c",
                  "#E15759", "#A03535", fs=6.5)

    ax.legend(handles=[
        mpatches.Patch(fc="#2C6FAC", label="Document"),
        mpatches.Patch(fc="#59A14F", label="Chunks"),
        mpatches.Patch(fc="#E15759", label="Sub-Chunks"),
    ], fontsize=8.5, loc="lower right", framealpha=0.9)
    plt.tight_layout()
    _save(fig, out / "A2_hierarchy_tree.png", "A2_hierarchy_tree.png")


# ══════════════════════════════════════════════════════════════════════════════
# MODULE B — EMBEDDINGS FAISS  (TF-IDF + LSA + PCA 2D)
# ══════════════════════════════════════════════════════════════════════════════

def build_embeddings(chunks: list[str]) -> tuple:
    """
    Construit les embeddings LSA (TF-IDF + TruncatedSVD) et les
    coordonnées PCA 2D.  Retourne (embeddings, pca_coords, vectorizer, svd, pca).
    Tout est fait offline — aucune connexion requise.
    """
    vec  = TfidfVectorizer(max_features=TFIDF_FEATURES, sublinear_tf=True,
                           ngram_range=(1, 2))
    tfidf = vec.fit_transform(chunks)

    n_comp = min(LSA_DIMS, len(chunks) - 1)
    svd    = TruncatedSVD(n_components=n_comp, random_state=42)
    lsa    = normalize(svd.fit_transform(tfidf))

    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(lsa)

    return lsa, coords, vec, svd, pca


def run_embeddings(chunks: list[str], query: str,
                   method_name: str, out: Path) -> tuple:
    """
    MODULE B complet :
      1. Construit les embeddings
      2. K-Means clustering pour colorier le nuage
      3. Calcule le top-k chunks proches de la requête (filtre de proximité)
      4. Produit la figure PCA 2D (2 sous-graphes)
    Retourne (lsa, coords, vec, svd, pca, top_k_idx).
    """
    _banner("MODULE B — EMBEDDINGS FAISS (PCA 2D)")

    lsa, coords, vec, svd, pca = build_embeddings(chunks)
    var = pca.explained_variance_ratio_
    print(f"\n  Embeddings : {lsa.shape[0]} chunks × {lsa.shape[1]} dims (LSA)")
    print(f"  PCA        : PC1={var[0]:.1%}  PC2={var[1]:.1%}  "
          f"(total={sum(var):.1%} variance expliquée)")

    # K-Means
    n_cl  = min(N_CLUSTERS, len(chunks) // 5, len(chunks) - 1)
    n_cl  = max(2, n_cl)
    km    = KMeans(n_clusters=n_cl, random_state=42, n_init=10)
    labels = km.fit_predict(lsa)
    print(f"  K-Means    : {n_cl} clusters sémantiques")

    # Filtre de proximité — embedding de la requête
    q_lsa = normalize(svd.transform(vec.transform([query])))
    q_xy  = pca.transform(q_lsa)[0]
    sims  = cosine_similarity(q_lsa, lsa)[0]
    top_k = np.argsort(sims)[::-1][:TOP_K_PROXIMITY]
    print(f"  Requête    : \"{query[:60]}…\"")
    print(f"  Top-{TOP_K_PROXIMITY} chunks les plus proches identifiés")

    # ── Figure B1 : PCA 2D (gauche=clusters, droite=filtre) ───────────────────
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(16, 7), facecolor=BG)
    fig.suptitle(
        f"MODULE B — Projection PCA 2D des Embeddings\n"
        f"Méthode de chunking : {method_name}  "
        f"({len(chunks)} chunks · PC1={var[0]:.1%} · PC2={var[1]:.1%})",
        fontsize=11, fontweight="bold", color=TXT
    )

    cluster_colors = [PALETTE[l % len(PALETTE)] for l in labels]

    def _setup_pca_ax(ax):
        ax.set_facecolor(BG)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#CBCAC4")
        ax.tick_params(colors=MUT, labelsize=8)
        ax.set_xlabel(f"PC1 ({var[0]:.1%})", fontsize=9, color=MUT)
        ax.set_ylabel(f"PC2 ({var[1]:.1%})", fontsize=9, color=MUT)
        ax.grid(True, color=GRID_C, lw=0.5, zorder=0)
        ax.set_axisbelow(True)

    # Sous-graphe gauche — clusters sémantiques
    _setup_pca_ax(ax_l)
    ax_l.scatter(coords[:, 0], coords[:, 1],
                 c=cluster_colors, alpha=0.6, s=16, edgecolors="none", zorder=3)
    for cl in range(n_cl):                          # centroïdes
        mask = labels == cl
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax_l.scatter(cx, cy, s=100, c=PALETTE[cl % len(PALETTE)],
                     edgecolors="white", lw=1.5, marker="D", zorder=5)
        ax_l.text(cx, cy + ((coords[:, 1].max() - coords[:, 1].min()) * 0.02),
                  f"C{cl+1}", fontsize=7, ha="center", color=TXT, fontweight="bold")
    ax_l.set_title(f"Clusters sémantiques ({n_cl} groupes)",
                   fontsize=10, fontweight="bold", color=TXT)
    ax_l.legend(handles=[mpatches.Patch(fc=PALETTE[i % len(PALETTE)],
                label=f"Cluster {i+1}") for i in range(n_cl)],
                fontsize=7, loc="upper right", framealpha=0.85, ncol=2)

    # Sous-graphe droite — filtre de proximité
    _setup_pca_ax(ax_r)
    ax_r.scatter(coords[:, 0], coords[:, 1],
                 c="#CCCCCC", alpha=0.3, s=10, edgecolors="none", zorder=2)
    ax_r.scatter(coords[top_k, 0], coords[top_k, 1],
                 c=PALETTE[2], alpha=0.9, s=55, edgecolors="white", lw=1.2,
                 zorder=4, label=f"Top-{TOP_K_PROXIMITY} chunks proches")
    for rank, idx in enumerate(top_k):
        ax_r.text(coords[idx, 0] + (coords[:, 0].max() - coords[:, 0].min()) * 0.01,
                  coords[idx, 1],
                  f"#{rank+1}", fontsize=7, color="#A03535", fontweight="bold")
    ax_r.scatter([q_xy[0]], [q_xy[1]], c="#EDC948", s=200,
                 edgecolors=TXT, lw=1.8, marker="*", zorder=6, label="Requête")
    # Cercle de proximité autour de la requête
    radius = np.sort(np.sqrt((coords[:, 0]-q_xy[0])**2 +
                             (coords[:, 1]-q_xy[1])**2))[TOP_K_PROXIMITY]
    circle = plt.Circle((q_xy[0], q_xy[1]), radius,
                         fill=False, ls="--", color="#EDC948", lw=1.2, alpha=0.7)
    ax_r.add_patch(circle)
    ax_r.set_title(f"Filtre de Proximité — Top-{TOP_K_PROXIMITY} chunks\n"
                   f"Requête : \"{query[:45]}…\"",
                   fontsize=9.5, fontweight="bold", color=TXT)
    ax_r.legend(fontsize=8, loc="upper right", framealpha=0.9)

    plt.tight_layout()
    _save(fig, out / "B1_pca2d_embeddings.png", "B1_pca2d_embeddings.png")

    return lsa, coords, vec, svd, pca, top_k, sims


# ══════════════════════════════════════════════════════════════════════════════
# MODULE C — 5 MÉTHODES DE RETRIEVAL VECTORIEL RAG
# ══════════════════════════════════════════════════════════════════════════════

# Chaque méthode retourne : list of (chunk_index, score, chunk_text)

def _ret_topk_semantic(query: str, chunks: list[str],
                       lsa: np.ndarray, vec, svd) -> list:
    """
    Top-k Semantic Search — cosine dans l'espace LSA dense.
    Le plus fiable pour la similarité sémantique profonde.
    """
    q = normalize(svd.transform(vec.transform([query])))
    s = cosine_similarity(q, lsa)[0]
    idx = np.argsort(s)[::-1][:TOP_K_RETRIEVAL]
    return [(i, float(s[i]), chunks[i]) for i in idx]


def _ret_cosine_tfidf(query: str, chunks: list[str], vec) -> list:
    """
    Cosine Similarity sur TF-IDF brut (sans réduction SVD).
    Précis sur les termes exacts mais sensible au vocabulaire.
    """
    q_vec   = vec.transform([query])
    tfidf_m = vec.transform(chunks)
    s       = cosine_similarity(q_vec, tfidf_m)[0]
    idx     = np.argsort(s)[::-1][:TOP_K_RETRIEVAL]
    return [(i, float(s[i]), chunks[i]) for i in idx]


def _bm25_score_all(query: str, chunks: list[str]) -> np.ndarray:
    """BM25 pur Python — pas de lib externe."""
    tok_docs = [_tokens(c) for c in chunks]
    tok_q    = _tokens(query)
    N, avg   = len(chunks), np.mean([len(d) for d in tok_docs])
    scores   = np.zeros(N)
    for term in tok_q:
        df = sum(1 for d in tok_docs if term in d)
        if not df: continue
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        for i, doc in enumerate(tok_docs):
            tf  = doc.count(term)
            dl  = len(doc)
            num = tf * (BM25_K1 + 1)
            den = tf + BM25_K1 * (1 - BM25_B + BM25_B * dl / avg)
            scores[i] += idf * num / den
    return scores


def _ret_bm25(query: str, chunks: list[str]) -> list:
    """
    BM25 (Okapi BM25) — scoring probabiliste.
    Excellente précision sur les termes exacts, robuste aux documents longs.
    """
    s   = _bm25_score_all(query, chunks)
    s_n = _norm01(s)
    idx = np.argsort(s_n)[::-1][:TOP_K_RETRIEVAL]
    return [(i, float(s_n[i]), chunks[i]) for i in idx]


def _ret_hybrid(query: str, chunks: list[str],
                lsa: np.ndarray, vec, svd) -> list:
    """
    Hybrid BM25 + Dense (HYBRID_ALPHA × dense + (1-HYBRID_ALPHA) × BM25).
    Combine matching exact et compréhension sémantique.
    """
    q    = normalize(svd.transform(vec.transform([query])))
    den  = cosine_similarity(q, lsa)[0]
    bm   = _bm25_score_all(query, chunks)
    s    = HYBRID_ALPHA * _norm01(den) + (1 - HYBRID_ALPHA) * _norm01(bm)
    idx  = np.argsort(s)[::-1][:TOP_K_RETRIEVAL]
    return [(i, float(s[i]), chunks[i]) for i in idx]


def _ret_mmr(query: str, chunks: list[str],
             lsa: np.ndarray, vec, svd) -> list:
    """
    MMR — Maximal Marginal Relevance (Carbonell & Goldstein 1998).
    Évite la redondance : chaque nouveau chunk maximise
    λ·sim(query) − (1-λ)·max_sim(déjà sélectionnés).
    """
    q    = normalize(svd.transform(vec.transform([query])))
    rel  = cosine_similarity(q, lsa)[0]
    sel, cands = [], list(range(len(chunks)))

    while len(sel) < TOP_K_RETRIEVAL and cands:
        if not sel:
            best = max(cands, key=lambda i: rel[i])
        else:
            sel_emb = lsa[sel]
            best = max(
                cands,
                key=lambda i: (MMR_LAMBDA * rel[i]
                               - (1 - MMR_LAMBDA) *
                               cosine_similarity(lsa[i:i+1], sel_emb)[0].max())
            )
        sel.append(best); cands.remove(best)
    return [(i, float(rel[i]), chunks[i]) for i in sel]


RETRIEVAL_METHODS = {
    "1.Top-k Semantic" : _ret_topk_semantic,
    "2.Cosine TF-IDF"  : _ret_cosine_tfidf,
    "3.BM25"           : _ret_bm25,
    "4.Hybrid BM25+Emb": _ret_hybrid,
    "5.MMR"            : _ret_mmr,
}


def _eval_retrieval(results_dict: dict, lsa: np.ndarray) -> pd.DataFrame:
    """
    Évalue les 5 méthodes sur 3 dimensions :
      • avg_score  : pertinence moyenne (score normalisé)
      • diversity  : 1 − inter-sim (diversité des résultats)
      • harmonic   : moyenne harmonique des deux → score global
    """
    rows = []
    for name, res in results_dict.items():
        idx    = [r[0] for r in res]
        scores = np.array([r[1] for r in res])
        if len(idx) > 1:
            sub = lsa[idx]
            sim = cosine_similarity(sub)
            n   = len(sub)
            div = 1 - float(sim[np.triu_indices(n, k=1)].mean())
        else:
            div = 0.0
        avg_s    = float(scores.mean())
        harmonic = 2 * div * avg_s / (div + avg_s + 1e-9)
        rows.append(dict(method=name, avg_score=round(avg_s, 4),
                         diversity=round(div, 4), harmonic=round(harmonic, 4)))
    return pd.DataFrame(rows).sort_values("harmonic", ascending=False)


def run_retrieval(query: str, chunks: list[str],
                  lsa: np.ndarray, vec, svd, out: Path) -> str:
    """
    MODULE C complet :
      1. Exécute les 5 méthodes de retrieval sur la requête
      2. Évalue et sélectionne la meilleure
      3. Génère le Résumé Récupéré extractif
      4. Produit 2 figures de comparaison
    Retourne le nom de la meilleure méthode.
    """
    _banner("MODULE C — RETRIEVAL VECTORIEL RAG (5 méthodes)")

    # ── Exécution ──────────────────────────────────────────────────────────────
    results: dict[str, list] = {}
    for name, fn in RETRIEVAL_METHODS.items():
        if name in ("1.Top-k Semantic", "4.Hybrid BM25+Emb", "5.MMR"):
            results[name] = fn(query, chunks, lsa, vec, svd)
        elif name == "2.Cosine TF-IDF":
            results[name] = fn(query, chunks, vec)
        else:
            results[name] = fn(query, chunks)

    # ── Affichage résultats ────────────────────────────────────────────────────
    print(f"\n  Requête : \"{query}\"\n")
    all_rows = []
    for method, res in results.items():
        print(f"  ── {method} ──")
        for rank, (idx, score, chunk) in enumerate(res):
            preview = chunk[:95].replace('\n', ' ')
            print(f"    #{rank+1}  [score={score:.4f}]  \"{preview}…\"")
            all_rows.append({
                "Méthode":rank+1, "Method": method, "Rank": rank+1,
                "Chunk_Index": idx, "Score": round(score, 4),
                "Preview": chunk[:120].replace('\n', ' ')
            })
        print()

    # ── Évaluation comparative ─────────────────────────────────────────────────
    eval_df = _eval_retrieval(results, lsa)
    best_ret = eval_df.iloc[0]["method"]

    print("  Évaluation comparative :")
    print(f"  {'Méthode':<22} {'Pertinence':>11} {'Diversité':>11} {'Harmonic':>10}")
    print(f"  {'-'*56}")
    for _, row in eval_df.iterrows():
        marker = "  ★" if row["method"] == best_ret else ""
        print(f"  {row['method']:<22} {row['avg_score']:>11.4f} "
              f"{row['diversity']:>11.4f} {row['harmonic']:>10.4f}{marker}")

    print(f"\n  ★  Meilleure méthode de retrieval : {best_ret}")

    # ── Résumé Récupéré extractif ──────────────────────────────────────────────
    resume = _make_resume(query, results[best_ret], vec)
    print(f"\n  ┌─ RÉSUMÉ RÉCUPÉRÉ ({'méthode: ' + best_ret}) {'─'*30}")
    words, line = resume.split(), "  │  "
    for w in words:
        if len(line) + len(w) + 1 > 72:
            print(line); line = "  │  " + w
        else:
            line += (" " if line.strip() else "") + w
    if line.strip(): print(line)
    print(f"  └{'─'*65}")

    # ── Sauvegarde ─────────────────────────────────────────────────────────────
    pd.DataFrame(all_rows).to_csv(out / "C_retrieval_results.csv",
                                  index=False, encoding="utf-8")
    (out / "C_resume_recupere.txt").write_text(
        f"Requête : {query}\nMéthode : {best_ret}\n\n"
        f"=== RÉSUMÉ RÉCUPÉRÉ ===\n{resume}\n\n"
        f"=== CHUNKS SOURCES ===\n" +
        "\n\n".join(f"[#{r+1} · score={s:.4f}]\n{c}"
                    for r, (_, s, c) in enumerate(results[best_ret])),
        encoding="utf-8"
    )

    # ── Figure C1 : Documents pertinents + scores ──────────────────────────────
    _plot_retrieval_docs(results, best_ret, query, out)

    # ── Figure C2 : Comparaison des 5 méthodes ────────────────────────────────
    _plot_retrieval_comparison(eval_df, best_ret, out)

    return best_ret


def _make_resume(query: str, top_results: list, vec) -> str:
    """
    Résumé extractif : sélectionne les phrases des chunks récupérés
    qui sont les plus similaires (TF-IDF) à la requête.
    """
    all_chunks = [c for _, _, c in top_results]
    sents = [s.strip()
             for c in all_chunks
             for s in re.split(r'(?<=[.!?])\s+', c)
             if len(s.strip()) > 40]
    if not sents:
        return " ".join(all_chunks)[:800]

    try:
        mat  = vec.transform(sents + [query])
        sims = cosine_similarity(mat[-1:], mat[:-1])[0]
        top  = sorted(np.argsort(sims)[::-1][:6])   # 6 phrases, ordre original
        return " ".join(sents[i] for i in top)
    except Exception:
        return " ".join(sents[:5])


def _plot_retrieval_docs(results: dict, best_ret: str,
                         query: str, out: Path):
    """
    Figure C1 : pour chaque méthode, barres horizontales des scores
    des top-k documents retournés, avec preview du texte.
    """
    n_methods = len(results)
    fig, axes = plt.subplots(1, n_methods, figsize=(18, 5), facecolor=BG)
    fig.suptitle(
        f"MODULE C — Documents Pertinents par Méthode de Retrieval\n"
        f"Requête : \"{query[:70]}\"",
        fontsize=10, fontweight="bold", color=TXT
    )

    for ax, (method, res) in zip(axes, results.items()):
        is_best = method == best_ret
        color   = PALETTE[2] if is_best else PALETTE[0]
        scores  = [r[1] for r in res]
        labels  = [f"#{r+1}" for r in range(len(res))]

        bars = ax.barh(labels[::-1], scores[::-1],
                       color=color, alpha=0.85, zorder=3)
        ax.set_xlim(0, 1.15)
        for bar, (_, score, chunk) in zip(bars[::-1], res):
            preview = chunk[:35].replace('\n', ' ')
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{score:.3f}  \"{preview}…\"",
                    va="center", fontsize=6, color=TXT)
        border = "★ " if is_best else ""
        title  = f"{border}{method}"
        ax.set_title(title, fontsize=8.5, fontweight="bold" if is_best else "normal",
                     color=PALETTE[2] if is_best else TXT)
        ax.set_facecolor(BG)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#CBCAC4")
        ax.tick_params(colors=MUT, labelsize=8)
        ax.xaxis.grid(True, color=GRID_C, lw=0.6, zorder=0)
        ax.set_axisbelow(True)

    plt.tight_layout()
    _save(fig, out / "C1_retrieval_documents.png", "C1_retrieval_documents.png")


def _plot_retrieval_comparison(eval_df: pd.DataFrame,
                                best_ret: str, out: Path):
    """
    Figure C2 : barres groupées Pertinence / Diversité / Harmonic
    pour les 5 méthodes de retrieval.
    """
    methods = eval_df["method"].tolist()
    labels  = [re.sub(r'^\d+\.', '', m) for m in methods]
    x       = np.arange(len(methods))
    w       = 0.26
    best_i  = methods.index(best_ret)

    fig, ax = plt.subplots(figsize=(12, 5), facecolor=BG)
    fig.suptitle("MODULE C — Comparaison des 5 Méthodes de Retrieval",
                 fontsize=12, fontweight="bold", color=TXT)

    for i, (col, color, lbl) in enumerate([
        ("avg_score",  PALETTE[0], "Pertinence Moyenne"),
        ("diversity",  PALETTE[1], "Diversité"),
        ("harmonic",   PALETTE[2], "Score Harmonique"),
    ]):
        vals = eval_df[col].tolist()
        bars = ax.bar(x + (i - 1) * w, vals, w,
                      color=color, alpha=0.85, label=lbl, zorder=3)
        if col == "harmonic":
            bars[best_i].set_edgecolor(TXT)
            bars[best_i].set_linewidth(2)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015,
                    f"{v:.3f}", ha="center", fontsize=7, color=TXT)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, color=TXT)
    ax.set_ylim(0, 1.3)
    ax.legend(fontsize=9, framealpha=0.9, edgecolor="#CCCCCC")
    ax.set_title(f"★ Meilleure méthode : {best_ret}",
                 fontsize=10, fontweight="bold", color=PALETTE[2])
    _ax_style(ax, "Comparaison des 5 Méthodes de Retrieval", "Score")

    plt.tight_layout()
    _save(fig, out / "C2_retrieval_comparison.png", "C2_retrieval_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Vectorial RAG — Bouton I")
    parser.add_argument("--data",  default=DATA_PATH,  help="Chemin vers le corpus texte")
    parser.add_argument("--query", default=QUERY,      help="Requête de test")
    parser.add_argument("--out",   default=OUTPUT_DIR, help="Dossier de sortie")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("╔" + "═"*64 + "╗")
    print("║  VECTORIAL RAG — Pipeline complet" + " "*29 + "║")
    print("╚" + "═"*64 + "╝")

    # ── Chargement ────────────────────────────────────────────────────────────
    text = Path(args.data).read_text(encoding="utf-8")
    print(f"\n  Corpus : {args.data}  ({len(text):,} chars · {text.count(chr(10)):,} lignes)")
    print(f"  Sortie : {out}/")
    t0 = time.time()

    # ── Module A : Chunking ───────────────────────────────────────────────────
    best_chunk_name, best_chunks, _ = run_chunking(text, out)

    # ── Module B : Embeddings + PCA ───────────────────────────────────────────
    lsa, coords, vec, svd, pca, top_k, sims = run_embeddings(
        best_chunks, args.query, best_chunk_name, out
    )

    # ── Module C : Retrieval ──────────────────────────────────────────────────
    best_ret = run_retrieval(args.query, best_chunks, lsa, vec, svd, out)

    # ── Résumé final ──────────────────────────────────────────────────────────
    elapsed = time.time() - t0
    _banner("★  RÉSUMÉ VECTORIAL RAG")
    print(f"\n  Meilleure méthode de Chunking  : {best_chunk_name}")
    print(f"  Nombre de chunks               : {len(best_chunks)}")
    print(f"  Meilleure méthode de Retrieval : {best_ret}")
    print(f"  Requête testée                 : \"{args.query[:60]}\"")
    print(f"  Temps total                    : {elapsed:.1f}s")
    print(f"\n  Fichiers générés dans  {out}/")
    for f in sorted(out.iterdir()):
        print(f"    · {f.name}")
    print()


if __name__ == "__main__":
    main()