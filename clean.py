"""
clean_pdf_v2.py — Nettoyage amélioré du PDF pour le projet RAG
===============================================================
Corrections par rapport à v1 :
  ✓ Suppression des pages de garde (TOC, figures, tableaux)
  ✓ Suppression des lignes de points espacés (. . . .) des mini-TOC
  ✓ Fusion des mots coupés en fin de ligne (pro-\\njections → projections)
  ✓ Suppression des numéros de page + séparateurs (50  ---  2.5.)
  ✓ Suppression des headings "Sommaire" de chapitre

Usage :
    python clean_pdf_v2.py input.pdf output.txt
    python clean_pdf_v2.py data.pdf data_cleaned.txt
"""

import re, sys, subprocess
from pathlib import Path

# ── Pages à ignorer (0-based) ─────────────────────────────────────────────────
SKIP_PAGES = {
    0,          # Couverture HAL
    1,          # Page titre / jury
    2,          # Page blanche
    3,          # Épigraphe
    6,          # Remerciements
    7,          # Table des matières p.1
    8,          # Table des matières p.2
    9,          # Table des figures p.1
    10,         # Table des figures p.2
    11,         # Table des figures p.3
    12,         # Table des figures p.4 (blanc)
    13,         # Liste des tableaux p.1
    14,         # Liste des tableaux p.2 (blanc)
}


def extract_text(pdf_path: str) -> str:
    """Extraire le texte brut avec pdftotext (pages séparées par \\f)."""
    try:
        r = subprocess.run(["pdftotext", pdf_path, "-"],
                           capture_output=True, text=True, check=True)
        return r.stdout
    except FileNotFoundError:
        from pdfminer.high_level import extract_text as pm_extract
        return pm_extract(pdf_path)


def clean_line(line: str) -> str | None:
    """Retourne la ligne nettoyée, ou None pour la supprimer."""
    s = line.strip()

    # Numéros de page seuls (chiffres arabes ou romains)
    if re.match(r'^[ivxlcdmIVXLCDM]{1,6}$', s): return None
    if re.match(r'^\d{1,3}$', s):                return None

    # Lignes de points espacés TOC (". . . . . . 42")
    if re.search(r'(\.\s){4,}', line):            return None

    # Numéros de section orphelins ("1.2.3" seul)
    if re.match(r'^\d+\.\d+\.?\d*\s*$', s):       return None

    # Séparateurs horizontaux purs
    if re.match(r'^---+\s*$', s):                  return None

    # Correction typographique : "F IGURE" → "FIGURE"
    line = re.sub(r'\bF IGURE\b', 'FIGURE', line)

    return line


def clean_page(page_text: str, idx: int) -> str:
    """Nettoie une page complète. Retourne '' si elle doit être ignorée."""
    if idx in SKIP_PAGES:
        return ''

    lines   = page_text.split('\n')
    cleaned = []
    for line in lines:
        result = clean_line(line)
        if result is not None:
            cleaned.append(result)

    return '\n'.join(cleaned)


def post_process(text: str) -> str:
    """Passes de nettoyage sur le texte assemblé complet."""

    # 1. Fusionner les mots coupés en fin de ligne par le PDF
    #    "pro-\njections" → "projections"
    #    "no-\n tamment"  → "notamment"
    text = re.sub(r'(\w+)-\s*\n\s*([a-zàâéèêîïôùûüÿæœ])', r'\1\2', text)

    # 2. Supprimer les artefacts "50  ---" (numéro de page + séparateur)
    text = re.sub(r'\s*\d{1,3}\s*\n\s*---+\s*\n', '\n\n---\n\n', text)
    text = re.sub(r'\s+\d{1,3}\s+---\s+', ' ', text)

    # 3. Supprimer les titres "Sommaire" de début de chapitre
    text = re.sub(r'^Sommaire\s*\n', '', text, flags=re.MULTILINE)

    # 4. Baliser les légendes de figures pour le RAG
    text = re.sub(r'^(FIGURE\s+[\d.]+\s*:)',
                  r'[Image description] \1', text, flags=re.MULTILINE)

    # 5. Réduire les lignes vides excessives
    text = re.sub(r'\n{4,}', '\n\n\n', text)

    return text.strip()


def clean_pdf(input_pdf: str, output_txt: str) -> None:
    print(f"[1/4] Extraction  : {input_pdf}")
    raw   = extract_text(input_pdf)
    pages = raw.split('\f')
    print(f"[2/4] Pages       : {len(pages)} trouvées  |  "
          f"ignorées : {sorted(SKIP_PAGES)}")

    print("[3/4] Nettoyage des pages ...")
    kept = []
    for idx, page in enumerate(pages):
        c = clean_page(page, idx).strip()
        if c:
            kept.append(c)

    full = '\n\n---\n\n'.join(kept)

    print("[4/4] Post-traitement ...")
    full = post_process(full)

    Path(output_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(output_txt).write_text(full, encoding='utf-8')

    # Vérifications finales
    dot_remaining    = len(re.findall(r'(\.\s){4,}', full))
    broken_remaining = len(re.findall(r'\w+-\s*\n\s*[a-z]', full))

    print(f"\n✓ Terminé !")
    print(f"  Fichier        : {output_txt}")
    print(f"  Pages gardées  : {len(kept)} / {len(pages)}")
    print(f"  Caractères     : {len(full):,}")
    print(f"  Lignes         : {full.count(chr(10)):,}")
    print(f"\n  Vérifications :")
    print(f"  Lignes . . . . restantes : {dot_remaining}   ✓" if dot_remaining == 0
          else f"  ⚠ Lignes . . . . restantes : {dot_remaining}")
    print(f"  Mots coupés restants     : {broken_remaining}   ✓" if broken_remaining == 0
          else f"  ⚠ Mots coupés restants     : {broken_remaining}")
    print(f"\n  Supprimé  → Couverture HAL, titre, pages blanches, épigraphe,")
    print(f"               remerciements, TOC, listes figures/tableaux")
    print(f"  Corrigé   → Mots coupés (pro-\\njections), artefacts num. pages")
    print(f"  Conservé  → Résumé, Abstract, abréviations, tous les chapitres")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("Usage: python clean_pdf_v2.py <input.pdf> <output.txt>")
        sys.exit(1)
    if not Path(sys.argv[1]).exists():
        print(f"Erreur : fichier introuvable — {sys.argv[1]}")
        sys.exit(1)
    clean_pdf(sys.argv[1], sys.argv[2])