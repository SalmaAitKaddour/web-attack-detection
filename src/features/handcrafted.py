"""handcrafted.py - Extraction de features artisanales pour le Random Forest (M5).

Chaque requête est déjà normalisée par ``src.preprocessing.normalize.normalize_request``
(texte unique : ``méthode + url + corps``, minuscules, décodé, espaces compactés).
Ce module transforme ce texte en un vecteur numérique de forme fixe.

Règles :
  - aucun apprentissage sur les données : même texte -> même vecteur ;
  - aucun usage du label ;
  - même fonction utilisée à l'entraînement et, plus tard, dans l'API ;
  - aucun accès à ``test_v1.csv`` ici.

Les features décrivent la structure de la requête (longueur, caractères spéciaux,
motifs SQL/XSS, méthode HTTP). Elles ne reposent pas sur des mots propres à CSIC
comme le mot "injected".
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np

# Ordre fixe des colonnes : ne jamais modifier cet ordre sans réentraîner le modèle.
FEATURE_NAMES: tuple[str, ...] = (
    "length",
    "n_tokens",
    "avg_token_length",
    "n_digits",
    "ratio_digits",
    "n_alpha",
    "ratio_alpha",
    "n_non_alnum",
    "ratio_non_alnum",
    "n_special",
    "ratio_special",
    "n_quotes",
    "n_semicolon",
    "n_angle",
    "n_parens",
    "n_brackets",
    "n_equals",
    "n_ampersand",
    "n_slash",
    "n_backslash",
    "n_dash",
    "n_comment",
    "n_percent",
    "n_plus",
    "n_colon",
    "n_comma",
    "n_non_ascii",
    "ratio_non_ascii",
    "n_sql_keywords",
    "n_sql_strong",
    "n_sql_tautology",
    "n_sql_union_select",
    "n_xss_tokens",
    "n_html_tags",
    "n_path_traversal",
    "has_query",
    "method_get",
    "method_post",
    "method_other",
)

_SPECIAL_CHARS = "'\"`;<>()[]{}=/\\*#%+:-.,"

_SQL_KEYWORDS_RE = re.compile(
    r"\b(?:select|union|insert|update|delete|drop|alter|exec|execute|having|"
    r"waitfor|sleep|benchmark|truncate|group\s+by|order\s+by|"
    r"information_schema|create|where|from|join|like|null)\b"
)
_SQL_STRONG_RE = re.compile(
    r"\b(?:union|select|insert|update|delete|drop|alter|exec|execute|"
    r"waitfor|sleep|benchmark|truncate|information_schema)\b"
)
_SQL_TAUTOLOGY_RE = re.compile(
    r"(?:\bor\b|\band\b)\s+['\"]?[\w]+['\"]?\s*"
    r"(?:=|<>|!=|<|>|\blike\b)\s*['\"]?[\w]+['\"]?"
)
_UNION_SELECT_RE = re.compile(r"\bunion\b[\s\S]{0,60}\bselect\b")
_XSS_RE = re.compile(
    r"<\s*/?\s*(?:script|img|iframe|svg|body|object|embed|link|meta)\b|"
    r"javascript\s*:|vbscript\s*:|\bon[a-z]+\s*=|\b(?:alert|prompt|confirm)\s*\(|"
    r"document\.cookie|\beval\s*\("
)
_HTML_TAG_RE = re.compile(r"<\s*/?\s*[a-z][^>]*>")
_COMMENT_RE = re.compile(r"--|/\*|\*/|(?:^|\s)#")
_PATH_TRAVERSAL_RE = re.compile(r"\.\./|\.\.\\|/etc/passwd|boot\.ini")


def _ratio(count: int, length: int) -> float:
    return float(count / length) if length else 0.0


def extract_one(text: str) -> list[float]:
    """Calcule le vecteur de features d'UNE requête normalisée."""
    if not isinstance(text, str):
        text = ""

    length = len(text)
    tokens = text.split()
    n_tokens = len(tokens)
    first_token = tokens[0] if tokens else ""

    n_digits = sum(ch.isdigit() for ch in text)
    n_alpha = sum(ch.isalpha() for ch in text)
    n_non_alnum = sum(not ch.isalnum() and not ch.isspace() for ch in text)
    n_non_ascii = sum(ord(ch) > 127 for ch in text)
    n_special = sum(text.count(ch) for ch in _SPECIAL_CHARS)

    n_comment = len(_COMMENT_RE.findall(text))
    n_sql_keywords = len(_SQL_KEYWORDS_RE.findall(text))
    n_sql_strong = len(_SQL_STRONG_RE.findall(text))
    n_sql_tautology = len(_SQL_TAUTOLOGY_RE.findall(text))
    n_sql_union_select = len(_UNION_SELECT_RE.findall(text))
    n_xss_tokens = len(_XSS_RE.findall(text))
    n_html_tags = len(_HTML_TAG_RE.findall(text))
    n_path_traversal = len(_PATH_TRAVERSAL_RE.findall(text))

    return [
        float(length),
        float(n_tokens),
        float(length / n_tokens) if n_tokens else 0.0,
        float(n_digits),
        _ratio(n_digits, length),
        float(n_alpha),
        _ratio(n_alpha, length),
        float(n_non_alnum),
        _ratio(n_non_alnum, length),
        float(n_special),
        _ratio(n_special, length),
        float(text.count("'") + text.count('"') + text.count("`")),
        float(text.count(";")),
        float(text.count("<") + text.count(">")),
        float(text.count("(") + text.count(")")),
        float(text.count("[") + text.count("]") + text.count("{") + text.count("}")),
        float(text.count("=")),
        float(text.count("&")),
        float(text.count("/")),
        float(text.count("\\")),
        float(text.count("-")),
        float(n_comment),
        float(text.count("%")),
        float(text.count("+")),
        float(text.count(":")),
        float(text.count(",")),
        float(n_non_ascii),
        _ratio(n_non_ascii, length),
        float(n_sql_keywords),
        float(n_sql_strong),
        float(n_sql_tautology),
        float(n_sql_union_select),
        float(n_xss_tokens),
        float(n_html_tags),
        float(n_path_traversal),
        1.0 if "?" in text else 0.0,
        1.0 if first_token == "get" else 0.0,
        1.0 if first_token == "post" else 0.0,
        1.0 if first_token not in ("get", "post") else 0.0,
    ]


def extract_features(texts: Iterable[str] | str) -> np.ndarray:
    """Transforme une collection de textes normalisés en matrice numpy (n, 39).

    Si ``texts`` est une seule chaîne, elle est traitée comme une liste d'un élément.
    """
    if isinstance(texts, str):
        texts = [texts]
    rows = [extract_one(t) for t in texts]
    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=float)
    return np.asarray(rows, dtype=float)
