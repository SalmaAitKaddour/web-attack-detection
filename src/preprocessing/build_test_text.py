"""
build_test_text.py - Construit la colonne `text` du jeu de test gelé (test_v1.csv).

Le fichier gelé data/juiceshop_lab/test_v1.csv n'est JAMAIS modifié (son sha256 est
noté dans reports/model_freeze.md). On écrit un NOUVEAU fichier :

    data/juiceshop_lab/test_v1_text.csv  = test_v1.csv + colonne `text`

`text` est produit par normalize_request, la même fonction que pour CSIC, donc
les modèles voient le même format sur l'entraînement et sur le test.

Usage (depuis la racine du dépôt) :
    python -m src.preprocessing.build_test_text
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from src.preprocessing.normalize import normalize_request

ROOT = Path(__file__).resolve().parents[2]
FROZEN_CSV = ROOT / "data" / "juiceshop_lab" / "test_v1.csv"
OUT_CSV = ROOT / "data" / "juiceshop_lab" / "test_v1_text.csv"
# sha256 du fichier gelé (commit "data: gel de test_v1")
FROZEN_SHA256 = "e3d6b3b075a5f24693d0164bddaef1938e1b8a94a1deab451c55ede6450ec3b9"


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_url(path, params) -> str:
    """path + '?' + params (params peut être vide/NaN)."""
    path = path if isinstance(path, str) else ""
    if isinstance(params, str) and params:
        return f"{path}?{params}"
    return path


def build(src: Path = FROZEN_CSV, out: Path = OUT_CSV, check_hash: bool = True) -> pd.DataFrame:
    if check_hash:
        got = sha256_of(src)
        if got != FROZEN_SHA256:
            raise SystemExit(
                f"ERREUR : {src.name} a changé !\n  attendu {FROZEN_SHA256}\n  obtenu  {got}\n"
                "Le jeu de test est gelé : récupérez la bonne version avant de continuer."
            )

    df = pd.read_csv(src)  # lecture seule : on n'écrit jamais dans src
    df["text"] = [
        normalize_request(m, build_url(p, q), b)
        for m, p, q, b in zip(df["method"], df["path"], df["params"], df["body"])
    ]
    df.to_csv(out, index=False)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=FROZEN_CSV)
    ap.add_argument("--out", type=Path, default=OUT_CSV)
    ap.add_argument("--no-hash-check", action="store_true")
    args = ap.parse_args()

    before = sha256_of(args.src)
    df = build(args.src, args.out, check_hash=not args.no_hash_check)
    assert sha256_of(args.src) == before, "le fichier gelé a été modifié !"
    print(f"{len(df)} lignes -> {args.out}")
    print(f"label : {df['label'].value_counts().to_dict()}")
    print(f"sha256 gelé inchangé : {before}")
    print(df[["label", "text"]].sample(5, random_state=42).to_string())


if __name__ == "__main__":
    main()
