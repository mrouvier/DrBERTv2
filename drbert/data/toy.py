"""Synthetic French clinical-style corpus, used by the tests and the local smoke test."""
from __future__ import annotations

import random
from pathlib import Path

SUBJECTS = ["Le patient", "La patiente", "L'enfant", "Le nourrisson", "Le sujet âgé", "Le malade", "La femme enceinte"]
VERBS = ["présente", "souffre d'", "est hospitalisé pour", "consulte pour", "est traité pour", "a des antécédents d'"]
DISEASES = [
    "une hypertension artérielle", "un diabète de type 2", "une insuffisance cardiaque", "une pneumopathie",
    "une infection urinaire", "une fibrillation auriculaire", "une anémie ferriprive", "une embolie pulmonaire",
    "une insuffisance rénale chronique", "un asthme sévère", "une hépatite virale", "une thrombose veineuse",
]
DRUGS = ["paracétamol", "amoxicilline", "metformine", "furosémide", "héparine", "insuline", "bisoprolol", "ramipril"]
COMPLEMENTS = [
    "depuis {n} ans", "depuis {y}", "avec une fièvre à {t}°C", "et une tension de {s}/{d} mmHg",
    "lorsqu'il est à jeun", "jusqu'à l'admission", "aujourd'hui", "qu'on surveille de près",
]
TREATMENTS = ["Un traitement par {drug} à {dose} mg est instauré.", "On prescrit du {drug} {k} fois par jour.",
              "Le {drug} est arrêté au bout de {n} jours.", "Bilan : créatinine à {c} µmol/L, CRP à {crp} mg/L."]


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        n=rng.randint(1, 30), y=rng.randint(1990, 2025), t=f"{rng.uniform(36.5, 40.5):.1f}", s=rng.randint(90, 190),
        d=rng.randint(50, 110), drug=rng.choice(DRUGS), dose=rng.choice([5, 10, 20, 250, 500, 1000]), k=rng.randint(1, 4),
        c=rng.randint(40, 400), crp=rng.randint(1, 300),
    )


def make_document(rng: random.Random) -> str:
    sentences = []
    for _ in range(rng.randint(2, 7)):
        if rng.random() < 0.6:
            s = f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(DISEASES)} {_fill(rng.choice(COMPLEMENTS), rng)}."
            s = s.replace("d' u", "d'u")
        else:
            s = _fill(rng.choice(TREATMENTS), rng)
        sentences.append(s)
    sep = "\n" if rng.random() < 0.3 else " "
    doc = sep.join(sentences)
    if rng.random() < 0.05:
        doc += " 👍"
    return doc


def write_toy_corpus(path, num_documents: int = 2000, seed: int = 0) -> Path:
    """One document per line (newlines inside documents are escaped as real line breaks are not)."""
    rng = random.Random(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(num_documents):
            f.write(make_document(rng).replace("\n", " ") + "\n")
    return path


def write_toy_jsonl(path, num_documents: int = 500, seed: int = 1) -> Path:
    import json

    rng = random.Random(seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(num_documents):
            f.write(json.dumps({"text": make_document(rng)}, ensure_ascii=False) + "\n")
    return path


if __name__ == "__main__":
    import sys

    out = sys.argv[1] if len(sys.argv) > 1 else "toy_corpus/corpus.txt"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
    print(write_toy_corpus(out, n))
