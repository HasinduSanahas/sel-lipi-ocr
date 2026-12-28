# Later / medieval-to-modern Sinhala syllable label set (v5).
# First 280 classes are exactly labels.CLASSES (same ids/order), so the
# syllable LM and Roman/Sinhala output line up with the Early Brahmi model.
# Extra classes cover what later Sinhala inscriptions actually contain and
# Early Brahmi does not: hal-kirima (consonant with no vowel), ae/aee/ai/au,
# vocalic ru, anusvara and visarga.  Conjunct (bandi) letters are NOT single
# classes; the line reader can only output them as hal + consonant sequences.
from labels import CLASSES, CONSONANTS

EXTRA_VOWELS = [
    ("ae", "ae", "ඇ"), ("aee", "ǣ", "ඈ"), ("ai", "ai", "ඓ"),
    ("au", "au", "ඖ"), ("ruu", "ṛ", "ඍ"),
]
EXTRA_SIGNS = {  # vowel id -> (roman, sinhala combining sign)
    "ae": ("ae", "ැ"), "aee": ("ǣ", "ෑ"),
    "ai": ("ai", "ෛ"), "au": ("au", "ෞ"),
}


def build_sinhala_classes():
    classes = [dict(c) for c in CLASSES]
    for vid, roman, sinhala in EXTRA_VOWELS:
        classes.append({"id": f"v_{vid}", "brahmi": "", "roman": roman,
                        "sinhala": sinhala})
    for stem, _brahmi, roman_stem, sinhala_base in CONSONANTS:
        for vid, (roman_v, sign) in EXTRA_SIGNS.items():
            classes.append({"id": f"{stem}{vid}", "brahmi": "",
                            "roman": roman_stem + roman_v,
                            "sinhala": sinhala_base + sign})
        classes.append({"id": f"{stem}hal", "brahmi": "", "roman": roman_stem,
                        "sinhala": sinhala_base + "්"})
    classes.append({"id": "anusvara", "brahmi": "", "roman": "ṃ",
                    "sinhala": "ං"})
    classes.append({"id": "visarga", "brahmi": "", "roman": "ḥ",
                    "sinhala": "ඃ"})
    return classes


SINHALA_CLASSES = build_sinhala_classes()
