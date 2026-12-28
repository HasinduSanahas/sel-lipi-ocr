# Early Brahmi (Sri Lankan sel-lipi, c. 3rd c. BCE onwards) label set.
# Each class is one syllable: a standalone vowel, or consonant + vowel sign.

VOWELS = [
    # id, brahmi, roman, sinhala
    ("a",  "\U00011005", "a",  "අ"),
    ("aa", "\U00011006", "ā",  "ආ"),
    ("i",  "\U00011007", "i",  "ඉ"),
    ("ii", "\U00011008", "ī",  "ඊ"),
    ("u",  "\U00011009", "u",  "උ"),
    ("uu", "\U0001100a", "ū",  "ඌ"),
    ("e",  "\U0001100f", "e",  "එ"),
    ("o",  "\U00011011", "o",  "ඔ"),
]

CONSONANTS = [
    # id stem, brahmi, roman stem, sinhala (inherent a)
    ("k",   "\U00011013", "k",  "ක"),
    ("kh",  "\U00011014", "kh", "ඛ"),
    ("g",   "\U00011015", "g",  "ග"),
    ("gh",  "\U00011016", "gh", "ඝ"),
    ("ng",  "\U00011017", "ṅ",  "ඞ"),
    ("c",   "\U00011018", "c",  "ච"),
    ("ch",  "\U00011019", "ch", "ඡ"),
    ("j",   "\U0001101a", "j",  "ජ"),
    ("jh",  "\U0001101b", "jh", "ඣ"),
    ("ny",  "\U0001101c", "ñ",  "ඤ"),
    ("tt",  "\U0001101d", "ṭ",  "ට"),
    ("tth", "\U0001101e", "ṭh", "ඨ"),
    ("dd",  "\U0001101f", "ḍ",  "ඩ"),
    ("ddh", "\U00011020", "ḍh", "ඪ"),
    ("nn",  "\U00011021", "ṇ",  "ණ"),
    ("t",   "\U00011022", "t",  "ත"),
    ("th",  "\U00011023", "th", "ථ"),
    ("d",   "\U00011024", "d",  "ද"),
    ("dh",  "\U00011025", "dh", "ධ"),
    ("n",   "\U00011026", "n",  "න"),
    ("p",   "\U00011027", "p",  "ප"),
    ("ph",  "\U00011028", "ph", "ඵ"),
    ("b",   "\U00011029", "b",  "බ"),
    ("bh",  "\U0001102a", "bh", "භ"),
    ("m",   "\U0001102b", "m",  "ම"),
    ("y",   "\U0001102c", "y",  "ය"),
    ("r",   "\U0001102d", "r",  "ර"),
    ("l",   "\U0001102e", "l",  "ල"),
    ("v",   "\U0001102f", "v",  "ව"),
    ("sh",  "\U00011030", "ś",  "ශ"),
    ("ss",  "\U00011031", "ṣ",  "ෂ"),
    ("s",   "\U00011032", "s",  "ස"),
    ("h",   "\U00011033", "h",  "හ"),
    ("ll",  "\U00011034", "ḷ",  "ළ"),
]

# vowel id -> (brahmi sign, roman, sinhala combining sign)
VOWEL_SIGNS = {
    "a":  ("",            "a", "අ"),   # inherent, no sign (sinhala handled below)
    "aa": ("\U00011038",  "ā", "ා"),
    "i":  ("\U0001103a",  "i", "ි"),
    "ii": ("\U0001103b",  "ī", "ී"),
    "u":  ("\U0001103c",  "u", "ු"),
    "uu": ("\U0001103d",  "ū", "ූ"),
    "e":  ("\U00011042",  "e", "ෙ"),
    "o":  ("\U00011044",  "o", "ො"),
}


def build_classes():
    """Return list of dicts: id, brahmi, roman, sinhala. 8 + 34*8 = 280 classes."""
    classes = []
    for vid, brahmi, roman, sinhala in VOWELS:
        classes.append({"id": f"v_{vid}", "brahmi": brahmi, "roman": roman, "sinhala": sinhala})
    for stem, brahmi, roman_stem, sinhala_base in CONSONANTS:
        for vid, (sign, roman_v, sinhala_sign) in VOWEL_SIGNS.items():
            sinhala = sinhala_base if vid == "a" else sinhala_base + sinhala_sign
            classes.append({
                "id": f"{stem}{vid}",
                "brahmi": brahmi + sign,
                "roman": roman_stem + roman_v,
                "sinhala": sinhala,
            })
    return classes


CLASSES = build_classes()
