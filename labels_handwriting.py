# Sinhala handwriting + maths-notes label set (v6, expanded in v7).
# First 457 classes are exactly labels_sinhala.SINHALA_CLASSES (same
# ids/order), then Latin letters, digits and maths symbols that appear in
# handwritten school notes (e.g. cone/sphere/cylinder formulas).
# v7 appends (after the v6 symbols, so v6 ids/order are preserved) the
# remaining Latin letters -- so cos/sin/tan/log/lim can be read letter by
# letter -- plus integral/Greek/inequality symbols whose absence made
# real maths notes unreadable in v6.
# "sinhala" is the display string; for symbols it is the symbol itself.
from labels import CONSONANTS
from labels_sinhala import SINHALA_CLASSES

# (id, roman, display/render text)
SYMBOLS = [
    ("sym_pi", "π", "π"),
    ("lat_r", "r", "r"), ("lat_h", "h", "h"), ("lat_l", "l", "l"),
    ("lat_x", "x", "x"), ("lat_y", "y", "y"), ("lat_a", "a", "a"),
    ("lat_b", "b", "b"), ("lat_V", "V", "V"),
] + [(f"digit_{d}", d, d) for d in "0123456789"] + [
    ("sym_plus", "+", "+"), ("sym_minus", "-", "-"),
    ("sym_eq", "=", "="), ("sym_times", "×", "×"),
    ("sym_div", "÷", "÷"), ("sym_slash", "/", "/"),
    ("sym_sqrt", "√", "√"), ("sym_lparen", "(", "("),
    ("sym_rparen", ")", ")"), ("sym_arrow", "→", "→"),
    ("sym_dot", ".", "."), ("sym_comma", ",", ","),
    ("sym_colon", ":", ":"), ("sym_percent", "%", "%"),
    ("sym_degree", "°", "°"), ("sym_sup2", "²", "²"),
    ("sym_sup3", "³", "³"),
] + [(f"lat_{c}", c, c) for c in "cdefgimnopqstuvwz"] + \
    [(f"lat_{c}", c, c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
     if c != "V"] + [
    ("sym_integral", "∫", "∫"), ("sym_theta", "θ", "θ"),
    ("sym_alpha", "α", "α"), ("sym_beta", "β", "β"),
    ("sym_delta", "Δ", "Δ"), ("sym_lambda", "λ", "λ"),
    ("sym_mu", "μ", "μ"), ("sym_sigma", "σ", "σ"),
    ("sym_phi", "φ", "φ"), ("sym_omega", "ω", "ω"),
    ("sym_infinity", "∞", "∞"), ("sym_leq", "≤", "≤"),
    ("sym_geq", "≥", "≥"), ("sym_neq", "≠", "≠"),
    ("sym_approx", "≈", "≈"), ("sym_pm", "±", "±"),
    ("sym_lbracket", "[", "["), ("sym_rbracket", "]", "]"),
    ("sym_lbrace", "{", "{"), ("sym_rbrace", "}", "}"),
    ("sym_caret", "^", "^"), ("sym_underscore", "_", "_"),
    ("sym_lt", "<", "<"), ("sym_gt", ">", ">"),
    ("sym_star", "*", "*"), ("sym_bang", "!", "!"),
    ("sym_question", "?", "?"), ("sym_semicolon", ";", ";"),
    ("sym_prime", "'", "'"),
    ("sym_sup1", "¹", "¹"), ("sym_sub0", "₀", "₀"),
    ("sym_sub1", "₁", "₁"), ("sym_sub2", "₂", "₂"),
]


# Syllables the 457-class later-Sinhala set never had: long ee/oo and
# vocalic ru signs are common in real Sinhala (කේ, කෝ, කෘ) but had no
# class at all, so no model version could ever output them.  Appended
# after the symbols so all earlier ids/order are preserved.
EXTRA_SYLLABLES = [("v_ee", "ē", "ඒ"), ("v_oo", "ō", "ඕ")] + [
    (f"{stem}{vid}", roman_stem + roman_v, base + sign)
    for stem, _brahmi, roman_stem, base in CONSONANTS
    for vid, roman_v, sign in (("ee", "ē", "ේ"), ("oo", "ō", "ෝ"),
                               ("rusign", "ṛ", "ෘ"), ("ruusign", "ṝ", "ෲ"))
]


def build_handwriting_classes():
    classes = [dict(c) for c in SINHALA_CLASSES]
    for cid, roman, text in SYMBOLS:
        classes.append({"id": cid, "brahmi": "", "roman": roman,
                        "sinhala": text, "render": text, "symbol": True})
    for cid, roman, text in EXTRA_SYLLABLES:
        classes.append({"id": cid, "brahmi": "", "roman": roman,
                        "sinhala": text, "render": text, "symbol": False})
    return classes


HANDWRITING_CLASSES = build_handwriting_classes()
N_SINHALA = len(SINHALA_CLASSES)
N_SYMBOLS = len(SYMBOLS)
EXTRA_START = N_SINHALA + N_SYMBOLS  # extra Sinhala syllables from here
