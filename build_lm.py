"""Build syllable_lm.json (unigram/bigram counts) from the TRAIN split
of data/aligned_inscriptions.json only, so held-out test inscriptions
never leak into the v4 line reader's language model."""
import json
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(HERE, "data", "aligned_inscriptions.json"),
              encoding="utf-8") as f:
        records = json.load(f)
    train = [r for r in records if r["split"] == "train"]
    uni, bi, tri = Counter(), Counter(), Counter()
    for r in train:
        syl = r["syllables"]
        uni.update(syl)
        bi.update(f"{a} {b}" for a, b in zip(syl, syl[1:]))
        tri.update(f"{a} {b} {c}" for a, b, c in zip(syl, syl[1:], syl[2:]))
    out = {"source": "train split of data/aligned_inscriptions.json",
           "train_inscriptions": len(train),
           "train_syllables": int(sum(uni.values())),
           "unigram": dict(uni), "bigram": dict(bi), "trigram": dict(tri)}
    path = os.path.join(HERE, "syllable_lm.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{path}: {len(train)} inscriptions, {sum(uni.values())} syllables, "
          f"{len(uni)} unigrams, {len(bi)} bigrams")


if __name__ == "__main__":
    main()
