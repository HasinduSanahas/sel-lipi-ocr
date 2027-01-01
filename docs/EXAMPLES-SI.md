# උදාහරණ (සිංහල)

## Run කරන හැටි
```
pip install -r requirements.txt
python3 predict.py inscription.jpg
python3 predict.py estampage.jpg --script brahmi
python3 predict.py note.jpg --script handwriting
```

## Output එක කියවන හැටි
- `(?)` සලකුණ තියෙන අක්ෂර අඩු විශ්වාසයක් තියෙන ඒවා.
- Script එක හඳුනාගන්න බැරි වුණොත් tool එක ඒක කියනවා —
  හිතලා reading එකක් හදන්නේ නෑ.

## බලාපොරොත්තු වෙන්න ඕනේ දේ
පැහැදිලි estampage එකක් බොහෝ දුරට හරි යන්න පුළුවන්.
ඇත්ත ගල් ඡායාරූපයක් තවම විශ්වාසදායක නෑ — held-out
නිවැරදි බව 40.4%යි. විස්තර: LIMITATIONS-SI.md.
