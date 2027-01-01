# ශ්‍රී ලංකා ශෛල ලිපි + සිංහල අත් අකුරු කියවන ML model එක (v10)

ශෛල ලිපිවල අකුරු කියවා Roman අකුරුවලටත්, අද සිංහල අකුරුවලටත්
හරවන machine learning model එකක්. v7 එකේ script model තුනක් තියෙනවා:
අනුරාධපුර යුගයේ මුල් බ්‍රාහ්මී (Early Brahmi), පසුකාලීන
(මධ්‍යකාලීන සිට අද දක්වා වටකුරු) සිංහල අකුරු, සහ අත් අකුරු සිංහල
(handwriting, ගණිත සංකේතත් එක්ක). Photo එකක් දුන්නම router එකක්
script එක තනියම අඳුනගන්න උත්සාහ කරනවා; අත් අකුරු note එකකට
`--script handwriting` බලෙන්ම දාන්න පුළුවන්.

## v4 එකේ අලුත් දේවල් — සම්පූර්ණ ලිපියම කියවන්න

v3 එකේ ලොකුම අවුල වුණේ segmentation එක: අකුරු එකිනෙකට බැඳිලා
තිබ්බම connected-component ක්‍රමයට අකුරු වෙන් කරගන්න බැරි වුණා.
Held-out estampage ලිපි 47ම සම්පූර්ණයෙන්ම කියවන්න ගියාම v3 එකේ
අක්ෂර නිරවද්‍යතාව (syllable accuracy) **−2.7%** ක් විතරයි — ඒ කියන්නේ
ආපු අනුපිළිවෙල ඇත්ත transliteration එකට වඩා වැරදි.

v4 එක ඒකට වෙනම ක්‍රමයක් පාවිච්චි කරනවා:

- **DP line reader එකක්** (`line_reader.py`). අකුරු වෙන්වෙලා තියෙන
  තැන් විතරක් බලන්නේ නැතුව, පේළිය දිගේ කපන්න පුළුවන් හැම තැනම
  candidate කැපුම් දාලා, හැම candidate cell එකක්ම CNN එකෙන් score
  කරලා, dynamic programming වලින් හොඳම කැපුම් ටිකයි අක්ෂර
  අනුපිළිවෙලයි එකටම තෝරනවා. බැඳුණු අකුරු දෙකක් මැදින් කපන්නත්,
  කැඩුණු අකුරක් එක cell එකක තියාගන්නත් පුළුවන්.
- **අක්ෂර bigram language model එකක්** (`syllable_lm.json`).
  Train ලිපි 191හි transliteration වලින් හදපු "මේ අක්ෂරය පස්සේ
  සාමාන්‍යයෙන් එන්නේ මොකක්ද" කියන සම්භාවිතා. Test ලිපි මේකට
  පාවිච්චි කරලා නැහැ.
- **Cut-robustness fine-tuning.** v3 CNN එක තවත් epochs 5ක් train
  කළා (`train_cnn_v4.py`), අල්ලපු අකුරේ කෑල්ලක් cell එකට ඇවිත්
  තියෙන, නැත්නම් අකුර මැදින් කැපිලා තියෙන විදිහේ augmentation
  8,190කුත් එක්ක. DP එකේ කැපුම් හරියටම අකුරු මායිම් වලටම
  වැටෙන්නේ නැති නිසා මේක ඕන වුණා.
- DP එකේ parameters tune කළේ **train ලිපි 60කින් විතරයි**.
  Test ලිපි 47 tuning වලටවත්, CNN එකටවත්, LM එකටවත් පාවිච්චි
  කරලා නැහැ.

## ප්‍රතිඵල (held-out test, ලිපි 47, අක්ෂර 751)

| ක්‍රමය | සම්පූර්ණ ලිපියේ අක්ෂර නිරවද්‍යතාව | අකුරු ගණන හරියටම |
|---|---|---|
| v3 (component segmentation + v3 CNN) | **−2.7%** (edit distance 771/751) | 2/47 |
| v4 (DP line reader + fine-tuned CNN + LM) | **38.2%** (edit distance 464/751) | 9/47 |

අක්ෂර නිරවද්‍යතාව = 1 − (edit distance ÷ ඇත්ත අක්ෂර ගණන).
38.2% කියන්නේ තාම අඩුයි — අක්ෂර 3න් 1කට වඩා ටිකක් වැඩියි
හරියට එන්නේ, අකුරු ගණනත් සාමාන්‍යයෙන් ඇත්ත ගණනට වඩා අඩුයි
(අනුමාන කළේ 640ක්, ඇත්ත 751ක්). ඒත් v3 එකට බැරිම වුණු
"සම්පූර්ණ ලිපියක් දීලා අනුපිළිවෙලක් ගන්න" වැඩේ දැන් කරන්න
පුළුවන්, අඩු විශ්වාස අකුරු `(?)` ලකුණු කරලා.

තනි අකුරු crops වලින් මැන්නොත් (held-out crops 751):
v4 top-1 **25.3%**, top-3 **38.9%** (v3: 26.5% / 39.3%).
Fine-tuning එකෙන් තනි crop නිරවද්‍යතාව පොඩ්ඩක් අඩු වුණත්,
සම්පූර්ණ පේළිය කියවන එක හොඳ වුණා — ඒක තමයි v4 එකේ අරමුණ.

## v5 එකේ අලුත් දේවල් — ඕනෑම ලිපියක් කියවන්න

v4 එකට කියවෙන්නේ මුල් බ්‍රාහ්මී විතරයි. පොළොන්නරුව / මහනුවර වගේ
පසුකාලීන යුගවල වටකුරු සිංහල අකුරු දුන්නම ඒක අනුමාන ටිකක් විතරයි
දුන්නේ. v5 එක ඒකට:

- **පසුකාලීන සිංහල model එකක්** (`model_sinhala.npz`,
  `train_sinhala.py`, `labels_sinhala.py`). අක්ෂර class **457**ක්:
  මුල් 280 බ්‍රාහ්මී model එකේම අක්ෂර, ඊට අමතරව හල් කිරිම
  (අකුර + ්), ඇ/ඈ/ඓ/ඖ, ඍ, ං, ඃ. බැඳි අකුරු (සංයුක්ත) වෙනම
  class නැහැ; ඒවා හල් + අකුර විදිහට එන්න පුළුවන්.
- Train කළේ synthetic data වලින්: Noto Sans Sinhala font weights
  8කින් අකුරු render කරලා, ගල් හානිය (erosion, outline, කැඩුණු
  ඉරි, pitting), elastic warp, අල්ලපු අකුරේ කෑල්ලක් ආපු cut
  augmentation දාලා, images **31,990**ක්, epochs 12ක්. ඇත්ත
  පසුකාලීන ලිපි crops label කරපු dataset එකක් මෙහෙ නැති නිසා
  (db.inscriptions.lk එකේ තියෙන්නේ මුල් බ්‍රාහ්මී) මේක තමයි
  කරන්න පුළුවන් වුණු එකම ක්‍රමය.
- **Script router එකක්** (`predict.py`): mask polarity family තුනෙන්ම
  (dark / light / estampage) නියෝජිත පේළි දෙකක් model දෙකෙන්ම
  කියවලා, විශ්වාසය වැඩි script එකෙන් සම්පූර්ණ ලිපියම කියවනවා.
  පළවෙනි එක විශ්වාස නැත්නම් අනිත් script එකත් සම්පූර්ණයෙන්ම
  try කරනවා. `--script brahmi|sinhala` වලින් බලෙන්ම තෝරන්නත්
  පුළුවන්.
- ගල් photo වලට අලුත් ink mask: weak/strong threshold, median-smooth
  variants (`segment.py`). Letter-like score එකෙන් විතරක් mask එක
  තෝරන්නේ නැහැ (පාසි/ගල් texture එකට ඒක රැවටෙනවා); model
  විශ්වාසයෙන් තෝරනවා.

### v5 ප්‍රතිඵල

| test එක | ප්‍රතිඵලය |
|---|---|
| පසුකාලීන සිංහල, held-out Noto **Serif** Sinhala (train නොකරපු font family එක), ගල් හානි දාපු crops 6,855 | top-1 **41.6%**, top-3 **59.2%** |
| පසුකාලීන සිංහල demo ලිපිය (`demo_sinhala.png`, Serif, router auto) | **18/18** හරි, script එකත් හරියටම අඳුනගත්තා |
| මුල් බ්‍රාහ්මී demo (`demo_inscription.png`, router auto) | 14/16 හරි (v4 එකේම ගාණ), script එක හරි |
| මුල් බ්‍රාහ්මී held-out ලිපි 12ක් router auto එකෙන් | අක්ෂර නිරවද්‍යතාව **31.5%**, script එක හරි 10/12 (බලෙන්ම `--script brahmi` දැම්මොත් ඒ 12ම 34.7%; සම්පූර්ණ test 47ම v4 ක්‍රමයෙන් 38.2%) |
| මුල් බ්‍රාහ්මී held-out crops 751 | top-1 25.3%, top-3 38.9% (v4 එකමයි; v3+v4 ensemble එක top-3 40.4% වුණත් සම්පූර්ණ පේළි accuracy එක අඩු වුණු නිසා පාවිච්චි කරන්නේ නැහැ) |

**වැදගත්:** Serif test එක synthetic නිසා ඒක උපරිම සීමාවක් විතරයි.
ඇත්ත මධ්‍යකාලීන අකුරු හැඩ අද font වලට වඩා වෙනස්, ගල් photo එකක
පාසි, සෙවණැලි, රූල් ඉරිත් තියෙනවා. ඔයා එවපු photo වලින් test
කළාම (පසුකාලීන සිංහල ගල් photo, වෙනත් බ්‍රාහ්මී variant,
estampage) තාම විශ්වාසයෙන් කියවෙන්නේ නැහැ — අකුරු ගොඩක් `(?)`
වෙනවා, program එක ඒක කියනවා. ඒ කියන්නේ "ඕනෑම ලිපියක්ම" තාම
බැහැ; පැහැදිලි estampage / හොඳ contrast photo එකක මුල් බ්‍රාහ්මීයි,
අද අකුරු හැඩේට කිට්ටු පසුකාලීන සිංහලයි තමයි දැන් කියවෙන්නේ.

## v6 එකේ අලුත් දේවල් — සිංහල අත් අකුරු OCR

සෙල් ලිපි හැකියාව එහෙමම තියාගෙන (බ්‍රාහ්මී + පසුකාලීන සිංහල
model දෙකම වෙනස් කරලා නැහැ), තුන්වෙනි model එකක් එකතු කළා:

- **අත් අකුරු model එකක්** (`model_handwriting.npz`,
  `train_handwriting.py`, `labels_handwriting.py`). Class **493**ක්:
  පසුකාලීන සිංහල අක්ෂර 457ම, ඊට අමතරව ගණිත/ඉංග්‍රීසි/අංක class
  36ක් — `π r h l x y a b V`, අංක 0–9, `+ - = × ÷ / √ ( ) → . , : % ° ² ³`.
  ඒ නිසා `→1/3πr²h` වගේ සූත්‍ර කෑලිත් output එකේ එන්න පුළුවන්.
  භාග (fraction) උඩ/යට විදිහට නෙවෙයි, `1/3` විදිහට පේළියේමයි එන්නේ.
- Train කළේ synthetic handwriting-style data වලින්, images
  **33,055**ක්, epochs 10ක්: Noto Sans Sinhala weights 8කින් අක්ෂරයි,
  DejaVu/Noto Math වලින් සංකේතයි render කරලා, අත් අකුරු වගේ
  augmentation — තද elastic warp, ඇලවීම (slant/shear), කරකැවීම,
  අකුරු දිග/පළල වෙනස් කිරීම, පෑන ඉරි සිහින්/මහත් කිරීම, තීන්ත
  කැඩීම්, blur, කඩදාසි noise, cut augmentation. ඇත්ත label කරපු
  සිංහල අත් අකුරු crops dataset එකක් මෙහෙ නැති නිසා (දන්න public
  ඒවා Kaggle-gated character set හරි line-level form dataset හරි)
  මේක තමයි කරන්න පුළුවන් වුණු ක්‍රමය. ඔයාගේ sticky-note photo
  එක train කළේ **නැහැ**; ඒක held-out ඇත්ත test එකක් විතරයි.
- Router එකට handwriting එකත් එකතු කළා (auto එකේ පොඩි prior
  අඩුවක් එක්ක, පැහැදිලි ලිපි කියවීම් උදුරගන්නේ නැති වෙන්න).
  Note එකකට `--script handwriting` දාන එක තමයි හොඳම.

### v6 ප්‍රතිඵල

| test එක | ප්‍රතිඵලය |
|---|---|
| අත් අකුරු held-out synthetic (train නොකරපු Noto **Serif** සිංහල + Liberation සංකේත font, crops 6,924) | top-1 **45.9%**, top-3 **66.5%**; සංකේත විතරක් top-1 **63.3%**, top-3 **79.7%** |
| අත් අකුරු demo note එක (`demo_handwriting.png`, Serif/Liberation, `--script handwriting`) | අක්ෂර නිරවද්‍යතාව **71.0%** (edit 9/31); සූත්‍ර කෑලි දෙකම හරි: `→1/3πr²h`, `→πr²h` |
| පසුකාලීන සිංහල demo regression (auto) | **18/18** හරි, script එක sinhala කියලා හරියටම තෝරගත්තා |
| මුල් බ්‍රාහ්මී demo regression (auto) | edit distance 1/16, script එක brahmi කියලා හරියටම තෝරගත්තා |
| ඔයාගේ sticky-note photo එක (held-out ඇත්ත අත් අකුරු, auto) | script එක handwriting කියලා තෝරගත්තා, ඒත් output එක තාම විශ්වාසයෙන් කියවෙන්නේ **නැහැ** — අකුරු ගොඩක් `(?)`, වචන බැඳිලා තියෙන cursive හැඩයි, සූත්‍ර උඩ/යට ලියලා තියෙන එකයි model එකට අල්ලගන්න බැහැ |

**වැදගත්:** synthetic held-out අංකය ඇත්ත අත් අකුරු වලට උපරිම
සීමාවක් විතරයි. ඇත්ත අත් අකුරු වල අකුරු හැඩ, බැඳීම්, ලියන
කෙනාගේ පුරුදු font වලට වඩා ගොඩක් වෙනස්. ඒක හදන්න ඕන ඇත්ත
label කරපු අත් අකුරු data (අකුරු crop කරලා label කරපු, නැත්නම්
පේළි + transcription යුගල) වලින් fine-tune කරන එකයි, අන්තිමට
CRNN+CTC sequence model එකයි.


## v7 එකේ අලුත් දේවල් — අත් අකුරු fail වෙන හේතු වලට ගහන්න

v6 එක ඇත්ත අත් අකුරු වලට fail වුණු හේතු එකින් එක හදන්න ගියා:

- **ඇත්ත අත් අකුරු data:** public Hugging Face dataset එකක්
  (`sarmisarmitha/sinhala-handwritten-ocr-623`, අත් අකුරු පේළි 623ක්
  transcription එක්ක) අරගෙන, පේළි 500ක් train / 123ක් held-out
  විදිහට වෙන් කරලා, train පේළි 386ක් syllable crops 8,973කට align
  කරලා synthetic data එක්ක train කළා. Dataset එකේ licence එකක්
  සඳහන් නැති නිසා raw images zip එකේ නැහැ;
  `train_handwriting_v7.py` එක ඒවා ආයෙත් download කරනවා.
  ඔයාගේ photo train කරන්න ගත්තේ නැහැ.
- **නැති class:** class ගණන 493 → **706**. ∫, θ, α, β, Δ, ∞, ≤, ≥,
  ≠, ±, ඉංග්‍රීසි අකුරු ඔක්කොම (cos/sin/tan/log/lim අකුරෙන් අකුරට
  කියවන්න), ඒ වගේම කලින් class එකක්ම නැති කේ/කෝ/කෘ (දිගු ඒ/ඕ,
  ඍ ශබ්දය) අක්ෂරත් එකතු කළා.
- **Line segmentation:** එකට බැඳුණු පේළි component clustering වලින්
  වෙන් කරනවා, රූල් ඉරි අයින් කරන mask එකක්, ලා පාට marker /
  පාට කඩදාසි වලට faint + adaptive threshold mask, mask කීපයක්ම
  සම්පූර්ණයෙන්ම කියවලා විශ්වාසය වැඩි එක තෝරනවා. DP parameters
  (advance, cell bonus) ඇත්ත අත් අකුරු පේළි වලට tune කළා —
  කලින් හැම අක්ෂරයක්ම දෙකට කැඩුණා.
- **Augmentation:** cursive join strokes, ඝන marker ඉරි, ලා ink,
  කඩදාසි සෙවණැලි gradient.

### v7 ප්‍රතිඵල

| test එක | v6 | v7 |
|---|---|---|
| ඇත්ත held-out අත් අකුරු පේළි 16ක් (අක්ෂර 361), සම්පූර්ණ පේළියම | **−90.6%** (edit 688) | **−35.5%** (edit 489) |
| Synthetic held-out crops (අමාරු v7 augmentation) | top-1 32.6%, top-3 52.6% (class 493 subset එක) | top-1 29.2%, top-3 48.2% (class 706ම) |
| අත් අකුරු demo note එක | 71.0% | 64.5% |
| පසුකාලීන සිංහල demo (auto) | 18/18 | 18/18 |
| මුල් බ්‍රාහ්මී demo (auto) | 14/16 | 14/16 |

**ඇත්තම කියනවා නම්: "කිසිම හේතුවකට fail වෙන්නේ නැති" තැනට
තාම ඇවිත් නැහැ.** ඇත්ත පේළි වල edit distance එක v6 එකට වඩා
29%කින් අඩු වුණත්, නිරවද්‍යතාව තාම සෘණයි — ඒ කියන්නේ ආපු
අනුපිළිවෙල ඇත්ත එකට වඩා වැරදි. ඔයාගේ sticky note, ගණිත note,
whiteboard photo තුනම තාම විශ්වාසයෙන් කියවෙන්නේ නැහැ (අකුරු
ගොඩක් `(?)`, mean prob 0.21–0.22). හේතුව: align කරපු crops වල
label noise එකයි, cursive බැඳුණු අකුරු DP cell කැපුම් වලට අමාරු
වීමයි, writer කෙනෙක්ගෙන් කෙනෙක්ට අකුරු හැඩ ගොඩක් වෙනස් වීමයි.
ඊළඟ පියවර ඇත්තටම CRNN+CTC sequence model එකයි, තවත් ලොකු
label කරපු අත් අකුරු පේළි dataset එකකුයි (SinOCR වගේ).

## v8 එකේ අලුත් දේවල් — CRNN+CTC sequence reader එක

v7 එක පේළිය අක්ෂර cell වලට කපලා (DP reader) කියෙව්වා. v8 එකට
අලුතින් **CRNN+CTC sequence model** දෙකක් එකතු කළා (`crnn.py`,
`crnn_reader.py`, `train_crnn_v8.py`): සම්පූර්ණ පේළියම එකපාර දීලා
අක්ෂර අනුපිළිවෙලම එළියට ගන්නවා, කැපුම් නැහැ. CNN (conv16→32→48)
+ bidirectional GRU (hidden 64) + CTC. PyTorch download එක proxy
එකෙන් fail වුණු නිසා autograd එකත් එක්කම pure NumPy වලින්ම
implement කළා — train කරන්නත්, run කරන්නත් numpy + Pillow විතරයි
ඕනේ. v7 CNN වලින් conv layer දෙකක් initialise කළා, මුලින් පිරිසිදු
synthetic පේළි වලින් curriculum එකක් කරලා පස්සේ ඇත්ත data වලට
මාරු වුණා. Output class සීමා කළා ඇත්තටම එන අක්ෂර වලට:
බ්‍රාහ්මී 280 → **137** (train ලිපිවල එන අක්ෂර + ස්වර + අ-කාර;
test එකේ දුර්ලභ අක්ෂර 4ක් මේකෙන් එළියේ), අත් අකුරු 706 → **369**
(ඇත්ත train පාඨවල එන class + සංකේත ඔක්කොම + ගණිත සූත්‍ර class).
Checkpoint තෝරුවේ train එකෙන් වෙන් කරපු validation එකකින්
(බ්‍රාහ්මී ලිපි 20ක්, අත් අකුරු පේළි 50ක්); held-out test data
train කරන්නවත් තෝරන්නවත් ගත්තේ නැහැ, ඔයාගේ photoත් නැහැ.

Data: බ්‍රාහ්මී — synthetic ගල්-හානි පේළි + ඇත්ත align කරපු
crops වලින් හදපු පේළි + ඇත්ත තනි-පේළි train ලිපි 146ක්.
අත් අකුරු — ඇත්ත train පේළි 450ක් (augmentation එක්ක) +
synthetic සිංහල/ගණිත පේළි. පසුකාලීන සිංහල මුද්‍රිත අකුරු වලට
CTC model එකක් නැහැ, ඒක v7 DP ක්‍රමයෙන්මයි.

### v8 ප්‍රතිඵල (held-out, v7 එකම test)

| test එක | v7 (DP reader) | v8 (CRNN+CTC) |
|---|---|---|
| බ්‍රාහ්මී held-out ලිපි 47ම (අක්ෂර 751) | **38.2%** | **23.2%** (edit 577, ගණන හරි 3/47) |
| ලිපිය 1093 (ඇත්ත: Bata-Soṇaha leṇe) | bata-śa-ṇa-ha-le-ṇe-śa (6/7) | ha-ga-śo-ṇa-le-ṇe |
| අත් අකුරු held-out පේළි 16ක් (අක්ෂර 361) | **−35.5%** (edit 489) | **+16.3%** (edit 302) |
| බ්‍රාහ්මී demo එක | 14/16 (87.5%) | 62.5% |
| අත් අකුරු demo එක | 64.5% | 35.5% |
| පසුකාලීන සිංහල demo (auto, DP) | 18/18 | 18/18 (වෙනස් නැහැ) |

**ඇත්තම තත්ත්වය:** අත් අකුරු වලට CTC එක ලොකු ජයක් — සෘණ
නිරවද්‍යතාව ධන 16.3%ක් වුණා, ඒ නිසා `--script handwriting`
වලට default reader එක CTC එකයි (`--reader auto`). ඒත් බ්‍රාහ්මී
වලට CTC එක තාම DP එකට වඩා දුර්වලයි (23.2% vs 38.2%), ඒ නිසා
බ්‍රාහ්මී/සිංහල වලට default එක DP එකමයි; `--reader ctc` දාලා
බලෙන්ම CTC එක ගන්න පුළුවන්. ඔයාගේ ගල් photo, දෙමළ/ග්‍රන්ථ
වගේ ලිපිය, sticky note, ගණිත note, whiteboard photo — ඔක්කොම
තාම විශ්වාසයෙන් කියවෙන්නේ නැහැ, output අනුමාන විතරයි.
16.3% කියන්නෙත් තාම අඩුයි: අත් අකුරු පේළියක අක්ෂර 6න් 1ක්
විතරයි හරියට එන්නේ. ඊළඟට ඕනේ තවත් ලොකු label කරපු පේළි
dataset එකක්, වැඩි training compute එකක්, භාග/වර්ගමූල වලට
2D layout handling එකක්.

## v9 එකේ අලුත් දේවල් — ලොකු CRNN එක + v8/v9 ensemble එක

ලොකු model එකක් train කරන්න PyTorch download එක ආයෙත් try කරන්න
අනුමැතිය ලැබුණත්, approval card එක timeout වුණු නිසා download එක
සම්පූර්ණ වුණේ නැහැ. ඒ වෙනුවට pure-NumPy CRNN එකම ලොකු කළා:
conv 16/32/48 → **24/48/64**, projection 64 → **96**, GRU hidden
64 → **96** (parameters ~2×). v8 weights expand කරලා initialise
කරලා (function-preserving විදිහට), epoch එකකට samples 896ක්,
EMA weight averaging එක්ක fine-tune කළා (`train_crnn_v9.py`).
බ්‍රාහ්මී epochs 42ම ඉවරයි (හොඳම validation 46.2%, epoch 28 EMA;
v8: 45.5%). අත් අකුරු training එක runtime restart එකකින්
epoch 36/42දී නැවතුණා; ඒ වෙනකොට save වෙලා තිබුණු හොඳම
validation checkpoint එක (19.8%, epoch 26) පාවිච්චි කළා.
Data/split v8 එකමයි — held-out test එකවත් ඔයාගේ photo වත්
train කරන්න ගත්තේ නැහැ.

ඊට පස්සේ v8+v9 **ensemble** එකක් හැදුවා: model දෙකේම
log-probability weighted average එකක්. Weights සහ අත් අකුරු
blank-logit bias එක tune කළේ validation split වලින් විතරයි
(`tune_decode_v9.py`; බ්‍රාහ්මී 0.35·v8+0.65·v9, validation 49.3%;
අත් අකුරු 0.65·v8+0.35·v9, blank bias −1.5, validation 22.3%).
Run කරන්න තාම numpy + Pillow විතරයි ඕනේ, PyTorch ඕනේ නැහැ.

### v9 ප්‍රතිඵල (held-out, v8 එකම test)

| test එක | v8 CTC | v9 CTC ensemble |
|---|---|---|
| බ්‍රාහ්මී held-out ලිපි 47ම (අක්ෂර 751) | 23.2% (edit 577) | **30.6%** (edit 521, ගණන හරි 5/47) |
| ලිපිය 1093 (ඇත්ත: Bata-Soṇaha leṇe) | ha-ga-śo-ṇa-le-ṇe | ha-ga-śo-ṇa-ha-le-ṇe (edit 3) |
| අත් අකුරු held-out පේළි 16ක් (අක්ෂර 361) | +16.3% (edit 302) | +16.3% (edit 302) |
| අත් අකුරු held-out පේළි 123ම (අක්ෂර 2,715) | 15.9% (edit 2,283) | **18.8%** (edit 2,205) |
| බ්‍රාහ්මී demo එක (CTC) | 62.5% | 56.3% |
| අත් අකුරු demo එක (CTC) | 35.5% | 45.2% |
| පසුකාලීන සිංහල demo (auto, DP) | 18/18 | 18/18 (වෙනස් නැහැ) |
| බ්‍රාහ්මී demo (auto, DP) | 14/16 | 14/16 (වෙනස් නැහැ) |

**ඇත්තම තත්ත්වය:** බ්‍රාහ්මී CTC එක 23.2% → 30.6% වුණත් තාම
DP reader එකේ 38.2%ට අඩුයි, ඒ නිසා බ්‍රාහ්මී default එක DP එකමයි.
අත් අකුරු වලට ensemble එක තමයි හොඳම (පේළි 123ම 18.8%), ඒක
default CTC reader එකයි. ඔයාගේ ගල් photo, දෙමළ/ග්‍රන්ථ වගේ
ලිපිය, sticky note, ගණිත note, whiteboard photo තාම
විශ්වාසයෙන් කියවෙන්නේ නැහැ — output අනුමාන විතරයි, `(?)`
ලකුණු වලින් ඒක පේනවා. ඊළඟට ඕනේ: PyTorch වගේ වේගවත්
training එකකින් තවත් ලොකු model එකක්/වැඩි epochs, ලොකු label
කරපු පේළි dataset එකක් (SinOCR වගේ), භාග/වර්ගමූල වලට
2D layout handling එකක්, පසුකාලීන සිංහලටත් CTC එකක්.

## v10 එකේ අලුත් දේවල් — regression fix එක + decode tuning

අලුත් weights නැහැ; decode පැත්ත විතරයි. v7 එකේ වේගය සඳහා දාපු
fast cell normalization එකෙන් Brahmi DP reader එක regress වෙලා
තිබුණා (speckle cleaning නැති නිසා ගල් කුහර ලප cell එකේ
bounding box එක ඇදලා අකුර හැකිළුවා; CNN එක train වෙලා තිබුණේ
clean කරපු crops වලින්). v10 එකේ Brahmi path එක ආයෙත්
speckle-cleaned `normalize_crop` එකයි, v4 line-band ක්‍රමයයි
(merge gap 0.35, tall-band split නැහැ) පාවිච්චි කරනවා —
අත් අකුරු path එක වෙනස් නැහැ. ඒ එක්කම validation එකෙන් tune
කරපු DP parameters (valley_weight 3.6, skip_cost 1.5, top_k 10)
සහ අත් අකුරු CTC ensemble එකේ අලුත් settings (v9 weight 0.2,
blank bias −1.0, beam search) දැම්මා. Brahmi කියවීම ටිකක්
හෙමින් වෙනවා speckle cleaning නිසා.

### v10 ප්‍රතිඵල (held-out, කලින් test මයි)

| test එක | කලින් | v10 |
|---|---|---|
| බ්‍රාහ්මී DP, held-out ලිපි 47 (අක්ෂර 751) | 38.2% (edit 464) | **40.4%** (edit 448) |
| අත් අකුරු CTC ensemble, held-out පේළි 123 (අක්ෂර 2,715) | 18.8% (edit 2,205) | **19.7%** (edit 2,179) |

තාම research stage එකේමයි — 40.4% කියන්නෙත් අක්ෂර 5න් 2ක්
විතරයි හරියට එන්නේ. Output එක තහවුරු කරපු කියවීමක් නෙවෙයි,
අනුමානයක් විතරයි.


## මේකෙ තියෙන්නේ මොනවද?

- `model_crnn_brahmi.npz` / `model_crnn_brahmi_v9.npz` — v9 ලොකු බ්‍රාහ්මී CRNN+CTC එක (class 137 subset එකක්)
- `model_crnn_handwriting.npz` / `model_crnn_handwriting_v9.npz` — v9 ලොකු අත් අකුරු CRNN+CTC එක (class 369 subset එකක්)
- `model_crnn_brahmi_v8.npz` / `model_crnn_handwriting_v8.npz` — v8 CRNN දෙක (ensemble එකට ඕනේ)
- `train_crnn_v9.py` — v9 model දෙක ආයෙත් පුහුණු කරන්න
- `evaluate_v9.py` + `tune_decode_v9.py` — v9 evaluation එක + validation decode tuning එක
- `training_report_v9.json` + `training_report_v9_training.json` — v9 ප්‍රතිඵල
- `crnn.py` — CRNN+CTC model එක + NumPy autograd + CTC loss/beam decode
- `crnn_reader.py` — CTC reader එක (mask/band → පේළි කියවීම)
- `train_crnn_v8.py` — v8 CTC model දෙක ආයෙත් පුහුණු කරන්න
- `evaluate_v8.py` — v8 held-out / demo / photo evaluation එක
- `training_report_v8.json` + `training_report_v8_training.json` — v8 ප්‍රතිඵල
- `model_cnn_v4.npz` — v4 fine-tuned CNN එක (මුල් බ්‍රාහ්මී, අක්ෂර 280ක්)
- `model_sinhala.npz` — v5 පසුකාලීන සිංහල CNN එක (අක්ෂර 457ක්)
- `model_handwriting.npz` — v6 අත් අකුරු CNN එක (class 493ක්)
- `labels_handwriting.py` — අත් අකුරු + ගණිත සංකේත class 493
- `train_handwriting.py` — අත් අකුරු model එක ආයෙත් පුහුණු කරන්න
- `make_demo_handwriting.py` + `demo_handwriting.png` — අත් අකුරු demo note එක
- `evaluate_v6.py` — v6 handwriting / regression / sticky-note evaluation එක
- `training_report_v6_handwriting.json` — අත් අකුරු model පුහුණු ප්‍රතිඵල
- `training_report_v6.json` — v6 සම්පූර්ණ evaluation ප්‍රතිඵල
- `labels_sinhala.py` — පසුකාලීන සිංහල අක්ෂර class 457
- `train_sinhala.py` — සිංහල model එක ආයෙත් පුහුණු කරන්න
- `make_demo_sinhala.py` + `demo_sinhala.png` — සිංහල demo ලිපිය
- `evaluate_v5.py` — v5 per-script / router evaluation එක
- `training_report_v5_sinhala.json` — සිංහල model පුහුණු ප්‍රතිඵල
- `training_report_v5.json` — v5 සම්පූර්ණ evaluation ප්‍රතිඵල
- `model_cnn.npz` — v3 CNN එක (backup / සංසන්දනයට)
- `model.npz` — v2 MLP එක (backup එකක් විදිහට)
- `predict.py` — ශෛල ලිපියක photo / estampage එකක් දීලා කියවන්න
  (default එක v4 DP reader එක; `--components` දැම්මොත් පරණ v3 ක්‍රමය)
- `line_reader.py` — v4 DP line reader එක
- `syllable_lm.json` + `build_lm.py` — අක්ෂර bigram model එක
- `cnn.py` — CNN inference කොටස (numpy විතරයි)
- `train_cnn_v4.py` — v4 fine-tuning එක ආයෙත් කරන්න
- `train_cnn.py` — v3 CNN එක මුල ඉඳන් පුහුණු කරන්න
- `segment.py` — ink mask / අකුරු වෙන් කරන කොටස (dark/light/estampage)
- `train.py` — MLP එක ආයෙත් පුහුණු කරන්න
- `collect_real.py` — db.inscriptions.lk එකෙන් ඇත්ත data එකතු කරන්න
- `build_real_crops.py` — transliteration එකට අකුරු align කරලා crops හදන්න
- `evaluate_real.py` — held-out ඇත්ත crops වලින් accuracy මනින්න
- `evaluate_line.py` — සම්පූර්ණ ලිපි වලින් v3 vs v4 මනින්න
- `labels.py` — බ්‍රාහ්මී → Roman → සිංහල අකුරු සිතියම
- `common.py` — preprocessing + stone-damage augmentation
- `make_demo.py` + `demo_inscription.png` — test කරන්න හදපු බොරු ගල් ලිපිය
- `training_report_cnn.json` — v3 පුහුණු ප්‍රතිඵල
- `training_report_v4.json` — v4 fine-tuning + line ප්‍රතිඵල
- `data/aligned_inscriptions.json` — align කරපු ලිපි 238හි විස්තර + source links

Source estampage රූපයි crops ටිකයි zip එකේ නැහැ (ඒවා අයිති අයට
ගෞරවයක් විදිහට). `collect_real.py` → `build_real_crops.py` →
`train_cnn.py` → `build_lm.py` → `train_cnn_v4.py` පිළිවෙළට run
කළොත් data ටිකයි model ටිකයි ආයෙත් හදාගන්න පුළුවන්.

## පාවිච්චි කරන හැටි

```bash
pip install numpy Pillow
python3 predict.py demo_inscription.png     # මුල් බ්‍රාහ්මී demo (auto)
python3 predict.py demo_sinhala.png         # පසුකාලීන සිංහල demo (auto)
python3 predict.py demo_handwriting.png --script handwriting  # අත් අකුරු demo
python3 predict.py note.jpg --script handwriting  # අත් අකුරු note එකක් (CTC default)
python3 predict.py estampage.jpg --script brahmi --reader ctc  # බ්‍රාහ්මී CTC එක බලෙන්ම
python3 predict.py note.jpg --script handwriting --reader dp   # පරණ DP ක්‍රමය බලෙන්ම
python3 predict.py my_photo.jpg             # ඔයාගේ photo එක (script auto)
python3 predict.py my_photo.jpg --script sinhala  # script එක බලෙන්ම
python3 predict.py estampage.jpg            # estampage එකක්
python3 predict.py crop.png --char          # එක අකුරක් විතරක්
python3 predict.py photo.jpg --invert       # ලා පාට අකුරු බලෙන්ම
python3 predict.py photo.jpg --components   # පරණ v3 ක්‍රමය
```

අවශ්‍යයි (train කරනවා නම් විතරයි): `NotoSansBrahmi-Regular.ttf` +
Noto Sans/Serif Sinhala font (Google Fonts වලින් නොමිලේ). Linux වල
සාමාන්‍යයෙන් `/usr/share/fonts/truetype/noto/` එකේ තියෙනවා. නැත්නම්
font file ටික මේ folder එකටම දාන්න. ලොකු photo එකක් router එකෙන්
කියවන්න විනාඩි කීපයක් යන්න පුළුවන් (CPU විතරයි පාවිච්චි වෙන්නේ).

## ඇත්ත තත්ත්වය (වැදගත්)

- **මේක තාම "කියවන්න උදව් වෙන සහායකයෙක්" විතරයි, විශ්වාසයෙන්
  කියවන කෙනෙක් නෙවෙයි.** Held-out සම්පූර්ණ ලිපි වල අක්ෂර
  නිරවද්‍යතාව 38.2%යි. අඩු විශ්වාස අකුරු `(?)` කියලා ලකුණු
  වෙනවා; පේළියක `(?)` වැඩි නම් ඒක කියවීමක් නෙවෙයි අනුමාන
  ටිකක් විතරයි කියලා program එකම කියනවා.
- Language model එක නිසා සමහර වෙලාවට `leṇe`, `śaga` වගේ පොදු
  අවසානයන් ඇත්තටම නැතුවත් එන්න පුළුවන්. ඒවා විශේෂයෙන්
  පරිස්සමෙන් බලන්න.
- **ගලේ photo එකක් estampage එකකටත් වඩා අමාරුයි.** ඔයා එවපු
  photo වලින් test කළාම (පසුකාලීන සිංහල අකුරු තියෙන ඒවායි,
  වෙනත් බ්‍රාහ්මී variant එකකුයි) තාම විශ්වාසයෙන් කියවෙන්නේ
  නැහැ — අකුරු ඔක්කොම වගේ `(?)` වෙනවා. ඒක හරි හැසිරීම:
  model එක නොදන්න දේ නොදන්නවා කියලා පෙන්නනවා.
- v5 එකෙන් කියවෙන්නේ **ලංකාවේ මුල් බ්‍රාහ්මී**යි, **අද අකුරු
  හැඩේට කිට්ටු පසුකාලීන සිංහල**යි. ඇත්ත මධ්‍යකාලීන අකුරු හැඩ,
  ඉන්දියාවේ/වෙනත් ප්‍රදේශවල බ්‍රාහ්මී variant, දෙමළ අකුරු,
  බැඳි අකුරු තාම විශ්වාසයෙන් කියවෙන්නේ නැහැ. අත් අකුරු වලට
  v6 model එකක් තිබ්බත් ඇත්ත cursive අත් අකුරු (sticky note
  එක වගේ) තාම විශ්වාසයෙන් කියවෙන්නේ නැහැ.
- මේක අකුරෙන් අකුරට transliterate කරනවා විතරයි; වචන වෙන්
  කිරීම, අර්ථය, ඓතිහාසික අර්ථකථනය සහතික කරන්නේ නැහැ.
- හොඳම ප්‍රතිඵල එන්නේ පැහැදිලි estampage එකකට හරි, හොඳ
  contrast එකක් තියෙන, පේළියක් විතරක් crop කරපු මුල් බ්‍රාහ්මී
  ලිපියක photo එකකටයි.

## Model එක තවත් හොඳ කරන හැටි (ඊළඟ පියවර)

1. **CTC model එක තවත් train කරන්න** — v8 එකෙන් පටන් ගත්තා
   (අත් අකුරු හොඳ වුණා, බ්‍රාහ්මී තාම DP එකට වඩා අඩුයි).
   වැඩි compute එකයි, ලොකු label කරපු පේළි dataset එකකුයි
   (SinOCR වගේ) තමයි ඊළඟ ලොකු පියවර.
2. තවත් ඇත්ත ලිපි එකතු කරන්න, විශේෂයෙන්ම අඩුවෙන් තියෙන
   class වලටයි, ගල් photo වලටයි.
3. ඇත්ත පසුකාලීන ලිපි photo වලින් අකුරු crop කරලා label කරලා,
   ඒවායින් සිංහල model එක fine-tune කරන්න (synthetic font data
   විතරක් මධ්‍යකාලීන හැඩ වලට මදි).
4. ඔයාගේම photo වලින් අකුරු crop කරලා label කරන්න:
   `data/real/ma/001.png` වගේ (class නම් `labels.py` එකේ).

## Test ප්‍රතිඵල (2026-12-18)

- `demo_inscription.png` (බොරු ලිපිය) → අක්ෂර 16න් 14ක් හරි,
  ගණනත් හරියටම 16යි: `devanaha(?)yatisamaharaja / budhasagaṇa`
  (ඇත්ත: `devanapiya tisa maharaja / budha saraṇa`).
  පරණ v3 component ක්‍රමය මේ පිරිසිදු බොරු ලිපිය 16/16ම හරි
  කළා — වෙන්වුණු අකුරු වලට ඒක තාම හොඳයි, `--components`
  වලින් ඒක ගන්න පුළුවන්.
- Held-out estampage ලිපි 47 සම්පූර්ණයෙන්ම: v4 **38.2%**,
  v3 **−2.7%** (ඉහළ වගුව බලන්න).
- Held-out තනි අකුරු crops 751: v4 top-1 25.3%, top-3 38.9%
  (v3: 26.5% / 39.3%).
- ඔයා එවපු ගල් photo / පසුකාලීන අකුරු: තාම විශ්වාසයෙන්
  කියවෙන්නේ නැහැ, අකුරු `(?)` ලකුණු වෙනවා.

## ස්තුතියි / Credit

ඇත්ත estampage රූපයි transliteration ටිකයි: Sri Lanka Inscriptions
database (https://db.inscriptions.lk/), Institute of Archaeology and
Heritage Studies. ඒ data පාවිච්චි කරනවා නම් source එක සඳහන් කරන්න.

ඇත්ත අත් අකුරු පේළි: Hugging Face dataset
`sarmisarmitha/sinhala-handwritten-ocr-623` (licence එකක් සඳහන්
නැහැ; raw images මේ zip එකේ නැහැ, training script එක download
කරනවා).

## නිතර අසන ප්‍රශ්න

අක්ෂර, විවෘත මූලාශ්‍ර තත්ත්වය, අවංක සීමාවන් සහ ලේබල් කළ ඡායාරූප දායක වන ආකාරය සඳහා [සිංහල FAQ](docs/FAQ_SI.md) බලන්න.

## 📄 License

Apache-2.0 — see [LICENSE](LICENSE). © 2026 Hasindu Sanahas


## Docs

- [Troubleshooting](docs/TROUBLESHOOTING.md)
- [Model card](docs/MODEL-CARD.md)
- [Contributing data (Sinhala)](docs/CONTRIBUTING-DATA-SI.md)
- [Limitations (Sinhala)](docs/LIMITATIONS-SI.md)
- [Examples (Sinhala)](docs/EXAMPLES-SI.md)
- [FAQ additions](docs/FAQ-ADDITIONS.md)
