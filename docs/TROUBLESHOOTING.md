# Troubleshooting

## "It read nothing / low confidence everywhere"
- The photo may be too faint, shadowed, or at an angle. Try a
  straight-on photo in even light, inscription filling the frame.
- Real rock photos are the known hard case (Day 4: most errors
  are deletions on hard stones). Estampages read far better.

## Wrong script detected
Force it: `python3 predict.py photo.jpg --script brahmi`
(or `sinhala` / `handwriting`).

## `(?)` marks in output
Low-confidence syllables are marked instead of hidden. Treat
marked syllables as guesses to verify against the stone.

## Install problems
Only NumPy + Pillow are needed:
`pip install -r requirements.txt` in a clean virtualenv.

## Still stuck?
Open an issue with the image (if you may share it), the command
you ran, and the full output.
