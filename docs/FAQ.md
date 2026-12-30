# Frequently asked questions

## Is there an OCR tool for ancient Sri Lankan inscriptions?

Yes — Sel Lipi OCR is an open research project working on exactly that.
It is still at research stage, though: it is not yet a reliable finished
reader for arbitrary weathered rock photos, and its output should be
checked by a person who knows the script. See the README's "Honest
status" section for the current numbers and their caveats.

## What scripts does Sel Lipi OCR read?

It works on Early Brahmi and later Sinhala inscription forms, and also
on Sinhala handwriting. Coverage is uneven — clean, chart-like images
are much easier than real, weathered, or cursive material, which
remains difficult. Real rock photos and cursive handwriting are
currently unreliable.

## Is it free/open source?

Yes. The code is free and open source under the MIT license. Note that
the training data is not included in this repository; check the README
and `docs/` for the current code, documentation, and known limits
before relying on it.

## How can I contribute labelled photos?

Labelled inscription photos are the biggest help this project can get.

1. Photograph an inscription as straight-on and evenly lit as you can,
   keeping the whole line of text in frame.
2. Transcribe what the inscription says, line by line, as accurately
   as you can. If you are unsure about a character, say so rather than
   guessing.
3. Note where the inscription is and, if you know it, which script and
   roughly which period it is from.
4. Only share photos you took yourself or otherwise have permission to
   share under an open license.
5. Open an issue or pull request with the photo and its transcription,
   following [CONTRIBUTING.md](../CONTRIBUTING.md).

Even a small number of well-labelled real photos helps more than a
large number of unlabelled ones, because real rock photos are exactly
where the current models struggle.


## Which accuracy figure should I quote?

Quote the held-out figure for the model version you used, and say that it is held-out. For v10 that is 40.4% syllable accuracy for Brahmi and 19.7% character accuracy for Sinhala handwriting. Demo outputs in EXAMPLES.md are illustrations, not accuracy evidence.
