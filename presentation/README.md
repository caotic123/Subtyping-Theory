# Slides

A Beamer template for PomPom talks (metropolis theme, 16:9).

- [slides.tex](slides.tex): the deck. Each frame is a commented pattern:
  incremental bullets, code beside text, inference rules, rules revealed in
  steps, a TikZ diagram, a theorem with a table of results, Rocq code, a
  closing frame and backup slides. It holds no content yet: gray italic
  text marks placeholders, and the listing is sample code to replace.
- [preamble.tex](preamble.tex): theme, colours, fonts, `listings` styles
  for PomPom (`language=pompom`) and Rocq (`language=rocq`).
- [macros.tex](macros.tex): the notation of
  `docs/type-rules/calculus.tex` in PomPom-Language, with the same
  definitions, so a rule copied from the document compiles unchanged. Keep
  the two in sync.

Build with `make -C presentation` (or `make watch` to rebuild on save).
Frames that contain code need `[fragile]`.
