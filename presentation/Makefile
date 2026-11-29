.PHONY: all watch clean
all: slides.pdf

slides.pdf: slides.tex preamble.tex macros.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error slides.tex

# Rebuild on every save.
watch:
	latexmk -pdf -pvc -interaction=nonstopmode slides.tex

clean:
	latexmk -c slides.tex
