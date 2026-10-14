#!/bin/bash
# Compile 3D-vHeat manuscript
# Requires: texlive (pdflatex + bibtex)
# Install: sudo apt install texlive-latex-base texlive-latex-extra texlive-fonts-recommended texlive-bibtex-extra

cd "$(dirname "$0")"

echo "=== Compiling manuscript ==="
pdflatex -interaction=nonstopmode manuscript.tex 2>&1 | tee .compile.log | grep -E "^(!|.*Error:)"
if grep -q "Error" .compile.log; then
    echo "ERROR in pdflatex pass 1"
    grep -A3 "!" .compile.log
    exit 1
fi

bibtex manuscript 2>&1 | grep -E "^(Warning|Error|---)"

pdflatex -interaction=nonstopmode manuscript.tex 2>&1 | grep -E "^(!|.*Error:)"

pdflatex -interaction=nonstopmode manuscript.tex 2>&1 | grep -E "^(!|.*Error:)"

if [ -f manuscript.pdf ]; then
    echo ""
    echo "=== SUCCESS: manuscript.pdf ==="
    echo "Page count: $(pdfinfo manuscript.pdf 2>/dev/null | grep Pages | awk '{print $2}')"
else
    echo "=== FAILED: PDF not generated ==="
    exit 1
fi
