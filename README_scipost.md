# SciPost Paper Submission

This directory contains the LaTeX manuscript for submission to SciPost Physics based on the universal nonlinear scaling law analysis.

## Files

- `scipost_paper.tex` - Main LaTeX manuscript
- `references.bib` - Bibliography file with DOI links
- `SciPost.cls` - SciPost document class (simplified version)
- `README_scipost.md` - This file

## Compilation Instructions

### Prerequisites
- TeX Live or MiKTeX distribution
- LaTeX packages: amsmath, amssymb, graphicx, hyperref, booktabs, array, lineno

### Compilation Steps

1. **First compilation:**
   ```bash
   pdflatex scipost_paper.tex
   ```

2. **Bibliography generation:**
   ```bash
   bibtex scipost_paper
   ```

3. **Second compilation:**
   ```bash
   pdflatex scipost_paper.tex
   ```

4. **Third compilation (for line numbers):**
   ```bash
   pdflatex scipost_paper.tex
   ```

### Alternative Compilation (if you have the official SciPost template)

If you have access to the official SciPost LaTeX template from their GitLab repository, replace the local `SciPost.cls` with the official version and ensure all required packages are installed.

## Paper Structure

### Title
"Universal nonlinear scaling law for perturbed renormalization group flows"

### Author
Fabian Leo Naressi (ESA BIC Partner, Start-up Incubation Centre, European Space Agency)

### Abstract
Bold text, ~8 lines maximum, summarizing the universal quadratic scaling law with numerical verification.

### Sections
1. Introduction
2. Theoretical Framework and Numerical Methods
3. Scaling Law Verification and Kernel Analysis
4. Physical Interpretation and Implications
5. Conclusion and Outlook

### Required Sections
- Acknowledgements
- Author Contributions
- Funding Information
- Conflict of Interest Statement

## Key Results Included

- Scaling exponent: p = 1.9996 ± 0.0004
- Universal kernel: K₂ ≈ 0.1543
- Perturbative regime: ε < 0.03
- Separation of scaling universality from frequency selection

## Bibliography

All references include active DOI links as required by SciPost. The bibliography is formatted using standard BibTeX format.

## Submission Checklist

- [x] Title descriptive and under ~150 characters
- [x] Authors with numbered affiliations
- [x] Corresponding author marked with asterisk
- [x] Abstract in bold, ~8 lines maximum
- [x] Sections numbered (Introduction, technical sections, Conclusion)
- [x] Equations centered and properly labeled
- [x] Bibliography with active DOI links
- [x] Acknowledgements section
- [x] Author contributions section
- [x] Funding information section
- [x] Conflict of interest statement
- [x] Line numbers enabled (via lineno package)

## Notes

- The current `SciPost.cls` is a simplified version for compilation purposes. For actual submission, use the official template from https://git.scipost.org/templates/SciPostPhys/latex
- The manuscript is based on the numerical analysis from the ASTRAQ scaling law verification scripts
- All numerical results are taken from the comprehensive analysis performed using the Python scripts in the parent directory

## Contact

For questions about this manuscript or the underlying research, contact:
Fabian Leo Naressi
ESA BIC Partner
Email: senemososiapuntozero@gmail.com