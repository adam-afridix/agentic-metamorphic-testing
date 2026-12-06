# FYP-1 report results handover

[Open the compiled Version 2.1 PDF](../report/Metamorph_FYP1_Final_Report_v2.1.pdf).

Edit the table rows in [results-values.tex](../report/chapters/results-values.tex). The file holds the conventional detector baseline, policy comparison, human agreement, operation-level outcomes and runtime. Use the exact models, source split, seeds, settings and hardware from the measured runs. Update class and operation names if the run used a different set.

Once all examples have been replaced, change \illustrativeresultstrue to \illustrativeresultsfalse in [main.tex](../report/main.tex). This removes the sample notice and table labels. Complete the date and signature lines at submission.

Build from docs/report with latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex. Check citations, cross-references and table layout in the output PDF.
