# Regional scaling manuscript

From the repository root, run:

```powershell
uv run --with reportlab --with pypdfium2 python paper/regional_scaling_paper.py
```

The generator reads CSV evidence from `experiments/window_budget` and `replication_suite/results/repro_exp2_collectives.csv`. It writes the two-page PDF into `paper/` and page previews into `tmp/pdfs/`. The source CSVs and corresponding PBS logs under `experiments/window_budget/evidence` are required to audit the numerical claims; the PDF build reads the CSVs only.
