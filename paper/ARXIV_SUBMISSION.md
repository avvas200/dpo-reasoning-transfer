# arXiv submission sheet

Copy these fields into the arXiv submission form (https://arxiv.org/submit).

## Upload

`arxiv_source.tar.gz` contains `main.tex` and `figures/*.png`. The bibliography is embedded in `main.tex` (`thebibliography`), so no `.bib` or `.bbl` file is needed. arXiv compiles with pdfLaTeX. Rebuild the archive after any edit, from the `paper/` directory:

```
tar -czf arxiv_source.tar.gz main.tex figures
```

## Metadata

**Title**

When Does Preference Optimization Transfer to Reasoning? A Preference-Signal Ablation on Llama-3.2-3B-Instruct

**Authors**

Abbas Sani

**Abstract** (plain text, under arXiv's 1,920-character limit)

Direct Preference Optimization (DPO) is a default post-training recipe, but its effect on mathematical reasoning is unclear, and reports of an "alignment tax" rarely separate the optimization method from the preference data. We run a controlled ablation on Llama-3.2-3B-Instruct (4-bit QLoRA) that holds the model, LoRA configuration, DPO hyperparameters, preference-set size (500 pairs) and evaluation fixed, and varies only the preference source: general chat preferences from UltraFeedback (Condition A) versus correct-vs-incorrect chains of thought sampled from the model itself on GSM8K training problems (Condition B). On 500 GSM8K test problems, with three seeds per condition and pre-specified tests (exact McNemar, Bonferroni-adjusted pooled McNemar, paired bootstrap), neither condition changes accuracy: mean differences from the 68.4% baseline are -0.3 pp (A, pooled p = 0.40) and -0.7 pp (B, p = 0.35), and every per-seed 95% CI includes zero. The training logs qualify this null. After 63 optimizer steps the final DPO loss is within 0.009 nats of ln 2 and late-training reward accuracy is 0.46-0.62 in every run, so neither model learned to reliably separate its preference pairs. The conditions still differ behaviourally: Condition A leaves 81% of greedy responses byte-identical to baseline, while Condition B changes 59% of them, with rescues and breaks roughly cancelling. Mean per-token KL divergence from the base model is indistinguishable between conditions (about 2.4e-4 nats). We conclude that this budget sits in an under-optimized regime in which a null result cannot distinguish an absent reasoning signal from an unlearned one, and we release code, preference data and per-problem outputs to support larger-budget follow-ups.

**Comments**

13 pages, 7 figures, 5 tables. Code and data: https://github.com/avvas200/dpo-reasoning-transfer

**Primary category:** cs.LG (Machine Learning)
**Cross-list:** cs.CL (Computation and Language)

**License:** CC BY 4.0 is the common choice for open work. The arXiv non-exclusive license is the most permissive for later journal submission. Choose before submitting; the license cannot be changed afterwards.

## Checklist before submitting

- [x] Compile `main.tex` locally: builds cleanly with Tectonic 0.17 (XeTeX engine), 13 pages, no overfull boxes or undefined references. Rebuild with `tectonic -X compile main.tex`.
- [ ] Read the PDF once end to end. After uploading, check arXiv's own pdfLaTeX preview: it uses a different engine, so line breaks may shift slightly.
- [ ] Make sure the GitHub repository is public and its README points to `paper/`.
- [ ] Review `RESEARCH_PLAN.md` in the repository: the paper links to it, and it mentions a fellowship application and a named professor.
- [ ] Get an endorsement for cs.LG if arXiv asks for one (first-time submitters usually need one).
- [ ] After the arXiv ID is assigned, add it to `README.md`.
