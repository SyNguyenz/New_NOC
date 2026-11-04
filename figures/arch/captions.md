# Figure captions (draft, 04/11/2026)

These match `Figure_*.drawio` (built by `build_figures.py` in the language of `../design_language.md`) and N0 = n0b
(`paper/OUTLINE_METHOD_FIRST.md` §1–2). The title sentence goes in the caption, never on the figure. The old captions
and the old parameter table are in `_old_2026-10-12/captions.md`. They describe CoSA, Sinkhorn, Gumbel, ASL and
decoding step ④, which N0 no longer has.

**Fig. 1. Problem and overview.** (A) One locus of a casework mixture. Each peak is coloured by the contributors whose
DNA it carries; this is unknown in casework and is shown only for illustration. Grey peaks are artefacts. Below are the
reference panel (genotypes of the 45 panel donors) and the three questions the method answers. (B) A mixture profile
is read by a donor-indexed network that gives each panel donor a presence probability *p*<sub>c</sub>; the number of
contributors (NoC) is their sum. Decoding, which has no trained weights, corrects these probabilities against laws
measured on single-source profiles. It returns the count *k̂*, the donor set and a flag for a donor outside the panel.
The network is trained only on in-silico mixtures. They are made by a generator whose laws are fitted on the panel
donors' single-source profiles, and they carry per-peak donor labels. Solid arrows: inference; dashed: training only;
dotted: reads the reference panel or the fitted laws.

**Fig. 2. Mixture generator.** (A) Each in-silico tube draws its contributors, their shares, the total template, the
injection time, the treatment and the degradation index *Q* from the PROVEDIt design grid. (B) For each contributor,
the donor's own real single-source profile gives a height per template copy. The number of template copies of each
allele is then counted from the contributor's share of the template, reduced by degradation, so an allele can drop
out (dotted). (C) The contributors are summed (stacked peaks). Stutter is emitted from the summed parent peaks; then
come the noise floor, drop-in as one non-contributing panel donor, the pull-up filter of the analysis software and the
analytical threshold. (D) Labels: the donor set, the NoC, and each donor's share of each peak; a stutter peak is
assigned to the donors of its parent, and noise, drop-in and pull-up to the background. (E) Twin test: each real test
mixture is regenerated from its design and compared with the real profile on peak statistics and on the output of one
fixed model. The ceiling is the agreement between two injections of the same PCR product.

**Fig. 3. Donor-indexed network.** (A) Each peak becomes a token of eight fields; the token holds no panel information.
(B) Peaks are split by how many panel donors carry their allele: none (removed), one (private set) or two or more
(shared set). One set encoder (two induced set-attention blocks, ISAB, with sigmoid attention to the inducing points)
encodes both sets, and the results are summed into peak embeddings. (C) The attribution head splits each peak between
the 45 panel donors and the background; during training it is supervised by the generator's per-peak donor shares.
(D) One slot per panel donor; three rounds of slot attention, guided by the attribution, give each slot a logit
*z*<sub>c</sub> and presence *p*<sub>c</sub> = σ(*z*<sub>c</sub>). During training the presences are fitted to the
true donor set and their sum to the true NoC.

**Fig. 4. Training-free decoding.** (A) Inputs read by the decoding steps. (B) D1: each donor's presence is corrected.
It is lowered when one peak carries most of it (gradient × input) while the donor's other alleles, which the laws say
should stand at that level, are absent (the example: donor D02, anchored on allele 29). It is raised when the donor
fits jointly with the major donors. The count is *k̂* = round(Σ<sub>c</sub> *p′*<sub>c</sub>). (C) D2 ranks the donors
by the corrected presences pooled with EM mixture proportions. D3 then adds, one at a time, the donor that explains
the most new peak height, until *k̂* donors are chosen. (D) A sample is flagged as holding a donor outside the panel
when its summed one-sided panel-fit score exceeds the 95th percentile of the validation scores. Every parameter is
chosen on validation data (real single-source profiles and in-silico mixtures).

**Fig. A.1. Calibration of the generator.** Base laws are measured directly on single-source training profiles. Eight
increments follow in a fixed order. Each is fitted on the gap that remains between the real profiles and their twins
(each regenerated from its own design) under every law calibrated before it. Refitted for every fold on that fold's
training profiles.

To check against the code before submission: the N0 single-logit presence (`ADA`), softmax slot attention (`SINK`) and
the D1–D3 mapping. The N0 flags live in the Kaggle code, not in `code/` on main, which still has the separate gate head,
Sinkhorn and Gumbel noise.
