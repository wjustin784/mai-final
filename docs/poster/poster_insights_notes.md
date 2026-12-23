# Insight-led poster copy

`poster_insights.tex` is a separate A0 portrait alternative to `poster.tex`.
The teammate's original is unchanged. The new version uses the existing
`figures/fig3_sound_vs_lucky.png`; it does not change plots, results, or labels.

Build from the repository root:

```sh
cd docs/poster
pdflatex -interaction=nonstopmode -halt-on-error poster_insights.tex
```

The organization follows the question “What does each method fix, and what does
it break?” PAI is the central result: local answer improvements do not translate
into more sound explanations, and the supplied-facts experiment exposes a cost
to using correct textual evidence. VCD and VTI have their own evidence and
limitations, rather than being treated as interchangeable negative results.

Evidence and wording decisions:

- [Partial observations](../partial_observations.md): method-specific subtype counts,
  sound-filtered counts, and the VTI bar-chart example. These are exploratory
  descriptions of answer-flip pairs, not subtype error rates or causal findings.
- [Results summary](../results_summary.md), sections 4b–4d: the 667 flip pairs, all
  correct-response soundness counts, and the 222-question supplied-facts test.
  The 123/667 figure comes from Claude's flip judgments; the chart and PAI's
  16-to-10 sound count come from Decision's judgments of all correct responses.
  These scopes are different and should not be combined into one estimate.
- [Implementation audit](../intervention_audit.md): the methods are Qwen adaptations,
  rather than exact reproductions with universal “authors' default settings.”
  In particular, VTI has material calibration and pooling changes. This audit
  is locally ignored by Git; retain its caveats if sharing the poster alone.
- [GQA](../gqa.md): only the separate 600-question accuracy check is used; the
  original three-benchmark diagnostic labels do not cover GQA. VTI's adjusted
  p-value uses the documented family of 12 accuracy comparisons.
- `facts/facts_all.json` and
  `results_facts_all/mathvision/pai.jsonl`: the displayed MathVision 785 quotes
  were checked directly against the stored fact and generated response.

The poster deliberately avoids calling every unsound correct response “luck”
or claiming that the model internally guessed. It also presents PAI's possible
attention/guidance explanation as an untested mechanism. Low textual overlap
is supporting evidence, not a semantic test of whether facts were used.

No new inference, external judging, or model experiments were run for this copy.
