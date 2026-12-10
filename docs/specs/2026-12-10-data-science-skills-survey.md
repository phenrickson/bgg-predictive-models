# Survey: general data-science skills (end-of-year model review)

Before writing skills for this repo, we looked at what general data-science and ML
skills already exist. The decision for now: **note them, adopt none yet.** We revisit
once the outcome-model review shows what we actually need a skill to encode.

## Why not adopt now

- The gap that matters for this review (temporal validation, drift, calibration of
  regression prediction intervals) isn't covered properly by any of them. The issues
  raised in the review should shape a skill there, not someone else's priorities.
- Most of what exists is API reference for libraries we already know, not method.
- Every skill in the workspace loads its description into every session. Skills we
  haven't read and vetted add guidance nobody can see the source of.

## What we found

Anthropic's own skills repo ([anthropics/skills](https://github.com/anthropics/skills))
has no data-science skills.

| Skill | Source and licence | What it encodes | Verdict |
|---|---|---|---|
| `results-analysis` | [Galaxy-Dawn/claude-scholar](https://tessl.io/registry/skills/github/Galaxy-Dawn/claude-scholar/results-analysis); licence not shown | Rules for comparing candidates: decide the unit of analysis (folds, seeds, years aren't independent), require CIs and effect sizes, check assumptions, correct for multiple comparisons, block claims the data can't support. | **Revisit first**, once we compare candidates across test years. Check the licence. |
| `pymc` | [K-Dense-AI/scientific-agent-skills](https://github.com/K-Dense-AI/claude-scientific-skills) (MIT repo; skill Apache-2.0) | A Bayesian workflow: prior and posterior predictive checks, R-hat/ESS, PSIS-LOO, stacking pitfalls. | Predictive-check ideas carry over to our ARD posterior sampling; the MCMC parts don't apply. Borrow ideas if needed. |
| `statsmodels` | same repo (BSD-3) | Checklists for residuals, heteroskedasticity, influence; time-series checks. Mostly API. | Low value on its own. |
| `scikit-learn` | same repo (BSD-3) | API reference plus leakage rules (preprocessing inside the pipeline, chronological splits). | Low value; already how this repo works. |
| `senior-data-scientist` | [borghei/Claude-Skills](https://borghei.github.io/Claude-Skills/skills/engineering/senior-data-scientist.html) (MIT + Commons Clause) | Scripts for Brier score, calibration and stability across folds; classification-focused; some listed capabilities aren't implemented. | Ideas only; the licence is restrictive. |
| `senior-data-scientist` | [davila7/claude-code-templates](https://vibehackers.io/claude-code/skills/senior-data-scientist-davila7) (MIT) | Generic boilerplate. | Skip. |

Surveyed 2026-12-10 from the listed pages; the repos' reference files beyond each
`SKILL.md` weren't read.

## If we adopt one later

Copy it into `.claude/skills/` in this repo with its licence and source noted, read it
in full first, and cut what doesn't fit how this repo works.
