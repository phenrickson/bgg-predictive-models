# bgg-predictive-models

Models that predict outcomes for BoardGameGeek games (complexity, ratings, popularity),
plus game embeddings, description (text) embeddings and per-user collection models.
Reads features from the `bgg-data-warehouse` BigQuery project; writes predictions and
embeddings back to `raw.*` landing tables in this project, which the warehouse's
Dataform picks up.

This repo is usually opened in a VS Code workspace alongside `bgg-data-warehouse`,
`bgg-viewer` and `bgg-dash-viewer`. Skills from every folder's `.claude/skills/` load
together. Generic workflow skills defer to the current repo's `CLAUDE.md` for context:
this file is that context for work here.

## Stack and commands

- Python via `uv` (`uv sync`); lint/format with `ruff` (`make lint`, `make format`).
- Tests: `uv run -m pytest tests/` (`make test`). Mock BigQuery and GCS; no network in
  unit tests.
- Two task runners: the **Makefile** drives the game-level models
  (`make hurdle|complexity|rating|users_rated|geek_rating`, `make evaluate`,
  `make finalize`, `make register`), and the **justfile** drives collections
  (`just train|finalize|promote <user>`) and embeddings (`just embed-*`).
- Entry points are modules: `uv run -m src.pipeline.<train|score|evaluate|finalize|register>`.

## Configuration

`config.yaml` is the single source of model and year settings.

- **Time splits** (`years.training`): train ≤ 2022, tune 2023, test 2024. Year-over-year
  evaluation runs over `years.eval` (2018–2024). Scoring covers `years.score` (2025–2030).
- **Finalize** (`make finalize` → [src/pipeline/finalize.py](src/pipeline/finalize.py) →
  `TrainableModel.finalize` in [src/models/outcomes/base.py](src/models/outcomes/base.py))
  refits each game-level model on all data through
  `years.current − years.recent_year_threshold` (2026 − 2 = 2024). It does **not** read
  `test_through`; the two are equal today only by coincidence. An `end_year` within the
  threshold of the current year is clamped back to that cutoff. The year used is saved as
  `final_end_year` in the finalized model's metadata
  ([src/models/experiments.py](src/models/experiments.py)): read that to know what a
  shipped model saw, not `config.yaml` and not the `-v2026` in a registered model's name
  (a build vintage, not a cutoff).
- `collections.finalize_through` is read only by collection models; no game-level code
  uses it. [src/models/finalize_model.py](src/models/finalize_model.py) is an older
  finalize path (cutoff from the system clock, not `years.current`) that the pipeline
  does not call.
- `models.<name>.use_embeddings` means the **description (text) embeddings**
  (`emb_*`, joined in [src/data/loader.py](src/data/loader.py)), not the structural game
  embedding.

## The game-level model chain

Order matters: each stage consumes the one before it.

1. **Hurdle** (logistic): will a game reach enough ratings to matter.
2. **Complexity** (ARD): `predicted_complexity` is an input to every model below and to
   the game embedding. Games without a complexity prediction get no embedding.
3. **Rating** (ARD, games with ≥ 5 ratings) and **users rated** (ARD on `log1p`, all
   games).
4. **Geek rating**: `direct` mode (ARD on features plus sub-model predictions, ≥ 25
   ratings) is live. A Bayesian-average derivation (`prior_rating` 5.5, `prior_weight`
   2000) and a stacking mode also exist.
5. **Game embedding** (`src/models/embeddings/`): PCA over mechanics, categories,
   families, players and numeric features, including `predicted_complexity`.

Code lives in [src/models/outcomes/](src/models/outcomes/) (one `TrainableModel`
subclass per outcome, shared base in `base.py`). Uncertainty comes from sampling the
Bayesian posteriors, chained through complexity, in
[src/models/outcomes/simulation.py](src/models/outcomes/simulation.py).

Refit order after a change: complexity → embedding → outcome models (if they use the
embedding).

## Artifacts and deployment

- Local experiments live in `models/experiments/<model>/`; sync with GCS via
  `make upload-experiments` / `make download-experiments` or `just embed-sync`.
- Registered models live in `gs://bgg-predictive-models/{environment}/models/...` and
  are named in `config.yaml` → `scoring.models`.
- The daily run is [.github/workflows/ml-pipeline.yml](.github/workflows/ml-pipeline.yml),
  triggered by the warehouse (`repository_dispatch: dataform_complete`): text embeddings →
  complexity → scoring → game embeddings → collections.
- **All builds, deploys and infrastructure changes go through GitHub Actions** (the
  Docker build workflows and `terraform.yml`). Never run `gcloud deploy` or
  `terraform apply` locally.

## Working conventions

- Never develop on `main`. Every change is a branch plus a PR; the owner merges.
- Commits and PR titles are conventional and scoped: `type(scope): subject`
  (e.g. `feat(embeddings): …`, `docs(plan): …`). Check `git log` for the scope in use.
- Design work goes brainstorm → spec → plan. Specs and review notes go in
  `docs/superpowers/specs/`, plans in `docs/superpowers/plans/`, and both are committed
  on the feature branch with the implementation, as one PR. (`docs/specs/` and
  `docs/plans/` hold older documents; don't add to them.)
- Ask before running `bq`, `gcloud` or `curl` against live resources.
- Scratch analysis goes in `scratch/` (gitignored).
