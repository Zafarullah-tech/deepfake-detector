# Git Workflow

## Branches
| Branch | Purpose |
|---|---|
| `main` | Always working, demo-ready. Protected: changes only via Pull Request. |
| `develop` | Integration branch for finished features. |
| `feature/<area>-<short-desc>` | New work, e.g. `feature/data-face-extractor`, `feature/ui-results-panel` |
| `fix/<short-desc>` | Bug fixes, e.g. `fix/video-no-face-crash` |
| `exp/<short-desc>` | Experiments, e.g. `exp/gru-vs-lstm` |
| `docs/<short-desc>` | Documentation only |

Flow: branch from `develop` -> commit -> open PR into `develop` -> one teammate reviews -> squash-merge.
Merge `develop` into `main` at each milestone (tag e.g. `v0.2.0`).

## Commit messages (Conventional Commits)
`<type>(<scope>): <imperative summary>` - max 72 chars.

Types: `feat`, `fix`, `docs`, `refactor`, `test`, `perf`, `chore`, `exp`.

Examples:
- `feat(data): add MTCNN face extractor with margin support`
- `fix(inference): handle videos with no detectable face`
- `exp(temporal): compare GRU and LSTM on FF++ c23`

## Team rules
- Never commit data, checkpoints, `.env`, or notebooks with large outputs.
- Run `make lint test` before opening a PR.
- Update `CHANGELOG.md` under `[Unreleased]` for every user-visible change.
- Pull `develop` daily; resolve conflicts locally, not in the PR.

## Suggested ownership (3 members)
| Member | Area |
|---|---|
| A | Data pipeline, preprocessing, datasets (`src/data`, `scripts/preprocess.py`) |
| B | Models, training, evaluation, explainability (`src/models`, `src/training`, `src/evaluation`, `src/explainability`) |
| C | Inference, UI, deployment, docs (`src/inference`, `app`, `docker`, `docs`) |
