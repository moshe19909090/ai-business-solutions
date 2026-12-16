# Migration / Recovery Guide — ai-business-solutions

Written 2026-12-16 when moving from the old MacBook Air to a new MacBook Pro. No secrets are in this file.

## 1. Repo and branches (all pushed to GitHub, verified against `git ls-remote`)
Repo: https://github.com/moshe19909090/ai-business-solutions

| Branch | Commit | Notes |
|---|---|---|
| `ml/mvp` | tip (code = `173bcac`; later commits only add this file) | **Latest work.** Completed demo: OpenAI extraction, FastAPI, UI, datasets, docs. Contains every other branch below. |
| `main` | `1a5bd22` | Original stable branch (not merged with MVP; deliberately left alone). |
| `ml/contracts` | `ff942a1` | Phase 5 shared contracts |
| `ml/integration` | `63d2ff2` | Multilingual validation/reporting integration |
| `ml/i18n-core` | `22979bf`, `ml/qa` `8673ada`, `ml/report-ux` `75ebd04`, `ml/rules` `13d22b9` | Feature branches, all ancestors of `ml/mvp` (kept for history) |

## 2. Layout on the old Mac (you do not need to copy it exactly)
- `~/Desktop/repos/ai-business-solutions` — main checkout (`ml/contracts`)
- `~/Desktop/repos/abs-worktrees/<name>` — one worktree per branch; `mvp` was the active one.
Project code: `solutions/bookkeeping-assistant`.
On the new Mac, one worktree is enough: clone, then `git checkout ml/mvp`.

## 3. Prerequisites (macOS)
```bash
xcode-select --install
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install git gh uv openssl
gh auth login
uv python install 3.12
```

## 4. Clone and run
```bash
mkdir -p ~/Desktop/repos && cd ~/Desktop/repos
git clone https://github.com/moshe19909090/ai-business-solutions.git
cd ai-business-solutions && git checkout ml/mvp
cd solutions/bookkeeping-assistant
uv sync
cp .env.example .env     # or restore the real one from the backup (section 5)
uv run uvicorn bookkeeping_assistant.api:create_app_from_env --factory --port 8000
# open http://localhost:8000
```
Default `EXTRACTOR=fake` works offline with no key.

## 5. Restore the encrypted backup
Files: `~/Desktop/migration-backup-ai-business-solutions/abs-migration-backup.tgz.enc` (+ `payload.sha256`).
The password is in `~/.ssh/abs-migration-backup.pass` on the old Mac. Transfer both **separately** (e.g. AirDrop the file; move the password via a password manager). Neither is on GitHub.
```bash
openssl enc -d -aes-256-cbc -pbkdf2 -iter 600000 -in abs-migration-backup.tgz.enc -pass file:./abs-migration-backup.pass -out payload.tgz
shasum -a 256 payload.tgz        # must equal payload.sha256
mkdir restore && tar xzf payload.tgz -C restore
```
Contents:
- `repo/bookkeeping-assistant.env` → copy to `<repo>/solutions/bookkeeping-assistant/.env`
- `repo/all-branches.bundle` → offline fallback: `git clone all-branches.bundle x`
- `claude/projects/*` and `claude/settings.json`; `codex/*` (see 6)

## 6. Claude Code and Codex
Claude Code: install it, log in, then copy the session folders. Claude names project folders after the path, so rename them if the new path differs from `/Users/mosheoz/Desktop/repos/...` (the username may differ too):
```bash
cp -R restore/claude/projects/* ~/.claude/projects/
# merge settings by hand; do not blindly overwrite ~/.claude/settings.json
```
Codex: log in fresh (auth was NOT backed up). Copy `restore/codex/sessions/*` into `~/.codex/sessions/`; compare `config.toml` and `AGENTS.md` with the new ones before merging.
There are no project-level CLAUDE.md or AGENTS.md files in the repo.

## 7. OpenAI / `.env`
`.env` is git-ignored. Needed values: `EXTRACTOR=openai`, `OPENAI_API_KEY`, `OPENAI_MODEL` (plan: `gpt-5.4-mini`; fallback/baseline `gpt-4o-mini`), optional `OPENAI_REASONING_EFFORT=low` (reasoning models only). Prefer creating a new key on the OpenAI dashboard and revoking the old one after the migration. Never commit `.env`.

## 8. Verified state (old Mac, 2026-12-16, `ml/mvp` code at `173bcac`)
`uv run pytest -q`: 1573 passed, 5 skipped (live tests need a key). `ruff check`: clean. `mypy src tests`: clean (strict).
Limitations: live OpenAI extraction on real receipts has **not been measured**; no auth or persistence (in-memory reviews); the demo is for synthetic or consented data only.

## 9. Next task
Run the live OpenAI smoke test and record the result:
```bash
cd solutions/bookkeeping-assistant
RUN_LIVE_TESTS=1 OPENAI_API_KEY=... OPENAI_MODEL=gpt-5.4-mini uv run pytest tests/live -m live
```
Then try the UI in `EXTRACTOR=openai` mode on the demo datasets (USD/English and ILS/Hebrew), and compare against `gpt-4o-mini`. See `docs/pilot-checklist.md` and `docs/demo-script.md`. Decide afterwards whether `ml/mvp` should merge to `main`. Do not start new features before this check.

## 10. Checklist for the new Mac
- [ ] `git branch -r` shows 8 branches; `git log --oneline -3 ml/mvp` includes `173bcac`
- [ ] `uv sync && uv run pytest -q` → 1573 passed, 5 skipped
- [ ] `ruff check .` and `mypy src tests` are clean
- [ ] App starts and the offline demo set runs at http://localhost:8000
- [ ] `.env` restored and the live smoke test run
- [ ] Claude Code / Codex sessions visible
- [ ] Only then wipe the old Mac
