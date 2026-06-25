# Contributing to resona

Thanks for taking the time to contribute! This project aims to stay small,
typed and well-tested, so the bar for new code is "would I want to maintain
this?".

## Getting set up

```bash
git clone https://github.com/jamesa94/resona
cd resona
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pre-commit install
```

## Before you open a PR

Run the same checks CI runs:

```bash
ruff check .
ruff format --check .
mypy
pytest --cov=resona
```

`pre-commit` runs the lint/format/type hooks automatically on each commit; the
helper scripts in [`scripts/`](scripts/) wrap the commands above.

## Guidelines

- **One concern per PR.** Small, focused changes get reviewed faster.
- **Add a test.** New behaviour needs a test that fails without your change.
- **Type everything.** Public functions carry annotations; `mypy` must pass.
- **Keep the core dependency-light.** Anything beyond `torch`/`numpy` belongs in
  an optional extra (`audio`, `yaml`, ...).
- **Update docs / CHANGELOG** when behaviour changes. New entries go under
  `[Unreleased]`.

## Commit messages

Conventional Commits are encouraged (`feat:`, `fix:`, `docs:`, `refactor:`,
`test:`, `chore:`) but not enforced. Write whatever makes the history readable.

## Reporting bugs

Open an issue using the bug-report template with a minimal reproducer. Security
issues should follow [SECURITY.md](SECURITY.md) instead.

## Code of conduct

Participation is governed by our [Code of Conduct](CODE_OF_CONDUCT.md).
