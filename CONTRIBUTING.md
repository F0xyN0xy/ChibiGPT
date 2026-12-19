# Contributing

Thanks for considering a contribution to ChibiGPT.

## Before opening a change

- Search existing issues and pull requests to avoid duplicate work.
- Keep changes focused and explain the educational or practical reason for them.
- Add or update tests for behavior changes.
- Run `python -m pytest -q` before submitting when possible.
- Do not commit `.venv/`, raw or processed datasets, tokenizer artifacts, checkpoints,
  credentials, or personal data.

## Training-data contributions

Do not submit a text merely because it is available online. Verify the exact work and edition's
reuse status, preserve any required attribution or ShareAlike terms, and add a complete entry
to `Sources.md`. When rights are uncertain, leave the text out and explain the uncertainty.

## Code contributions

- Prefer readable, typed, small changes.
- Keep the project dependency-light.
- Document new commands and configuration options.
- Never add secrets or disable security checks to make tests pass.

By submitting a contribution, you confirm that you have the right to contribute it under the
repository's applicable terms. This does not change the license of third-party training data.
