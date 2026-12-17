# Contributing

Thanks for considering a contribution. DigitalFly is a research prototype, so
reproducibility and honest reporting matter more than feature count.

## Getting started

1. Set up the environment with `.\scripts\setup.ps1`.
2. Run `python tests\ci_static_checks.py`.
3. Run `.\scripts\run.ps1 4` if you have a CUDA GPU and the connectome data.
4. Read [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) before changing
   anything that affects a scientific claim.

## Ground rules

- **Do not edit frozen assets** without a versioned migration. The frozen files are
  hashed as raw bytes by the verification gates; see the "Frozen assets" section of
  the README. A change to one of them is a new experimental version, not a cleanup.
- **Never retune on hold-out seeds.** The seed registry records which seeds were
  used for calibration and which are sealed hold-outs. Preserve that distinction.
- **Separate capability claims from capability boundaries.** If a result does not
  meet a pre-registered gate, document the boundary instead of weakening the gate
  after the fact.
- **Do not commit** `.venv/`, `.venv-vis/`, `data/`, `recordings/`, or large
  experiment payloads. Use a GitHub Release or an external archive for large assets.
- **Do not commit secrets or personal paths.** No tokens, passwords, private keys,
  or local desktop paths.

## Pull requests

- Keep changes focused and explain the evidence you used to validate them.
- For behaviour/simulation changes, include the command(s) run and the full pass/fail
  output of the relevant gates. Many gates are standalone scripts and do not use
  `pytest`.
- For visualization changes, check both the no-anatomy (default) view and the
  anatomy-enabled view.
- For documentation changes, keep the capability boundaries accurate.

## Reporting bugs

Use the issue templates. Include the platform, Python version, GPU/CUDA details,
the exact command, and any relevant gate output. Please do not attach the connectome
data or large recordings; a link and a checksum are better.

## Licensing

By contributing, you agree that your contributions are licensed under the Apache
License 2.0, the same license as the project. Third-party code or data must carry
compatible terms and be documented in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
