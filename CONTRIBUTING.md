# Contributing

Contributions, reproducibility improvements, bug fixes, and privacy-mechanism benchmarks are welcome.

## Development Workflow

1. Fork the repository and create a feature or fix branch from `main`.
2. Run static and unit checks locally before pushing:
   ```bash
   python -m py_compile digital_twin_privacy.py
   python -m unittest discover -s tests -v
   ```
3. Open a pull request describing the change, datasets/assumptions affected, and verification steps.

## Guidelines

- Keep synthetic fallback support intact so contributors without Kaggle credentials can reproduce pipeline runs.
- Do not commit API keys (`kaggle.json`), raw private datasets, or large generated artifacts.
- By contributing, you agree that your contributions are licensed under the Apache License 2.0 ([LICENSE](LICENSE)).
