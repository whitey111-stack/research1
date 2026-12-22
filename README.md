# Privacy-Preserving Digital Twin Framework for Smart Cities

[![CI](https://github.com/whitey111-stack/research1/actions/workflows/ci.yml/badge.svg)](https://github.com/whitey111-stack/research1/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Python research implementation of a hybrid privacy-preserving framework for smart-city digital twin pipelines, combining:

- **Differential Privacy (DP)** via TensorFlow Privacy
- **Federated Learning (FL)** across distributed city/edge clients
- **Secure Multi-Party Computation (SMPC)** and asymmetric cryptography primitives
- End-to-end experimental evaluation and visualization across multi-city datasets (NYC, Santander, London)

## Quick Start

```bash
git clone https://github.com/whitey111-stack/research1.git
cd research1

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python digital_twin_privacy.py
```

> **Note:** Downloading external Kaggle datasets requires a configured `~/.kaggle/kaggle.json` API token.

## Repository Structure

```text
├── digital_twin_privacy.py    # Core DigitalTwinFramework implementation & experiment runner
├── requirements.txt           # Python dependencies
├── .github/workflows/ci.yml   # Syntax and static check workflow
└── LICENSE                    # Apache License 2.0
```

## License

Licensed under the [Apache License 2.0](LICENSE).
