# Privacy-Preserving Digital Twin Framework for Smart Cities

[![CI](https://github.com/whitey111-stack/research1/actions/workflows/ci.yml/badge.svg)](https://github.com/whitey111-stack/research1/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Open-source Python research implementation of a multilayered privacy-preserving digital twin framework for smart-city telemetry, combining **Differential Privacy (DP)**, **Federated Learning (FL)**, and **Secure Multi-Party Computation (SMPC)** with automated utility, computational overhead, and attack-resistance evaluation.

## Pipeline Architecture

```mermaid
flowchart LR
    Data["Multi-City Datasets (NYC, SmartSantander, London)"] --> Prep["Preprocessing & Normalization"]
    Prep --> DP["Differential Privacy (epsilon=2.1, delta=1e-5)"]
    Prep --> FL["Federated Learning (5 Distributed Clients)"]
    Prep --> SMPC["SMPC & RSA Cryptographic Primitives (3 Parties)"]
    DP --> Eval["Evaluation Suite (Privacy, Utility, Overhead, Attack Resistance)"]
    FL --> Eval
    SMPC --> Eval
    Eval --> Out["Figures & Structured Experimental Reports"]
```

## Key Capabilities

- **Differential Privacy (DP)**: Noise calibration and privacy-budget tracking (`dp_epsilon=2.1`, `dp_delta=1e-5`, `dp_sensitivity=1.0`) via TensorFlow Privacy.
- **Federated Learning (FL)**: Distributed edge/city client training (`fl_num_clients=5`, `fl_local_epochs=2`, `fl_batch_size=32`).
- **Secure Multi-Party Computation (SMPC)**: Multi-party aggregation (`smpc_num_parties=3`) paired with asymmetric RSA cryptographic primitives (`cryptography`).
- **Multi-City Evaluation & Fallback Mode**: Targets three urban datasets (NYC Open Data transportation feeds, SmartSantander IoT sensors, and London Air Quality Network) with automatic synthetic fallback generation (`_generate_simulated_data`) when external dataset credentials are unavailable.
- **Security & Utility Benchmarking**: Automated evaluation covering privacy protection metrics, predictive data utility, computational overhead, and adversarial attack-resistance testing.

## Default Experimental Parameters

| Parameter | Default Value | Component |
| --- | --- | --- |
| `dp_epsilon` | `2.1` | Differential Privacy |
| `dp_delta` | `1e-5` | Differential Privacy |
| `dp_sensitivity` | `1.0` | Differential Privacy |
| `fl_num_clients` | `5` | Federated Learning |
| `fl_local_epochs` | `2` | Federated Learning |
| `fl_batch_size` | `32` | Federated Learning |
| `smpc_num_parties` | `3` | Secure Multi-Party Computation |

## Quick Start

```bash
git clone https://github.com/whitey111-stack/research1.git
cd research1

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

python digital_twin_privacy.py
```

> **Dataset Note:** Downloading external Kaggle datasets requires a configured `~/.kaggle/kaggle.json` API token. When external downloads are unavailable, the framework falls back to its built-in simulated multi-city dataset generator.

## Running Verification Checks

```bash
python -m py_compile digital_twin_privacy.py
python -m unittest discover -s tests -v
```

## Repository Structure

```text
├── digital_twin_privacy.py           # Core DigitalTwinFramework implementation & experiment runner
├── tests/
│   └── test_framework_structure.py   # Static & structural regression tests
├── pyproject.toml                    # Python project metadata
├── requirements.txt                  # Python dependencies
├── .github/workflows/ci.yml          # Syntax & test verification workflow
├── CONTRIBUTING.md                   # Contribution workflow
├── SECURITY.md                       # Vulnerability reporting policy
├── CODE_OF_CONDUCT.md                # Community standards
├── NOTICE                            # Apache-2.0 attribution notice
└── LICENSE                           # Apache License 2.0
```

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) before opening a pull request.
- Report security vulnerabilities privately following [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE) — see [NOTICE](NOTICE) for attribution details.
