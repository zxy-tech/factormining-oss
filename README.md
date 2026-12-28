# factormining-oss

Platform-agnostic quantitative factor research framework featuring:
- **Template IR** (`generation_two/ir/`): separates logical fields, canonical operators, parameters, and window/missing-value/ranking semantics.
- **Local & AlphaLens Modified Adapters** (`generation_two/adapters/`): loads `multifactor-research` Parquet/CSV datasets and evaluates RankIC, ICIR, quantile returns, and long-short tear sheets (auto-delegating to `zxy-alphalens-modify` when installed).
- **Standalone AlphaLens Modified Frontend** (`frontend/alphalens/`): zero-CDN, zero-platform-coupling interactive tear-sheet UI.
- **Versioned Private Plugin Contract** (`generation_two/plugins/`): load private prompts, strategies, and adapters externally with zero reverse dependency.
- **Private Deployment Security** (`generation_two/security/`, `generation_two/infra/`): RBAC token auth, 0600/env credential isolation, profile isolation, and crash recovery checkpoints.

## Quick Start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python frontend/alphalens/build.py --out frontend/alphalens/dist
.venv/bin/python run_server.py --data-dir /path/to/multifactor-research/data
# Open http://127.0.0.1:8765/
```
