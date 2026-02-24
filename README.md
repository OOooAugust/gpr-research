# GPR Research Package

Gaussian Process Regression toolkit: profile likelihood, Phi-root estimation, Hessian analysis, and model selection for the fBM kernel under (ρ, θ) parameterisation.

## Setup

### Option A – Conda (recommended)
```bash
conda env create -f environment.yml
conda activate gpr-research
pip install -e ".[dev]"
```

### Option B – pip
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Usage
```python
from gpr_research import kernels, data, likelihood, phi_roots, model_selection, plotting
```

## Tests
```bash
pytest tests/ -v
```
