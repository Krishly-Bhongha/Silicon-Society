# Silicon Society

A closed computational world where ~50 agents with their own neural networks survive by
turning (laptop-coupled) energy into compute, paying the real FLOPs their brains use.
Research question: how do intelligence, cooperation, competition and economic organization
emerge when computation itself is scarce?

Design: `IMPLEMENTATION_HANDOFF.md`. Decision status: `DESIGN_STATUS.md`.

## Setup (Windows, PowerShell)

Requires Python 3.11+ and Visual Studio Build Tools 2022 (C++ workload).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install scikit-build-core nanobind cmake ninja
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50-series needs cu128+
pip install -e ".[dev,sensors]" --no-build-isolation
```

Always activate the venv first: editing a `.cpp` file triggers an automatic rebuild on the next
`import silsoc`, and that rebuild needs the venv's `cmake` on PATH.

## Checks

```powershell
python -m pytest -q              # all tests
python scripts/check_cuda.py     # GPU sanity check
```
