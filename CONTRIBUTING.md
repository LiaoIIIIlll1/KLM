# Contributing to KLM

Thank you for your interest in contributing to **KLM (Kinematic Language Model)**! This repository treats architectural research with strict scientific and engineering rigor.

## 1. Development Setup

```bash
git clone https://github.com/LiaoIIIIlll1/KLM.git
cd KLM
pip install -e ".[plot,dev]"
```

If you are on Linux CPU-only machines and want smaller PyTorch wheels:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[plot,dev]" --no-deps
pip install numpy matplotlib pytest ruff pyyaml
```

## 2. Scientific & Engineering Standards

Every pull request that modifies `klm/` or `experiments/` must obey five non-negotiable rules:

1. **Strict Causality (Zero Future Leakage)**:
   Any sequence model (`MinimalKLM3D`, `KLMLatentTrajectory`, `ParallelPatchKLM`, `HierarchicalPatchKLM`, or new variants) must pass a future-perturbation test proving that mutating tokens/states at positions $\ge t$ causes `< 1e-5` change in outputs at positions $< t$.
2. **Exact Parameter Parity in Comparisons**:
   New benchmarks comparing KLM against Transformer or MLP baselines must align total parameter budgets (ideally within $\pm 5\%$, or with KLM using fewer parameters) and use identical splits, optimizers, and target tokens.
3. **Zero Validation Leakage**:
   Vocabularies, TF-IDF statistics, SVD bases, and normalization parameters must be fit strictly on the training split.
4. **Deterministic Reproducibility**:
   All experiment scripts must accept `--seed` and `--offline` flags so CI and offline environments can reproduce results cleanly.
5. **No Stray Artifacts in Git**:
   Never commit downloaded corpora (`data/`), generated plots (`*.png`), logs (`*.log`), or checkpoints.

## 3. Quality Checks Before Opening a PR

Run all checks locally before pushing:

```bash
# 1. Validate GitHub Actions YAML
python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"

# 2. Lint with Ruff
ruff check klm experiments tests

# 3. Run unit test suite
pytest -v
```

## 4. Branch & Commit Conventions

- Branch naming: `feat/<topic>`, `fix/<issue>`, `exp/<stage-name>`, `docs/<topic>`
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  - `feat(klm): ...`
  - `fix(physics): ...`
  - `exp(stage2c): ...`
  - `docs: ...`
  - `ci: ...`
  - `test: ...`
