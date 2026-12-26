## Summary

<!-- Briefly describe what this PR changes and why. -->

## Type of Change

- [ ] Core architecture (`klm/`)
- [ ] Experiment / benchmark (`experiments/`)
- [ ] Tests (`tests/`)
- [ ] Documentation / reports (`docs/`, `README.md`)
- [ ] CI / tooling (`.github/`, `pyproject.toml`)

## Verification Checklist

- [ ] `ruff check klm experiments tests` passes with zero warnings
- [ ] `pytest -v` passes all unit tests (including strict causality & physics invariants)
- [ ] `python -c "import yaml; yaml.safe_load(open('.github/workflows/ci.yml'))"` passes (if CI modified)
- [ ] Parameter counts and splits are apples-to-apples with baselines (if benchmark modified)
- [ ] Relevant docs (`README.md`, `docs/`, `CHANGELOG.md`) updated

## Benchmark Evidence (Optional)

| Metric | Before | After | Baseline |
| :--- | :---: | :---: | :---: |
| | | | |
