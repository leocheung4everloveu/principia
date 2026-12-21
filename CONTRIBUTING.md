# Contributing to Principia

Contributions are welcome across two areas:

1. **Core library primitives (`src/principia/`)**: well-typed, zero-overhead numerical, optimization, and statistical evaluation utilities backed by deterministic unit tests.
2. **Replication units (`tracks/TXX_*/NNN_*/`)**: self-contained paper replications following the verification protocol below.

---

## Verification Protocol for Replication Units

Every replication unit merged into `tracks/` must satisfy six criteria:

1. **Primary Literature Anchor**: Cite primary sources (author, year, arXiv/DOI, section, and equation number). Separate verified literature statements from local empirical measurements and open hypotheses. Do not speculate on undisclosed proprietary weights or serving configurations.
2. **Complete Mathematical Derivation**: State tensor dimensions, units, independence assumptions, and boundary conditions explicitly without skipping intermediate algebraic steps.
3. **Dual-Layer Implementation**:
   - `pure_python_labs.py`: standard-library-only verification of core equations and edge cases.
   - `pytorch_replication.py`: from-scratch PyTorch replication without high-level black-box training wrappers (`Trainer`, `trl`, etc.).
4. **Assumption-Violation Test (Negative Control)**: Include at least one controlled failure experiment demonstrating how the mechanism breaks when a core assumption is violated (e.g., omitted normalization, detached sampling gradient, rank collapse, or systematic verifier bias).
5. **Deterministic Quantitative Artifacts**: Fix random seeds, serialize metrics to `artifacts/*.json`, render plots to `artifacts/*.png`, and ensure all numbers cited in `README.md` match the generated artifacts.
6. **Discrepancy & Limitations Log (`MISTAKES.md`)**: Document implementation bugs encountered during replication, empirical deviations from textbook approximations, and scale limitations.

---

## Development Workflow

```bash
# Editable install with PyTorch, plotting, and test extras
pip install -e ".[all]"

# List available replication units
principia list

# Execute a specific unit (Tier 1 only or full Tier 1 + Tier 2)
principia run T00/001 --tier 1
principia run T00/001 --tier all

# Run the full test suite (core library + all replication tracks)
pytest -v
```

### Pull Request Checklist

- [ ] All unit tests pass locally (`pytest -v`).
- [ ] New replication tests use unique track-prefixed basenames (`test_tXX_NNN.py`) and load local modules via `importlib.util.spec_from_file_location` to prevent cross-unit `sys.modules` collisions.
- [ ] CPU execution uses deterministic seeds and avoids unnecessary multi-threaded BLAS contention on small tensors.
- [ ] `ROADMAP.md`, `README.md`, and `CHANGELOG.md` are updated when adding a new unit or public API.
