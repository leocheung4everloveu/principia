# Security Policy

## Scope

`principia` is a numerical research library and deterministic paper-replication suite. Security reports are relevant for:

- Unsafe deserialization or command injection in `principia.cli` or artifact loaders.
- Supply-chain issues in packaging or CI workflows.
- Reproducible numerical integrity bugs that silently invalidate evaluation or verification primitives (e.g., `wilson_ci`, `unbiased_pass_at_k`, `mcnemar_z_test`, `fp32_to_bf16_rne`).

## Reporting a Vulnerability

Please do not disclose security vulnerabilities in public issues before triage.
Open a GitHub Security Advisory under the repository's **Security** tab with:

1. Affected version, module, and exact reproduction command.
2. Minimal input or test case demonstrating the defect.
3. Suggested mitigation or patch, if available.

Maintainers aim to acknowledge reports within 72 hours and provide a fix or mitigation plan within 14 days.
