# Experiment Report Template (`EXP-XXX`)

- **Unit**: `TXX_track/NNN_unit_name`
- **Date**: `YYYY-MM-DD`
- **Hardware / Runtime**: CPU / GPU model, Python version, PyTorch version, fixed seed
- **Primary Paper Anchor(s)**: Author (Year), *Title*, arXiv:XXXX.XXXXX, Section / Eq.

---

## 1. Falsifiable Hypothesis（可证伪假设）
- **H1**: What exact quantitative behavior does the theory/paper predict?
- **Falsification Criterion**: What observation would refute H1 or expose a hidden assumption?

## 2. Controlled Experimental Setup（受控实验配置）
- Exact model dimensions, hyperparameters, dataset/synthetic generator, and baseline vs treatment diff.

## 3. Raw Quantitative Results（实测数据表与图表）
- Include exact numbers exported to `artifacts/*.json` and figures in `artifacts/*.png`.

## 4. Break-It / Failure Mode Analysis（刻意破坏假设的结果）
- What broke, at what threshold, and why?

## 5. Mistakes, Surprises & Open Questions（踩坑与证伪记录）
- Bugs encountered while implementing from scratch.
- Gaps between micro-scale replication and frontier-scale paper claims.
