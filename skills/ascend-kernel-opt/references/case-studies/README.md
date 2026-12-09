# Community & Agent-Contributed Operator Case Studies

This directory stores **end-to-end operator optimization post-mortems** beyond the initial 11 operators summarized in [06-case-studies.md](../06-case-studies.md).

Every case study should document **both what worked and what failed (negative results)** so future engineers and AI agents do not waste iterations repeating dead ends.

## How to Contribute a Case Study

1. Copy `_TEMPLATE.md` to `<operator-name-kebab-case>.md`.
2. Include Roofline analysis, PMU snapshots, iteration trajectory (including failed hypotheses!), and final hardware ceiling proximity.
3. Add a row to the table below.

## Case Study Index

| Operator | Category | Dominant Bottleneck | Final Ceiling Proximity | Key Breakthrough | Link |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Core 11 Operators | Mixed (GEMM / Conv / Attn / RNN / Sparse / Fused L3) | All 4 families | `80%–98%` (or `>100%` L2/FP16-pair) | See summary | [06-case-studies.md](../06-case-studies.md) |
| *(Add yours)* | — | — | — | — | Copy `_TEMPLATE.md` |
