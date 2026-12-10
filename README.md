# TSE-Φ_N: Endogenous Self-Boundary Emergence in Broadcast-Coupled Integrator Networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25031325.svg)](https://doi.org/10.5281/zenodo.25031325)

Code and data for the paper *"The Illusion of Self and the Hallucination of
the World: Endogenous Self-Boundary Emergence in Broadcast-Coupled
Integrator Networks"* (Yipeng Ma, Independent Researcher).

**Archived release (citable):** concept DOI
[10.5281/zenodo.25031325](https://doi.org/10.5281/zenodo.25031325) —
this version [10.5281/zenodo.25031326](https://doi.org/10.5281/zenodo.25031326).

## Environment

| Requirement | Version |
|---|---|
| Python | ≥ 3.9 |
| numpy | ≥ 1.21 |
| matplotlib | ≥ 3.5 (figures only) |

No other dependencies. Runs on a laptop CPU in under 2 minutes.

## Quick start

```bash
# 1. Single run of v0.2 (golden-triangle config) + ledger + dynamics figure
python3 tse_v02.py

# 2. Statistical scan: 9 (k, β) cells × 30 seeds = 270 runs
python3 tse_multiseed.py        # -> tse_v02_multiseed.csv

# 3. Reproduce all publication figures (300 dpi)
python3 tse_figures.py          # -> tse_fig1/2/3 *.png

# 4. Verify ledger integrity / tamper detection
python3 tse_verify.py tse_ledger_v02.jsonl
```

## File manifest

| File | Role |
|---|---|
| `tse_prototype.py` | v0.1 baseline: 1000 leaky-integrator interfaces, observe→aggregate→broadcast→feedback loop, hash-chain ledger |
| `tse_v02.py` | v0.2: endogenous F2 threshold θ(t), tanh-normalized broadcast, adversarial protocol (far / near / noise bursts) |
| `tse_multiseed.py` | 9×30 = 270-run statistical robustness experiment |
| `tse_figures.py` | Publication figures (Fig 1 dynamics, Fig 2 phase diagram, Fig 3 hallucination) |
| `tse_scan.py` / `tse_verify.py` | v0.1 single-seed scan; ledger hash-chain verifier |
| `tse_v02_multiseed.csv` | All 270-run statistics (mean ± s.d. per metric) |
| `tse_ledger*.jsonl` | Append-only hash-chained event ledgers |
| `tse_paper.tex` / `tse_paper.pdf` | Manuscript (compiled, 7 pages) |

## Key results (N = 30 seeds per cell)

- **Golden triangle** (k ≥ 0.8, β = 0.6): attribution accuracy ≥ 0.999,
  interface survival 100%, hallucination ≤ 3.3%.
- **False-world hallucination** (β = 1.2): 33% ± 10% of internal sensory
  noise misattributed to external forces; accuracy drops to 0.980 ± 0.007.
- **Near-shock capture collapse**: 0.83–0.90 (low β) → 0.23 (β = 1.2) —
  over-integrated networks lose the ability to hesitate precisely where
  hesitation is required.
- **Starvation regime** (β = 0.1): only 47.6% ± 4.3% of interfaces survive.
- **Tamper-evident ledger**: a Δ = 0.01 edit in one of 174 records is
  detected exactly at the modified record.

## Citation

```
Ma, Y. (2026). The Illusion of Self and the Hallucination of the World:
Endogenous Self-Boundary Emergence in Broadcast-Coupled Integrator Networks.
arXiv preprint. (ExperienceOS Project)
```

## License

MIT (code). Manuscript: CC-BY-4.0.
