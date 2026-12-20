# Bit-Level Verified Reversible Solinas Arithmetic & Full 256-Bit `secp256k1` Quantum EC Artifact

[![CI](https://github.com/enessubass/secp256k1-quantum-solinas-regev/actions/workflows/ci.yml/badge.svg)](https://github.com/enessubass/secp256k1-quantum-solinas-regev/actions/workflows/ci.yml) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25451004.svg)](https://doi.org/10.5281/zenodo.25451004) ![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg) ![OpenQASM](https://img.shields.io/badge/OpenQASM-2.0%20%26%203.0-blueviolet.svg) ![Ancilla Dirty](https://img.shields.io/badge/Ancilla%20Dirty-0%20(100%25%20Garbage--Free)-brightgreen.svg) ![C11](https://img.shields.io/badge/Simulator-C11%20Bit--Sliced-orange.svg)

**Author:** [Enes Subas](https://github.com/enessubass) · **DOI:** [`10.5281/zenodo.25451004`](https://doi.org/10.5281/zenodo.25451004) · **Paper:** [`paper.pdf`](paper/paper.pdf) / [`paper.tex`](paper/paper.tex) · **License:** [MIT](LICENSE)


This standalone, MIT-licensed artifact accompanies the paper:

> **Bit-Level Verified Reversible Solinas Arithmetic, Hexagonal $\mu_6$-QROM, and Full 256-Bit Elliptic Curve Point Addition for Quantum Cryptanalysis of `secp256k1`: From Single-Key Shor to Multi-Target GLV-Solinas-Regev**

Every arithmetic, QROM, and full 256-bit Jacobian elliptic-curve circuit is synthesized as a concrete gate list over `{X, CNOT, CCX, AND, AND†}` (Gidney 2018 temporary logical-AND library), bit-sliced simulated in C11 on real 256-bit `secp256k1` curve points with strict precondition checks (`target == 0` on every `AND`, `target == c1 & c2` on every `AND†`, and `ancilla_dirty == 0` at circuit exit), exported to OpenQASM 2.0/3.0, and independently parsed with zero gate discrepancy.

---

## Repository Layout

```text
artifact/
├── fast_gate_sim.c               # C11 64-bit packed GateBuf, bit-sliced simulator & DAG depth engine
├── ec_reversible_circuit.py      # 256-bit Solinas MODMUL/MODSQR, Montgomery opt-SQR, EC_MIXED_ADD_JACOBIAN_256
├── qasm_exporter.py              # OpenQASM 2.0/3.0 exporter + recursive parser & QASM bit-level verifier
├── batch_quantum_regev.py        # Multi-target (M = 1 -> 10^6) surface-code optimizer (p = 1e-3, 1e-4)
├── verify_artifact.py            # Single-command end-to-end verification & metrics.json generator
├── qasm_exports/
│   ├── solinas_modmul_w16.qasm          # OpenQASM 2.0 (117 KB, 5,932 gates, p16 = 65521)
│   ├── qrom_mu6_tau_naf_22.qasm         # OpenQASM 2.0 (102 KB, 5,846 gates, 22-entry mu_6 QROM)
│   └── ec_mixed_add_jacobian_256.qasm   # Hierarchical OpenQASM 3.0 (7.36 MB, 21,622,196 expanded gates)
├── LICENSE                       # MIT License
└── README.md
```

---

## Prerequisites

- **Python 3.10+** (standard library only — no third-party Python packages required!)
- **C11 compiler** (`clang` or `gcc`, auto-invoked on first run; tested with Apple Clang `-O3 -mcpu=apple-m1` and GCC `-O3`)

---

## Quick Start (One-Command End-to-End Verification)

```bash
python3 verify_artifact.py
```

Or compile the C11 simulator explicitly first:

```bash
# macOS (Apple Silicon)
/usr/bin/clang -O3 -mcpu=apple-m1 -shared -fPIC fast_gate_sim.c -o libfast_gate_sim.dylib

# Linux (x86_64 / arm64)
cc -O3 -shared -fPIC fast_gate_sim.c -o libfast_gate_sim.so

# Run full verification (~20 seconds)
python3 verify_artifact.py
```

---

## Verified Headline Results

| Synthesized 256-Bit Reversible Circuit | Qubits (I/O + Anc) | `AND` (`= CCZ`) | `Gidney-T` | Total Gates | `T-Depth` | `Reaction Depth` | Verification (`ancilla_dirty`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `SOLINAS_MODMUL_256` | 1,792 (768 + 1,024) | 266,168 | 1,064,672 | 1,337,444 | 135,854 | 271,704 | 128/128 (`0`) |
| `SOLINAS_MODSQR_256` | 1,534 (512 + 1,022) | 135,605 | 542,420 | 685,148 | 71,081 | 142,100 | 128/128 (`0`) |
| `MONTGOMERY_MODMUL_256` (generic) | 1,796 (768 + 1,028) | 394,494 | 1,577,976 | 2,168,080 | 263,679 | 527,358 | 128/128 (`0`) |
| `MONTGOMERY_MODSQR_256` (opt. REDC) | 1,797 (512 + 1,285) | 263,933 | 1,055,732 | 1,518,854 | 199,418 | 398,832 | 128/128 (`0`) |
| **`EC_MIXED_ADD_JACOBIAN_256` (Solinas)** | **5,120** (2,048 + 3,072) | **4,292,204** | **17,168,816** | **21,622,196** | **2,210,977** | **4,421,514** | **32/32 + 7/7 chain (`0`)** |
| `cEC_MIXED_ADD_JACOBIAN_256` (Solinas) | 5,889 (2,049 + 3,840) | 4,841,592 | 19,366,368 | 24,408,596 | 2,500,235 | 4,999,903 | 32/32 `ctrl=0/1` (`0`) |
| `EC_MIXED_ADD_JACOBIAN_256` (Mont. Opt-SQR) | 5,381 (2,048 + 3,333) | 6,730,410 | 26,921,640 | 45,726,688 | 4,642,724 | 9,285,408 | 32/32 (`0`) |
| `EC_MIXED_ADD_JACOBIAN_256` (Mont. 19M) | 5,380 (2,048 + 3,332) | 7,513,776 | 30,055,104 | 49,625,116 | 5,028,291 | 10,056,566 | 32/32 (`0`) |

### OpenQASM 2.0 / 3.0 Exports

- `qasm_exports/solinas_modmul_w16.qasm` — OpenQASM 2.0, 117 KB, 112 qubits, 5,932 gates (`1,150` AND), 256/256 QASM bit-simulation passed (`dirty = 0`).
- `qasm_exports/qrom_mu6_tau_naf_22.qasm` — OpenQASM 2.0, 102 KB, 522 qubits, 5,846 gates (`22` AND), all 32/32 addresses verified (`dirty = 0`).
- `qasm_exports/ec_mixed_add_jacobian_256.qasm` — Hierarchical OpenQASM 3.0, 7.36 MB, 99,069 lines, 5,120 qubits, 25 `gate` definitions, expanding recursively to **exactly `21,622,196` gates** (`4,292,204` AND, `4,292,204` AND†, `12,962,769` CNOT, `75,019` X) with **zero discrepancy** against the synthesizer.

---

## License

Released under the [MIT License](LICENSE).

---

## Citation

If you use this artifact or build upon these results, please cite:

```bibtex
@misc{subas2026quantumsecp256k1,
  author       = {Enes Subas},
  title        = {Bit-Level Verified Reversible {Solinas} Arithmetic, Hexagonal {$\mu_6$-QROM}, and Full 256-Bit Elliptic Curve Point Addition for Quantum Cryptanalysis of {secp256k1}},
  year         = {2026},
  howpublished = {GitHub Repository and Preprint},
  url          = {https://github.com/enessubass/secp256k1-quantum-solinas-regev}
}
```
