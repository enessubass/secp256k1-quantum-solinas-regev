#!/usr/bin/env python3
"""
Yol 3 — Teslimat 3: Çok-Hedefli (Batch / M Açık Anahtar) Kuantum Regev Kaynak Analizi.

M in {1, 16, 256, 4096, 10^6} adet secp256k1 açık anahtarına (Q_1 = d_1 G, ..., Q_M = d_M G) karşı:
  - Banegas-Bernstein / Jaques-Schanck Çok-Hedefli Shor (Montgomery & Solinas+mu_6)
  - Çok-Hedefli secp256k1 Solinas-Ekerå (b_Q = 32, m = 10)
  - Çok-Hedefli secp256k1 GLV-Solinas-Regev (b = 32, m = 18, 8 paralel ünite)
  - Çok-Hedefli secp256k1 GLV-Solinas-Regev (b = 16, m = 42, 16 paralel ünite)

No-Cloning Uyumlu Fiziksel Mekanizma:
  Her kuantum çalıştırmada B <= M hedef anahtar tek bir ortak taban üstellemesine paketlenir:
      |a, b_1, ..., b_B>|0> -> |a, b_1, ..., b_B>|a*G + sum_{j=1}^B b_j * Q_j>
  Dual kafes QFT'si tek çalıştırmada tüm j = 1..B için aynı k mod n üzerinden b_j * d_j
  faz bilgisini eşzamanlı üretir; Griffiths-Niu semiklasik QFT ile b_j yazmaçları ardışık
  ölçülüp sıfırlandığı için mantıksal kübit sayısı B'den bağımsız (O(1) ek kontrol) kalır.
  Her M için yüzey kodu hata bütçesi (p_err_data <= 0.025, p_err_dist <= 0.025) altında
  fiziksel kübit-saat/anahtar (qubit-hours/key) değerini minimize eden optimal paket
  boyutu B* <= M seçilir.

Tüm kapı sayıları ve mantıksal kübitler doğrudan ec_reversible_circuit.py tarafından
gerçek 256-bit kapı-düzeyinde sentezlenip C11 bit-simülatöründe doğrulanmış değerlerdir!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class FactorySpec:
    name: str
    p_phys: float
    physical_qubits: int
    ccz_time_us: float
    ccz_error: float
    d1: int
    d2: int


def select_ccz_factory(p_phys: float, ccz_per_run: int, dist_err_budget: float = 0.025) -> FactorySpec:
    """Gidney-Fowler (2019) / Gidney-Ekerå (2021) iki-seviyeli CCZ magic-state fabrikaları."""
    if abs(p_phys - 1e-3) < 1e-9:
        candidates = [
            FactorySpec("CCZ(15->1 d1=13, d2=25)", 1e-3, 120_000, 5.5 * 25.0, 3.0e-11, 13, 25),
            FactorySpec("CCZ(15->1 d1=15, d2=27)", 1e-3, 144_000, 5.5 * 27.0, 4.0e-12, 15, 27),
            FactorySpec("CCZ(15->1 d1=15, d2=31)", 1e-3, 186_000, 5.5 * 31.0, 2.0e-13, 15, 31),
            FactorySpec("CCZ(15->1 d1=17, d2=35)", 1e-3, 238_000, 5.5 * 35.0, 1.0e-14, 17, 35),
        ]
    else:  # p_phys = 1e-4
        candidates = [
            FactorySpec("CCZ(15->1 d1=7, d2=13)", 1e-4, 28_000, 5.5 * 13.0, 5.0e-12, 7, 13),
            FactorySpec("CCZ(15->1 d1=7, d2=15)", 1e-4, 36_000, 5.5 * 15.0, 1.0e-13, 7, 15),
            FactorySpec("CCZ(15->1 d1=9, d2=17)", 1e-4, 48_000, 5.5 * 17.0, 2.0e-15, 9, 17),
        ]
    for fac in candidates:
        if ccz_per_run * fac.ccz_error <= dist_err_budget:
            return fac
    return candidates[-1]


def logical_error_per_cycle(d: int, p_phys: float, p_th: float = 1e-2) -> float:
    return 0.1 * ((p_phys / p_th) ** ((d + 1) / 2.0))


def solve_batch_surface_code(
    arch_id: str,
    arch_name: str,
    M_keys: int,
    batch_B: int,
    logical_qubits_per_unit: int,
    parallel_units: int,
    n_G: int,
    n_Q: int,
    runs_m: int,
    ec_ccz: int,
    ec_react: int,
    p_phys: float,
    routing_overhead: float = 1.5,
    cycle_time_us: float = 1.0,
    reaction_time_us: float = 10.0,
    target_data_err: float = 0.025,
    max_single_run_hours: float = 48.0,
) -> Dict[str, Any]:
    """
    Belirli bir (M_keys, batch_B) noktası için öz-tutarlı yüzey kodu mesafesi d,
    fabrika sayısı, fiziksel kübit, tek çalıştırma koherans süresi, toplam duvar-saati
    ve anahtar başına fiziksel kübit-saat (qubit-hours/key) maliyetini hesaplar.
    """
    assert 1 <= batch_B <= M_keys
    # Griffiths-Niu semiklasik QFT ile faz/kontrol ek yükü: birim başına +16 kübit (w<=4 pencere + 1 kontrol)
    logical_qubits = parallel_units * logical_qubits_per_unit + 16 * parallel_units
    tiles_data = math.ceil(routing_overhead * logical_qubits)

    ec_adds_run = n_G + batch_B * n_Q
    if parallel_units == 1:
        ec_depth_run = ec_adds_run
    else:
        ec_depth_run = math.ceil(ec_adds_run / parallel_units) + math.ceil(math.log2(parallel_units))

    ccz_per_run = ec_adds_run * ec_ccz
    react_depth_run = ec_depth_run * ec_react
    t_react_us = react_depth_run * reaction_time_us

    fac = select_ccz_factory(p_phys, ccz_per_run, dist_err_budget=0.025)
    n_fac_sat = max(1, math.ceil((ccz_per_run * fac.ccz_time_us) / max(t_react_us, 1.0)))

    # En düşük fiziksel kübit-saat / anahtar değerini veren geçerli (d, n_fac) noktasını bul
    best: Dict[str, Any] = {}
    num_batches = math.ceil(M_keys / batch_B)

    for d in range(7, 57, 2):
        q_data = tiles_data * 2 * d * d
        eps_l = logical_error_per_cycle(d, p_phys)
        max_cycles = target_data_err / max(tiles_data * eps_l, 1e-35)
        max_t_us = min(max_cycles * cycle_time_us, max_single_run_hours * 3600.0 * 1e6)
        if max_t_us < t_react_us:
            continue

        # Bu d'de geçerli olan en küçük n_fac (zaman kısıtını sağlayan) ve dengeli adaylar
        n_min_valid = max(1, math.ceil((ccz_per_run * fac.ccz_time_us) / max_t_us))
        if n_min_valid > n_fac_sat:
            continue
        max_fac_budget = max(1, int((0.50 * q_data) // fac.physical_qubits))
        cand_set = sorted({n_min_valid, min(n_fac_sat, max(n_min_valid, max_fac_budget)), n_fac_sat})

        for n_fac in cand_set:
            t_dist_us = (ccz_per_run * fac.ccz_time_us) / n_fac
            t_run_us = max(t_dist_us, t_react_us)
            if t_run_us > max_single_run_hours * 3600.0 * 1e6:
                continue
            cycles_run = t_run_us / cycle_time_us
            p_err_data = tiles_data * cycles_run * eps_l
            if p_err_data > target_data_err:
                continue

            p_err_dist = ccz_per_run * fac.ccz_error
            p_succ_run = max(0.01, 1.0 - (p_err_data + p_err_dist))
            q_fac = n_fac * fac.physical_qubits
            q_total = q_data + q_fac

            t_run_s = t_run_us * 1e-6
            t_run_hr = t_run_s / 3600.0
            expected_runs_per_batch = runs_m / p_succ_run
            total_wall_hr_all_M = num_batches * expected_runs_per_batch * t_run_hr
            wall_hr_per_key = total_wall_hr_all_M / M_keys
            wall_min_per_key = wall_hr_per_key * 60.0
            qubit_hours_per_key = q_total * wall_hr_per_key
            megaqubit_hours_per_key = qubit_hours_per_key / 1e6
            ec_adds_per_key = (num_batches * runs_m * ec_adds_run) / M_keys
            ccz_per_key = ec_adds_per_key * ec_ccz

            cand = {
                "arch_id": arch_id,
                "arch_name": arch_name,
                "p_phys": p_phys,
                "M_keys": M_keys,
                "batch_B": batch_B,
                "num_batches": num_batches,
                "logical_qubits": logical_qubits,
                "parallel_units": parallel_units,
                "ec_adds_per_run": ec_adds_run,
                "ec_depth_per_run": ec_depth_run,
                "runs_m": runs_m,
                "ec_adds_per_key": round(ec_adds_per_key, 2),
                "ccz_per_key": int(round(ccz_per_key)),
                "code_distance_d": d,
                "num_factories": n_fac,
                "factory_name": fac.name,
                "total_physical_qubits": q_total,
                "total_physical_qubits_millions": round(q_total / 1e6, 3),
                "bottleneck": "reaction_limited" if t_react_us >= t_dist_us else "distillation_limited",
                "single_run_time_min": round(t_run_s / 60.0, 2),
                "single_run_time_hr": round(t_run_hr, 4),
                "wall_time_per_key_min": round(wall_min_per_key, 3),
                "wall_time_per_key_hr": round(wall_hr_per_key, 4),
                "total_wall_time_all_M_hr": round(total_wall_hr_all_M, 2),
                "total_wall_time_all_M_days": round(total_wall_hr_all_M / 24.0, 2),
                "megaqubit_hours_per_key": round(megaqubit_hours_per_key, 4),
                "p_err_data_run": round(p_err_data, 6),
                "p_err_dist_run": round(p_err_dist, 6),
                "p_succ_run": round(p_succ_run, 5),
            }
            if not best or cand["megaqubit_hours_per_key"] < best["megaqubit_hours_per_key"]:
                best = cand
        if best and d >= best["code_distance_d"] + 4:
            break

    return best


def optimize_batch_for_M(
    arch_spec: Dict[str, Any],
    M_keys: int,
    p_phys: float,
    max_single_run_hours: float = 24.0,
) -> Dict[str, Any]:
    """
    Verilen M adet açık anahtar için B in {1, 2, 4, 8, ..., min(M, 4096)} adayları arasından
    fiziksel kübit-saat/anahtar (megaqubit_hours_per_key) metriğini minimize eden optimal
    paket boyutu B*'yi seçer.
    """
    candidates_B: List[int] = [1]
    b = 2
    while b <= min(M_keys, 4096):
        candidates_B.append(b)
        b *= 2
    if M_keys <= 4096 and M_keys not in candidates_B:
        candidates_B.append(M_keys)
    # Ara değerleri de ekle (ör. 12, 24, 48, 96, 192, 384)
    for extra in (3, 6, 12, 24, 48, 96, 192, 384, 768, 1536):
        if extra <= M_keys and extra not in candidates_B:
            candidates_B.append(extra)
    candidates_B.sort()

    best_sol: Dict[str, Any] = {}
    for B in candidates_B:
        sol = solve_batch_surface_code(
            arch_id=arch_spec["id"],
            arch_name=arch_spec["name"],
            M_keys=M_keys,
            batch_B=B,
            logical_qubits_per_unit=arch_spec["logical_qubits_per_unit"],
            parallel_units=arch_spec["parallel_units"],
            n_G=arch_spec["n_G"],
            n_Q=arch_spec["n_Q"],
            runs_m=arch_spec["runs_m"],
            ec_ccz=arch_spec["ec_ccz"],
            ec_react=arch_spec["ec_react"],
            p_phys=p_phys,
            max_single_run_hours=max_single_run_hours,
        )
        if not sol:
            continue
        if not best_sol or sol["megaqubit_hours_per_key"] < best_sol["megaqubit_hours_per_key"]:
            best_sol = sol

    assert best_sol, f"Geçerli çözüm bulunamadı: {arch_spec['id']}, M={M_keys}, p={p_phys}"
    return best_sol


def run_batch_quantum_regev_analysis(circuit_metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    Gerçek sentezlenmiş 256-bit EC_MIXED_ADD_JACOBIAN_256 kapı sayılarıyla
    M in {1, 16, 256, 4096, 10^6} çok-hedefli kaynak analizini üretir.
    """
    m_sol = circuit_metrics["ec_circuits"]["ec_mixed_add_jacobian_256_solinas"]["metrics"]
    m_mont = circuit_metrics["ec_circuits"]["ec_mixed_add_jacobian_256_montgomery_opt_sqr"]["metrics"]

    # Her EC ekleme adımı = 1 × EC_MIXED_ADD_JACOBIAN_256 + 2 × QROM (ileri+geri)
    # w=4 (8 adres) -> 2*7 = 14 CCZ; tau-NAF pm1 (66 adres) -> 2*66 = 132 CCZ
    sol_ec_ccz = m_sol["ccz_count"] + 132
    sol_ec_react = m_sol["reaction_depth"] + 264
    sol_lq = m_sol["total_qubits"]  # 5,120

    mont_ec_ccz = m_mont["ccz_count"] + 14
    mont_ec_react = m_mont["reaction_depth"] + 28
    mont_lq = m_mont["total_qubits"]  # 5,381

    arch_specs: List[Dict[str, Any]] = [
        {
            "id": "batch_shor_mont_w4",
            "name": "Çok-Hedefli Shor (w=4, Montgomery Jacobian)",
            "logical_qubits_per_unit": mont_lq,
            "parallel_units": 1,
            "n_G": 64,
            "n_Q": 64,
            "runs_m": 1,
            "ec_ccz": mont_ec_ccz,
            "ec_react": mont_ec_react,
        },
        {
            "id": "batch_shor_secp_solinas_mu6",
            "name": "Çok-Hedefli secp256k1 Solinas+mu_6 Shor (Jacobian)",
            "logical_qubits_per_unit": sol_lq,
            "parallel_units": 1,
            "n_G": 43,
            "n_Q": 43,
            "runs_m": 1,
            "ec_ccz": sol_ec_ccz,
            "ec_react": sol_ec_react,
        },
        {
            "id": "batch_ekera_secp_solinas_b32",
            "name": "Çok-Hedefli secp256k1 Solinas-Ekerå (b_Q=32, m=10, Seri)",
            "logical_qubits_per_unit": sol_lq,
            "parallel_units": 1,
            "n_G": 43,
            "n_Q": 8,
            "runs_m": 10,
            "ec_ccz": sol_ec_ccz,
            "ec_react": sol_ec_react,
        },
        {
            "id": "batch_regev_secp_glv_solinas_b32",
            "name": "Çok-Hedefli secp256k1 GLV-Solinas-Regev (b=32, m=18, 8 Ünite)",
            "logical_qubits_per_unit": sol_lq,
            "parallel_units": 8,
            "n_G": 63,
            "n_Q": 8,
            "runs_m": 18,
            "ec_ccz": sol_ec_ccz,
            "ec_react": sol_ec_react,
        },
        {
            "id": "batch_regev_secp_glv_solinas_b16",
            "name": "Çok-Hedefli secp256k1 GLV-Solinas-Regev (b=16, m=42, 16 Ünite)",
            "logical_qubits_per_unit": sol_lq,
            "parallel_units": 16,
            "n_G": 75,
            "n_Q": 4,
            "runs_m": 42,
            "ec_ccz": sol_ec_ccz,
            "ec_react": sol_ec_react,
        },
    ]

    M_list = [1, 16, 256, 4096, 1_000_000]
    scenarios: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    amortization_summary: Dict[str, Dict[str, Any]] = {}

    for p_phys, p_tag in ((1e-3, "p1e-3"), (1e-4, "p1e-4")):
        scenarios[p_tag] = {}
        for M in M_list:
            rows = [optimize_batch_for_M(sp, M, p_phys=p_phys, max_single_run_hours=24.0) for sp in arch_specs]
            scenarios[p_tag][f"M_{M}"] = rows

        # M=1 vs M=10^6 amortizasyon oranları (her mimari için)
        m1_map = {r["arch_id"]: r for r in scenarios[p_tag]["M_1"]}
        m1e6_map = {r["arch_id"]: r for r in scenarios[p_tag]["M_1000000"]}
        amort_p: Dict[str, Any] = {}
        for aid in m1_map:
            r1 = m1_map[aid]
            r6 = m1e6_map[aid]
            amort_p[aid] = {
                "M1_megaqubit_hr_per_key": r1["megaqubit_hours_per_key"],
                "M1e6_megaqubit_hr_per_key": r6["megaqubit_hours_per_key"],
                "qubit_hour_reduction_factor": round(
                    r1["megaqubit_hours_per_key"] / max(r6["megaqubit_hours_per_key"], 1e-9), 2
                ),
                "M1_wall_min_per_key": r1["wall_time_per_key_min"],
                "M1e6_wall_min_per_key": r6["wall_time_per_key_min"],
                "wall_time_speedup_factor": round(
                    r1["wall_time_per_key_min"] / max(r6["wall_time_per_key_min"], 1e-9), 2
                ),
                "optimal_B_at_M1e6": r6["batch_B"],
                "single_run_min_at_M1e6": r6["single_run_time_min"],
            }
        amortization_summary[p_tag] = amort_p

    # Ayrıca sabit 100M fiziksel kübit kümesi altında 1,000,000 anahtarı kırma duvar-saati kıyası
    cluster_100M: Dict[str, List[Dict[str, Any]]] = {}
    for p_tag in ("p1e-3", "p1e-4"):
        rows_c = []
        for r in scenarios[p_tag]["M_1000000"]:
            copies = max(1, int(100_000_000 // r["total_physical_qubits"]))
            cluster_days = r["total_wall_time_all_M_days"] / copies
            rows_c.append(
                {
                    "arch_id": r["arch_id"],
                    "single_instance_Mqubits": r["total_physical_qubits_millions"],
                    "parallel_instances_in_100M_qubits": copies,
                    "single_run_coherence_min": r["single_run_time_min"],
                    "megaqubit_hours_per_key": r["megaqubit_hours_per_key"],
                    "wall_time_1M_keys_days_in_100M_cluster": round(cluster_days, 2),
                }
            )
        cluster_100M[p_tag] = rows_c

    return {
        "synthesized_ec_primitives_used": {
            "solinas_jacobian_ccz_plus_qrom": sol_ec_ccz,
            "solinas_jacobian_reaction_depth": sol_ec_react,
            "solinas_jacobian_logical_qubits": sol_lq,
            "montgomery_opt_sqr_jacobian_ccz_plus_qrom": mont_ec_ccz,
            "montgomery_opt_sqr_jacobian_reaction_depth": mont_ec_react,
            "montgomery_opt_sqr_jacobian_logical_qubits": mont_lq,
        },
        "target_counts_M": M_list,
        "scenarios": scenarios,
        "amortization_M1_to_M1e6": amortization_summary,
        "cluster_100M_physical_qubits_1M_keys": cluster_100M,
    }


if __name__ == "__main__":
    import json
    from ec_reversible_circuit import run_yol3_circuit_benchmarks

    circ_res = run_yol3_circuit_benchmarks(num_arith_samples=128, num_ec_pairs=32, chain_len=8)
    batch_res = run_batch_quantum_regev_analysis(circ_res)

    for p_tag in ("p1e-3", "p1e-4"):
        print(f"\n==================== {p_tag} (max T_run = 24 sa) ====================")
        for M in (1, 16, 256, 4096, 1_000_000):
            print(f"\n--- M = {M:,d} açık anahtar ---")
            for r in batch_res["scenarios"][p_tag][f"M_{M}"]:
                print(
                    f"{r['arch_id']:34s} | B*={r['batch_B']:4d} | d={r['code_distance_d']:2d} | "
                    f"Q={r['total_physical_qubits_millions']:6.2f}M (fac={r['num_factories']:3d}) | "
                    f"T_run={r['single_run_time_min']:7.1f} dk | "
                    f"T/key={r['wall_time_per_key_min']:7.2f} dk | "
                    f"MQh/key={r['megaqubit_hours_per_key']:8.3f}"
                )
        print(f"\n--- M=1 -> M=10^6 Amortizasyon ({p_tag}) ---")
        print(json.dumps(batch_res["amortization_M1_to_M1e6"][p_tag], indent=2))
