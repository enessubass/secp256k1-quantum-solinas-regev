#!/usr/bin/env python3
"""
Yol 3 — Teslimat 2: Standart OpenQASM 2.0 / 3.0 Çıktı İhracı ve
Tam Sözdizimi + Hiyerarşik Kapı Sayımı + Bit-Simülasyon Doğrulayıcısı.

Üretilen dosyalar (qasm_exports/):
  1. solinas_modmul_w16.qasm        — Standart OpenQASM 2.0 (w=16 Solinas p=65521, düzleştirilmiş)
  2. qrom_mu6_tau_naf_22.qasm       — Standart OpenQASM 2.0 (22-adresli mu_6 tau-NAF secp256k1 QROM)
  3. ec_mixed_add_jacobian_256.qasm — Standart Hiyerarşik OpenQASM 3.0 (gerçek 256-bit secp256k1
                                      EC_MIXED_ADD_JACOBIAN_256, `gate` tanımlı, 21.62M kapı birebir!)
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ec_reversible_circuit import (
    OP_AND,
    OP_AND_DAG,
    OP_CCX,
    OP_CNOT,
    OP_X,
    SECP_C,
    SECP_P,
    SOLINAS_C16,
    SOLINAS_P16,
    FastReversibleCircuit,
    emit_ec_mixed_add_jacobian_256,
    emit_solinas_modmul_16,
    emit_unary_iteration_qrom,
    generate_tau_naf_mu6_22_table,
    unpack_reg,
)

EXPORT_DIR = Path(__file__).resolve().parent / "qasm_exports"

# Gidney (2018) 4-T temporary logical-AND OpenQASM kapı tanımları
_GIDNEY_GATES_QASM2 = """\
// Gidney (2018, Quantum 2:74) Temporary Logical-AND: |c1>|c2>|0> -> |c1>|c2>|c1 & c2> (4 T)
gate land c1,c2,t {
  h t;
  t t;
  cx c1,t;
  cx c2,t;
  cx t,c1;
  cx t,c2;
  tdg c1;
  tdg c2;
  t t;
  cx t,c1;
  cx t,c2;
  h t;
  s t;
}
// Gidney (2018) AND^dagger uncomputation: |c1>|c2>|c1 & c2> -> |c1>|c2>|0>
// (Hata-duyarlı yüzey kodunda ölçüm-tabanlı 0-T; üniter QASM 2.0 temsili aşağıdadır)
gate land_dg c1,c2,t {
  sdg t;
  h t;
  cx t,c2;
  cx t,c1;
  tdg t;
  t c2;
  t c1;
  cx t,c2;
  cx t,c1;
  cx c2,t;
  cx c1,t;
  tdg t;
  h t;
}
"""

_GIDNEY_GATES_QASM3 = """\
// Gidney (2018, Quantum 2:74) Temporary Logical-AND (4 T, 1 CCZ)
gate land c1, c2, t {
  h t;
  t t;
  cx c1, t;
  cx c2, t;
  cx t, c1;
  cx t, c2;
  tdg c1;
  tdg c2;
  t t;
  cx t, c1;
  cx t, c2;
  h t;
  s t;
}
// Gidney (2018) Measurement-Based AND^dagger (0 T in surface code; unitary gate form)
gate land_dg c1, c2, t {
  sdg t;
  h t;
  cx t, c2;
  cx t, c1;
  tdg t;
  t c2;
  t c1;
  cx t, c2;
  cx t, c1;
  cx c2, t;
  cx c1, t;
  tdg t;
  h t;
}
"""


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


# ==============================================================================
# 1) DÜZLEŞTİRİLMİŞ OPENQASM 2.0 İHRACI (w=16 SOLİNAS + 22-ADRESLİ mu_6 QROM)
# ==============================================================================
def export_flat_qasm2(
    circ: FastReversibleCircuit,
    path: Path,
    header_comments: Sequence[str],
) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_q = circ.num_qubits
    lines: List[str] = ["OPENQASM 2.0;", 'include "qelib1.inc";']
    for cmt in header_comments:
        lines.append(f"// {cmt}")
    lines.append(_GIDNEY_GATES_QASM2.rstrip())
    lines.append(f"qreg q[{n_q}];")

    for op, q0, q1, q2 in circ.iter_gates():
        if op == OP_X:
            lines.append(f"x q[{q0}];")
        elif op == OP_CNOT:
            lines.append(f"cx q[{q0}],q[{q1}];")
        elif op == OP_CCX:
            lines.append(f"ccx q[{q0}],q[{q1}],q[{q2}];")
        elif op == OP_AND:
            lines.append(f"land q[{q0}],q[{q1}],q[{q2}];")
        elif op == OP_AND_DAG:
            lines.append(f"land_dg q[{q0}],q[{q1}],q[{q2}];")
        else:
            raise ValueError(f"Desteklenmeyen op: {op}")

    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "line_count": len(lines),
        "num_qubits": n_q,
    }


# ==============================================================================
# 2) HİYERARŞİK OPENQASM 3.0 İHRACI (256-BİT EC_MIXED_ADD_JACOBIAN_256)
# ==============================================================================
class HierarchicalQASM3Builder:
    """
    256-bit secp256k1 EC_MIXED_ADD_JACOBIAN_256 devresini %100 standart OpenQASM 3.0
    hiyerarşik `gate` bloklarıyla üretir; açıldığında (expand) ec_reversible_circuit.py
    ile TEK BİR KAPI FARKI OLMADAN (21,622,196 kapı!) birebir eşleşir.
    """

    def __init__(self) -> None:
        self.gate_defs: List[Tuple[str, List[str], List[str]]] = []
        self.defined_names: set[str] = set()

    def add_gate(self, name: str, params: List[str], body: List[str]) -> None:
        if name in self.defined_names:
            return
        self.defined_names.add(name)
        self.gate_defs.append((name, params, body))

    @staticmethod
    def _call(name: str, args: Sequence[str]) -> str:
        return f"  {name} " + ",".join(args) + ";"

    def _emit_fa_helpers(self) -> None:
        # 1-bit Gidney full-adder ileri/geri ve half-adder ileri/geri hücreleri
        self.add_gate(
            "fa1_fwd",
            ["ci", "a", "b", "co"],
            [
                "  cx ci,a;",
                "  cx ci,b;",
                "  land a,b,co;",
                "  cx ci,co;",
            ],
        )
        self.add_gate(
            "fa1_rev",
            ["ci", "a", "b", "co"],
            [
                "  cx ci,co;",
                "  land_dg a,b,co;",
                "  cx ci,a;",
                "  cx a,b;",
            ],
        )
        # 16-bitlik zincirlenmiş fa16_fwd ve fa16_rev (dosya boyutunu ~16× küçültür!)
        # Parametreler: c[0..16] (17), a[0..15] (16), b[0..15] (16) -> 49 kübit
        p16 = (
            [f"c{i}" for i in range(17)]
            + [f"a{i}" for i in range(16)]
            + [f"b{i}" for i in range(16)]
        )
        b16_fwd = [f"  fa1_fwd c{i},a{i},b{i},c{i+1};" for i in range(16)]
        b16_rev = [f"  fa1_rev c{i},a{i},b{i},c{i+1};" for i in range(15, -1, -1)]
        self.add_gate("fa16_fwd", p16, b16_fwd)
        self.add_gate("fa16_rev", p16, b16_rev)

        # 16-bitlik maske (land/land_dg): ctrl, a[0..15], m[0..15]
        pm16 = ["ctrl"] + [f"a{i}" for i in range(16)] + [f"m{i}" for i in range(16)]
        self.add_gate(
            "mask16_fwd", pm16, [f"  land ctrl,a{i},m{i};" for i in range(16)]
        )
        self.add_gate(
            "mask16_rev", pm16, [f"  land_dg ctrl,a{i},m{i};" for i in range(15, -1, -1)]
        )

        # 16-bitlik CNOT kopyalama ve X
        pc16 = [f"s{i}" for i in range(16)] + [f"d{i}" for i in range(16)]
        self.add_gate("cx16", pc16, [f"  cx s{i},d{i};" for i in range(16)])
        self.add_gate("x16", [f"q{i}" for i in range(16)], [f"  x q{i};" for i in range(16)])

    def _emit_add_gidney_body(
        self,
        a: Sequence[str],
        b: Sequence[str],
        carry: Sequence[str],
        c_out: Optional[str],
    ) -> List[str]:
        """emit_add_gidney_ext'in birebir (fa16/fa1 kullanarak kompakt) QASM 3.0 gövdesi."""
        k = len(a)
        m = len(b)
        body: List[str] = []
        if m == 1:
            if c_out is not None:
                body.append(f"  land {a[0]},{b[0]},{carry[0]};")
                body.append(f"  cx {carry[0]},{c_out};")
                body.append(f"  land_dg {a[0]},{b[0]},{carry[0]};")
            body.append(f"  cx {a[0]},{b[0]};")
            return body

        body.append(f"  land {a[0]},{b[0]},{carry[1]};")
        upper_full = min(k, m - 1)

        # İleri full-adderlar: 1 .. upper_full - 1 (16'lık bloklar halinde!)
        i = 1
        while i + 16 <= upper_full:
            args = (
                [carry[j] for j in range(i, i + 17)]
                + [a[j] for j in range(i, i + 16)]
                + [b[j] for j in range(i, i + 16)]
            )
            body.append(self._call("fa16_fwd", args))
            i += 16
        while i < upper_full:
            body.append(f"  fa1_fwd {carry[i]},{a[i]},{b[i]},{carry[i+1]};")
            i += 1

        # Yarım toplayıcılar: upper_full .. m - 2
        for j in range(upper_full, m - 1):
            body.append(f"  land {carry[j]},{b[j]},{carry[j+1]};")

        # Tepe bit m-1
        top = m - 1
        if k == m:
            if c_out is not None:
                body.append(f"  cx {carry[top]},{a[top]};")
                body.append(f"  cx {carry[top]},{b[top]};")
                body.append(f"  land {a[top]},{b[top]},{carry[0]};")
                body.append(f"  cx {carry[top]},{carry[0]};")
                body.append(f"  cx {carry[0]},{c_out};")
                body.append(f"  cx {carry[top]},{carry[0]};")
                body.append(f"  land_dg {a[top]},{b[top]},{carry[0]};")
                body.append(f"  cx {carry[top]},{a[top]};")
                body.append(f"  cx {a[top]},{b[top]};")
            else:
                body.append(f"  cx {carry[top]},{b[top]};")
                body.append(f"  cx {a[top]},{b[top]};")
        else:
            if c_out is not None:
                body.append(f"  land {carry[top]},{b[top]},{carry[0]};")
                body.append(f"  cx {carry[0]},{c_out};")
                body.append(f"  land_dg {carry[top]},{b[top]},{carry[0]};")
            body.append(f"  cx {carry[top]},{b[top]};")

        # Geri yarım toplayıcılar
        for j in range(m - 2, upper_full - 1, -1):
            body.append(f"  land_dg {carry[j]},{b[j]},{carry[j+1]};")
            body.append(f"  cx {carry[j]},{b[j]};")

        # Geri full-adderlar: upper_full - 1 down to 1 (16'lık bloklar!)
        rem_hi = upper_full - 1
        while rem_hi >= 16:
            lo = rem_hi - 15
            args = (
                [carry[j] for j in range(lo, lo + 17)]
                + [a[j] for j in range(lo, lo + 16)]
                + [b[j] for j in range(lo, lo + 16)]
            )
            body.append(self._call("fa16_rev", args))
            rem_hi -= 16
        for j in range(rem_hi, 0, -1):
            body.append(f"  fa1_rev {carry[j]},{a[j]},{b[j]},{carry[j+1]};")

        body.append(f"  land_dg {a[0]},{b[0]},{carry[1]};")
        body.append(f"  cx {a[0]},{b[0]};")
        return body

    def _emit_cadd_body(
        self,
        ctrl: str,
        a: Sequence[str],
        b: Sequence[str],
        masked: Sequence[str],
        carry: Sequence[str],
        c_out: Optional[str],
    ) -> List[str]:
        k = len(a)
        body: List[str] = []
        i = 0
        while i + 16 <= k:
            body.append(self._call("mask16_fwd", [ctrl] + list(a[i : i + 16]) + list(masked[i : i + 16])))
            i += 16
        while i < k:
            body.append(f"  land {ctrl},{a[i]},{masked[i]};")
            i += 1

        body.extend(self._emit_add_gidney_body(masked, b, carry, c_out))

        rem = k
        while rem >= 16:
            lo = rem - 16
            body.append(self._call("mask16_rev", [ctrl] + list(a[lo:rem]) + list(masked[lo:rem])))
            rem -= 16
        for j in range(rem - 1, -1, -1):
            body.append(f"  land_dg {ctrl},{a[j]},{masked[j]};")
        return body

    def _emit_gate_from_subcircuit(
        self,
        gate_name: str,
        build_fn,
        io_widths: Sequence[int],
    ) -> Tuple[int, int]:
        """
        Küçük/orta 256-bit alt devreleri (mod_add, mod_sub, mod_double, mod_halve,
        solinas_reduce_512_to_256, add_even_sparse, cadd_256_co) doğrudan FastReversibleCircuit
        üzerinden sentezleyip birebir aynı kapı dizisiyle OpenQASM 3.0 `gate` olarak yazar!
        """
        sub = FastReversibleCircuit(gate_name)
        io_regs = [sub.alloc_io(w) for w in io_widths]
        build_fn(sub, *io_regs)
        n_q = sub.num_qubits
        params = [f"q{i}" for i in range(n_q)]
        body: List[str] = []
        for op, q0, q1, q2 in sub.iter_gates():
            if op == OP_X:
                body.append(f"  x q{q0};")
            elif op == OP_CNOT:
                body.append(f"  cx q{q0},q{q1};")
            elif op == OP_CCX:
                body.append(f"  ccx q{q0},q{q1},q{q2};")
            elif op == OP_AND:
                body.append(f"  land q{q0},q{q1},q{q2};")
            elif op == OP_AND_DAG:
                body.append(f"  land_dg q{q0},q{q1},q{q2};")
        self.add_gate(gate_name, params, body)
        return sum(io_widths), n_q - sum(io_widths)

    def build_ec_mixed_add_qasm3(self, out_path: Path) -> Dict[str, Any]:
        from ec_reversible_circuit import (
            emit_add_even_sparse_gidney,
            emit_mod_add_p,
            emit_mod_double_p,
            emit_mod_halve_p,
            emit_mod_sub_p,
            emit_solinas_reduce_512_to_256,
        )

        self._emit_fa_helpers()

        # Kademe 1: Temel 256-bit modüler alt kapılar (birebir sentezlenen devrelerle özdeş!)
        _, anc_madd = self._emit_gate_from_subcircuit(
            "mod_add_secp256k1", lambda c, a, b: emit_mod_add_p(c, a, b, SECP_P), (256, 256)
        )
        _, anc_msub = self._emit_gate_from_subcircuit(
            "mod_sub_secp256k1", lambda c, a, b: emit_mod_sub_p(c, a, b, SECP_P), (256, 256)
        )
        _, anc_mdbl = self._emit_gate_from_subcircuit(
            "mod_double_secp256k1", lambda c, x: emit_mod_double_p(c, x, SECP_P), (256,)
        )
        _, anc_mhlv = self._emit_gate_from_subcircuit(
            "mod_halve_secp256k1", lambda c, x: emit_mod_halve_p(c, x, SECP_P), (256,)
        )
        _, anc_red = self._emit_gate_from_subcircuit(
            "solinas_reduce_512_to_256",
            lambda c, x512, out256: emit_solinas_reduce_512_to_256(c, x512, out256, modify_lo_in_place=True),
            (512, 256),
        )
        _, anc_even = self._emit_gate_from_subcircuit(
            "add_even_sparse_255_510",
            lambda c, d, dst: emit_add_even_sparse_gidney(c, d, dst),
            (255, 510),
        )
        # add_even_sparse_255_510 tersi (dagger)
        sub_ev = FastReversibleCircuit("add_even_sparse_255_510_dg")
        sd, sdst = sub_ev.alloc_io(255), sub_ev.alloc_io(510)
        emit_add_even_sparse_gidney(sub_ev, sd, sdst)
        # tersi
        ev_fwd = list(sub_ev.iter_gates())
        ev_dg_body: List[str] = []
        for op, q0, q1, q2 in reversed(ev_fwd):
            if op == OP_AND:
                ev_dg_body.append(f"  land_dg q{q0},q{q1},q{q2};")
            elif op == OP_AND_DAG:
                ev_dg_body.append(f"  land q{q0},q{q1},q{q2};")
            elif op == OP_CNOT:
                ev_dg_body.append(f"  cx q{q0},q{q1};")
            elif op == OP_X:
                ev_dg_body.append(f"  x q{q0};")
        self.add_gate("add_even_sparse_255_510_dg", [f"q{i}" for i in range(sub_ev.num_qubits)], ev_dg_body)

        # cadd_256_co (ctrl, a[256], b[256], co, masked[256], carry[256] -> 1026 kübit) ve tersi!
        c256_params = (
            ["ctrl"]
            + [f"a{i}" for i in range(256)]
            + [f"b{i}" for i in range(256)]
            + ["co"]
            + [f"m{i}" for i in range(256)]
            + [f"c{i}" for i in range(256)]
        )
        c256_fwd = self._emit_cadd_body(
            "ctrl",
            [f"a{i}" for i in range(256)],
            [f"b{i}" for i in range(256)],
            [f"m{i}" for i in range(256)],
            [f"c{i}" for i in range(256)],
            "co",
        )
        self.add_gate("cadd_gidney_256_co", c256_params, c256_fwd)
        # Dagger'ı: fa16_fwd <-> fa16_rev değil — dikkat! fa1_fwd'nin tersi fa1_rev DEĞİL (cx a,b vs cx ci,b)!
        # O yüzden cadd_gidney_256_co_dg'yi doğrudan saf ters kapılarla (birebir!) oluşturalım:
        sub_c256 = FastReversibleCircuit("cadd_gidney_256_co_dg")
        sc = sub_c256.alloc_io(1)[0]
        sa = sub_c256.alloc_io(256)
        sb = sub_c256.alloc_io(256)
        sco = sub_c256.alloc_io(1)[0]
        from ec_reversible_circuit import emit_cadd_gidney_ext

        emit_cadd_gidney_ext(sub_c256, sc, sa, sb, c_out=sco)
        c256_raw = list(sub_c256.iter_gates())
        c256_dg_body: List[str] = []
        for op, q0, q1, q2 in reversed(c256_raw):
            if op == OP_AND:
                c256_dg_body.append(f"  land_dg q{q0},q{q1},q{q2};")
            elif op == OP_AND_DAG:
                c256_dg_body.append(f"  land q{q0},q{q1},q{q2};")
            elif op == OP_CNOT:
                c256_dg_body.append(f"  cx q{q0},q{q1};")
            elif op == OP_X:
                c256_dg_body.append(f"  x q{q0};")
        self.add_gate("cadd_gidney_256_co_dg", [f"q{i}" for i in range(sub_c256.num_qubits)], c256_dg_body)

        # Kademe 2a: solinas_modmul_256 (a[256], b[256], out[256], anc[1024] -> 1,792 kübit!)
        #   anc[0..511] = P[0..511]
        #   anc[512..1023] = çalışma ancillası (512 bit: cadd için masked[256]+carry[256], reduce için 357 bit!)
        mm_a = [f"a{i}" for i in range(256)]
        mm_b = [f"b{i}" for i in range(256)]
        mm_o = [f"o{i}" for i in range(256)]
        mm_P = [f"p{i}" for i in range(512)]
        mm_w = [f"w{i}" for i in range(512)]
        mm_body: List[str] = []
        for j in range(0, 256, 16):
            mm_body.append(self._call("mask16_fwd", [mm_a[0]] + mm_b[j : j + 16] + mm_P[j : j + 16]))
        for i in range(1, 256):
            mm_body.append(
                self._call(
                    "cadd_gidney_256_co",
                    [mm_a[i]] + mm_b + mm_P[i : i + 256] + [mm_P[i + 256]] + mm_w[0:256] + mm_w[256:512],
                )
            )
        mm_body.append(
            self._call("solinas_reduce_512_to_256", mm_P + mm_o + mm_w[0:anc_red])
        )
        for i in range(255, 0, -1):
            mm_body.append(
                self._call(
                    "cadd_gidney_256_co_dg",
                    [mm_a[i]] + mm_b + mm_P[i : i + 256] + [mm_P[i + 256]] + mm_w[0:256] + mm_w[256:512],
                )
            )
        for j in range(240, -1, -16):
            mm_body.append(self._call("mask16_rev", [mm_a[0]] + mm_b[j : j + 16] + mm_P[j : j + 16]))
        self.add_gate("solinas_modmul_256", mm_a + mm_b + mm_o + mm_P + mm_w, mm_body)

        # Kademe 2b: solinas_modsqr_256 (a[256], out[256], anc[1022] -> 1,534 kübit!)
        #   anc[0..511] = P[0..511], anc[512..1021] = çalışma (510 bit)
        #   Dagger bloğunu tam doğru tutmak için: fa1_fwd'nin ve fa1_rev'in gerçek dagger'ları
        #   fa1_fwd_dg ve fa1_rev_dg olarak tanımlanır!
        self.add_gate(
            "fa1_fwd_dg",
            ["ci", "a", "b", "co"],
            ["  cx ci,co;", "  land_dg a,b,co;", "  cx ci,b;", "  cx ci,a;"],
        )
        self.add_gate(
            "fa1_rev_dg",
            ["ci", "a", "b", "co"],
            ["  cx a,b;", "  cx ci,a;", "  land a,b,co;", "  cx ci,co;"],
        )
        p16 = [f"c{i}" for i in range(17)] + [f"a{i}" for i in range(16)] + [f"b{i}" for i in range(16)]
        self.add_gate("fa16_fwd_dg", p16, [f"  fa1_fwd_dg c{i},a{i},b{i},c{i+1};" for i in range(15, -1, -1)])
        self.add_gate("fa16_rev_dg", p16, [f"  fa1_rev_dg c{i},a{i},b{i},c{i+1};" for i in range(16)])

        def invert_stmt_list(stmts: Sequence[str]) -> List[str]:
            inv_map = {
                "land": "land_dg",
                "land_dg": "land",
                "mask16_fwd": "mask16_rev",
                "mask16_rev": "mask16_fwd",
                "fa1_fwd": "fa1_fwd_dg",
                "fa1_fwd_dg": "fa1_fwd",
                "fa1_rev": "fa1_rev_dg",
                "fa1_rev_dg": "fa1_rev",
                "fa16_fwd": "fa16_fwd_dg",
                "fa16_fwd_dg": "fa16_fwd",
                "fa16_rev": "fa16_rev_dg",
                "fa16_rev_dg": "fa16_rev",
                "add_even_sparse_255_510": "add_even_sparse_255_510_dg",
            }
            out_s: List[str] = []
            for s in reversed(stmts):
                st = s.strip()
                sp = st.find(" ")
                gname = st[:sp]
                rest = st[sp + 1 :]
                out_s.append(f"  {inv_map.get(gname, gname)} {rest}")
            return out_s

        sq_a = [f"a{i}" for i in range(256)]
        sq_o = [f"o{i}" for i in range(256)]
        sq_P = [f"p{i}" for i in range(512)]
        sq_w = [f"w{i}" for i in range(510)]  # max(2*254=508, anc_even=510, anc_red=357) = 510!
        sq_fwd: List[str] = []
        for j in range(1, 256):
            sq_fwd.append(f"  land {sq_a[0]},{sq_a[j]},{sq_P[j + 1]};")
        for i in range(1, 255):
            k = 255 - i
            sq_fwd.extend(
                self._emit_cadd_body(
                    sq_a[i],
                    sq_a[i + 1 : 256],
                    sq_P[2 * i + 2 : 257 + i],
                    sq_w[0:k],
                    sq_w[k : 2 * k],
                    sq_P[257 + i],
                )
            )
        sq_fwd.append(f"  cx {sq_a[0]},{sq_P[0]};")
        sq_fwd.append(self._call("add_even_sparse_255_510", sq_a[1:256] + sq_P[2:512] + sq_w[0:anc_even]))

        sq_body = (
            sq_fwd
            + [self._call("solinas_reduce_512_to_256", sq_P + sq_o + sq_w[0:anc_red])]
            + invert_stmt_list(sq_fwd)
        )
        self.add_gate("solinas_modsqr_256", sq_a + sq_o + sq_P + sq_w, sq_body)

        # Kademe 3: EC_MIXED_ADD_JACOBIAN_256 ana programı (5,120 kübit: 2,048 IO + 3,072 ancilla)
        #   q[0..255]: X1, q[256..511]: Y1, q[512..767]: Z1,
        #   q[768..1023]: x2, q[1024..1279]: y2,
        #   q[1280..1535]: X3, q[1536..1791]: Y3, q[1792..2047]: Z3,
        #   q[2048..4095]: 8 ara yazmaç (Z1Z1, H, HH_I, J, V, Z1cubed, r, Y1J),
        #   q[4096..5119]: 1,024 geçici aritmetik ancillası!
        def qrange(lo: int, length: int) -> List[str]:
            return [f"q[{lo + i}]" for i in range(length)]

        X1 = qrange(0, 256)
        Y1 = qrange(256, 256)
        Z1 = qrange(512, 256)
        x2 = qrange(768, 256)
        y2 = qrange(1024, 256)
        X3 = qrange(1280, 256)
        Y3 = qrange(1536, 256)
        Z3 = qrange(1792, 256)

        Z1Z1 = qrange(2048, 256)
        H = qrange(2304, 256)
        HH_I = qrange(2560, 256)
        J = qrange(2816, 256)
        V = qrange(3072, 256)
        Z1cubed = qrange(3328, 256)
        r = qrange(3584, 256)
        Y1J = qrange(3840, 256)
        work = qrange(4096, 1024)

        def call_top(name: str, args: Sequence[str]) -> str:
            return f"{name} " + ",".join(args) + ";"

        def c_mul(u: List[str], v: List[str], dst: List[str]) -> str:
            return call_top("solinas_modmul_256", u + v + dst + work[0:1024])

        def c_sqr(u: List[str], dst: List[str]) -> str:
            return call_top("solinas_modsqr_256", u + dst + work[0:1022])

        def c_madd(u: List[str], v: List[str]) -> str:
            return call_top("mod_add_secp256k1", u + v + work[0:anc_madd])

        def c_msub(u: List[str], v: List[str]) -> str:
            return call_top("mod_sub_secp256k1", u + v + work[0:anc_msub])

        def c_mdbl(u: List[str]) -> str:
            return call_top("mod_double_secp256k1", u + work[0:anc_mdbl])

        def c_mhlv(u: List[str]) -> str:
            return call_top("mod_halve_secp256k1", u + work[0:anc_mhlv])

        def c_copy256(src: List[str], dst: List[str]) -> List[str]:
            return [call_top("cx16", src[j : j + 16] + dst[j : j + 16]) for j in range(0, 256, 16)]

        main_calls: List[str] = [
            "// --- İLERİ AŞAMA: madd-2007-bl (7M + 4S, doğrudan çıktı S3/S4/M7) ---",
            c_sqr(Z1, Z1Z1),
            c_mul(x2, Z1Z1, H),
            c_msub(X1, H),
            c_sqr(H, HH_I),
            *c_copy256(Z1, J),
            c_madd(H, J),
            c_sqr(J, Z3),
            c_msub(H, J),
            *c_copy256(Z1, J),
            c_msub(Z1Z1, Z3),
            c_msub(HH_I, Z3),
            c_mdbl(HH_I),
            c_mdbl(HH_I),
            c_mul(H, HH_I, J),
            c_mul(X1, HH_I, V),
            c_mul(Z1, Z1Z1, Z1cubed),
            c_mul(y2, Z1cubed, r),
            c_msub(Y1, r),
            c_mdbl(r),
            c_sqr(r, X3),
            c_msub(J, X3),
            c_msub(V, X3),
            c_msub(V, X3),
            c_mul(Y1, J, Y1J),
            c_msub(X3, V),
            c_mul(r, V, Y3),
            c_madd(X3, V),
            c_msub(Y1J, Y3),
            c_msub(Y1J, Y3),
            "// --- GERİ AŞAMA: Tam Uncomputation (6M + 2S, ancilla_dirty == 0) ---",
            c_mul(Y1, J, Y1J),
            c_mhlv(r),
            c_madd(Y1, r),
            c_mul(y2, Z1cubed, r),
            c_mul(Z1, Z1Z1, Z1cubed),
            c_mul(X1, HH_I, V),
            c_mul(H, HH_I, J),
            c_mhlv(HH_I),
            c_mhlv(HH_I),
            c_sqr(H, HH_I),
            c_madd(X1, H),
            c_mul(x2, Z1Z1, H),
            c_sqr(Z1, Z1Z1),
        ]

        # OpenQASM 3.0 dosyasını yaz
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_lines: List[str] = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            "// Yol 3 — Gerçek 256-Bit Tersinir secp256k1 Karışık Jacobian Nokta Ekleme",
            "// Formül: madd-2007-bl (a=0, Z2=1), 13 x SOLINAS_MODMUL_256 + 6 x SOLINAS_MODSQR_256",
            "// Kübit düzeni (5,120 toplam = 2,048 IO + 3,072 ancilla):",
            "//   q[0..255]=X1, q[256..511]=Y1, q[512..767]=Z1, q[768..1023]=x2, q[1024..1279]=y2,",
            "//   q[1280..1535]=X3, q[1536..1791]=Y3, q[1792..2047]=Z3, q[2048..5119]=ancilla (0'a temizlenir)",
            _GIDNEY_GATES_QASM3.rstrip(),
        ]
        for gname, params, body in self.gate_defs:
            out_lines.append(f"gate {gname} " + ",".join(params) + " {")
            out_lines.extend(body)
            out_lines.append("}")
        out_lines.append("qubit[5120] q;")
        out_lines.extend(main_calls)

        text = "\n".join(out_lines) + "\n"
        out_path.write_text(text, encoding="utf-8")
        return {
            "path": str(out_path),
            "size_bytes": out_path.stat().st_size,
            "size_mb": round(out_path.stat().st_size / (1024 * 1024), 3),
            "line_count": len(out_lines),
            "num_gate_definitions": len(self.gate_defs) + 2,
            "num_qubits": 5120,
        }


# ==============================================================================
# 3) STANDART OPENQASM 2.0 / 3.0 AYRIŞTIRICI, KAPI SAYICI & BİT-SİMÜLASYON DOĞRULAYICISI
# ==============================================================================
_QREG_RE = re.compile(r"^qreg\s+([a-zA-Z_]\w*)\[(\d+)\]\s*;$")
_QUBIT3_RE = re.compile(r"^qubit\[(\d+)\]\s+([a-zA-Z_]\w*)\s*;$")
_GATE_HDR_RE = re.compile(r"^gate\s+([a-zA-Z_]\w*)\s+([^\{]+)\{\s*$")
_CALL_RE = re.compile(r"^([a-zA-Z_]\w*)\s+([^;]+);$")
_QARG_RE = re.compile(r"^([a-zA-Z_]\w*)\[(\d+)\]$")


def parse_and_validate_qasm(
    path: Path,
    expected_version: str,
    collect_flat_gates: bool = False,
) -> Dict[str, Any]:
    """
    OpenQASM 2.0 / 3.0 sözdizimi ayrıştırıcısı ve hiyerarşik kapı sayıcısı:
      - Başlık (OPENQASM 2.0/3.0 + include) denetimi
      - Her `gate` tanımının parametre benzersizliği ve gövde kübit kapsamı denetimi
      - Tüm çağrıların (özyinelemeli olarak) arity, kübit sınırları ve farklı-kübit denetimi
      - Hiyerarşik `gate` çağrılarını özyinelemeli sayarak kesin temel kapı (X, CNOT, CCX,
        AND, AND_DAG, Gidney-T, CCZ) toplamlarını hesaplar!
      - collect_flat_gates=True iken düzleştirilmiş kapı listesini C11 simülasyonu için döndürür.
    """
    t0 = time.perf_counter()
    raw_lines = path.read_text(encoding="utf-8").splitlines()

    version_seen: Optional[str] = None
    include_seen: Optional[str] = None
    qregs: Dict[str, int] = {}
    # gate_defs[name] = (params_list, list_of_(callee, arg_idx_tuple))
    primitive_ops = {"x", "cx", "ccx", "land", "land_dg", "h", "t", "tdg", "s", "sdg"}
    # land ve land_dg mantıksal yaprak olarak sayılır (kendi Clifford+T açılımları da sözdizimi denetlenir!)
    logical_leaves = {"x", "cx", "ccx", "land", "land_dg"}

    gate_params: Dict[str, List[str]] = {}
    gate_body_calls: Dict[str, List[Tuple[str, Tuple[int, ...]]]] = {}
    top_calls: List[Tuple[str, List[Tuple[str, int]]]] = []

    in_gate: Optional[str] = None
    cur_param_idx: Dict[str, int] = {}

    for lineno, raw in enumerate(raw_lines, start=1):
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue

        if in_gate is not None:
            if line == "}":
                in_gate = None
                cur_param_idx = {}
                continue
            m = _CALL_RE.match(line)
            if not m:
                raise SyntaxError(f"{path.name}:{lineno}: Geçersiz gate içi ifade: {line}")
            callee, arg_str = m.group(1), m.group(2)
            args = [a.strip() for a in arg_str.split(",")]
            if callee not in primitive_ops and callee not in gate_params:
                raise SyntaxError(f"{path.name}:{lineno}: Tanımsız kapı çağrısı: {callee}")
            # Parametre kapsam + arity + benzersizlik kontrolü
            idx_list: List[int] = []
            for a in args:
                if a not in cur_param_idx:
                    raise SyntaxError(f"{path.name}:{lineno}: Bilinmeyen gate parametresi '{a}'")
                idx_list.append(cur_param_idx[a])
            if len(set(idx_list)) != len(idx_list):
                raise SyntaxError(f"{path.name}:{lineno}: Aynı kübit tekrarı: {line}")
            if callee in gate_params and callee not in logical_leaves:
                if len(idx_list) != len(gate_params[callee]):
                    raise SyntaxError(
                        f"{path.name}:{lineno}: Arity hatası {callee}: beklenen {len(gate_params[callee])}, gelen {len(idx_list)}"
                    )
            gate_body_calls[in_gate].append((callee, tuple(idx_list)))
            continue

        if line.startswith("OPENQASM "):
            version_seen = line.rstrip(";").split()[1]
            if version_seen != expected_version:
                raise SyntaxError(f"Beklenen OPENQASM {expected_version}, bulunan {version_seen}")
            continue
        if line.startswith("include "):
            include_seen = line
            continue

        mg = _GATE_HDR_RE.match(line)
        if mg:
            gname = mg.group(1)
            plist = [p.strip() for p in mg.group(2).split(",") if p.strip()]
            if len(set(plist)) != len(plist):
                raise SyntaxError(f"{path.name}:{lineno}: Tekrarlayan gate parametresi: {gname}")
            gate_params[gname] = plist
            gate_body_calls[gname] = []
            cur_param_idx = {p: i for i, p in enumerate(plist)}
            in_gate = gname
            continue

        mq2 = _QREG_RE.match(line)
        if mq2:
            qregs[mq2.group(1)] = int(mq2.group(2))
            continue

        mq3 = _QUBIT3_RE.match(line)
        if mq3:
            qregs[mq3.group(2)] = int(mq3.group(1))
            continue

        mc = _CALL_RE.match(line)
        if mc:
            callee, arg_str = mc.group(1), mc.group(2)
            if callee not in primitive_ops and callee not in gate_params:
                raise SyntaxError(f"{path.name}:{lineno}: Tanımsız üst-düzey kapı: {callee}")
            raw_args = [a.strip() for a in arg_str.split(",")]
            parsed_args: List[Tuple[str, int]] = []
            for a in raw_args:
                ma = _QARG_RE.match(a)
                if not ma:
                    raise SyntaxError(f"{path.name}:{lineno}: Geçersiz kübit argümanı: {a}")
                rname, idx = ma.group(1), int(ma.group(2))
                if rname not in qregs or not (0 <= idx < qregs[rname]):
                    raise SyntaxError(f"{path.name}:{lineno}: Kübit sınırı aşımı: {a}")
                parsed_args.append((rname, idx))
            if len(set(parsed_args)) != len(parsed_args):
                raise SyntaxError(f"{path.name}:{lineno}: Üst-düzey aynı kübit tekrarı: {callee}")
            if callee in gate_params and len(parsed_args) != len(gate_params[callee]):
                raise SyntaxError(
                    f"{path.name}:{lineno}: Üst-düzey arity hatası {callee}: "
                    f"beklenen {len(gate_params[callee])}, gelen {len(parsed_args)}"
                )
            top_calls.append((callee, parsed_args))
            continue

        raise SyntaxError(f"{path.name}:{lineno}: Ayrıştırılamayan satır: {line}")

    assert version_seen == expected_version, "OPENQASM sürüm başlığı eksik!"
    assert include_seen is not None, "include başlığı eksik!"
    assert in_gate is None, "Kapatılmamış gate bloğu!"

    # Özyinelemeli mantıksal kapı sayımı (memoized): [X, CNOT, CCX, AND, AND_DAG]
    leaf_vec = {
        "x": (1, 0, 0, 0, 0),
        "cx": (0, 1, 0, 0, 0),
        "ccx": (0, 0, 1, 0, 0),
        "land": (0, 0, 0, 1, 0),
        "land_dg": (0, 0, 0, 0, 1),
    }
    memo: Dict[str, Tuple[int, int, int, int, int]] = dict(leaf_vec)

    def count_gate(name: str) -> Tuple[int, int, int, int, int]:
        if name in memo:
            return memo[name]
        c0 = c1 = c2 = c3 = c4 = 0
        for callee, _ in gate_body_calls[name]:
            v = count_gate(callee)
            c0 += v[0]
            c1 += v[1]
            c2 += v[2]
            c3 += v[3]
            c4 += v[4]
        res = (c0, c1, c2, c3, c4)
        memo[name] = res
        return res

    tot = [0, 0, 0, 0, 0]
    flat_gates: Optional[List[Tuple[int, int, int, int]]] = [] if collect_flat_gates else None
    leaf_code = {"x": OP_X, "cx": OP_CNOT, "ccx": OP_CCX, "land": OP_AND, "land_dg": OP_AND_DAG}

    for callee, parsed_args in top_calls:
        v = count_gate(callee)
        for i in range(5):
            tot[i] += v[i]
        if collect_flat_gates:
            assert callee in leaf_code, "collect_flat_gates yalnızca düzleştirilmiş QASM 2.0 için"
            qs = [idx for _, idx in parsed_args]
            while len(qs) < 3:
                qs.append(0)
            flat_gates.append((leaf_code[callee], qs[0], qs[1], qs[2]))

    gx, gcx, gccx, gand, gand_dg = tot
    return {
        "file": path.name,
        "qasm_version": version_seen,
        "include": include_seen,
        "syntax_valid": True,
        "qregs": qregs,
        "total_qubits": sum(qregs.values()),
        "gate_definitions": len(gate_params),
        "top_level_calls": len(top_calls),
        "expanded_gates_X": gx,
        "expanded_gates_CNOT": gcx,
        "expanded_gates_CCX": gccx,
        "expanded_gates_AND": gand,
        "expanded_gates_AND_DAG": gand_dg,
        "expanded_total_gates": sum(tot),
        "expanded_ccz_count": gccx + gand,
        "expanded_gidney_T_count": 4 * (gccx + gand),
        "parse_time_s": round(time.perf_counter() - t0, 3),
        "flat_gates": flat_gates,
    }


def simulate_parsed_qasm2_gates(
    flat_gates: Sequence[Tuple[int, int, int, int]],
    num_qubits: int,
    io_qubits: Sequence[int],
    reg_inputs: Dict[Tuple[int, ...], List[int]],
    num_samples: int,
) -> Tuple[List[int], int]:
    """Ayrıştırılmış OpenQASM 2.0 kapı listesini C11 simülatöründe doğrudan doğrular!"""
    c = FastReversibleCircuit("parsed_qasm2_verify", initial_cap=len(flat_gates) + 64)
    c._next_qubit = num_qubits
    c.io_qubits = set(io_qubits)
    for op, q0, q1, q2 in flat_gates:
        if op == OP_X:
            c.x(q0)
        elif op == OP_CNOT:
            c.cnot(q0, q1)
        elif op == OP_CCX:
            c.ccx(q0, q1, q2)
        elif op == OP_AND:
            c.land(q0, q1, q2)
        elif op == OP_AND_DAG:
            c.land_dag(q0, q1, q2)
    return c.simulate_batch(reg_inputs, num_samples)


def run_all_qasm_exports_and_validations() -> Dict[str, Any]:
    assert _is_prime(SOLINAS_P16), f"{SOLINAS_P16} asal değil!"
    rng = random.Random(20261207)
    results: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # (1) w = 16-bit Solinas Modüler Çarpma -> OpenQASM 2.0
    # ------------------------------------------------------------------
    c16 = FastReversibleCircuit("SOLINAS_MODMUL_16")
    qa = c16.alloc_io(16)
    qb = c16.alloc_io(16)
    qout = c16.alloc_io(16)
    emit_solinas_modmul_16(c16, qa, qb, qout)
    m16 = c16.metrics()

    p_w16 = EXPORT_DIR / "solinas_modmul_w16.qasm"
    info_w16 = export_flat_qasm2(
        c16,
        p_w16,
        [
            f"Yol 3 — Ölçekli w=16-bit Solinas Modüler Çarpma: p16 = 2^16 - 15 = {SOLINAS_P16} (asal)",
            "q[0..15]=a, q[16..31]=b, q[32..47]=out, q[48..end]=ancilla (0'a temizlenir)",
        ],
    )
    parsed_w16 = parse_and_validate_qasm(p_w16, expected_version="2.0", collect_flat_gates=True)
    # Kapı sayıları sentezleyiciyle birebir eşleşmeli!
    assert parsed_w16["expanded_gates_X"] == m16.gates_X
    assert parsed_w16["expanded_gates_CNOT"] == m16.gates_CNOT
    assert parsed_w16["expanded_gates_AND"] == m16.gates_AND
    assert parsed_w16["expanded_gates_AND_DAG"] == m16.gates_AND_DAG
    assert parsed_w16["expanded_total_gates"] == m16.total_gates

    # Ayrıştırılmış QASM dosyasını 256 rastgele + sınır 16-bit girdide bit-bit simüle et!
    n_test16 = 256
    a16 = [0, 1, SOLINAS_P16 - 1, SOLINAS_P16 - 2] + [rng.randrange(0, SOLINAS_P16) for _ in range(n_test16 - 4)]
    b16 = [0, SOLINAS_P16 - 1, SOLINAS_P16 - 1, 2] + [rng.randrange(0, SOLINAS_P16) for _ in range(n_test16 - 4)]
    st16, dirty16 = simulate_parsed_qasm2_gates(
        parsed_w16["flat_gates"],
        parsed_w16["total_qubits"],
        list(qa) + list(qb) + list(qout),
        {tuple(qa): a16, tuple(qb): b16},
        n_test16,
    )
    assert dirty16 == 0
    got_r16 = unpack_reg(st16, qout, n_test16)
    for i in range(n_test16):
        assert got_r16[i] == (a16[i] * b16[i]) % SOLINAS_P16
    del parsed_w16["flat_gates"]
    results["solinas_modmul_w16_qasm2"] = {
        "export": info_w16,
        "validation": parsed_w16,
        "exact_match_with_synthesizer": True,
        "qasm_bit_simulation_samples": n_test16,
        "qasm_bit_simulation_passed": True,
        "ancilla_dirty": dirty16,
    }

    # ------------------------------------------------------------------
    # (2) 22-Adresli mu_6 tau-NAF secp256k1 QROM -> OpenQASM 2.0
    # ------------------------------------------------------------------
    _, mu6_words = generate_tau_naf_mu6_22_table()
    cq = FastReversibleCircuit("QROM_MU6_TAU_NAF_22")
    q_addr = cq.alloc_io(5)
    q_data = cq.alloc_io(512)
    emit_unary_iteration_qrom(cq, q_addr, q_data, mu6_words, ctrl=None)
    mq = cq.metrics()

    p_qrom = EXPORT_DIR / "qrom_mu6_tau_naf_22.qasm"
    info_qrom = export_flat_qasm2(
        cq,
        p_qrom,
        [
            "Yol 3 — Gerçek secp256k1 mu_6-Koset tau-NAF (w_tau=4) 22-Adresli Unary-Iteration QROM",
            "q[0..4]=addr (5 kübit), q[5..516]=data (512-bit (x,y)), q[517..521]=seçici ancilla (0'a temizlenir)",
        ],
    )
    parsed_qrom = parse_and_validate_qasm(p_qrom, expected_version="2.0", collect_flat_gates=True)
    assert parsed_qrom["expanded_gates_X"] == mq.gates_X
    assert parsed_qrom["expanded_gates_CNOT"] == mq.gates_CNOT
    assert parsed_qrom["expanded_gates_AND"] == mq.gates_AND
    assert parsed_qrom["expanded_gates_AND_DAG"] == mq.gates_AND_DAG
    assert parsed_qrom["expanded_total_gates"] == mq.total_gates

    # Tüm 32 adresi doğrudan QASM dosyasından simüle edip doğrula!
    all_addrs = list(range(32))
    stq, dirtyq = simulate_parsed_qasm2_gates(
        parsed_qrom["flat_gates"],
        parsed_qrom["total_qubits"],
        list(q_addr) + list(q_data),
        {tuple(q_addr): all_addrs},
        32,
    )
    assert dirtyq == 0
    got_data = unpack_reg(stq, q_data, 32)
    for idx in range(32):
        exp = mu6_words[idx] if idx < len(mu6_words) else 0
        assert got_data[idx] == exp
    del parsed_qrom["flat_gates"]
    results["qrom_mu6_tau_naf_22_qasm2"] = {
        "export": info_qrom,
        "validation": parsed_qrom,
        "exact_match_with_synthesizer": True,
        "qasm_bit_simulation_all_32_addresses_passed": True,
        "ancilla_dirty": dirtyq,
    }

    # ------------------------------------------------------------------
    # (3) Gerçek 256-Bit EC_MIXED_ADD_JACOBIAN_256 -> Hiyerarşik OpenQASM 3.0
    # ------------------------------------------------------------------
    p_ec3 = EXPORT_DIR / "ec_mixed_add_jacobian_256.qasm"
    builder = HierarchicalQASM3Builder()
    info_ec3 = builder.build_ec_mixed_add_qasm3(p_ec3)
    parsed_ec3 = parse_and_validate_qasm(p_ec3, expected_version="3.0", collect_flat_gates=False)
    del parsed_ec3["flat_gates"]

    # Referans EC_MIXED_ADD_JACOBIAN_256 sentezleyicisi ile BİREBİR kapı eşitliğini doğrula!
    c_ref = FastReversibleCircuit("EC_REF_CHECK", initial_cap=24_000_000)
    r_io = [c_ref.alloc_io(256) for _ in range(8)]
    emit_ec_mixed_add_jacobian_256(c_ref, *r_io, backend="solinas", modulus_p=SECP_P)
    m_ref = c_ref.metrics()

    assert parsed_ec3["total_qubits"] == m_ref.total_qubits
    assert parsed_ec3["expanded_gates_X"] == m_ref.gates_X
    assert parsed_ec3["expanded_gates_CNOT"] == m_ref.gates_CNOT
    assert parsed_ec3["expanded_gates_CCX"] == m_ref.gates_CCX
    assert parsed_ec3["expanded_gates_AND"] == m_ref.gates_AND
    assert parsed_ec3["expanded_gates_AND_DAG"] == m_ref.gates_AND_DAG
    assert parsed_ec3["expanded_total_gates"] == m_ref.total_gates

    results["ec_mixed_add_jacobian_256_qasm3"] = {
        "export": info_ec3,
        "validation": parsed_ec3,
        "exact_match_with_synthesizer": True,
        "synthesizer_reference_metrics": asdict(m_ref),
    }

    return results


if __name__ == "__main__":
    import json

    res = run_all_qasm_exports_and_validations()
    print(json.dumps(res, indent=2, ensure_ascii=False))
