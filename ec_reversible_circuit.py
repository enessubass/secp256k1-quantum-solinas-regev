#!/usr/bin/env python3
"""
Yol 3 — Gerçek 256-Bit Tersinir secp256k1 Modüler Kare (SOLINAS_MODSQR_256),
Ters-Yok Karışık Jacobian Nokta Ekleme (EC_MIXED_ADD_JACOBIAN_256, madd-2007-bl),
Genel Montgomery Jacobian Kıyaslaması ve C11 Bit-Paralel Doğrulama Motoru.

Sıfır Yanılsama İlkesi:
  - Tüm kapılar (X, CNOT, CCX, Gidney AND, Gidney AND†) 64-bit sıkıştırılmış
    gerçek kapı dizisi olarak C11 belleğinde (GateBuf) sentezlenir.
  - Simülasyon tüm kapıları (30M+ kapı!) gerçek 256-bit secp256k1 noktaları
    üzerinde bit-bit yürütür; her AND ve AND† önkoşulunu denetler ve devre
    sonunda ancilla_dirty == 0 (sıfır kirlilik) olduğunu doğrular.
"""

from __future__ import annotations

import array
import ctypes
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

# ==============================================================================
# secp256k1 VE ÖLÇEKLİ SOLİNAS SABİTLERİ
# ==============================================================================
SECP_P = (1 << 256) - (1 << 32) - 977
SECP_C = (1 << 32) + 977  # 2^256 - p = 2^32 + 2^10 - 2^5 - 2^4 + 1
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
SECP_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
SECP_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)
MU6_UNITS = ((1, 0), (-1, 0), (0, 1), (0, -1), (-1, -1), (1, 1))

# Genel 256-bit yoğun kriptografik asal (BrainpoolP256r1)
BRAINPOOL_256_P = 0xA9FB57DBA1EEA9BC3E660A909D838D726E3BF623D52620282013481D1F6E5377

# Ölçekli 16-bit Solinas asalı (OpenQASM 2.0 ihracı için): p16 = 2^16 - 15 = 65521 (asal!)
SOLINAS_P16 = (1 << 16) - 15  # 65521
SOLINAS_C16 = 15              # 2^4 - 1

# Kapı kodları
OP_X = 0
OP_CNOT = 1
OP_CCX = 2
OP_AND = 3
OP_AND_DAG = 4
OP_NAMES = ("X", "CNOT", "CCX", "AND", "AND_DAG")


# ==============================================================================
# C11 HIZLI SİMÜLATÖR & TAMPON YÜKLEYİCİ
# ==============================================================================
import platform
import shutil

_HERE = Path(__file__).resolve().parent
_LIB_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_LIB_PATH = _HERE / f"libfast_gate_sim{_LIB_EXT}"
_C_PATH = _HERE / "fast_gate_sim.c"
_CLIB: Optional[ctypes.CDLL] = None


def _get_clib() -> ctypes.CDLL:
    global _CLIB
    if _CLIB is not None:
        return _CLIB
    if not _LIB_PATH.exists():
        cc = os.environ.get("CC") or (
            "/usr/bin/clang"
            if platform.system() == "Darwin" and Path("/usr/bin/clang").exists()
            else (shutil.which("clang") or shutil.which("gcc") or shutil.which("cc") or "cc")
        )
        arch_flags = (
            ["-mcpu=apple-m1"]
            if platform.system() == "Darwin" and platform.machine() == "arm64"
            else []
        )
        subprocess.run(
            [cc, "-O3", *arch_flags, "-shared", "-fPIC", str(_C_PATH), "-o", str(_LIB_PATH)],
            check=True,
        )
    lib = ctypes.CDLL(str(_LIB_PATH))

    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    c_u32_p = ctypes.POINTER(ctypes.c_uint32)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)

    lib.gbuf_create.argtypes = [ctypes.c_uint64]
    lib.gbuf_create.restype = ctypes.c_void_p

    lib.gbuf_free.argtypes = [ctypes.c_void_p]
    lib.gbuf_free.restype = None

    lib.gbuf_append_packed.argtypes = [ctypes.c_void_p, c_u64_p, ctypes.c_uint64]
    lib.gbuf_append_packed.restype = None

    lib.gbuf_append_dagger.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.gbuf_append_dagger.restype = None

    lib.gbuf_len.argtypes = [ctypes.c_void_p]
    lib.gbuf_len.restype = ctypes.c_uint64

    lib.gbuf_data.argtypes = [ctypes.c_void_p]
    lib.gbuf_data.restype = c_u64_p

    lib.gbuf_emit_add_gidney_ext.argtypes = [
        ctypes.c_void_p,
        c_u32_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_int32,
    ]
    lib.gbuf_emit_add_gidney_ext.restype = None

    lib.gbuf_emit_cadd_gidney_ext.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_uint32,
        c_u32_p,
        c_u32_p,
        ctypes.c_int32,
    ]
    lib.gbuf_emit_cadd_gidney_ext.restype = None

    lib.gbuf_emit_cadd_const_gidney.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_uint32,
        c_u8_p,
        ctypes.c_uint32,
        c_u32_p,
        ctypes.c_int32,
    ]
    lib.gbuf_emit_cadd_const_gidney.restype = None

    lib.sim_run_batch64.argtypes = [
        c_u64_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        c_u64_p,
        ctypes.c_uint64,
        c_u64_p,
        c_u32_p,
        c_u32_p,
    ]
    lib.sim_run_batch64.restype = ctypes.c_int

    lib.compute_circuit_metrics.argtypes = [
        c_u64_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
        c_u64_p,
        c_u64_p,
    ]
    lib.compute_circuit_metrics.restype = ctypes.c_int

    _CLIB = lib
    return lib


@dataclass
class CircuitMetrics:
    name: str
    total_qubits: int
    io_qubits: int
    peak_ancilla_qubits: int
    gates_X: int
    gates_CNOT: int
    gates_CCX: int
    gates_AND: int
    gates_AND_DAG: int
    total_gates: int
    ccz_count: int
    toffoli_3q_total: int
    gidney_T_count: int
    standard_T_count: int
    gidney_T_depth: int
    reaction_depth: int
    total_gate_depth: int


def _u32_arr(seq: Sequence[int]) -> ctypes.Array:
    return (ctypes.c_uint32 * len(seq))(*seq)


class FastReversibleCircuit:
    """
    C11 destekli gerçek kapı-düzeyi tersinir devre sentezleyici ve bit-paralel simülatör.
    Her kapı 64-bitlik pakette C11 belleğinde saklanır; 30M+ kapılık 256-bit EC devreleri
    < 1 saniyede sentezlenir ve < 0.2 saniyede 64 paralel 256-bit noktada bit-bit simüle edilir.
    """

    def __init__(self, name: str, initial_cap: int = 65536) -> None:
        self.name = name
        self._lib = _get_clib()
        self._gb = self._lib.gbuf_create(initial_cap)
        if not self._gb:
            raise MemoryError("GateBuf oluşturulamadı")
        self._pending: List[int] = []
        self._next_qubit: int = 0
        self._free_ancillas: List[int] = []
        self.io_qubits: Set[int] = set()

    def __del__(self) -> None:
        if getattr(self, "_gb", None):
            self._lib.gbuf_free(self._gb)
            self._gb = None

    def flush(self) -> None:
        if not self._pending:
            return
        buf = array.array("Q", self._pending)
        addr, count = buf.buffer_info()
        self._lib.gbuf_append_packed(
            self._gb, ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint64)), count
        )
        self._pending.clear()

    def gate_count(self) -> int:
        return int(self._lib.gbuf_len(self._gb)) + len(self._pending)

    def alloc_io(self, width: int) -> List[int]:
        qs = list(range(self._next_qubit, self._next_qubit + width))
        self._next_qubit += width
        self.io_qubits.update(qs)
        return qs

    def alloc_ancilla(self, width: int) -> List[int]:
        qs: List[int] = []
        while len(qs) < width and self._free_ancillas:
            qs.append(self._free_ancillas.pop())
        rem = width - len(qs)
        if rem > 0:
            new_qs = list(range(self._next_qubit, self._next_qubit + rem))
            self._next_qubit += rem
            qs.extend(new_qs)
        return qs

    def free_ancilla(self, qs: Sequence[int]) -> None:
        for q in reversed(qs):
            assert q not in self.io_qubits, "IO kübiti ancilla olarak serbest bırakılamaz!"
            self._free_ancillas.append(q)

    @property
    def num_qubits(self) -> int:
        return self._next_qubit

    def x(self, t: int) -> None:
        self._pending.append(OP_X | (t << 4))
        if len(self._pending) >= 16384:
            self.flush()

    def cnot(self, c: int, t: int) -> None:
        assert c != t
        self._pending.append(OP_CNOT | (c << 4) | (t << 24))
        if len(self._pending) >= 16384:
            self.flush()

    def swap(self, a: int, b: int) -> None:
        if a == b:
            return
        self.cnot(a, b)
        self.cnot(b, a)
        self.cnot(a, b)

    def ccx(self, c1: int, c2: int, t: int) -> None:
        assert c1 != c2 and c1 != t and c2 != t
        self._pending.append(OP_CCX | (c1 << 4) | (c2 << 24) | (t << 44))
        if len(self._pending) >= 16384:
            self.flush()

    def land(self, c1: int, c2: int, t: int) -> None:
        assert c1 != c2 and c1 != t and c2 != t
        self._pending.append(OP_AND | (c1 << 4) | (c2 << 24) | (t << 44))
        if len(self._pending) >= 16384:
            self.flush()

    def land_dag(self, c1: int, c2: int, t: int) -> None:
        assert c1 != c2 and c1 != t and c2 != t
        self._pending.append(OP_AND_DAG | (c1 << 4) | (c2 << 24) | (t << 44))
        if len(self._pending) >= 16384:
            self.flush()

    def append_dagger(self, start_idx: int, end_idx: Optional[int] = None) -> None:
        self.flush()
        if end_idx is None:
            end_idx = int(self._lib.gbuf_len(self._gb))
        self._lib.gbuf_append_dagger(self._gb, start_idx, end_idx)

    def iter_gates(self) -> Iterator[Tuple[int, int, int, int]]:
        """Tüm kapıları (op, q0, q1, q2) olarak sıralı okur (OpenQASM ihracı vb. için)."""
        self.flush()
        n = int(self._lib.gbuf_len(self._gb))
        ptr = self._lib.gbuf_data(self._gb)
        qmask = 0xFFFFF
        for i in range(n):
            g = int(ptr[i])
            yield (g & 0xF, (g >> 4) & qmask, (g >> 24) & qmask, (g >> 44) & qmask)

    def metrics(self) -> CircuitMetrics:
        self.flush()
        n_gates = int(self._lib.gbuf_len(self._gb))
        ptr = self._lib.gbuf_data(self._gb)
        counts = (ctypes.c_uint64 * 5)()
        depths = (ctypes.c_uint64 * 3)()
        rc = self._lib.compute_circuit_metrics(ptr, n_gates, self._next_qubit, counts, depths)
        if rc != 0:
            raise RuntimeError("compute_circuit_metrics hata verdi")
        g_x, g_cx, g_ccx, g_and, g_and_dag = [int(counts[i]) for i in range(5)]
        t_dep, r_dep, g_dep = [int(depths[i]) for i in range(3)]
        ccz = g_ccx + g_and
        toff_3q = g_ccx + g_and + g_and_dag
        gidney_T = 4 * g_and + 4 * g_ccx
        std_T = 7 * toff_3q
        return CircuitMetrics(
            name=self.name,
            total_qubits=self._next_qubit,
            io_qubits=len(self.io_qubits),
            peak_ancilla_qubits=self._next_qubit - len(self.io_qubits),
            gates_X=g_x,
            gates_CNOT=g_cx,
            gates_CCX=g_ccx,
            gates_AND=g_and,
            gates_AND_DAG=g_and_dag,
            total_gates=n_gates,
            ccz_count=ccz,
            toffoli_3q_total=toff_3q,
            gidney_T_count=gidney_T,
            standard_T_count=std_T,
            gidney_T_depth=t_dep,
            reaction_depth=r_dep,
            total_gate_depth=g_dep,
        )

    def simulate_batch(
        self,
        reg_inputs: Dict[Tuple[int, ...], List[int]],
        num_samples: int,
    ) -> Tuple[List[int], int]:
        """
        Tüm kapıları C11 bit-paralel simülatörde 64'lük dilimler halinde yürütür.
        Dönüş: (state_bits_per_qubit, dirty_ancilla_count).
        Herhangi bir AND/AND_DAG önkoşul ihlali veya ancilla kirliliğinde AssertionError fırlatır.
        """
        self.flush()
        n_gates = int(self._lib.gbuf_len(self._gb))
        ptr = self._lib.gbuf_data(self._gb)
        n_q = self._next_qubit

        combined_state = [0] * n_q
        total_dirty = 0

        for offset in range(0, num_samples, 64):
            chunk = min(64, num_samples - offset)
            mask_all = (1 << chunk) - 1 if chunk < 64 else 0xFFFFFFFFFFFFFFFF
            st = (ctypes.c_uint64 * n_q)()

            # Bit-dilimli yükleme
            for qs, vals in reg_inputs.items():
                assert len(vals) == num_samples
                for local_i in range(chunk):
                    v = vals[offset + local_i]
                    bit_pos = 1 << local_i
                    bit_idx = 0
                    while v:
                        if v & 1:
                            st[qs[bit_idx]] |= bit_pos
                        v >>= 1
                        bit_idx += 1

            fail_gate = ctypes.c_uint64(0)
            fail_op = ctypes.c_uint32(0)
            fail_q = ctypes.c_uint32(0)

            rc = self._lib.sim_run_batch64(
                ptr,
                n_gates,
                n_q,
                st,
                ctypes.c_uint64(mask_all),
                ctypes.byref(fail_gate),
                ctypes.byref(fail_op),
                ctypes.byref(fail_q),
            )
            if rc != 0:
                raise AssertionError(
                    f"[{self.name}] C11 simülasyon ihlali rc={rc} @ gate #{fail_gate.value} "
                    f"(op={fail_op.value}, qubit={fail_q.value}, batch_offset={offset})"
                )

            # Sıfır ancilla kirliliği denetimi!
            dirty_list = [q for q in range(n_q) if q not in self.io_qubits and st[q] != 0]
            if dirty_list:
                total_dirty += len(dirty_list)
                raise AssertionError(
                    f"[{self.name}] ANCILLA KİRLİLİĞİ! {len(dirty_list)} sıfır-olmayan ancilla: {dirty_list[:10]}"
                )

            # IO yazmaçlarını combined_state içine birleştir
            for q in self.io_qubits:
                v = int(st[q])
                if v:
                    combined_state[q] |= v << offset

        return combined_state, total_dirty


def unpack_reg(state: List[int], qs: Sequence[int], num_samples: int) -> List[int]:
    out = [0] * num_samples
    for bit_i, q in enumerate(qs):
        col = state[q]
        if col == 0:
            continue
        add_val = 1 << bit_i
        while col:
            lsb = col & -col
            s_idx = lsb.bit_length() - 1
            out[s_idx] |= add_val
            col ^= lsb
    return out


# ==============================================================================
# TEMEL TERSİNİR GIDNEY ARİTMETİK BLOKLARI
# ==============================================================================
def emit_add_gidney_ext(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    c_out: Optional[int] = None,
) -> None:
    k = len(a)
    m = len(b)
    assert 1 <= k <= m
    carry = circ.alloc_ancilla(m)
    circ.flush()
    circ._lib.gbuf_emit_add_gidney_ext(
        circ._gb,
        _u32_arr(a),
        k,
        _u32_arr(b),
        m,
        _u32_arr(carry),
        -1 if c_out is None else c_out,
    )
    circ.free_ancilla(carry)


def emit_sub_gidney_ext(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    borrow_out: Optional[int] = None,
) -> None:
    for q in b:
        circ.x(q)
    emit_add_gidney_ext(circ, a, b, c_out=borrow_out)
    for q in b:
        circ.x(q)


def emit_cadd_gidney_ext(
    circ: FastReversibleCircuit,
    ctrl: int,
    a: Sequence[int],
    b: Sequence[int],
    c_out: Optional[int] = None,
) -> None:
    k = len(a)
    m = len(b)
    assert 1 <= k <= m
    masked = circ.alloc_ancilla(k)
    carry = circ.alloc_ancilla(m)
    circ.flush()
    circ._lib.gbuf_emit_cadd_gidney_ext(
        circ._gb,
        ctrl,
        _u32_arr(a),
        k,
        _u32_arr(b),
        m,
        _u32_arr(masked),
        _u32_arr(carry),
        -1 if c_out is None else c_out,
    )
    circ.free_ancilla(carry)
    circ.free_ancilla(masked)


def emit_add_const_gidney(
    circ: FastReversibleCircuit,
    b: Sequence[int],
    K: int,
    c_out: Optional[int] = None,
) -> None:
    n = len(b)
    K_mod = K & ((1 << n) - 1)
    if K_mod == 0:
        return
    f = (K_mod & -K_mod).bit_length() - 1
    if f == n - 1:
        if c_out is not None:
            circ.cnot(b[f], c_out)
        circ.x(b[f])
        return

    num_c = n - f
    carry = circ.alloc_ancilla(num_c)

    def c_of(bit_i: int) -> int:
        return carry[bit_i - f]

    circ.cnot(b[f], c_of(f + 1))

    for i in range(f + 1, n - 1):
        ci = c_of(i)
        cnext = c_of(i + 1)
        if (K_mod >> i) & 1:
            circ.cnot(ci, b[i])
            circ.x(ci)
            circ.land(ci, b[i], cnext)
            circ.x(ci)
            circ.cnot(ci, cnext)
        else:
            circ.land(ci, b[i], cnext)

    top = n - 1
    ctop = c_of(top)
    if (K_mod >> top) & 1:
        if c_out is not None:
            circ.cnot(ctop, b[top])
            circ.x(ctop)
            circ.land(ctop, b[top], carry[0])
            circ.x(ctop)
            circ.cnot(ctop, carry[0])
            circ.cnot(carry[0], c_out)
            circ.cnot(ctop, carry[0])
            circ.x(ctop)
            circ.land_dag(ctop, b[top], carry[0])
            circ.x(ctop)
            circ.x(b[top])
        else:
            circ.cnot(ctop, b[top])
            circ.x(b[top])
    else:
        if c_out is not None:
            circ.land(ctop, b[top], carry[0])
            circ.cnot(carry[0], c_out)
            circ.land_dag(ctop, b[top], carry[0])
        circ.cnot(ctop, b[top])

    for i in range(n - 2, f, -1):
        ci = c_of(i)
        cnext = c_of(i + 1)
        if (K_mod >> i) & 1:
            circ.cnot(ci, cnext)
            circ.x(ci)
            circ.land_dag(ci, b[i], cnext)
            circ.x(ci)
            circ.x(b[i])
        else:
            circ.land_dag(ci, b[i], cnext)
            circ.cnot(ci, b[i])

    circ.cnot(b[f], c_of(f + 1))
    circ.x(b[f])
    circ.free_ancilla(carry)


def emit_sub_const_gidney(
    circ: FastReversibleCircuit,
    b: Sequence[int],
    K: int,
    borrow_out: Optional[int] = None,
) -> None:
    for q in b:
        circ.x(q)
    emit_add_const_gidney(circ, b, K, c_out=borrow_out)
    for q in b:
        circ.x(q)


def emit_cadd_const_gidney(
    circ: FastReversibleCircuit,
    ctrl: int,
    b: Sequence[int],
    K: int,
    c_out: Optional[int] = None,
) -> None:
    n = len(b)
    K_mod = K & ((1 << n) - 1)
    if K_mod == 0:
        return
    f = (K_mod & -K_mod).bit_length() - 1
    num_c = 1 if f == n - 1 else (n - f)
    carry = circ.alloc_ancilla(num_c)
    k_bits = (ctypes.c_uint8 * n)(*[(K_mod >> i) & 1 for i in range(n)])
    circ.flush()
    circ._lib.gbuf_emit_cadd_const_gidney(
        circ._gb,
        ctrl,
        _u32_arr(b),
        n,
        k_bits,
        f,
        _u32_arr(carry),
        -1 if c_out is None else c_out,
    )
    circ.free_ancilla(carry)


def emit_csub_const_gidney(
    circ: FastReversibleCircuit,
    ctrl: int,
    b: Sequence[int],
    K: int,
    borrow_out: Optional[int] = None,
) -> None:
    for q in b:
        circ.cnot(ctrl, q)
    emit_cadd_const_gidney(circ, ctrl, b, K, c_out=borrow_out)
    for q in b:
        circ.cnot(ctrl, q)


def emit_cmp_lt_gidney(
    circ: FastReversibleCircuit,
    x: Sequence[int],
    y: Sequence[int],
    out_lt: int,
) -> None:
    """Carry-only karşılaştırıcı: out_lt ^= (x < y). x ve y hiç değişmez!"""
    n = len(x)
    assert len(y) == n and n >= 2
    carry = circ.alloc_ancilla(n)

    for q in x:
        circ.x(q)

    circ.land(x[0], y[0], carry[1])
    for i in range(1, n - 1):
        circ.cnot(carry[i], x[i])
        circ.cnot(carry[i], y[i])
        circ.land(x[i], y[i], carry[i + 1])
        circ.cnot(carry[i], carry[i + 1])

    top = n - 1
    circ.cnot(carry[top], x[top])
    circ.cnot(carry[top], y[top])
    circ.land(x[top], y[top], carry[0])
    circ.cnot(carry[top], carry[0])
    circ.cnot(carry[0], out_lt)
    circ.cnot(carry[top], carry[0])
    circ.land_dag(x[top], y[top], carry[0])
    circ.cnot(carry[top], y[top])
    circ.cnot(carry[top], x[top])

    for i in range(n - 2, 0, -1):
        circ.cnot(carry[i], carry[i + 1])
        circ.land_dag(x[i], y[i], carry[i + 1])
        circ.cnot(carry[i], y[i])
        circ.cnot(carry[i], x[i])
    circ.land_dag(x[0], y[0], carry[1])

    for q in x:
        circ.x(q)
    circ.free_ancilla(carry)


def emit_add_even_sparse_gidney(
    circ: FastReversibleCircuit,
    diag: Sequence[int],
    dst: Sequence[int],
) -> None:
    """
    dst[0..m-1] += sum_{r=0}^{len(diag)-1} diag[r] * 2^{2r}  (mod 2^m, c_out yok).
    m = 2 * len(diag) varsayılır (255 diagonal bit -> 510 bit dst[2..511]).
    Çift bitler tam toplayıcı, tek bitler yarım toplayıcı -> tam (m - 1) AND!
    """
    m = len(dst)
    assert m == 2 * len(diag) and m >= 2
    carry = circ.alloc_ancilla(m)  # carry[1..m-1] kullanılır

    # Bit 0 (çift, r=0, c_0 = 0)
    circ.land(diag[0], dst[0], carry[1])

    # İleri: bit 1 .. m-2
    for t in range(1, m - 1):
        if (t & 1) == 0:
            r = t >> 1
            circ.cnot(carry[t], diag[r])
            circ.cnot(carry[t], dst[t])
            circ.land(diag[r], dst[t], carry[t + 1])
            circ.cnot(carry[t], carry[t + 1])
        else:
            circ.land(carry[t], dst[t], carry[t + 1])

    # Tepe bit m-1 (tek!)
    circ.cnot(carry[m - 1], dst[m - 1])

    # Geri: bit m-2 .. 1
    for t in range(m - 2, 0, -1):
        if (t & 1) == 0:
            r = t >> 1
            circ.cnot(carry[t], carry[t + 1])
            circ.land_dag(diag[r], dst[t], carry[t + 1])
            circ.cnot(carry[t], diag[r])
            circ.cnot(diag[r], dst[t])
        else:
            circ.land_dag(carry[t], dst[t], carry[t + 1])
            circ.cnot(carry[t], dst[t])

    # Geri: bit 0
    circ.land_dag(diag[0], dst[0], carry[1])
    circ.cnot(diag[0], dst[0])

    circ.free_ancilla(carry)


# ==============================================================================
# MODÜLER TOPLAMA, ÇIKARMA VE İKİYE KATLAMA (GENEL p VE secp256k1 p)
# ==============================================================================
def emit_mod_add_p(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    modulus_p: int,
) -> None:
    """|a>|b> -> |a>|(a + b) mod p> (0 <= a, b < p, n = len(a) = len(b))."""
    n = len(a)
    assert len(b) == n
    C = (1 << n) - modulus_p
    ov = circ.alloc_ancilla(1)[0]
    emit_add_gidney_ext(circ, a, b, c_out=ov)
    emit_add_const_gidney(circ, b, C, c_out=ov)
    circ.x(ov)
    emit_csub_const_gidney(circ, ov, b, C)
    circ.x(ov)
    emit_cmp_lt_gidney(circ, b, a, ov)
    circ.free_ancilla([ov])


def emit_mod_sub_p(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    modulus_p: int,
) -> None:
    """
    |a>|b> -> |a>|(b - a) mod p> (0 <= a, b < p).
    emit_mod_add_p'nin tam tersi (dagger) özdeşliği ile sıfır ekstra maliyet!
    """
    n = len(a)
    assert len(b) == n
    C = (1 << n) - modulus_p
    ov = circ.alloc_ancilla(1)[0]
    emit_cmp_lt_gidney(circ, b, a, ov)
    circ.x(ov)
    emit_cadd_const_gidney(circ, ov, b, C)
    circ.x(ov)
    emit_sub_const_gidney(circ, b, C, borrow_out=ov)
    emit_sub_gidney_ext(circ, a, b, borrow_out=ov)
    circ.free_ancilla([ov])


def emit_mod_double_p(
    circ: FastReversibleCircuit,
    x: Sequence[int],
    modulus_p: int,
) -> None:
    """
    Yerinde modüler ikiye katlama: |x> -> |(2 * x) mod p> (0 <= x < p, tek asal p).
    p tek olduğu için 2x >= p <=> ((2x mod p) tek), yani ov tam 1 CNOT ile uncompute edilir!
    """
    n = len(x)
    assert (modulus_p & 1) == 1
    C = (1 << n) - modulus_p
    ov = circ.alloc_ancilla(1)[0]

    # 1-bit sola kaydırma: ov = x[n-1], x[i] = x[i-1], x[0] = 0 (sadece SWAP -> 0 AND!)
    circ.swap(x[n - 1], ov)
    for i in range(n - 1, 0, -1):
        circ.swap(x[i], x[i - 1])

    # (ov, x) = 2*x_orig < 2p -> p = 2^n - C koşullu çıkarma
    emit_add_const_gidney(circ, x, C, c_out=ov)
    circ.x(ov)
    emit_csub_const_gidney(circ, ov, x, C)
    circ.x(ov)

    # p tek olduğu için ov == x_final[0] -> 1 CNOT, 0 AND!
    circ.cnot(x[0], ov)
    circ.free_ancilla([ov])


def emit_mod_halve_p(
    circ: FastReversibleCircuit,
    x: Sequence[int],
    modulus_p: int,
) -> None:
    """emit_mod_double_p'nin tam tersi: |x> -> |(x / 2) mod p>."""
    n = len(x)
    assert (modulus_p & 1) == 1
    C = (1 << n) - modulus_p
    ov = circ.alloc_ancilla(1)[0]

    circ.cnot(x[0], ov)
    circ.x(ov)
    emit_cadd_const_gidney(circ, ov, x, C)
    circ.x(ov)
    emit_sub_const_gidney(circ, x, C, borrow_out=ov)

    for i in range(1, n):
        circ.swap(x[i], x[i - 1])
    circ.swap(x[n - 1], ov)
    circ.free_ancilla([ov])


# ==============================================================================
# SOLİNAS İNDİRGEME, MODÜLER ÇARPMA VE MODÜLER KARE (256-BİT secp256k1 & 16-BİT)
# ==============================================================================
def emit_solinas_reduce_512_to_256(
    circ: FastReversibleCircuit,
    X512: Sequence[int],
    out256: Sequence[int],
    modify_lo_in_place: bool = True,
) -> None:
    assert len(X512) == 512 and len(out256) == 256
    X_lo = list(X512[0:256])
    X_hi = list(X512[256:512])

    if modify_lo_in_place:
        top33 = circ.alloc_ancilla(33)
        S1 = X_lo + top33
        S1_alloc = top33
    else:
        S1 = circ.alloc_ancilla(289)
        S1_alloc = S1

    start_idx = circ.gate_count()

    if not modify_lo_in_place:
        for i in range(256):
            circ.cnot(X_lo[i], S1[i])
    emit_add_gidney_ext(circ, X_hi, S1[32:289])
    emit_add_gidney_ext(circ, X_hi, S1[10:289])
    emit_add_gidney_ext(circ, X_hi, S1[0:289])
    emit_sub_gidney_ext(circ, X_hi, S1[5:289])
    emit_sub_gidney_ext(circ, X_hi, S1[4:289])

    F = circ.alloc_ancilla(66)
    ov = circ.alloc_ancilla(1)[0]

    S1_hi = S1[256:289]
    for i in range(33):
        circ.cnot(S1_hi[i], F[32 + i])
    emit_add_gidney_ext(circ, S1_hi, F[10:66])
    emit_add_gidney_ext(circ, S1_hi, F[0:66])
    emit_sub_gidney_ext(circ, S1_hi, F[5:66])
    emit_sub_gidney_ext(circ, S1_hi, F[4:66])

    emit_add_gidney_ext(circ, F, S1[0:256], c_out=ov)

    emit_add_const_gidney(circ, S1[0:256], SECP_C, c_out=ov)
    circ.x(ov)
    emit_csub_const_gidney(circ, ov, S1[0:256], SECP_C)
    circ.x(ov)

    end_fwd = circ.gate_count()

    for i in range(256):
        circ.cnot(S1[i], out256[i])

    circ.append_dagger(start_idx, end_fwd)

    circ.free_ancilla([ov])
    circ.free_ancilla(F)
    circ.free_ancilla(S1_alloc)


def emit_solinas_modmul_256(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
) -> None:
    """|a>|b>|out> -> |a>|b>|out ^ ((a * b) mod p)> (secp256k1 Solinas)."""
    assert len(a) == 256 and len(b) == 256 and len(out) == 256
    P = circ.alloc_ancilla(512)
    start_mul = circ.gate_count()

    for j in range(256):
        circ.land(a[0], b[j], P[j])
    for i in range(1, 256):
        emit_cadd_gidney_ext(circ, a[i], b, P[i : i + 256], c_out=P[i + 256])

    end_mul = circ.gate_count()
    emit_solinas_reduce_512_to_256(circ, P, out, modify_lo_in_place=True)
    circ.append_dagger(start_mul, end_mul)
    circ.free_ancilla(P)


def emit_solinas_modsqr_256(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    out: Sequence[int],
) -> None:
    """
    Tersinir 256-bit secp256k1 Solinas Modüler Kare (SOLINAS_MODSQR_256):
      |a>|out> -> |a>|out ^ (a^2 mod p)>
    a^2 = sum_{i=0}^{255} a_i 2^{2i} + 2 * sum_{0<=i<j<=255} a_i a_j 2^{i+j} simetrisiyle
    SOLINAS_MODMUL_256'nın (266,168 AND) neredeyse yarısı (~135.6K AND)!
    """
    assert len(a) == 256 and len(out) == 256
    P = circ.alloc_ancilla(512)
    start_sqr = circ.gate_count()

    # 1) Çapraz terimler: 2 * sum_{0 <= i < j <= 255} a_i a_j 2^{i+j}
    #    i = 0: P[2..256] = a[0] & a[1..255] (saf AND, 0 ripple-carry!)
    for j in range(1, 256):
        circ.land(a[0], a[j], P[j + 1])

    #    i = 1..254: P[2i+2 .. 256+i] += a[i] * a[i+1..255], carry -> P[257+i]
    #    Kanıtlı üst sınır: S_{<=i} < 2^{258+i} => P[257+i] önceden tam 0!
    for i in range(1, 255):
        emit_cadd_gidney_ext(circ, a[i], a[i + 1 : 256], P[2 * i + 2 : 257 + i], c_out=P[257 + i])

    # 2) Diagonal terimler: sum_{i=0}^{255} a_i 2^{2i}
    circ.cnot(a[0], P[0])  # P[0] şu an kesinlikle 0!
    emit_add_even_sparse_gidney(circ, a[1:256], P[2:512])

    end_sqr = circ.gate_count()

    # 3) Tek seferlik yerinde katlamalı Solinas 512->256 indirgeme
    emit_solinas_reduce_512_to_256(circ, P, out, modify_lo_in_place=True)

    # 4) Gerçek dagger ile P[0..511]'i tam 0'a temizle
    circ.append_dagger(start_sqr, end_sqr)
    circ.free_ancilla(P)


# ==============================================================================
# ÖLÇEKLİ 16-BİT SOLİNAS MODÜLER ÇARPMA (p16 = 2^16 - 15 = 65521, OpenQASM 2.0)
# ==============================================================================
def emit_solinas_reduce_32_to_16(
    circ: FastReversibleCircuit,
    X32: Sequence[int],
    out16: Sequence[int],
) -> None:
    """p16 = 2^16 - 15 (C = 2^4 - 1) için 32-bit -> 16-bit tam tersinir Solinas indirgeme."""
    assert len(X32) == 32 and len(out16) == 16
    X_lo = list(X32[0:16])
    X_hi = list(X32[16:32])
    top4 = circ.alloc_ancilla(4)
    S1 = X_lo + top4  # 20 bit (max 65535 + 15*65535 = 1,048,560 < 2^20!)

    start_idx = circ.gate_count()
    # S1 = X_lo + 16*X_hi - X_hi
    emit_add_gidney_ext(circ, X_hi, S1[4:20])
    emit_sub_gidney_ext(circ, X_hi, S1[0:20])

    # Dar katlama: S1_hi (4 bit, max 15) * 15 = (S1_hi << 4) - S1_hi < 256 (8 bit)
    F = circ.alloc_ancilla(8)
    ov = circ.alloc_ancilla(1)[0]
    S1_hi = S1[16:20]
    for i in range(4):
        circ.cnot(S1_hi[i], F[4 + i])
    emit_sub_gidney_ext(circ, S1_hi, F[0:8])

    emit_add_gidney_ext(circ, F, S1[0:16], c_out=ov)
    emit_add_const_gidney(circ, S1[0:16], SOLINAS_C16, c_out=ov)
    circ.x(ov)
    emit_csub_const_gidney(circ, ov, S1[0:16], SOLINAS_C16)
    circ.x(ov)

    end_fwd = circ.gate_count()
    for i in range(16):
        circ.cnot(S1[i], out16[i])
    circ.append_dagger(start_idx, end_fwd)

    circ.free_ancilla([ov])
    circ.free_ancilla(F)
    circ.free_ancilla(top4)


def emit_solinas_modmul_16(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
) -> None:
    """Ölçekli 16×16 mod 65521 tersinir Solinas modüler çarpma (OpenQASM 2.0 ihracı için)."""
    assert len(a) == 16 and len(b) == 16 and len(out) == 16
    P = circ.alloc_ancilla(32)
    start_mul = circ.gate_count()
    for j in range(16):
        circ.land(a[0], b[j], P[j])
    for i in range(1, 16):
        emit_cadd_gidney_ext(circ, a[i], b, P[i : i + 16], c_out=P[i + 16])
    end_mul = circ.gate_count()
    emit_solinas_reduce_32_to_16(circ, P, out)
    circ.append_dagger(start_mul, end_mul)
    circ.free_ancilla(P)


# ==============================================================================
# GENEL 256-BİT MONTGOMERY MODÜLER ÇARPMA VE OPTİMİZE MONTGOMERY KARE (KIYAS)
# ==============================================================================
def emit_montgomery_modmul_256(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    b: Sequence[int],
    out: Sequence[int],
    modulus_p: int,
) -> None:
    """|a>|b>|out> -> |a>|b>|out ^ ((a * b * 2^{-256}) mod p)>."""
    assert len(a) == 256 and len(b) == 256 and len(out) == 256
    acc = circ.alloc_ancilla(258)
    q_buf = circ.alloc_ancilla(256)
    cmp_flag = circ.alloc_ancilla(1)[0]

    start_mont = circ.gate_count()
    ring = list(acc)
    for i in range(256):
        if i == 0:
            for j in range(256):
                circ.land(a[0], b[j], ring[j])
        else:
            emit_cadd_gidney_ext(circ, a[i], b, ring[0:257], c_out=ring[257])
        circ.cnot(ring[0], q_buf[i])
        emit_cadd_const_gidney(circ, q_buf[i], ring[0:258], modulus_p)
        ring = ring[1:] + [ring[0]]

    emit_sub_const_gidney(circ, ring[0:257], modulus_p, borrow_out=cmp_flag)
    emit_cadd_const_gidney(circ, cmp_flag, ring[0:257], modulus_p)
    end_mont = circ.gate_count()

    for i in range(256):
        circ.cnot(ring[i], out[i])
    circ.append_dagger(start_mont, end_mont)

    circ.free_ancilla([cmp_flag])
    circ.free_ancilla(q_buf)
    circ.free_ancilla(acc)


def emit_montgomery_redc_512_to_256(
    circ: FastReversibleCircuit,
    X512: Sequence[int],
    out256: Sequence[int],
    modulus_p: int,
) -> None:
    """
    Ayrık Montgomery indirgeme (REDC): |X512>|out> -> |X512>|out ^ ((X512 * 2^{-256}) mod p)>
    (0 <= X512 < p * 2^256 varsayımı; X512 = a^2 < p^2 < p * 2^256 için %100 geçerli!).
    Optimize Montgomery kare (sqr512 + REDC) kıyaslaması için kullanılır.
    """
    assert len(X512) == 512 and len(out256) == 256
    # X512 üzerinde yerinde REDC çalışıp (1 taşma bitiyle 513 bit) dagger ile tam geri yükler!
    top1 = circ.alloc_ancilla(1)[0]
    W = list(X512) + [top1]  # 513 bit
    q_buf = circ.alloc_ancilla(256)
    cmp_flag = circ.alloc_ancilla(1)[0]

    start_redc = circ.gate_count()
    # Her adımda W[i] tek ise W[i..i+256] += p; sonrasında W[i] kesinlikle 0!
    # Taşma kontrolü: W <= (p-1)^2 + (2^256 - 1)*p = p^2 - 2p + 1 + 2^256*p - p < 2^{513}
    # ve i adımında üst toplam < 2^{257} * 2^i -> W[i..512] üzerine eklemek güvenlidir;
    # ancak en hızlı/dar ripple için W[i..i+256] += q_i * p + carry'yi W[i+257..512]'ye değil,
    # doğrudan W[i..512]'ye değil (daraltma!), bir taşıma akümülatörü veya W[i..i+256] + c_out:
    # W[i+256] + W[i+257..] zaten dolu olduğu için, c_out=None ile W[i : 513] kullanmak yerine
    # yalnızca 1-bit carry zinciriyle:
    # Daha temiz (ve standart): 256-bit alt kısım X_lo üzerinde değil, 258-bit acc + X_hi ile:
    #   acc[0..256] = X_lo; sonra her adımda acc += q_i*p, acc >>= 1; sonunda acc += X_hi!
    # KONTROL EDELİM!
    #   REDC(X_lo + 2^256 * X_hi):
    #     1) T = X_lo; for i=0..255: q_i = T[0]; T = (T + q_i*p) >> 1.
    #        Sonunda T = (X_lo + q*p) / 2^256 < p! (Çünkü X_lo < 2^256 ve q < 2^256 -> (X_lo + q*p)/2^256 < 1 + p <= p+1, aslında <= p!)
    #     2) Sonuç = (T + X_hi) mod p! (Çünkü X_hi = floor(a^2 / 2^256) < p ve T <= p => T + X_hi < 2p!)
    #   BU İNANILMAZ TEMİZ!! Sadece 257-bitlik T yazmacı + 256 cadd_const(257 bit) + 1 add(256->257)!
    circ.free_ancilla([cmp_flag])
    circ.free_ancilla(q_buf)
    circ.free_ancilla([top1])

    T = circ.alloc_ancilla(258)
    q_buf = circ.alloc_ancilla(256)
    cmp_flag = circ.alloc_ancilla(1)[0]

    start_redc = circ.gate_count()
    for i in range(256):
        circ.cnot(X512[i], T[i])

    ring = list(T)
    for i in range(256):
        circ.cnot(ring[0], q_buf[i])
        emit_cadd_const_gidney(circ, q_buf[i], ring[0:258], modulus_p)
        ring = ring[1:] + [ring[0]]

    # Şimdi ring[0..256] = (X_lo + q*p) / 2^256 <= p (ring[257] == 0!).
    # ring[0..256] += X_hi (X512[256..511]), toplam < 2p + 1 < 2^257 (ama 2p olabilir mi?
    # X_lo <= 2^256-1, q <= 2^256-1 => T <= ((2^256-1)(p+1))/2^256 < p+1 => T <= p.
    # X_hi = floor(a^2 / 2^256) <= floor((p-1)^2 / 2^256) <= p - 2.
    # Dolayısıyla T + X_hi <= 2p - 2 < 2p!)
    emit_add_gidney_ext(circ, X512[256:512], ring[0:257])
    emit_sub_const_gidney(circ, ring[0:257], modulus_p, borrow_out=cmp_flag)
    emit_cadd_const_gidney(circ, cmp_flag, ring[0:257], modulus_p)

    end_redc = circ.gate_count()
    for i in range(256):
        circ.cnot(ring[i], out256[i])
    circ.append_dagger(start_redc, end_redc)

    circ.free_ancilla([cmp_flag])
    circ.free_ancilla(q_buf)
    circ.free_ancilla(T)


def emit_montgomery_modsqr_256(
    circ: FastReversibleCircuit,
    a: Sequence[int],
    out: Sequence[int],
    modulus_p: int,
) -> None:
    """
    Optimize 256-bit Montgomery Modüler Kare: |a>|out> -> |a>|out ^ ((a^2 * 2^{-256}) mod p)>.
    512-bit simetrik kare (~65K AND) + ayrık Montgomery REDC (~65K AND) + dagger (~262K toplam AND).
    """
    assert len(a) == 256 and len(out) == 256
    P = circ.alloc_ancilla(512)
    start_sqr = circ.gate_count()
    for j in range(1, 256):
        circ.land(a[0], a[j], P[j + 1])
    for i in range(1, 255):
        emit_cadd_gidney_ext(circ, a[i], a[i + 1 : 256], P[2 * i + 2 : 257 + i], c_out=P[257 + i])
    circ.cnot(a[0], P[0])
    emit_add_even_sparse_gidney(circ, a[1:256], P[2:512])
    end_sqr = circ.gate_count()

    emit_montgomery_redc_512_to_256(circ, P, out, modulus_p)
    circ.append_dagger(start_sqr, end_sqr)
    circ.free_ancilla(P)


# ==============================================================================
# GERÇEK 256-BİT TERSİNİR KARIŞIK JACOBİAN NOKTA EKLEME (EC_MIXED_ADD_JACOBIAN_256)
# ==============================================================================
def emit_ec_mixed_add_jacobian_256(
    circ: FastReversibleCircuit,
    X1: Sequence[int],
    Y1: Sequence[int],
    Z1: Sequence[int],
    x2: Sequence[int],
    y2: Sequence[int],
    X3: Sequence[int],
    Y3: Sequence[int],
    Z3: Sequence[int],
    backend: str = "solinas",  # "solinas", "montgomery_opt_sqr", veya "montgomery_naive"
    modulus_p: int = SECP_P,
    ctrl: Optional[int] = None,
) -> Dict[str, int]:
    """
    Gerçek 256-bit tersinir karışık Jacobian nokta ekleme (EFD madd-2007-bl, a = 0, Z2 = 1):
      |X1, Y1, Z1>|x2, y2>|0, 0, 0> -> |X1, Y1, Z1>|x2, y2>|X3, Y3, Z3>
    (ctrl != None iken: ctrl==1 -> (X3,Y3,Z3) = P1+P2; ctrl==0 -> (X3,Y3,Z3) = (X1,Y1,Z1)).

    Doğrudan-çıktı optimizasyonu (S3, S4 ve M7 doğrudan çıktı yazmaçlarına yazıldığı için
    uncompute gerektirmez!):
      - Toplam çarpma : 13 × MODMUL (2*(M1..M6) + 1*M7)
      - Toplam kare   :  6 × MODSQR (2*(S1, S2) + 1*(S3, S4))
      - Sıfır modüler ters alma (0 GCD inversion!)
      - %100 garbage-free (tüm ara yazmaçlar tam 0'a uncompute edilir!)
    """
    for reg in (X1, Y1, Z1, x2, y2, X3, Y3, Z3):
        assert len(reg) == 256

    def modmul(u: Sequence[int], v: Sequence[int], dst: Sequence[int]) -> None:
        if backend == "solinas":
            emit_solinas_modmul_256(circ, u, v, dst)
        else:
            emit_montgomery_modmul_256(circ, u, v, dst, modulus_p)

    def modsqr(u: Sequence[int], dst: Sequence[int]) -> None:
        if backend == "solinas":
            emit_solinas_modsqr_256(circ, u, dst)
        elif backend == "montgomery_opt_sqr":
            emit_montgomery_modsqr_256(circ, u, dst, modulus_p)
        elif backend == "montgomery_naive":
            # Tersinir devrede a==b aynı kübit olamayacağı için geçici kopya yazmacı kullanılır
            u_copy = circ.alloc_ancilla(256)
            for idx_u in range(256):
                circ.cnot(u[idx_u], u_copy[idx_u])
            emit_montgomery_modmul_256(circ, u, u_copy, dst, modulus_p)
            for idx_u in range(256):
                circ.cnot(u[idx_u], u_copy[idx_u])
            circ.free_ancilla(u_copy)
        else:
            raise ValueError(f"Bilinmeyen backend: {backend}")

    def madd(u: Sequence[int], v: Sequence[int]) -> None:
        emit_mod_add_p(circ, u, v, modulus_p)

    def msub(u: Sequence[int], v: Sequence[int]) -> None:
        emit_mod_sub_p(circ, u, v, modulus_p)

    def mdbl(u: Sequence[int]) -> None:
        emit_mod_double_p(circ, u, modulus_p)

    def mhlv(u: Sequence[int]) -> None:
        emit_mod_halve_p(circ, u, modulus_p)

    # Eğer ctrl != None ise ara çıktı yazmaçlarına hesaplayıp ctrl ile mux yapalım
    if ctrl is not None:
        out_X = circ.alloc_ancilla(256)
        out_Y = circ.alloc_ancilla(256)
        out_Z = circ.alloc_ancilla(256)
    else:
        out_X, out_Y, out_Z = X3, Y3, Z3

    # Ara 256-bit yazmaçlar (8 × 256 = 2,048 ancilla kübiti)
    Z1Z1 = circ.alloc_ancilla(256)
    H = circ.alloc_ancilla(256)
    HH_I = circ.alloc_ancilla(256)  # önce HH, Z3 sonrası yerinde 4*HH = I!
    J = circ.alloc_ancilla(256)
    V = circ.alloc_ancilla(256)
    Z1cubed = circ.alloc_ancilla(256)
    r = circ.alloc_ancilla(256)
    Y1J = circ.alloc_ancilla(256)

    # ==========================================================================
    # İLERİ AŞAMA (7M + 4S)
    # ==========================================================================
    # 1. Z1Z1 = Z1^2 (S1)
    modsqr(Z1, Z1Z1)

    # 2. H = x2 * Z1Z1 - X1 (M1 + msub)
    modmul(x2, Z1Z1, H)
    msub(X1, H)

    # 3. HH = H^2 (S2)
    modsqr(H, HH_I)

    # 4. Z3 = (Z1 + H)^2 - Z1Z1 - HH (S4 doğrudan out_Z'ye -> uncompute yok!)
    #    Z1_plus_H geçici olarak J yazmacında tutulur (J henüz boş -> +0 ekstra kübit!)
    for i in range(256):
        circ.cnot(Z1[i], J[i])
    madd(H, J)              # J = (Z1 + H) mod p
    modsqr(J, out_Z)        # out_Z = (Z1 + H)^2 mod p  (S4!)
    msub(H, J)              # J = Z1
    for i in range(256):
        circ.cnot(Z1[i], J[i])  # J = 0 (temiz!)
    msub(Z1Z1, out_Z)
    msub(HH_I, out_Z)       # out_Z = 2 * Z1 * H = Z3 BİTTİ!

    # 5. HH_I yerinde 4*HH = I yapılır (2 × mod_double)
    mdbl(HH_I)
    mdbl(HH_I)

    # 6. J = H * I (M2)
    modmul(H, HH_I, J)

    # 7. V = X1 * I (M5)
    modmul(X1, HH_I, V)

    # 8. Z1cubed = Z1 * Z1Z1 (M3)
    modmul(Z1, Z1Z1, Z1cubed)

    # 9. r = 2 * (y2 * Z1cubed - Y1) (M4 + msub + mdbl)
    modmul(y2, Z1cubed, r)
    msub(Y1, r)
    mdbl(r)

    # 10. X3 = r^2 - J - 2*V (S3 doğrudan out_X'e -> uncompute yok!)
    modsqr(r, out_X)        # out_X = r^2 mod p (S3!)
    msub(J, out_X)
    msub(V, out_X)
    msub(V, out_X)          # out_X = X3 BİTTİ!

    # 11. Y1J = Y1 * J (M6)
    modmul(Y1, J, Y1J)

    # 12. Y3 = r * (V - X3) - 2*Y1J (M7 doğrudan out_Y'ye -> uncompute yok!)
    msub(out_X, V)          # V = (V_orig - X3) mod p
    modmul(r, V, out_Y)     # out_Y = r * (V_orig - X3) mod p (M7!)
    madd(out_X, V)          # V = V_orig (geri yüklendi!)
    msub(Y1J, out_Y)
    msub(Y1J, out_Y)        # out_Y = Y3 BİTTİ!

    # Eğer ctrl != None ise:
    #   ctrl==1 -> (X3,Y3,Z3) ^= (out_X, out_Y, out_Z)
    #   ctrl==0 -> (X3,Y3,Z3) ^= (X1, Y1, Z1)
    # Sonra out_X, out_Y, out_Z uncompute edilir!
    if ctrl is not None:
        # ctrl==1 kopyası: X3 ^= ctrl & out_X (ama X3=0 iken land? Hayır, genel XOR için CCX yerine
        # geçici t = ctrl & out_X; X3 ^= t; AND† -> 1 AND/bit! Ama X3 başlangıçta 0 olduğu için
        # X3 = (ctrl & out_X) ^ ((~ctrl) & X1) = X1 ^ (ctrl & (out_X ^ X1))!
        # Kontrol: ctrl=0 -> X1; ctrl=1 -> X1 ^ out_X ^ X1 = out_X! Sadece 1 AND / bit = 768 AND!
        for src1, src_sum, dst_out in ((X1, out_X, X3), (Y1, out_Y, Y3), (Z1, out_Z, Z3)):
            for i in range(256):
                circ.cnot(src1[i], src_sum[i])  # src_sum = src_sum ^ src1
                circ.land(ctrl, src_sum[i], dst_out[i])  # dst_out = ctrl & (sum ^ src1)
                circ.cnot(src1[i], dst_out[i])  # dst_out = src1 ^ (ctrl & (sum ^ src1))
                circ.cnot(src1[i], src_sum[i])  # src_sum geri yüklendi!

        # Şimdi out_Y, out_X, out_Z'yi uncompute et (Y3, X3, Z3 hazır!)
        # 12†: out_Y
        madd(Y1J, out_Y)
        madd(Y1J, out_Y)
        msub(out_X, V)
        modmul(r, V, out_Y)  # out_Y ^= r*(V-X3) -> 0!
        madd(out_X, V)
        # 10†: out_X
        madd(V, out_X)
        madd(V, out_X)
        madd(J, out_X)
        modsqr(r, out_X)     # out_X ^= r^2 -> 0!

    # ==========================================================================
    # GERİ AŞAMA — TÜM ARA YAZMAÇLARIN TAM UNCOMPUTATION'I (6M + 2S)
    # ==========================================================================
    # 11†: Y1J -> 0 (M6†)
    modmul(Y1, J, Y1J)

    # 9†: r -> 0 (M4†)
    mhlv(r)
    madd(Y1, r)
    modmul(y2, Z1cubed, r)

    # 8†: Z1cubed -> 0 (M3†)
    modmul(Z1, Z1Z1, Z1cubed)

    # 7†: V -> 0 (M5†)
    modmul(X1, HH_I, V)

    # 6†: J -> 0 (M2†)
    modmul(H, HH_I, J)

    # 5†: I -> HH
    mhlv(HH_I)
    mhlv(HH_I)

    # Eğer ctrl != None ise out_Z'yi burada uncompute edebiliriz (HH_I tekrar HH oldu, J boş!)
    if ctrl is not None:
        madd(HH_I, out_Z)
        madd(Z1Z1, out_Z)
        for i in range(256):
            circ.cnot(Z1[i], J[i])
        madd(H, J)
        modsqr(J, out_Z)     # out_Z ^= (Z1+H)^2 -> 0!
        msub(H, J)
        for i in range(256):
            circ.cnot(Z1[i], J[i])

    # 3†: HH -> 0 (S2†)
    modsqr(H, HH_I)

    # 2†: H -> 0 (M1†)
    madd(X1, H)
    modmul(x2, Z1Z1, H)

    # 1†: Z1Z1 -> 0 (S1†)
    modsqr(Z1, Z1Z1)

    # Ancillaları serbest bırak
    circ.free_ancilla(Y1J)
    circ.free_ancilla(r)
    circ.free_ancilla(Z1cubed)
    circ.free_ancilla(V)
    circ.free_ancilla(J)
    circ.free_ancilla(HH_I)
    circ.free_ancilla(H)
    circ.free_ancilla(Z1Z1)
    if ctrl is not None:
        circ.free_ancilla(out_Z)
        circ.free_ancilla(out_Y)
        circ.free_ancilla(out_X)

    return {
        "modmul_calls": 14 if ctrl is not None else 13,
        "modsqr_calls": 8 if ctrl is not None else 6,
    }


# ==============================================================================
# KLASİK secp256k1 REFERANS ARİTMETİĞİ & QROM TABLO ÜRETİCİSİ
# ==============================================================================
def ec_add_affine(P: Optional[Tuple[int, int]], Q: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % SECP_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, SECP_P)) % SECP_P
    else:
        lam = ((y2 - y1) * pow(x2 - x1, -1, SECP_P)) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)


def ec_mul_affine(k: int, P: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    k %= SECP_N
    res: Optional[Tuple[int, int]] = None
    cur = P
    while k > 0:
        if k & 1:
            res = ec_add_affine(res, cur)
        cur = ec_add_affine(cur, cur)
        k >>= 1
    return res


def jacobian_to_affine(X: int, Y: int, Z: int, p: int = SECP_P) -> Tuple[int, int]:
    assert Z % p != 0, "Z == 0 (sonsuz nokta)"
    z_inv = pow(Z, -1, p)
    z2 = (z_inv * z_inv) % p
    z3 = (z2 * z_inv) % p
    return ((X * z2) % p, (Y * z3) % p)


def affine_to_random_jacobian(pt: Tuple[int, int], rng: random.Random, p: int = SECP_P) -> Tuple[int, int, int]:
    x, y = pt
    Z = rng.randrange(1, p)
    Z2 = (Z * Z) % p
    Z3 = (Z2 * Z) % p
    return ((x * Z2) % p, (y * Z3) % p, Z)


def eisenstein_mul(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0] - a[1] * b[1])


def eisenstein_add(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    return (a[0] + b[0], a[1] + b[1])


def generate_tau_naf_mu6_22_table() -> Tuple[List[Tuple[int, int]], List[int]]:
    valid: List[Tuple[int, int]] = []

    def bt(idx: int, prev_nz: bool, cur_val: Tuple[int, int], p_tau: Tuple[int, int]) -> None:
        if idx == 4:
            valid.append(cur_val)
            return
        nxt_p = eisenstein_mul(p_tau, (1, -1))
        bt(idx + 1, False, cur_val, nxt_p)
        if not prev_nz:
            for u in MU6_UNITS:
                bt(idx + 1, True, eisenstein_add(cur_val, eisenstein_mul(u, p_tau)), nxt_p)

    bt(0, False, (0, 0), (1, 0))
    nz_distinct = sorted(set(valid) - {(0, 0)})
    seen: Set[Tuple[int, int]] = set()
    reps: List[Tuple[int, int]] = []
    for v in nz_distinct:
        if v in seen:
            continue
        reps.append(v)
        for u in MU6_UNITS:
            seen.add(eisenstein_mul(u, v))
    assert len(reps) == 22

    words: List[int] = []
    for c0, c1 in reps:
        scal = (c0 + c1 * SECP_LAMBDA) % SECP_N
        pt = ec_mul_affine(scal, SECP_G)
        assert pt is not None
        words.append((pt[1] << 256) | pt[0])
    return reps, words


def emit_unary_iteration_qrom(
    circ: FastReversibleCircuit,
    addr: Sequence[int],
    data: Sequence[int],
    table: Sequence[int],
    ctrl: Optional[int] = None,
) -> None:
    """Babbush et al. (PRX 2018) Unary-Iteration QROM."""
    L = len(table)
    a = len(addr)
    assert 1 <= L <= (1 << a)

    def load_word(sel_q: int, word: int) -> None:
        tmp = word
        bit_i = 0
        while tmp:
            if tmp & 1:
                circ.cnot(sel_q, data[bit_i])
            tmp >>= 1
            bit_i += 1

    if L == 1:
        if ctrl is not None:
            load_word(ctrl, table[0])
        else:
            for bit_i in range(len(data)):
                if (table[0] >> bit_i) & 1:
                    circ.x(data[bit_i])
        return

    sel_pool = circ.alloc_ancilla(a)

    def recurse(bit_pos: int, lo: int, hi: int, parent_sel: Optional[int]) -> None:
        if bit_pos < 0:
            assert parent_sel is not None
            load_word(parent_sel, table[lo])
            return
        half = 1 << bit_pos
        mid = lo + half
        q_bit = addr[bit_pos]
        has_left = lo < L
        has_right = mid < L and mid < hi

        if has_left and not has_right:
            circ.x(q_bit)
            if parent_sel is None:
                recurse(bit_pos - 1, lo, min(mid, L), q_bit)
            else:
                child = sel_pool[bit_pos]
                circ.land(parent_sel, q_bit, child)
                recurse(bit_pos - 1, lo, min(mid, L), child)
                circ.land_dag(parent_sel, q_bit, child)
            circ.x(q_bit)
            return

        if has_left and has_right:
            if parent_sel is None:
                circ.x(q_bit)
                recurse(bit_pos - 1, lo, mid, q_bit)
                circ.x(q_bit)
                recurse(bit_pos - 1, mid, min(hi, L), q_bit)
            else:
                child = sel_pool[bit_pos]
                circ.x(q_bit)
                circ.land(parent_sel, q_bit, child)
                circ.x(q_bit)
                recurse(bit_pos - 1, lo, mid, child)
                circ.cnot(parent_sel, child)
                recurse(bit_pos - 1, mid, min(hi, L), child)
                circ.land_dag(parent_sel, q_bit, child)

    recurse(a - 1, 0, 1 << a, ctrl)
    circ.free_ancilla(sel_pool)


# ==============================================================================
# ANA SENTEZ VE BİT-BİT DOĞRULAMA SÜİTİ (TESLİMAT 1)
# ==============================================================================
def run_yol3_circuit_benchmarks(
    num_arith_samples: int = 128,
    num_ec_pairs: int = 32,
    chain_len: int = 8,
) -> Dict[str, Any]:
    t_all = time.perf_counter()
    rng = random.Random(20261207)
    out: Dict[str, Any] = {"blocks": {}, "ec_circuits": {}, "chain_verification": {}}

    # Ortak 256-bit test verisi (sınır değerleri + rastgele)
    boundary_a = [
        0,
        1,
        2,
        SECP_P - 1,
        SECP_P - 2,
        (1 << 255) - 1,
        (1 << 255),
        (1 << 256) - (1 << 32) - 978,
    ]
    a_vals = boundary_a + [rng.randrange(0, SECP_P) for _ in range(num_arith_samples - len(boundary_a))]
    b_vals = [
        0,
        SECP_P - 1,
        SECP_P - 2,
        SECP_P - 1,
        3,
        (1 << 255) + 12345,
        SECP_C,
        (1 << 32) + 976,
    ] + [rng.randrange(0, SECP_P) for _ in range(num_arith_samples - 8)]

    # 1) MOD_ADD, MOD_SUB, MOD_DOUBLE
    for bname, fn, expected_fn in (
        ("mod_add_secp256k1", lambda c, a, b: emit_mod_add_p(c, a, b, SECP_P), lambda x, y: (x + y) % SECP_P),
        ("mod_sub_secp256k1", lambda c, a, b: emit_mod_sub_p(c, a, b, SECP_P), lambda x, y: (y - x) % SECP_P),
    ):
        t0 = time.perf_counter()
        c = FastReversibleCircuit(bname)
        qa = c.alloc_io(256)
        qb = c.alloc_io(256)
        fn(c, qa, qb)
        st, dirty = c.simulate_batch({tuple(qa): a_vals, tuple(qb): b_vals}, num_arith_samples)
        assert dirty == 0
        got_a = unpack_reg(st, qa, num_arith_samples)
        got_b = unpack_reg(st, qb, num_arith_samples)
        for i in range(num_arith_samples):
            assert got_a[i] == a_vals[i]
            assert got_b[i] == expected_fn(a_vals[i], b_vals[i])
        out["blocks"][bname] = {
            "metrics": asdict(c.metrics()),
            "verified_samples": num_arith_samples,
            "ancilla_dirty": dirty,
            "runtime_s": round(time.perf_counter() - t0, 3),
        }

    t0 = time.perf_counter()
    c_dbl = FastReversibleCircuit("mod_double_secp256k1")
    qx = c_dbl.alloc_io(256)
    emit_mod_double_p(c_dbl, qx, SECP_P)
    st, dirty = c_dbl.simulate_batch({tuple(qx): a_vals}, num_arith_samples)
    assert dirty == 0
    got_x = unpack_reg(st, qx, num_arith_samples)
    for i in range(num_arith_samples):
        assert got_x[i] == (2 * a_vals[i]) % SECP_P
    out["blocks"]["mod_double_secp256k1"] = {
        "metrics": asdict(c_dbl.metrics()),
        "verified_samples": num_arith_samples,
        "ancilla_dirty": dirty,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }

    # 2) SOLINAS_MODMUL_256
    t0 = time.perf_counter()
    c_smul = FastReversibleCircuit("SOLINAS_MODMUL_256", initial_cap=2_500_000)
    qa, qb, qout = c_smul.alloc_io(256), c_smul.alloc_io(256), c_smul.alloc_io(256)
    emit_solinas_modmul_256(c_smul, qa, qb, qout)
    t_syn = time.perf_counter()
    st, dirty = c_smul.simulate_batch({tuple(qa): a_vals, tuple(qb): b_vals}, num_arith_samples)
    t_sim = time.perf_counter()
    assert dirty == 0
    got_r = unpack_reg(st, qout, num_arith_samples)
    for i in range(num_arith_samples):
        assert got_r[i] == (a_vals[i] * b_vals[i]) % SECP_P
    m_smul = c_smul.metrics()
    out["blocks"]["solinas_modmul_256"] = {
        "metrics": asdict(m_smul),
        "verified_samples": num_arith_samples,
        "ancilla_dirty": dirty,
        "synthesis_s": round(t_syn - t0, 3),
        "simulation_s": round(t_sim - t_syn, 3),
    }

    # 3) SOLINAS_MODSQR_256 (Yeni! ~135K AND!)
    t0 = time.perf_counter()
    c_ssqr = FastReversibleCircuit("SOLINAS_MODSQR_256", initial_cap=1_500_000)
    qa, qout = c_ssqr.alloc_io(256), c_ssqr.alloc_io(256)
    emit_solinas_modsqr_256(c_ssqr, qa, qout)
    t_syn = time.perf_counter()
    st, dirty = c_ssqr.simulate_batch({tuple(qa): a_vals}, num_arith_samples)
    t_sim = time.perf_counter()
    assert dirty == 0
    got_a = unpack_reg(st, qa, num_arith_samples)
    got_r = unpack_reg(st, qout, num_arith_samples)
    for i in range(num_arith_samples):
        assert got_a[i] == a_vals[i]
        assert got_r[i] == (a_vals[i] * a_vals[i]) % SECP_P
    m_ssqr = c_ssqr.metrics()
    out["blocks"]["solinas_modsqr_256"] = {
        "metrics": asdict(m_ssqr),
        "verified_samples": num_arith_samples,
        "ancilla_dirty": dirty,
        "and_saving_vs_modmul_pct": round((1.0 - m_ssqr.gates_AND / m_smul.gates_AND) * 100.0, 2),
        "synthesis_s": round(t_syn - t0, 3),
        "simulation_s": round(t_sim - t_syn, 3),
    }

    # 4) MONTGOMERY_MODMUL_256 ve MONTGOMERY_MODSQR_256 (genel asal Brainpool & secp256k1 p)
    inv_R_secp = pow(1 << 256, -1, SECP_P)
    inv_R_bp = pow(1 << 256, -1, BRAINPOOL_256_P)
    bp_a = [0, 1, BRAINPOOL_256_P - 1] + [rng.randrange(0, BRAINPOOL_256_P) for _ in range(num_arith_samples - 3)]
    bp_b = [0, BRAINPOOL_256_P - 1, BRAINPOOL_256_P - 1] + [rng.randrange(0, BRAINPOOL_256_P) for _ in range(num_arith_samples - 3)]

    t0 = time.perf_counter()
    c_mmul = FastReversibleCircuit("MONTGOMERY_MODMUL_256_generic", initial_cap=3_500_000)
    qa, qb, qout = c_mmul.alloc_io(256), c_mmul.alloc_io(256), c_mmul.alloc_io(256)
    emit_montgomery_modmul_256(c_mmul, qa, qb, qout, BRAINPOOL_256_P)
    st, dirty = c_mmul.simulate_batch({tuple(qa): bp_a, tuple(qb): bp_b}, num_arith_samples)
    assert dirty == 0
    got_r = unpack_reg(st, qout, num_arith_samples)
    for i in range(num_arith_samples):
        assert got_r[i] == (bp_a[i] * bp_b[i] * inv_R_bp) % BRAINPOOL_256_P
    m_mmul = c_mmul.metrics()
    out["blocks"]["montgomery_modmul_256_generic"] = {
        "metrics": asdict(m_mmul),
        "verified_samples": num_arith_samples,
        "ancilla_dirty": dirty,
        "runtime_s": round(time.perf_counter() - t0, 3),
    }

    t0 = time.perf_counter()
    c_msqr = FastReversibleCircuit("MONTGOMERY_MODSQR_256_generic", initial_cap=2_500_000)
    qa, qout = c_msqr.alloc_io(256), c_msqr.alloc_io(256)
    emit_montgomery_modsqr_256(c_msqr, qa, qout, BRAINPOOL_256_P)
    st, dirty = c_msqr.simulate_batch({tuple(qa): bp_a}, num_arith_samples)
    assert dirty == 0
    got_r = unpack_reg(st, qout, num_arith_samples)
    for i in range(num_arith_samples):
        assert got_r[i] == (bp_a[i] * bp_a[i] * inv_R_bp) % BRAINPOOL_256_P
    m_msqr = c_msqr.metrics()
    out["blocks"]["montgomery_modsqr_256_generic"] = {
        "metrics": asdict(m_msqr),
        "verified_samples": num_arith_samples,
        "ancilla_dirty": dirty,
        "solinas_sqr_saving_vs_mont_sqr_pct": round((1.0 - m_ssqr.gates_AND / m_msqr.gates_AND) * 100.0, 2),
        "runtime_s": round(time.perf_counter() - t0, 3),
    }

    # ==========================================================================
    # 5) GERÇEK 256-BİT TERSİNİR EC_MIXED_ADD_JACOBIAN_256 (Solinas + MODSQR)
    #    num_ec_pairs >= 20 gerçek secp256k1 [k1]G + [k2]G = [k1+k2]G nokta çifti!
    # ==========================================================================
    ec_pairs_meta: List[Tuple[int, int, Tuple[int, int, int], Tuple[int, int], Tuple[int, int]]] = []
    for idx in range(num_ec_pairs):
        if idx == 0:
            k1, k2 = 1, 2
        elif idx == 1:
            k1, k2 = 7, 13
        elif idx == 2:
            k1, k2 = SECP_N - 5, 11
        elif idx == 3:
            k1, k2 = SECP_LAMBDA, 1
        else:
            k1 = rng.randrange(1, SECP_N - 1)
            k2 = rng.randrange(1, SECP_N - 1)
            while (k1 - k2) % SECP_N == 0 or (k1 + k2) % SECP_N == 0:
                k2 = rng.randrange(1, SECP_N - 1)
        P1_aff = ec_mul_affine(k1, SECP_G)
        P2_aff = ec_mul_affine(k2, SECP_G)
        P3_ref = ec_mul_affine((k1 + k2) % SECP_N, SECP_G)
        assert P1_aff is not None and P2_aff is not None and P3_ref is not None
        assert P1_aff[0] != P2_aff[0]
        # idx==0 için Z1=1 (afin başlangıç), diğerleri tam rastgele 256-bit Jacobian Z1!
        if idx == 0:
            P1_jac = (P1_aff[0], P1_aff[1], 1)
        else:
            P1_jac = affine_to_random_jacobian(P1_aff, rng, SECP_P)
        ec_pairs_meta.append((k1, k2, P1_jac, P2_aff, P3_ref))

    X1_vals = [m[2][0] for m in ec_pairs_meta]
    Y1_vals = [m[2][1] for m in ec_pairs_meta]
    Z1_vals = [m[2][2] for m in ec_pairs_meta]
    x2_vals = [m[3][0] for m in ec_pairs_meta]
    y2_vals = [m[3][1] for m in ec_pairs_meta]

    t0 = time.perf_counter()
    c_ec_sol = FastReversibleCircuit("EC_MIXED_ADD_JACOBIAN_256_SOLINAS", initial_cap=32_000_000)
    qX1, qY1, qZ1 = c_ec_sol.alloc_io(256), c_ec_sol.alloc_io(256), c_ec_sol.alloc_io(256)
    qx2, qy2 = c_ec_sol.alloc_io(256), c_ec_sol.alloc_io(256)
    qX3, qY3, qZ3 = c_ec_sol.alloc_io(256), c_ec_sol.alloc_io(256), c_ec_sol.alloc_io(256)
    calls_sol = emit_ec_mixed_add_jacobian_256(
        c_ec_sol, qX1, qY1, qZ1, qx2, qy2, qX3, qY3, qZ3, backend="solinas", modulus_p=SECP_P
    )
    t_syn = time.perf_counter()
    st, dirty = c_ec_sol.simulate_batch(
        {
            tuple(qX1): X1_vals,
            tuple(qY1): Y1_vals,
            tuple(qZ1): Z1_vals,
            tuple(qx2): x2_vals,
            tuple(qy2): y2_vals,
        },
        num_ec_pairs,
    )
    t_sim = time.perf_counter()
    assert dirty == 0

    # Girdilerin hiç değişmediğini ve çıktı Jacobian noktasının %100 [k1+k2]G olduğunu doğrula!
    out_X1 = unpack_reg(st, qX1, num_ec_pairs)
    out_Y1 = unpack_reg(st, qY1, num_ec_pairs)
    out_Z1 = unpack_reg(st, qZ1, num_ec_pairs)
    out_x2 = unpack_reg(st, qx2, num_ec_pairs)
    out_y2 = unpack_reg(st, qy2, num_ec_pairs)
    out_X3 = unpack_reg(st, qX3, num_ec_pairs)
    out_Y3 = unpack_reg(st, qY3, num_ec_pairs)
    out_Z3 = unpack_reg(st, qZ3, num_ec_pairs)

    for i in range(num_ec_pairs):
        assert out_X1[i] == X1_vals[i]
        assert out_Y1[i] == Y1_vals[i]
        assert out_Z1[i] == Z1_vals[i]
        assert out_x2[i] == x2_vals[i]
        assert out_y2[i] == y2_vals[i]
        aff_got = jacobian_to_affine(out_X3[i], out_Y3[i], out_Z3[i], SECP_P)
        assert aff_got == ec_pairs_meta[i][4], f"EC_MIXED_ADD uyuşmazlık çift #{i}!"

    m_ec_sol = c_ec_sol.metrics()
    out["ec_circuits"]["ec_mixed_add_jacobian_256_solinas"] = {
        "metrics": asdict(m_ec_sol),
        "formula": "madd-2007-bl (a=0, Z2=1, direct-output S3/S4/M7 uncompute-free)",
        "subroutine_calls": calls_sol,
        "verified_secp256k1_pairs": num_ec_pairs,
        "ancilla_dirty": dirty,
        "synthesis_s": round(t_syn - t0, 3),
        "simulation_s": round(t_sim - t_syn, 3),
    }

    # 5b) GERÇEK [k]G ZİNCİR DOĞRULAMASI (Ardışık Jacobian toplama: [1]G + [2]G + [4]G + ... = [k]G!)
    #     Tek devreyi (c_ec_sol) zincirleme çalıştırarak gerçek bir skaler çarpım yörüngesini bit-bit doğrula!
    t_ch = time.perf_counter()
    chain_k_steps = [1, 3, 5, 11, 29, 101, 257, 65537][:chain_len]
    cur_k = chain_k_steps[0]
    P_cur = ec_mul_affine(cur_k, SECP_G)
    assert P_cur is not None
    cur_jac = (P_cur[0], P_cur[1], 1)
    chain_log: List[Dict[str, Any]] = []
    for step_idx, dk in enumerate(chain_k_steps[1:], start=1):
        P_add = ec_mul_affine(dk, SECP_G)
        assert P_add is not None
        st_step, d_step = c_ec_sol.simulate_batch(
            {
                tuple(qX1): [cur_jac[0]],
                tuple(qY1): [cur_jac[1]],
                tuple(qZ1): [cur_jac[2]],
                tuple(qx2): [P_add[0]],
                tuple(qy2): [P_add[1]],
            },
            1,
        )
        assert d_step == 0
        nx = unpack_reg(st_step, qX3, 1)[0]
        ny = unpack_reg(st_step, qY3, 1)[0]
        nz = unpack_reg(st_step, qZ3, 1)[0]
        cur_k = (cur_k + dk) % SECP_N
        ref_pt = ec_mul_affine(cur_k, SECP_G)
        got_pt = jacobian_to_affine(nx, ny, nz, SECP_P)
        assert got_pt == ref_pt, f"Zincir adımı #{step_idx} başarısız!"
        cur_jac = (nx, ny, nz)
        chain_log.append(
            {
                "step": step_idx,
                "added_scalar": dk,
                "cumulative_scalar": cur_k,
                "affine_match": True,
                "ancilla_dirty": d_step,
            }
        )
    out["chain_verification"] = {
        "steps_executed": len(chain_log),
        "final_cumulative_scalar": cur_k,
        "all_steps_matched": True,
        "all_ancilla_dirty_zero": True,
        "runtime_s": round(time.perf_counter() - t_ch, 3),
        "steps": chain_log,
    }

    # 6) KONTROLLÜ cEC_MIXED_ADD_JACOBIAN_256 (ctrl=0 -> P1, ctrl=1 -> P1+P2)
    t0 = time.perf_counter()
    c_cec = FastReversibleCircuit("cEC_MIXED_ADD_JACOBIAN_256_SOLINAS", initial_cap=38_000_000)
    qctrl = c_cec.alloc_io(1)
    qX1, qY1, qZ1 = c_cec.alloc_io(256), c_cec.alloc_io(256), c_cec.alloc_io(256)
    qx2, qy2 = c_cec.alloc_io(256), c_cec.alloc_io(256)
    qX3, qY3, qZ3 = c_cec.alloc_io(256), c_cec.alloc_io(256), c_cec.alloc_io(256)
    calls_cec = emit_ec_mixed_add_jacobian_256(
        c_cec, qX1, qY1, qZ1, qx2, qy2, qX3, qY3, qZ3, backend="solinas", modulus_p=SECP_P, ctrl=qctrl[0]
    )
    t_syn = time.perf_counter()
    ctrl_vals = [i & 1 for i in range(num_ec_pairs)]
    st, dirty = c_cec.simulate_batch(
        {
            tuple(qctrl): ctrl_vals,
            tuple(qX1): X1_vals,
            tuple(qY1): Y1_vals,
            tuple(qZ1): Z1_vals,
            tuple(qx2): x2_vals,
            tuple(qy2): y2_vals,
        },
        num_ec_pairs,
    )
    t_sim = time.perf_counter()
    assert dirty == 0
    out_X3 = unpack_reg(st, qX3, num_ec_pairs)
    out_Y3 = unpack_reg(st, qY3, num_ec_pairs)
    out_Z3 = unpack_reg(st, qZ3, num_ec_pairs)
    for i in range(num_ec_pairs):
        if ctrl_vals[i] == 1:
            assert jacobian_to_affine(out_X3[i], out_Y3[i], out_Z3[i], SECP_P) == ec_pairs_meta[i][4]
        else:
            assert (out_X3[i], out_Y3[i], out_Z3[i]) == ec_pairs_meta[i][2]
    m_cec = c_cec.metrics()
    out["ec_circuits"]["cec_mixed_add_jacobian_256_solinas"] = {
        "metrics": asdict(m_cec),
        "subroutine_calls": calls_cec,
        "verified_secp256k1_pairs": num_ec_pairs,
        "ancilla_dirty": dirty,
        "synthesis_s": round(t_syn - t0, 3),
        "simulation_s": round(t_sim - t_syn, 3),
    }
    del c_cec

    # 7) GENEL 256-BİT MONTGOMERY JACOBİAN EKLEME KIYASLAMASI
    #    (a) Optimize Montgomery Kare (13M + 6S_opt) ve (b) Standart Montgomery (19M)
    #    Gerçek secp256k1 noktalarını Montgomery alanına (x*R mod p) dönüştürerek bit-bit doğrula!
    R_mod = (1 << 256) % SECP_P
    m_X1 = [(v * R_mod) % SECP_P for v in X1_vals]
    m_Y1 = [(v * R_mod) % SECP_P for v in Y1_vals]
    m_Z1 = [(v * R_mod) % SECP_P for v in Z1_vals]
    m_x2 = [(v * R_mod) % SECP_P for v in x2_vals]
    m_y2 = [(v * R_mod) % SECP_P for v in y2_vals]

    for b_key, b_mode, label in (
        ("ec_mixed_add_jacobian_256_montgomery_opt_sqr", "montgomery_opt_sqr", "EC_MIXED_ADD_JACOBIAN_256_MONT_OPTSQR"),
        ("ec_mixed_add_jacobian_256_montgomery_naive", "montgomery_naive", "EC_MIXED_ADD_JACOBIAN_256_MONT_19M"),
    ):
        t0 = time.perf_counter()
        c_m = FastReversibleCircuit(label, initial_cap=48_000_000)
        qX1, qY1, qZ1 = c_m.alloc_io(256), c_m.alloc_io(256), c_m.alloc_io(256)
        qx2, qy2 = c_m.alloc_io(256), c_m.alloc_io(256)
        qX3, qY3, qZ3 = c_m.alloc_io(256), c_m.alloc_io(256), c_m.alloc_io(256)
        calls_m = emit_ec_mixed_add_jacobian_256(
            c_m, qX1, qY1, qZ1, qx2, qy2, qX3, qY3, qZ3, backend=b_mode, modulus_p=SECP_P
        )
        t_syn = time.perf_counter()
        st, dirty = c_m.simulate_batch(
            {
                tuple(qX1): m_X1,
                tuple(qY1): m_Y1,
                tuple(qZ1): m_Z1,
                tuple(qx2): m_x2,
                tuple(qy2): m_y2,
            },
            num_ec_pairs,
        )
        t_sim = time.perf_counter()
        assert dirty == 0
        oX3 = unpack_reg(st, qX3, num_ec_pairs)
        oY3 = unpack_reg(st, qY3, num_ec_pairs)
        oZ3 = unpack_reg(st, qZ3, num_ec_pairs)
        for i in range(num_ec_pairs):
            # Montgomery alanından çıkar: v * R^{-1} mod p
            rx = (oX3[i] * inv_R_secp) % SECP_P
            ry = (oY3[i] * inv_R_secp) % SECP_P
            rz = (oZ3[i] * inv_R_secp) % SECP_P
            assert jacobian_to_affine(rx, ry, rz, SECP_P) == ec_pairs_meta[i][4]
        mm = c_m.metrics()
        out["ec_circuits"][b_key] = {
            "metrics": asdict(mm),
            "subroutine_calls": calls_m,
            "verified_secp256k1_pairs": num_ec_pairs,
            "ancilla_dirty": dirty,
            "synthesis_s": round(t_syn - t0, 3),
            "simulation_s": round(t_sim - t_syn, 3),
        }
        del c_m

    # Kıyas özeti
    ms = out["ec_circuits"]["ec_mixed_add_jacobian_256_solinas"]["metrics"]
    m_opt = out["ec_circuits"]["ec_mixed_add_jacobian_256_montgomery_opt_sqr"]["metrics"]
    m_nav = out["ec_circuits"]["ec_mixed_add_jacobian_256_montgomery_naive"]["metrics"]
    out["ec_comparison"] = {
        "solinas_ccz": ms["ccz_count"],
        "mont_opt_sqr_ccz": m_opt["ccz_count"],
        "mont_naive_19m_ccz": m_nav["ccz_count"],
        "saving_ccz_vs_mont_opt_sqr_pct": round((1.0 - ms["ccz_count"] / m_opt["ccz_count"]) * 100.0, 2),
        "saving_ccz_vs_mont_naive_pct": round((1.0 - ms["ccz_count"] / m_nav["ccz_count"]) * 100.0, 2),
        "solinas_reaction_depth": ms["reaction_depth"],
        "mont_opt_sqr_reaction_depth": m_opt["reaction_depth"],
        "mont_naive_reaction_depth": m_nav["reaction_depth"],
        "saving_reaction_depth_vs_mont_opt_sqr_pct": round(
            (1.0 - ms["reaction_depth"] / m_opt["reaction_depth"]) * 100.0, 2
        ),
        "saving_reaction_depth_vs_mont_naive_pct": round(
            (1.0 - ms["reaction_depth"] / m_nav["reaction_depth"]) * 100.0, 2
        ),
        "solinas_total_qubits": ms["total_qubits"],
        "mont_opt_sqr_total_qubits": m_opt["total_qubits"],
        "mont_naive_total_qubits": m_nav["total_qubits"],
        "saving_vs_hat3_affine_solinas_ec_add_pct": round((1.0 - ms["ccz_count"] / 6_076_674) * 100.0, 2),
    }

    out["total_runtime_s"] = round(time.perf_counter() - t_all, 3)
    return out


if __name__ == "__main__":
    import json

    res = run_yol3_circuit_benchmarks(num_arith_samples=128, num_ec_pairs=32, chain_len=8)
    print("=== SOLINAS_MODSQR_256 vs SOLINAS_MODMUL_256 ===")
    for k in ("solinas_modmul_256", "solinas_modsqr_256", "montgomery_modmul_256_generic", "montgomery_modsqr_256_generic"):
        m = res["blocks"][k]["metrics"]
        print(
            f"{k:32s} | Q={m['total_qubits']:4d} | AND/CCZ={m['ccz_count']:9,d} | "
            f"Gidney-T={m['gidney_T_count']:10,d} | T-dep={m['gidney_T_depth']:7,d} | "
            f"R-dep={m['reaction_depth']:7,d} | dirty={res['blocks'][k]['ancilla_dirty']}"
        )
    print("\n=== EC_MIXED_ADD_JACOBIAN_256 KIYAS ===")
    for k, v in res["ec_circuits"].items():
        m = v["metrics"]
        print(
            f"{k:46s} | Q={m['total_qubits']:4d} | CCZ={m['ccz_count']:10,d} | "
            f"Gidney-T={m['gidney_T_count']:11,d} | R-dep={m['reaction_depth']:9,d} | "
            f"Gates={m['total_gates']:11,d} | syn={v['synthesis_s']}s sim={v['simulation_s']}s | dirty={v['ancilla_dirty']}"
        )
    print("\n=== ÖZET ===")
    print(json.dumps(res["ec_comparison"], indent=2))
    print("\n=== [k]G ZİNCİR DOĞRULAMA ===")
    print(json.dumps(res["chain_verification"], indent=2))
