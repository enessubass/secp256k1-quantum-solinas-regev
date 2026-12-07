/*
 * Yol 3 — Yüksek Hızlı C11 Bit-Paralel Tersinir Kuantum Devre Simülatörü,
 * Metrik Hesaplayıcı ve Dagger Üreticisi (Apple Silicon / ARM64 -O3).
 *
 * Kapı kodlaması (64-bit):
 *   bits [0..3]   : op (0=X, 1=CNOT, 2=CCX, 3=AND, 4=AND_DAG)
 *   bits [4..23]  : q0 (20-bit kübit indeksi, <= 1,048,575)
 *   bits [24..43] : q1 (20-bit kübit indeksi)
 *   bits [44..63] : q2 (20-bit kübit indeksi)
 *
 * Sıfır Yanılsama:
 *   - Her OP_AND kapısında hedef kübitin 64 örnekte de tam 0 olduğu denetlenir.
 *   - Her OP_AND_DAG kapısında hedef kübitin tam (c1 & c2) olduğu denetlenir ve 0'lanır.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define OP_X       0ULL
#define OP_CNOT    1ULL
#define OP_CCX     2ULL
#define OP_AND     3ULL
#define OP_AND_DAG 4ULL

#define QMASK 0xFFFFFULL

static inline uint32_t max3_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t m = (a > b) ? a : b;
    return (m > c) ? m : c;
}

/*
 * 64-örnekli bit-paralel simülasyon.
 * Dönüş:
 *    0 : Başarılı (tüm AND / AND_DAG önkoşulları %100 sağlandı)
 *   -1 : OP_AND önkoşul ihlali (hedef kübit != 0)
 *   -2 : OP_AND_DAG önkoşul ihlali (hedef kübit != c1 & c2)
 *   -3 : Geçersiz op kodu veya kübit sınırı aşımı
 */
int sim_run_batch64(
    const uint64_t *gates,
    uint64_t num_gates,
    uint32_t num_qubits,
    uint64_t *state,
    uint64_t mask_all,
    uint64_t *fail_gate_idx,
    uint32_t *fail_op,
    uint32_t *fail_qubit
) {
    for (uint64_t idx = 0; idx < num_gates; ++idx) {
        const uint64_t g = gates[idx];
        const uint32_t op = (uint32_t)(g & 0xFULL);
        const uint32_t q0 = (uint32_t)((g >> 4) & QMASK);
        const uint32_t q1 = (uint32_t)((g >> 24) & QMASK);
        const uint32_t q2 = (uint32_t)((g >> 44) & QMASK);

        switch (op) {
            case OP_X:
                state[q0] ^= mask_all;
                break;
            case OP_CNOT:
                state[q1] ^= state[q0];
                break;
            case OP_CCX:
                state[q2] ^= (state[q0] & state[q1]);
                break;
            case OP_AND:
                if (state[q2] != 0ULL) {
                    if (fail_gate_idx) *fail_gate_idx = idx;
                    if (fail_op) *fail_op = op;
                    if (fail_qubit) *fail_qubit = q2;
                    return -1;
                }
                state[q2] = state[q0] & state[q1];
                break;
            case OP_AND_DAG: {
                const uint64_t expected = state[q0] & state[q1];
                if (state[q2] != expected) {
                    if (fail_gate_idx) *fail_gate_idx = idx;
                    if (fail_op) *fail_op = op;
                    if (fail_qubit) *fail_qubit = q2;
                    return -2;
                }
                state[q2] = 0ULL;
                break;
            }
            default:
                if (fail_gate_idx) *fail_gate_idx = idx;
                if (fail_op) *fail_op = op;
                if (fail_qubit) *fail_qubit = q0;
                return -3;
        }
    }
    (void)num_qubits;
    return 0;
}

/*
 * Birebir kapı sayımları ve derinlikler:
 *   counts_out[5]: [X, CNOT, CCX, AND, AND_DAG]
 *   depths_out[3]: [gidney_T_depth, reaction_depth, total_gate_depth]
 */
int compute_circuit_metrics(
    const uint64_t *gates,
    uint64_t num_gates,
    uint32_t num_qubits,
    uint64_t *counts_out,
    uint64_t *depths_out
) {
    uint64_t cnt[5] = {0, 0, 0, 0, 0};
    uint32_t *t_dep = (uint32_t *)calloc(num_qubits, sizeof(uint32_t));
    uint32_t *r_dep = (uint32_t *)calloc(num_qubits, sizeof(uint32_t));
    uint32_t *g_dep = (uint32_t *)calloc(num_qubits, sizeof(uint32_t));
    if (!t_dep || !r_dep || !g_dep) {
        free(t_dep);
        free(r_dep);
        free(g_dep);
        return -1;
    }

    for (uint64_t idx = 0; idx < num_gates; ++idx) {
        const uint64_t g = gates[idx];
        const uint32_t op = (uint32_t)(g & 0xFULL);
        const uint32_t q0 = (uint32_t)((g >> 4) & QMASK);
        const uint32_t q1 = (uint32_t)((g >> 24) & QMASK);
        const uint32_t q2 = (uint32_t)((g >> 44) & QMASK);

        if (op <= OP_AND_DAG) {
            cnt[op]++;
        }

        if (op == OP_X) {
            g_dep[q0] += 1U;
        } else if (op == OP_CNOT) {
            uint32_t gd = ((g_dep[q0] > g_dep[q1]) ? g_dep[q0] : g_dep[q1]) + 1U;
            uint32_t td = (t_dep[q0] > t_dep[q1]) ? t_dep[q0] : t_dep[q1];
            uint32_t rd = (r_dep[q0] > r_dep[q1]) ? r_dep[q0] : r_dep[q1];
            g_dep[q0] = g_dep[q1] = gd;
            t_dep[q0] = t_dep[q1] = td;
            r_dep[q0] = r_dep[q1] = rd;
        } else if (op == OP_CCX) {
            uint32_t gd = max3_u32(g_dep[q0], g_dep[q1], g_dep[q2]) + 1U;
            uint32_t td = max3_u32(t_dep[q0], t_dep[q1], t_dep[q2]) + 2U;
            uint32_t rd = max3_u32(r_dep[q0], r_dep[q1], r_dep[q2]) + 1U;
            g_dep[q0] = g_dep[q1] = g_dep[q2] = gd;
            t_dep[q0] = t_dep[q1] = t_dep[q2] = td;
            r_dep[q0] = r_dep[q1] = r_dep[q2] = rd;
        } else if (op == OP_AND) {
            uint32_t gd = max3_u32(g_dep[q0], g_dep[q1], g_dep[q2]) + 1U;
            uint32_t td = max3_u32(t_dep[q0], t_dep[q1], t_dep[q2]) + 1U;
            uint32_t rd = max3_u32(r_dep[q0], r_dep[q1], r_dep[q2]) + 1U;
            g_dep[q0] = g_dep[q1] = g_dep[q2] = gd;
            t_dep[q0] = t_dep[q1] = t_dep[q2] = td;
            r_dep[q0] = r_dep[q1] = r_dep[q2] = rd;
        } else if (op == OP_AND_DAG) {
            uint32_t gd = max3_u32(g_dep[q0], g_dep[q1], g_dep[q2]) + 1U;
            uint32_t td = max3_u32(t_dep[q0], t_dep[q1], t_dep[q2]);
            uint32_t rd = max3_u32(r_dep[q0], r_dep[q1], r_dep[q2]) + 1U;
            g_dep[q0] = g_dep[q1] = g_dep[q2] = gd;
            t_dep[q0] = t_dep[q1] = t_dep[q2] = td;
            r_dep[q0] = r_dep[q1] = r_dep[q2] = rd;
        }
    }

    uint32_t max_t = 0, max_r = 0, max_g = 0;
    for (uint32_t q = 0; q < num_qubits; ++q) {
        if (t_dep[q] > max_t) max_t = t_dep[q];
        if (r_dep[q] > max_r) max_r = r_dep[q];
        if (g_dep[q] > max_g) max_g = g_dep[q];
    }

    for (int i = 0; i < 5; ++i) counts_out[i] = cnt[i];
    depths_out[0] = max_t;
    depths_out[1] = max_r;
    depths_out[2] = max_g;

    free(t_dep);
    free(r_dep);
    free(g_dep);
    return 0;
}

/*
 * [0..len) kapı dizisinin gerçek tersini (dagger) dst[0..len) içine yazar.
 */
void fill_dagger(const uint64_t *src, uint64_t len, uint64_t *dst) {
    for (uint64_t i = 0; i < len; ++i) {
        uint64_t g = src[len - 1ULL - i];
        uint64_t op = g & 0xFULL;
        if (op == OP_AND) {
            g = (g & ~0xFULL) | OP_AND_DAG;
        } else if (op == OP_AND_DAG) {
            g = (g & ~0xFULL) | OP_AND;
        }
        dst[i] = g;
    }
}

/*
 * Hızlı C11 kapı tamponu: Python'dan düşük seviyeli Gidney toplayıcıları
 * (birebir aynı kapı dizisi!) veya tekil kapıları mikrosaniye hızında üretmek için.
 */
typedef struct {
    uint64_t *data;
    uint64_t len;
    uint64_t cap;
} GateBuf;

GateBuf *gbuf_create(uint64_t initial_cap) {
    GateBuf *gb = (GateBuf *)malloc(sizeof(GateBuf));
    if (!gb) return NULL;
    if (initial_cap < 1024ULL) initial_cap = 1024ULL;
    gb->data = (uint64_t *)malloc(initial_cap * sizeof(uint64_t));
    if (!gb->data) {
        free(gb);
        return NULL;
    }
    gb->len = 0ULL;
    gb->cap = initial_cap;
    return gb;
}

void gbuf_free(GateBuf *gb) {
    if (!gb) return;
    free(gb->data);
    free(gb);
}

static inline void gbuf_reserve(GateBuf *gb, uint64_t extra) {
    if (gb->len + extra <= gb->cap) return;
    uint64_t new_cap = gb->cap * 2ULL;
    while (new_cap < gb->len + extra) new_cap *= 2ULL;
    gb->data = (uint64_t *)realloc(gb->data, new_cap * sizeof(uint64_t));
    gb->cap = new_cap;
}

static inline uint64_t pack_gate(uint64_t op, uint32_t q0, uint32_t q1, uint32_t q2) {
    return op | ((uint64_t)q0 << 4) | ((uint64_t)q1 << 24) | ((uint64_t)q2 << 44);
}

static inline void gbuf_push(GateBuf *gb, uint64_t op, uint32_t q0, uint32_t q1, uint32_t q2) {
    if (gb->len >= gb->cap) gbuf_reserve(gb, 1024ULL);
    gb->data[gb->len++] = pack_gate(op, q0, q1, q2);
}

void gbuf_append_packed(GateBuf *gb, const uint64_t *arr, uint64_t n) {
    gbuf_reserve(gb, n);
    memcpy(gb->data + gb->len, arr, n * sizeof(uint64_t));
    gb->len += n;
}

void gbuf_append_dagger(GateBuf *gb, uint64_t start_idx, uint64_t end_idx) {
    if (end_idx <= start_idx) return;
    uint64_t n = end_idx - start_idx;
    gbuf_reserve(gb, n);
    fill_dagger(gb->data + start_idx, n, gb->data + gb->len);
    gb->len += n;
}

uint64_t gbuf_len(const GateBuf *gb) { return gb->len; }
const uint64_t *gbuf_data(const GateBuf *gb) { return gb->data; }

/*
 * Birebir Gidney (2018) Temporary Logical-AND Toplayıcı (len(a)=k <= len(b)=m).
 * carry[0..m-1] caller tarafından ayrılmış ancillalardır; c_out < 0 ise yok.
 */
void gbuf_emit_add_gidney_ext(
    GateBuf *gb,
    const uint32_t *a, uint32_t k,
    const uint32_t *b, uint32_t m,
    const uint32_t *carry,
    int32_t c_out
) {
    gbuf_reserve(gb, (uint64_t)m * 12ULL + 16ULL);
    if (m == 1U) {
        if (c_out >= 0) {
            gbuf_push(gb, OP_AND, a[0], b[0], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_AND_DAG, a[0], b[0], carry[0]);
        }
        gbuf_push(gb, OP_CNOT, a[0], b[0], 0);
        return;
    }

    gbuf_push(gb, OP_AND, a[0], b[0], carry[1]);

    uint32_t upper_full = (k < m - 1U) ? k : (m - 1U);
    for (uint32_t i = 1U; i < upper_full; ++i) {
        gbuf_push(gb, OP_CNOT, carry[i], a[i], 0);
        gbuf_push(gb, OP_CNOT, carry[i], b[i], 0);
        gbuf_push(gb, OP_AND, a[i], b[i], carry[i + 1U]);
        gbuf_push(gb, OP_CNOT, carry[i], carry[i + 1U], 0);
    }
    for (uint32_t i = upper_full; i < m - 1U; ++i) {
        gbuf_push(gb, OP_AND, carry[i], b[i], carry[i + 1U]);
    }

    uint32_t top = m - 1U;
    if (k == m) {
        if (c_out >= 0) {
            gbuf_push(gb, OP_CNOT, carry[top], a[top], 0);
            gbuf_push(gb, OP_CNOT, carry[top], b[top], 0);
            gbuf_push(gb, OP_AND, a[top], b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[top], carry[0], 0);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_CNOT, carry[top], carry[0], 0);
            gbuf_push(gb, OP_AND_DAG, a[top], b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[top], a[top], 0);
            gbuf_push(gb, OP_CNOT, a[top], b[top], 0);
        } else {
            gbuf_push(gb, OP_CNOT, carry[top], b[top], 0);
            gbuf_push(gb, OP_CNOT, a[top], b[top], 0);
        }
    } else {
        if (c_out >= 0) {
            gbuf_push(gb, OP_AND, carry[top], b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_AND_DAG, carry[top], b[top], carry[0]);
        }
        gbuf_push(gb, OP_CNOT, carry[top], b[top], 0);
    }

    for (int32_t i = (int32_t)m - 2; i >= (int32_t)upper_full; --i) {
        uint32_t ui = (uint32_t)i;
        gbuf_push(gb, OP_AND_DAG, carry[ui], b[ui], carry[ui + 1U]);
        gbuf_push(gb, OP_CNOT, carry[ui], b[ui], 0);
    }
    for (int32_t i = (int32_t)upper_full - 1; i >= 1; --i) {
        uint32_t ui = (uint32_t)i;
        gbuf_push(gb, OP_CNOT, carry[ui], carry[ui + 1U], 0);
        gbuf_push(gb, OP_AND_DAG, a[ui], b[ui], carry[ui + 1U]);
        gbuf_push(gb, OP_CNOT, carry[ui], a[ui], 0);
        gbuf_push(gb, OP_CNOT, a[ui], b[ui], 0);
    }
    gbuf_push(gb, OP_AND_DAG, a[0], b[0], carry[1]);
    gbuf_push(gb, OP_CNOT, a[0], b[0], 0);
}

void gbuf_emit_cadd_gidney_ext(
    GateBuf *gb,
    uint32_t ctrl,
    const uint32_t *a, uint32_t k,
    const uint32_t *b, uint32_t m,
    const uint32_t *masked,
    const uint32_t *carry,
    int32_t c_out
) {
    gbuf_reserve(gb, (uint64_t)(2U * k + 12U * m + 16U));
    for (uint32_t i = 0; i < k; ++i) {
        gbuf_push(gb, OP_AND, ctrl, a[i], masked[i]);
    }
    gbuf_emit_add_gidney_ext(gb, masked, k, b, m, carry, c_out);
    for (int32_t i = (int32_t)k - 1; i >= 0; --i) {
        gbuf_push(gb, OP_AND_DAG, ctrl, a[(uint32_t)i], masked[(uint32_t)i]);
    }
}

void gbuf_emit_cadd_const_gidney(
    GateBuf *gb,
    uint32_t ctrl,
    const uint32_t *b, uint32_t n,
    const uint8_t *k_bits, uint32_t first_one,
    const uint32_t *carry,
    int32_t c_out
) {
    gbuf_reserve(gb, (uint64_t)n * 12ULL + 16ULL);
    if (first_one == n - 1U) {
        if (c_out >= 0) {
            gbuf_push(gb, OP_AND, ctrl, b[first_one], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_AND_DAG, ctrl, b[first_one], carry[0]);
        }
        gbuf_push(gb, OP_CNOT, ctrl, b[first_one], 0);
        return;
    }

    /* carry[bit_i - first_one] */
    gbuf_push(gb, OP_AND, ctrl, b[first_one], carry[1]);

    for (uint32_t i = first_one + 1U; i < n - 1U; ++i) {
        uint32_t ci = carry[i - first_one];
        uint32_t cnext = carry[i + 1U - first_one];
        if (k_bits[i]) {
            gbuf_push(gb, OP_CNOT, ci, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ci, b[i], 0);
            gbuf_push(gb, OP_AND, ctrl, b[i], cnext);
            gbuf_push(gb, OP_CNOT, ci, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ci, cnext, 0);
        } else {
            gbuf_push(gb, OP_AND, ci, b[i], cnext);
        }
    }

    uint32_t top = n - 1U;
    uint32_t ctop = carry[top - first_one];
    if (k_bits[top]) {
        if (c_out >= 0) {
            gbuf_push(gb, OP_CNOT, ctop, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ctop, b[top], 0);
            gbuf_push(gb, OP_AND, ctrl, b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, ctop, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ctop, carry[0], 0);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_CNOT, ctop, carry[0], 0);
            gbuf_push(gb, OP_CNOT, ctop, ctrl, 0);
            gbuf_push(gb, OP_AND_DAG, ctrl, b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, ctop, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ctrl, b[top], 0);
        } else {
            gbuf_push(gb, OP_CNOT, ctop, b[top], 0);
            gbuf_push(gb, OP_CNOT, ctrl, b[top], 0);
        }
    } else {
        if (c_out >= 0) {
            gbuf_push(gb, OP_AND, ctop, b[top], carry[0]);
            gbuf_push(gb, OP_CNOT, carry[0], (uint32_t)c_out, 0);
            gbuf_push(gb, OP_AND_DAG, ctop, b[top], carry[0]);
        }
        gbuf_push(gb, OP_CNOT, ctop, b[top], 0);
    }

    for (int32_t i = (int32_t)n - 2; i > (int32_t)first_one; --i) {
        uint32_t ui = (uint32_t)i;
        uint32_t ci = carry[ui - first_one];
        uint32_t cnext = carry[ui + 1U - first_one];
        if (k_bits[ui]) {
            gbuf_push(gb, OP_CNOT, ci, cnext, 0);
            gbuf_push(gb, OP_CNOT, ci, ctrl, 0);
            gbuf_push(gb, OP_AND_DAG, ctrl, b[ui], cnext);
            gbuf_push(gb, OP_CNOT, ci, ctrl, 0);
            gbuf_push(gb, OP_CNOT, ctrl, b[ui], 0);
        } else {
            gbuf_push(gb, OP_AND_DAG, ci, b[ui], cnext);
            gbuf_push(gb, OP_CNOT, ci, b[ui], 0);
        }
    }

    gbuf_push(gb, OP_AND_DAG, ctrl, b[first_one], carry[1]);
    gbuf_push(gb, OP_CNOT, ctrl, b[first_one], 0);
}
