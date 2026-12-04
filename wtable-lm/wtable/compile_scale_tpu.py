"""High-throughput C++17 OpenMP + Dense Direct + 7-Stage Bloom Phase 1 compiler (30B -> 7.96 GiB).

Optimizations for CPU-quota-capped cloud VMs (e.g. Colab TPU VMs with 4-core cgroup quota):
  1. Cgroup-aware thread sizing (``cpu.max`` / ``cfs_quota_us``) prevents oversubscription.
  2. Dense in-RAM atomic ``ng2`` (4.0 GiB) & ``syn3`` (2.0 GiB) counters eliminate 100% of direct-channel
     sorting & disk spills, and are finalized + freed BEFORE the 7.96 GiB ``SparseTableBankFW`` allocates.
  3. Per-thread 64K-slot (1 MB) L2 ``HotSlot`` cache absorbs frequent pairs inline; only evictions
     query the lock-free 7-stage bit-packed Bloom cascade (``min_cnt=8``) and emit hashed ``.bin`` rows.
  4. Zero-copy ``array.array('i')`` tokenization buffer + incremental ``sp.csr_matrix`` geometry + ``geom_cache.npz``.
  5. Optional private Kaggle dataset upload (``--upload-kaggle-slug``) before CPU ``eval_pure_sparse``.
"""

from __future__ import annotations

import argparse
import array
import ctypes
import gc
import hashlib
import json
import math
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from compile_fw import ALL_CORPUS_CHANS, CORPUS_HASHED_CHANS, _CHAN_SEED, eval_pure_sparse
from eval_common import load_jsonl_docs
from hash_ops import (
    CHAN_NG3,
    encode_prob_u8_np,
    hash_ng6_np,
    hash_pack4_np,
)
from kb_fw import compile_kb_rules, write_kb_files
from sparse_engine import HASHED_TABLE_SPECS, SparseTableBankFW, TableConfig


_CPP_SOURCE = r'''
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <omp.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

static inline uint64_t splitmix64(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t hash_pack4(int chan_id, uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
    uint64_t key = (((uint64_t)chan_id & 0xFULL) << 60)
                 | ((a & 0x7FFFULL) << 45)
                 | ((b & 0x7FFFULL) << 30)
                 | ((c & 0x7FFFULL) << 15)
                 | (d & 0x7FFFULL);
    return splitmix64(key);
}

static inline uint64_t hash_ng6(uint64_t t_m5, uint64_t t_m4, uint64_t t_m3, uint64_t t_m2, uint64_t t_m1) {
    uint64_t h0 = hash_pack4(4, t_m5, t_m4, t_m3, 0);
    uint64_t tail = (((t_m2 & 0x7FFFULL) << 15) | (t_m1 & 0x7FFFULL)) ^ 0x243F6A8885A308D3ULL;
    return splitmix64(h0 ^ tail);
}

static inline int32_t extract_tag(uint64_t h) {
    return (int32_t)(uint32_t)(h >> 32);
}

static inline uint8_t encode_count_u8(double cnt) {
    long q = std::llrint(13.7 * std::log1p(std::max(cnt, 0.0)));
    if (q < 1) q = 1;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

static inline uint8_t encode_prob_u8(double prob) {
    double p = prob < 0.0 ? 0.0 : (prob > 1.0 ? 1.0 : prob);
    long q = std::llrint(255.0 * std::sqrt(p));
    if (p > 0.0 && q < 1) q = 1;
    if (q < 0) q = 0;
    if (q > 255) q = 255;
    return (uint8_t)q;
}

#pragma pack(push, 1)
struct Rec {
    uint64_t k;
    int16_t t;
    uint32_t c;
};
struct HotSlot {
    uint64_t k;
    uint32_t c;
    int16_t t;
    uint8_t ch;
    uint8_t used;
};
#pragma pack(pop)
static_assert(sizeof(Rec) == 14, "Rec must be tightly packed 14 bytes");
static_assert(sizeof(HotSlot) == 16, "HotSlot must be 16 bytes (64K slots = 1 MiB)");

struct BloomCascade {
    uint64_t* s[7];
    uint64_t mask[7];
    int bits[7];
    int n_stages;
    int min_cnt;
};

struct DirectAcc {
    uint16_t* ng2;
    uint16_t* syn3;
    int64_t vocab_size;
    int64_t syn_size;
    std::unordered_map<uint64_t, uint64_t> ng2_ovf;
    std::unordered_map<uint64_t, uint64_t> syn3_ovf;
};

static inline bool bloom_test(const uint64_t* arr, uint64_t mask, uint64_t h1, uint64_t h2) {
    uint64_t p0 = h1 & mask;
    if (!((__atomic_load_n(&arr[p0 >> 6], __ATOMIC_RELAXED) >> (p0 & 63)) & 1ULL)) return false;
    uint64_t p1 = ((h1 >> 20) ^ h2) & mask;
    if (!((__atomic_load_n(&arr[p1 >> 6], __ATOMIC_RELAXED) >> (p1 & 63)) & 1ULL)) return false;
    uint64_t p2 = ((h2 >> 17) ^ (h1 >> 37)) & mask;
    return ((__atomic_load_n(&arr[p2 >> 6], __ATOMIC_RELAXED) >> (p2 & 63)) & 1ULL) != 0ULL;
}

static inline void bloom_set(uint64_t* arr, uint64_t mask, uint64_t h1, uint64_t h2) {
    uint64_t p0 = h1 & mask;
    __atomic_fetch_or(&arr[p0 >> 6], 1ULL << (p0 & 63), __ATOMIC_RELAXED);
    uint64_t p1 = ((h1 >> 20) ^ h2) & mask;
    __atomic_fetch_or(&arr[p1 >> 6], 1ULL << (p1 & 63), __ATOMIC_RELAXED);
    uint64_t p2 = ((h2 >> 17) ^ (h1 >> 37)) & mask;
    __atomic_fetch_or(&arr[p2 >> 6], 1ULL << (p2 & 63), __ATOMIC_RELAXED);
}

static const uint64_t PAIR_SALT_U = 0xB8ADF34F976471E5ULL; // two's complement of -5139620278493026123
static const uint64_t BLOOM_SALT2_U = 7249183047519234811ULL;

static inline uint32_t bloom_step_pair(BloomCascade* bc, uint64_t chan_seed, uint64_t k, int16_t t, uint32_t c) {
    if (bc->min_cnt <= 1 || bc->n_stages == 0) return c;
    int max_s = bc->n_stages; // up to 7 (when min_cnt == 8)
    uint64_t h1 = splitmix64(k ^ ((uint64_t)((int64_t)t + 1) * PAIR_SALT_U) ^ chan_seed);
    uint64_t h2 = splitmix64(h1 ^ BLOOM_SALT2_U);

    // Check S0 first: most evictions are rare pairs and exit after probing S0 only.
    int s = 0;
    if (bloom_test(bc->s[0], bc->mask[0], h1, h2)) {
        s = 1;
        for (int st = 1; st < max_s; ++st) {
            if (bloom_test(bc->s[st], bc->mask[st], h1, h2)) {
                s = st + 1;
            } else {
                break;
            }
        }
    }
    if (s == max_s) {
        return c;
    }
    uint64_t tot = (uint64_t)s + (uint64_t)c;
    int target_s = tot >= (uint64_t)max_s ? max_s : (int)tot;
    for (int st = s; st < target_s; ++st) {
        bloom_set(bc->s[st], bc->mask[st], h1, h2);
    }
    if (tot >= (uint64_t)(max_s + 1)) {
        uint64_t em = tot - (uint64_t)max_s;
        return em > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)em;
    }
    return 0;
}

static void reduce_recs_inplace(std::vector<Rec>& v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end(), [](const Rec& a, const Rec& b) {
        return (a.k < b.k) || (a.k == b.k && a.t < b.t);
    });
    size_t w = 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i].k == v[w].k && v[i].t == v[w].t) {
            uint64_t sum = (uint64_t)v[w].c + (uint64_t)v[i].c;
            v[w].c = sum > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)sum;
        } else {
            ++w;
            v[w] = v[i];
        }
    }
    v.resize(w + 1);
}

static void write_all_fd(int fd, const void* buf, size_t nbytes) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t rem = nbytes;
    while (rem > 0) {
        ssize_t w = ::write(fd, p, rem);
        if (w <= 0) break;
        p += w;
        rem -= (size_t)w;
    }
}

static bool load_bin_recs(const char* path, std::vector<Rec>& v) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    ::fseeko(f, 0, SEEK_END);
    off_t sz = ::ftello(f);
    ::fseeko(f, 0, SEEK_SET);
    size_t n_rec = sz > 0 ? (size_t)(sz / (off_t)sizeof(Rec)) : 0;
    v.resize(n_rec);
    if (n_rec > 0) {
        size_t rd = std::fread(v.data(), sizeof(Rec), n_rec, f);
        v.resize(rd);
    }
    std::fclose(f);
    return true;
}

extern "C" {

void wfw_hash_selftest(
    const int64_t* a, const int64_t* b, const int64_t* c, const int64_t* d, const int64_t* e,
    int n, uint64_t* out_chans, uint64_t* out_ng6
) {
    for (int i = 0; i < n; ++i) {
        for (int ch = 1; ch <= 9; ++ch) {
            out_chans[(size_t)i * 9 + (ch - 1)] = hash_pack4(
                ch, (uint64_t)a[i], (uint64_t)b[i], (uint64_t)c[i], (uint64_t)d[i]
            );
        }
        out_ng6[i] = hash_ng6(
            (uint64_t)a[i], (uint64_t)b[i], (uint64_t)c[i], (uint64_t)d[i], (uint64_t)e[i]
        );
    }
}

void* wfw_direct_create(int64_t vocab_size, int64_t syn_size) {
    DirectAcc* da = new DirectAcc();
    da->vocab_size = vocab_size;
    da->syn_size = syn_size;
    size_t n_ng2 = (size_t)vocab_size * (size_t)vocab_size;
    size_t n_syn3 = (size_t)syn_size * (size_t)syn_size * (size_t)vocab_size;
    da->ng2 = (uint16_t*)std::calloc(n_ng2, sizeof(uint16_t));
    da->syn3 = (uint16_t*)std::calloc(n_syn3, sizeof(uint16_t));
    if (!da->ng2 || !da->syn3) {
        std::free(da->ng2);
        std::free(da->syn3);
        delete da;
        return nullptr;
    }
    return da;
}

void wfw_direct_free(void* ptr) {
    if (!ptr) return;
    DirectAcc* da = (DirectAcc*)ptr;
    std::free(da->ng2);
    std::free(da->syn3);
    delete da;
}

static inline uint32_t direct_read_count(
    const uint16_t* mat,
    const std::unordered_map<uint64_t, uint64_t>& ovf,
    size_t idx
) {
    uint16_t base = mat[idx];
    if (base < 60000U || ovf.empty()) return (uint32_t)base;
    auto it = ovf.find((uint64_t)idx);
    uint64_t tot = (uint64_t)base + (it != ovf.end() ? it->second : 0ULL);
    return tot > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)tot;
}

int wfw_direct_finalize(
    void* ptr, int min_cnt,
    int k_ng2, uint8_t* ng2_cnt, int16_t* ng2_tok, uint8_t* ng2_val,
    int k_syn3, uint8_t* syn3_cnt, int16_t* syn3_tok, uint8_t* syn3_val,
    int n_threads, uint64_t* out_ng2_occ, uint64_t* out_ng2_nz,
    uint64_t* out_syn3_occ, uint64_t* out_syn3_nz
) {
    if (!ptr) return -1;
    DirectAcc* da = (DirectAcc*)ptr;
    int64_t V = da->vocab_size;
    int64_t SS = da->syn_size * da->syn_size;
    if (n_threads < 1) n_threads = 1;

    std::memset(ng2_cnt, 0, (size_t)V);
    std::fill(ng2_tok, ng2_tok + (size_t)V * k_ng2, (int16_t)-1);
    std::memset(ng2_val, 0, (size_t)V * k_ng2);

    std::memset(syn3_cnt, 0, (size_t)SS);
    std::fill(syn3_tok, syn3_tok + (size_t)SS * k_syn3, (int16_t)-1);
    std::memset(syn3_val, 0, (size_t)SS * k_syn3);

    uint64_t ng2_occ = 0, ng2_nz = 0, syn3_occ = 0, syn3_nz = 0;

    auto finalize_matrix = [&](const uint16_t* mat, const std::unordered_map<uint64_t, uint64_t>& ovf,
                               int64_t n_rows, int k_w,
                               uint8_t* out_c, int16_t* out_t, uint8_t* out_v,
                               uint64_t& occ_out, uint64_t& nz_out) {
        uint64_t o = 0, nz = 0;
        #pragma omp parallel num_threads(n_threads) reduction(+:o, nz)
        {
            std::vector<std::pair<uint32_t, int16_t>> cand;
            cand.reserve(1024);
            #pragma omp for schedule(dynamic, 64)
            for (int64_t r = 0; r < n_rows; ++r) {
                size_t row_off = (size_t)r * (size_t)V;
                cand.clear();
                double grp_tot = 0.0;
                for (int64_t tok = 0; tok < V; ++tok) {
                    uint32_t cnt = direct_read_count(mat, ovf, row_off + (size_t)tok);
                    if (cnt >= (uint32_t)min_cnt) {
                        grp_tot += (double)cnt;
                        cand.emplace_back(cnt, (int16_t)tok);
                    }
                }
                if (cand.empty()) continue;
                size_t keep = cand.size() < (size_t)k_w ? cand.size() : (size_t)k_w;
                std::partial_sort(cand.begin(), cand.begin() + keep, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                                  });
                out_c[r] = encode_count_u8(grp_tot);
                double denom = grp_tot + 2.0;
                for (size_t j = 0; j < keep; ++j) {
                    out_t[(size_t)r * k_w + j] = cand[j].second;
                    out_v[(size_t)r * k_w + j] = encode_prob_u8((double)cand[j].first / denom);
                }
                ++o;
                nz += (uint64_t)keep;
            }
        }
        occ_out = o;
        nz_out = nz;
    };

    finalize_matrix(da->ng2, da->ng2_ovf, V, k_ng2, ng2_cnt, ng2_tok, ng2_val, ng2_occ, ng2_nz);
    finalize_matrix(da->syn3, da->syn3_ovf, SS, k_syn3, syn3_cnt, syn3_tok, syn3_val, syn3_occ, syn3_nz);

    if (out_ng2_occ) *out_ng2_occ = ng2_occ;
    if (out_ng2_nz) *out_ng2_nz = ng2_nz;
    if (out_syn3_occ) *out_syn3_occ = syn3_occ;
    if (out_syn3_nz) *out_syn3_nz = syn3_nz;
    return 0;
}

void* wfw_bloom_create(const int* bits7, int min_cnt) {
    BloomCascade* bc = new BloomCascade();
    bc->min_cnt = min_cnt;
    bc->n_stages = std::min(7, std::max(0, min_cnt - 1));
    for (int i = 0; i < 7; ++i) {
        bc->s[i] = nullptr;
        bc->mask[i] = 0;
        bc->bits[i] = 0;
    }
    for (int i = 0; i < bc->n_stages; ++i) {
        int b = std::max(10, bits7[i]);
        bc->bits[i] = b;
        uint64_t n_bits = 1ULL << b;
        bc->mask[i] = n_bits - 1ULL;
        size_t n_words = (size_t)(n_bits >> 6);
        bc->s[i] = (uint64_t*)std::calloc(n_words, sizeof(uint64_t));
        if (!bc->s[i]) {
            for (int j = 0; j < i; ++j) std::free(bc->s[j]);
            delete bc;
            return nullptr;
        }
    }
    return bc;
}

void wfw_bloom_free(void* ptr) {
    if (!ptr) return;
    BloomCascade* bc = (BloomCascade*)ptr;
    for (int i = 0; i < 7; ++i) {
        std::free(bc->s[i]);
    }
    delete bc;
}

int wfw_process_chunk(
    const int32_t* arr, int64_t n,
    const int16_t* syn_map, const int16_t* con_map, int64_t vocab_size, int syn_size,
    void* direct_ptr, void* bloom_ptr, const uint64_t* chan_seeds,
    const char* tmp_dir, int n_parts_hashed, int n_threads, uint64_t* out_emitted_rows
) {
    if (n < 10) return 0;
    DirectAcc* da = (DirectAcc*)direct_ptr;
    BloomCascade* bc = (BloomCascade*)bloom_ptr;
    if (!da || !bc) return -1;
    if (n_threads <= 0) n_threads = omp_get_max_threads();
    if (n_threads < 1) n_threads = 1;
    omp_set_num_threads(n_threads);

    // 9 hashed channels per thread partitioned across n_parts_hashed buckets.
    std::vector<std::vector<std::vector<Rec>>> thr_hashed_bins(
        n_threads, std::vector<std::vector<Rec>>(9 * n_parts_hashed)
    );
    std::vector<std::unordered_map<uint64_t, uint64_t>> thr_ng2_ovf((size_t)n_threads);
    std::vector<std::unordered_map<uint64_t, uint64_t>> thr_syn3_ovf((size_t)n_threads);
    const uint64_t mask_h = (uint64_t)(n_parts_hashed - 1);
    const size_t HOT_CAP = 65536;
    const size_t HOT_MASK = HOT_CAP - 1;

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();
        int64_t pos_s = 1 + (n - 1) * tid / nth;
        int64_t pos_e = 1 + (n - 1) * (tid + 1) / nth;

        // Heap-allocated 1 MiB L2 HotSlot table per worker thread (zero OpenMP stack risk).
        std::vector<HotSlot> hot(HOT_CAP);
        std::memset(hot.data(), 0, HOT_CAP * sizeof(HotSlot));
        auto& bins = thr_hashed_bins[tid];
        auto& local_ng2_ovf = thr_ng2_ovf[(size_t)tid];
        auto& local_syn3_ovf = thr_syn3_ovf[(size_t)tid];

        auto emit_hashed = [&](uint8_t ch, uint64_t k, int16_t t) {
            uint32_t slot = (uint32_t)(((k * 11400714819323198485ULL)
                                        ^ ((uint64_t)(uint16_t)t * 0x9E3779B97F4A7C15ULL)
                                        ^ ((uint64_t)ch * 0xBF58476D1CE4E5B9ULL)) >> 48) & HOT_MASK;
            HotSlot& hs = hot[slot];
            if (hs.used) {
                if (hs.k == k && hs.t == t && hs.ch == ch) {
                    if (hs.c < 0xFFFFFFFFU) ++hs.c;
                    return;
                }
                uint32_t ec = bloom_step_pair(bc, chan_seeds[hs.ch], hs.k, hs.t, hs.c);
                if (ec > 0) {
                    int pt = (int)((hs.k >> 24) & mask_h);
                    bins[(size_t)hs.ch * n_parts_hashed + pt].push_back({hs.k, hs.t, ec});
                }
            }
            hs.k = k;
            hs.c = 1U;
            hs.t = t;
            hs.ch = ch;
            hs.used = 1U;
        };

        int run_len = 0;
        for (int64_t b = 1; b <= 10 && (pos_s - b) >= 0; ++b) {
            if (arr[pos_s - b] == 0) break;
            ++run_len;
        }

        for (int64_t p = pos_s; p < pos_e; ++p) {
            int32_t y = arr[p];
            if (y <= 0 || y >= vocab_size) {
                run_len = 0;
                continue;
            }
            ++run_len;
            int16_t yt = (int16_t)y;
            int32_t t1 = arr[p - 1];
            if (t1 >= 0 && t1 < vocab_size) {
                size_t ng_idx = (size_t)t1 * (size_t)vocab_size + (size_t)y;
                if (__atomic_load_n(&da->ng2[ng_idx], __ATOMIC_RELAXED) < 60000U) {
                    __atomic_fetch_add(&da->ng2[ng_idx], (uint16_t)1U, __ATOMIC_RELAXED);
                } else {
                    local_ng2_ovf[(uint64_t)ng_idx] += 1ULL;
                }
            }

            if (run_len >= 3) {
                int32_t t2 = arr[p - 2];
                int64_t s2 = syn_map[t2], s1 = syn_map[t1];
                size_t syn_idx = ((size_t)s2 * (size_t)syn_size + (size_t)s1) * (size_t)vocab_size + (size_t)y;
                if (__atomic_load_n(&da->syn3[syn_idx], __ATOMIC_RELAXED) < 60000U) {
                    __atomic_fetch_add(&da->syn3[syn_idx], (uint16_t)1U, __ATOMIC_RELAXED);
                } else {
                    local_syn3_ovf[(uint64_t)syn_idx] += 1ULL;
                }

                emit_hashed(0, hash_pack4(1, t2, t1), yt); // ng3
                int64_t c1 = con_map[t1], c_p2 = con_map[t2];
                emit_hashed(8, hash_pack4(9, c_p2, c1), yt); // concept_pair d=1

                if (run_len >= 4) {
                    int32_t t3 = arr[p - 3];
                    int64_t s3 = syn_map[t3], c_p3 = con_map[t3];
                    emit_hashed(1, hash_pack4(2, t3, t2, t1), yt); // ng4
                    emit_hashed(4, hash_pack4(5, t3, t1), yt);     // skip2
                    emit_hashed(7, hash_pack4(8, s3, s2, s1), yt); // syn4
                    emit_hashed(8, hash_pack4(9, c_p3, c1), yt);   // concept_pair d=2

                    if (run_len >= 5) {
                        int32_t t4 = arr[p - 4];
                        emit_hashed(2, hash_pack4(3, t4, t3, t2, t1), yt); // ng5
                        emit_hashed(5, hash_pack4(6, t4, t1), yt);         // skip3
                        emit_hashed(6, hash_pack4(7, t4, t2), yt);         // skip_tri

                        if (run_len >= 6) {
                            int32_t t5 = arr[p - 5];
                            emit_hashed(3, hash_ng6(t5, t4, t3, t2, t1), yt); // ng6
                            emit_hashed(8, hash_pack4(9, con_map[t5], c1), yt); // d=4

                            if (run_len >= 10) {
                                int32_t t9 = arr[p - 9];
                                emit_hashed(8, hash_pack4(9, con_map[t9], c1), yt); // d=8
                            }
                        }
                    }
                }
            }
        }

        // Flush remaining HotSlot counts into Bloom -> thread partition bins.
        for (size_t i = 0; i < HOT_CAP; ++i) {
            const HotSlot& hs = hot[i];
            if (!hs.used) continue;
            uint32_t ec = bloom_step_pair(bc, chan_seeds[hs.ch], hs.k, hs.t, hs.c);
            if (ec > 0) {
                int pt = (int)((hs.k >> 24) & mask_h);
                bins[(size_t)hs.ch * n_parts_hashed + pt].push_back({hs.k, hs.t, ec});
            }
        }
    }

    for (int t = 0; t < n_threads; ++t) {
        for (const auto& kv : thr_ng2_ovf[(size_t)t]) da->ng2_ovf[kv.first] += kv.second;
        for (const auto& kv : thr_syn3_ovf[(size_t)t]) da->syn3_ovf[kv.first] += kv.second;
    }

    static const char* HASHED_NAMES[9] = {
        "ng3", "ng4", "ng5", "ng6", "skip2", "skip3", "skip_tri", "syn4", "concept_pair"
    };

    uint64_t total_emitted = 0;

    #pragma omp parallel for schedule(dynamic) reduction(+:total_emitted) num_threads(n_threads)
    for (int idx = 0; idx < 9 * n_parts_hashed; ++idx) {
        int ch = idx / n_parts_hashed;
        int pt = idx % n_parts_hashed;
        size_t tot_sz = 0;
        for (int t = 0; t < n_threads; ++t) tot_sz += thr_hashed_bins[t][idx].size();
        if (tot_sz == 0) continue;
        std::vector<Rec> merged;
        merged.reserve(tot_sz);
        for (int t = 0; t < n_threads; ++t) {
            auto& v = thr_hashed_bins[t][idx];
            merged.insert(merged.end(), v.begin(), v.end());
            std::vector<Rec>().swap(v);
        }
        reduce_recs_inplace(merged);
        char path[1024];
        std::snprintf(path, sizeof(path), "%s/%s_p%02d.bin", tmp_dir, HASHED_NAMES[ch], pt);
        int fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND, 0644);
        if (fd >= 0) {
            write_all_fd(fd, merged.data(), merged.size() * sizeof(Rec));
            ::close(fd);
            total_emitted += (uint64_t)merged.size();
        }
    }

    if (out_emitted_rows) *out_emitted_rows = total_emitted;
    return 0;
}

int wfw_compact_tmp_shards(
    const char* tmp_dir, int n_parts_hashed, int n_threads, uint64_t* out_bytes_after
) {
    static const char* HASHED_NAMES[9] = {
        "ng3", "ng4", "ng5", "ng6", "skip2", "skip3", "skip_tri", "syn4", "concept_pair"
    };
    if (n_threads < 1) n_threads = 1;
    uint64_t tot_bytes = 0;

    #pragma omp parallel for schedule(dynamic) reduction(+:tot_bytes) num_threads(n_threads)
    for (int idx = 0; idx < 9 * n_parts_hashed; ++idx) {
        char path[1024];
        std::snprintf(path, sizeof(path), "%s/%s_p%02d.bin", tmp_dir, HASHED_NAMES[idx / n_parts_hashed], idx % n_parts_hashed);
        std::vector<Rec> v;
        if (!load_bin_recs(path, v) || v.empty()) continue;
        reduce_recs_inplace(v);
        int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) {
            size_t nb = v.size() * sizeof(Rec);
            write_all_fd(fd, v.data(), nb);
            ::close(fd);
            tot_bytes += (uint64_t)nb;
        }
    }
    if (out_bytes_after) *out_bytes_after = tot_bytes;
    return 0;
}

struct GroupEntry {
    uint64_t k;
    double tot;
    int16_t tok[8];
    uint8_t val[8];
};

int wfw_finalize_hashed(
    const char* tmp_dir, const char* chan_name, int n_parts,
    int cms_offset, int min_cnt, int64_t m_cap, int k_width,
    double max_fill_ratio, int n_part_threads,
    int32_t* tbl_tag, uint8_t* tbl_cnt, int16_t* tbl_tok, uint8_t* tbl_val,
    uint64_t* out_inserted, uint64_t* out_drops
) {
    if (k_width > 8) return -1;
    std::memset(tbl_tag, 0, (size_t)m_cap * sizeof(int32_t));
    std::memset(tbl_cnt, 0, (size_t)m_cap * sizeof(uint8_t));
    std::fill(tbl_tok, tbl_tok + (size_t)m_cap * k_width, (int16_t)-1);
    std::memset(tbl_val, 0, (size_t)m_cap * k_width * sizeof(uint8_t));

    int64_t max_part_groups = (int64_t)std::ceil(0.75 * (double)m_cap / (double)n_parts);
    std::vector<std::vector<GroupEntry>> part_buckets((size_t)n_parts);
    if (n_part_threads < 1) n_part_threads = 1;

    #pragma omp parallel for schedule(dynamic) num_threads(n_part_threads)
    for (int p = 0; p < n_parts; ++p) {
        char path[1024];
        std::snprintf(path, sizeof(path), "%s/%s_p%02d.bin", tmp_dir, chan_name, p);
        std::vector<Rec> v;
        if (!load_bin_recs(path, v)) continue;
        ::unlink(path);
        if (v.empty()) continue;

        reduce_recs_inplace(v);
        if (cms_offset > 0 || min_cnt > 1) {
            size_t w = 0;
            for (size_t i = 0; i < v.size(); ++i) {
                uint64_t nc = (uint64_t)v[i].c + (uint64_t)cms_offset;
                if (nc >= (uint64_t)min_cnt) {
                    v[i].c = nc > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)nc;
                    v[w++] = v[i];
                }
            }
            v.resize(w);
        }
        if (v.empty()) continue;

        std::vector<GroupEntry> groups;
        groups.reserve(std::min<size_t>(v.size(), (size_t)max_part_groups * 2 + 64));
        size_t i = 0;
        while (i < v.size()) {
            size_t j = i + 1;
            double grp_tot = (double)v[i].c;
            while (j < v.size() && v[j].k == v[i].k) {
                grp_tot += (double)v[j].c;
                ++j;
            }
            size_t len = j - i;
            size_t keep = len < (size_t)k_width ? len : (size_t)k_width;
            std::partial_sort(v.begin() + i, v.begin() + i + keep, v.begin() + j,
                              [](const Rec& a, const Rec& b) { return a.c > b.c; });
            GroupEntry g;
            g.k = v[i].k;
            g.tot = grp_tot;
            for (int r = 0; r < 8; ++r) {
                g.tok[r] = -1;
                g.val[r] = 0;
            }
            double denom = grp_tot + 2.0;
            for (size_t r = 0; r < keep; ++r) {
                g.tok[r] = v[i + r].t;
                g.val[r] = encode_prob_u8((double)v[i + r].c / denom);
            }
            groups.push_back(g);
            i = j;
        }
        std::vector<Rec>().swap(v);

        if ((int64_t)groups.size() > max_part_groups) {
            std::nth_element(groups.begin(), groups.begin() + max_part_groups, groups.end(),
                             [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });
            groups.resize((size_t)max_part_groups);
        }
        part_buckets[p].swap(groups);
    }

    size_t total_g = 0;
    for (int p = 0; p < n_parts; ++p) total_g += part_buckets[p].size();
    std::vector<GroupEntry> all_g;
    all_g.reserve(total_g);
    for (int p = 0; p < n_parts; ++p) {
        all_g.insert(all_g.end(), part_buckets[p].begin(), part_buckets[p].end());
        std::vector<GroupEntry>().swap(part_buckets[p]);
    }

    size_t max_global = (size_t)std::floor(max_fill_ratio * (double)m_cap);
    if (all_g.size() > max_global) {
        std::nth_element(all_g.begin(), all_g.begin() + max_global, all_g.end(),
                         [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });
        all_g.resize(max_global);
    }
    std::sort(all_g.begin(), all_g.end(),
              [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });

    uint64_t mask = (uint64_t)(m_cap - 1);
    uint64_t inserted = 0, drops = 0;
    for (const GroupEntry& g : all_g) {
        bool placed = false;
        int32_t tag = extract_tag(g.k);
        for (uint64_t step = 0; step < 8; ++step) {
            uint64_t slot = (g.k + step) & mask;
            if (tbl_cnt[slot] == 0) {
                tbl_tag[slot] = tag;
                tbl_cnt[slot] = encode_count_u8(g.tot);
                for (int r = 0; r < k_width; ++r) {
                    tbl_tok[(size_t)slot * k_width + r] = g.tok[r];
                    tbl_val[(size_t)slot * k_width + r] = g.val[r];
                }
                ++inserted;
                placed = true;
                break;
            }
        }
        if (!placed) ++drops;
    }

    if (out_inserted) *out_inserted = inserted;
    if (out_drops) *out_drops = drops;
    return 0;
}

static const uint64_t WBIN_MAGIC = 0x57465742494E3031ULL;

static bool pread_all_fd(int fd, void* buf, size_t nbytes, off_t offset) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = ::pread(fd, p + got, nbytes - got, offset + (off_t)got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += (size_t)r;
    }
    return true;
}

int wfw_direct_export_topk(
    void* ptr, int top_k,
    uint64_t* ng2_tot, int16_t* ng2_tok, uint32_t* ng2_cnt,
    uint64_t* syn3_tot, int16_t* syn3_tok, uint32_t* syn3_cnt,
    int n_threads
) {
    if (!ptr || top_k < 1) return -1;
    DirectAcc* da = (DirectAcc*)ptr;
    int64_t V = da->vocab_size;
    int64_t SS = da->syn_size * da->syn_size;
    if (n_threads < 1) n_threads = 1;

    std::memset(ng2_tot, 0, (size_t)V * sizeof(uint64_t));
    std::fill(ng2_tok, ng2_tok + (size_t)V * top_k, (int16_t)-1);
    std::memset(ng2_cnt, 0, (size_t)V * top_k * sizeof(uint32_t));

    std::memset(syn3_tot, 0, (size_t)SS * sizeof(uint64_t));
    std::fill(syn3_tok, syn3_tok + (size_t)SS * top_k, (int16_t)-1);
    std::memset(syn3_cnt, 0, (size_t)SS * top_k * sizeof(uint32_t));

    auto export_matrix = [&](const uint16_t* mat, const std::unordered_map<uint64_t, uint64_t>& ovf,
                             int64_t n_rows, uint64_t* out_tot, int16_t* out_tok, uint32_t* out_cnt) {
        #pragma omp parallel num_threads(n_threads)
        {
            std::vector<std::pair<uint32_t, int16_t>> nz;
            nz.reserve(128);
            #pragma omp for schedule(dynamic, 64)
            for (int64_t r = 0; r < n_rows; ++r) {
                size_t row_off = (size_t)r * (size_t)V;
                nz.clear();
                uint64_t rtot = 0;
                for (int64_t y = 0; y < V; ++y) {
                    uint32_t c = direct_read_count(mat, ovf, row_off + (size_t)y);
                    if (c > 0) {
                        rtot += (uint64_t)c;
                        nz.push_back({c, (int16_t)y});
                    }
                }
                out_tot[r] = rtot;
                if (!nz.empty()) {
                    size_t keep = nz.size() < (size_t)top_k ? nz.size() : (size_t)top_k;
                    std::partial_sort(nz.begin(), nz.begin() + keep, nz.end(),
                                      [](const auto& a, const auto& b) {
                                          return a.first != b.first ? a.first > b.first : a.second < b.second;
                                      });
                    for (size_t i = 0; i < keep; ++i) {
                        out_tok[(size_t)r * (size_t)top_k + i] = nz[i].second;
                        out_cnt[(size_t)r * (size_t)top_k + i] = nz[i].first;
                    }
                }
            }
        }
    };

    export_matrix(da->ng2, da->ng2_ovf, V, ng2_tot, ng2_tok, ng2_cnt);
    export_matrix(da->syn3, da->syn3_ovf, SS, syn3_tot, syn3_tok, syn3_cnt);
    return 0;
}

int wfw_export_worker_wbin(
    const char* tmp_dir, const char* chan_name, int n_parts,
    int cms_offset, int worker_min_cnt, int k_keep_per_ctx, int n_part_threads,
    const char* out_wbin_path, uint64_t* out_kept_recs, uint64_t* out_groups
) {
    if (n_parts < 1 || k_keep_per_ctx < 1) return -1;
    if (n_part_threads < 1) n_part_threads = 1;
    std::vector<std::vector<Rec>> part_out((size_t)n_parts);
    uint64_t tot_groups = 0;

    #pragma omp parallel for schedule(dynamic) reduction(+:tot_groups) num_threads(n_part_threads)
    for (int p = 0; p < n_parts; ++p) {
        char path[1024];
        std::snprintf(path, sizeof(path), "%s/%s_p%02d.bin", tmp_dir, chan_name, p);
        std::vector<Rec> v;
        if (!load_bin_recs(path, v)) continue;
        ::unlink(path);
        if (v.empty()) continue;

        reduce_recs_inplace(v);
        if (cms_offset > 0 || worker_min_cnt > 1) {
            size_t w = 0;
            for (size_t i = 0; i < v.size(); ++i) {
                uint64_t nc = (uint64_t)v[i].c + (uint64_t)cms_offset;
                if (nc >= (uint64_t)worker_min_cnt) {
                    v[i].c = nc > 0xFFFFFFFFULL ? 0xFFFFFFFFU : (uint32_t)nc;
                    v[w++] = v[i];
                }
            }
            v.resize(w);
        }
        if (v.empty()) continue;

        std::vector<Rec> kept;
        kept.reserve(v.size());
        size_t i = 0;
        while (i < v.size()) {
            size_t j = i + 1;
            while (j < v.size() && v[j].k == v[i].k) ++j;
            size_t len = j - i;
            size_t keep = len < (size_t)k_keep_per_ctx ? len : (size_t)k_keep_per_ctx;
            if (keep < len) {
                std::partial_sort(v.begin() + i, v.begin() + i + keep, v.begin() + j,
                                  [](const Rec& a, const Rec& b) { return a.c > b.c; });
            }
            for (size_t r = 0; r < keep; ++r) kept.push_back(v[i + r]);
            ++tot_groups;
            i = j;
        }
        kept.shrink_to_fit();
        part_out[(size_t)p].swap(kept);
    }

    int fd = ::open(out_wbin_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -2;

    std::vector<uint64_t> offsets((size_t)n_parts, 0ULL);
    std::vector<uint64_t> counts((size_t)n_parts, 0ULL);
    size_t hdr_bytes = 16ULL + (size_t)n_parts * 16ULL;
    std::vector<uint8_t> hdr(hdr_bytes, 0);
    write_all_fd(fd, hdr.data(), hdr_bytes);

    uint64_t cur_off = (uint64_t)hdr_bytes;
    uint64_t tot_recs = 0;
    for (int p = 0; p < n_parts; ++p) {
        offsets[(size_t)p] = cur_off;
        counts[(size_t)p] = (uint64_t)part_out[(size_t)p].size();
        if (!part_out[(size_t)p].empty()) {
            size_t nb = part_out[(size_t)p].size() * sizeof(Rec);
            write_all_fd(fd, part_out[(size_t)p].data(), nb);
            cur_off += (uint64_t)nb;
            tot_recs += (uint64_t)part_out[(size_t)p].size();
            std::vector<Rec>().swap(part_out[(size_t)p]);
        }
    }

    uint32_t np32 = (uint32_t)n_parts;
    uint32_t rsz32 = (uint32_t)sizeof(Rec);
    std::memcpy(hdr.data(), &WBIN_MAGIC, 8);
    std::memcpy(hdr.data() + 8, &np32, 4);
    std::memcpy(hdr.data() + 12, &rsz32, 4);
    std::memcpy(hdr.data() + 16, offsets.data(), (size_t)n_parts * 8ULL);
    std::memcpy(hdr.data() + 16 + (size_t)n_parts * 8ULL, counts.data(), (size_t)n_parts * 8ULL);
    ::lseek(fd, 0, SEEK_SET);
    write_all_fd(fd, hdr.data(), hdr_bytes);
    ::close(fd);

    if (out_kept_recs) *out_kept_recs = tot_recs;
    if (out_groups) *out_groups = tot_groups;
    return 0;
}

int wfw_merge_channel_wbins(
    const char* const* wbin_paths, int n_workers, int n_parts,
    int global_min_cnt, int64_t m_cap, int k_width,
    double max_fill_ratio, int n_part_threads,
    int32_t* tbl_tag, uint8_t* tbl_cnt, int16_t* tbl_tok, uint8_t* tbl_val,
    uint64_t* out_inserted, uint64_t* out_drops
) {
    if (k_width > 8 || n_workers < 1 || n_parts < 1) return -1;
    if (n_part_threads < 1) n_part_threads = 1;

    std::memset(tbl_tag, 0, (size_t)m_cap * sizeof(int32_t));
    std::memset(tbl_cnt, 0, (size_t)m_cap * sizeof(uint8_t));
    std::fill(tbl_tok, tbl_tok + (size_t)m_cap * k_width, (int16_t)-1);
    std::memset(tbl_val, 0, (size_t)m_cap * k_width * sizeof(uint8_t));

    std::vector<int> fds((size_t)n_workers, -1);
    std::vector<std::vector<uint64_t>> w_offsets((size_t)n_workers, std::vector<uint64_t>((size_t)n_parts, 0));
    std::vector<std::vector<uint64_t>> w_counts((size_t)n_workers, std::vector<uint64_t>((size_t)n_parts, 0));
    size_t hdr_bytes = 16ULL + (size_t)n_parts * 16ULL;

    auto close_all = [&]() {
        for (int fd : fds) {
            if (fd >= 0) ::close(fd);
        }
    };

    for (int w = 0; w < n_workers; ++w) {
        int fd = ::open(wbin_paths[w], O_RDONLY);
        if (fd < 0) {
            close_all();
            return -2;
        }
        fds[(size_t)w] = fd;
        std::vector<uint8_t> hdr(hdr_bytes);
        if (!pread_all_fd(fd, hdr.data(), hdr_bytes, 0)) {
            close_all();
            return -3;
        }
        uint64_t magic = 0;
        uint32_t np32 = 0, rsz32 = 0;
        std::memcpy(&magic, hdr.data(), 8);
        std::memcpy(&np32, hdr.data() + 8, 4);
        std::memcpy(&rsz32, hdr.data() + 12, 4);
        if (magic != WBIN_MAGIC || np32 != (uint32_t)n_parts || rsz32 != (uint32_t)sizeof(Rec)) {
            close_all();
            return -4;
        }
        std::memcpy(w_offsets[(size_t)w].data(), hdr.data() + 16, (size_t)n_parts * 8ULL);
        std::memcpy(w_counts[(size_t)w].data(), hdr.data() + 16 + (size_t)n_parts * 8ULL, (size_t)n_parts * 8ULL);

        struct stat st;
        uint64_t fsz = (::fstat(fd, &st) == 0 && st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
        uint64_t trunc_recs = 0ULL;
        for (int p = 0; p < n_parts; ++p) {
            uint64_t cnt = w_counts[(size_t)w][(size_t)p];
            if (cnt > 0) {
                uint64_t off = w_offsets[(size_t)w][(size_t)p];
                uint64_t avail_recs = (fsz > off) ? ((fsz - off) / (uint64_t)sizeof(Rec)) : 0ULL;
                if (avail_recs < cnt) {
                    trunc_recs += (cnt - avail_recs);
                    w_counts[(size_t)w][(size_t)p] = avail_recs;
                }
            }
        }
        if (trunc_recs > 0) {
            std::fprintf(
                stderr,
                "[merge warn] truncated wbin %s: fsz=%llu clamped %llu recs\n",
                wbin_paths[w],
                (unsigned long long)fsz,
                (unsigned long long)trunc_recs
            );
        }
    }

    int64_t max_part_groups = (int64_t)std::ceil(0.68 * (double)m_cap / (double)n_parts);
    if (max_part_groups < 1) max_part_groups = 1;
    std::vector<std::vector<GroupEntry>> part_buckets((size_t)n_parts);
    int io_err = 0;

    struct PartReader {
        int fd = -1;
        uint64_t file_off = 0;
        uint64_t rem = 0;
        size_t pos = 0;
        size_t len = 0;
        bool err = false;
        std::vector<Rec> buf;
        bool refill() {
            pos = 0;
            len = 0;
            if (rem == 0 || err) return false;
            size_t take = rem < (uint64_t)65536 ? (size_t)rem : (size_t)65536;
            buf.resize(take);
            if (!pread_all_fd(fd, buf.data(), take * sizeof(Rec), (off_t)file_off)) {
                err = true;
                rem = 0;
                return false;
            }
            file_off += (uint64_t)(take * sizeof(Rec));
            rem -= (uint64_t)take;
            len = take;
            return true;
        }
        bool has() {
            if (pos < len) return true;
            return refill();
        }
        const Rec& cur() const { return buf[pos]; }
        void next() { ++pos; }
    };
    struct HeapItem {
        uint64_t k;
        int w;
    };
    auto heap_gt = [](const HeapItem& a, const HeapItem& b) { return a.k > b.k; };

    #pragma omp parallel for schedule(dynamic) num_threads(n_part_threads)
    for (int p = 0; p < n_parts; ++p) {
        if (__atomic_load_n(&io_err, __ATOMIC_RELAXED) != 0) continue;
        size_t tot_recs = 0;
        for (int w = 0; w < n_workers; ++w) tot_recs += (size_t)w_counts[(size_t)w][(size_t)p];
        if (tot_recs == 0) continue;

        std::vector<PartReader> readers((size_t)n_workers);
        std::vector<HeapItem> heap;
        heap.reserve((size_t)n_workers);
        for (int w = 0; w < n_workers; ++w) {
            uint64_t cnt = w_counts[(size_t)w][(size_t)p];
            if (cnt == 0) continue;
            readers[(size_t)w].fd = fds[(size_t)w];
            readers[(size_t)w].file_off = w_offsets[(size_t)w][(size_t)p];
            readers[(size_t)w].rem = cnt;
            if (readers[(size_t)w].has()) {
                heap.push_back({readers[(size_t)w].cur().k, w});
                std::push_heap(heap.begin(), heap.end(), heap_gt);
            } else if (readers[(size_t)w].err) {
                __atomic_store_n(&io_err, -5, __ATOMIC_RELAXED);
                break;
            }
        }
        if (__atomic_load_n(&io_err, __ATOMIC_RELAXED) != 0 || heap.empty()) continue;

        size_t flush_hi = (size_t)max_part_groups * 2 + 64;
        std::vector<GroupEntry> groups;
        std::vector<std::pair<int16_t, uint64_t>> tok_cnts;
        tok_cnts.reserve(64);

        while (!heap.empty()) {
            uint64_t cur_k = heap.front().k;
            tok_cnts.clear();
            while (!heap.empty() && heap.front().k == cur_k) {
                std::pop_heap(heap.begin(), heap.end(), heap_gt);
                int w = heap.back().w;
                heap.pop_back();
                while (readers[(size_t)w].has() && readers[(size_t)w].cur().k == cur_k) {
                    Rec r = readers[(size_t)w].cur();
                    readers[(size_t)w].next();
                    bool found_t = false;
                    for (auto& kv : tok_cnts) {
                        if (kv.first == r.t) {
                            kv.second += (uint64_t)r.c;
                            found_t = true;
                            break;
                        }
                    }
                    if (!found_t) tok_cnts.push_back({r.t, (uint64_t)r.c});
                }
                if (readers[(size_t)w].err) {
                    __atomic_store_n(&io_err, -5, __ATOMIC_RELAXED);
                    break;
                }
                if (readers[(size_t)w].has()) {
                    heap.push_back({readers[(size_t)w].cur().k, w});
                    std::push_heap(heap.begin(), heap.end(), heap_gt);
                } else if (readers[(size_t)w].err) {
                    __atomic_store_n(&io_err, -5, __ATOMIC_RELAXED);
                    break;
                }
            }
            if (__atomic_load_n(&io_err, __ATOMIC_RELAXED) != 0) break;

            if (global_min_cnt > 1) {
                size_t tw = 0;
                for (size_t i = 0; i < tok_cnts.size(); ++i) {
                    if (tok_cnts[i].second >= (uint64_t)global_min_cnt) {
                        tok_cnts[tw++] = tok_cnts[i];
                    }
                }
                tok_cnts.resize(tw);
            }
            if (tok_cnts.empty()) continue;

            double grp_tot = 0.0;
            for (const auto& kv : tok_cnts) grp_tot += (double)kv.second;
            size_t keep = tok_cnts.size() < (size_t)k_width ? tok_cnts.size() : (size_t)k_width;
            auto cmp_tok = [](const std::pair<int16_t, uint64_t>& a, const std::pair<int16_t, uint64_t>& b) {
                return a.second != b.second ? a.second > b.second : a.first < b.first;
            };
            if (keep < tok_cnts.size()) {
                std::partial_sort(tok_cnts.begin(), tok_cnts.begin() + keep, tok_cnts.end(), cmp_tok);
            } else {
                std::sort(tok_cnts.begin(), tok_cnts.end(), cmp_tok);
            }

            GroupEntry g;
            g.k = cur_k;
            g.tot = grp_tot;
            for (int r = 0; r < 8; ++r) {
                g.tok[r] = -1;
                g.val[r] = 0;
            }
            double denom = grp_tot + 2.0;
            for (size_t r = 0; r < keep; ++r) {
                g.tok[r] = tok_cnts[r].first;
                g.val[r] = encode_prob_u8((double)tok_cnts[r].second / denom);
            }
            groups.push_back(g);

            if (groups.size() >= flush_hi) {
                std::nth_element(groups.begin(), groups.begin() + max_part_groups, groups.end(),
                                 [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });
                groups.resize((size_t)max_part_groups);
            }
        }
        if (__atomic_load_n(&io_err, __ATOMIC_RELAXED) != 0) continue;

        if ((int64_t)groups.size() > max_part_groups) {
            std::nth_element(groups.begin(), groups.begin() + max_part_groups, groups.end(),
                             [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });
            groups.resize((size_t)max_part_groups);
        }
        std::vector<GroupEntry> exact(groups.begin(), groups.end());
        part_buckets[(size_t)p].swap(exact);
    }

    close_all();
    if (io_err != 0) return io_err;

    size_t total_g = 0;
    for (int p = 0; p < n_parts; ++p) total_g += part_buckets[(size_t)p].size();
    std::vector<GroupEntry> all_g;
    all_g.reserve(total_g);
    for (int p = 0; p < n_parts; ++p) {
        all_g.insert(all_g.end(), part_buckets[(size_t)p].begin(), part_buckets[(size_t)p].end());
        std::vector<GroupEntry>().swap(part_buckets[(size_t)p]);
    }

    size_t max_global = (size_t)std::floor(max_fill_ratio * (double)m_cap);
    if (all_g.size() > max_global) {
        std::nth_element(all_g.begin(), all_g.begin() + max_global, all_g.end(),
                         [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });
        all_g.resize(max_global);
    }
    std::sort(all_g.begin(), all_g.end(),
              [](const GroupEntry& a, const GroupEntry& b) { return a.tot > b.tot; });

    uint64_t mask = (uint64_t)(m_cap - 1);
    uint64_t inserted = 0, drops = 0;
    for (const GroupEntry& g : all_g) {
        bool placed = false;
        int32_t tag = extract_tag(g.k);
        for (uint64_t step = 0; step < 8; ++step) {
            uint64_t slot = (g.k + step) & mask;
            if (tbl_cnt[slot] == 0) {
                tbl_tag[slot] = tag;
                tbl_cnt[slot] = encode_count_u8(g.tot);
                for (int r = 0; r < k_width; ++r) {
                    tbl_tok[(size_t)slot * k_width + r] = g.tok[r];
                    tbl_val[(size_t)slot * k_width + r] = g.val[r];
                }
                ++inserted;
                placed = true;
                break;
            }
        }
        if (!placed) ++drops;
    }

    if (out_inserted) *out_inserted = inserted;
    if (out_drops) *out_drops = drops;
    return 0;
}

} // extern "C"
'''


def _effective_cpus() -> int:
    """Detect effective CPU count honoring Linux cgroup v2/v1 CPU bandwidth quotas."""
    n = os.cpu_count() or 4
    try:
        p2 = Path("/sys/fs/cgroup/cpu.max")
        if p2.exists():
            parts = p2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                return max(1, min(n, max(1, int(parts[0]) // max(1, int(parts[1])))))
        qp = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        dp = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if qp.exists() and dp.exists():
            q = int(qp.read_text(encoding="utf-8").strip())
            d = int(dp.read_text(encoding="utf-8").strip())
            if q > 0 and d > 0:
                return max(1, min(n, max(1, q // d)))
    except Exception:
        pass
    return max(1, n)


def _malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _load_fast_lib(build_dir: Path) -> ctypes.CDLL:
    """Compile the embedded C++17/OpenMP shared library on-the-fly and configure ctypes."""
    build_dir.mkdir(parents=True, exist_ok=True)
    cpp_p = build_dir / "_wfw_fast.cpp"
    so_p = build_dir / "_wfw_fast.so"
    src_hash = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:16]
    stamp_p = build_dir / "_wfw_fast.stamp"

    need_build = (
        not so_p.exists()
        or not stamp_p.exists()
        or stamp_p.read_text(encoding="utf-8").strip() != src_hash
    )
    if need_build:
        cpp_p.write_text(_CPP_SOURCE, encoding="utf-8")
        cmd_opt = ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "-std=c++17", "-march=native", str(cpp_p), "-o", str(so_p)]
        r = subprocess.run(cmd_opt, capture_output=True, text=True)
        if r.returncode != 0:
            cmd_fb = ["g++", "-O3", "-fopenmp", "-shared", "-fPIC", "-std=c++17", str(cpp_p), "-o", str(so_p)]
            r2 = subprocess.run(cmd_fb, capture_output=True, text=True)
            if r2.returncode != 0:
                raise RuntimeError(f"Failed compiling C++ OpenMP extension:\n{r.stderr}\n{r2.stderr}")
        stamp_p.write_text(src_hash, encoding="utf-8")

    lib = ctypes.CDLL(str(so_p))
    lib.wfw_hash_selftest.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.wfw_direct_create.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.wfw_direct_create.restype = ctypes.c_void_p
    lib.wfw_direct_free.argtypes = [ctypes.c_void_p]
    lib.wfw_direct_finalize.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.wfw_bloom_create.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.wfw_bloom_create.restype = ctypes.c_void_p
    lib.wfw_bloom_free.argtypes = [ctypes.c_void_p]
    lib.wfw_process_chunk.argtypes = [
        ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.wfw_compact_tmp_shards.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.wfw_finalize_hashed.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.wfw_direct_export_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.wfw_export_worker_wbin.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.wfw_merge_channel_wbins.argtypes = [
        ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int64, ctypes.c_int,
        ctypes.c_double, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def _avail_ram_gb() -> float:
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.split(":")
                if len(parts) == 2:
                    info[parts[0].strip()] = int(parts[1].strip().split()[0])
        return info.get("MemAvailable", info.get("MemFree", 32 * 1024 * 1024)) / (1024.0 * 1024.0)
    except Exception:
        return 32.0


def _total_ram_gb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    return int(ln.split(":")[1].strip().split()[0]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 44.0


def _auto_bloom_bits(tot_gb: float) -> tuple[int, ...]:
    """Size 7-stage atomic Bloom cascade alongside 2.89 GiB compact DirectAcc arrays."""
    if tot_gb >= 120.0:
        return (36, 34, 33, 32, 31, 30, 30)  # 11.88 GiB
    if tot_gb >= 40.0:
        return (35, 33, 32, 31, 30, 30, 29)  # 6.06 GiB (47 GiB VM)
    if tot_gb >= 22.0:
        return (34, 32, 31, 30, 29, 29, 28)  # 2.50 GiB @ 2-stage (30 GiB Kaggle CPU VM)
    return (33, 31, 30, 29, 28, 28, 27)      # 1.25 GiB @ 2-stage (12.7 GiB Colab CPU VM)


def _list_fineweb_100bt_shards() -> list[str]:
    from huggingface_hub import HfApi

    api = HfApi()
    paths = [
        p for p in api.list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset")
        if p.startswith("sample/100BT/") and p.endswith(".parquet")
    ]
    paths.sort()
    if not paths:
        raise RuntimeError("No sample/100BT/*.parquet files found in HuggingFaceFW/fineweb-edu")
    return paths


def _iter_parquet_docs(parquet_path: Path, excluded_sha256: set[bytes]) -> list[str]:
    import pyarrow.parquet as pq

    docs: list[str] = []
    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=8192, columns=["text"]):
        for txt in batch.column(0).to_pylist():
            if not txt or len(txt) < 200:
                continue
            if excluded_sha256:
                h = hashlib.sha256(txt.encode("utf-8")).digest()
                if h in excluded_sha256:
                    continue
            docs.append(txt)
    return docs


def _iter_parquet_doc_batches(parquet_path: Path, excluded_sha256: set[bytes], batch_size: int = 2048):
    """Yield small batches (~10 MB RAM) from a Parquet shard and release Arrow buffers cleanly."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    buf: list[str] = []
    try:
        for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
            for txt in batch.column(0).to_pylist():
                if not txt or len(txt) < 200:
                    continue
                if excluded_sha256:
                    h = hashlib.sha256(txt.encode("utf-8")).digest()
                    if h in excluded_sha256:
                        continue
                buf.append(txt)
                if len(buf) >= batch_size:
                    yield buf
                    buf = []
        if buf:
            yield buf
    finally:
        del pf
        pa.default_memory_pool().release_unused()


def _cpu_kmeans_cosine(
    emb_norm: np.ndarray,
    n_clusters: int,
    n_iters: int,
    init_idx: np.ndarray,
    batch_rows: int = 4096,
) -> np.ndarray:
    """CPU cosine k-means cleanly parallelized over effective cores."""
    t_emb = torch.from_numpy(emb_norm.astype(np.float32, copy=False))
    centroids = t_emb[torch.from_numpy(init_idx[:n_clusters].astype(np.int64))].clone()
    centroids = centroids / centroids.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    v, d = t_emb.shape
    assign = torch.zeros(v, dtype=torch.int64)
    for _ in range(n_iters):
        new_c = torch.zeros((n_clusters, d), dtype=torch.float32)
        cnt_c = torch.zeros((n_clusters, 1), dtype=torch.float32)
        for s in range(0, v, batch_rows):
            e = min(v, s + batch_rows)
            sim = t_emb[s:e] @ centroids.t()
            best = sim.argmax(dim=-1)
            assign[s:e] = best
            new_c.index_add_(0, best, t_emb[s:e])
            cnt_c.index_add_(0, best, torch.ones((e - s, 1), dtype=torch.float32))
        valid = cnt_c.squeeze(-1) > 0
        normed = new_c[valid] / new_c[valid].norm(dim=-1, keepdim=True).clamp(min=1e-6)
        centroids[valid] = normed
    return assign.numpy()


def build_clean_semantic_geometry(
    tokenizer,
    seed_docs: list[str],
    cfg: TableConfig,
    out_dir: Path,
    cache_path: Path | None = None,
    cooc_min: float = 12.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (or reload cached) SVD-128, tok_rarity, syn/concept maps, and denoised concept_A."""
    if cache_path is not None and cache_path.exists():
        t_ld = time.perf_counter()
        z = np.load(cache_path)
        svd_norm = z["svd_norm"]
        np.save(out_dir / "svd128.npy", svd_norm)
        print(
            f"[geom] reloaded cached {cache_path} in {time.perf_counter()-t_ld:.2f}s "
            f"(concept_A nz={int((z['a_idx'] >= 0).sum()):,})",
            flush=True,
        )
        return (
            svd_norm,
            z["rarity"],
            z["syn_of_tok"],
            z["concept_of_tok"],
            z["a_idx"],
            z["a_val"],
            z["emit_tok"],
            z["emit_val"],
        )

    import scipy.sparse as sp
    from sklearn.utils.extmath import randomized_svd

    t0 = time.perf_counter()
    v = cfg.vocab_size
    c_num = cfg.concept_size
    print(f"[geom] building SVD-128 & denoised concept_A (cooc>={cooc_min:.0f}) over {len(seed_docs):,} docs ...", flush=True)

    uni_cnt = np.zeros(v, dtype=np.int64)
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    cnt_chunks: list[np.ndarray] = []
    cooc: sp.csr_matrix | None = None

    def _flush_cooc_csr() -> None:
        nonlocal cooc
        if not row_chunks:
            return
        b_csr = sp.csr_matrix(
            (np.concatenate(cnt_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
            shape=(v, v),
            dtype=np.float32,
        )
        b_csr.sum_duplicates()
        cooc = b_csr if cooc is None else (cooc + b_csr)
        cooc.sum_duplicates()
        row_chunks.clear()
        col_chunks.clear()
        cnt_chunks.clear()

    bs = 4096
    for b_idx, i in enumerate(range(0, len(seed_docs), bs)):
        encs = tokenizer.encode_batch(seed_docs[i : i + bs])
        flat = array.array("i")
        for enc in encs:
            flat.append(0)
            flat.fromlist(enc.ids)
        arr = np.frombuffer(flat, dtype=np.int32).astype(np.int64)
        uni_cnt += np.bincount(np.clip(arr, 0, v - 1), minlength=v)

        v1 = (arr[:-1] > 0) & (arr[1:] > 0)
        a1, b1 = arr[:-1][v1], arr[1:][v1]
        v2 = (arr[:-2] > 0) & (arr[2:] > 0) & (arr[1:-1] > 0)
        a2, b2 = arr[:-2][v2], arr[2:][v2]

        ra = np.concatenate([a1, b1, a2, b2])
        cb = np.concatenate([b1, a1, b2, a2])
        pk = (ra << 16) | cb
        u_pk, u_cnt = np.unique(pk, return_counts=True)
        row_chunks.append(((u_pk >> 16) & 0xFFFF).astype(np.int32))
        col_chunks.append((u_pk & 0xFFFF).astype(np.int32))
        cnt_chunks.append(u_cnt.astype(np.float32))
        if (b_idx + 1) % 8 == 0:
            _flush_cooc_csr()

    _flush_cooc_csr()
    assert cooc is not None
    cooc.data[cooc.data < cooc_min] = 0.0
    cooc.eliminate_zeros()

    row_sum = np.asarray(cooc.sum(axis=1)).ravel().astype(np.float64) + 1e-9
    total_co = float(row_sum.sum())
    coo = cooc.tocoo()
    pmi = np.log((coo.data.astype(np.float64) * total_co) / (row_sum[coo.row] * row_sum[coo.col]))
    ppmi_raw = np.maximum(pmi, 0.0)
    ppmi = sp.csr_matrix((ppmi_raw.astype(np.float32), (coo.row, coo.col)), shape=(v, v), dtype=np.float32)
    ppmi.eliminate_zeros()

    w_graph_data = (np.log1p(coo.data.astype(np.float64)) * ppmi_raw).astype(np.float32)
    ppmi_weighted = sp.csr_matrix((w_graph_data, (coo.row, coo.col)), shape=(v, v), dtype=np.float32)
    ppmi_weighted.eliminate_zeros()

    u, s, _ = randomized_svd(ppmi, n_components=128, n_iter=4, random_state=42)
    svd_emb = (u * np.sqrt(np.maximum(s, 1e-8))[None, :]).astype(np.float32)
    norms = np.linalg.norm(svd_emb, axis=1, keepdims=True)
    svd_norm = np.where(norms > 1e-8, svd_emb / np.maximum(norms, 1e-8), 0.0).astype(np.float32)
    np.save(out_dir / "svd128.npy", svd_norm)

    tot_uni = float(uni_cnt.sum())
    tok_rarity = np.log((tot_uni + 1.0) / (uni_cnt.astype(np.float64) + 1.0)).astype(np.float32)

    freq_order = np.argsort(-uni_cnt)
    syn_of_tok = _cpu_kmeans_cosine(svd_norm, cfg.syn_size, n_iters=25, init_idx=freq_order).astype(np.int16)
    concept_of_tok = _cpu_kmeans_cosine(svd_norm, c_num, n_iters=10, init_idx=freq_order).astype(np.int16)

    emit_tok = np.full((c_num, cfg.k_concept_emit), -1, dtype=np.int16)
    emit_val = np.zeros((c_num, cfg.k_concept_emit), dtype=np.uint8)
    members: list[list[int]] = [[] for _ in range(c_num)]
    for tid in range(v):
        members[int(concept_of_tok[tid])].append(tid)
    for cid in range(c_num):
        tids = members[cid]
        if not tids:
            continue
        tids.sort(key=lambda t: int(uni_cnt[t]), reverse=True)
        top_t = tids[: cfg.k_concept_emit]
        w = np.array([max(1, int(uni_cnt[t])) for t in top_t], dtype=np.float64)
        w = w / w.sum()
        emit_tok[cid, : len(top_t)] = np.asarray(top_t, dtype=np.int16)
        emit_val[cid, : len(top_t)] = encode_prob_u8_np(w)

    m_mat = sp.csr_matrix(
        (np.ones(v, dtype=np.float32), (np.arange(v, dtype=np.int32), concept_of_tok.astype(np.int32))),
        shape=(v, c_num),
    )
    c_graph = (m_mat.T @ ppmi_weighted @ m_mat).tocsr()
    c_graph.setdiag(0.0)
    c_graph.eliminate_zeros()

    k_nbr = cfg.k_concept_nbrs
    a_idx = np.full((c_num, k_nbr), -1, dtype=np.int16)
    a_val = np.zeros((c_num, k_nbr), dtype=np.uint8)
    indptr, indices, data = c_graph.indptr, c_graph.indices, c_graph.data
    for cid in range(c_num):
        st, en = indptr[cid], indptr[cid + 1]
        if en <= st:
            continue
        row_c = indices[st:en]
        row_w = data[st:en]
        if row_w.size > k_nbr:
            top_p = np.argpartition(-row_w, k_nbr - 1)[:k_nbr]
            row_c, row_w = row_c[top_p], row_w[top_p]
        order = np.argsort(-row_w)
        row_c, row_w = row_c[order], row_w[order]
        w_norm = row_w / max(float(row_w[0]), 1e-6)
        a_idx[cid, : len(row_c)] = row_c.astype(np.int16)
        a_val[cid, : len(row_c)] = np.clip(np.rint(w_norm * 255.0), 1, 255).astype(np.uint8)

    del cooc, ppmi, ppmi_weighted, c_graph, coo
    gc.collect()
    _malloc_trim()

    if cache_path is not None:
        tmp_cache = cache_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_cache,
            svd_norm=svd_norm,
            rarity=tok_rarity,
            syn_of_tok=syn_of_tok,
            concept_of_tok=concept_of_tok,
            a_idx=a_idx,
            a_val=a_val,
            emit_tok=emit_tok,
            emit_val=emit_val,
        )
        os.replace(tmp_cache, cache_path)
    print(f"[geom] built SVD-128 & denoised concept_A (nz={int((a_idx >= 0).sum()):,}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return svd_norm, tok_rarity, syn_of_tok, concept_of_tok, a_idx, a_val, emit_tok, emit_val


def run_self_test(tmp_dir: Path, eff_cpus: int) -> None:
    """Verify bit-exact C++ <-> hash_ops.py parity and 7-stage Bloom + DirectAcc + HotSlot E2E."""
    lib = _load_fast_lib(tmp_dir / "build")
    rng = np.random.default_rng(2026)
    n = 10_000
    a = rng.integers(0, 32768, size=n, dtype=np.int64)
    b = rng.integers(0, 32768, size=n, dtype=np.int64)
    c = rng.integers(0, 32768, size=n, dtype=np.int64)
    d = rng.integers(0, 32768, size=n, dtype=np.int64)
    e = rng.integers(0, 32768, size=n, dtype=np.int64)
    out_ch = np.zeros((n, 9), dtype=np.uint64)
    out_ng6 = np.zeros(n, dtype=np.uint64)

    lib.wfw_hash_selftest(a.ctypes.data, b.ctypes.data, c.ctypes.data, d.ctypes.data, e.ctypes.data, n, out_ch.ctypes.data, out_ng6.ctypes.data)
    for idx, ch_id in enumerate(range(1, 10)):
        ref = hash_pack4_np(ch_id, a, b, c, d)
        assert np.array_equal(ref, out_ch[:, idx]), f"Hash parity mismatch on chan {ch_id}"
    ref6 = hash_ng6_np(a, b, c, d, e)
    assert np.array_equal(ref6, out_ng6), "Hash parity mismatch on ng6"
    print(f"[selftest] PASS: 10,000 random tuples x 10 hash functions bit-identical (eff_cpus={eff_cpus}).", flush=True)

    synth_dir = tmp_dir / "synth_e2e"
    if synth_dir.exists():
        shutil.rmtree(synth_dir)
    synth_dir.mkdir(parents=True, exist_ok=True)

    cfg = TableConfig.tiny_smoke(vocab_size=256, syn_size=16, concept_size=64)
    cfg.corpus_tokens = 200_000
    syn_np = (np.arange(cfg.vocab_size, dtype=np.int16) % cfg.syn_size).astype(np.int16)
    con_np = (np.arange(cfg.vocab_size, dtype=np.int16) % cfg.concept_size).astype(np.int16)

    da = lib.wfw_direct_create(cfg.vocab_size, cfg.syn_size)
    bits7 = np.array([20, 19, 18, 17, 16, 16, 15], dtype=np.int32)
    bloom = lib.wfw_bloom_create(bits7.ctypes.data, 8)
    assert da and bloom, "Failed allocating synthetic DirectAcc or 7-stage Bloom"
    try:
        seeds = np.array([_CHAN_SEED[ch] for ch in CORPUS_HASHED_CHANS], dtype=np.uint64)
        # Send >1 chunk of >65K tokens to verify BOTH HotSlot cache hits AND evictions across chunks!
        base_pat = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120] * 10, dtype=np.int32)
        noise = np.arange(1, 250, dtype=np.int32)
        chunk_arr = np.concatenate([base_pat, np.tile(noise, 400), base_pat]).astype(np.int32)
        for _ in range(2):
            em_cnt = ctypes.c_uint64(0)
            rc = lib.wfw_process_chunk(
                chunk_arr.ctypes.data, len(chunk_arr),
                syn_np.ctypes.data, con_np.ctypes.data, cfg.vocab_size, cfg.syn_size,
                da, bloom, seeds.ctypes.data, str(synth_dir).encode("utf-8"), 64,
                min(4, eff_cpus), ctypes.byref(em_cnt),
            )
            assert rc == 0 and em_cnt.value > 0, f"process_chunk rc={rc} emitted={em_cnt.value}"
    finally:
        lib.wfw_bloom_free(bloom)

    # Finalize direct into small NumPy arrays and free DirectAcc BEFORE allocating SparseTableBankFW!
    ss = cfg.syn_size * cfg.syn_size
    ng2_c = np.zeros(cfg.vocab_size, dtype=np.uint8)
    ng2_t = np.full((cfg.vocab_size, cfg.k_ng2), -1, dtype=np.int16)
    ng2_v = np.zeros((cfg.vocab_size, cfg.k_ng2), dtype=np.uint8)
    syn3_c = np.zeros(ss, dtype=np.uint8)
    syn3_t = np.full((ss, cfg.k_syn3), -1, dtype=np.int16)
    syn3_v = np.zeros((ss, cfg.k_syn3), dtype=np.uint8)
    o1, z1, o2, z2 = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    rc_df = lib.wfw_direct_finalize(
        da, 2,
        cfg.k_ng2, ng2_c.ctypes.data, ng2_t.ctypes.data, ng2_v.ctypes.data,
        cfg.k_syn3, syn3_c.ctypes.data, syn3_t.ctypes.data, syn3_v.ctypes.data,
        min(4, eff_cpus), ctypes.byref(o1), ctypes.byref(z1), ctypes.byref(o2), ctypes.byref(z2),
    )
    lib.wfw_direct_free(da)
    assert rc_df == 0 and o1.value > 0 and o2.value > 0

    bank = SparseTableBankFW(cfg)
    bank.syn_of_tok.copy_(torch.from_numpy(syn_np))
    bank.concept_of_tok.copy_(torch.from_numpy(con_np))
    bank.ng2_cnt.copy_(torch.from_numpy(ng2_c))
    bank.ng2_tok.copy_(torch.from_numpy(ng2_t))
    bank.ng2_val.copy_(torch.from_numpy(ng2_v))
    bank.syn3_cnt.copy_(torch.from_numpy(syn3_c))
    bank.syn3_tok.copy_(torch.from_numpy(syn3_t))
    bank.syn3_val.copy_(torch.from_numpy(syn3_v))

    k_attr = {n_: k_ for n_, _, k_ in HASHED_TABLE_SPECS}
    for ch in CORPUS_HASHED_CHANS:
        ins, drp = ctypes.c_uint64(0), ctypes.c_uint64(0)
        tbl_cnt = getattr(bank, f"{ch}_cnt").numpy()
        kw = int(getattr(cfg, k_attr[ch]))
        rc = lib.wfw_finalize_hashed(
            str(synth_dir).encode("utf-8"), ch.encode("utf-8"), 64, 7, 8,
            tbl_cnt.shape[0], kw, 0.65, min(4, eff_cpus),
            getattr(bank, f"{ch}_tag").numpy().ctypes.data,
            tbl_cnt.ctypes.data,
            getattr(bank, f"{ch}_tok").numpy().ctypes.data,
            getattr(bank, f"{ch}_val").numpy().ctypes.data,
            ctypes.byref(ins), ctypes.byref(drp),
        )
        assert rc == 0 and ins.value > 0, f"finalize_hashed {ch} failed: ins={ins.value}"

    pt_p = synth_dir / "tiny_tables.pt"
    bank.save_tables(pt_p)
    reloaded = SparseTableBankFW.load_tables(pt_p, map_location="cpu")

    class _MockTok:
        class _Enc:
            def __init__(self, ids): self.ids = ids
        def encode(self, _): return self._Enc([10, 20, 30, 40, 50, 60, 70, 80] * 4)

    res = eval_pure_sparse(reloaded, _MockTok(), ["test text " * 20] * 4, torch.device("cpu"), seq_len=32, batch_size=2, chunk_t=16)
    assert math.isfinite(res["bpb"]) and list(synth_dir.glob("*.bin")) == []
    shutil.rmtree(synth_dir)
    print(f"[selftest] PASS: Dense Direct + 7-stage Bloom (min_cnt=8) + HotSlot E2E bpb={res['bpb']:.4f} verified.", flush=True)

    # 2-worker Map (.wbin + direct.npz) -> Merge round-trip verification.
    mr_dir = tmp_dir / "mr_e2e"
    if mr_dir.exists():
        shutil.rmtree(mr_dir)
    mr_dir.mkdir(parents=True, exist_ok=True)
    w_dirs = [mr_dir / "w0", mr_dir / "w1"]
    w_tmp = [mr_dir / "tmp0", mr_dir / "tmp1"]
    for wd, wt in zip(w_dirs, w_tmp):
        wd.mkdir(parents=True, exist_ok=True)
        wt.mkdir(parents=True, exist_ok=True)

    pat = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130] * 3, dtype=np.int32)
    noise = np.arange(1, 240, dtype=np.int32)
    arr_w0 = np.concatenate([[0], pat, np.tile(noise, 320), pat, [0, 252, 253]]).astype(np.int32)
    arr_w1 = np.concatenate([[0], pat, np.tile(noise, 320), pat, [0, 252, 253, 0, 250, 251, 250, 251]]).astype(np.int32)
    worker_arrs = [arr_w0, arr_w1]
    seeds = np.array([_CHAN_SEED[ch] for ch in CORPUS_HASHED_CHANS], dtype=np.uint64)
    k_attr = {n_: k_ for n_, _, k_ in HASHED_TABLE_SPECS}

    direct_files: list[Path] = []
    for wi, w_arr in enumerate(worker_arrs):
        da_w = lib.wfw_direct_create(cfg.vocab_size, cfg.syn_size)
        bits1 = np.array([20, 19, 18, 17, 16, 16, 15], dtype=np.int32)
        bl_w = lib.wfw_bloom_create(bits1.ctypes.data, 2)
        assert da_w and bl_w, f"worker {wi} alloc failed"
        try:
            em_w = ctypes.c_uint64(0)
            rc = lib.wfw_process_chunk(
                w_arr.ctypes.data, len(w_arr),
                syn_np.ctypes.data, con_np.ctypes.data, cfg.vocab_size, cfg.syn_size,
                da_w, bl_w, seeds.ctypes.data, str(w_tmp[wi]).encode("utf-8"), 64,
                min(4, eff_cpus), ctypes.byref(em_w),
            )
            assert rc == 0 and em_w.value > 0, f"worker {wi} process_chunk rc={rc} em={em_w.value}"
        finally:
            lib.wfw_bloom_free(bl_w)

        top_k = 24
        ss = cfg.syn_size * cfg.syn_size
        ng2_tot = np.zeros(cfg.vocab_size, dtype=np.uint64)
        ng2_tok = np.full((cfg.vocab_size, top_k), -1, dtype=np.int16)
        ng2_cnt = np.zeros((cfg.vocab_size, top_k), dtype=np.uint32)
        syn3_tot = np.zeros(ss, dtype=np.uint64)
        syn3_tok = np.full((ss, top_k), -1, dtype=np.int16)
        syn3_cnt = np.zeros((ss, top_k), dtype=np.uint32)
        rc_de = lib.wfw_direct_export_topk(
            da_w, top_k,
            ng2_tot.ctypes.data, ng2_tok.ctypes.data, ng2_cnt.ctypes.data,
            syn3_tot.ctypes.data, syn3_tok.ctypes.data, syn3_cnt.ctypes.data,
            min(4, eff_cpus),
        )
        lib.wfw_direct_free(da_w)
        assert rc_de == 0
        dp = w_dirs[wi] / "direct.npz"
        np.savez(dp, ng2_tot=ng2_tot, ng2_tok=ng2_tok, ng2_cnt=ng2_cnt, syn3_tot=syn3_tot, syn3_tok=syn3_tok, syn3_cnt=syn3_cnt)
        direct_files.append(dp)

        for ch in CORPUS_HASHED_CHANS:
            kw = int(getattr(cfg, k_attr[ch]))
            wb = w_dirs[wi] / f"{ch}.wbin"
            kr, kg = ctypes.c_uint64(0), ctypes.c_uint64(0)
            rc_wb = lib.wfw_export_worker_wbin(
                str(w_tmp[wi]).encode("utf-8"), ch.encode("utf-8"), 64,
                1, 2, min(8, kw + 2), min(4, eff_cpus),
                str(wb).encode("utf-8"), ctypes.byref(kr), ctypes.byref(kg),
            )
            assert rc_wb == 0 and wb.exists() and list(w_tmp[wi].glob(f"{ch}_p*.bin")) == []

    # Verify exact summed direct counts (c0 + c1) across workers before merge bank.
    z0, z1 = np.load(direct_files[0]), np.load(direct_files[1])
    assert int(z0["ng2_cnt"][252, 0]) == 1 and int(z1["ng2_cnt"][252, 0]) == 1
    c0_sum = sum(int(((arr[:-1] == 10) & (arr[1:] == 20)).sum()) for arr in [arr_w0, arr_w1])
    ng2_c, ng2_t, ng2_v, syn3_c, syn3_t, syn3_v = _merge_direct_npz(
        direct_files, cfg.vocab_size, cfg.syn_size, cfg.k_ng2, cfg.k_syn3, min_cnt=2
    )
    assert int(ng2_c[252]) > 0 and int(ng2_t[252, 0]) == 253, "Merged singleton-per-worker bigram (1+1=2) failed!"
    assert int(ng2_c[250]) > 0 and int(ng2_t[250, 0]) == 251, "Worker-1-only bigram failed!"
    exp_10_tot = int(z0["ng2_tot"][10]) + int(z1["ng2_tot"][10])
    assert int(ng2_c[10]) == int(np.clip(np.rint(13.7 * np.log1p(exp_10_tot)), 1, 255))
    pos20 = np.where(ng2_t[10] == 20)[0]
    assert len(pos20) == 1
    c_10_20_exact = int(z0["ng2_cnt"][10, z0["ng2_tok"][10] == 20][0]) + int(z1["ng2_cnt"][10, z1["ng2_tok"][10] == 20][0])
    assert c_10_20_exact == c0_sum
    exp_q20 = int(np.clip(np.rint(255.0 * math.sqrt(c_10_20_exact / (exp_10_tot + 2.0))), 1, 255))
    assert int(ng2_v[10, pos20[0]]) == exp_q20
    z0.close(); z1.close()

    bank_mr = SparseTableBankFW(cfg)
    bank_mr.syn_of_tok.copy_(torch.from_numpy(syn_np))
    bank_mr.concept_of_tok.copy_(torch.from_numpy(con_np))
    bank_mr.ng2_cnt.copy_(torch.from_numpy(ng2_c))
    bank_mr.ng2_tok.copy_(torch.from_numpy(ng2_t))
    bank_mr.ng2_val.copy_(torch.from_numpy(ng2_v))
    bank_mr.syn3_cnt.copy_(torch.from_numpy(syn3_c))
    bank_mr.syn3_tok.copy_(torch.from_numpy(syn3_t))
    bank_mr.syn3_val.copy_(torch.from_numpy(syn3_v))

    for ch in CORPUS_HASHED_CHANS:
        w_paths = [wd / f"{ch}.wbin" for wd in w_dirs]
        c_paths = (ctypes.c_char_p * len(w_paths))(*[str(p).encode("utf-8") for p in w_paths])
        ins, drp = ctypes.c_uint64(0), ctypes.c_uint64(0)
        tbl_cnt = getattr(bank_mr, f"{ch}_cnt").numpy()
        kw = int(getattr(cfg, k_attr[ch]))
        rc_m = lib.wfw_merge_channel_wbins(
            c_paths, len(w_paths), 64, 6,
            tbl_cnt.shape[0], kw, 0.65, min(4, eff_cpus),
            getattr(bank_mr, f"{ch}_tag").numpy().ctypes.data,
            tbl_cnt.ctypes.data,
            getattr(bank_mr, f"{ch}_tok").numpy().ctypes.data,
            getattr(bank_mr, f"{ch}_val").numpy().ctypes.data,
            ctypes.byref(ins), ctypes.byref(drp),
        )
        assert rc_m == 0 and ins.value > 0, f"merge {ch} failed: rc={rc_m} ins={ins.value}"

    cp_src = w_dirs[0] / "concept_pair.wbin"
    cp_trunc = w_dirs[0] / "concept_pair_trunc.wbin"
    shutil.copy2(cp_src, cp_trunc)
    cp_sz = cp_trunc.stat().st_size
    if cp_sz > 1040 + 28:
        with open(cp_trunc, "r+b") as tf:
            tf.truncate(cp_sz - 25)
    tr_tag = np.zeros_like(bank_mr.concept_pair_tag.numpy())
    tr_cnt = np.zeros_like(bank_mr.concept_pair_cnt.numpy())
    tr_tok = np.full_like(bank_mr.concept_pair_tok.numpy(), -1)
    tr_val = np.zeros_like(bank_mr.concept_pair_val.numpy())
    tr_paths = [cp_trunc, w_dirs[1] / "concept_pair.wbin"]
    c_tr_paths = (ctypes.c_char_p * len(tr_paths))(*[str(p).encode("utf-8") for p in tr_paths])
    ins_tr, drp_tr = ctypes.c_uint64(0), ctypes.c_uint64(0)
    rc_tr = lib.wfw_merge_channel_wbins(
        c_tr_paths, len(tr_paths), 64, 6,
        tr_cnt.shape[0], int(cfg.k_cpair), 0.65, min(4, eff_cpus),
        tr_tag.ctypes.data, tr_cnt.ctypes.data, tr_tok.ctypes.data, tr_val.ctypes.data,
        ctypes.byref(ins_tr), ctypes.byref(drp_tr),
    )
    assert rc_tr == 0 and ins_tr.value > 0, f"truncated wbin merge failed: rc={rc_tr} ins={ins_tr.value}"
    del tr_tag, tr_cnt, tr_tok, tr_val

    # Verify cross-worker sub-threshold sum (3 + 4 = 7 >= 6) + bounded groups trimming on m_cap=128.
    def _write_test_wbin(wp: Path, part0_recs: list[tuple[int, int, int]]) -> None:
        n_p, rec_sz, hdr_sz = 64, 14, 16 + 64 * 16
        offs, cnts, body = [], [], bytearray()
        cur_o = hdr_sz
        for p_i in range(n_p):
            offs.append(cur_o)
            recs = part0_recs if p_i == 0 else []
            cnts.append(len(recs))
            for rk, rt, rc_v in recs:
                body.extend(struct.pack("<QhI", rk, rt, rc_v))
                cur_o += rec_sz
        hdr = (
            struct.pack("<QII", 0x57465742494E3031, n_p, rec_sz)
            + struct.pack("<64Q", *offs)
            + struct.pack("<64Q", *cnts)
        )
        wp.write_bytes(hdr + bytes(body))

    cap_w0, cap_w1 = mr_dir / "cap_w0.wbin", mr_dir / "cap_w1.wbin"
    _write_test_wbin(cap_w0, [(0x1000 + i, 15, 6) for i in range(80)] + [(0x2000, 7, 3), (0x3000, 9, 5)])
    _write_test_wbin(cap_w1, [(0x2000, 7, 4), (0x3000, 9, 5)])
    cap_m, cap_k = 128, 4
    c_tag = np.zeros(cap_m, dtype=np.int32)
    c_cnt = np.zeros(cap_m, dtype=np.uint8)
    c_tok = np.full((cap_m, cap_k), -1, dtype=np.int16)
    c_val = np.zeros((cap_m, cap_k), dtype=np.uint8)
    c_cap_paths = (ctypes.c_char_p * 2)(str(cap_w0).encode("utf-8"), str(cap_w1).encode("utf-8"))
    ins_c, drp_c = ctypes.c_uint64(0), ctypes.c_uint64(0)
    rc_cap = lib.wfw_merge_channel_wbins(
        c_cap_paths, 2, 64, 6, cap_m, cap_k, 0.65, min(4, eff_cpus),
        c_tag.ctypes.data, c_cnt.ctypes.data, c_tok.ctypes.data, c_val.ctypes.data,
        ctypes.byref(ins_c), ctypes.byref(drp_c),
    )
    assert rc_cap == 0 and ins_c.value == 2, f"bounded k-way merge failed: rc={rc_cap} ins={ins_c.value}"
    assert np.any((c_cnt > 0) & (c_tok[:, 0] == 7)) and np.any((c_cnt > 0) & (c_tok[:, 0] == 9))
    del c_tag, c_cnt, c_tok, c_val

    pt_mr = mr_dir / "mr_tables.pt"
    bank_mr.save_tables(pt_mr)
    reloaded_mr = SparseTableBankFW.load_tables(pt_mr, map_location="cpu")
    res_mr = eval_pure_sparse(reloaded_mr, _MockTok(), ["test text " * 20] * 4, torch.device("cpu"), seq_len=32, batch_size=2, chunk_t=16)
    assert math.isfinite(res_mr["bpb"])
    shutil.rmtree(mr_dir)
    print(f"[selftest] PASS: 2-worker Map (.wbin + direct.npz) -> Merge E2E direct sum + 9 hashed channels bpb={res_mr['bpb']:.4f} verified.", flush=True)

    # Compact uint16_t + exact overflow DirectAcc (>65535) verification.
    ovf_dir = tmp_dir / "ovf_e2e"
    if ovf_dir.exists():
        shutil.rmtree(ovf_dir)
    ovf_dir.mkdir(parents=True, exist_ok=True)
    da_o = lib.wfw_direct_create(cfg.vocab_size, cfg.syn_size)
    bits_o = np.array([18, 17, 16, 15, 14, 14, 13], dtype=np.int32)
    bl_o = lib.wfw_bloom_create(bits_o.ctypes.data, 2)
    assert da_o and bl_o
    try:
        ovf_arr = np.tile(np.array([0, 240, 240, 241], dtype=np.int32), 70_000)
        em_o = ctypes.c_uint64(0)
        rc_o = lib.wfw_process_chunk(
            ovf_arr.ctypes.data, len(ovf_arr),
            syn_np.ctypes.data, con_np.ctypes.data, cfg.vocab_size, cfg.syn_size,
            da_o, bl_o, seeds.ctypes.data, str(ovf_dir).encode("utf-8"), 64,
            min(4, eff_cpus), ctypes.byref(em_o),
        )
        assert rc_o == 0
    finally:
        lib.wfw_bloom_free(bl_o)

    ovf_top_k = 8
    ss = cfg.syn_size * cfg.syn_size
    o_ng2_tot = np.zeros(cfg.vocab_size, dtype=np.uint64)
    o_ng2_tok = np.full((cfg.vocab_size, ovf_top_k), -1, dtype=np.int16)
    o_ng2_cnt = np.zeros((cfg.vocab_size, ovf_top_k), dtype=np.uint32)
    o_syn3_tot = np.zeros(ss, dtype=np.uint64)
    o_syn3_tok = np.full((ss, ovf_top_k), -1, dtype=np.int16)
    o_syn3_cnt = np.zeros((ss, ovf_top_k), dtype=np.uint32)
    rc_ode = lib.wfw_direct_export_topk(
        da_o, ovf_top_k,
        o_ng2_tot.ctypes.data, o_ng2_tok.ctypes.data, o_ng2_cnt.ctypes.data,
        o_syn3_tot.ctypes.data, o_syn3_tok.ctypes.data, o_syn3_cnt.ctypes.data,
        min(4, eff_cpus),
    )
    lib.wfw_direct_free(da_o)
    assert rc_ode == 0
    assert int(o_ng2_tot[240]) == 140_000, f"expected 140000 got {o_ng2_tot[240]}"
    assert int(o_ng2_tok[240, 0]) == 240 and int(o_ng2_cnt[240, 0]) == 70_000
    assert int(o_ng2_tok[240, 1]) == 241 and int(o_ng2_cnt[240, 1]) == 70_000
    s_240 = int(syn_np[240]) * cfg.syn_size + int(syn_np[240])
    assert int(o_syn3_cnt[s_240, 0]) == 70_000 and int(o_syn3_tok[s_240, 0]) == 241
    shutil.rmtree(ovf_dir)
    print("[selftest] PASS: Compact uint16 DirectAcc exact >65535 overflow (ng2 & syn3 == 70,000) verified.", flush=True)

    # Zero-copy --worker-roots discovery & shard-range deduplication check.
    roots_dir = tmp_dir / "roots_e2e"
    if roots_dir.exists():
        shutil.rmtree(roots_dir)
    g_dir = roots_dir / "geom_ds"
    w0_short = roots_dir / "w0"
    w0_deep = roots_dir / "dup" / "nested" / "w0"
    w1_short = roots_dir / "w1"
    for d in (g_dir, w0_short, w0_deep, w1_short):
        d.mkdir(parents=True, exist_ok=True)
    np.savez(g_dir / "geom_cache.npz", x=np.zeros(1))
    (w0_short / "worker_meta.json").write_text(json.dumps({"worker_id": 0, "shard_start": 0, "shard_end": 3}), encoding="utf-8")
    (w0_deep / "worker_meta.json").write_text(json.dumps({"worker_id": 0, "shard_start": 0, "shard_end": 3}), encoding="utf-8")
    (w1_short / "worker_meta.json").write_text(json.dumps({"worker_id": 1, "shard_start": 3, "shard_end": 6}), encoding="utf-8")
    for wd in (w0_short, w0_deep, w1_short):
        np.savez(wd / "direct.npz", x=np.zeros(1))
    det_g, det_w = _discover_local_workers([roots_dir], "")
    assert det_g == g_dir and len(det_w) == 2
    assert det_w[0]["dir"] == w0_short and det_w[1]["dir"] == w1_short
    assert (w0_short / "direct.npz").exists() and (w0_deep / "direct.npz").exists()
    shutil.rmtree(roots_dir)
    print("[selftest] PASS: Zero-copy --worker-roots discovery & deduplication verified.", flush=True)


def _resolve_token_for_slug(slug: str, token_file: str = "", token_map_json: str = "") -> str:
    """Resolve Kaggle API token from map JSON or token file without touching logs."""
    if token_map_json:
        mp = Path(token_map_json)
        if mp.exists():
            tok_map = json.loads(mp.read_text(encoding="utf-8"))
            owner = slug.split("/", 1)[0] if "/" in slug else ""
            cand = tok_map.get(owner) or tok_map.get("default", "")
            if cand and Path(cand).exists():
                return Path(cand).read_text(encoding="utf-8").strip()
    if token_file and Path(token_file).exists():
        return Path(token_file).read_text(encoding="utf-8").strip()
    return os.environ.get("KAGGLE_API_TOKEN", "")


def _run_kaggle_subproc(py_code: str, extra_env: dict[str, str], token: str) -> str:
    """Execute Kaggle API action in clean subprocess so KAGGLE_API_TOKEN precedes import."""
    env = os.environ.copy()
    env.update(extra_env)
    if token:
        env["KAGGLE_API_TOKEN"] = token
    res = subprocess.run([sys.executable, "-c", py_code], env=env, capture_output=True, text=True)
    if res.stdout:
        print(res.stdout.rstrip(), flush=True)
    if res.returncode != 0:
        raise RuntimeError(f"Kaggle subprocess rc={res.returncode}: {res.stderr.strip()}")
    return res.stdout


def _upload_to_kaggle(
    out_dir: Path,
    slug: str,
    token_file: str = "",
    token_map_json: str = "",
    version_notes: str = "Phase 1 30B dataset",
) -> None:
    """Create or version a private Kaggle dataset via isolated KaggleApi subprocess."""
    tok = _resolve_token_for_slug(slug, token_file=token_file, token_map_json=token_map_json)
    if not tok and not Path.home().joinpath(".kaggle", "kaggle.json").exists():
        raise RuntimeError(f"No Kaggle credentials available to upload {slug}")

    py_code = r'''
import json, os, sys
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

out_dir = Path(os.environ["WFW_KG_DIR"])
slug = os.environ["WFW_KG_SLUG"]
notes = os.environ["WFW_KG_NOTES"]
k = KaggleApi()
k.authenticate()
user = k.get_config_value("username") or ""
full_id = slug if "/" in slug else f"{user}/{slug}"
short_title = full_id.split("/", 1)[1]
meta = {"title": short_title, "id": full_id, "licenses": [{"name": "CC0-1.0"}]}
(out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

resp = None
try:
    resp = k.dataset_create_new(str(out_dir), public=False, quiet=False, dir_mode="zip")
except Exception as e:
    print(f"[upload] create_new raised ({type(e).__name__}); falling back to create_version ...", flush=True)
if resp is None or getattr(resp, "error", None):
    err_msg = getattr(resp, "error", "") if resp is not None else ""
    if err_msg:
        print(f"[upload] create_new returned error ({err_msg}); calling dataset_create_version ...", flush=True)
    resp = k.dataset_create_version(str(out_dir), version_notes=notes, quiet=False, dir_mode="zip")
if getattr(resp, "error", None):
    print(f"Kaggle upload failed: {resp}", file=sys.stderr)
    sys.exit(2)
print(f"[upload] ok: {resp}", flush=True)
'''
    t0 = time.perf_counter()
    print(f"[upload] uploading {out_dir} -> private Kaggle dataset {slug} ...", flush=True)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            _run_kaggle_subproc(
                py_code,
                {"WFW_KG_DIR": str(out_dir), "WFW_KG_SLUG": slug, "WFW_KG_NOTES": version_notes},
                tok,
            )
            print(f"[upload] {slug} finished in {time.perf_counter()-t0:.1f}s", flush=True)
            return
        except Exception as e:
            last_err = e
            wait_s = 15 * (attempt + 1)
            print(f"[upload] retry {attempt+1}/3 for {slug} in {wait_s}s: {e}", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Failed uploading {slug}: {last_err}")


def _download_kaggle_file_with_retry(
    slug: str,
    filename: str,
    dst_dir: Path,
    token_file: str = "",
    token_map_json: str = "",
    retries: int = 10,
    sleep_s: float = 15.0,
) -> Path:
    """Download a single file from a private Kaggle dataset, handling auto-.zip extraction."""
    tok = _resolve_token_for_slug(slug, token_file=token_file, token_map_json=token_map_json)
    if not tok and not Path.home().joinpath(".kaggle", "kaggle.json").exists():
        raise RuntimeError(f"No Kaggle credentials available to download {slug}/{filename}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / filename
    zip_cand = dst_dir / f"{filename}.zip"

    py_code = r'''
import os, sys
from kaggle.api.kaggle_api_extended import KaggleApi

k = KaggleApi()
k.authenticate()
k.dataset_download_file(
    os.environ["WFW_KG_SLUG"],
    os.environ["WFW_KG_FILE"],
    path=os.environ["WFW_KG_DIR"],
    force=True,
    quiet=True,
)
'''
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            dst.unlink(missing_ok=True)
            zip_cand.unlink(missing_ok=True)
            _run_kaggle_subproc(
                py_code,
                {"WFW_KG_SLUG": slug, "WFW_KG_FILE": filename, "WFW_KG_DIR": str(dst_dir)},
                tok,
            )
            if zip_cand.exists():
                with zipfile.ZipFile(zip_cand, "r") as zf:
                    zf.extractall(dst_dir)
                zip_cand.unlink(missing_ok=True)
            if dst.exists() and dst.stat().st_size > 0:
                return dst
            raise FileNotFoundError(f"Expected downloaded file {dst} missing or empty")
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                print(f"[download] retry {attempt+1}/{retries} {slug}/{filename} in {sleep_s:.0f}s: {e}", flush=True)
                time.sleep(sleep_s)
    raise RuntimeError(f"Failed downloading {slug}/{filename} after {retries} tries: {last_err}")


def _inherit_base_artifacts(
    src_dir: Path,
    dst_dir: Path,
    base_slug: str = "",
    token_file: str = "",
    token_map_json: str = "",
) -> None:
    src_dir.mkdir(parents=True, exist_ok=True)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for req_name in ("bpe32k.json", "val_docs.jsonl", "test_docs.jsonl", "qwen35_baseline.json"):
        src = src_dir / req_name
        if not src.exists() or src.stat().st_size == 0:
            if not base_slug:
                raise FileNotFoundError(f"Missing required inherited artifact {src}")
            _download_kaggle_file_with_retry(
                base_slug, req_name, src_dir, token_file=token_file, token_map_json=token_map_json
            )
        dst = dst_dir / req_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)


def _ensure_geom_dir(
    geom_dir: Path,
    geom_slug: str,
    token_file: str = "",
    token_map_json: str = "",
) -> Path:
    """Ensure geom_dir contains geom_cache.npz + inherited base artifacts, fetching if needed."""
    geom_dir.mkdir(parents=True, exist_ok=True)
    req_files = ("geom_cache.npz", "bpe32k.json", "val_docs.jsonl", "test_docs.jsonl", "qwen35_baseline.json")
    for fname in req_files:
        p = geom_dir / fname
        if p.exists() and p.stat().st_size > 0:
            continue
        if not geom_slug:
            raise FileNotFoundError(f"Missing {p} and --geom-slug not provided")
        _download_kaggle_file_with_retry(
            geom_slug, fname, geom_dir, token_file=token_file, token_map_json=token_map_json
        )
    return geom_dir


def _merge_direct_npz(
    worker_direct_paths: list[Path],
    vocab_size: int,
    syn_size: int,
    k_ng2: int,
    k_syn3: int,
    min_cnt: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact sparse aggregation of worker direct.npz top-k row slices + row denominators."""
    import scipy.sparse as sp

    def _merge_one(key_prefix: str, n_rows: int, k_out: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tot_sum = np.zeros(n_rows, dtype=np.uint64)
        acc_mat: sp.csr_matrix | None = None
        for p in worker_direct_paths:
            with np.load(p) as z:
                tot_sum += z[f"{key_prefix}_tot"].astype(np.uint64)
                tok = z[f"{key_prefix}_tok"]
                cnt = z[f"{key_prefix}_cnt"]
                k_top = tok.shape[1]
                mask = (tok >= 0) & (cnt > 0)
                if np.any(mask):
                    flat_m = mask.ravel()
                    rows = np.repeat(np.arange(n_rows, dtype=np.int32), k_top)[flat_m]
                    cols = tok.ravel()[flat_m].astype(np.int32)
                    vals = cnt.ravel()[flat_m].astype(np.float64)
                    m = sp.csr_matrix((vals, (rows, cols)), shape=(n_rows, vocab_size))
                    m.sum_duplicates()
                    acc_mat = m if acc_mat is None else (acc_mat + m)
        if acc_mat is not None:
            acc_mat.sum_duplicates()

        out_c = np.zeros(n_rows, dtype=np.uint8)
        out_t = np.full((n_rows, k_out), -1, dtype=np.int16)
        out_v = np.zeros((n_rows, k_out), dtype=np.uint8)
        if acc_mat is not None:
            indptr = acc_mat.indptr
            indices = acc_mat.indices
            data = acc_mat.data
            for r in range(n_rows):
                s, e = int(indptr[r]), int(indptr[r + 1])
                if s == e:
                    continue
                r_tok = indices[s:e]
                r_cnt = data[s:e]
                keep_m = r_cnt >= float(min_cnt)
                if not np.any(keep_m):
                    continue
                r_tok = r_tok[keep_m]
                r_cnt = r_cnt[keep_m]
                order = np.lexsort((r_tok, -r_cnt))
                if len(order) > k_out:
                    order = order[:k_out]
                sel_tok = r_tok[order]
                sel_cnt = r_cnt[order]
                tot_r = max(float(tot_sum[r]), float(r_cnt.sum()))
                out_c[r] = int(np.clip(np.rint(13.7 * np.log1p(max(tot_r, 0.0))), 1, 255))
                probs = np.clip(sel_cnt / (tot_r + 2.0), 0.0, 1.0)
                q = np.rint(255.0 * np.sqrt(probs)).astype(np.int64)
                q = np.where((probs > 0.0) & (q < 1), 1, q)
                q = np.clip(q, 0, 255).astype(np.uint8)
                n_k = len(sel_tok)
                out_t[r, :n_k] = sel_tok.astype(np.int16)
                out_v[r, :n_k] = q
        del acc_mat
        return out_c, out_t, out_v

    ng2_c, ng2_t, ng2_v = _merge_one("ng2", vocab_size, k_ng2)
    syn3_c, syn3_t, syn3_v = _merge_one("syn3", syn_size * syn_size, k_syn3)
    return ng2_c, ng2_t, ng2_v, syn3_c, syn3_t, syn3_v


def run_mode_geom(args: argparse.Namespace, tmp_dir: Path, out_dir: Path, eff_cpus: int) -> None:
    """Stage 0: Compute clean SVD-128 + concept_A geometry and upload to Kaggle."""
    if not args.base_1b_dir and not args.base_1b_slug:
        raise ValueError("--base-1b-dir or --base-1b-slug is required for --mode geom")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    base_dir = Path(args.base_1b_dir) if args.base_1b_dir else (tmp_dir / "in_1b")
    _inherit_base_artifacts(
        base_dir,
        out_dir,
        base_slug=args.base_1b_slug,
        token_file=args.write_token_file,
        token_map_json=args.token_map_json,
    )
    tokenizer = Tokenizer.from_file(str(out_dir / "bpe32k.json"))
    val_docs = load_jsonl_docs(out_dir / "val_docs.jsonl")
    test_docs = load_jsonl_docs(out_dir / "test_docs.jsonl")
    excluded_sha = {hashlib.sha256(d.encode("utf-8")).digest() for d in (val_docs + test_docs)}

    shards = _list_fineweb_100bt_shards()
    pq_cache = tmp_dir / "pq_geom"
    pq_cache.mkdir(parents=True, exist_ok=True)
    seed_docs: list[str] = []
    geom_shards: list[str] = []
    try:
        for s_path in shards:
            if len(seed_docs) >= args.svd_docs:
                break
            for attempt in range(6):
                try:
                    local_p = Path(
                        hf_hub_download(
                            repo_id="HuggingFaceFW/fineweb-edu",
                            filename=s_path,
                            repo_type="dataset",
                            local_dir=str(pq_cache),
                        )
                    )
                    break
                except Exception as e:
                    wait_s = min(90, 5 * (2 ** attempt))
                    print(f"[geom] hf retry {attempt+1} for {s_path} in {wait_s}s: {e}", flush=True)
                    time.sleep(wait_s)
            else:
                raise RuntimeError(f"Failed downloading {s_path}")
            docs = _iter_parquet_docs(local_p, excluded_sha)
            local_p.unlink(missing_ok=True)
            need = args.svd_docs - len(seed_docs)
            seed_docs.extend(docs[:need])
            geom_shards.append(s_path)
            del docs
    finally:
        shutil.rmtree(pq_cache, ignore_errors=True)

    cfg = TableConfig.scale_8gb(corpus_tokens=args.compile_tokens)
    geom_cache = out_dir / "geom_cache.npz"
    build_clean_semantic_geometry(tokenizer, seed_docs, cfg, out_dir, cache_path=geom_cache, cooc_min=12.0)
    (out_dir / "geom_meta.json").write_text(
        json.dumps(
            {
                "svd_docs": len(seed_docs),
                "geom_shards": geom_shards,
                "total_shards_available": len(shards),
                "vocab_size": cfg.vocab_size,
                "syn_size": cfg.syn_size,
                "concept_size": cfg.concept_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.upload_kaggle_slug:
        _upload_to_kaggle(
            out_dir,
            args.upload_kaggle_slug,
            token_file=args.write_token_file,
            token_map_json=args.token_map_json,
            version_notes="Phase 1 Stage 0 SVD-128 & denoised concept_A geometry",
        )


def run_mode_map(args: argparse.Namespace, tmp_dir: Path, out_dir: Path, eff_cpus: int) -> None:
    """Stage 1: Compile an assigned shard range on one Colab VM into direct.npz + 9 .wbin files."""
    if args.shard_end <= args.shard_start:
        raise ValueError(f"Invalid shard range [{args.shard_start}, {args.shard_end})")
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    lib = _load_fast_lib(tmp_dir / "build")
    geom_dir = _ensure_geom_dir(
        Path(args.geom_dir) if args.geom_dir else (tmp_dir / "geom_in"),
        args.geom_slug,
        token_file=args.write_token_file,
        token_map_json=args.token_map_json,
    )
    tokenizer = Tokenizer.from_file(str(geom_dir / "bpe32k.json"))
    val_docs = load_jsonl_docs(geom_dir / "val_docs.jsonl")
    test_docs = load_jsonl_docs(geom_dir / "test_docs.jsonl")
    excluded_sha = {hashlib.sha256(d.encode("utf-8")).digest() for d in (val_docs + test_docs)}

    cfg = TableConfig.scale_8gb(corpus_tokens=args.compile_tokens)
    with np.load(geom_dir / "geom_cache.npz") as gz:
        syn_map = np.ascontiguousarray(gz["syn_of_tok"], dtype=np.int16)
        con_map = np.ascontiguousarray(gz["concept_of_tok"], dtype=np.int16)

    shards = _list_fineweb_100bt_shards()
    if args.shard_end > len(shards):
        raise ValueError(f"shard_end={args.shard_end} exceeds total shards {len(shards)}")
    my_shards = shards[args.shard_start : args.shard_end]
    print(
        f"[map w{args.worker_id:02d}] shards=[{args.shard_start}, {args.shard_end}) ({len(my_shards)} files) | "
        f"eff_cpus={eff_cpus} avail_ram={_avail_ram_gb():.1f}GB",
        flush=True,
    )

    pq_cache = tmp_dir / "pq_map"
    pq_cache.mkdir(parents=True, exist_ok=True)
    shard_q: queue.Queue[tuple[int, str, Path] | None] = queue.Queue(maxsize=1)
    stop_prefetch = threading.Event()

    def _pf() -> None:
        try:
            for offset, s_path in enumerate(my_shards):
                if stop_prefetch.is_set():
                    break
                for attempt in range(6):
                    try:
                        lp = Path(
                            hf_hub_download(
                                repo_id="HuggingFaceFW/fineweb-edu",
                                filename=s_path,
                                repo_type="dataset",
                                local_dir=str(pq_cache),
                            )
                        )
                        break
                    except Exception as e:
                        wait_s = min(90, 5 * (2 ** attempt))
                        print(f"[map w{args.worker_id:02d}] prefetch retry {attempt+1} {s_path} in {wait_s}s: {e}", flush=True)
                        time.sleep(wait_s)
                else:
                    raise RuntimeError(f"Failed downloading {s_path}")
                while not stop_prefetch.is_set():
                    try:
                        shard_q.put((args.shard_start + offset, s_path, lp), timeout=1.0)
                        break
                    except queue.Full:
                        continue
        finally:
            shard_q.put(None)

    threading.Thread(target=_pf, daemon=True).start()

    da = lib.wfw_direct_create(cfg.vocab_size, cfg.syn_size)
    if not da:
        raise RuntimeError("Failed allocating compact DirectAcc (2.89 GiB)")

    map_min_cnt = max(1, int(args.min_cnt))
    bits7 = _auto_bloom_bits(_total_ram_gb())
    bits7_arr = np.array(bits7, dtype=np.int32)
    n_stages = min(7, max(0, map_min_cnt - 1))
    bloom_gib = sum((1 << (b - 3)) for b in bits7[:n_stages]) / (1024.0 ** 3)
    bloom = lib.wfw_bloom_create(bits7_arr.ctypes.data, map_min_cnt)
    if not bloom:
        lib.wfw_direct_free(da)
        raise RuntimeError(f"Failed allocating {bloom_gib:.2f} GiB Bloom")
    compact_gb = 160.0 if args.compact_gb == 0.0 else float(args.compact_gb)
    compact_threshold = int(compact_gb * (1024 ** 3)) if compact_gb > 0 else (1 << 62)
    print(
        f"[map w{args.worker_id:02d}] allocated DirectAcc (2.89 GiB) + {n_stages}-stage Bloom ({bloom_gib:.2f} GiB, min_cnt={map_min_cnt}) | "
        f"chunk_tok={args.chunk_tokens:,} compact_gb={compact_gb:.0f} | avail_ram={_avail_ram_gb():.1f} GB",
        flush=True,
    )

    for old_b in tmp_dir.glob("*.bin"):
        old_b.unlink()
    seeds = np.array([_CHAN_SEED[ch] for ch in CORPUS_HASHED_CHANS], dtype=np.uint64)
    seen_tokens = 0
    t_p1 = time.perf_counter()
    chunk_parts: list[np.ndarray] = []
    chunk_len = 0
    bytes_since_compact = 0

    def _flush(arr_i32: np.ndarray) -> None:
        nonlocal bytes_since_compact
        em = ctypes.c_uint64(0)
        t0 = time.perf_counter()
        rc = lib.wfw_process_chunk(
            arr_i32.ctypes.data, len(arr_i32),
            syn_map.ctypes.data, con_map.ctypes.data, cfg.vocab_size, cfg.syn_size,
            da, bloom, seeds.ctypes.data, str(tmp_dir).encode("utf-8"), 64,
            eff_cpus, ctypes.byref(em),
        )
        if rc != 0:
            raise RuntimeError(f"wfw_process_chunk rc={rc}")
        bytes_since_compact += int(em.value) * 14
        dt = max(1e-3, time.perf_counter() - t_p1)
        print(
            f"[map w{args.worker_id:02d}] {seen_tokens/1e9:5.3f}B tok | avg={seen_tokens/dt/1e6:5.2f}M tok/s | "
            f"chunk={time.perf_counter()-t0:.1f}s | em={em.value:,} | avail_ram={_avail_ram_gb():.1f}GB",
            flush=True,
        )
        if bytes_since_compact >= compact_threshold:
            t_cp = time.perf_counter()
            ba = ctypes.c_uint64(0)
            rc_c = lib.wfw_compact_tmp_shards(str(tmp_dir).encode("utf-8"), 64, eff_cpus, ctypes.byref(ba))
            if rc_c != 0:
                raise RuntimeError(f"compact rc={rc_c}")
            bytes_since_compact = 0
            print(
                f"[map w{args.worker_id:02d}] compacted shards -> {ba.value/(1024**3):.2f} GiB in {time.perf_counter()-t_cp:.1f}s",
                flush=True,
            )

    try:
        while True:
            item = shard_q.get()
            if item is None:
                break
            _, s_path, lp = item
            try:
                for batch_docs in _iter_parquet_doc_batches(lp, excluded_sha, batch_size=2048):
                    encs = tokenizer.encode_batch(batch_docs)
                    flat = array.array("i")
                    for enc in encs:
                        if enc.ids:
                            flat.append(0)
                            flat.fromlist(enc.ids)
                    del encs, batch_docs
                    if not flat:
                        continue
                    b_arr = np.frombuffer(flat, dtype=np.int32).copy()
                    chunk_parts.append(b_arr)
                    chunk_len += int(b_arr.size)
                    while chunk_len >= args.chunk_tokens:
                        full = np.concatenate(chunk_parts) if len(chunk_parts) > 1 else chunk_parts[0]
                        arr = np.ascontiguousarray(full[: args.chunk_tokens])
                        rem = full[args.chunk_tokens :]
                        chunk_parts = [np.ascontiguousarray(rem)] if rem.size > 0 else []
                        chunk_len = int(rem.size)
                        seen_tokens += int(arr.size)
                        _flush(arr)
                        del arr, full
            finally:
                lp.unlink(missing_ok=True)
                gc.collect()
        if chunk_len > 0:
            arr = np.ascontiguousarray(np.concatenate(chunk_parts) if len(chunk_parts) > 1 else chunk_parts[0])
            chunk_parts.clear()
            seen_tokens += int(arr.size)
            _flush(arr)
            del arr
    finally:
        stop_prefetch.set()
        lib.wfw_bloom_free(bloom)
        shutil.rmtree(pq_cache, ignore_errors=True)

    direct_top_k = 24
    ss = cfg.syn_size * cfg.syn_size
    ng2_tot = np.zeros(cfg.vocab_size, dtype=np.uint64)
    ng2_tok = np.full((cfg.vocab_size, direct_top_k), -1, dtype=np.int16)
    ng2_cnt = np.zeros((cfg.vocab_size, direct_top_k), dtype=np.uint32)
    syn3_tot = np.zeros(ss, dtype=np.uint64)
    syn3_tok = np.full((ss, direct_top_k), -1, dtype=np.int16)
    syn3_cnt = np.zeros((ss, direct_top_k), dtype=np.uint32)
    try:
        rc_de = lib.wfw_direct_export_topk(
            da, direct_top_k,
            ng2_tot.ctypes.data, ng2_tok.ctypes.data, ng2_cnt.ctypes.data,
            syn3_tot.ctypes.data, syn3_tok.ctypes.data, syn3_cnt.ctypes.data,
            eff_cpus,
        )
        if rc_de != 0:
            raise RuntimeError(f"wfw_direct_export_topk rc={rc_de}")
    finally:
        lib.wfw_direct_free(da)
    gc.collect()
    _malloc_trim()

    direct_p = out_dir / "direct.npz"
    np.savez(
        direct_p,
        ng2_tot=ng2_tot,
        ng2_tok=ng2_tok,
        ng2_cnt=ng2_cnt,
        syn3_tot=syn3_tot,
        syn3_tok=syn3_tok,
        syn3_cnt=syn3_cnt,
    )
    del ng2_tot, ng2_tok, ng2_cnt, syn3_tot, syn3_tok, syn3_cnt

    cms_off = min(7, max(0, map_min_cnt - 1))
    k_attr = {n_: k_ for n_, _, k_ in HASHED_TABLE_SPECS}
    chan_stats: dict[str, dict[str, int]] = {}
    for ch in CORPUS_HASHED_CHANS:
        kw = int(getattr(cfg, k_attr[ch]))
        k_keep = min(8, kw + 2)
        wbin_p = out_dir / f"{ch}.wbin"
        k_recs, k_grps = ctypes.c_uint64(0), ctypes.c_uint64(0)
        rc_wb = lib.wfw_export_worker_wbin(
            str(tmp_dir).encode("utf-8"), ch.encode("utf-8"), 64,
            cms_off, map_min_cnt, k_keep, eff_cpus,
            str(wbin_p).encode("utf-8"), ctypes.byref(k_recs), ctypes.byref(k_grps),
        )
        if rc_wb != 0:
            raise RuntimeError(f"wfw_export_worker_wbin {ch} rc={rc_wb}")
        chan_stats[ch] = {
            "kept_recs": int(k_recs.value),
            "groups": int(k_grps.value),
            "bytes": int(wbin_p.stat().st_size),
        }
        print(f"[map w{args.worker_id:02d}] exported {ch}.wbin: recs={k_recs.value:,} mb={wbin_p.stat().st_size/1e6:.1f}", flush=True)

    meta = {
        "worker_id": args.worker_id,
        "shard_start": args.shard_start,
        "shard_end": args.shard_end,
        "shards": my_shards,
        "seen_tokens": seen_tokens,
        "map_min_cnt": map_min_cnt,
        "direct_top_k": direct_top_k,
        "channel_stats": chan_stats,
        "elapsed_s": round(time.perf_counter() - t_p1, 1),
    }
    (out_dir / "worker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if args.upload_kaggle_slug:
        _upload_to_kaggle(
            out_dir,
            args.upload_kaggle_slug,
            token_file=args.write_token_file,
            token_map_json=args.token_map_json,
            version_notes=f"Phase 1 30B worker {args.worker_id:02d} shards [{args.shard_start},{args.shard_end})",
        )


def _discover_local_workers(
    root_dirs: list[Path],
    geom_dir_arg: str = "",
) -> tuple[Path | None, list[dict]]:
    """Discover geom_cache.npz dir and deduplicated worker dirs under mounted --worker-roots."""
    geom_dir: Path | None = None
    if geom_dir_arg:
        cand = Path(geom_dir_arg)
        if (cand / "geom_cache.npz").exists():
            geom_dir = cand
    if geom_dir is None:
        for r in root_dirs:
            if not r.exists():
                continue
            found = sorted(r.rglob("geom_cache.npz"), key=lambda p: len(str(p)))
            if found:
                geom_dir = found[0].parent
                break

    best_by_range: dict[tuple[int, int], dict] = {}
    for r in root_dirs:
        if not r.exists():
            continue
        for mp in sorted(r.rglob("worker_meta.json"), key=lambda p: len(str(p))):
            w_dir = mp.parent
            if not (w_dir / "direct.npz").exists():
                continue
            try:
                wm = json.loads(mp.read_text(encoding="utf-8"))
                key = (int(wm["shard_start"]), int(wm["shard_end"]))
            except Exception:
                continue
            entry = {
                "dir": w_dir,
                "meta": wm,
                "worker_id": int(wm.get("worker_id", 0)),
                "shard_start": key[0],
                "shard_end": key[1],
                "label": str(w_dir),
            }
            prev = best_by_range.get(key)
            if prev is None or len(str(w_dir)) < len(str(prev["dir"])):
                best_by_range[key] = entry

    workers = sorted(best_by_range.values(), key=lambda e: (e["shard_start"], e["worker_id"]))
    return geom_dir, workers


def run_mode_merge(args: argparse.Namespace, tmp_dir: Path, out_dir: Path, eff_cpus: int) -> None:
    """Stage 2: Merge all worker direct.npz + .wbin slices into 7.96 GiB tables_fw.pt & optionally upload."""
    root_strs = [s.strip() for s in args.worker_roots.split(",") if s.strip()]
    worker_slugs = [s.strip() for s in args.worker_datasets.split(",") if s.strip()]
    if not root_strs and not worker_slugs:
        raise ValueError("--worker-roots or --worker-datasets is required for --mode merge")
    from tokenizers import Tokenizer

    lib = _load_fast_lib(tmp_dir / "build")
    local_workers: list[dict] = []
    geom_hint: Path | None = Path(args.geom_dir) if args.geom_dir else None
    if root_strs:
        found_geom, local_workers = _discover_local_workers([Path(r) for r in root_strs], args.geom_dir)
        if not local_workers:
            raise FileNotFoundError(f"No valid worker dirs (worker_meta.json + direct.npz) under {root_strs}")
        if found_geom is not None:
            geom_hint = found_geom

    geom_dir = _ensure_geom_dir(
        geom_hint if geom_hint is not None else (tmp_dir / "geom_in"),
        args.geom_slug,
        token_file=args.write_token_file,
        token_map_json=args.token_map_json,
    )
    _inherit_base_artifacts(geom_dir, out_dir)
    tokenizer = Tokenizer.from_file(str(out_dir / "bpe32k.json"))
    val_docs = load_jsonl_docs(out_dir / "val_docs.jsonl")
    test_docs = load_jsonl_docs(out_dir / "test_docs.jsonl")

    seen_tokens = 0
    compile_shards_used: list[str] = []
    max_shard_end = 0
    direct_paths: list[Path] = []
    cleanup_direct = False
    if local_workers:
        for idx, w_info in enumerate(local_workers):
            wm = w_info["meta"]
            dp = w_info["dir"] / "direct.npz"
            seen_tokens += int(wm["seen_tokens"])
            compile_shards_used.extend(wm.get("shards", []))
            max_shard_end = max(max_shard_end, int(wm["shard_end"]))
            direct_paths.append(dp)
            print(f"[merge] local worker {idx} ({w_info['dir']}): {wm['seen_tokens']/1e9:.3f}B tok shards=[{wm['shard_start']},{wm['shard_end']})", flush=True)
    else:
        cleanup_direct = True
        for idx, slug in enumerate(worker_slugs):
            w_dir = tmp_dir / f"w_{idx:02d}"
            meta_p = _download_kaggle_file_with_retry(
                slug, "worker_meta.json", w_dir, token_file=args.write_token_file, token_map_json=args.token_map_json
            )
            wm = json.loads(meta_p.read_text(encoding="utf-8"))
            seen_tokens += int(wm["seen_tokens"])
            compile_shards_used.extend(wm.get("shards", []))
            max_shard_end = max(max_shard_end, int(wm["shard_end"]))
            dp = _download_kaggle_file_with_retry(
                slug, "direct.npz", w_dir, token_file=args.write_token_file, token_map_json=args.token_map_json
            )
            direct_paths.append(dp)
            print(f"[merge] worker {idx} ({slug}): {wm['seen_tokens']/1e9:.3f}B tok shards=[{wm['shard_start']},{wm['shard_end']})", flush=True)

    cfg = TableConfig.scale_8gb(corpus_tokens=seen_tokens)
    rarity, syn_map, con_map, a_idx, a_val, emit_tok, emit_val = build_clean_semantic_geometry(
        tokenizer, [], cfg, out_dir, cache_path=geom_dir / "geom_cache.npz", cooc_min=12.0
    )[1:]

    t_dm = time.perf_counter()
    ng2_c, ng2_t, ng2_v, syn3_c, syn3_t, syn3_v = _merge_direct_npz(
        direct_paths, cfg.vocab_size, cfg.syn_size, cfg.k_ng2, cfg.k_syn3, min_cnt=2
    )
    if cleanup_direct:
        for dp in direct_paths:
            dp.unlink(missing_ok=True)
    gc.collect()
    _malloc_trim()
    print(f"[merge] merged direct ng2+syn3 in {time.perf_counter()-t_dm:.1f}s (avail_ram={_avail_ram_gb():.1f}GB)", flush=True)

    bank = SparseTableBankFW(cfg)
    bank.tok_rarity.copy_(torch.from_numpy(rarity))
    bank.syn_of_tok.copy_(torch.from_numpy(syn_map))
    bank.concept_of_tok.copy_(torch.from_numpy(con_map))
    bank.concept_A_idx.copy_(torch.from_numpy(a_idx))
    bank.concept_A_val.copy_(torch.from_numpy(a_val))
    bank.concept_emit_tok.copy_(torch.from_numpy(emit_tok))
    bank.concept_emit_val.copy_(torch.from_numpy(emit_val))
    bank.ng2_cnt.copy_(torch.from_numpy(ng2_c))
    bank.ng2_tok.copy_(torch.from_numpy(ng2_t))
    bank.ng2_val.copy_(torch.from_numpy(ng2_v))
    bank.syn3_cnt.copy_(torch.from_numpy(syn3_c))
    bank.syn3_tok.copy_(torch.from_numpy(syn3_t))
    bank.syn3_val.copy_(torch.from_numpy(syn3_v))
    del ng2_c, ng2_t, ng2_v, syn3_c, syn3_t, syn3_v

    k_attr = {n_: k_ for n_, _, k_ in HASHED_TABLE_SPECS}
    for ch in CORPUS_HASHED_CHANS:
        t_c = time.perf_counter()
        ch_dir = tmp_dir / f"merge_{ch}"
        wbin_paths: list[Path] = []
        tot_bytes = 0
        cleanup_ch_dir = False
        if local_workers:
            for w_info in local_workers:
                wp = w_info["dir"] / f"{ch}.wbin"
                if not wp.exists():
                    raise FileNotFoundError(f"Missing {wp} under mounted worker dir")
                wbin_paths.append(wp)
                tot_bytes += int(wp.stat().st_size)
        else:
            cleanup_ch_dir = True
            for idx, slug in enumerate(worker_slugs):
                wp = _download_kaggle_file_with_retry(
                    slug, f"{ch}.wbin", ch_dir / f"w_{idx:02d}",
                    token_file=args.write_token_file, token_map_json=args.token_map_json,
                )
                wbin_paths.append(wp)
                tot_bytes += int(wp.stat().st_size)

        c_paths = (ctypes.c_char_p * len(wbin_paths))(*[str(p).encode("utf-8") for p in wbin_paths])
        tot_gb = tot_bytes / (1024.0 ** 3)
        safe_threads = max(1, min(eff_cpus, 4))
        ins, drp = ctypes.c_uint64(0), ctypes.c_uint64(0)
        tbl_cnt = getattr(bank, f"{ch}_cnt").numpy()
        kw = int(getattr(cfg, k_attr[ch]))
        rc = lib.wfw_merge_channel_wbins(
            c_paths, len(wbin_paths), 64, int(args.global_min_cnt),
            tbl_cnt.shape[0], kw, 0.65, safe_threads,
            getattr(bank, f"{ch}_tag").numpy().ctypes.data,
            tbl_cnt.ctypes.data,
            getattr(bank, f"{ch}_tok").numpy().ctypes.data,
            getattr(bank, f"{ch}_val").numpy().ctypes.data,
            ctypes.byref(ins), ctypes.byref(drp),
        )
        if cleanup_ch_dir:
            shutil.rmtree(ch_dir, ignore_errors=True)
        gc.collect()
        _malloc_trim()
        if rc != 0:
            raise RuntimeError(f"wfw_merge_channel_wbins {ch} rc={rc}")
        print(
            f"[merge] {ch:12s} ({time.perf_counter()-t_c:5.1f}s, in={tot_gb:.2f}GB, th={safe_threads}): "
            f"inserted={ins.value:,} probe_drops={drp.value:,} avail_ram={_avail_ram_gb():.1f}GB",
            flush=True,
        )

    world_p, _, _ = write_kb_files(out_dir)
    world_lines = world_p.read_text(encoding="utf-8").splitlines()
    kb_rules = compile_kb_rules(
        world_lines,
        encode_fn=lambda s: tokenizer.encode(s).ids,
        concept_id_of_tok=con_map,
        tok_rarity=rarity,
        base_count=5000.0 * max(1.0, seen_tokens / 1_000_000_000.0),
    )
    kb_res = bank.hot_swap_wsp(kb_rules, replace_existing=False)
    print(f"[merge] injected {len(world_lines)} KB lines -> wsp={kb_res}", flush=True)

    tables_path = out_dir / "tables_fw.pt"
    bank.save_tables(tables_path)
    stats = bank.table_stats()
    (out_dir / "table_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    shards = _list_fineweb_100bt_shards()
    last_shard_idx = max(0, max_shard_end - 1)
    train_start_shard = shards[max_shard_end] if max_shard_end < len(shards) else ""
    split_meta = {
        "source_dataset": "HuggingFaceFW/fineweb-edu",
        "source_config": "sample-100BT",
        "mode": "mapreduce",
        "compile_tokens": seen_tokens,
        "global_min_cnt": args.global_min_cnt,
        "worker_datasets": [w["label"] for w in local_workers] if local_workers else worker_slugs,
        "compile_shards": compile_shards_used,
        "last_compile_shard_idx": last_shard_idx,
        "train_start_shard": train_start_shard,
        "total_shards_available": len(shards),
        "val_docs": len(val_docs),
        "test_docs": len(test_docs),
    }
    (out_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    print(
        f"[merge] saved tables_fw.pt ({tables_path.stat().st_size / (1024**3):.2f} GiB, "
        f"nz={stats['_total']['nonzero_entries']:,}) | seen={seen_tokens/1e9:.3f}B | train_start={train_start_shard}",
        flush=True,
    )

    if args.upload_kaggle_slug:
        _upload_to_kaggle(
            out_dir,
            args.upload_kaggle_slug,
            token_file=args.write_token_file,
            token_map_json=args.token_map_json,
            version_notes="Phase 1 30B 8GB table (MapReduce merge)",
        )

    if args.eval_pure_sparse and not args.skip_pure_sparse:
        torch.set_num_threads(eff_cpus)
        ps_val = eval_pure_sparse(bank, tokenizer, val_docs, torch.device("cpu"), batch_size=8, chunk_t=64)
        ps_test = eval_pure_sparse(bank, tokenizer, test_docs, torch.device("cpu"), batch_size=8, chunk_t=64)
        ps_out = {"val": ps_val, "test": ps_test, "compiled_tokens": seen_tokens}
        (out_dir / "pure_sparse_eval.json").write_text(json.dumps(ps_out, indent=2), encoding="utf-8")
        print(f"[eval] PureSparse 0-GD: val_bpb={ps_val['bpb']:.4f} test_bpb={ps_test['bpb']:.4f}", flush=True)


def main() -> None:
    eff_cpus = _effective_cpus()
    os.environ["RAYON_NUM_THREADS"] = str(eff_cpus)
    os.environ["OMP_NUM_THREADS"] = str(eff_cpus)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    torch.set_num_threads(eff_cpus)

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "geom", "map", "merge"], default="single")
    ap.add_argument("--base-1b-dir", default="")
    ap.add_argument("--base-1b-slug", default="")
    ap.add_argument("--geom-dir", default="")
    ap.add_argument("--geom-slug", default="")
    ap.add_argument("--out-dir", default="out_30b")
    ap.add_argument("--tmp-dir", default="tmp_30b")
    ap.add_argument("--compile-tokens", type=int, default=30_000_000_000)
    ap.add_argument("--svd-docs", type=int, default=200_000)
    ap.add_argument("--chunk-tokens", type=int, default=25_000_000)
    ap.add_argument("--compact-gb", type=float, default=0.0)
    ap.add_argument("--min-cnt", type=int, default=8)
    ap.add_argument("--shard-start", type=int, default=0)
    ap.add_argument("--shard-end", type=int, default=-1)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--worker-datasets", default="")
    ap.add_argument("--worker-roots", default="")
    ap.add_argument("--global-min-cnt", type=int, default=6)
    ap.add_argument("--write-token-file", default="")
    ap.add_argument("--token-map-json", default="")
    ap.add_argument("--upload-kaggle-slug", default="")
    ap.add_argument("--eval-pure-sparse", action="store_true", default=True)
    ap.add_argument("--skip-pure-sparse", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    tmp_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if args.self_test:
        run_self_test(tmp_dir, eff_cpus=eff_cpus)
        return
    if args.mode == "geom":
        run_mode_geom(args, tmp_dir, out_dir, eff_cpus=eff_cpus)
        return
    if args.mode == "map":
        run_mode_map(args, tmp_dir, out_dir, eff_cpus=eff_cpus)
        return
    if args.mode == "merge":
        run_mode_merge(args, tmp_dir, out_dir, eff_cpus=eff_cpus)
        return
    if not args.base_1b_dir:
        raise ValueError("--base-1b-dir is required in single mode")

    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    lib = _load_fast_lib(tmp_dir / "build")
    base_dir = Path(args.base_1b_dir)
    for req_name in ("bpe32k.json", "val_docs.jsonl", "test_docs.jsonl", "qwen35_baseline.json"):
        src = base_dir / req_name
        if not src.exists():
            raise FileNotFoundError(f"Missing required inherited artifact {src}")
        dst = out_dir / req_name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)

    tokenizer = Tokenizer.from_file(str(out_dir / "bpe32k.json"))
    val_docs = load_jsonl_docs(out_dir / "val_docs.jsonl")
    test_docs = load_jsonl_docs(out_dir / "test_docs.jsonl")
    excluded_sha = {hashlib.sha256(d.encode("utf-8")).digest() for d in (val_docs + test_docs)}
    print(f"[init] inherited BPE-32k + {len(val_docs)} val + {len(test_docs)} test docs (sha_ex={len(excluded_sha)})", flush=True)

    shards = _list_fineweb_100bt_shards()
    print(f"[init] found {len(shards)} sample/100BT Parquet shards (starting sequential prefetch)", flush=True)

    pq_cache = tmp_dir / "pq_cache"
    pq_cache.mkdir(parents=True, exist_ok=True)
    shard_q: queue.Queue[tuple[int, str, Path] | None] = queue.Queue(maxsize=1)
    stop_prefetch = threading.Event()

    def _prefetch_worker() -> None:
        try:
            for s_idx, s_path in enumerate(shards):
                if stop_prefetch.is_set():
                    break
                for attempt in range(6):
                    try:
                        local_p = Path(
                            hf_hub_download(
                                repo_id="HuggingFaceFW/fineweb-edu",
                                filename=s_path,
                                repo_type="dataset",
                                local_dir=str(pq_cache),
                            )
                        )
                        break
                    except Exception as e:
                        wait_s = min(90, 5 * (2 ** attempt))
                        print(f"[prefetch] retry {attempt+1} for {s_path} in {wait_s}s: {e}", flush=True)
                        time.sleep(wait_s)
                else:
                    raise RuntimeError(f"Failed downloading {s_path}")
                while not stop_prefetch.is_set():
                    try:
                        shard_q.put((s_idx, s_path, local_p), timeout=1.0)
                        break
                    except queue.Full:
                        continue
        finally:
            shard_q.put(None)

    pf_th = threading.Thread(target=_prefetch_worker, daemon=True)
    pf_th.start()

    cfg = TableConfig.scale_8gb(corpus_tokens=args.compile_tokens)
    print(
        f"[init] target cfg=scale_8gb (~{cfg.estimated_bytes() / (1024**3):.2f} GiB) | "
        f"eff_cpus={eff_cpus} (host={os.cpu_count()}) | total_ram={_total_ram_gb():.1f} GB | avail_ram={_avail_ram_gb():.1f} GB",
        flush=True,
    )

    geom_cache = tmp_dir / "geom_cache.npz"
    seed_docs: list[str] = []
    buffered_shards: list[tuple[int, str, list[str]]] = []
    if not geom_cache.exists():
        while len(seed_docs) < args.svd_docs:
            item = shard_q.get()
            if item is None:
                break
            s_idx, s_path, local_p = item
            docs = _iter_parquet_docs(local_p, excluded_sha)
            local_p.unlink(missing_ok=True)
            need = args.svd_docs - len(seed_docs)
            seed_docs.extend(docs[:need])
            buffered_shards.append((s_idx, s_path, docs))

    svd_norm, rarity, syn_map, con_map, a_idx, a_val, emit_tok, emit_val = build_clean_semantic_geometry(
        tokenizer, seed_docs, cfg, out_dir, cache_path=geom_cache, cooc_min=12.0
    )
    del seed_docs, svd_norm
    gc.collect()
    _malloc_trim()

    # Pass 1: Allocate 2.89 GiB compact DirectAcc + 7-Stage Atomic Bloom Cascade.
    da = lib.wfw_direct_create(cfg.vocab_size, cfg.syn_size)
    if not da:
        raise RuntimeError("Failed allocating compact DirectAcc (2.89 GiB)")

    bits7 = _auto_bloom_bits(_total_ram_gb())
    bits7_arr = np.array(bits7, dtype=np.int32)
    n_stages = min(7, max(0, args.min_cnt - 1))
    bloom_gib = sum((1 << (b - 3)) for b in bits7[:n_stages]) / (1024.0 ** 3)
    bloom = lib.wfw_bloom_create(bits7_arr.ctypes.data, args.min_cnt)
    if not bloom:
        lib.wfw_direct_free(da)
        raise RuntimeError(f"Failed allocating {bloom_gib:.2f} GiB Bloom cascade")
    print(
        f"[pass1] allocated DirectAcc (2.89 GiB) + {n_stages}-stage Bloom ({bloom_gib:.2f} GiB, min_cnt={args.min_cnt}) | "
        f"avail_ram={_avail_ram_gb():.1f} GB",
        flush=True,
    )

    seeds = np.array([_CHAN_SEED[ch] for ch in CORPUS_HASHED_CHANS], dtype=np.uint64)
    seen_tokens = 0
    compile_shards_used: list[str] = []
    last_shard_idx = -1
    t_p1 = time.perf_counter()

    for old_b in tmp_dir.glob("*.bin"):
        old_b.unlink()

    chunk_parts: list[np.ndarray] = []
    chunk_len = 0
    bytes_since_compact = 0
    single_compact_gb = 28.0 if args.compact_gb == 0.0 else float(args.compact_gb)
    compact_threshold = int(single_compact_gb * (1024 ** 3)) if single_compact_gb > 0 else (1 << 62)

    def _flush_chunk(arr_i32: np.ndarray) -> None:
        nonlocal bytes_since_compact
        em = ctypes.c_uint64(0)
        t_c0 = time.perf_counter()
        rc = lib.wfw_process_chunk(
            arr_i32.ctypes.data, len(arr_i32),
            syn_map.ctypes.data, con_map.ctypes.data, cfg.vocab_size, cfg.syn_size,
            da, bloom, seeds.ctypes.data, str(tmp_dir).encode("utf-8"), 64,
            eff_cpus, ctypes.byref(em),
        )
        if rc != 0:
            raise RuntimeError(f"wfw_process_chunk returned {rc}")
        bytes_since_compact += int(em.value) * 14
        dt_tot = max(1e-3, time.perf_counter() - t_p1)
        print(
            f"[pass1] {seen_tokens/1e9:6.3f}B / {args.compile_tokens/1e9:.1f}B tok | "
            f"avg={seen_tokens/dt_tot/1e6:5.2f}M tok/s | chunk={time.perf_counter()-t_c0:.1f}s | "
            f"emitted={em.value:,} | avail_ram={_avail_ram_gb():.1f} GB",
            flush=True,
        )
        if bytes_since_compact >= compact_threshold:
            t_cp = time.perf_counter()
            bytes_after = ctypes.c_uint64(0)
            rc_c = lib.wfw_compact_tmp_shards(str(tmp_dir).encode("utf-8"), 64, eff_cpus, ctypes.byref(bytes_after))
            if rc_c != 0:
                raise RuntimeError(f"wfw_compact_tmp_shards rc={rc_c}")
            bytes_since_compact = 0
            print(
                f"[pass1] compacted hashed shards -> {bytes_after.value / (1024**3):.2f} GiB in {time.perf_counter()-t_cp:.1f}s",
                flush=True,
            )

    try:
        shard_cursor = 0
        while seen_tokens < args.compile_tokens:
            if shard_cursor < len(buffered_shards):
                s_idx, s_path, docs = buffered_shards[shard_cursor]
                buffered_shards[shard_cursor] = (s_idx, s_path, [])
                shard_cursor += 1
            else:
                item = shard_q.get()
                if item is None:
                    break
                s_idx, s_path, local_p = item
                docs = _iter_parquet_docs(local_p, excluded_sha)
                local_p.unlink(missing_ok=True)

            compile_shards_used.append(s_path)
            last_shard_idx = s_idx

            for i in range(0, len(docs), 4096):
                encs = tokenizer.encode_batch(docs[i : i + 4096])
                flat = array.array("i")
                for enc in encs:
                    if enc.ids:
                        flat.append(0)
                        flat.fromlist(enc.ids)
                if not flat:
                    continue
                b_arr = np.frombuffer(flat, dtype=np.int32).copy()
                chunk_parts.append(b_arr)
                chunk_len += int(b_arr.size)
                if chunk_len >= args.chunk_tokens or (seen_tokens + chunk_len >= args.compile_tokens):
                    full = np.concatenate(chunk_parts) if len(chunk_parts) > 1 else chunk_parts[0]
                    take_n = min(int(full.size), max(0, args.compile_tokens - seen_tokens))
                    if take_n > 0:
                        arr = np.ascontiguousarray(full[:take_n])
                        rem = full[take_n:]
                        chunk_parts = [np.ascontiguousarray(rem)] if rem.size > 0 else []
                        chunk_len = int(rem.size)
                        seen_tokens += take_n
                        _flush_chunk(arr)
                        del arr
                    del full
                    if seen_tokens >= args.compile_tokens:
                        break
            del docs

        if chunk_len > 0 and seen_tokens < args.compile_tokens:
            full = np.concatenate(chunk_parts) if len(chunk_parts) > 1 else chunk_parts[0]
            take_n = min(int(full.size), args.compile_tokens - seen_tokens)
            arr = np.ascontiguousarray(full[:take_n])
            chunk_parts.clear()
            chunk_len = 0
            seen_tokens += take_n
            _flush_chunk(arr)
            del arr, full
    finally:
        stop_prefetch.set()
        lib.wfw_bloom_free(bloom)
        print(f"[pass1] freed Bloom cascade (avail_ram={_avail_ram_gb():.1f} GB)", flush=True)

    shutil.rmtree(pq_cache, ignore_errors=True)

    # Pass 2A: Finalize DirectAcc (ng2 + syn3) into compact ~2 MB arrays and FREE 6.0 GiB BEFORE creating 7.96 GiB bank!
    t_p2 = time.perf_counter()
    ss = cfg.syn_size * cfg.syn_size
    ng2_c = np.zeros(cfg.vocab_size, dtype=np.uint8)
    ng2_t = np.full((cfg.vocab_size, cfg.k_ng2), -1, dtype=np.int16)
    ng2_v = np.zeros((cfg.vocab_size, cfg.k_ng2), dtype=np.uint8)
    syn3_c = np.zeros(ss, dtype=np.uint8)
    syn3_t = np.full((ss, cfg.k_syn3), -1, dtype=np.int16)
    syn3_v = np.zeros((ss, cfg.k_syn3), dtype=np.uint8)
    o1, z1, o2, z2 = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
    try:
        rc_df = lib.wfw_direct_finalize(
            da, 2,
            cfg.k_ng2, ng2_c.ctypes.data, ng2_t.ctypes.data, ng2_v.ctypes.data,
            cfg.k_syn3, syn3_c.ctypes.data, syn3_t.ctypes.data, syn3_v.ctypes.data,
            eff_cpus, ctypes.byref(o1), ctypes.byref(z1), ctypes.byref(o2), ctypes.byref(z2),
        )
        if rc_df != 0:
            raise RuntimeError(f"wfw_direct_finalize rc={rc_df}")
    finally:
        lib.wfw_direct_free(da)
    gc.collect()
    _malloc_trim()
    print(
        f"[pass2] ng2  occ={o1.value:,} nz={z1.value:,} | syn3 occ={o2.value:,} nz={z2.value:,} "
        f"({time.perf_counter()-t_p2:.2f}s, DirectAcc freed -> avail_ram={_avail_ram_gb():.1f} GB)",
        flush=True,
    )

    # Pass 2B: Allocate 7.96 GiB table bank cleanly and reduce the 9 hashed channels.
    cfg.corpus_tokens = seen_tokens
    bank = SparseTableBankFW(cfg)
    bank.tok_rarity.copy_(torch.from_numpy(rarity))
    bank.syn_of_tok.copy_(torch.from_numpy(syn_map))
    bank.concept_of_tok.copy_(torch.from_numpy(con_map))
    bank.concept_A_idx.copy_(torch.from_numpy(a_idx))
    bank.concept_A_val.copy_(torch.from_numpy(a_val))
    bank.concept_emit_tok.copy_(torch.from_numpy(emit_tok))
    bank.concept_emit_val.copy_(torch.from_numpy(emit_val))
    bank.ng2_cnt.copy_(torch.from_numpy(ng2_c))
    bank.ng2_tok.copy_(torch.from_numpy(ng2_t))
    bank.ng2_val.copy_(torch.from_numpy(ng2_v))
    bank.syn3_cnt.copy_(torch.from_numpy(syn3_c))
    bank.syn3_tok.copy_(torch.from_numpy(syn3_t))
    bank.syn3_val.copy_(torch.from_numpy(syn3_v))
    del ng2_c, ng2_t, ng2_v, syn3_c, syn3_t, syn3_v

    k_attr = {n_: k_ for n_, _, k_ in HASHED_TABLE_SPECS}
    cms_off = min(7, max(0, args.min_cnt - 1))
    for ch in CORPUS_HASHED_CHANS:
        t_c = time.perf_counter()
        max_bin_gb = max((p.stat().st_size for p in tmp_dir.glob(f"{ch}_p*.bin")), default=0) / (1024.0 ** 3)
        avail = _avail_ram_gb()
        per_thread_gb = max(1.0, max_bin_gb * 2.8)
        safe_threads = max(1, min(eff_cpus, int((avail - 6.0) / per_thread_gb)))
        ins, drp = ctypes.c_uint64(0), ctypes.c_uint64(0)
        tbl_cnt = getattr(bank, f"{ch}_cnt").numpy()
        kw = int(getattr(cfg, k_attr[ch]))
        rc = lib.wfw_finalize_hashed(
            str(tmp_dir).encode("utf-8"), ch.encode("utf-8"), 64, cms_off, args.min_cnt,
            tbl_cnt.shape[0], kw, 0.65, safe_threads,
            getattr(bank, f"{ch}_tag").numpy().ctypes.data,
            tbl_cnt.ctypes.data,
            getattr(bank, f"{ch}_tok").numpy().ctypes.data,
            getattr(bank, f"{ch}_val").numpy().ctypes.data,
            ctypes.byref(ins), ctypes.byref(drp),
        )
        if rc != 0:
            raise RuntimeError(f"finalize_hashed {ch} rc={rc}")
        print(
            f"[pass2] {ch:12s} ({time.perf_counter()-t_c:5.1f}s, th={safe_threads}): "
            f"inserted={ins.value:,} probe_drops={drp.value:,} avail_ram={_avail_ram_gb():.1f}GB",
            flush=True,
        )
        gc.collect()
        _malloc_trim()

    print(f"[pass2] all 11 static channels packed in {time.perf_counter()-t_p2:.1f}s", flush=True)

    world_p, edits_p, _ = write_kb_files(out_dir)
    world_lines = world_p.read_text(encoding="utf-8").splitlines()
    kb_rules = compile_kb_rules(
        world_lines,
        encode_fn=lambda s: tokenizer.encode(s).ids,
        concept_id_of_tok=con_map,
        tok_rarity=rarity,
        base_count=5000.0 * max(1.0, seen_tokens / 1_000_000_000.0),
    )
    kb_res = bank.hot_swap_wsp(kb_rules, replace_existing=False)
    print(f"[save] injected {len(world_lines)} KB lines -> wsp={kb_res}", flush=True)

    tables_path = out_dir / "tables_fw.pt"
    bank.save_tables(tables_path)
    stats = bank.table_stats()
    (out_dir / "table_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    train_start_shard = shards[last_shard_idx + 1] if (last_shard_idx + 1) < len(shards) else ""
    split_meta = {
        "source_dataset": "HuggingFaceFW/fineweb-edu",
        "source_config": "sample-100BT",
        "compile_tokens": seen_tokens,
        "min_cnt": args.min_cnt,
        "compile_shards": compile_shards_used,
        "last_compile_shard_idx": last_shard_idx,
        "train_start_shard": train_start_shard,
        "total_shards_available": len(shards),
        "val_docs": len(val_docs),
        "test_docs": len(test_docs),
    }
    (out_dir / "split_meta.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    print(
        f"[save] saved tables_fw.pt ({tables_path.stat().st_size / (1024**3):.2f} GiB, "
        f"nz={stats['_total']['nonzero_entries']:,}) | train_start_shard={train_start_shard}",
        flush=True,
    )

    if args.upload_kaggle_slug:
        _upload_to_kaggle(
            out_dir,
            args.upload_kaggle_slug,
            token_file=args.write_token_file,
            token_map_json=args.token_map_json,
        )

    if args.eval_pure_sparse and not args.skip_pure_sparse:
        torch.set_num_threads(eff_cpus)
        ps_val = eval_pure_sparse(bank, tokenizer, val_docs, torch.device("cpu"), batch_size=8, chunk_t=64)
        ps_test = eval_pure_sparse(bank, tokenizer, test_docs, torch.device("cpu"), batch_size=8, chunk_t=64)
        ps_out = {"val": ps_val, "test": ps_test, "compiled_tokens": seen_tokens}
        (out_dir / "pure_sparse_eval.json").write_text(json.dumps(ps_out, indent=2), encoding="utf-8")
        print(f"[eval] PureSparse 0-GD: val_bpb={ps_val['bpb']:.4f} test_bpb={ps_test['bpb']:.4f}", flush=True)


if __name__ == "__main__":
    main()
