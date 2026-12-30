// w2k.cu — contract: w2k.h.
#include "kernels/w2k/w2k.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "core/log.h"
#include "core/names.h"
#include "kernels/gemm/gemm_fmt.cuh"

namespace PLUS_NS {

// ---- P4808 w2_skip ---------------------------------------------------------------------------------------------------
namespace w2k {
using gk::cp16;
using gk::cp4;
using gk::cp_commit;
using gk::cp_wait;
using gk::pdl_launch;
using gk::pdl_wait;
using Fmt = gk::fmt_mxfp8_bc;  // the dec kind's policy (staged activation rows, B operand, scale bytes)

constexpr int SK = 128;  // neurons a split a stage (one 128-k group)
constexpr int NS = 4;    // stages in the ring
constexpr int PD = 2;    // stages past the ring whose live units are prefetched into L2
constexpr int kPS = 68;  // fold rows (fp32): [MT tokens][64 rows + 4]

struct Copy {
  uint8_t* wk = nullptr;
  size_t bytes = 0;
  int rows = 0;  // the calls that take it: M ≤ rows
};
std::mutex g_mu;
std::unordered_map<const void*, Copy> g_copies;  // by the GemmLin's packed codes
int g_opt[2] = {0, 0};                           // k_w2<8> / <16>: the dynamic shared memory opted in (w2k_make)

// the packed codes [npad/16][k/32][512] (gemm.h kPackMx lane words) → the per-neuron units [npad/64][k][64]
__global__ void __launch_bounds__(256) k_unpack(const uint8_t* __restrict__ w, int k, size_t total,
                                                uint8_t* __restrict__ o) {
  const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
  if (i >= total) return;
  const int p = int(i & 63);
  const size_t u = i >> 6;  // unit b · k + c
  const int c = int(u % size_t(k)), b = int(u / size_t(k));
  const int ww = p >> 4, g = (p >> 1) & 7, h = p & 1;  // row 64b + 16ww + g + 8h
  const int T = 4 * b + ww, kb = c >> 5, t = (c & 31) >> 3, j = c & 7;
  // lane (g, t)'s word: row g k 8t … 8t+3 | row g+8 same | row g k 8t+4 … | row g+8 same
  o[i] = w[((size_t(T) * (k >> 5) + kb) * 32 + 4 * g + t) * 16 + (j < 4 ? 0 : 8) + 4 * h + (j & 3)];
}

// the activation of the call (ActMxBc, gemm_act_quant's bytes: q [M][K], qs ue8m0 [M][K/32]) and the live mask [K/32]
// (bit c of word i: neuron 32i + c has a byte not ±0 in some row). Grid K / 256, 8 warps: warp w rows w, w + 8 …; lane
// l the 8 neurons 256·blockIdx.x + 8l … (4 lanes a 32-group); the warps' live bits ORed in shared memory.
__global__ void __launch_bounds__(256) k_aq(const bf16* __restrict__ x, int ldx, int M, int K, uint8_t* __restrict__ q,
                                            uint8_t* __restrict__ qs, uint32_t* __restrict__ mask) {
  using A = gk::ActMxBc;
  pdl_wait();
  pdl_launch();
  __shared__ uint32_t sl[8][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c0 = blockIdx.x * 256 + 8 * lane;
  uint32_t live = 0;
  for (int m = warp; m < M; m += 8) {
    const uint4 v = *reinterpret_cast<const uint4*>(x + size_t(m) * ldx + c0);
    const uint32_t w4[4] = {v.x, v.y, v.z, v.w};
    float f[8], mx = A::kM0;
#pragma unroll
    for (int e = 0; e < 4; e++) {
      f[2 * e] = __uint_as_float(w4[e] << 16), f[2 * e + 1] = __uint_as_float(w4[e] & 0xffff0000u);
      mx = fmaxf(mx, fmaxf(fabsf(f[2 * e]), fabsf(f[2 * e + 1])));
    }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const A::S sc = A::scale(mx);
    uint32_t q0 = 0, q1 = 0;
#pragma unroll
    for (int e = 0; e < 4; e++) q0 |= A::q(f[e], sc) << (8 * e), q1 |= A::q(f[4 + e], sc) << (8 * e);
    *reinterpret_cast<uint2*>(q + size_t(m) * K + c0) = make_uint2(q0, q1);
    if ((lane & 3) == 0) qs[size_t(m) * (K >> 5) + (c0 >> 5)] = uint8_t(sc);
    // a byte's bit 7 after + 0x7f: the byte (sign cleared, ≤ 0x7f) is not 0 — no carry between bytes
    const uint32_t n0 = ((q0 & 0x7f7f7f7fu) + 0x7f7f7f7fu) & 0x80808080u;
    const uint32_t n1 = ((q1 & 0x7f7f7f7fu) + 0x7f7f7f7fu) & 0x80808080u;
    live |= ((n0 >> 7) & 1u) | ((n0 >> 14) & 2u) | ((n0 >> 21) & 4u) | ((n0 >> 28) & 8u) | ((n1 >> 3) & 16u) |
            ((n1 >> 10) & 32u) | ((n1 >> 17) & 64u) | ((n1 >> 24) & 128u);
  }
  sl[warp][lane] = live;
  __syncthreads();
  if (warp) return;
  uint32_t a = 0;
#pragma unroll
  for (int w = 0; w < 8; w++) a |= sl[w][lane];
  a <<= 8 * (lane & 3);
  a |= __shfl_xor_sync(0xffffffffu, a, 1);
  a |= __shfl_xor_sync(0xffffffffu, a, 2);
  if ((lane & 3) == 0) mask[c0 >> 5] = a;
}

// the call: a CTA a 64-row block b, 8 warps — warp w tile w & 3 of the block, K split w >> 2 (the weight's 2 splits:
// k [0, K/2) and [K/2, K)). A stage = SK neurons of each split: the live ones' units (4 lanes a unit, its 16-B pieces
// at 16·(piece ^ ((u >> 3) & 3)) — a warp's operand reads then hit 16 banks), MT rows of the activation as the dec
// kind stages them (Fmt::xchunk), the rows' scale words and the 4 tiles' weight scales of the group. A warp's A
// operand of k32 block kb: the 2-byte pairs (row g, row g + 8) of units 32kb + 8t + j, j < 8, at 16·(w ^ t) + 2g —
// byte-permuted into the packed copy's lane word. The chain and the fold are the dec kernel's (gemm_dec.cuh).
template <int MT>
constexpr int stage_split() {
  return SK * 64 + MT * SK + MT * 4 + 4 * 64;
}
template <int MT>
constexpr int smem_bytes(int K) {
  return NS * 2 * stage_split<MT>() + (K >> 5) * 4;
}
template <int MT>
__global__ void __launch_bounds__(256) k_w2(const uint8_t* __restrict__ W, const uint8_t* __restrict__ WS,
                                            const uint8_t* __restrict__ q, const uint8_t* __restrict__ qs,
                                            const uint32_t* __restrict__ mask, int K, int M, int n, bf16* __restrict__ y,
                                            int ldy) {
  constexpr int NT = MT / 8, WB = SK * 64, XB = MT * SK, SPL = stage_split<MT>(), STB = 2 * SPL;
  extern __shared__ __align__(16) uint8_t sm[];
  uint32_t* smask = reinterpret_cast<uint32_t*>(sm + NS * STB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int b = blockIdx.x, tw = warp & 3, z = warp >> 2;
  const int klen = K >> 1, nst = klen / SK, KB = K >> 5, KG = K >> 7;
  // a dead unit is never copied: its bytes are zero or a unit of an earlier stage (finite codes), never stale NaNs
  for (int i = tid; i < NS * STB / 16; i += 256) reinterpret_cast<uint4*>(sm)[i] = make_uint4(0, 0, 0, 0);
  pdl_wait();
  pdl_launch();
  for (int i = tid; i < KB; i += 256) smask[i] = mask[i];
  __syncthreads();
  const uint8_t* wb = W + size_t(b) * K * 64;  // the block's units [K][64]
  // the live units (one a thread: unit tid & 127 of split tid >> 7) and the 4 tiles' scales of stage st into L2
  auto prefetch = [&](int st) {
    if (st >= nst) return;
    const int zz = tid >> 7, kk = zz * klen + st * SK + (tid & 127);
    if ((smask[kk >> 5] >> (kk & 31)) & 1u) gk::l2_prefetch(wb + size_t(kk) * 64, 64);
    if (tid < 8)
      gk::l2_prefetch(WS + (size_t(4 * b + (tid & 3)) * KG + ((((tid >> 2) * klen) + st * SK) >> 7)) * 64, 64);
  };
  auto load = [&](int st, int buf) {
    prefetch(st + PD);
    uint8_t* S0 = sm + buf * STB;
    {  // units U = 64r + tid / 4 (split U >> 7, unit U & 127), piece tid % 4: a warp copies 8 whole units
      const int c = tid & 3;
#pragma unroll
      for (int r = 0; r < 4; r++) {
        const int U = 64 * r + (tid >> 2), zz = U >> 7, u = U & 127, kk = zz * klen + st * SK + u;
        if ((smask[kk >> 5] >> (kk & 31)) & 1u)
          cp16(S0 + zz * SPL + u * 64 + ((c ^ ((u >> 3) & 3)) << 4), wb + size_t(kk) * 64 + c * 16, true);
      }
    }
    for (int i = tid; i < 2 * MT * (SK / 16); i += 256) {
      const int zz = i / (MT * (SK / 16)), rem = i - zz * (MT * (SK / 16)), r = rem / (SK / 16), ch = rem % (SK / 16);
      const bool ok = r < M;
      cp16(S0 + zz * SPL + WB + r * SK + Fmt::xchunk(r, ch, SK) * 16,
           q + size_t(ok ? r : 0) * K + zz * klen + st * SK + ch * 16, ok);
    }
    if (tid < 2 * MT) {
      const int zz = tid / MT, r = tid % MT;
      const bool ok = r < M;
      cp4(S0 + zz * SPL + WB + XB + r * 4, qs + size_t(ok ? r : 0) * KB + ((zz * klen + st * SK) >> 5), ok);
    } else if (tid >= 64 && tid < 96) {  // the 4 tiles' scales of the group: [tile][K/128][64 B]
      const int i = tid - 64, zz = i >> 4, w = (i >> 2) & 3, pc = i & 3, G = (zz * klen + st * SK) >> 7;
      cp16(S0 + zz * SPL + WB + XB + MT * 4 + w * 64 + pc * 16,
           WS + (size_t(4 * b + w) * KG + G) * 64 + pc * 16, true);
    }
    cp_commit();
  };
  float acc[NT][4];
#pragma unroll
  for (int i = 0; i < NT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
  for (int i = 0; i < NS - 1; i++) {
    if (i < nst) load(i, i);
    else cp_commit();
  }
  const int srow = g + 8 * (lane & 1), uoff = ((tw ^ t) << 4) + 2 * g;
  for (int st = 0; st < nst; st++) {
    cp_wait<NS - 2>();
    __syncthreads();  // stage st landed; buffer (st − 1) % NS free
    if (st + NS - 1 < nst) load(st + NS - 1, (st + NS - 1) % NS);
    else cp_commit();
    const uint8_t* S0 = sm + (st % NS) * STB + z * SPL;
    const uint8_t* sx = S0 + WB;
    const uint8_t* sxs = sx + XB;
    const uint8_t* sws = sxs + MT * 4 + tw * 64;
#pragma unroll
    for (int kb = 0; kb < SK / 32; kb++) {
      const uint8_t* pu = S0 + (kb * 32 + 8 * t) * 64 + uoff;
      uint32_t v[8];
#pragma unroll
      for (int j = 0; j < 8; j++) v[j] = *reinterpret_cast<const uint16_t*>(pu + j * 64);
      const uint32_t p01 = __byte_perm(v[0], v[1], 0x5140), p23 = __byte_perm(v[2], v[3], 0x5140);
      const uint32_t p45 = __byte_perm(v[4], v[5], 0x5140), p67 = __byte_perm(v[6], v[7], 0x5140);
      const uint32_t a0 = __byte_perm(p01, p23, 0x5410), a1 = __byte_perm(p01, p23, 0x7632);
      const uint32_t a2 = __byte_perm(p45, p67, 0x5410), a3 = __byte_perm(p45, p67, 0x7632);
      const uint32_t sfa = sws[srow * 4 + kb];
#pragma unroll
      for (int nt = 0; nt < NT; nt++) {
        const int r = nt * 8 + g;
        const uint2 bv =
            *reinterpret_cast<const uint2*>(sx + r * SK + Fmt::xchunk(r, kb * 2 + (t >> 1), SK) * 16 + (t & 1) * 8);
        gk::mma_mx(acc[nt], a0, a1, a2, a3, bv.x, bv.y, sfa, sxs[r * 4 + kb]);
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  float* Pt = reinterpret_cast<float*>(sm);  // [2 splits][MT][kPS] (the ring is dead)
  {
    const int ra = tw * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; nt++) {
      const int m = z * MT + nt * 8 + 2 * t;
      Pt[m * kPS + ra] = acc[nt][0];
      Pt[(m + 1) * kPS + ra] = acc[nt][1];
      Pt[m * kPS + ra + 8] = acc[nt][2];
      Pt[(m + 1) * kPS + ra + 8] = acc[nt][3];
    }
  }
  __syncthreads();
  for (int e = tid; e < M * 64; e += 256) {
    const int m = e >> 6, j = e & 63, r = b * 64 + j;
    if (r >= n) continue;
    float v = Pt[m * kPS + j];  // v = p0, v += p1 (the dec kind's fold in split order)
    v += Pt[(MT + m) * kPS + j];
    y[size_t(m) * ldy + r] = __float2bfloat16_rn(v);
  }
}

void launch(const void* fn, dim3 grid, dim3 block, size_t smem, cudaStream_t s, void** args) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid, cfg.blockDim = block, cfg.dynamicSmemBytes = smem, cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at, cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelExC(&cfg, fn, args));
}
template <int MT>
void run(const Copy& cp, const GemmLin& L, const uint8_t* q, const uint8_t* qs, const uint32_t* mask, int M, bf16* y,
         int ldy, cudaStream_t s) {
  auto* fn = k_w2<MT>;
  const int smem = smem_bytes<MT>(L.k);
  if (smem > g_opt[MT == 16]) qlog::fail("w2k", "k_w2<%d>: %d B of shared memory, %d opted in", MT, smem, g_opt[MT == 16]);
  const uint8_t* W = cp.wk;
  const uint8_t* WS = L.s;
  int K = L.k, n = L.n;
  void* args[] = {&W, &WS, &q, &qs, &mask, &K, &M, &n, &y, &ldy};
  launch(reinterpret_cast<const void*>(fn), dim3(L.npad / 64), dim3(256), smem, s, args);
}
}  // namespace w2k

bool w2k_make(const GemmLin& L, int rows) {
  using namespace w2k;
  if (L.fmt != kGemmMxfp8A8 || L.split != 2 || L.glu || L.groups != 1 || L.k % 1024 || L.npad % 64 || !L.w ||
      rows < 1 || rows > kW2kMaxRows)
    return false;
  if (smem_bytes<16>(L.k) > kSmemBlock) return false;
  Copy c;
  c.bytes = size_t(L.npad) * L.k, c.rows = rows;
  CUDA_CHECK(cudaMalloc(&c.wk, c.bytes));
  k_unpack<<<unsigned((c.bytes + 255) / 256), 256>>>(L.w, L.k, c.bytes, c.wk);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  std::lock_guard<std::mutex> lk(g_mu);
  // the shared memory opt-ins at load, before any capture: the largest k made so far
  if (smem_bytes<8>(L.k) > g_opt[0]) {
    g_opt[0] = smem_bytes<8>(L.k);
    CUDA_CHECK(cudaFuncSetAttribute(k_w2<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_opt[0]));
  }
  if (smem_bytes<16>(L.k) > g_opt[1]) {
    g_opt[1] = smem_bytes<16>(L.k);
    CUDA_CHECK(cudaFuncSetAttribute(k_w2<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, g_opt[1]));
  }
  g_copies[L.w] = c;
  return true;
}
size_t w2k_bytes(const GemmLin& L) {
  std::lock_guard<std::mutex> lk(w2k::g_mu);
  auto it = w2k::g_copies.find(L.w);
  return it == w2k::g_copies.end() ? 0 : it->second.bytes;
}
int w2k_rows(const GemmLin& L) {
  std::lock_guard<std::mutex> lk(w2k::g_mu);
  auto it = w2k::g_copies.find(L.w);
  return it == w2k::g_copies.end() ? 0 : it->second.rows;
}
void w2k_free(const GemmLin& L) {
  std::lock_guard<std::mutex> lk(w2k::g_mu);
  auto it = w2k::g_copies.find(L.w);
  if (it == w2k::g_copies.end()) return;
  cudaFree(it->second.wk);
  w2k::g_copies.erase(it);
}
void w2k_gemm(const GemmLin& L, const bf16* x, int ldx, int M, bf16* y, int ldy, GemmWs& ws, cudaStream_t s) {
  using namespace w2k;
  if (M <= 0) return;
  Copy cp;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_copies.find(L.w);
    if (it == g_copies.end()) qlog::fail("w2k", "no per-neuron copy of this weight (w2k_make)");
    cp = it->second;
  }
  if (M > kW2kMaxRows || M > ws.max_rows || L.k > ws.max_k || ldx % 8 || ldy % 8 ||
      size_t(ws.max_rows) * (ws.max_k / 32) < size_t(kW2kMaxRows + 4) * (L.k / 32))
    qlog::fail("w2k", "call: M %d (≤ %d), k %d, GemmWs %d × %d, ldx %d, ldy %d", M, kW2kMaxRows, L.k, ws.max_rows,
               ws.max_k, ldx, ldy);
  uint8_t* q = ws.q;
  uint8_t* qs = static_cast<uint8_t*>(ws.qs);
  uint32_t* mask = reinterpret_cast<uint32_t*>(qs + size_t(kW2kMaxRows) * (L.k / 32));
  {
    int K = L.k;
    void* args[] = {&x, &ldx, &M, &K, &q, &qs, &mask};
    launch(reinterpret_cast<const void*>(k_aq), dim3(L.k / 256), dim3(256), 0, s, args);
  }
  if (M <= 8) run<8>(cp, L, q, qs, mask, M, y, ldy, s);
  else run<16>(cp, L, q, qs, mask, M, y, ldy, s);
}

// ---- (test-only) M5N_PROF_ZSTAT probe ----------------------------------------------------------------------------------
namespace w2z {
// counters [kLay blocks][kMb rows][kF]: calls, rows, elements (rows · n), bf16 zeros, e4m3 zeros, union-dead neurons by
// bf16 / by e4m3, union-dead k32 groups (e4m3), neurons (calls · n), k32 groups (calls · n / 32)
constexpr int kLay = 64, kMb = 65, kF = 10;
unsigned long long* g_h = nullptr;  // host
unsigned long long* g_d = nullptr;  // its device view
int g_on = -1;
const char* g_path = nullptr;
void write_once(const char* path) {
  const std::string tmp = std::string(path) + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "layer\tM\tcalls\trows\telems\tzero_bf\tzero_q\tdeadN_bf\tdeadN_q\tdeadG_q\tneurons\tgroups\n");
  for (int l = 0; l < kLay; l++)
    for (int m = 1; m < kMb; m++) {
      const volatile unsigned long long* r = g_h + (size_t(l) * kMb + m) * kF;
      if (r[0] == 0) continue;
      std::fprintf(f, "%d\t%d", l, m);
      for (int i = 0; i < kF; i++) std::fprintf(f, "\t%llu", (unsigned long long)r[i]);
      std::fprintf(f, "\n");
    }
  std::fclose(f);
  std::rename(tmp.c_str(), path);
}
void dump(const char* path) {
  for (;;) std::this_thread::sleep_for(std::chrono::seconds(2)), write_once(path);
}
void at_exit() {  // (registered after the CUDA runtime's: runs before its teardown) → <file>.final
  static std::string fin;
  fin = std::string(g_path) + ".final";
  write_once(fin.c_str());
}
__device__ __forceinline__ void add(unsigned long long* r, int i, unsigned long long v) {
  if (v) atomicAdd_system(r + i, v);
}
// 256 threads, warp w: k32 group 8·blockIdx.x + w, lane = its neuron; over the call's rows: the bf16 zero, the group's
// ActMxBc scale and the e4m3 byte (gemm_act.cuh — the bytes the w2 call's own quantization writes)
__global__ void __launch_bounds__(256) k_zstat(const bf16* __restrict__ h, int ldh, int M, unsigned long long* r) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = (blockIdx.x * 8 + warp) * 32 + lane;
  unsigned zb = 0, zq = 0;
  bool lb = false, lq = false;
  for (int m = 0; m < M; m++) {
    const uint16_t u = reinterpret_cast<const uint16_t*>(h)[size_t(m) * ldh + k];
    const float v = __uint_as_float(uint32_t(u) << 16);
    const float amax = gk::warp_max(fabsf(v));
    const uint32_t q = gk::mxbc_q(v, gk::mxbc_scale(amax));
    const bool b0 = (u & 0x7fffu) == 0, q0 = (q & 0x7fu) == 0;
    zb += b0, zq += q0, lb |= !b0, lq |= !q0;
  }
  __shared__ unsigned long long s[8][4];
  const unsigned lqm = __ballot_sync(0xffffffffu, lq);
  const unsigned dnb = __popc(__ballot_sync(0xffffffffu, !lb)), dnq = 32u - __popc(lqm);
  zb = __reduce_add_sync(0xffffffffu, zb), zq = __reduce_add_sync(0xffffffffu, zq);
  if (lane == 0) s[warp][0] = zb, s[warp][1] = zq, s[warp][2] = dnb, s[warp][3] = dnq;
  __syncthreads();
  if (threadIdx.x < 4) {
    unsigned long long t = 0;
    for (int w = 0; w < 8; w++) t += s[w][threadIdx.x];
    add(r, 3 + threadIdx.x, t);  // zero_bf, zero_q, deadN_bf, deadN_q
  } else if (threadIdx.x == 4) {
    unsigned long long t = 0;
    for (int w = 0; w < 8; w++) t += s[w][3] == 32;
    add(r, 7, t);  // deadG_q
  }
}
}  // namespace w2z

bool w2z_on() {
  using namespace w2z;
  if (g_on < 0) {
    const char* p = std::getenv(PLUS_ENV("PROF_ZSTAT"));
    g_on = p && *p ? 1 : 0;
    if (g_on) {
      const size_t n = size_t(kLay) * kMb * kF * 8;
      CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&g_h), n, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(g_h, 0, n);
      CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&g_d), g_h, 0));
      qlog::info("w2k", "zero probe on (shared / dense w2 inputs, decode) → %s", p);
      g_path = p;
      std::atexit(at_exit);
      std::thread(dump, p).detach();
    }
  }
  return g_on == 1;
}

// the call's counters: calls, rows, elements, neurons, groups from the host side of the launch (known at capture) — one
// tiny kernel adds them with the counts (the same launch)
namespace w2z {
__global__ void k_zhead(unsigned long long* r, int M, int n) {
  add(r, 0, 1), add(r, 1, M), add(r, 2, (unsigned long long)M * n), add(r, 8, n), add(r, 9, n / 32);
}
}  // namespace w2z

void w2z_rows(const bf16* h, int ldh, int M, int n, int layer, cudaStream_t s) {
  using namespace w2z;
  if (g_on != 1 || M <= 0 || M >= kMb || layer < 0 || layer >= kLay) return;
  if (n % 256) qlog::fail("w2k", "zero probe: n %d", n);
  unsigned long long* r = g_d + (size_t(layer) * kMb + M) * kF;
  k_zhead<<<1, 1, 0, s>>>(r, M, n);
  k_zstat<<<n / 256, 256, 0, s>>>(h, ldh, M, r);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace PLUS_NS
