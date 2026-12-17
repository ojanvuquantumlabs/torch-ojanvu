#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#endif

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

template <typename Fn>
static inline void parallel_rows(int M, Fn&& fn) {
#if defined(__APPLE__)
    if (M >= 512) {
        const int block = 256;
        const int n_blocks = (M + block - 1) / block;
        dispatch_apply(n_blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            int rs = (int)b * block;
            int re = rs + block;
            if (re > M) re = M;
            fn(rs, re);
        });
        return;
    }
#else
    if (M >= 1024) {
        const int n_threads = 4;
        std::vector<std::thread> threads;
        int chunk = (M + n_threads - 1) / n_threads;
        for (int t = 0; t < n_threads; ++t) {
            int rs = t * chunk;
            int re = rs + chunk;
            if (re > M) re = M;
            if (rs < re) threads.emplace_back(fn, rs, re);
        }
        for (auto& th : threads) th.join();
        return;
    }
#endif
    fn(0, M);
}

#if defined(_WIN32)
#define OJANVU_EXPORT __declspec(dllexport)
#else
#define OJANVU_EXPORT
#endif

extern "C" {

OJANVU_EXPORT void qlinear_4bit_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const uint8_t* __restrict__ qzeros,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M, int K, int group_size
) {
    int padded_K = ((K + group_size - 1) / group_size) * group_size;
    int n_groups = padded_K / group_size;
    int packed_stride = padded_K / 2;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
#endif

    parallel_rows(M, [&](int r_start, int r_end) {
        for (int r = r_start; r < r_end; ++r) {
            float acc = bias ? bias[r] : 0.0f;
            const uint8_t* qw_row = qweight + (size_t)r * packed_stride;
            const uint16_t* sc_row = scales_f16 + (size_t)r * n_groups;
            const uint8_t* zp_row = qzeros + (size_t)r * n_groups;

            for (int g = 0; g < n_groups; ++g) {
                float sc = fp16_to_fp32(sc_row[g]);
                float zp = (float)zp_row[g];
                int k0 = g * group_size;
                int k1 = k0 + group_size;
                if (k1 > K) k1 = K;
                const uint8_t* qw_g = qw_row + (k0 / 2);
                const float* xg = x + k0;
                int len = k1 - k0;

                float g_sum = 0.0f;
                float x_sum = 0.0f;
                int p = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v_g0 = vdupq_n_f32(0.0f);
                float32x4_t v_g1 = vdupq_n_f32(0.0f);
                float32x4_t v_x0 = vdupq_n_f32(0.0f);
                float32x4_t v_x1 = vdupq_n_f32(0.0f);

                for (; p + 16 <= len / 2; p += 16) {
                    uint8x16_t bytes = vld1q_u8(qw_g + p);
                    uint8x16_t q_even = vandq_u8(bytes, mask_lo);
                    uint8x16_t q_odd = vshrq_n_u8(bytes, 4);
                    uint8x16x2_t zipped = vzipq_u8(q_even, q_odd);
                    uint8x16_t w0_15 = zipped.val[0];
                    uint8x16_t w16_31 = zipped.val[1];

                    uint16x8_t w0_7 = vmovl_u8(vget_low_u8(w0_15));
                    uint16x8_t w8_15 = vmovl_u8(vget_high_u8(w0_15));
                    uint16x8_t w16_23 = vmovl_u8(vget_low_u8(w16_31));
                    uint16x8_t w24_31 = vmovl_u8(vget_high_u8(w16_31));

                    const float* xp = xg + 2 * p;
                    float32x4_t xv0 = vld1q_f32(xp);
                    float32x4_t xv1 = vld1q_f32(xp + 4);
                    float32x4_t xv2 = vld1q_f32(xp + 8);
                    float32x4_t xv3 = vld1q_f32(xp + 12);
                    float32x4_t xv4 = vld1q_f32(xp + 16);
                    float32x4_t xv5 = vld1q_f32(xp + 20);
                    float32x4_t xv6 = vld1q_f32(xp + 24);
                    float32x4_t xv7 = vld1q_f32(xp + 28);

                    v_g0 = vfmaq_f32(v_g0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w0_7))), xv0);
                    v_g1 = vfmaq_f32(v_g1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w0_7))), xv1);
                    v_g0 = vfmaq_f32(v_g0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w8_15))), xv2);
                    v_g1 = vfmaq_f32(v_g1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w8_15))), xv3);
                    v_g0 = vfmaq_f32(v_g0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16_23))), xv4);
                    v_g1 = vfmaq_f32(v_g1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w16_23))), xv5);
                    v_g0 = vfmaq_f32(v_g0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(w24_31))), xv6);
                    v_g1 = vfmaq_f32(v_g1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(w24_31))), xv7);

                    v_x0 = vaddq_f32(v_x0, vaddq_f32(xv0, xv2));
                    v_x1 = vaddq_f32(v_x1, vaddq_f32(xv1, xv3));
                    v_x0 = vaddq_f32(v_x0, vaddq_f32(xv4, xv6));
                    v_x1 = vaddq_f32(v_x1, vaddq_f32(xv5, xv7));
                }
                g_sum = vaddvq_f32(vaddq_f32(v_g0, v_g1));
                x_sum = vaddvq_f32(vaddq_f32(v_x0, v_x1));
#endif
                for (int k = 2 * p; k < len; ++k) {
                    uint8_t byte = qw_g[k >> 1];
                    float qv = (k & 1) ? (float)(byte >> 4) : (float)(byte & 0x0F);
                    float xv = xg[k];
                    g_sum += qv * xv;
                    x_sum += xv;
                }
                acc += sc * (g_sum - zp * x_sum);
            }
            out[r] = acc;
        }
    });
}

OJANVU_EXPORT void qlinear_3bit_f32(
    const float* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales_f16,
    const uint8_t* __restrict__ qzeros,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int M, int K, int group_size
) {
    int padded_K = ((K + group_size - 1) / group_size) * group_size;
    int n_groups = padded_K / group_size;
    int packed_stride = (padded_K / 8) * 3;

    parallel_rows(M, [&](int r_start, int r_end) {
        for (int r = r_start; r < r_end; ++r) {
            float acc = bias ? bias[r] : 0.0f;
            const uint8_t* qw_row = qweight + (size_t)r * packed_stride;
            const uint16_t* sc_row = scales_f16 + (size_t)r * n_groups;
            const uint8_t* zp_row = qzeros + (size_t)r * n_groups;

            for (int g = 0; g < n_groups; ++g) {
                float sc = fp16_to_fp32(sc_row[g]);
                float zp = (float)zp_row[g];
                int k0 = g * group_size;
                int k1 = k0 + group_size;
                if (k1 > K) k1 = K;
                const uint8_t* qw_g = qw_row + (k0 / 8) * 3;
                const float* xg = x + k0;
                int len = k1 - k0;

                float g_sum = 0.0f;
                float x_sum = 0.0f;
                int k = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
                float32x4_t v_g0 = vdupq_n_f32(0.0f);
                float32x4_t v_g1 = vdupq_n_f32(0.0f);
                float32x4_t v_x0 = vdupq_n_f32(0.0f);
                float32x4_t v_x1 = vdupq_n_f32(0.0f);
                for (; k + 8 <= len; k += 8) {
                    const uint8_t* tp = qw_g + (k / 8) * 3;
                    uint32_t p24 = (uint32_t)tp[0] | ((uint32_t)tp[1] << 8) | ((uint32_t)tp[2] << 16);
                    float32x4_t qv0 = {
                        (float)(p24 & 0x07u),
                        (float)((p24 >> 3) & 0x07u),
                        (float)((p24 >> 6) & 0x07u),
                        (float)((p24 >> 9) & 0x07u),
                    };
                    float32x4_t qv1 = {
                        (float)((p24 >> 12) & 0x07u),
                        (float)((p24 >> 15) & 0x07u),
                        (float)((p24 >> 18) & 0x07u),
                        (float)((p24 >> 21) & 0x07u),
                    };
                    float32x4_t xv0 = vld1q_f32(xg + k);
                    float32x4_t xv1 = vld1q_f32(xg + k + 4);
                    v_g0 = vfmaq_f32(v_g0, qv0, xv0);
                    v_g1 = vfmaq_f32(v_g1, qv1, xv1);
                    v_x0 = vaddq_f32(v_x0, xv0);
                    v_x1 = vaddq_f32(v_x1, xv1);
                }
                g_sum = vaddvq_f32(vaddq_f32(v_g0, v_g1));
                x_sum = vaddvq_f32(vaddq_f32(v_x0, v_x1));
#else
                for (; k + 8 <= len; k += 8) {
                    const uint8_t* tp = qw_g + (k / 8) * 3;
                    uint32_t p24 = (uint32_t)tp[0] | ((uint32_t)tp[1] << 8) | ((uint32_t)tp[2] << 16);
                    for (int j = 0; j < 8; ++j) {
                        float qv = (float)((p24 >> (3 * j)) & 0x07);
                        float xv = xg[k + j];
                        g_sum += qv * xv;
                        x_sum += xv;
                    }
                }
#endif
                if (k < len) {
                    const uint8_t* tp = qw_g + (k / 8) * 3;
                    uint32_t p24 = (uint32_t)tp[0] | ((uint32_t)tp[1] << 8) | ((uint32_t)tp[2] << 16);
                    for (int j = 0; k + j < len; ++j) {
                        float qv = (float)((p24 >> (3 * j)) & 0x07);
                        float xv = xg[k + j];
                        g_sum += qv * xv;
                        x_sum += xv;
                    }
                }
                acc += sc * (g_sum - zp * x_sum);
            }
            out[r] = acc;
        }
    });
}

}
