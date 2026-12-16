/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/half.h"
#include "util/types_normal.h"
#include "util/types_rgbe.h"
#include "util/types_spectrum.h"
#include "util/types_uint2.h"

CCL_NAMESPACE_BEGIN

/* Compact storage of data types on GPU, stored in full precision on CPU.
 * Under the assumption that reducing state size is important on GPU and
 * math is relatively cheap. */

/* BFloat16 helpers (1 sign + 8 exponent + 7 mantissa bits: full FP32 dynamic range). */
ccl_device_forceinline uint16_t float_to_bf16(const float f)
{
#if defined(__KERNEL_CUDA__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint16_t val;
  asm("{  cvt.rn.bf16.f32 %0, %1;}\n" : "=h"(val) : "f"(f));
  return val;
#else
  const uint32_t u = __float_as_uint(f);
  const uint32_t rounded = ((u & 0x7FFFFFFFu) >= 0x7F7F8000u) ?
                               u :
                               (u + 0x7FFFu + ((u >> 16) & 1u));
  return uint16_t(rounded >> 16);
#endif
}

ccl_device_forceinline float bf16_to_float(const uint16_t v)
{
  return __uint_as_float(uint32_t(v) << 16);
}

struct packed_bf16_3 {
  uint16_t x, y, z;
};
static_assert(sizeof(packed_bf16_3) == 6, "packed_bf16_3 expected to be 6 bytes");

/* A float stored in bfloat16 precision on GPU (full FP32 exponent range). */
struct BFloat16OnGPU {
  using value_type = float;
  using compressed_type = uint16_t;

#ifdef __KERNEL_GPU__
  uint16_t v;
#else
  float v;
#endif

  BFloat16OnGPU() = default;

  ccl_device_inline_method BFloat16OnGPU(const float a)
  {
#ifdef __KERNEL_GPU__
    v = float_to_bf16(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator float() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return bf16_to_float(v);
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global BFloat16OnGPU &operator=(const float a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = float_to_bf16(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global BFloat16OnGPU &operator=(BFloat16OnGPU a) ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator float() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return bf16_to_float(v);
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private BFloat16OnGPU &operator=(const float a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = float_to_bf16(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private BFloat16OnGPU &operator=(BFloat16OnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* A 3-channel spectrum stored as 3x bfloat16 (6 bytes) on GPU. */
struct BFloat16SpectrumOnGPU {
  using value_type = Spectrum;
  using compressed_type = packed_bf16_3;

#ifdef __KERNEL_GPU__
  packed_bf16_3 v;
#else
  PackedSpectrum v;
#endif

  BFloat16SpectrumOnGPU() = default;

  ccl_device_inline_method BFloat16SpectrumOnGPU(const Spectrum a)
  {
#ifdef __KERNEL_GPU__
    v = {float_to_bf16(a.x), float_to_bf16(a.y), float_to_bf16(a.z)};
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator Spectrum() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return make_float3(bf16_to_float(v.x), bf16_to_float(v.y), bf16_to_float(v.z));
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global BFloat16SpectrumOnGPU &operator=(const Spectrum a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = {float_to_bf16(a.x), float_to_bf16(a.y), float_to_bf16(a.z)};
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global BFloat16SpectrumOnGPU &operator=(
      BFloat16SpectrumOnGPU a) ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator Spectrum() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return make_float3(bf16_to_float(v.x), bf16_to_float(v.y), bf16_to_float(v.z));
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private BFloat16SpectrumOnGPU &operator=(
      const Spectrum a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = {float_to_bf16(a.x), float_to_bf16(a.y), float_to_bf16(a.z)};
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private BFloat16SpectrumOnGPU &operator=(
      BFloat16SpectrumOnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* 4-byte unsigned HDR shared-exponent RGB (8-bit R/G/B mantissa + 8-bit IEEE-754 exponent,
 * round-to-nearest-even, dynamic range ~1e-36..1e+37) for single 32-bit GPU loads/stores. */
struct packed_rgb8e8 {
  uint32_t v;
};
static_assert(sizeof(packed_rgb8e8) == 4 && alignof(packed_rgb8e8) == 4,
              "packed_rgb8e8 expected to be 4 bytes, 4-byte aligned");

ccl_device_forceinline packed_rgb8e8 float3_to_packed_rgb8e8(const float3 a)
{
  const float r = fmaxf(a.x, 0.0f);
  const float g = fmaxf(a.y, 0.0f);
  const float b = fmaxf(a.z, 0.0f);
  const float mc = fmaxf(fmaxf(r, g), b);
  const uint32_t mc_u = __float_as_uint(mc);
  /* Pre-bump exponent if max channel mantissa >= 255.5 / 128 = 1.99609375 (0x7F8000). */
  const uint32_t e_raw = (mc_u + 0x00008000u) >> 23;
  if (mc < 1.5e-36f || e_raw < 8u) {
    return {0u};
  }
  const uint32_t e = (e_raw > 253u) ? 253u : e_raw;
  const float scale = __uint_as_float((261u - e) << 23);
#if defined(__KERNEL_CUDA__) && defined(__CUDA_ARCH__)
  const uint32_t qr = __float2uint_rn(fminf(r * scale, 255.0f));
  const uint32_t qg = __float2uint_rn(fminf(g * scale, 255.0f));
  const uint32_t qb = __float2uint_rn(fminf(b * scale, 255.0f));
#else
  const uint32_t qr = uint32_t(fminf(floorf(r * scale + 0.5f), 255.0f));
  const uint32_t qg = uint32_t(fminf(floorf(g * scale + 0.5f), 255.0f));
  const uint32_t qb = uint32_t(fminf(floorf(b * scale + 0.5f), 255.0f));
#endif
  return {qr | (qg << 8) | (qb << 16) | (e << 24)};
}

ccl_device_forceinline float3 packed_rgb8e8_to_float3(const packed_rgb8e8 p)
{
  const uint32_t e = p.v >> 24;
  if (e == 0u) {
    return zero_float3();
  }
  const float inv = __uint_as_float((e - 7u) << 23);
  return make_float3(float(p.v & 0xFFu) * inv,
                     float((p.v >> 8) & 0xFFu) * inv,
                     float((p.v >> 16) & 0xFFu) * inv);
}

/* A 3-channel non-negative HDR spectrum stored as 4-byte RGB8E8 on GPU. */
struct SpectrumRGB8E8OnGPU {
  using value_type = Spectrum;
  using compressed_type = packed_rgb8e8;

#ifdef __KERNEL_GPU__
  packed_rgb8e8 v;
#else
  PackedSpectrum v;
#endif

  SpectrumRGB8E8OnGPU() = default;

  ccl_device_inline_method SpectrumRGB8E8OnGPU(const Spectrum a)
  {
#ifdef __KERNEL_GPU__
    v = float3_to_packed_rgb8e8(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator Spectrum() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return packed_rgb8e8_to_float3(v);
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global SpectrumRGB8E8OnGPU &operator=(const Spectrum a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = float3_to_packed_rgb8e8(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global SpectrumRGB8E8OnGPU &operator=(
      SpectrumRGB8E8OnGPU a) ccl_global
  {
    v = a.v;
    return *this;
  }

  ccl_device_inline_method ccl_global SpectrumRGB8E8OnGPU &operator*=(const Spectrum a) ccl_global
  {
    *this = Spectrum(*this) * a;
    return *this;
  }

  ccl_device_inline_method ccl_global SpectrumRGB8E8OnGPU &operator*=(const float a) ccl_global
  {
    *this = Spectrum(*this) * a;
    return *this;
  }

  ccl_device_inline_method ccl_global SpectrumRGB8E8OnGPU &operator/=(const float a) ccl_global
  {
    *this = Spectrum(*this) / a;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator Spectrum() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return packed_rgb8e8_to_float3(v);
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private SpectrumRGB8E8OnGPU &operator=(const Spectrum a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = float3_to_packed_rgb8e8(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private SpectrumRGB8E8OnGPU &operator=(
      SpectrumRGB8E8OnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }

  ccl_device_inline_method ccl_private SpectrumRGB8E8OnGPU &operator*=(
      const Spectrum a) ccl_private
  {
    *this = Spectrum(*this) * a;
    return *this;
  }

  ccl_device_inline_method ccl_private SpectrumRGB8E8OnGPU &operator*=(const float a) ccl_private
  {
    *this = Spectrum(*this) * a;
    return *this;
  }

  ccl_device_inline_method ccl_private SpectrumRGB8E8OnGPU &operator/=(const float a) ccl_private
  {
    *this = Spectrum(*this) / a;
    return *this;
  }
#endif
};

/* A unit normal stored as 4-byte octahedral packed_normal on GPU. */
struct NormalCompressedOnGPU {
  using value_type = float3;
  using compressed_type = packed_normal;

#ifdef __KERNEL_GPU__
  packed_normal v;
#else
  packed_float3 v;
#endif

  NormalCompressedOnGPU() = default;

  ccl_device_inline_method NormalCompressedOnGPU(const float3 a)
  {
#ifdef __KERNEL_GPU__
    v = packed_normal(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator float3() const ccl_global
  {
#ifdef __KERNEL_GPU__
    const packed_normal tmp = v;
    return tmp.decode();
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global NormalCompressedOnGPU &operator=(const float3 a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = packed_normal(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global NormalCompressedOnGPU &operator=(
      NormalCompressedOnGPU a) ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator float3() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return v.decode();
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private NormalCompressedOnGPU &operator=(const float3 a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = packed_normal(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private NormalCompressedOnGPU &operator=(
      NormalCompressedOnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* A bounded spectrum stored in 4-byte RGBE on GPU. */
struct RGBESpectrumOnGPU {
  using value_type = Spectrum;
  using compressed_type = RGBE;

#ifdef __KERNEL_GPU__
  RGBE v;
#else
  PackedSpectrum v;
#endif

  RGBESpectrumOnGPU() = default;

  ccl_device_inline_method RGBESpectrumOnGPU(const Spectrum a)
  {
#ifdef __KERNEL_GPU__
    v = rgb_to_rgbe(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator Spectrum() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return rgbe_to_rgb(v);
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global RGBESpectrumOnGPU &operator=(const Spectrum a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = rgb_to_rgbe(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global RGBESpectrumOnGPU &operator=(RGBESpectrumOnGPU a) ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator Spectrum() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return rgbe_to_rgb(v);
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private RGBESpectrumOnGPU &operator=(const Spectrum a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = rgb_to_rgbe(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private RGBESpectrumOnGPU &operator=(
      RGBESpectrumOnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* A float stored in half precision. */
struct FloatCompressedOnGPU {
  using value_type = float;
  using compressed_type = half;

#ifdef __KERNEL_GPU__
  half v;
#else
  float v;
#endif

  FloatCompressedOnGPU() = default;

  ccl_device_inline_method FloatCompressedOnGPU(const float a)
  {
#ifdef __KERNEL_GPU__
    v = float_to_half(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator float() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return half_to_float(v);
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global FloatCompressedOnGPU &operator=(const float a) ccl_global
  {
#ifdef __KERNEL_GPU__
    v = float_to_half(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global FloatCompressedOnGPU &operator=(FloatCompressedOnGPU a)
      ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator float() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return half_to_float(v);
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private FloatCompressedOnGPU &operator=(const float a) ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = float_to_half(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private FloatCompressedOnGPU &operator=(FloatCompressedOnGPU a)
      ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* Spectrum stored in half precision. */
struct SpectrumCompressedOnGPU {
  using value_type = Spectrum;
  using compressed_type = packed_half3;

#ifdef __KERNEL_GPU__
  packed_half3 v;
#else
  Spectrum v;
#endif

  SpectrumCompressedOnGPU() = default;

  ccl_device_inline_method SpectrumCompressedOnGPU(const Spectrum a)
  {
#ifdef __KERNEL_GPU__
    v = float3_to_packed_half3(a);
#else
    v = a;
#endif
  }

  ccl_device_inline_method operator Spectrum() const ccl_global
  {
#ifdef __KERNEL_GPU__
    return packed_half3_to_float3(v);
#else
    return v;
#endif
  }

  ccl_device_inline_method ccl_global SpectrumCompressedOnGPU &operator=(const Spectrum a)
      ccl_global
  {
#ifdef __KERNEL_GPU__
    v = float3_to_packed_half3(a);
#else
    v = a;
#endif
    return *this;
  }

  ccl_device_inline_method ccl_global SpectrumCompressedOnGPU &operator=(SpectrumCompressedOnGPU a)
      ccl_global
  {
    v = a.v;
    return *this;
  }

#ifdef __KERNEL_METAL__
  ccl_device_inline_method operator Spectrum() const ccl_private
  {
#  ifdef __KERNEL_GPU__
    return packed_half3_to_float3(v);
#  else
    return v;
#  endif
  }

  ccl_device_inline_method ccl_private SpectrumCompressedOnGPU &operator=(const Spectrum a)
      ccl_private
  {
#  ifdef __KERNEL_GPU__
    v = float3_to_packed_half3(a);
#  else
    v = a;
#  endif
    return *this;
  }

  ccl_device_inline_method ccl_private SpectrumCompressedOnGPU &operator=(
      SpectrumCompressedOnGPU a) ccl_private
  {
    v = a.v;
    return *this;
  }
#endif
};

/* Templates for determining GPU storage type and size from the host. */
template<typename...> using gpu_void_t = void;
template<typename T, typename = void> struct gpu_state_storage {
  using gpu_type = T;
};
template<typename T> struct gpu_state_storage<T, gpu_void_t<typename T::compressed_type>> {
  using gpu_type = typename T::compressed_type;
};

CCL_NAMESPACE_END
