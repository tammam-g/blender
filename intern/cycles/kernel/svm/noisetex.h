/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/svm/fractal_noise.h"
#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

#ifndef __KERNEL_SPEC_NOISE_DIM_MASK__
#  define __KERNEL_SPEC_NOISE_DIM_MASK__ 0x1Eu
#endif
#ifndef __KERNEL_SPEC_NOISE_TYPE_MASK__
#  define __KERNEL_SPEC_NOISE_TYPE_MASK__ 0x1Fu
#endif
#ifndef __KERNEL_SPEC_NOISE_NORM_MASK__
#  define __KERNEL_SPEC_NOISE_NORM_MASK__ 0x3u
#endif

CCL_NAMESPACE_BEGIN

/* The following offset functions generate random offsets to be added to texture
 * coordinates to act as a seed since the noise functions don't have seed values.
 * A seed value is needed for generating distortion textures and color outputs.
 * The offset's components are in the range [100, 200], not too high to cause
 * bad precision and not too small to be noticeable. We use float seed because
 * OSL only support float hashes.
 */

ccl_device_inline float random_float_offset(const float seed)
{
  return 100.0f + hash_float_to_float(seed) * 100.0f;
}

ccl_device_inline float2 random_float2_offset(const float seed)
{
  return make_float2(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f);
}

ccl_device_inline float3 random_float3_offset(const float seed)
{
  return make_float3(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f);
}

ccl_device_inline float4 random_float4_offset(const float seed)
{
  return make_float4(100.0f + hash_float2_to_float(make_float2(seed, 0.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 1.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 2.0f)) * 100.0f,
                     100.0f + hash_float2_to_float(make_float2(seed, 3.0f)) * 100.0f);
}

template<int noise_type, bool normalize, typename T>
ccl_device_forceinline float noise_select_spec(const T p,
                                                 const float detail,
                                                 const float roughness,
                                                 const float lacunarity,
                                                 const float offset,
                                                 const float gain)
{
  if constexpr (noise_type == NODE_NOISE_MULTIFRACTAL) {
    return noise_multi_fractal(p, detail, roughness, lacunarity);
  }
  else if constexpr (noise_type == NODE_NOISE_FBM) {
    return noise_fbm(p, detail, roughness, lacunarity, normalize);
  }
  else if constexpr (noise_type == NODE_NOISE_HYBRID_MULTIFRACTAL) {
    return noise_hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
  }
  else if constexpr (noise_type == NODE_NOISE_RIDGED_MULTIFRACTAL) {
    return noise_ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
  }
  else if constexpr (noise_type == NODE_NOISE_HETERO_TERRAIN) {
    return noise_hetero_terrain(p, detail, roughness, lacunarity, offset);
  }
  else {
    kernel_assert(0);
    return 0.0f;
  }
}

template<typename T>
ccl_device float noise_select(T p,
                              const float detail,
                              const float roughness,
                              const float lacunarity,
                              const float offset,
                              const float gain,
                              const int type,
                              bool normalize)
{
  const bool norm_val = ((__KERNEL_SPEC_NOISE_NORM_MASK__ & 3u) == 1u) ? false :
                        ((__KERNEL_SPEC_NOISE_NORM_MASK__ & 3u) == 2u) ? true :
                                                                         normalize;
  switch ((NodeNoiseType)type) {
    case NODE_NOISE_MULTIFRACTAL: {
      if constexpr ((__KERNEL_SPEC_NOISE_TYPE_MASK__ & (1u << NODE_NOISE_MULTIFRACTAL)) != 0u) {
        return noise_multi_fractal(p, detail, roughness, lacunarity);
      }
      return 0.0f;
    }
    case NODE_NOISE_FBM: {
      if constexpr ((__KERNEL_SPEC_NOISE_TYPE_MASK__ & (1u << NODE_NOISE_FBM)) != 0u) {
        return noise_fbm(p, detail, roughness, lacunarity, norm_val);
      }
      return 0.0f;
    }
    case NODE_NOISE_HYBRID_MULTIFRACTAL: {
      if constexpr ((__KERNEL_SPEC_NOISE_TYPE_MASK__ & (1u << NODE_NOISE_HYBRID_MULTIFRACTAL)) !=
                    0u)
      {
        return noise_hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
      }
      return 0.0f;
    }
    case NODE_NOISE_RIDGED_MULTIFRACTAL: {
      if constexpr ((__KERNEL_SPEC_NOISE_TYPE_MASK__ & (1u << NODE_NOISE_RIDGED_MULTIFRACTAL)) !=
                    0u)
      {
        return noise_ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
      }
      return 0.0f;
    }
    case NODE_NOISE_HETERO_TERRAIN: {
      if constexpr ((__KERNEL_SPEC_NOISE_TYPE_MASK__ & (1u << NODE_NOISE_HETERO_TERRAIN)) != 0u) {
        return noise_hetero_terrain(p, detail, roughness, lacunarity, offset);
      }
      return 0.0f;
    }
    default: {
      kernel_assert(0);
      return 0.0;
    }
  }
}

ccl_device void noise_texture_1d(const float co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 bool normalize,
                                 bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float p = co;
  if (distortion != 0.0f) {
    p += snoise_1d(p + random_float_offset(0.0f)) * distortion;
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float_offset(1.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float_offset(2.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_2d(const float2 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float2 p = co;
  if (distortion != 0.0f) {
    p += make_float2(snoise_2d(p + random_float2_offset(0.0f)) * distortion,
                     snoise_2d(p + random_float2_offset(1.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float2_offset(2.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float2_offset(3.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_3d(const float3 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float3 p = co;
  if (distortion != 0.0f) {
    p += make_float3(snoise_3d(p + random_float3_offset(0.0f)) * distortion,
                     snoise_3d(p + random_float3_offset(1.0f)) * distortion,
                     snoise_3d(p + random_float3_offset(2.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float3_offset(3.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float3_offset(4.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device void noise_texture_4d(const float4 co,
                                 const float detail,
                                 const float roughness,
                                 const float lacunarity,
                                 const float offset,
                                 const float gain,
                                 const float distortion,
                                 const int type,
                                 const bool normalize,
                                 const bool color_is_needed,
                                 ccl_private float *value,
                                 ccl_private float3 *color)
{
  float4 p = co;
  if (distortion != 0.0f) {
    p += make_float4(snoise_4d(p + random_float4_offset(0.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(1.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(2.0f)) * distortion,
                     snoise_4d(p + random_float4_offset(3.0f)) * distortion);
  }

  *value = noise_select(p, detail, roughness, lacunarity, offset, gain, type, normalize);
  if (color_is_needed) {
    *color = make_float3(*value,
                         noise_select(p + random_float4_offset(4.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize),
                         noise_select(p + random_float4_offset(5.0f),
                                      detail,
                                      roughness,
                                      lacunarity,
                                      offset,
                                      gain,
                                      type,
                                      normalize));
  }
}

ccl_device_noinline void svm_node_tex_noise(ccl_private float *ccl_restrict stack,
                                            const ccl_global SVMNodeTexNoise &ccl_restrict node)
{
  float3 vector = stack_load_float3(stack, node.vector);
  float w = stack_load(stack, node.w);
  const float scale = stack_load(stack, node.scale);
  float detail = stack_load(stack, node.detail);
  float roughness = stack_load(stack, node.roughness);
  const float lacunarity = stack_load(stack, node.lacunarity);
  const float offset = stack_load(stack, node.offset);
  const float gain = stack_load(stack, node.gain);
  const float distortion = stack_load(stack, node.distortion);

  detail = clamp(detail, 0.0f, 15.0f);
  roughness = fmaxf(roughness, 0.0f);

  vector *= scale;
  w *= scale;

  float value = 0.0f;
  ccl_attr_maybe_unused float3 color = zero_float3();
  switch (node.dimensions) {
    case 1:
      if constexpr ((__KERNEL_SPEC_NOISE_DIM_MASK__ & (1u << 1)) != 0u) {
        noise_texture_1d(w,
                         detail,
                         roughness,
                         lacunarity,
                         offset,
                         gain,
                         distortion,
                         node.noise_type,
                         node.normalize,
                         stack_valid(node.color_offset),
                         &value,
                         &color);
      }
      break;
    case 2:
      if constexpr ((__KERNEL_SPEC_NOISE_DIM_MASK__ & (1u << 2)) != 0u) {
        noise_texture_2d(make_float2(vector.x, vector.y),
                         detail,
                         roughness,
                         lacunarity,
                         offset,
                         gain,
                         distortion,
                         node.noise_type,
                         node.normalize,
                         stack_valid(node.color_offset),
                         &value,
                         &color);
      }
      break;
    case 3:
      if constexpr ((__KERNEL_SPEC_NOISE_DIM_MASK__ & (1u << 3)) != 0u) {
        noise_texture_3d(vector,
                         detail,
                         roughness,
                         lacunarity,
                         offset,
                         gain,
                         distortion,
                         node.noise_type,
                         node.normalize,
                         stack_valid(node.color_offset),
                         &value,
                         &color);
      }
      break;
    case 4:
      if constexpr ((__KERNEL_SPEC_NOISE_DIM_MASK__ & (1u << 4)) != 0u) {
        noise_texture_4d(make_float4(vector, w),
                         detail,
                         roughness,
                         lacunarity,
                         offset,
                         gain,
                         distortion,
                         node.noise_type,
                         node.normalize,
                         stack_valid(node.color_offset),
                         &value,
                         &color);
      }
      break;
    default:
      kernel_assert(0);
  }

  if (stack_valid(node.value_offset)) {
    stack_store_float(stack, node.value_offset, value);
  }
  if (stack_valid(node.color_offset)) {
    stack_store_float3(stack, node.color_offset, color);
  }
}

#if defined(__KERNEL_CUDA__) && defined(__KERNEL_SPEC_MODULE__)
template<int noise_type, typename T>
ccl_device_forceinline float noise_select_spec_rt(const T p,
                                                  const float detail,
                                                  const float roughness,
                                                  const float lacunarity,
                                                  const float offset,
                                                  const float gain,
                                                  const bool normalize)
{
  if constexpr (noise_type == NODE_NOISE_MULTIFRACTAL) {
    return noise_multi_fractal(p, detail, roughness, lacunarity);
  }
  else if constexpr (noise_type == NODE_NOISE_FBM) {
    return noise_fbm(p, detail, roughness, lacunarity, normalize);
  }
  else if constexpr (noise_type == NODE_NOISE_HYBRID_MULTIFRACTAL) {
    return noise_hybrid_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
  }
  else if constexpr (noise_type == NODE_NOISE_RIDGED_MULTIFRACTAL) {
    return noise_ridged_multi_fractal(p, detail, roughness, lacunarity, offset, gain);
  }
  else if constexpr (noise_type == NODE_NOISE_HETERO_TERRAIN) {
    return noise_hetero_terrain(p, detail, roughness, lacunarity, offset);
  }
  else {
    kernel_assert(0);
    return 0.0f;
  }
}

template<int dimensions, int noise_type>
ccl_device_noinline_always float4 tex_noise_eval_spec(float3 vector,
                                                      float w,
                                                      float detail,
                                                      float roughness,
                                                      const float lacunarity,
                                                      const float offset,
                                                      const float gain,
                                                      const float distortion,
                                                      const bool normalize,
                                                      const bool color_needed)
{
  detail = clamp(detail, 0.0f, 15.0f);
  roughness = fmaxf(roughness, 0.0f);

  float value = 0.0f;
  float3 color = zero_float3();
  const int nchan = color_needed ? 3 : 1;
  if constexpr (dimensions == 1) {
    float p = w;
    if (UNLIKELY(distortion != 0.0f)) {
      p += snoise_1d(p + random_float_offset(0.0f)) * distortion;
    }
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
    for (int c = 0; c < nchan; c++) {
      const float pc = (c == 0) ? p : (p + random_float_offset((float)c));
      const float v = noise_select_spec_rt<noise_type>(
          pc, detail, roughness, lacunarity, offset, gain, normalize);
      if (c == 0) {
        c0 = v;
      }
      else if (c == 1) {
        c1 = v;
      }
      else {
        c2 = v;
      }
    }
    value = c0;
    color = make_float3(c0, c1, c2);
  }
  else if constexpr (dimensions == 2) {
    float2 p = make_float2(vector.x, vector.y);
    if (UNLIKELY(distortion != 0.0f)) {
      float dx = 0.0f, dy = 0.0f;
#pragma unroll 1
      for (int c = 0; c < 2; c++) {
        const float2 off = (c == 0) ? random_float2_offset(0.0f) : random_float2_offset(1.0f);
        const float v = snoise_2d(p + off) * distortion;
        if (c == 0) {
          dx = v;
        }
        else {
          dy = v;
        }
      }
      p += make_float2(dx, dy);
    }
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
    for (int c = 0; c < nchan; c++) {
      const float2 pc = (c == 0) ? p :
                        (c == 1) ? (p + random_float2_offset(2.0f)) :
                                   (p + random_float2_offset(3.0f));
      const float v = noise_select_spec_rt<noise_type>(
          pc, detail, roughness, lacunarity, offset, gain, normalize);
      if (c == 0) {
        c0 = v;
      }
      else if (c == 1) {
        c1 = v;
      }
      else {
        c2 = v;
      }
    }
    value = c0;
    color = make_float3(c0, c1, c2);
  }
  else if constexpr (dimensions == 3) {
    float3 p = vector;
    if (UNLIKELY(distortion != 0.0f)) {
      float dx = 0.0f, dy = 0.0f, dz = 0.0f;
#pragma unroll 1
      for (int c = 0; c < 3; c++) {
        const float3 off = (c == 0) ? random_float3_offset(0.0f) :
                           (c == 1) ? random_float3_offset(1.0f) :
                                      random_float3_offset(2.0f);
        const float v = snoise_3d(p + off) * distortion;
        if (c == 0) {
          dx = v;
        }
        else if (c == 1) {
          dy = v;
        }
        else {
          dz = v;
        }
      }
      p += make_float3(dx, dy, dz);
    }
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
    for (int c = 0; c < nchan; c++) {
      const float3 pc = (c == 0) ? p :
                        (c == 1) ? (p + random_float3_offset(3.0f)) :
                                   (p + random_float3_offset(4.0f));
      const float v = noise_select_spec_rt<noise_type>(
          pc, detail, roughness, lacunarity, offset, gain, normalize);
      if (c == 0) {
        c0 = v;
      }
      else if (c == 1) {
        c1 = v;
      }
      else {
        c2 = v;
      }
    }
    value = c0;
    color = make_float3(c0, c1, c2);
  }
  else if constexpr (dimensions == 4) {
    float4 p = make_float4(vector, w);
    if (UNLIKELY(distortion != 0.0f)) {
      float dx = 0.0f, dy = 0.0f, dz = 0.0f, dw = 0.0f;
#pragma unroll 1
      for (int c = 0; c < 4; c++) {
        const float v = snoise_4d(p + random_float4_offset((float)c)) * distortion;
        if (c == 0) {
          dx = v;
        }
        else if (c == 1) {
          dy = v;
        }
        else if (c == 2) {
          dz = v;
        }
        else {
          dw = v;
        }
      }
      p += make_float4(dx, dy, dz, dw);
    }
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
    for (int c = 0; c < nchan; c++) {
      const float4 pc = (c == 0) ? p : (p + random_float4_offset((float)(c + 3)));
      const float v = noise_select_spec_rt<noise_type>(
          pc, detail, roughness, lacunarity, offset, gain, normalize);
      if (c == 0) {
        c0 = v;
      }
      else if (c == 1) {
        c1 = v;
      }
      else {
        c2 = v;
      }
    }
    value = c0;
    color = make_float3(c0, c1, c2);
  }

  return make_float4(color.x, color.y, color.z, value);
}

template<int = 0>
ccl_device_noinline_always float4 tex_noise_eval_fbm_2d(const float2 p,
                                                        const float detail,
                                                        const float roughness,
                                                        const float lacunarity,
                                                        const float distortion,
                                                        const uint flags)
{
  const bool normalize = (flags & 1u) != 0u;
  const bool color_needed = (flags & 2u) != 0u;
  const float d = clamp(detail, 0.0f, 15.0f);
  const float r = fmaxf(roughness, 0.0f);
  float2 pt = p;
  if (UNLIKELY(distortion != 0.0f)) {
    float dx = 0.0f, dy = 0.0f;
#pragma unroll 1
    for (int c = 0; c < 2; c++) {
      const float2 off = (c == 0) ? random_float2_offset(0.0f) : random_float2_offset(1.0f);
      const float v = snoise_2d(pt + off) * distortion;
      if (c == 0) {
        dx = v;
      }
      else {
        dy = v;
      }
    }
    pt += make_float2(dx, dy);
  }
  const int nchan = color_needed ? 3 : 1;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
  for (int c = 0; c < nchan; c++) {
    const float2 pc = (c == 0) ? pt :
                      (c == 1) ? (pt + random_float2_offset(2.0f)) :
                                 (pt + random_float2_offset(3.0f));
    const float v = noise_fbm(pc, d, r, lacunarity, normalize);
    if (c == 0) {
      c0 = v;
    }
    else if (c == 1) {
      c1 = v;
    }
    else {
      c2 = v;
    }
  }
  return make_float4(c0, c1, c2, c0);
}

template<int = 0>
ccl_device_noinline_always float4 tex_noise_eval_fbm_3d(const float3 p,
                                                        const float detail,
                                                        const float roughness,
                                                        const float lacunarity,
                                                        const float distortion,
                                                        const uint flags)
{
  const bool normalize = (flags & 1u) != 0u;
  const bool color_needed = (flags & 2u) != 0u;
  const float d = clamp(detail, 0.0f, 15.0f);
  const float r = fmaxf(roughness, 0.0f);
  float3 pt = p;
  if (UNLIKELY(distortion != 0.0f)) {
    float dx = 0.0f, dy = 0.0f, dz = 0.0f;
#pragma unroll 1
    for (int c = 0; c < 3; c++) {
      const float3 off = (c == 0) ? random_float3_offset(0.0f) :
                         (c == 1) ? random_float3_offset(1.0f) :
                                    random_float3_offset(2.0f);
      const float v = snoise_3d(pt + off) * distortion;
      if (c == 0) {
        dx = v;
      }
      else if (c == 1) {
        dy = v;
      }
      else {
        dz = v;
      }
    }
    pt += make_float3(dx, dy, dz);
  }
  const int nchan = color_needed ? 3 : 1;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
#pragma unroll 1
  for (int c = 0; c < nchan; c++) {
    const float3 pc = (c == 0) ? pt :
                      (c == 1) ? (pt + random_float3_offset(3.0f)) :
                                 (pt + random_float3_offset(4.0f));
    const float v = noise_fbm(pc, d, r, lacunarity, normalize);
    if (c == 0) {
      c0 = v;
    }
    else if (c == 1) {
      c1 = v;
    }
    else {
      c2 = v;
    }
  }
  return make_float4(c0, c1, c2, c0);
}

template<int dimensions, int noise_type, bool normalize, bool value_needed, bool color_needed>
ccl_device_forceinline void svm_node_tex_noise_spec(
    ccl_private float *ccl_restrict stack, const ccl_global SVMNodeTexNoise &ccl_restrict node)
{
  if constexpr (!value_needed && !color_needed) {
    return;
  }

  const float3 vector = stack_load_float3(stack, node.vector);
  const float scale = stack_load(stack, node.scale);
  const float detail = stack_load(stack, node.detail);
  const float roughness = stack_load(stack, node.roughness);
  const float lacunarity = stack_load(stack, node.lacunarity);
  const float distortion = stack_load(stack, node.distortion);
  constexpr uint flags = (normalize ? 1u : 0u) | (color_needed ? 2u : 0u);

  float4 out;
  if constexpr (dimensions == 3 && noise_type == NODE_NOISE_FBM) {
    out = tex_noise_eval_fbm_3d(vector * scale, detail, roughness, lacunarity, distortion, flags);
  }
  else if constexpr (dimensions == 2 && noise_type == NODE_NOISE_FBM) {
    out = tex_noise_eval_fbm_2d(
        make_float2(vector.x * scale, vector.y * scale), detail, roughness, lacunarity, distortion, flags);
  }
  else {
    const float w = stack_load(stack, node.w);
    const float offset = stack_load(stack, node.offset);
    const float gain = stack_load(stack, node.gain);
    out = tex_noise_eval_spec<dimensions, noise_type>(vector * scale,
                                                      w * scale,
                                                      detail,
                                                      roughness,
                                                      lacunarity,
                                                      offset,
                                                      gain,
                                                      distortion,
                                                      normalize,
                                                      color_needed);
  }

  if constexpr (value_needed) {
    stack_store_float(stack, node.value_offset, out.w);
  }
  if constexpr (color_needed) {
    stack_store_float3(stack, node.color_offset, make_float3(out.x, out.y, out.z));
  }
}
#endif /* __KERNEL_CUDA__ */

CCL_NAMESPACE_END
