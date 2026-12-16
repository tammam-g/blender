/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/integrator/state.h"

#include "kernel/light/common.h"

#include "kernel/sample/lcg.h"

#include "kernel/util/differential.h"

#if defined(__KERNEL_GPU__)
#  include "util/atomic.h"
#endif

CCL_NAMESPACE_BEGIN

/* Ray */

ccl_device_forceinline void integrator_state_write_ray(IntegratorState state,
                                                       const ccl_private Ray *ccl_restrict ray)
{
#if defined(__INTEGRATOR_GPU_PACKED_STATE__) && defined(__KERNEL_GPU__)
  packed_ray packed;
  packed.P = ray->P;
  packed.dP = ray->dP;
  packed.D = ray->D;
  packed.dD = ray->dD;
  packed.tmin = ray->tmin;
  packed.tmax = ray->tmax;
  packed.time = ray->time;
  INTEGRATOR_STATE_WRITE(state, ray, packed) = packed;
#elif defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global float4 *>(&INTEGRATOR_STATE_WRITE(state, ray, P_tmin)) =
      make_float4(ray->P.x, ray->P.y, ray->P.z, ray->tmin);
  *reinterpret_cast<ccl_global uint2 *>(&INTEGRATOR_STATE_WRITE(state, ray, D_tmax)) =
      make_uint2(packed_normal(ray->D).value, __float_as_uint(ray->tmax));
  if (kernel_data.cam.shuttertime != -1.0f) {
    INTEGRATOR_STATE_WRITE(state, ray, time) = ray->time;
  }
  *reinterpret_cast<ccl_global uint32_t *>(&INTEGRATOR_STATE_WRITE(state, ray, diff)) =
      uint32_t(float_to_bf16(ray->dP)) | (uint32_t(float_to_half(ray->dD)) << 16);
#else
  INTEGRATOR_STATE_WRITE(state, ray, P) = ray->P;
  INTEGRATOR_STATE_WRITE(state, ray, D) = ray->D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = ray->tmin;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = ray->tmax;
#ifdef __KERNEL_GPU__
  if (kernel_data.cam.shuttertime != -1.0f) {
    INTEGRATOR_STATE_WRITE(state, ray, time) = ray->time;
  }
#else
  INTEGRATOR_STATE_WRITE(state, ray, time) = ray->time;
#endif
  INTEGRATOR_STATE_WRITE(state, ray, dP) = ray->dP;
  INTEGRATOR_STATE_WRITE(state, ray, dD) = ray->dD;
#endif
}

ccl_device_forceinline void integrator_state_read_ray(ConstIntegratorState state,
                                                      ccl_private Ray *ccl_restrict ray)
{
#if defined(__INTEGRATOR_GPU_PACKED_STATE__) && defined(__KERNEL_GPU__)
  const packed_ray packed = INTEGRATOR_STATE(state, ray, packed);
  ray->P = packed.P;
  ray->dP = packed.dP;
  ray->D = packed.D;
  ray->dD = packed.dD;
  ray->tmin = packed.tmin;
  ray->tmax = packed.tmax;
  ray->time = packed.time;
#elif defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const float4 pt = *reinterpret_cast<const ccl_global float4 *>(
      &INTEGRATOR_STATE(state, ray, P_tmin));
  const uint2 dt = *reinterpret_cast<const ccl_global uint2 *>(
      &INTEGRATOR_STATE(state, ray, D_tmax));
  ray->P = make_float3(pt.x, pt.y, pt.z);
  ray->tmin = pt.w;
  packed_normal dn;
  dn.value = dt.x;
  ray->D = dn.decode();
  ray->tmax = __uint_as_float(dt.y);
  ray->time = (kernel_data.cam.shuttertime == -1.0f) ? 0.5f :
                                                       float(INTEGRATOR_STATE(state, ray, time));
  const uint32_t diff = *reinterpret_cast<const ccl_global uint32_t *>(
      &INTEGRATOR_STATE(state, ray, diff));
  ray->dP = bf16_to_float(uint16_t(diff & 0xFFFFu));
  ray->dD = half_to_float(half(diff >> 16));
#else
  ray->P = INTEGRATOR_STATE(state, ray, P);
  ray->D = INTEGRATOR_STATE(state, ray, D);
  ray->tmin = INTEGRATOR_STATE(state, ray, tmin);
  ray->tmax = INTEGRATOR_STATE(state, ray, tmax);
#ifdef __KERNEL_GPU__
  ray->time = (kernel_data.cam.shuttertime == -1.0f) ? 0.5f :
                                                       float(INTEGRATOR_STATE(state, ray, time));
#else
  ray->time = INTEGRATOR_STATE(state, ray, time);
#endif
  ray->dP = INTEGRATOR_STATE(state, ray, dP);
  ray->dD = INTEGRATOR_STATE(state, ray, dD);
#endif
}

/* Shadow Ray */

ccl_device_forceinline void integrator_state_write_shadow_ray(
    IntegratorShadowState state,
    const ccl_private Ray *ccl_restrict ray,
    const bool write_differentials = true)
{
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global float4 *>(&INTEGRATOR_STATE_WRITE(state, shadow_ray, P_tmin)) =
      make_float4(ray->P.x, ray->P.y, ray->P.z, ray->tmin);
  *reinterpret_cast<ccl_global uint2 *>(&INTEGRATOR_STATE_WRITE(state, shadow_ray, D_tmax)) =
      make_uint2(packed_normal(ray->D).value, __float_as_uint(ray->tmax));
  if (kernel_data.cam.shuttertime != -1.0f) {
    INTEGRATOR_STATE_WRITE(state, shadow_ray, time) = ray->time;
  }
  if (write_differentials) {
    *reinterpret_cast<ccl_global uint32_t *>(&INTEGRATOR_STATE_WRITE(state, shadow_ray, diff)) =
        uint32_t(float_to_bf16(ray->dP)) | (uint32_t(float_to_half(ray->dD)) << 16);
  }
#else
  INTEGRATOR_STATE_WRITE(state, shadow_ray, P) = ray->P;
  INTEGRATOR_STATE_WRITE(state, shadow_ray, D) = ray->D;
  INTEGRATOR_STATE_WRITE(state, shadow_ray, tmin) = ray->tmin;
  INTEGRATOR_STATE_WRITE(state, shadow_ray, tmax) = ray->tmax;
#  ifdef __KERNEL_GPU__
  if (kernel_data.cam.shuttertime != -1.0f) {
    INTEGRATOR_STATE_WRITE(state, shadow_ray, time) = ray->time;
  }
#  else
  INTEGRATOR_STATE_WRITE(state, shadow_ray, time) = ray->time;
#  endif
  if (write_differentials) {
    INTEGRATOR_STATE_WRITE(state, shadow_ray, dP) = ray->dP;
    INTEGRATOR_STATE_WRITE(state, shadow_ray, dD) = ray->dD;
  }
#endif
}

ccl_device_forceinline void integrator_state_read_shadow_ray(ConstIntegratorShadowState state,
                                                             ccl_private Ray *ccl_restrict ray)
{
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const float4 pt = *reinterpret_cast<const ccl_global float4 *>(
      &INTEGRATOR_STATE(state, shadow_ray, P_tmin));
  const uint2 dt = *reinterpret_cast<const ccl_global uint2 *>(
      &INTEGRATOR_STATE(state, shadow_ray, D_tmax));
  ray->P = make_float3(pt.x, pt.y, pt.z);
  ray->tmin = pt.w;
  packed_normal dn;
  dn.value = dt.x;
  ray->D = dn.decode();
  ray->tmax = __uint_as_float(dt.y);
  ray->time = (kernel_data.cam.shuttertime == -1.0f) ?
                  0.5f :
                  float(INTEGRATOR_STATE(state, shadow_ray, time));
  const uint32_t diff = *reinterpret_cast<const ccl_global uint32_t *>(
      &INTEGRATOR_STATE(state, shadow_ray, diff));
  ray->dP = bf16_to_float(uint16_t(diff & 0xFFFFu));
  ray->dD = half_to_float(half(diff >> 16));
#else
  ray->P = INTEGRATOR_STATE(state, shadow_ray, P);
  ray->D = INTEGRATOR_STATE(state, shadow_ray, D);
  ray->tmin = INTEGRATOR_STATE(state, shadow_ray, tmin);
  ray->tmax = INTEGRATOR_STATE(state, shadow_ray, tmax);
#  ifdef __KERNEL_GPU__
  ray->time = (kernel_data.cam.shuttertime == -1.0f) ?
                  0.5f :
                  float(INTEGRATOR_STATE(state, shadow_ray, time));
#  else
  ray->time = INTEGRATOR_STATE(state, shadow_ray, time);
#  endif
  ray->dP = INTEGRATOR_STATE(state, shadow_ray, dP);
  ray->dD = INTEGRATOR_STATE(state, shadow_ray, dD);
#endif
}

ccl_device_forceinline void integrator_state_write_shadow_ray_self(
    IntegratorShadowState state, const ccl_private Ray *ccl_restrict ray)
{
  /* There is a bit of implicit knowledge about the way how the kernels are invoked and what the
   * state is actually storing. Special logic here is needed because the intersect_shadow kernel
   * might be called multiple times. This happens when the total number of intersections by the
   * ray (shadow_path.packed_num_hits) exceeds INTEGRATOR_SHADOW_ISECT_SIZE.
   *
   * Writing of the shadow_ray.self to the state happens only during the shadow ray setup, and
   * the shadow_isect array gets overwritten by the intersect_shadow kernel. It is important to
   * preserve the exact values of the light_object and light_prim for all invocations of the
   * intersect_shadow kernel. Hence they are written to dedicated fields in the state.
   *
   * The self.object and self.prim are kept at the latest handled intersection: during shadow path
   * branch-off it matches the main ray.self. For the consecutive calls of the intersect_shadow
   * kernels it comes from the furthest intersection (the last element of the shadow_isect). So we
   * use INTEGRATOR_SHADOW_ISECT_SIZE - 1 index for both writing and reading. This utilizes
   * knowledge that intersect_shadow kernel is only called for either initial intersection, or when
   * the number of ray intersections exceeds the shadow_isect size.
   *
   * This should help avoiding situations when the same intersection is recorded multiple times
   * throughout separate invocations of the intersect_shadow kernel. However, it is still not
   * fully reliable as there might be more than INTEGRATOR_SHADOW_ISECT_SIZE intersections at the
   * same ray->t. There is no reliable way to deal with such situation, and offsetting ray from
   * the shade_shadow kernel which will avoid potential false-positive detection of light being
   * fully blocked at the expense of potentially ignoring some intersections. If the offset is
   * used then preserving self.object and self.prim might not be as useful, but it definitely does
   * not harm. */

#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, po)) =
      make_int2(ray->self.prim, ray->self.object);
#else
  INTEGRATOR_STATE_ARRAY_WRITE(
      state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, object) = ray->self.object;
  INTEGRATOR_STATE_ARRAY_WRITE(
      state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, prim) = ray->self.prim;
#endif

#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global int2 *>(&INTEGRATOR_STATE_WRITE(state, shadow_ray, self_light)) =
      make_int2(ray->self.light_object, ray->self.light_prim);
#else
  INTEGRATOR_STATE_WRITE(state, shadow_ray, self_light_object) = ray->self.light_object;
  INTEGRATOR_STATE_WRITE(state, shadow_ray, self_light_prim) = ray->self.light_prim;
#endif
}

ccl_device_forceinline void integrator_state_read_shadow_ray_self(
    ConstIntegratorShadowState state, ccl_private Ray *ccl_restrict ray)
{
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const int2 self_po = *reinterpret_cast<const ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY(state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, po));
  ray->self.prim = self_po.x;
  ray->self.object = self_po.y;
#else
  ray->self.object = INTEGRATOR_STATE_ARRAY(
      state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, object);
  ray->self.prim = INTEGRATOR_STATE_ARRAY(
      state, shadow_isect, INTEGRATOR_SHADOW_ISECT_SIZE - 1, prim);
#endif
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const int2 sl = *reinterpret_cast<const ccl_global int2 *>(
      &INTEGRATOR_STATE(state, shadow_ray, self_light));
  ray->self.light_object = sl.x;
  ray->self.light_prim = sl.y;
#else
  ray->self.light_object = INTEGRATOR_STATE(state, shadow_ray, self_light_object);
  ray->self.light_prim = INTEGRATOR_STATE(state, shadow_ray, self_light_prim);
#endif
}

/* Intersection */

ccl_device_forceinline void integrator_state_write_isect(
    IntegratorState state, const ccl_private Intersection *ccl_restrict isect)
{
#if defined(__INTEGRATOR_GPU_PACKED_STATE__) && defined(__KERNEL_GPU__)
  INTEGRATOR_STATE_WRITE(state, isect, packed) = *(const ccl_private packed_isect *)isect;

#  ifndef __CUDACC_RTC__
  /* Ensure that we can correctly cast between Intersection and the generated packed_isect struct.
   */
  static_assert(offsetof(packed_isect, t) == offsetof(Intersection, t),
                "Generated packed_isect struct is misaligned with Intersection struct");
  static_assert(offsetof(packed_isect, u) == offsetof(Intersection, u),
                "Generated packed_isect struct is misaligned with Intersection struct");
  static_assert(offsetof(packed_isect, v) == offsetof(Intersection, v),
                "Generated packed_isect struct is misaligned with Intersection struct");
  static_assert(offsetof(packed_isect, object) == offsetof(Intersection, object),
                "Generated packed_isect struct is misaligned with Intersection struct");
  static_assert(offsetof(packed_isect, prim) == offsetof(Intersection, prim),
                "Generated packed_isect struct is misaligned with Intersection struct");
  static_assert(offsetof(packed_isect, type) == offsetof(Intersection, type),
                "Generated packed_isect struct is misaligned with Intersection struct");
#  endif
#elif defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global int4 *>(&INTEGRATOR_STATE_WRITE(state, isect, core)) = make_int4(
      isect->prim, isect->object, isect->type, __float_as_int(isect->t));
  *reinterpret_cast<ccl_global float2 *>(&INTEGRATOR_STATE_WRITE(state, isect, uv)) = make_float2(
      isect->u, isect->v);
#else
  INTEGRATOR_STATE_WRITE(state, isect, t) = isect->t;
  INTEGRATOR_STATE_WRITE(state, isect, u) = isect->u;
  INTEGRATOR_STATE_WRITE(state, isect, v) = isect->v;
  INTEGRATOR_STATE_WRITE(state, isect, object) = isect->object;
  INTEGRATOR_STATE_WRITE(state, isect, prim) = isect->prim;
  INTEGRATOR_STATE_WRITE(state, isect, type) = isect->type;
#endif
}

ccl_device_forceinline void integrator_state_read_isect(
    ConstIntegratorState state, ccl_private Intersection *ccl_restrict isect)
{
#if defined(__INTEGRATOR_GPU_PACKED_STATE__) && defined(__KERNEL_GPU__)
  *((ccl_private packed_isect *)isect) = INTEGRATOR_STATE(state, isect, packed);
#elif defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const int4 core = *reinterpret_cast<const ccl_global int4 *>(
      &INTEGRATOR_STATE(state, isect, core));
  const float2 uv = *reinterpret_cast<const ccl_global float2 *>(
      &INTEGRATOR_STATE(state, isect, uv));
  isect->prim = core.x;
  isect->object = core.y;
  isect->type = core.z;
  isect->t = __int_as_float(core.w);
  isect->u = uv.x;
  isect->v = uv.y;
#else
  isect->prim = INTEGRATOR_STATE(state, isect, prim);
  isect->object = INTEGRATOR_STATE(state, isect, object);
  isect->type = INTEGRATOR_STATE(state, isect, type);
  isect->u = INTEGRATOR_STATE(state, isect, u);
  isect->v = INTEGRATOR_STATE(state, isect, v);
  isect->t = INTEGRATOR_STATE(state, isect, t);
#endif
}

#ifdef __VOLUME__
ccl_device_forceinline VolumeStack integrator_state_read_volume_stack(ConstIntegratorState state,
                                                                      const int i)
{
  VolumeStack entry = {INTEGRATOR_STATE_ARRAY(state, volume_stack, i, object),
                       INTEGRATOR_STATE_ARRAY(state, volume_stack, i, shader)};
  return entry;
}

ccl_device_forceinline void integrator_state_write_volume_stack(IntegratorState state,
                                                                const int i,
                                                                VolumeStack entry)
{
  INTEGRATOR_STATE_ARRAY_WRITE(state, volume_stack, i, object) = entry.object;
  INTEGRATOR_STATE_ARRAY_WRITE(state, volume_stack, i, shader) = entry.shader;
}

ccl_device_forceinline bool integrator_state_volume_stack_is_empty(KernelGlobals kg,
                                                                   ConstIntegratorState state)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) ?
             INTEGRATOR_STATE_ARRAY(state, volume_stack, 0, shader) == SHADER_NONE :
             true;
}

ccl_device_forceinline void integrator_state_copy_volume_stack_to_shadow(
    KernelGlobals kg, IntegratorShadowState shadow_state, ConstIntegratorState state)
{
  if (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) {
    int index = 0;
    int shader;
    do {
      shader = INTEGRATOR_STATE_ARRAY(state, volume_stack, index, shader);

      INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_volume_stack, index, object) =
          INTEGRATOR_STATE_ARRAY(state, volume_stack, index, object);
      INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_volume_stack, index, shader) = shader;

      ++index;
    } while (shader != SHADER_NONE);
  }
}

ccl_device_forceinline void integrator_state_copy_volume_stack(KernelGlobals kg,
                                                               IntegratorState to_state,
                                                               ConstIntegratorState state)
{
  if (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) {
    int index = 0;
    int shader;
    do {
      shader = INTEGRATOR_STATE_ARRAY(state, volume_stack, index, shader);

      INTEGRATOR_STATE_ARRAY_WRITE(to_state, volume_stack, index, object) = INTEGRATOR_STATE_ARRAY(
          state, volume_stack, index, object);
      INTEGRATOR_STATE_ARRAY_WRITE(to_state, volume_stack, index, shader) = shader;

      ++index;
    } while (shader != SHADER_NONE);
  }
}

ccl_device_forceinline VolumeStack
integrator_state_read_shadow_volume_stack(ConstIntegratorShadowState state, const int i)
{
  VolumeStack entry = {INTEGRATOR_STATE_ARRAY(state, shadow_volume_stack, i, object),
                       INTEGRATOR_STATE_ARRAY(state, shadow_volume_stack, i, shader)};
  return entry;
}

ccl_device_forceinline bool integrator_state_shadow_volume_stack_is_empty(
    KernelGlobals kg, ConstIntegratorShadowState state)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) ?
             INTEGRATOR_STATE_ARRAY(state, shadow_volume_stack, 0, shader) == SHADER_NONE :
             true;
}

ccl_device_forceinline void integrator_state_write_shadow_volume_stack(IntegratorShadowState state,
                                                                       const int i,
                                                                       VolumeStack entry)
{
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_volume_stack, i, object) = entry.object;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_volume_stack, i, shader) = entry.shader;
}

#endif /* __VOLUME__ */

/* Shadow Intersection */

ccl_device_forceinline void integrator_state_write_shadow_isect(
    IntegratorShadowState state,
    const ccl_private Intersection *ccl_restrict isect,
    const int index)
{
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  *reinterpret_cast<ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, po)) = make_int2(isect->prim,
                                                                                 isect->object);
  *reinterpret_cast<ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, tt)) =
      make_int2(isect->type, __float_as_int(isect->t));
  *reinterpret_cast<ccl_global float2 *>(
      &INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, uv)) = make_float2(
      isect->u, isect->v);
#else
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, t) = isect->t;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, u) = isect->u;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, v) = isect->v;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, object) = isect->object;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, prim) = isect->prim;
  INTEGRATOR_STATE_ARRAY_WRITE(state, shadow_isect, index, type) = isect->type;
#endif
}

ccl_device_forceinline void integrator_state_read_shadow_isect(
    ConstIntegratorShadowState state,
    ccl_private Intersection *ccl_restrict isect,
    const int index)
{
#if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const int2 po = *reinterpret_cast<const ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, po));
  const int2 tt = *reinterpret_cast<const ccl_global int2 *>(
      &INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, tt));
  const float2 uv = *reinterpret_cast<const ccl_global float2 *>(
      &INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, uv));
  isect->prim = po.x;
  isect->object = po.y;
  isect->type = tt.x;
  isect->t = __int_as_float(tt.y);
  isect->u = uv.x;
  isect->v = uv.y;
#else
  isect->prim = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, prim);
  isect->object = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, object);
  isect->type = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, type);
  isect->u = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, u);
  isect->v = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, v);
  isect->t = INTEGRATOR_STATE_ARRAY(state, shadow_isect, index, t);
#endif
}

#ifdef __SUBSURFACE__
ccl_device_forceinline void integrator_state_write_subsurface(IntegratorState state,
                                                              const Spectrum radius,
                                                              const float3 N,
                                                              const Spectrum albedo,
                                                              const float anisotropy)
{
#  if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  vec_subsurface_packed packed;
  packed.radius = BFloat16SpectrumOnGPU(radius);
  packed.anisotropy = FloatCompressedOnGPU(anisotropy);
  packed.N = NormalCompressedOnGPU(N);
  packed.albedo = RGBESpectrumOnGPU(albedo);
  *reinterpret_cast<ccl_global uint4 *>(&INTEGRATOR_STATE_WRITE(state, subsurface, data)) =
      *reinterpret_cast<const ccl_private uint4 *>(&packed);
#  else
  INTEGRATOR_STATE_WRITE(state, subsurface, radius) = radius;
  INTEGRATOR_STATE_WRITE(state, subsurface, N) = N;
  INTEGRATOR_STATE_WRITE(state, subsurface, albedo) = albedo;
  INTEGRATOR_STATE_WRITE(state, subsurface, anisotropy) = anisotropy;
#  endif
}

ccl_device_forceinline void integrator_state_read_subsurface(
    ConstIntegratorState state,
    ccl_private Spectrum &ccl_restrict radius,
    ccl_private float3 &ccl_restrict N,
    ccl_private Spectrum &ccl_restrict albedo,
    ccl_private float &ccl_restrict anisotropy)
{
#  if defined(__INTEGRATOR_GPU_VEC_STATE__) && defined(__KERNEL_GPU__)
  const uint4 raw = *reinterpret_cast<const ccl_global uint4 *>(
      &INTEGRATOR_STATE(state, subsurface, data));
  const vec_subsurface_packed packed = *reinterpret_cast<const ccl_private vec_subsurface_packed *>(
      &raw);
  radius = make_float3(bf16_to_float(packed.radius.v.x),
                       bf16_to_float(packed.radius.v.y),
                       bf16_to_float(packed.radius.v.z));
  anisotropy = half_to_float(packed.anisotropy.v);
  N = packed.N.v.decode();
  albedo = rgbe_to_rgb(packed.albedo.v);
#  else
  radius = INTEGRATOR_STATE(state, subsurface, radius);
  N = INTEGRATOR_STATE(state, subsurface, N);
  albedo = INTEGRATOR_STATE(state, subsurface, albedo);
  anisotropy = INTEGRATOR_STATE(state, subsurface, anisotropy);
#  endif
}
#endif

#ifdef __SHADOW_LINKING__

/* Shadow linking state for shade_light_nee, reusing shadow state
 * to avoid increasing state memory usage. */

static_assert(INTEGRATOR_SHADOW_ISECT_SIZE > 1, "Light and self intersection must not overlap");

ccl_device_forceinline void integrator_state_write_shadow_light_isect(
    IntegratorShadowState state, const ccl_private Intersection *ccl_restrict isect)
{
  integrator_state_write_shadow_isect(state, isect, 0);
}

ccl_device_forceinline void integrator_state_read_shadow_light_isect(
    ConstIntegratorShadowState state, ccl_private Intersection *ccl_restrict isect)
{
  integrator_state_read_shadow_isect(state, isect, 0);
}

#endif

/* MNEE state.
 *
 * This is packed into the shadow_state to avoid increasing overall path state size. */

#ifdef __MNEE__

ccl_device_forceinline IntegratorShadowState
integrator_state_get_mnee_shadow_state(ConstIntegratorState state)
{
#  ifdef __KERNEL_GPU__
  return IntegratorShadowState(INTEGRATOR_STATE(state, path, mnee_shadow_state));
#  else
  return &(((IntegratorStateCPU *)state)->shadow);
#  endif
}

#  ifdef __KERNEL_GPU__
/* The MNEE shadow slot stores a reference to its owning main path so shadow path
 * sorting can maintain the correct index. */
ccl_device_forceinline void integrator_state_write_mnee_shadow_owner(
    IntegratorShadowState shadow_state, IntegratorState state)
{
  static_assert(INTEGRATOR_SHADOW_ISECT_SIZE >= 3);
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 2, prim) = (int)state;
}

ccl_device_forceinline IntegratorState
integrator_state_read_mnee_shadow_owner(ConstIntegratorShadowState shadow_state)
{
  static_assert(INTEGRATOR_SHADOW_ISECT_SIZE >= 3);
  return IntegratorState(INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 2, prim));
}
#  endif

ccl_device_forceinline void integrator_state_write_mnee(IntegratorState state,
                                                        IntegratorShadowState shadow_state,
                                                        const ccl_private LightSample *ls,
                                                        const ccl_private Ray *ray,
                                                        const int mnee_vertex_count,
                                                        const Spectrum mnee_throughput,
                                                        const float3 mnee_wo)
{
  static_assert(INTEGRATOR_SHADOW_ISECT_SIZE >= 3);

#  ifdef __KERNEL_GPU__
  INTEGRATOR_STATE_WRITE(state, path, mnee_shadow_state) = (int)shadow_state;
  integrator_state_write_mnee_shadow_owner(shadow_state, state);
#  endif

  /* Light sample. */
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, t) = ls->P.x;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, u) = ls->P.y;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, v) = ls->P.z;
  /* When the integrate_surface_direct_light() reads the MNEE state it should read mnee_wo as the
   * light sample direction. */
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, t) = mnee_wo.x;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, u) = mnee_wo.y;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, v) = mnee_wo.z;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, tmin) = ls->t;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, tmax) = ls->pdf;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 2, t) = ls->eval_fac;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, self_light_object) = ls->object;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, self_light_prim) = ls->prim;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, object) = ls->shader;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, prim) = ls->group + 1;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 0, type) = (int)ls->type;

  /* Ray. */
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, prim) = mnee_vertex_count;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = mnee_throughput;
  /* The ray direction becomes the original light sample's direction for the shadow ray tracing. */
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, D) = ls->D;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, P) = ray->P;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, dP) = ray->dP;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_ray, dD) = ray->dD;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, object) = ray->self.object;
  INTEGRATOR_STATE_ARRAY_WRITE(shadow_state, shadow_isect, 1, type) = ray->self.prim;

  INTEGRATOR_STATE_WRITE(state, path, mnee) |= PATH_MNEE_SAMPLED;
}

ccl_device_forceinline void integrator_state_read_mnee(ConstIntegratorState state,
                                                       ccl_private LightSample *ls,
                                                       ccl_private int *mnee_vertex_count)
{
  static_assert(INTEGRATOR_SHADOW_ISECT_SIZE >= 3);

  ConstIntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);

  ls->P = make_float3(INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, t),
                      INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, u),
                      INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, v));
  ls->D = make_float3(INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, t),
                      INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, u),
                      INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, v));
  ls->t = INTEGRATOR_STATE(shadow_state, shadow_ray, tmin);
  ls->pdf = INTEGRATOR_STATE(shadow_state, shadow_ray, tmax);
  ls->eval_fac = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 2, t);
  ls->object = INTEGRATOR_STATE(shadow_state, shadow_ray, self_light_object);
  ls->prim = INTEGRATOR_STATE(shadow_state, shadow_ray, self_light_prim);
  ls->shader = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, object);
  ls->group = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, prim) - 1;
  ls->type = (LightType)INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 0, type);
  ls->pdf_selection = 0.0f;
  ls->emitter_id = EMITTER_NONE;

  *mnee_vertex_count = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, prim);
}

ccl_device_forceinline void integrator_state_read_mnee_ray(ConstIntegratorState state,
                                                           const ccl_private LightSample *ls,
                                                           ccl_private Ray *ray)
{
  static_assert(INTEGRATOR_SHADOW_ISECT_SIZE >= 2);

  ConstIntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);

  ray->P = INTEGRATOR_STATE(shadow_state, shadow_ray, P);
  if (ls->t == FLT_MAX) {
    /* Distant light. */
    ray->D = INTEGRATOR_STATE(shadow_state, shadow_ray, D);
    ray->tmax = ls->t;
  }
  else {
    /* Other lights. */
    ray->D = ls->P - ray->P;
    ray->D = safe_normalize_len(ray->D, &ray->tmax);
  }
  ray->tmin = ((ls->shader & SHADER_CAST_SHADOW) == 0) ? ray->tmax : 0.0f;
#ifdef __KERNEL_GPU__
  ray->time = (kernel_data.cam.shuttertime == -1.0f) ? 0.5f :
                                                       float(INTEGRATOR_STATE(state, ray, time));
#else
  ray->time = INTEGRATOR_STATE(state, ray, time);
#endif
  ray->dP = INTEGRATOR_STATE(shadow_state, shadow_ray, dP);
  ray->dD = INTEGRATOR_STATE(shadow_state, shadow_ray, dD);
  ray->self.object = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, object);
  ray->self.prim = INTEGRATOR_STATE_ARRAY(shadow_state, shadow_isect, 1, type);
  ray->self.light_object = ls->object;
  ray->self.light_prim = ls->prim;
}

ccl_device_forceinline Spectrum integrator_state_read_mnee_throughput(ConstIntegratorState state)
{
  ConstIntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);
  return INTEGRATOR_STATE(shadow_state, shadow_path, throughput);
}

#endif /* __MNEE__ */

#if defined(__KERNEL_GPU__)
template<typename T>
ccl_device_forceinline void state_copy_elem(ccl_global T *dst_arr,
                                            const int to_state,
                                            const int from_state)
{
#  ifdef __KERNEL_CUDA__
  if constexpr (sizeof(T) == 16 && alignof(T) >= 16) {
    reinterpret_cast<ccl_global uint4 *>(dst_arr)[to_state] =
        reinterpret_cast<const ccl_global uint4 *>(dst_arr)[from_state];
    return;
  }
  else if constexpr (sizeof(T) == 32 && alignof(T) >= 16) {
    ccl_global uint4 *dst4 = reinterpret_cast<ccl_global uint4 *>(dst_arr) + to_state * 2;
    const ccl_global uint4 *src4 = reinterpret_cast<const ccl_global uint4 *>(dst_arr) +
                                   from_state * 2;
    dst4[0] = src4[0];
    dst4[1] = src4[1];
    return;
  }
  else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
    reinterpret_cast<ccl_global uint2 *>(dst_arr)[to_state] =
        reinterpret_cast<const ccl_global uint2 *>(dst_arr)[from_state];
    return;
  }
#  endif
  dst_arr[to_state] = dst_arr[from_state];
}

#  define KERNEL_STRUCT_BEGIN(name)
#  define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) \
    struct StateFieldTag_##parent_struct##_packed {};
#  define KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature) \
    struct StateFieldTag_##parent_struct##_##name {};
#  define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#  define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature) \
    struct StateFieldTag_##parent_struct##_##group_name {};
#  define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature) \
    struct StateFieldTag_##parent_struct##_##name {};
#  ifdef __KERNEL_SPEC_COMPACT_STATES__
#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature) \
      struct StateFieldTag_##parent_struct##_##name {};
#    define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature) \
      struct StateFieldTag_##parent_struct##_##group_name {};
#    define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
        parent_struct, group_name, vec_type, type, name, feature) \
      struct StateFieldTag_##parent_struct##_##name {};
#  else
#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#    define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
        parent_struct, group_name, vec_type, type, name, feature)
#  endif
#  define KERNEL_STRUCT_END(name)
#  define KERNEL_STRUCT_END_ARRAY(name, cpu_array_size, gpu_array_size)
#  define KERNEL_STRUCT_VOLUME_STACK_SIZE 1
#  include "kernel/integrator/state_template.h"
#  include "kernel/integrator/shadow_state_template.h"
#  undef KERNEL_STRUCT_BEGIN
#  undef KERNEL_STRUCT_BEGIN_PACKED
#  undef KERNEL_STRUCT_MEMBER
#  undef KERNEL_STRUCT_MEMBER_PACKED
#  undef KERNEL_STRUCT_VEC_GROUP
#  undef KERNEL_STRUCT_VEC_MEMBER
#  undef KERNEL_STRUCT_ARRAY_MEMBER
#  undef KERNEL_STRUCT_VEC_ARRAY_GROUP
#  undef KERNEL_STRUCT_VEC_ARRAY_MEMBER
#  undef KERNEL_STRUCT_END
#  undef KERNEL_STRUCT_END_ARRAY
#  undef KERNEL_STRUCT_VOLUME_STACK_SIZE

#  ifdef __KERNEL_SPEC_COMPACT_STATES__

/* Compact bitmask for specialized compaction (avoids local-memory spills and folds all
 * scene-wide predicates at NVRTC compile time while keeping per-path queued_kernel liveness
 * in a single 32-bit register). */
enum CompactStateMaskBit : uint32_t {
  COMPACT_MASK_VOLUME = (1u << 0),
  COMPACT_MASK_MNEE = (1u << 1),
  COMPACT_MASK_RAY_DIFF = (1u << 2),
  COMPACT_MASK_RAY_TIME = (1u << 3),
  COMPACT_MASK_TRANSPARENT_BOUNCE = (1u << 4),
  COMPACT_MASK_DIFFUSE_BOUNCE = (1u << 5),
  COMPACT_MASK_GLOSSY_BOUNCE = (1u << 6),
  COMPACT_MASK_TRANSMISSION_BOUNCE = (1u << 7),
  COMPACT_MASK_MIN_RAY_PDF = (1u << 8),
  COMPACT_MASK_MIS_RAY_PDF = (1u << 9),
  COMPACT_MASK_MIS_ORIGIN_N = (1u << 10),
  COMPACT_MASK_SHADER_SORT_KEY = (1u << 11),
  COMPACT_MASK_RAY_TMIN = (1u << 12),
  COMPACT_MASK_RAY_TMAX = (1u << 13),
  COMPACT_MASK_ISECT_TUV = (1u << 14),
  COMPACT_MASK_ISECT_OBJ = (1u << 15),
  COMPACT_MASK_ISECT_TYPE = (1u << 16),
  COMPACT_MASK_ISECT_PRIM = (1u << 17),
  COMPACT_MASK_COPY_QUEUED_KERNEL = (1u << 18),
  /* Shadow state fields. */
  COMPACT_MASK_SHADOW_TRANSPARENT_BOUNCE = (1u << 19),
  COMPACT_MASK_SHADOW_PER_TYPE_BOUNCE = (1u << 20),
  COMPACT_MASK_SHADOW_LIGHTGROUP = (1u << 21),
  COMPACT_MASK_SHADOW_PACKED_NUM_HITS = (1u << 22),
  COMPACT_MASK_SHADOW_RAY_DIFF = (1u << 23),
  COMPACT_MASK_SHADOW_RAY_TIME = (1u << 24),
  COMPACT_MASK_SHADOW_COPY_QUEUED_KERNEL = (1u << 25),
  COMPACT_MASK_CONT_PROB = (1u << 26),
};

template<typename Tag>
ccl_device_forceinline bool state_field_spec_active(Tag /*tag*/, const uint32_t /*mask*/)
{
  return true;
}

#    define DEFINE_STATE_FIELD_BIT(tag_name, bit) \
      ccl_device_forceinline bool state_field_spec_active(StateFieldTag_##tag_name, \
                                                          const uint32_t mask) \
      { \
        return (mask & (bit)) != 0u; \
      }

DEFINE_STATE_FIELD_BIT(path_volume_bounce, COMPACT_MASK_VOLUME)
DEFINE_STATE_FIELD_BIT(path_volume_bounds_bounce, COMPACT_MASK_VOLUME)
DEFINE_STATE_FIELD_BIT(path_optical_depth, COMPACT_MASK_VOLUME)
DEFINE_STATE_FIELD_BIT(path_mnee, COMPACT_MASK_MNEE)
DEFINE_STATE_FIELD_BIT(path_queued_kernel, COMPACT_MASK_COPY_QUEUED_KERNEL)
DEFINE_STATE_FIELD_BIT(path_transparent_bounce, COMPACT_MASK_TRANSPARENT_BOUNCE)
DEFINE_STATE_FIELD_BIT(path_diffuse_bounce, COMPACT_MASK_DIFFUSE_BOUNCE)
DEFINE_STATE_FIELD_BIT(path_glossy_bounce, COMPACT_MASK_GLOSSY_BOUNCE)
DEFINE_STATE_FIELD_BIT(path_transmission_bounce, COMPACT_MASK_TRANSMISSION_BOUNCE)
DEFINE_STATE_FIELD_BIT(path_min_ray_pdf, COMPACT_MASK_MIN_RAY_PDF)
DEFINE_STATE_FIELD_BIT(path_mis_ray_pdf, COMPACT_MASK_MIS_RAY_PDF)
DEFINE_STATE_FIELD_BIT(path_mis_origin_n, COMPACT_MASK_MIS_ORIGIN_N)
DEFINE_STATE_FIELD_BIT(path_continuation_probability, COMPACT_MASK_CONT_PROB)
DEFINE_STATE_FIELD_BIT(path_shader_sort_key, COMPACT_MASK_SHADER_SORT_KEY)
DEFINE_STATE_FIELD_BIT(ray_tmin, COMPACT_MASK_RAY_TMIN)
DEFINE_STATE_FIELD_BIT(ray_tmax, COMPACT_MASK_RAY_TMAX)
DEFINE_STATE_FIELD_BIT(ray_dP, COMPACT_MASK_RAY_DIFF)
DEFINE_STATE_FIELD_BIT(ray_dD, COMPACT_MASK_RAY_DIFF)
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
DEFINE_STATE_FIELD_BIT(ray_diff, COMPACT_MASK_RAY_DIFF)
#    endif
DEFINE_STATE_FIELD_BIT(ray_time, COMPACT_MASK_RAY_TIME)
DEFINE_STATE_FIELD_BIT(isect_t, COMPACT_MASK_ISECT_TUV)
DEFINE_STATE_FIELD_BIT(isect_u, COMPACT_MASK_ISECT_TUV)
DEFINE_STATE_FIELD_BIT(isect_v, COMPACT_MASK_ISECT_TUV)
DEFINE_STATE_FIELD_BIT(isect_object, COMPACT_MASK_ISECT_OBJ)
DEFINE_STATE_FIELD_BIT(isect_type, COMPACT_MASK_ISECT_TYPE)
DEFINE_STATE_FIELD_BIT(isect_prim, COMPACT_MASK_ISECT_PRIM)
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
DEFINE_STATE_FIELD_BIT(isect_core, COMPACT_MASK_ISECT_PRIM)
DEFINE_STATE_FIELD_BIT(isect_uv, COMPACT_MASK_ISECT_TUV)
#    endif
DEFINE_STATE_FIELD_BIT(shadow_path_volume_bounds_bounce, COMPACT_MASK_VOLUME)
DEFINE_STATE_FIELD_BIT(shadow_path_queued_kernel, COMPACT_MASK_SHADOW_COPY_QUEUED_KERNEL)
DEFINE_STATE_FIELD_BIT(shadow_path_transparent_bounce, COMPACT_MASK_SHADOW_TRANSPARENT_BOUNCE)
DEFINE_STATE_FIELD_BIT(shadow_path_diffuse_bounce, COMPACT_MASK_SHADOW_PER_TYPE_BOUNCE)
DEFINE_STATE_FIELD_BIT(shadow_path_glossy_bounce, COMPACT_MASK_SHADOW_PER_TYPE_BOUNCE)
DEFINE_STATE_FIELD_BIT(shadow_path_transmission_bounce, COMPACT_MASK_SHADOW_PER_TYPE_BOUNCE)
DEFINE_STATE_FIELD_BIT(shadow_path_lightgroup, COMPACT_MASK_SHADOW_LIGHTGROUP)
DEFINE_STATE_FIELD_BIT(shadow_path_packed_num_hits, COMPACT_MASK_SHADOW_PACKED_NUM_HITS)
DEFINE_STATE_FIELD_BIT(shadow_ray_dP, COMPACT_MASK_SHADOW_RAY_DIFF)
DEFINE_STATE_FIELD_BIT(shadow_ray_dD, COMPACT_MASK_SHADOW_RAY_DIFF)
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
DEFINE_STATE_FIELD_BIT(shadow_ray_diff, COMPACT_MASK_SHADOW_RAY_DIFF)
#    endif
DEFINE_STATE_FIELD_BIT(shadow_ray_time, COMPACT_MASK_SHADOW_RAY_TIME)
#    undef DEFINE_STATE_FIELD_BIT

template<typename Tag>
ccl_device_forceinline bool state_array_field_copy_in_template(Tag /*tag*/)
{
  return true;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_t)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_u)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_v)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_prim)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_object)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_type)
{
  return false;
}
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_po)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_tt)
{
  return false;
}
ccl_device_forceinline bool state_array_field_copy_in_template(StateFieldTag_shadow_isect_uv)
{
  return false;
}
#    endif

template<bool PruneByQueuedKernel = false>
ccl_device_inline void integrator_state_copy_only(KernelGlobals kg,
                                                  ConstIntegratorState to_state,
                                                  ConstIntegratorState state)
{
  const bool has_volume = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) != 0;
  const bool has_mnee = (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) != 0;
  const bool has_denoising = (kernel_data.kernel_features & KERNEL_FEATURE_DENOISING) != 0;
  const bool has_portal = (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) != 0;

  uint32_t mask = 0u;
  if (has_volume) {
    mask |= COMPACT_MASK_VOLUME;
  }
  if (has_mnee) {
    mask |= COMPACT_MASK_MNEE;
  }

#    if defined(__KERNEL_SPEC_NEED_RAY_DIFF__) && (__KERNEL_SPEC_NEED_RAY_DIFF__ == 0)
  if ((kernel_data.kernel_features & (KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_VOLUME |
                                      KERNEL_FEATURE_MNEE | KERNEL_FEATURE_NODE_RAYTRACE)) != 0)
  {
    mask |= COMPACT_MASK_RAY_DIFF;
  }
#    else
  mask |= COMPACT_MASK_RAY_DIFF;
#    endif

  /* When shuttertime == -1.0f, ray.time is constant 0.5f across every kernel and never read from
   * global state on GPU. */
  if (kernel_data.cam.shuttertime != -1.0f) {
    mask |= COMPACT_MASK_RAY_TIME;
  }

#    if defined(__KERNEL_SPEC_HAS_TRANSPARENT_SURFACE__)
  const bool has_transparent_surface = (__KERNEL_SPEC_HAS_TRANSPARENT_SURFACE__ != 0);
#    elif defined(__KERNEL_CLOSURE_MASK__)
  const bool has_transparent_surface =
      (((__KERNEL_CLOSURE_MASK__) & (1ULL << uint64_t(CLOSURE_BSDF_TRANSPARENT_ID))) != 0ULL);
#    else
  const bool has_transparent_surface = true;
#    endif
  if (has_transparent_surface || has_portal || has_denoising || has_volume ||
      (kernel_data.integrator.num_lights != 0))
  {
    mask |= COMPACT_MASK_TRANSPARENT_BOUNCE;
  }

#    if defined(__KERNEL_SPEC_LP_DIFFUSE_BOUNCE__)
  const bool need_per_type_bounce_global = (kernel_data.integrator.ao_bounces != 0) || has_mnee ||
                                           has_volume;
  if (need_per_type_bounce_global || (__KERNEL_SPEC_LP_DIFFUSE_BOUNCE__ != 0) ||
      (kernel_data.integrator.max_diffuse_bounce < kernel_data.integrator.max_bounce))
  {
    mask |= COMPACT_MASK_DIFFUSE_BOUNCE;
  }
  if (need_per_type_bounce_global || (__KERNEL_SPEC_LP_GLOSSY_BOUNCE__ != 0) ||
      (kernel_data.integrator.max_glossy_bounce < kernel_data.integrator.max_bounce))
  {
    mask |= COMPACT_MASK_GLOSSY_BOUNCE;
  }
  if (need_per_type_bounce_global || (__KERNEL_SPEC_LP_TRANSMISSION_BOUNCE__ != 0) ||
      (kernel_data.integrator.max_transmission_bounce < kernel_data.integrator.max_bounce))
  {
    mask |= COMPACT_MASK_TRANSMISSION_BOUNCE;
  }
#    else
  mask |= COMPACT_MASK_DIFFUSE_BOUNCE | COMPACT_MASK_GLOSSY_BOUNCE |
          COMPACT_MASK_TRANSMISSION_BOUNCE;
#    endif

  if ((kernel_data.integrator.filter_glossy != FLT_MAX) ||
      (kernel_data.svm_usage.NODE_BEVEL != 0) ||
      ((kernel_data.kernel_features & KERNEL_FEATURE_NODE_RAYTRACE) != 0))
  {
    mask |= COMPACT_MASK_MIN_RAY_PDF;
  }
#    ifdef __KERNEL_SPEC_HAS_MESH_LIGHTS__
  const bool has_mesh_lights = (__KERNEL_SPEC_HAS_MESH_LIGHTS__ != 0);
#    else
  const bool has_mesh_lights = true;
#    endif
#    ifdef __KERNEL_SPEC_HAS_SUN_LIGHT_MIS__
  const bool has_sun_light_mis = (__KERNEL_SPEC_HAS_SUN_LIGHT_MIS__ != 0);
#    else
  const bool has_sun_light_mis = true;
#    endif
  if ((kernel_data.integrator.use_light_mis != 0) || (kernel_data.background.use_mis != 0) ||
      has_mesh_lights || has_sun_light_mis || has_volume)
  {
    mask |= COMPACT_MASK_MIS_RAY_PDF;
  }
#    ifdef __KERNEL_SPEC_LIGHT_TYPE_MASK__
  const bool has_point_or_spot =
      (((__KERNEL_SPEC_LIGHT_TYPE_MASK__) &
        ((1u << uint(LIGHT_POINT)) | (1u << uint(LIGHT_SPOT)))) != 0u);
#    else
  const bool has_point_or_spot = true;
#    endif
  if ((kernel_data.integrator.use_light_tree != 0) || has_point_or_spot || has_denoising ||
      has_volume || ((kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) != 0))
  {
    mask |= COMPACT_MASK_MIS_ORIGIN_N;
  }

  if constexpr (PruneByQueuedKernel) {
    const uint8_t qk = INTEGRATOR_STATE(state, path, queued_kernel);
    INTEGRATOR_STATE_WRITE(to_state, path, queued_kernel) = qk;

    const bool is_ic = (qk == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
    const bool is_ss = (qk == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE) ||
                       (qk == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE);
    const bool is_bg = (qk == DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND) &&
                       !kernel_data.integrator.has_shadow_catcher;
    const bool is_sl = (qk == DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD);

#    ifdef __KERNEL_SPEC_HAS_TILED_IMAGES__
    const bool has_tiled_images = (__KERNEL_SPEC_HAS_TILED_IMAGES__ != 0);
#    else
    const bool has_tiled_images = true;
#    endif

    if (!is_ic && !is_bg) {
      mask |= COMPACT_MASK_ISECT_TUV;
    }
    if (is_ss) {
      mask |= COMPACT_MASK_SHADER_SORT_KEY;
    }
    /* shade_surface elides writing ray.tmax = FLT_MAX on bounce >= 1 when ray_tmax_may_be_finite
     * is false, and shade_light_forward / transparent surfaces preserve ray.tmax across bounces. */
    if (!is_bg) {
      mask |= COMPACT_MASK_RAY_TMAX | COMPACT_MASK_ISECT_OBJ;
    }
    if (has_denoising || (!is_ss && !is_bg && !is_sl)) {
      mask |= COMPACT_MASK_RAY_TMIN;
    }
    if (!is_bg && (!is_ic || (kernel_data.integrator.num_lights != 0))) {
      mask |= COMPACT_MASK_ISECT_TYPE;
    }
    if (!is_bg || has_tiled_images) {
      mask |= COMPACT_MASK_ISECT_PRIM;
    }
    if (!is_ic && !is_bg && !is_sl) {
      mask |= COMPACT_MASK_CONT_PROB;
    }
  }
  else {
    mask |= COMPACT_MASK_COPY_QUEUED_KERNEL | COMPACT_MASK_ISECT_TUV |
            COMPACT_MASK_SHADER_SORT_KEY | COMPACT_MASK_RAY_TMAX | COMPACT_MASK_RAY_TMIN |
            COMPACT_MASK_ISECT_OBJ | COMPACT_MASK_ISECT_TYPE | COMPACT_MASK_ISECT_PRIM |
            COMPACT_MASK_CONT_PROB;
  }

  int index;

  /* Rely on the compiler to optimize out unused assignments and `while(false)`'s. */

#    define KERNEL_STRUCT_BEGIN(name) \
      index = 0; \
      do {

#    define KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature) \
      if (KernelFeatureRequest(feature).test(kernel_data.kernel_features) && \
          state_field_spec_active(StateFieldTag_##parent_struct##_##name{}, mask)) \
      { \
        state_copy_elem(kernel_integrator_state.parent_struct.name, to_state, state); \
      }

#    ifdef __INTEGRATOR_GPU_PACKED_STATE__
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) \
        KERNEL_STRUCT_BEGIN(parent_struct) \
        KERNEL_STRUCT_MEMBER(parent_struct, packed_##parent_struct, packed, feature)
#      define KERNEL_STRUCT_MEMBER_PACKED(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    elif defined(__INTEGRATOR_GPU_VEC_STATE__)
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature)
#    else
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    endif

#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature) \
      if (KernelFeatureRequest(feature).test(kernel_data.kernel_features)) { \
        state_copy_elem(kernel_integrator_state.parent_struct[index].name, to_state, state); \
      }

#    define KERNEL_STRUCT_END(name) \
      } \
      while (false) \
        ;

#    define KERNEL_STRUCT_END_ARRAY(name, cpu_array_size, gpu_array_size) \
      ++index; \
      } \
      while (index < gpu_array_size) \
        ;

#    define KERNEL_STRUCT_VOLUME_STACK_SIZE kernel_data.volume_stack_size

#    include "kernel/integrator/state_template.h"

#    undef KERNEL_STRUCT_BEGIN
#    undef KERNEL_STRUCT_BEGIN_PACKED
#    undef KERNEL_STRUCT_MEMBER
#    undef KERNEL_STRUCT_MEMBER_PACKED
#    undef KERNEL_STRUCT_VEC_GROUP
#    undef KERNEL_STRUCT_VEC_MEMBER
#    undef KERNEL_STRUCT_ARRAY_MEMBER
#    undef KERNEL_STRUCT_VEC_ARRAY_GROUP
#    undef KERNEL_STRUCT_VEC_ARRAY_MEMBER
#    undef KERNEL_STRUCT_END
#    undef KERNEL_STRUCT_END_ARRAY
#    undef KERNEL_STRUCT_VOLUME_STACK_SIZE
}

ccl_device_inline void integrator_state_move(KernelGlobals kg,
                                             ConstIntegratorState to_state,
                                             ConstIntegratorState state)
{
  integrator_state_copy_only<true>(kg, to_state, state);

  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = 0;

#    ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(to_state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    const IntegratorShadowState slot = INTEGRATOR_STATE(to_state, path, mnee_shadow_state);
    integrator_state_write_mnee_shadow_owner(slot, to_state);
  }
#    endif
}

template<bool PruneByQueuedKernel = false>
ccl_device_inline void integrator_shadow_state_copy_only(KernelGlobals kg,
                                                         ConstIntegratorShadowState to_state,
                                                         ConstIntegratorShadowState state)
{
  const bool has_volume = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) != 0;
  const bool has_mnee = (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) != 0;
  const bool has_portal = (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) != 0;
  const bool has_transparent_shadows = (kernel_data.integrator.transparent_shadows != 0);

  uint32_t mask = 0u;
  if (has_volume) {
    mask |= COMPACT_MASK_VOLUME;
  }
  if (has_mnee) {
    mask |= COMPACT_MASK_MNEE;
  }

#    ifdef __KERNEL_SPEC_SHADOW_USES_LIGHT_PATH__
  const bool shadow_uses_light_path = (__KERNEL_SPEC_SHADOW_USES_LIGHT_PATH__ != 0);
#    else
  const bool shadow_uses_light_path = true;
#    endif
#    ifdef __KERNEL_SPEC_HAS_TRANSPARENT_SURFACE__
  const bool has_transparent_surface = (__KERNEL_SPEC_HAS_TRANSPARENT_SURFACE__ != 0);
#    elif defined(__KERNEL_CLOSURE_MASK__)
  const bool has_transparent_surface =
      (((__KERNEL_CLOSURE_MASK__) & (1ULL << uint64_t(CLOSURE_BSDF_TRANSPARENT_ID))) != 0ULL);
#    else
  const bool has_transparent_surface = true;
#    endif

  if (has_transparent_shadows || has_transparent_surface || has_volume || has_portal ||
      shadow_uses_light_path)
  {
    mask |= COMPACT_MASK_SHADOW_TRANSPARENT_BOUNCE;
  }
  if (shadow_uses_light_path || has_volume || has_mnee) {
    mask |= COMPACT_MASK_SHADOW_PER_TYPE_BOUNCE;
  }

#    ifdef __KERNEL_SPEC_HAS_LIGHTGROUPS__
  if ((__KERNEL_SPEC_HAS_LIGHTGROUPS__ != 0) || (kernel_data.film.pass_lightgroup != PASS_UNUSED))
  {
    mask |= COMPACT_MASK_SHADOW_LIGHTGROUP;
  }
#    else
  mask |= COMPACT_MASK_SHADOW_LIGHTGROUP;
#    endif

#    if defined(__KERNEL_SPEC_NEED_RAY_DIFF__) && (__KERNEL_SPEC_NEED_RAY_DIFF__ == 0)
  if ((kernel_data.kernel_features & (KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_VOLUME |
                                      KERNEL_FEATURE_MNEE | KERNEL_FEATURE_NODE_RAYTRACE)) != 0)
  {
    mask |= COMPACT_MASK_SHADOW_RAY_DIFF;
  }
#    else
  mask |= COMPACT_MASK_SHADOW_RAY_DIFF;
#    endif

  /* When shuttertime == -1.0f, shadow_ray.time is constant 0.5f and never read from global state. */
  if (kernel_data.cam.shuttertime != -1.0f) {
    mask |= COMPACT_MASK_SHADOW_RAY_TIME;
  }

  uint8_t sqk = 0;
  uint16_t packed_num_hits = 0;
  if constexpr (PruneByQueuedKernel) {
    sqk = INTEGRATOR_STATE(state, shadow_path, queued_kernel);
    INTEGRATOR_STATE_WRITE(to_state, shadow_path, queued_kernel) = sqk;
    if (sqk != DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW) {
      packed_num_hits = INTEGRATOR_STATE(state, shadow_path, packed_num_hits);
      INTEGRATOR_STATE_WRITE(to_state, shadow_path, packed_num_hits) = packed_num_hits;
    }
  }
  else {
    mask |= COMPACT_MASK_SHADOW_COPY_QUEUED_KERNEL | COMPACT_MASK_SHADOW_PACKED_NUM_HITS;
  }

  int index;

#    define KERNEL_STRUCT_BEGIN(name) \
      index = 0; \
      do {

#    define KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature) \
      if (KernelFeatureRequest(feature).test(kernel_data.kernel_features) && \
          state_field_spec_active(StateFieldTag_##parent_struct##_##name{}, mask)) \
      { \
        state_copy_elem(kernel_integrator_state.parent_struct.name, to_state, state); \
      }

#    ifdef __INTEGRATOR_GPU_PACKED_STATE__
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) \
        KERNEL_STRUCT_BEGIN(parent_struct) \
        KERNEL_STRUCT_MEMBER(parent_struct, packed_##parent_struct, packed, feature)
#      define KERNEL_STRUCT_MEMBER_PACKED(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    elif defined(__INTEGRATOR_GPU_VEC_STATE__)
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature)
#    else
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    endif

#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature) \
      if ((!PruneByQueuedKernel || \
           state_array_field_copy_in_template(StateFieldTag_##parent_struct##_##name{})) && \
          KernelFeatureRequest(feature).test(kernel_data.kernel_features)) \
      { \
        state_copy_elem(kernel_integrator_state.parent_struct[index].name, to_state, state); \
      }

#    define KERNEL_STRUCT_END(name) \
      } \
      while (false) \
        ;

#    define KERNEL_STRUCT_END_ARRAY(name, cpu_array_size, gpu_array_size) \
      ++index; \
      } \
      while (index < gpu_array_size) \
        ;

#    define KERNEL_STRUCT_VOLUME_STACK_SIZE kernel_data.volume_stack_size

#    include "kernel/integrator/shadow_state_template.h"

#    undef KERNEL_STRUCT_BEGIN
#    undef KERNEL_STRUCT_BEGIN_PACKED
#    undef KERNEL_STRUCT_MEMBER
#    undef KERNEL_STRUCT_MEMBER_PACKED
#    undef KERNEL_STRUCT_VEC_GROUP
#    undef KERNEL_STRUCT_VEC_MEMBER
#    undef KERNEL_STRUCT_ARRAY_MEMBER
#    undef KERNEL_STRUCT_VEC_ARRAY_GROUP
#    undef KERNEL_STRUCT_VEC_ARRAY_MEMBER
#    undef KERNEL_STRUCT_END
#    undef KERNEL_STRUCT_END_ARRAY
#    undef KERNEL_STRUCT_VOLUME_STACK_SIZE

  if constexpr (PruneByQueuedKernel) {
    if (sqk == DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW) {
      /* intersect_shadow only reads self.{object,prim} stored in the last shadow_isect slot. */
      constexpr int last = INTEGRATOR_SHADOW_ISECT_SIZE_GPU - 1;
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
      state_copy_elem(kernel_integrator_state.shadow_isect[last].po, to_state, state);
#    else
      kernel_integrator_state.shadow_isect[last].object[to_state] =
          kernel_integrator_state.shadow_isect[last].object[state];
      kernel_integrator_state.shadow_isect[last].prim[to_state] =
          kernel_integrator_state.shadow_isect[last].prim[state];
#    endif
    }
    else {
      int num_to_copy = INTEGRATOR_SHADOW_ISECT_SIZE_GPU;
      if (sqk == DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW) {
        if (!has_transparent_shadows && !has_volume) {
          num_to_copy = 0;
        }
        else {
          const int num_hits = int(packed_num_hits & 0xfffu);
          num_to_copy = (num_hits < INTEGRATOR_SHADOW_ISECT_SIZE_GPU) ?
                            num_hits :
                            INTEGRATOR_SHADOW_ISECT_SIZE_GPU;
        }
      }
      for (int i = 0; i < num_to_copy; ++i) {
#    ifdef __INTEGRATOR_GPU_VEC_STATE__
        state_copy_elem(kernel_integrator_state.shadow_isect[i].po, to_state, state);
        state_copy_elem(kernel_integrator_state.shadow_isect[i].tt, to_state, state);
        state_copy_elem(kernel_integrator_state.shadow_isect[i].uv, to_state, state);
#    else
        kernel_integrator_state.shadow_isect[i].t[to_state] =
            kernel_integrator_state.shadow_isect[i].t[state];
        kernel_integrator_state.shadow_isect[i].u[to_state] =
            kernel_integrator_state.shadow_isect[i].u[state];
        kernel_integrator_state.shadow_isect[i].v[to_state] =
            kernel_integrator_state.shadow_isect[i].v[state];
        kernel_integrator_state.shadow_isect[i].prim[to_state] =
            kernel_integrator_state.shadow_isect[i].prim[state];
        kernel_integrator_state.shadow_isect[i].object[to_state] =
            kernel_integrator_state.shadow_isect[i].object[state];
        kernel_integrator_state.shadow_isect[i].type[to_state] =
            kernel_integrator_state.shadow_isect[i].type[state];
#    endif
      }
    }
  }
}

ccl_device_inline void integrator_shadow_state_move(KernelGlobals kg,
                                                    ConstIntegratorState to_state,
                                                    ConstIntegratorState state)
{
  integrator_shadow_state_copy_only<true>(kg, to_state, state);

  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = 0;

#    ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      INTEGRATOR_STATE(to_state, shadow_path, queued_kernel) ==
          DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING)
  {
    const IntegratorState main_state = integrator_state_read_mnee_shadow_owner(to_state);
    INTEGRATOR_STATE_WRITE(main_state, path, mnee_shadow_state) = (int)to_state;
  }
#    endif
}

#  else /* !__KERNEL_SPEC_COMPACT_STATES__ */

template<typename Tag>
ccl_device_forceinline bool state_field_uniform_active(Tag /*tag*/,
                                                       const bool /*has_volume*/,
                                                       const bool /*has_mnee*/)
{
  return true;
}

ccl_device_forceinline bool state_field_uniform_active(StateFieldTag_path_volume_bounce /*tag*/,
                                                       const bool has_volume,
                                                       const bool /*has_mnee*/)
{
  return has_volume;
}
ccl_device_forceinline bool state_field_uniform_active(
    StateFieldTag_path_volume_bounds_bounce /*tag*/,
    const bool has_volume,
    const bool /*has_mnee*/)
{
  return has_volume;
}
ccl_device_forceinline bool state_field_uniform_active(StateFieldTag_path_optical_depth /*tag*/,
                                                       const bool has_volume,
                                                       const bool /*has_mnee*/)
{
  return has_volume;
}
ccl_device_forceinline bool state_field_uniform_active(StateFieldTag_path_mnee /*tag*/,
                                                       const bool /*has_volume*/,
                                                       const bool has_mnee)
{
  return has_mnee;
}
ccl_device_forceinline bool state_field_uniform_active(
    StateFieldTag_shadow_path_volume_bounds_bounce /*tag*/,
    const bool has_volume,
    const bool /*has_mnee*/)
{
  return has_volume;
}

ccl_device_inline void integrator_state_copy_only(KernelGlobals kg,
                                                  ConstIntegratorState to_state,
                                                  ConstIntegratorState state)
{
  const bool has_volume = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) != 0;
  const bool has_mnee = (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) != 0;
  int index;

  /* Rely on the compiler to optimize out unused assignments and `while(false)`'s. */

#    define KERNEL_STRUCT_BEGIN(name) \
      index = 0; \
      do {

#    define KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature) \
      if (state_field_uniform_active( \
              StateFieldTag_##parent_struct##_##name{}, has_volume, has_mnee) && \
          kernel_integrator_state.parent_struct.name != nullptr) \
      { \
        state_copy_elem(kernel_integrator_state.parent_struct.name, to_state, state); \
      }

#    ifdef __INTEGRATOR_GPU_PACKED_STATE__
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) \
        KERNEL_STRUCT_BEGIN(parent_struct) \
        KERNEL_STRUCT_MEMBER(parent_struct, packed_##parent_struct, packed, feature)
#      define KERNEL_STRUCT_MEMBER_PACKED(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    elif defined(__INTEGRATOR_GPU_VEC_STATE__)
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature)
#    else
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    endif

#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature) \
      if (kernel_integrator_state.parent_struct[index].name != nullptr) { \
        state_copy_elem(kernel_integrator_state.parent_struct[index].name, to_state, state); \
      }

#    define KERNEL_STRUCT_END(name) \
      } \
      while (false) \
        ;

#    define KERNEL_STRUCT_END_ARRAY(name, cpu_array_size, gpu_array_size) \
      ++index; \
      } \
      while (index < gpu_array_size) \
        ;

#    define KERNEL_STRUCT_VOLUME_STACK_SIZE kernel_data.volume_stack_size

#    include "kernel/integrator/state_template.h"

#    undef KERNEL_STRUCT_BEGIN
#    undef KERNEL_STRUCT_BEGIN_PACKED
#    undef KERNEL_STRUCT_MEMBER
#    undef KERNEL_STRUCT_MEMBER_PACKED
#    undef KERNEL_STRUCT_VEC_GROUP
#    undef KERNEL_STRUCT_VEC_MEMBER
#    undef KERNEL_STRUCT_ARRAY_MEMBER
#    undef KERNEL_STRUCT_VEC_ARRAY_GROUP
#    undef KERNEL_STRUCT_VEC_ARRAY_MEMBER
#    undef KERNEL_STRUCT_END
#    undef KERNEL_STRUCT_END_ARRAY
#    undef KERNEL_STRUCT_VOLUME_STACK_SIZE
}

ccl_device_inline void integrator_state_move(KernelGlobals kg,
                                             ConstIntegratorState to_state,
                                             ConstIntegratorState state)
{
  integrator_state_copy_only(kg, to_state, state);

  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = 0;

#    ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(to_state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    const IntegratorShadowState slot = INTEGRATOR_STATE(to_state, path, mnee_shadow_state);
    integrator_state_write_mnee_shadow_owner(slot, to_state);
  }
#    endif
}

ccl_device_inline void integrator_shadow_state_copy_only(KernelGlobals kg,
                                                         ConstIntegratorShadowState to_state,
                                                         ConstIntegratorShadowState state)
{
  const bool has_volume = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) != 0;
  const bool has_mnee = (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) != 0;
  int index;

  /* Rely on the compiler to optimize out unused assignments and `while(false)`'s. */

#    define KERNEL_STRUCT_BEGIN(name) \
      index = 0; \
      do {

#    define KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature) \
      if (state_field_uniform_active( \
              StateFieldTag_##parent_struct##_##name{}, has_volume, has_mnee) && \
          kernel_integrator_state.parent_struct.name != nullptr) \
      { \
        state_copy_elem(kernel_integrator_state.parent_struct.name, to_state, state); \
      }

#    ifdef __INTEGRATOR_GPU_PACKED_STATE__
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) \
        KERNEL_STRUCT_BEGIN(parent_struct) \
        KERNEL_STRUCT_MEMBER(parent_struct, packed_##parent_struct, packed, feature)
#      define KERNEL_STRUCT_MEMBER_PACKED(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    elif defined(__INTEGRATOR_GPU_VEC_STATE__)
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, vec_type, group_name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature)
#    else
#      define KERNEL_STRUCT_MEMBER_PACKED KERNEL_STRUCT_MEMBER
#      define KERNEL_STRUCT_BEGIN_PACKED(parent_struct, feature) KERNEL_STRUCT_BEGIN(parent_struct)
#      define KERNEL_STRUCT_VEC_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_MEMBER(parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_MEMBER(parent_struct, type, name, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_GROUP(parent_struct, group_name, vec_type, feature)
#      define KERNEL_STRUCT_VEC_ARRAY_MEMBER( \
          parent_struct, group_name, vec_type, type, name, feature) \
        KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature)
#    endif

#    define KERNEL_STRUCT_ARRAY_MEMBER(parent_struct, type, name, feature) \
      if (kernel_integrator_state.parent_struct[index].name != nullptr) { \
        state_copy_elem(kernel_integrator_state.parent_struct[index].name, to_state, state); \
      }

#    define KERNEL_STRUCT_END(name) \
      } \
      while (false) \
        ;

#    define KERNEL_STRUCT_END_ARRAY(name, cpu_array_size, gpu_array_size) \
      ++index; \
      } \
      while (index < gpu_array_size) \
        ;

#    define KERNEL_STRUCT_VOLUME_STACK_SIZE kernel_data.volume_stack_size

#    include "kernel/integrator/shadow_state_template.h"

#    undef KERNEL_STRUCT_BEGIN
#    undef KERNEL_STRUCT_BEGIN_PACKED
#    undef KERNEL_STRUCT_MEMBER
#    undef KERNEL_STRUCT_MEMBER_PACKED
#    undef KERNEL_STRUCT_VEC_GROUP
#    undef KERNEL_STRUCT_VEC_MEMBER
#    undef KERNEL_STRUCT_ARRAY_MEMBER
#    undef KERNEL_STRUCT_VEC_ARRAY_GROUP
#    undef KERNEL_STRUCT_VEC_ARRAY_MEMBER
#    undef KERNEL_STRUCT_END
#    undef KERNEL_STRUCT_END_ARRAY
#    undef KERNEL_STRUCT_VOLUME_STACK_SIZE
}

ccl_device_inline void integrator_shadow_state_move(KernelGlobals kg,
                                                    ConstIntegratorState to_state,
                                                    ConstIntegratorState state)
{
  integrator_shadow_state_copy_only(kg, to_state, state);

  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = 0;

#    ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      INTEGRATOR_STATE(to_state, shadow_path, queued_kernel) ==
          DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING)
  {
    const IntegratorState main_state = integrator_state_read_mnee_shadow_owner(to_state);
    INTEGRATOR_STATE_WRITE(main_state, path, mnee_shadow_state) = (int)to_state;
  }
#    endif
}

#  endif /* __KERNEL_SPEC_COMPACT_STATES__ */
#endif

/* NOTE: Leaves kernel scheduling information untouched. Use INIT semantic for one of the paths
 * after this function. */
ccl_device_inline IntegratorState integrator_state_shadow_catcher_split(KernelGlobals kg,
                                                                        IntegratorState state)
{
#if defined(__KERNEL_GPU__)
  ConstIntegratorState to_state = atomic_fetch_and_add_uint32(
      &kernel_integrator_state.next_main_path_index[0], 1);

  integrator_state_copy_only(kg, to_state, state);
#else
  IntegratorStateCPU *ccl_restrict to_state = state + 1;

  /* Only copy the required subset for performance. */
  to_state->path = state->path;
  to_state->ray = state->ray;
  to_state->isect = state->isect;
#  ifdef __VOLUME__
  integrator_state_copy_volume_stack(kg, to_state, state);
#  endif
#endif

  return to_state;
}

ccl_device_inline int integrator_state_bounce(ConstIntegratorState state,
                                              const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, path, bounce);
}

ccl_device_inline int integrator_state_bounce(ConstIntegratorShadowState state,
                                              const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, shadow_path, bounce);
}

ccl_device_inline int integrator_state_diffuse_bounce(ConstIntegratorState state,
                                                      const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, path, diffuse_bounce);
}

ccl_device_inline int integrator_state_diffuse_bounce(ConstIntegratorShadowState state,
                                                      const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, shadow_path, diffuse_bounce);
}

ccl_device_inline int integrator_state_glossy_bounce(ConstIntegratorState state,
                                                     const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, path, glossy_bounce);
}

ccl_device_inline int integrator_state_glossy_bounce(ConstIntegratorShadowState state,
                                                     const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, shadow_path, glossy_bounce);
}

ccl_device_inline int integrator_state_transmission_bounce(ConstIntegratorState state,
                                                           const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, path, transmission_bounce);
}

ccl_device_inline int integrator_state_transmission_bounce(ConstIntegratorShadowState state,
                                                           const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, shadow_path, transmission_bounce);
}

ccl_device_inline int integrator_state_transparent_bounce(ConstIntegratorState state,
                                                          const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, path, transparent_bounce);
}

ccl_device_inline int integrator_state_transparent_bounce(ConstIntegratorShadowState state,
                                                          const uint32_t /*path_flag*/)
{
  return INTEGRATOR_STATE(state, shadow_path, transparent_bounce);
}

ccl_device_inline int integrator_state_portal_bounce(KernelGlobals kg,
                                                     ConstIntegratorState state,
                                                     const uint32_t /*path_flag*/)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) ?
             INTEGRATOR_STATE(state, path, portal_bounce) :
             0;
}

ccl_device_inline int integrator_state_portal_bounce(KernelGlobals kg,
                                                     ConstIntegratorShadowState state,
                                                     const uint32_t /*path_flag*/)
{
  return (kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL) ?
             INTEGRATOR_STATE(state, shadow_path, portal_bounce) :
             0;
}

ccl_device_inline uint integrator_state_lcg_init(ConstIntegratorShadowState state, const uint hash)
{
  return lcg_state_init(INTEGRATOR_STATE(state, shadow_path, rng_pixel),
                        INTEGRATOR_STATE(state, shadow_path, rng_offset),
                        INTEGRATOR_STATE(state, shadow_path, sample),
                        hash);
}

ccl_device_inline uint integrator_state_lcg_init(ConstIntegratorState state, const uint hash)
{
  return lcg_state_init(INTEGRATOR_STATE(state, path, rng_pixel),
                        INTEGRATOR_STATE(state, path, rng_offset),
                        INTEGRATOR_STATE(state, path, sample),
                        hash);
}

ccl_device_inline uint integrator_state_lcg_init(ConstIntegratorBakeState /*state*/,
                                                 const uint /*hash*/)
{
  return 0;
}

CCL_NAMESPACE_END
