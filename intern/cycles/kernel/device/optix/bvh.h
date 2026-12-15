/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* OptiX implementation of ray-scene intersection.
 *
 * Note on the payload registers.
 * Intersection and filtering functions might be sharing the same registers, even if it is not
 * very obvious from the trace/traverse call. The register that has special meaning and is to
 * be kept "locked" to its meaning:
 *   uint p4 = visibility (or local_object for PG_HITL); */

#pragma once

#include "kernel/bvh/types.h"
#include "kernel/bvh/util.h"

#define OPTIX_DEFINE_ABI_VERSION_ONLY
#include <optix_function_table.h>

CCL_NAMESPACE_BEGIN

/* Utilities. */

enum CustomPrimitiveHitKind {
  CUSTOM_PRIMITIVE_HIT_KIND_CURVE,
  CUSTOM_PRIMITIVE_HIT_KIND_POINT,
};

template<typename T> ccl_device_forceinline T *get_payload_ptr_0()
{
  return pointer_unpack_from_uint<T>(optixGetPayload_0(), optixGetPayload_1());
}
template<typename T> ccl_device_forceinline T *get_payload_ptr_2()
{
  return pointer_unpack_from_uint<T>(optixGetPayload_2(), optixGetPayload_3());
}

ccl_device_forceinline int get_object_id()
{
#ifdef __OBJECT_MOTION__
  if (kernel_data.kernel_features & KERNEL_FEATURE_OBJECT_MOTION) {
    /* Always get the instance ID from the TLAS
     * There might be a motion transform node between TLAS and BLAS which does not have one. */
    return optixGetInstanceIdFromHandle(optixGetTransformListHandle(0));
  }
#endif
  return optixGetInstanceId();
}

ccl_device_forceinline int get_hit_object_id()
{
#ifdef __OBJECT_MOTION__
  if (kernel_data.kernel_features & KERNEL_FEATURE_OBJECT_MOTION) {
    return optixGetInstanceIdFromHandle(optixHitObjectGetTransformListHandle(0));
  }
#endif
  return optixHitObjectGetInstanceId();
}

ccl_device_forceinline bool fill_intersection_from_hit_object(ccl_private Intersection *isect,
                                                              const float ray_tmax)
{
  if (!optixHitObjectIsHit()) {
    /* 'kernel_path_lamp_emission' checks intersection distance, so need to set it even on a miss. */
    isect->t = ray_tmax;
    isect->type = PRIMITIVE_NONE;
    return false;
  }

  const int object = get_hit_object_id();
  const int prim = optixHitObjectGetPrimitiveIndex();

  isect->t = optixHitObjectGetRayTmax();
  isect->object = object;

  const bool has_non_triangle =
      (kernel_data.kernel_features & (KERNEL_FEATURE_HAIR | KERNEL_FEATURE_POINTCLOUD)) != 0;
  const uint hit_kind = has_non_triangle ? optixHitObjectGetHitKind() :
                                           OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE;

  if (!has_non_triangle || hit_kind == OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE ||
      hit_kind == OPTIX_HIT_KIND_TRIANGLE_BACK_FACE)
  {
    const float2 barycentrics = optixHitObjectGetTriangleBarycentrics();
    isect->u = barycentrics.x;
    isect->v = barycentrics.y;
    isect->prim = prim;
    isect->type = kernel_data.bvh.have_motion ?
                      kernel_data_fetch(objects, object).primitive_type :
                      PRIMITIVE_TRIANGLE;
  }
#ifdef __HAIR__
  else if ((kernel_data.kernel_features & KERNEL_FEATURE_HAIR) &&
           hit_kind != CUSTOM_PRIMITIVE_HIT_KIND_POINT)
  {
    const KernelCurveSegment segment = kernel_data_fetch(curve_segments, prim);
    isect->u = __uint_as_float(optixHitObjectGetAttribute_0());
    isect->v = __uint_as_float(optixHitObjectGetAttribute_1());
    isect->prim = segment.prim;
    isect->type = segment.type;
  }
#endif
  else {
    kernel_assert(hit_kind == CUSTOM_PRIMITIVE_HIT_KIND_POINT);
    isect->u = 0.0f;
    isect->v = 0.0f;
    isect->prim = prim;
    isect->type = kernel_data_fetch(objects, object).primitive_type;
  }

  return true;
}

ccl_device_forceinline Intersection get_intersection()
{
  Intersection isect;

  isect.t = optixGetRayTmax();
  isect.prim = optixGetPrimitiveIndex();
  isect.object = get_object_id();

  const bool has_non_triangle =
      (kernel_data.kernel_features & (KERNEL_FEATURE_HAIR | KERNEL_FEATURE_POINTCLOUD)) != 0;
  if (!has_non_triangle || optixIsTriangleHit()) {
    /* Triangle. */
    const float2 barycentrics = optixGetTriangleBarycentrics();
    isect.u = barycentrics.x;
    isect.v = barycentrics.y;
    isect.type = kernel_data.bvh.have_motion ?
                     kernel_data_fetch(objects, isect.object).primitive_type :
                     PRIMITIVE_TRIANGLE;
  }
#ifdef __HAIR__
  else if ((kernel_data.kernel_features & KERNEL_FEATURE_HAIR) &&
           optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT)
  {
    /* Curve. */
    isect.u = __uint_as_float(optixGetAttribute_0());
    isect.v = __uint_as_float(optixGetAttribute_1());

    const KernelCurveSegment segment = kernel_data_fetch(curve_segments, isect.prim);
    isect.type = segment.type;
    isect.prim = segment.prim;
  }
#endif
  else {
    /* Point. */
    kernel_assert(optixGetHitKind() == CUSTOM_PRIMITIVE_HIT_KIND_POINT);
    isect.u = 0.0f;
    isect.v = 0.0f;
    isect.type = kernel_data_fetch(objects, isect.object).primitive_type;
  }

  return isect;
}

/* Hit/miss functions. */

extern "C" __global__ void __miss__kernel_optix_miss()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0);
}

extern "C" __global__ void __anyhit__kernel_optix_ignore_local()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_2);
  return optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__kernel_optix_ignore_volume()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_3);
  return optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__kernel_optix_local_hit()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_2);
#if defined(__HAIR__) || defined(__POINTCLOUD__)
  if ((kernel_data.kernel_features & (KERNEL_FEATURE_HAIR | KERNEL_FEATURE_POINTCLOUD)) &&
      !optixIsTriangleHit())
  {
    /* Ignore curves and points. */
    return optixIgnoreIntersection();
  }
#endif

#ifdef __BVH_LOCAL__
  const int object = get_object_id();
  if (object != optixGetPayload_4() /* local_object */) {
    /* Only intersect with matching object. */
    return optixIgnoreIntersection();
  }

  const int prim = optixGetPrimitiveIndex();
  if (prim == (int)optixGetPayload_6() /* self.prim */) {
    return optixIgnoreIntersection();
  }

  const uint max_hits = optixGetPayload_5();
  if (max_hits == 0) {
    /* Special case for when no hit information is requested, just report that something was hit */
    optixSetPayload_5(true);
    return optixTerminateRay();
  }

  const float isect_t = optixGetRayTmax();
  uint *const lcg_state = get_payload_ptr_0<uint>();
  LocalIntersection *const local_isect = get_payload_ptr_2<LocalIntersection>();

  const int hit_index = local_intersect_get_record_index(
      local_isect, isect_t, lcg_state, max_hits);
  if (hit_index == -1) {
    return optixIgnoreIntersection();
  }

  Intersection *isect = &local_isect->hits[hit_index];
  isect->t = isect_t;
  isect->prim = prim;
  isect->object = object;
  isect->type = kernel_data.bvh.have_motion ?
                    kernel_data_fetch(objects, object).primitive_type :
                    PRIMITIVE_TRIANGLE;

  const float2 barycentrics = optixGetTriangleBarycentrics();
  isect->u = barycentrics.x;
  isect->v = barycentrics.y;

  /* Record geometric normal. */
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  const packed_uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
  const float3 tri_a = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 tri_b = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 tri_c = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);

  local_isect->Ng[hit_index] = normalize(cross(tri_b - tri_a, tri_c - tri_a));

  /* Continue tracing (without this the trace call would return after the first hit). */
  optixIgnoreIntersection();
#endif
}

extern "C" __global__ void __anyhit__kernel_optix_shadow_all_hit()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_1);
#ifdef __TRANSPARENT_SHADOWS__
  KernelGlobals kg = nullptr;
  const uint ray_visibility = optixGetPayload_4();

  RaySelfPrimitives ray_self;
  ray_self.object = (int)optixGetPayload_2();
  ray_self.prim = (int)optixGetPayload_3();
  ray_self.light_object = (int)optixGetPayload_5();
  ray_self.light_prim = (int)optixGetPayload_6();

  /* Non-hair register-only shadow payload path: JIT-folded via bound kernel_features,
   * eliminating all BVHShadowAllPayload local-memory spills and 64-bit pointer traffic. */
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_HAIR)) {
    static_assert(INTEGRATOR_SHADOW_ISECT_SIZE <= 255,
                  "record_isect_index must fit in 8 bits of p1");

    const int object = get_object_id();
    const int prim = optixGetPrimitiveIndex();
#  ifdef __VISIBILITY_FLAG__
    if (kernel_params.tlas_requires_anyhit_visibility || (ray_visibility & ~0xFFu) != 0) {
      if ((kernel_data_fetch(objects, object).visibility & ray_visibility) == 0) {
        optixIgnoreIntersection();
        return;
      }
    }
#  endif
#  ifdef __SHADOW_LINKING__
    if (intersection_skip_shadow_link(kg, ray_self, object)) {
      optixIgnoreIntersection();
      return;
    }
#  endif
    if (intersection_skip_self_shadow(ray_self, object, prim)) {
      optixIgnoreIntersection();
      return;
    }

    const bool is_tri = !(kernel_data.kernel_features & KERNEL_FEATURE_POINTCLOUD) ||
                        optixIsTriangleHit();
    int shader = 0;
    if (is_tri) {
      shader = kernel_data_fetch(tri_shader, prim);
    }
#  ifdef __POINTCLOUD__
    else {
      shader = kernel_data_fetch(points_shader, prim);
    }
#  endif
    const int shader_flags = kernel_data_fetch(shaders, (shader & SHADER_MASK)).flags;
    if ((shader_flags & SD_HAS_TRANSPARENT_SHADOW) == 0) {
      /* Opaque hit: signal bit 31 in p1 and terminate immediately (zero LMEM writes). */
      optixSetPayload_1(0x80000000u);
      optixTerminateRay();
      return;
    }

    const uint p7 = optixGetPayload_7();
    const uint max_transparent_hits = p7 & 0xFFFFu;
    const uint num_transparent_hits = (p7 >> 16) + (uint)((shader_flags & SD_HAS_ONLY_VOLUME) == 0);
    if (num_transparent_hits > max_transparent_hits) {
      optixSetPayload_1(0x80000000u);
      optixTerminateRay();
      return;
    }
    optixSetPayload_7((num_transparent_hits << 16) | max_transparent_hits);

    const IntegratorShadowState state = (IntegratorShadowState)optixGetPayload_0();
    const uint p1 = optixGetPayload_1();
    const uint num_recorded_hits = ((p1 & 0xFFFFu) + 1u) & 0xFFFFu;
    uint record_isect_index = (p1 >> 16) & 0xFFu;
    float max_record_isect_t = __uint_as_float(optixGetPayload_8());

    Intersection isect;
    isect.t = optixGetRayTmax();
    isect.prim = prim;
    isect.object = object;
    if (is_tri) {
      const float2 barycentrics = optixGetTriangleBarycentrics();
      isect.u = barycentrics.x;
      isect.v = barycentrics.y;
      isect.type = kernel_data.bvh.have_motion ?
                       kernel_data_fetch(objects, object).primitive_type :
                       PRIMITIVE_TRIANGLE;
    }
    else {
      isect.u = 0.0f;
      isect.v = 0.0f;
      isect.type = kernel_data_fetch(objects, object).primitive_type;
    }

    constexpr uint max_record_hits = INTEGRATOR_SHADOW_ISECT_SIZE;
    if (num_recorded_hits <= max_record_hits || isect.t < max_record_isect_t) {
      integrator_state_write_shadow_isect(state, &isect, record_isect_index);

      if (num_recorded_hits >= max_record_hits) {
        uint new_index = 0;
        float tmax_hits = INTEGRATOR_STATE_ARRAY(state, shadow_isect, 0, t);
        for (uint i = 1; i < max_record_hits; ++i) {
          const float isect_t = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, t);
          if (isect_t > tmax_hits) {
            new_index = i;
            tmax_hits = isect_t;
          }
        }
        max_record_isect_t = tmax_hits;
        record_isect_index = new_index;
        optixSetPayload_8(__float_as_uint(max_record_isect_t));
      }
      else {
        record_isect_index = num_recorded_hits;
      }
    }
    optixSetPayload_1((record_isect_index << 16) | num_recorded_hits);

    if (isect.t > max_record_isect_t) {
      return;
    }
    optixIgnoreIntersection();
    return;
  }

  /* Hair fallback path: uses BVHShadowAllPayload* in p0/p1 for baked curve shadow transparency. */
  ccl_private BVHShadowAllPayload *payload = get_payload_ptr_0<BVHShadowAllPayload>();
  Intersection isect = get_intersection();
#  ifdef __VISIBILITY_FLAG__
  if (kernel_params.tlas_requires_anyhit_visibility || (ray_visibility & ~0xFFu) != 0) {
    if ((kernel_data_fetch(objects, isect.object).visibility & ray_visibility) == 0) {
      optixIgnoreIntersection();
      return;
    }
  }
#  endif
  const bool keep_tracing =
      bvh_shadow_all_anyhit_filter<ISECT_TEST_SHADOW_LINKING | ISECT_TEST_SELF_SHADOW>(
          kg, payload->state, *payload, ray_self, ray_visibility, isect);
  if (!keep_tracing) {
    optixTerminateRay();
    return;
  }

  /* The idea here is to accept the hit, so that traversal won't consider any more hits beyond the
   * distance of the current hit anymore. */
  if (isect.t > payload->max_record_isect_t) {
    return;
  }

  optixIgnoreIntersection();
#endif
}

extern "C" __global__ void __anyhit__kernel_optix_volume_test()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_3);
#if defined(__HAIR__) || defined(__POINTCLOUD__)
  if ((kernel_data.kernel_features & (KERNEL_FEATURE_HAIR | KERNEL_FEATURE_POINTCLOUD)) &&
      !optixIsTriangleHit())
  {
    /* Ignore curves. */
    return optixIgnoreIntersection();
  }
#endif

  KernelGlobals kg = nullptr;

  const int object = get_object_id();
  const int prim = optixGetPrimitiveIndex();
  const uint ray_visibility = optixGetPayload_2();

  RaySelfPrimitives ray_self;
  ray_self.object = (int)optixGetPayload_0();
  ray_self.prim = (int)optixGetPayload_1();
  ray_self.light_object = OBJECT_NONE;
  ray_self.light_prim = PRIM_NONE;

  const bool ignore =
      (!kernel_params.tlas_requires_anyhit_visibility && (ray_visibility & ~0xFFu) == 0) ?
          bvh_volume_anyhit_triangle_filter<false>(kg, object, prim, ray_self, ray_visibility) :
          bvh_volume_anyhit_triangle_filter<true>(kg, object, prim, ray_self, ray_visibility);
  if (ignore) {
    return optixIgnoreIntersection();
  }
}

extern "C" __global__ void __anyhit__kernel_optix_visibility_test()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0);
  const int object = get_object_id();
  const uint visibility = optixGetPayload_4();
#ifdef __VISIBILITY_FLAG__
  if (kernel_params.tlas_requires_anyhit_visibility || (visibility & ~0xFFu) != 0) {
    if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
      return optixIgnoreIntersection();
    }
  }
#endif

  const int self_object = (int)optixGetPayload_0();

  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
    const int light_object = (int)optixGetPayload_2();
#ifdef __SHADOW_LINKING__
    if (kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) {
      RaySelfPrimitives self;
      self.light_object = light_object;
      if (intersection_skip_shadow_link(nullptr, self, object)) {
        return optixIgnoreIntersection();
      }
    }
#endif

    if (object == self_object || object == light_object) {
      int prim = optixGetPrimitiveIndex();
#ifdef __HAIR__
      if ((kernel_data.kernel_features & KERNEL_FEATURE_HAIR) && !optixIsTriangleHit() &&
          optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT)
      {
        prim = kernel_data_fetch(curve_segments, prim).prim;
      }
#endif
      const int self_prim = (int)optixGetPayload_1();
      const int light_prim = (int)optixGetPayload_3();
      if ((object == self_object && prim == self_prim) ||
          (object == light_object && prim == light_prim))
      {
        return optixIgnoreIntersection();
      }
    }
    /* Shadow ray early termination. */
    return optixTerminateRay();
  }
  else {
    if (object == self_object) {
      int prim = optixGetPrimitiveIndex();
#ifdef __HAIR__
      if ((kernel_data.kernel_features & KERNEL_FEATURE_HAIR) && !optixIsTriangleHit() &&
          optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT)
      {
        prim = kernel_data_fetch(curve_segments, prim).prim;
      }
#endif
      const int self_prim = (int)optixGetPayload_1();
      if (prim == self_prim) {
        return optixIgnoreIntersection();
      }
    }
  }
}

/* Custom primitive intersection functions. */

#ifdef __HAIR__
ccl_device_inline void optix_intersection_curve(const int prim, const int type)
{
  const int object = get_object_id();

#  ifdef __VISIBILITY_FLAG__
  const uint visibility = optixGetPayload_4();
  if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
    return;
  }
#  endif

  const float3 ray_P = optixGetObjectRayOrigin();
  const float3 ray_D = optixGetObjectRayDirection();
  const float ray_tmin = optixGetRayTmin();

#  ifdef __OBJECT_MOTION__
  const float time = optixGetRayTime();
#  else
  const float time = 0.0f;
#  endif

  Intersection isect;
  isect.t = optixGetRayTmax();

  if (curve_intersect(nullptr, &isect, ray_P, ray_D, ray_tmin, isect.t, object, prim, time, type))
  {
    optixReportIntersection(isect.t,
                            CUSTOM_PRIMITIVE_HIT_KIND_CURVE,
                            __float_as_int(isect.u),  /* Attribute_0 */
                            __float_as_int(isect.v)); /* Attribute_1 */
  }
}

extern "C" __global__ void __intersection__curve_ribbon()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0 | OPTIX_PAYLOAD_TYPE_ID_1);
  const KernelCurveSegment segment = kernel_data_fetch(curve_segments, optixGetPrimitiveIndex());
  const int prim = segment.prim;
  const int type = segment.type;
  if ((type & PRIMITIVE_CURVE) == PRIMITIVE_CURVE_RIBBON) {
    optix_intersection_curve(prim, type);
  }
}
#endif

#ifdef __POINTCLOUD__
extern "C" __global__ void __intersection__point()
{
  optixSetPayloadTypes(OPTIX_PAYLOAD_TYPE_ID_0 | OPTIX_PAYLOAD_TYPE_ID_1);
  const int prim = optixGetPrimitiveIndex();
  const int object = get_object_id();
  const int type = kernel_data_fetch(objects, object).primitive_type;

#  ifdef __VISIBILITY_FLAG__
  const uint visibility = optixGetPayload_4();
  if ((kernel_data_fetch(objects, object).visibility & visibility) == 0) {
    return;
  }
#  endif

  const float3 ray_P = optixGetObjectRayOrigin();
  const float3 ray_D = optixGetObjectRayDirection();
  const float ray_tmin = optixGetRayTmin();

#  ifdef __OBJECT_MOTION__
  const float time = optixGetRayTime();
#  else
  const float time = 0.0f;
#  endif

  Intersection isect;
  isect.t = optixGetRayTmax();

  if (point_or_gsplat_intersect(
          nullptr, &isect, ray_P, ray_D, ray_tmin, isect.t, object, prim, time, type))
  {
    optixReportIntersection(isect.t, CUSTOM_PRIMITIVE_HIT_KIND_POINT);
  }
}
#endif

/* Scene intersection. */

ccl_device_intersect bool scene_intersect(KernelGlobals kg,
                                          const ccl_private Ray *ray,
                                          const uint visibility,
                                          ccl_private Intersection *isect)
{
  /* Note: p4 is locked to visibility (used by custom primitive intersection shaders). */
  uint p0 = (uint)ray->self.object;
  uint p1 = (uint)ray->self.prim;
  uint p2 = (uint)ray->self.light_object;
  uint p3 = (uint)ray->self.light_prim;
  uint p4 = visibility;

  uint ray_mask = visibility & 0xFF;
  const bool hardware_vis_exact = !kernel_params.tlas_requires_anyhit_visibility &&
                                  (visibility & ~0xFFu) == 0;
  const bool is_opaque_shadow = (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) != 0;
  const bool no_self = (ray->self.object == OBJECT_NONE) &&
                       (!is_opaque_shadow || ray->self.light_object == OBJECT_NONE);
  const bool can_disable_anyhit =
      hardware_vis_exact && no_self &&
      (!is_opaque_shadow || !(kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING));

  uint ray_flags = can_disable_anyhit ? OPTIX_RAY_FLAG_DISABLE_ANYHIT :
                                        OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }
  else if (is_opaque_shadow) {
    ray_flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  }

  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                ray_flags,
                0, /* SBT offset for PG_HITD */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4);

  return fill_intersection_from_hit_object(isect, ray->tmax);
}

ccl_device_intersect bool scene_intersect_shadow(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility)
{
  /* Note: p4 is locked to visibility (used by custom primitive intersection shaders). */
  uint p0 = (uint)ray->self.object;
  uint p1 = (uint)ray->self.prim;
  uint p2 = (uint)ray->self.light_object;
  uint p3 = (uint)ray->self.light_prim;
  uint p4 = visibility;

  uint ray_mask = visibility & 0xFF;
  const bool hardware_vis_exact = !kernel_params.tlas_requires_anyhit_visibility &&
                                  (visibility & ~0xFFu) == 0;
  const bool is_opaque_shadow = (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) != 0;
  const bool no_self = (ray->self.object == OBJECT_NONE) &&
                       (!is_opaque_shadow || ray->self.light_object == OBJECT_NONE);
  const bool can_disable_anyhit =
      hardware_vis_exact && no_self &&
      (!is_opaque_shadow || !(kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING));

  uint ray_flags = can_disable_anyhit ? OPTIX_RAY_FLAG_DISABLE_ANYHIT :
                                        OPTIX_RAY_FLAG_ENFORCE_ANYHIT;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }
  else if (is_opaque_shadow) {
    ray_flags |= OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT;
  }

  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_0,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                ray_flags,
                0, /* SBT offset for PG_HITD */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4);

  return optixHitObjectIsHit();
}

#ifdef __BVH_LOCAL__
template<bool single_hit = false>
ccl_device_intersect bool scene_intersect_local(KernelGlobals kg,
                                                const ccl_private Ray *ray,
                                                ccl_private LocalIntersection *local_isect,
                                                const int local_object,
                                                ccl_private uint *lcg_state,
                                                const int max_hits)
{
  uint p0 = pointer_pack_to_uint_0(lcg_state);
  uint p1 = pointer_pack_to_uint_1(lcg_state);
  uint p2 = pointer_pack_to_uint_0(local_isect);
  uint p3 = pointer_pack_to_uint_1(local_isect);
  uint p4 = local_object;
  /* Is set to zero on miss or if ray is aborted, so can be used as return value. */
  uint p5 = max_hits;
  uint p6 = (uint)ray->self.prim;

  if (local_isect) {
    local_isect->num_hits = 0; /* Initialize hit count to zero. */
  }
  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_2,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                0xFF,
                /* Need to always call into __anyhit__kernel_optix_local_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                2, /* SBT offset for PG_HITL */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6);

  return p5;
}
#endif

#ifdef __TRANSPARENT_SHADOWS__
ccl_device_intersect void scene_intersect_shadow_all_optix_reg(
    IntegratorShadowState state,
    const ccl_private Ray *ccl_restrict ray,
    const uint ray_visibility,
    const uint max_transparent_hits,
    ccl_private uint *num_recorded_hits,
    ccl_private float3 *throughput)
{
  /* Pure-register transparent shadow payload for non-hair scenes (zero LMEM allocation). */
  uint p0 = (uint)state;
  uint p1 = 0u;
  uint p2 = (uint)ray->self.object;
  uint p3 = (uint)ray->self.prim;
  uint p4 = ray_visibility;
  uint p5 = (uint)ray->self.light_object;
  uint p6 = (uint)ray->self.light_prim;
  uint p7 = min(max_transparent_hits, 0xFFFFu);
  uint p8 = __float_as_uint(ray->tmax);

  uint ray_mask = ray_visibility & 0xFF;
  if (0 == ray_mask && (ray_visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_1,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                /* Need to always call into __anyhit__kernel_optix_shadow_all_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                1, /* SBT offset for PG_HITS */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7,
                p8);

  if (p1 & 0x80000000u) {
    *num_recorded_hits = 0;
    *throughput = zero_float3();
  }
  else {
    *num_recorded_hits = p1 & 0xFFFFu;
    *throughput = one_float3();
  }
}

ccl_device_intersect void scene_intersect_shadow_all_optix(
    const ccl_private Ray *ccl_restrict ray,
    const uint ray_visibility,
    ccl_private BVHShadowAllPayload &ccl_restrict payload)
{
  /* Note: p4 is locked to visibility (used by custom primitive intersection shaders). */
  uint p0 = pointer_pack_to_uint_0(&payload);
  uint p1 = pointer_pack_to_uint_1(&payload);
  uint p2 = (uint)ray->self.object;
  uint p3 = (uint)ray->self.prim;
  uint p4 = ray_visibility;
  uint p5 = (uint)ray->self.light_object;
  uint p6 = (uint)ray->self.light_prim;
  uint p7 = 0u;
  uint p8 = 0u;

  uint ray_mask = ray_visibility & 0xFF;
  if (0 == ray_mask && (ray_visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_1,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                /* Need to always call into __anyhit__kernel_optix_shadow_all_hit. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                1, /* SBT offset for PG_HITS */
                0,
                0,
                p0,
                p1,
                p2,
                p3,
                p4,
                p5,
                p6,
                p7,
                p8);
}
#endif

#ifdef __VOLUME__
ccl_device_intersect bool scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint visibility)
{
  uint p0 = (uint)ray->self.object;
  uint p1 = (uint)ray->self.prim;
  uint p2 = visibility;

  uint ray_mask = visibility & 0xFF;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  optixTraverse(OPTIX_PAYLOAD_TYPE_ID_3,
                intersection_ray_valid(ray) ? kernel_data.device_bvh : 0,
                ray->P,
                ray->D,
                ray->tmin,
                ray->tmax,
                ray->time,
                ray_mask,
                /* Need to always call into __anyhit__kernel_optix_volume_test. */
                OPTIX_RAY_FLAG_ENFORCE_ANYHIT,
                3, /* SBT offset for PG_HITV */
                0,
                0,
                p0,
                p1,
                p2);

  return fill_intersection_from_hit_object(isect, ray->tmax);
}
#endif

CCL_NAMESPACE_END
