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
  /* Always get the instance ID from the TLAS
   * There might be a motion transform node between TLAS and BLAS which does not have one. */
  return optixGetInstanceIdFromHandle(optixGetTransformListHandle(0));
#else
  return optixGetInstanceId();
#endif
}

ccl_device_forceinline int get_hit_object_id()
{
#ifdef __OBJECT_MOTION__
  return optixGetInstanceIdFromHandle(optixHitObjectGetTransformListHandle(0));
#else
  return optixHitObjectGetInstanceId();
#endif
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
  const uint hit_kind = optixHitObjectGetHitKind();

  isect->t = optixHitObjectGetRayTmax();
  isect->object = object;

  if (hit_kind == OPTIX_HIT_KIND_TRIANGLE_FRONT_FACE ||
      hit_kind == OPTIX_HIT_KIND_TRIANGLE_BACK_FACE)
  {
    const float2 barycentrics = optixHitObjectGetTriangleBarycentrics();
    isect->u = barycentrics.x;
    isect->v = barycentrics.y;
    isect->prim = prim;
    isect->type = kernel_data_fetch(objects, object).primitive_type;
  }
#ifdef __HAIR__
  else if (hit_kind != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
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

  if (optixIsTriangleHit()) {
    /* Triangle. */
    const float2 barycentrics = optixGetTriangleBarycentrics();
    isect.u = barycentrics.x;
    isect.v = barycentrics.y;
    isect.type = kernel_data_fetch(objects, isect.object).primitive_type;
  }
#ifdef __HAIR__
  else if (optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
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
  if (!optixIsTriangleHit()) {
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
  isect->type = kernel_data_fetch(objects, object).primitive_type;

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

  ccl_private BVHShadowAllPayload *payload = get_payload_ptr_0<BVHShadowAllPayload>();
  const uint ray_visibility = optixGetPayload_4();

  RaySelfPrimitives ray_self;
  ray_self.object = (int)optixGetPayload_2();
  ray_self.prim = (int)optixGetPayload_3();
  ray_self.light_object = (int)optixGetPayload_5();
  ray_self.light_prim = (int)optixGetPayload_6();

  Intersection isect = get_intersection();
  const bool keep_tracing =
      (!kernel_params.tlas_requires_anyhit_visibility && (ray_visibility & ~0xFFu) == 0) ?
          bvh_shadow_all_anyhit_filter<ISECT_TEST_SHADOW_LINKING | ISECT_TEST_SELF_SHADOW>(
              kg, payload->state, *payload, ray_self, ray_visibility, isect) :
          bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>(
              kg, payload->state, *payload, ray_self, ray_visibility, isect);
  if (!keep_tracing) {
    optixTerminateRay();
    return;
  }

  /* The idea here is to accept the hit, so that traversal won't consider any more hits beyond the
   * distance of the current hit anymore.
   *
   * We could accept the hit which is furthest away from the ones that are already recorded (for
   * this `>` needs to be replaced with `>=`). However, doing so has a performance impact in the
   * pabellon benchmark scene. The hypothesis here is that allowing to traverse one extra hit after
   * the array is filled allows to hit an opaque surface and do early exit from the shadow shading.
   *
   * Similar to this logic (allowing an extra hit) was in the original OptiX integration, so we
   * just keep following it to avoid performance regression. There is no the correct solution here,
   * as it depends on the scene. For example, if there are many transparent surfaces with no opaque
   * hit then it is faster to start accepting hits as soon as possible. However, if there are many
   * transparent surfaces, followed up with an opaque surface, it is faster to not accept any hit
   * and allow the opaque optimization to lead to an early output from the intersect-shade loop. */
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
  if (!optixIsTriangleHit()) {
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
      if (!optixIsTriangleHit() && optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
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
      if (!optixIsTriangleHit() && optixGetHitKind() != CUSTOM_PRIMITIVE_HIT_KIND_POINT) {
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
                p6);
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
