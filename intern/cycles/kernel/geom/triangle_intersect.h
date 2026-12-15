/* SPDX-FileCopyrightText: 2014-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Triangle/Ray intersections.
 *
 * For BVH ray intersection we use a precomputed triangle storage to accelerate
 * intersection at the cost of more memory usage.
 */

#pragma once

#include "kernel/globals.h"

#include "kernel/geom/geom_intersect.h"
#include "kernel/geom/object.h"
#include "kernel/geom/triangle.h"

#include "util/math_float3.h"
#include "util/math_intersect.h"

CCL_NAMESPACE_BEGIN

ccl_device_forceinline bool triangle_intersect_packed(ccl_private Intersection *isect,
                                                      const float3 P,
                                                      const float3 dir,
                                                      const float tmin,
                                                      const float tmax,
                                                      const uint visibility,
                                                      const int object,
                                                      const int prim,
                                                      const uint prim_visibility,
                                                      const float3 tri_a,
                                                      const float3 tri_b,
                                                      const float3 tri_c)
{
  float t;
  float u;
  float v;
  if (ray_triangle_intersect(P, dir, tmin, tmax, tri_a, tri_b, tri_c, &u, &v, &t)) {
#if defined(__VISIBILITY_FLAG__) && !defined(__KERNEL_HIPRT__)
    if (prim_visibility & visibility)
#endif
    {
      isect->object = object;
      isect->prim = prim;
      isect->type = PRIMITIVE_TRIANGLE;
      isect->u = u;
      isect->v = v;
      isect->t = t;
      return true;
    }
  }
  return false;
}

ccl_device_inline bool triangle_intersect_offset(KernelGlobals kg,
                                                 ccl_private Intersection *isect,
                                                 const float3 P,
                                                 const float3 dir,
                                                 const float tmin,
                                                 const float tmax,
                                                 const uint visibility,
                                                 const int object,
                                                 const int position_offset,
                                                 const int prim,
                                                 const int prim_addr)
{
  const uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
  const float3 tri_a = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 tri_b = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 tri_c = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);

  float t;
  float u;
  float v;
  if (ray_triangle_intersect(P, dir, tmin, tmax, tri_a, tri_b, tri_c, &u, &v, &t)) {
#if defined(__VISIBILITY_FLAG__) && !defined(__KERNEL_HIPRT__)
    /* Visibility flag test. we do it here under the assumption that most triangles are culled by
     * node flags.
     * Note that HIP-RT performs visibility check on the instance level. */
    if (kernel_data_fetch(prim_visibility, prim_addr) & visibility)
#endif
    {
      isect->object = object;
      isect->prim = prim;
      isect->type = PRIMITIVE_TRIANGLE;
      isect->u = u;
      isect->v = v;
      isect->t = t;
      return true;
    }
  }
  return false;
}

ccl_device_inline bool triangle_intersect(KernelGlobals kg,
                                          ccl_private Intersection *isect,
                                          const float3 P,
                                          const float3 dir,
                                          const float tmin,
                                          const float tmax,
                                          const uint visibility,
                                          const int object,
                                          const int prim,
                                          const int prim_addr)
{
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  return triangle_intersect_offset(
      kg, isect, P, dir, tmin, tmax, visibility, object, position_offset, prim, prim_addr);
}

/* Special ray intersection routines for subsurface scattering. In that case we
 * only want to intersect with primitives in the same object, and if case of
 * multiple hits we pick a single random primitive as the intersection point.
 * Returns whether traversal should be stopped.
 */

#ifdef __BVH_LOCAL__
ccl_device_forceinline bool triangle_intersect_local_packed(
    ccl_private LocalIntersection *local_isect,
    const float3 P,
    const float3 dir,
    const int object,
    const int prim,
    const float tmin,
    const float tmax,
    ccl_private uint *lcg_state,
    const int max_hits,
    const float3 tri_a,
    const float3 tri_b,
    const float3 tri_c)
{
  float t;
  float u;
  float v;
  if (!ray_triangle_intersect(P, dir, tmin, tmax, tri_a, tri_b, tri_c, &u, &v, &t)) {
    return false;
  }

  if (max_hits == 0) {
    return true;
  }

  const int hit_index = local_intersect_get_record_index(local_isect, t, lcg_state, max_hits);
  if (hit_index == -1) {
    return false;
  }

  ccl_private Intersection *isect = &local_isect->hits[hit_index];
  isect->prim = prim;
  isect->object = object;
  isect->type = PRIMITIVE_TRIANGLE;
  isect->u = u;
  isect->v = v;
  isect->t = t;
  local_isect->Ng[hit_index] = normalize(cross(tri_b - tri_a, tri_c - tri_a));

  return false;
}

ccl_device_inline bool triangle_intersect_local_offset(KernelGlobals kg,
                                                       ccl_private LocalIntersection *local_isect,
                                                       const float3 P,
                                                       const float3 dir,
                                                       const int object,
                                                       const int position_offset,
                                                       const int prim,
                                                       const float tmin,
                                                       const float tmax,
                                                       ccl_private uint *lcg_state,
                                                       const int max_hits)
{
  const uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
  const float3 tri_a = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 tri_b = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 tri_c = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);

  float t;
  float u;
  float v;
  if (!ray_triangle_intersect(P, dir, tmin, tmax, tri_a, tri_b, tri_c, &u, &v, &t)) {
    return false;
  }

  /* If no actual hit information is requested, just return here. */
  if (max_hits == 0) {
    return true;
  }

  const int hit_index = local_intersect_get_record_index(local_isect, t, lcg_state, max_hits);
  if (hit_index == -1) {
    return false;
  }

  /* Record intersection. */
  ccl_private Intersection *isect = &local_isect->hits[hit_index];
  isect->prim = prim;
  isect->object = object;
  isect->type = PRIMITIVE_TRIANGLE;
  isect->u = u;
  isect->v = v;
  isect->t = t;

  /* Record geometric normal. */
  local_isect->Ng[hit_index] = normalize(cross(tri_b - tri_a, tri_c - tri_a));

  return false;
}

ccl_device_inline bool triangle_intersect_local(KernelGlobals kg,
                                                ccl_private LocalIntersection *local_isect,
                                                const float3 P,
                                                const float3 dir,
                                                const int object,
                                                const int prim,
                                                const float tmin,
                                                const float tmax,
                                                ccl_private uint *lcg_state,
                                                const int max_hits)
{
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  return triangle_intersect_local_offset(kg,
                                         local_isect,
                                         P,
                                         dir,
                                         object,
                                         position_offset,
                                         prim,
                                         tmin,
                                         tmax,
                                         lcg_state,
                                         max_hits);
}
#endif /* __BVH_LOCAL__ */

/**
 * Use the barycentric coordinates to get the intersection location
 */
ccl_device_inline float3 triangle_point_from_uv(KernelGlobals kg,
                                                ccl_private ShaderData *sd,
                                                const int isect_prim,
                                                const float u,
                                                const float v)
{
  const int position_offset = kernel_data_fetch(objects, sd->object).position_offset;
  const uint3 tri_vindex = kernel_data_fetch(tri_vindex, isect_prim);
  const float3 tri_a = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 tri_b = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 tri_c = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);

  /* This appears to give slightly better precision than interpolating with w = (1 - u - v). */
  float3 P = tri_a + u * (tri_b - tri_a) + v * (tri_c - tri_a);

  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform tfm = object_get_transform(kg, sd);
    P = transform_point(&tfm, P);
  }

  return P;
}

/**
 * Use the barycentric coordinates to get the intersection location,
 * but with vertex coordinates specified.
 */
ccl_device_inline float3 triangle_point_from_uv_and_verts(KernelGlobals kg,
                                                          ccl_private ShaderData *sd,
                                                          const float u,
                                                          const float v,
                                                          const float3 verts[3])
{
  /* This appears to give slightly better precision than interpolating with w = (1 - u - v). */
  float3 P = verts[0] + u * (verts[1] - verts[0]) + v * (verts[2] - verts[0]);

  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform tfm = object_get_transform(kg, sd);
    P = transform_point(&tfm, P);
  }

  return P;
}

#ifndef CUDA_SPEC_HAS_DPDU_DPDV
#  ifdef __KERNEL_SPEC_HAS_DPDU_DPDV__
#    define CUDA_SPEC_HAS_DPDU_DPDV ((__KERNEL_SPEC_HAS_DPDU_DPDV__) != 0)
#  else
#    define CUDA_SPEC_HAS_DPDU_DPDV (true)
#  endif
#endif

#ifndef CUDA_SPEC_HAS_NON_BUMP_DPDU_DPDV
#  ifdef __KERNEL_SPEC_HAS_NON_BUMP_DPDU_DPDV__
#    define CUDA_SPEC_HAS_NON_BUMP_DPDU_DPDV ((__KERNEL_SPEC_HAS_NON_BUMP_DPDU_DPDV__) != 0)
#  else
#    define CUDA_SPEC_HAS_NON_BUMP_DPDU_DPDV (true)
#  endif
#endif

ccl_device_inline void triangle_shader_setup(KernelGlobals kg, ccl_private ShaderData *sd)
{
#ifdef __KERNEL_CUDA__
  sd->shader = __ldg(&kernel_data_fetch(tri_shader, sd->prim));

  /* Fetch object offsets, triangle vertex indices, and vertices once for P, Ng, N, and dPdu/v. */
  const int position_offset = __ldg(&kernel_data_fetch(objects, sd->object).position_offset);
  const ccl_global packed_uint3 *vi = &kernel_data_fetch(tri_vindex, sd->prim);
  const uint3 tri_vindex = make_uint3(__ldg(&vi->x), __ldg(&vi->y), __ldg(&vi->z));
  const ccl_global packed_float3 *vp0 = &kernel_data_fetch(tri_verts,
                                                           position_offset + tri_vindex.x);
  const ccl_global packed_float3 *vp1 = &kernel_data_fetch(tri_verts,
                                                           position_offset + tri_vindex.y);
  const ccl_global packed_float3 *vp2 = &kernel_data_fetch(tri_verts,
                                                           position_offset + tri_vindex.z);
  const float3 v0 = make_float3(__ldg(&vp0->x), __ldg(&vp0->y), __ldg(&vp0->z));
  const float3 v1 = make_float3(__ldg(&vp1->x), __ldg(&vp1->y), __ldg(&vp1->z));
  const float3 v2 = make_float3(__ldg(&vp2->x), __ldg(&vp2->y), __ldg(&vp2->z));
#else
  sd->shader = kernel_data_fetch(tri_shader, sd->prim);

  /* Fetch object offsets, triangle vertex indices, and vertices once for P, Ng, N, and dPdu/v. */
  const int position_offset = kernel_data_fetch(objects, sd->object).position_offset;
  const uint3 tri_vindex = kernel_data_fetch(tri_vindex, sd->prim);
  const float3 v0 = kernel_data_fetch(tri_verts, position_offset + tri_vindex.x);
  const float3 v1 = kernel_data_fetch(tri_verts, position_offset + tri_vindex.y);
  const float3 v2 = kernel_data_fetch(tri_verts, position_offset + tri_vindex.z);
#endif

  const float3 e1 = v1 - v0;
  const float3 e2 = v2 - v0;

  /* This appears to give slightly better precision than interpolating with w = (1 - u - v). */
  const float3 P = v0 + sd->u * e1 + sd->v * e2;

  /* Geometric normal. */
  const float3 Ng = object_negative_scale_applied(sd->object_flag) ? normalize(cross(e2, e1)) :
                                                                     normalize(cross(e1, e2));
  float3 N = Ng;
  bool has_distinct_smooth_normal = false;

  /* Smooth normal (reuses already-fetched tri_vindex). */
  if (sd->shader & SHADER_SMOOTH_NORMAL) {
#ifdef __KERNEL_CUDA__
    const int normal_offset = __ldg(
        &kernel_data_fetch(objects, sd->object).mesh_volume.normal_offset);
#else
    const int normal_offset = kernel_data_fetch(objects, sd->object).mesh_volume.normal_offset;
#endif
    int i0, i1, i2;
    if (sd->object_flag & SD_OBJECT_HAS_CORNER_NORMALS) {
      i0 = sd->prim * 3 + 0;
      i1 = sd->prim * 3 + 1;
      i2 = sd->prim * 3 + 2;
    }
    else {
      i0 = tri_vindex.x;
      i1 = tri_vindex.y;
      i2 = tri_vindex.z;
    }
    const float3 Ns = safe_normalize(
        attribute_data_interpolate_normals(kg, normal_offset, i0, i1, i2, sd->u, sd->v));
    if (!is_zero(Ns)) {
      N = Ns;
      has_distinct_smooth_normal = true;
    }
  }

  /* Apply instance transform once for P, Ng, N, and dPdu/dPdv. */
  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform tfm = object_get_transform(kg, sd);
    sd->P = transform_point(&tfm, P);
#ifdef __DPDU__
    if constexpr (CUDA_SPEC_HAS_DPDU_DPDV) {
      if (CUDA_SPEC_HAS_NON_BUMP_DPDU_DPDV ||
          (
#  ifdef __KERNEL_CUDA__
              __ldg(&kernel_data_fetch(shaders, (sd->shader & SHADER_MASK)).flags)
#  else
              kernel_data_fetch(shaders, (sd->shader & SHADER_MASK)).flags
#  endif
              & SD_HAS_BUMP))
      {
        sd->dPdu = transform_direction(&tfm, e1);
        sd->dPdv = transform_direction(&tfm, e2);
      }
    }
#endif
    const Transform itfm = object_get_inverse_transform(kg, sd);
    sd->Ng = normalize(transform_direction_transposed(&itfm, Ng));
    sd->N = has_distinct_smooth_normal ? normalize(transform_direction_transposed(&itfm, N)) :
                                         sd->Ng;
  }
  else {
    sd->P = P;
    sd->Ng = Ng;
    sd->N = N;
#ifdef __DPDU__
    if constexpr (CUDA_SPEC_HAS_DPDU_DPDV) {
      sd->dPdu = e1;
      sd->dPdv = e2;
    }
#endif
  }
}

CCL_NAMESPACE_END
