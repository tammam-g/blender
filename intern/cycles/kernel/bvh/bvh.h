/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/bvh/intersect_filter.h"
#include "kernel/bvh/nodes.h"
#include "kernel/bvh/types.h"
#include "kernel/bvh/util.h"

#include "kernel/geom/curve_intersect.h"
#include "kernel/geom/gsplat_intersect.h"
#include "kernel/geom/motion_triangle_intersect.h"
#include "kernel/geom/object.h"
#include "kernel/geom/point_intersect.h"
#include "kernel/geom/triangle_intersect.h"

/* Device specific acceleration structures for ray tracing. */

#if defined(__EMBREE__)
#  include "kernel/device/cpu/bvh.h"
#  define __BVH2__
#elif defined(__KERNEL_METALRT__)
#  include "kernel/device/metal/bvh.h"
#elif defined(__KERNEL_OPTIX__)
#  include "kernel/device/optix/bvh.h"
#elif defined(__KERNEL_HIPRT__)
#  include "kernel/device/hiprt/bvh.h"
#else
#  define __BVH2__
#endif

#if defined(__KERNEL_ONEAPI__) && defined(WITH_EMBREE_GPU)
/* bool is apparently not tested for specialization constants:
 * https://github.com/intel/llvm/blob/39d1c65272a786b2b13a6f094facfddf9408406d/sycl/test/basic_tests/SYCL-2020-spec-constants.cpp#L25-L27
 * Instead of adding one more bool specialization constant, we reuse existing embree_features one
 * and use RTC_FEATURE_FLAG_NONE as value to test for avoiding to call Embree on GPU.
 */
/* We set it to RTC_FEATURE_FLAG_NONE by default so AoT binaries contain MNE and ray-trace kernels
 * pre-compiled without Embree.
 * Changing this default value would require updating the logic in oneapi_load_kernels(). */
static constexpr sycl::specialization_id<RTCFeatureFlags> oneapi_embree_features{
    RTC_FEATURE_FLAG_NONE};
#  define IF_USING_EMBREE \
    if (kernel_handler.get_specialization_constant<oneapi_embree_features>() != \
        RTC_FEATURE_FLAG_NONE)
#  define IF_NOT_USING_EMBREE \
    if (kernel_handler.get_specialization_constant<oneapi_embree_features>() == \
        RTC_FEATURE_FLAG_NONE)
#else
#  define IF_USING_EMBREE
#  define IF_NOT_USING_EMBREE
#endif

CCL_NAMESPACE_BEGIN

/* --------------------------------------------------------------------
 * Transparent shadow BVH traversal, recording multiple intersections.
 */

#ifdef __TRANSPARENT_SHADOWS__

#  if defined(__BVH2__)
#    define BVH_FUNCTION_NAME bvh_intersect_shadow_all_triangles
#    define BVH_FUNCTION_FEATURES 0
#    include "kernel/bvh/shadow_all.h"

#    define BVH_FUNCTION_NAME bvh_intersect_shadow_all
#    define BVH_FUNCTION_FEATURES BVH_POINTCLOUD
#    include "kernel/bvh/shadow_all.h"

#    if defined(__HAIR__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_hair
#      define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

#    if defined(__HAIR__) && defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_shadow_all_hair_motion
#      define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_MOTION | BVH_POINTCLOUD
#      include "kernel/bvh/shadow_all.h"
#    endif

ccl_device_inline void scene_intersect_shadow_all_bvh2(
    KernelGlobals kg,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private BVHShadowAllPayload &ccl_restrict payload)
{
#    ifdef __OBJECT_MOTION__
  if (kernel_data.bvh.have_motion) {
#      ifdef __HAIR__
    if (kernel_data.bvh.have_curves) {
      bvh_intersect_shadow_all_hair_motion(kg, ray, payload);
      return;
    }
#      endif /* __HAIR__ */
    bvh_intersect_shadow_all_motion(kg, ray, payload);
    return;
  }
#    endif /* __OBJECT_MOTION__ */

#    ifdef __HAIR__
  if (kernel_data.bvh.have_curves) {
    bvh_intersect_shadow_all_hair(kg, ray, payload);
    return;
  }
#    endif /* __HAIR__ */
#    ifdef __POINTCLOUD__
  if (kernel_data.bvh.have_points) {
    bvh_intersect_shadow_all(kg, ray, payload);
    return;
  }
#    endif /* __POINTCLOUD__ */
  bvh_intersect_shadow_all_triangles(kg, ray, payload);
}
#  endif /* __BVH2__ */

ccl_device_intersect void scene_intersect_shadow_all(KernelGlobals kg,
                                                     IntegratorShadowState state,
                                                     const ccl_private Ray *ray,
                                                     const uint visibility,
                                                     const uint max_transparent_hits,
                                                     ccl_private uint *num_recorded_hits,
                                                     ccl_private float3 *throughput)
{
#  if !defined(__KERNEL_OPTIX__)
  /* OptiX does not perform well with conditional trace calls, so it handles the validity of the
   * ray in the scene_intersect_shadow_all_optix(). */
  if (!intersection_ray_valid(ray)) {
    *num_recorded_hits = 0;
    *throughput = one_float3();
    return;
  }
#  endif

  BVHShadowAllPayload payload;

  /* A bit of a tricky initialization:
   * - Some backends require extra ray information for custom motion blur intersection.
   * - Some backends utilize registers to pass commonly accessed data to the trace calls. */
#  if !defined(__KERNEL_OPTIX__)
  BVH_PAYLOAD_BASE(payload).ray_self = ray->self;
  BVH_PAYLOAD_BASE(payload).ray_visibility = visibility;
#    if defined(__KERNEL_HIPRT__)
  BVH_PAYLOAD_BASE(payload).ray_time = ray->time;
#    endif
#  endif

  payload.state = state;
  payload.max_transparent_hits = max_transparent_hits;
  payload.max_record_isect_t = ray->tmax;

#  ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      kernel_embree_intersect_shadow_all(kg, ray, payload);
      *num_recorded_hits = payload.num_recorded_hits;
      *throughput = payload.throughput;
      return;
    }
  }
#  endif

  IF_NOT_USING_EMBREE
  {
#  if defined(__BVH2__)
    scene_intersect_shadow_all_bvh2(kg, ray, payload);
#  elif defined(__KERNEL_HIPRT__)
    scene_intersect_shadow_all_hiprt(kg, ray, payload);
#  elif defined(__KERNEL_METALRT__)
    scene_intersect_shadow_all_metalrt(ray, payload);
#  elif defined(__KERNEL_OPTIX__)
    scene_intersect_shadow_all_optix(ray, visibility, payload);
#  endif

    *num_recorded_hits = payload.num_recorded_hits;
    *throughput = payload.throughput;

    return;
  }

  kernel_assert(false);
}
#endif /* __TRANSPARENT_SHADOWS__ */

// ------------------------------------------------------------------------------------------------

#ifdef __BVH2__

/* BVH2
 *
 * Bounding volume hierarchy for ray tracing, when no native acceleration
 * structure is available for the device.
 *
 * We compile different variations of the same BVH traversal function for
 * faster rendering when some types of primitives are not needed, using #includes
 * to work around the lack of C++ templates in OpenCL.
 *
 * Originally based on "Understanding the Efficiency of Ray Traversal on GPUs",
 * the code has been extended and modified to support more primitives and work
 * with CPU and various GPU kernel languages. */

/* Regular BVH traversal */

#  define BVH_FUNCTION_NAME bvh_intersect_triangles
#  define BVH_FUNCTION_FEATURES 0
#  include "kernel/bvh/traversal.h"

#  define BVH_FUNCTION_NAME bvh_intersect
#  define BVH_FUNCTION_FEATURES BVH_POINTCLOUD
#  include "kernel/bvh/traversal.h"

#  if defined(__HAIR__)
#    define BVH_FUNCTION_NAME bvh_intersect_hair
#    define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

#  if defined(__OBJECT_MOTION__)
#    define BVH_FUNCTION_NAME bvh_intersect_motion
#    define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

#  if defined(__HAIR__) && defined(__OBJECT_MOTION__)
#    define BVH_FUNCTION_NAME bvh_intersect_hair_motion
#    define BVH_FUNCTION_FEATURES BVH_HAIR | BVH_MOTION | BVH_POINTCLOUD
#    include "kernel/bvh/traversal.h"
#  endif

ccl_device_intersect bool scene_intersect(KernelGlobals kg,
                                          const ccl_private Ray *ray,
                                          const uint visibility,
                                          ccl_private Intersection *isect)
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#  ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect(kg, ray, visibility, isect);
    }
  }
#  endif

  IF_NOT_USING_EMBREE
  {
#  ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
#    ifdef __HAIR__
      if (kernel_data.bvh.have_curves) {
        return bvh_intersect_hair_motion(kg, ray, isect, visibility);
      }
#    endif /* __HAIR__ */

      return bvh_intersect_motion(kg, ray, isect, visibility);
    }
#  endif /* __OBJECT_MOTION__ */

#  ifdef __HAIR__
    if (kernel_data.bvh.have_curves) {
      return bvh_intersect_hair(kg, ray, isect, visibility);
    }
#  endif /* __HAIR__ */

#  ifdef __POINTCLOUD__
    if (kernel_data.bvh.have_points) {
      return bvh_intersect(kg, ray, isect, visibility);
    }
#  endif /* __POINTCLOUD__ */

    return bvh_intersect_triangles(kg, ray, isect, visibility);
  }

  kernel_assert(false);
  return false;
}

ccl_device_intersect bool scene_intersect_shadow(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility)
{
  Intersection isect;
  return scene_intersect(kg, ray, visibility, &isect);
}

/* Single object BVH traversal, for SSS/AO/bevel. */

#  ifdef __BVH_LOCAL__

ccl_device_inline bool bvh_intersect_local_single_triangles(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    ccl_private LocalIntersection *local_isect,
    const int local_object)
{
  /* Closest-hit local traversal for random-walk SSS (single_hit=true, max_hits=1, lcg=nullptr):
   * shrinks isect_t on every hit, prunes popped nodes via distance-on-stack, uses coalesced
   * bvh_tris when available, and computes Ng[0] once after traversal completes. */
  struct alignas(8) BVHLocalStackEntry {
    int addr;
    float dist;
  };
  BVHLocalStackEntry traversal_stack[BVH_STACK_SIZE];
  traversal_stack[0] = {ENTRYPOINT_SENTINEL, -FLT_MAX};

  int stack_ptr = 0;
  int node_addr = kernel_data_fetch(object_node, local_object);

  float3 P = ray->P;
  float3 dir = bvh_clamp_direction(ray->D);
  float3 idir = bvh_inverse_direction(dir);
  const float tmin = ray->tmin;
  float isect_t = ray->tmax;
  int object = OBJECT_NONE;

  local_isect->num_hits = 0;

  const uint object_flag = kernel_data_fetch(object_flag, local_object);
  const int local_position_offset =
      kernel_data.bvh.use_bvh_tris ? 0 : kernel_data_fetch(objects, local_object).position_offset;
  if (!(object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    bvh_instance_push(kg, local_object, ray, &P, &dir, &idir);
    object = local_object;
  }
  const float3 neg_ood = -P * idir;

  bool best_hit = false;
  int best_prim = PRIM_NONE;
  float best_u = 0.0f;
  float best_v = 0.0f;

  while (node_addr != ENTRYPOINT_SENTINEL) {
    while (node_addr >= 0 && node_addr != ENTRYPOINT_SENTINEL) {
      int node_addr_child1, traverse_mask;
      float dist[2];
      float4 cnodes = kernel_data_fetch(bvh_nodes, node_addr + 0);

      traverse_mask = bvh_aligned_node_intersect_fma(
          kg, neg_ood, idir, tmin, isect_t, node_addr, cnodes, PATH_RAY_VISIBILITY_OBJECT_ALL, dist);

      node_addr = __float_as_int(cnodes.z);
      node_addr_child1 = __float_as_int(cnodes.w);

      if (traverse_mask == 3) {
        float push_dist = dist[1];
        if (dist[1] < dist[0]) {
          int tmp = node_addr;
          node_addr = node_addr_child1;
          node_addr_child1 = tmp;
          push_dist = dist[0];
        }
        ++stack_ptr;
        kernel_assert(stack_ptr < BVH_STACK_SIZE);
        traversal_stack[stack_ptr] = {node_addr_child1, push_dist};
      }
      else if (traverse_mask == 2) {
        node_addr = node_addr_child1;
      }
      else if (traverse_mask == 0) {
        BVHLocalStackEntry popped;
        do {
          popped = traversal_stack[stack_ptr];
          --stack_ptr;
        } while (popped.dist > isect_t);
        node_addr = popped.addr;
      }
    }

    if (node_addr < 0) {
      float4 leaf = kernel_data_fetch(bvh_leaf_nodes, (-node_addr - 1));
      int prim_addr = __float_as_int(leaf.x);
      const int prim_addr2 = __float_as_int(leaf.y);
      const uint type = __float_as_int(leaf.w);

      if (prim_addr >= 0) {
        if (kernel_data.bvh.use_bvh_tris) {
          for (; prim_addr < prim_addr2; prim_addr++) {
            const int base = prim_addr * 3;
            const int4 t0 = kernel_data_fetch(bvh_tris, base + 0);
            const int4 t1 = kernel_data_fetch(bvh_tris, base + 1);
            if (object == OBJECT_NONE && t1.w != local_object) {
              continue;
            }
            const int prim = t0.w;
            if (intersection_skip_self_local(ray->self, prim)) {
              continue;
            }
            const int4 t2 = kernel_data_fetch(bvh_tris, base + 2);
            const float3 tri_a = make_float3(
                __int_as_float(t0.x), __int_as_float(t0.y), __int_as_float(t0.z));
            const float3 tri_b = make_float3(
                __int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z));
            const float3 tri_c = make_float3(
                __int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z));
            float t, u, v;
            if (ray_triangle_intersect(P, dir, tmin, isect_t, tri_a, tri_b, tri_c, &u, &v, &t)) {
              isect_t = t;
              best_prim = prim;
              best_u = u;
              best_v = v;
              best_hit = true;
            }
          }
        }
        else if ((type & PRIMITIVE_ALL) == PRIMITIVE_TRIANGLE) {
          for (; prim_addr < prim_addr2; prim_addr++) {
            if (object == OBJECT_NONE &&
                kernel_data_fetch(prim_object, prim_addr) != local_object)
            {
              continue;
            }
            const int prim = kernel_data_fetch(prim_index, prim_addr);
            if (intersection_skip_self_local(ray->self, prim)) {
              continue;
            }
            const uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
            const float3 tri_a = kernel_data_fetch(tri_verts, local_position_offset + tri_vindex.x);
            const float3 tri_b = kernel_data_fetch(tri_verts, local_position_offset + tri_vindex.y);
            const float3 tri_c = kernel_data_fetch(tri_verts, local_position_offset + tri_vindex.z);
            float t, u, v;
            if (ray_triangle_intersect(P, dir, tmin, isect_t, tri_a, tri_b, tri_c, &u, &v, &t)) {
              isect_t = t;
              best_prim = prim;
              best_u = u;
              best_v = v;
              best_hit = true;
            }
          }
        }
      }

      BVHLocalStackEntry popped;
      do {
        popped = traversal_stack[stack_ptr];
        --stack_ptr;
      } while (popped.dist > isect_t);
      node_addr = popped.addr;
    }
  }

  if (best_hit) {
    local_isect->num_hits = 1;
    ccl_private Intersection *isect = &local_isect->hits[0];
    isect->prim = best_prim;
    isect->object = local_object;
    isect->type = PRIMITIVE_TRIANGLE;
    isect->u = best_u;
    isect->v = best_v;
    isect->t = isect_t;

    const int pos_off = kernel_data_fetch(objects, local_object).position_offset;
    const uint3 tri_vindex = kernel_data_fetch(tri_vindex, best_prim);
    const float3 tri_a = kernel_data_fetch(tri_verts, pos_off + tri_vindex.x);
    const float3 tri_b = kernel_data_fetch(tri_verts, pos_off + tri_vindex.y);
    const float3 tri_c = kernel_data_fetch(tri_verts, pos_off + tri_vindex.z);
    local_isect->Ng[0] = normalize(cross(tri_b - tri_a, tri_c - tri_a));
  }

  return false;
}

#    define BVH_FUNCTION_NAME bvh_intersect_local_triangles
#    define BVH_FUNCTION_FEATURES 0
#    include "kernel/bvh/local.h"

#    define BVH_FUNCTION_NAME bvh_intersect_local
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/local.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_local_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/local.h"
#    endif

template<bool single_hit = false>
ccl_device_intersect bool scene_intersect_local(KernelGlobals kg,
                                                const ccl_private Ray *ray,
                                                ccl_private LocalIntersection *local_isect,
                                                const int local_object,
                                                ccl_private uint *lcg_state,
                                                const int max_hits)
{
  if (!intersection_ray_valid(ray)) {
    if (local_isect) {
      local_isect->num_hits = 0;
    }
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_local(
          kg, ray, local_isect, local_object, lcg_state, max_hits);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_local_motion(kg, ray, local_isect, local_object, lcg_state, max_hits);
    }
#    endif /* __OBJECT_MOTION__ */
#    ifdef __HAIR__
    if (kernel_data.bvh.have_curves) {
      return bvh_intersect_local(kg, ray, local_isect, local_object, lcg_state, max_hits);
    }
#    endif /* __HAIR__ */
    if constexpr (single_hit) {
      if (local_isect != nullptr && max_hits == 1 && lcg_state == nullptr) {
        return bvh_intersect_local_single_triangles(kg, ray, local_isect, local_object);
      }
    }
    return bvh_intersect_local_triangles(kg, ray, local_isect, local_object, lcg_state, max_hits);
  }

  kernel_assert(false);
  return false;
}
#  endif

/* Volume BVH traversal, for initializing or updating the volume stack. */

#  if defined(__VOLUME__) && !defined(__VOLUME_RECORD_ALL__)

#    define BVH_FUNCTION_NAME bvh_intersect_volume
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/volume.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_volume_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/volume.h"
#    endif

ccl_device_intersect bool scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint visibility)
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_volume(kg, ray, isect, visibility);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_volume_motion(kg, ray, isect, visibility);
    }
#    endif /* __OBJECT_MOTION__ */

    return bvh_intersect_volume(kg, ray, isect, visibility);
  }

  kernel_assert(false);
  return false;
}
#  endif /* defined(__VOLUME__) && !defined(__VOLUME_RECORD_ALL__) */

/* Volume BVH traversal, for initializing or updating the volume stack.
 * Variation that records multiple intersections at once. */

#  if defined(__VOLUME__) && defined(__VOLUME_RECORD_ALL__)

#    define BVH_FUNCTION_NAME bvh_intersect_volume_all
#    define BVH_FUNCTION_FEATURES BVH_HAIR
#    include "kernel/bvh/volume_all.h"

#    if defined(__OBJECT_MOTION__)
#      define BVH_FUNCTION_NAME bvh_intersect_volume_all_motion
#      define BVH_FUNCTION_FEATURES BVH_MOTION | BVH_HAIR
#      include "kernel/bvh/volume_all.h"
#    endif

ccl_device_intersect uint scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint max_hits,
                                                 const uint visibility)
{
  if (!intersection_ray_valid(ray)) {
    return false;
  }

#    ifdef __EMBREE__
  IF_USING_EMBREE
  {
    if (kernel_data.device_bvh) {
      return kernel_embree_intersect_volume(kg, ray, isect, max_hits, visibility);
    }
  }
#    endif

  IF_NOT_USING_EMBREE
  {
#    ifdef __OBJECT_MOTION__
    if (kernel_data.bvh.have_motion) {
      return bvh_intersect_volume_all_motion(kg, ray, isect, max_hits, visibility);
    }
#    endif /* __OBJECT_MOTION__ */

    return bvh_intersect_volume_all(kg, ray, isect, max_hits, visibility);
  }

  kernel_assert(false);
  return false;
}

#  endif /* defined(__VOLUME__) && defined(__VOLUME_RECORD_ALL__) */

#  undef BVH_FEATURE
#  undef BVH_NAME_JOIN
#  undef BVH_NAME_EVAL
#  undef BVH_FUNCTION_FULL_NAME

#endif /* __BVH2__ */

CCL_NAMESPACE_END
