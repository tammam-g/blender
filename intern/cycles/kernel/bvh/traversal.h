/* SPDX-FileCopyrightText: 2009-2010 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2009-2012 Intel Corporation
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted code from NVIDIA Corporation. */

#if BVH_FEATURE(BVH_HAIR)
#  define NODE_INTERSECT bvh_node_intersect
#else
#  define NODE_INTERSECT bvh_aligned_node_intersect
#endif

/* This is a template BVH traversal function, where various features can be
 * enabled/disabled. This way we can compile optimized versions for each case
 * without new features slowing things down.
 *
 * BVH_HAIR: hair curve rendering
 * BVH_POINTCLOUD: point cloud rendering
 * BVH_MOTION: motion blur rendering
 */

ccl_device_noinline bool BVH_FUNCTION_FULL_NAME(BVH)(KernelGlobals kg,
                                                     const ccl_private Ray *ray,
                                                     ccl_private Intersection *isect,
                                                     const uint visibility)
{
  /* todo:
   * - test if pushing distance on the stack helps (for non shadow rays)
   * - separate version for shadow rays
   * - likely and unlikely for if() statements
   * - test restrict attribute for pointers
   */

  /* Interleaved L1-cached traversal stack (single 64-bit load/store per push/pop; preserves full
   * 128 KB L1 cache on sm_89 without static shared-memory carveout). */
  struct alignas(8) BVHStackEntry {
    int addr;
    float dist;
  };
  BVHStackEntry traversal_stack[BVH_STACK_SIZE];
  traversal_stack[0] = {ENTRYPOINT_SENTINEL, -FLT_MAX};

  /* traversal variables in registers */
  int stack_ptr = 0;
  int node_addr = kernel_data.bvh.root;

  /* ray parameters in registers */
  float3 P = ray->P;
  float3 dir = bvh_clamp_direction(ray->D);
  float3 idir = bvh_inverse_direction(dir);
#if !BVH_FEATURE(BVH_HAIR)
  float3 neg_ood = -P * idir;
#endif
  const float tmin = ray->tmin;
  int object = OBJECT_NONE;
#if !BVH_FEATURE(BVH_MOTION) && !BVH_FEATURE(BVH_HAIR) && !BVH_FEATURE(BVH_POINTCLOUD)
  int object_position_offset = 0;
#endif

  isect->t = ray->tmax;
  isect->u = 0.0f;
  isect->v = 0.0f;
  isect->prim = PRIM_NONE;
  isect->object = OBJECT_NONE;

  /* traversal loop */
  do {
    do {
      /* traverse internal nodes */
      while (node_addr >= 0 && node_addr != ENTRYPOINT_SENTINEL) {
        int node_addr_child1, traverse_mask;
        float dist[2];
        float4 cnodes = kernel_data_fetch(bvh_nodes, node_addr + 0);

        {
#if BVH_FEATURE(BVH_HAIR)
          traverse_mask = NODE_INTERSECT(
              kg, P, dir, idir, tmin, isect->t, node_addr, visibility, dist);
#else
          traverse_mask = bvh_aligned_node_intersect_fma(
              kg, neg_ood, idir, tmin, isect->t, node_addr, cnodes, visibility, dist);
#endif
        }

        node_addr = __float_as_int(cnodes.z);
        node_addr_child1 = __float_as_int(cnodes.w);

        if (traverse_mask == 3) {
          /* Both children were intersected, push the farther one with its entry distance. */
          bool is_closest_child1 = (dist[1] < dist[0]);
          float far_dist = dist[1];
          if (is_closest_child1) {
            int tmp = node_addr;
            node_addr = node_addr_child1;
            node_addr_child1 = tmp;
            far_dist = dist[0];
          }

          ++stack_ptr;
          kernel_assert(stack_ptr < BVH_STACK_SIZE);
          traversal_stack[stack_ptr] = {node_addr_child1, far_dist};
        }
        else {
          /* One child was intersected. */
          if (traverse_mask == 2) {
            node_addr = node_addr_child1;
          }
          else if (traverse_mask == 0) {
            /* Neither child was intersected; pop and prune subtrees beyond current hit t. */
            BVHStackEntry popped;
            do {
              popped = traversal_stack[stack_ptr];
              --stack_ptr;
            } while (popped.dist > isect->t);
            node_addr = popped.addr;
          }
        }
      }

      /* if node is leaf, fetch triangle list */
      if (node_addr < 0) {
        float4 leaf = kernel_data_fetch(bvh_leaf_nodes, (-node_addr - 1));
        int prim_addr = __float_as_int(leaf.x);

        if (prim_addr >= 0) {
          const int prim_addr2 = __float_as_int(leaf.y);
#if BVH_FEATURE(BVH_MOTION) || BVH_FEATURE(BVH_HAIR) || BVH_FEATURE(BVH_POINTCLOUD)
          const uint type = __float_as_int(leaf.w);
#endif

          /* primitive intersection */
#if !BVH_FEATURE(BVH_MOTION) && !BVH_FEATURE(BVH_HAIR) && !BVH_FEATURE(BVH_POINTCLOUD)
          if (kernel_data.bvh.use_bvh_tris) {
            for (; prim_addr < prim_addr2; prim_addr++) {
              const int base = prim_addr * 3;
              const int4 t0 = kernel_data_fetch(bvh_tris, base + 0);
              const int4 t1 = kernel_data_fetch(bvh_tris, base + 1);
              const int4 t2 = kernel_data_fetch(bvh_tris, base + 2);
              const int prim = t0.w;
              const int prim_object = (object == OBJECT_NONE) ? t1.w : object;
              if (intersection_skip_self_shadow(ray->self, prim_object, prim)) {
                continue;
              }
#  ifdef __SHADOW_LINKING__
              constexpr uint shadow_opaque_mask =
                  PATH_RAY_VISIBILITY_SHADOW_OPAQUE |
                  SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_SHADOW_OPAQUE);
              if ((visibility & shadow_opaque_mask) &&
                  intersection_skip_shadow_link(kg, ray->self, prim_object))
              {
                continue;
              }
#  endif
              const float3 tri_a = make_float3(
                  __int_as_float(t0.x), __int_as_float(t0.y), __int_as_float(t0.z));
              const float3 tri_b = make_float3(
                  __int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z));
              const float3 tri_c = make_float3(
                  __int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z));
              if (triangle_intersect_packed(isect,
                                            P,
                                            dir,
                                            tmin,
                                            isect->t,
                                            visibility,
                                            prim_object,
                                            prim,
                                            static_cast<uint>(t2.w),
                                            tri_a,
                                            tri_b,
                                            tri_c))
              {
                if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
                  return true;
                }
              }
            }
          }
          else {
            int cached_obj = object;
            int cached_pos_offset = object_position_offset;
            for (; prim_addr < prim_addr2; prim_addr++) {
              const int prim_object = (object == OBJECT_NONE) ?
                                          kernel_data_fetch(prim_object, prim_addr) :
                                          object;
              const int prim = kernel_data_fetch(prim_index, prim_addr);
              if (intersection_skip_self_shadow(ray->self, prim_object, prim)) {
                continue;
              }
#  ifdef __SHADOW_LINKING__
              constexpr uint shadow_opaque_mask =
                  PATH_RAY_VISIBILITY_SHADOW_OPAQUE |
                  SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_SHADOW_OPAQUE);
              if ((visibility & shadow_opaque_mask) &&
                  intersection_skip_shadow_link(kg, ray->self, prim_object))
              {
                continue;
              }
#  endif
              if (prim_object != cached_obj) {
                cached_obj = prim_object;
                cached_pos_offset = kernel_data_fetch(objects, prim_object).position_offset;
              }
              if (triangle_intersect_offset(kg,
                                            isect,
                                            P,
                                            dir,
                                            tmin,
                                            isect->t,
                                            visibility,
                                            prim_object,
                                            cached_pos_offset,
                                            prim,
                                            prim_addr))
              {
                /* shadow ray early termination */
                if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
                  return true;
                }
              }
            }
          }
#else
          for (; prim_addr < prim_addr2; prim_addr++) {

            const int prim_object = (object == OBJECT_NONE) ?
                                        kernel_data_fetch(prim_object, prim_addr) :
                                        object;
            const int prim = kernel_data_fetch(prim_index, prim_addr);
            if (intersection_skip_self_shadow(ray->self, prim_object, prim)) {
              continue;
            }

#  ifdef __SHADOW_LINKING__
            constexpr uint shadow_opaque_mask =
                PATH_RAY_VISIBILITY_SHADOW_OPAQUE |
                SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_SHADOW_OPAQUE);
            if ((visibility & shadow_opaque_mask) &&
                intersection_skip_shadow_link(kg, ray->self, prim_object))
            {
              continue;
            }
#  endif

            switch (type & PRIMITIVE_ALL) {
              case PRIMITIVE_TRIANGLE: {
                if (triangle_intersect(kg,
                                       isect,
                                       P,
                                       dir,
                                       tmin,
                                       isect->t,
                                       visibility,
                                       prim_object,
                                       prim,
                                       prim_addr))
                {
                  /* shadow ray early termination */
                  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE) {
                    return true;
                  }
                }
                break;
              }
#if BVH_FEATURE(BVH_MOTION)
              case PRIMITIVE_MOTION_TRIANGLE: {
                if (motion_triangle_intersect(kg,
                                              isect,
                                              P,
                                              dir,
                                              tmin,
                                              isect->t,
                                              ray->time,
                                              visibility,
                                              prim_object,
                                              prim,
                                              prim_addr))
                {
                  /* shadow ray early termination */
                  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE)
                    return true;
                }
                break;
              }
#endif /* BVH_FEATURE(BVH_MOTION) */
#if BVH_FEATURE(BVH_HAIR) && defined(__HAIR__)
              case PRIMITIVE_CURVE_THICK:
              case PRIMITIVE_MOTION_CURVE_THICK:
              case PRIMITIVE_CURVE_RIBBON:
              case PRIMITIVE_MOTION_CURVE_RIBBON:
              case PRIMITIVE_CURVE_THICK_LINEAR:
              case PRIMITIVE_MOTION_CURVE_THICK_LINEAR: {
                if ((type & PRIMITIVE_MOTION) && kernel_data.bvh.use_bvh_steps) {
                  const float2 prim_time = kernel_data_fetch(prim_time, prim_addr);
                  if (ray->time < prim_time.x || ray->time > prim_time.y) {
                    break;
                  }
                }

                const int curve_type = kernel_data_fetch(prim_type, prim_addr);
                const bool hit = curve_intersect(
                    kg, isect, P, dir, tmin, isect->t, prim_object, prim, ray->time, curve_type);
                if (hit) {
                  /* shadow ray early termination */
                  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE)
                    return true;
                }
                break;
              }
#endif /* BVH_FEATURE(BVH_HAIR) */
#if BVH_FEATURE(BVH_POINTCLOUD)
#  if defined(__POINTCLOUD__)
              case PRIMITIVE_POINT:
              case PRIMITIVE_MOTION_POINT: {
                if ((type & PRIMITIVE_MOTION) && kernel_data.bvh.use_bvh_steps) {
                  const float2 prim_time = kernel_data_fetch(prim_time, prim_addr);
                  if (ray->time < prim_time.x || ray->time > prim_time.y) {
                    break;
                  }
                }

                const int point_type = kernel_data_fetch(prim_type, prim_addr);
                const bool hit = point_intersect(
                    kg, isect, P, dir, tmin, isect->t, prim_object, prim, ray->time, point_type);
                if (hit) {
                  /* shadow ray early termination */
                  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE)
                    return true;
                }
                break;
              }
#  endif
#  if defined(__GSPLATS__)
              case PRIMITIVE_GSPLAT:
              case PRIMITIVE_MOTION_GSPLAT: {
                if ((type & PRIMITIVE_MOTION) && kernel_data.bvh.use_bvh_steps) {
                  const float2 prim_time = kernel_data_fetch(prim_time, prim_addr);
                  if (ray->time < prim_time.x || ray->time > prim_time.y) {
                    break;
                  }
                }

                const int point_type = kernel_data_fetch(prim_type, prim_addr);
                const bool hit = gsplat_intersect(
                    kg, isect, P, dir, tmin, isect->t, prim_object, prim, ray->time, point_type);
                if (hit) {
                  /* shadow ray early termination */
                  if (visibility & PATH_RAY_VISIBILITY_SHADOW_OPAQUE)
                    return true;
                }
                break;
              }
#  endif
#endif /* BVH_FEATURE(BVH_POINTCLOUD) */
            }
          }
#endif

          /* Pop AFTER leaf intersection so any tightened isect->t prunes farther stack entries. */
          BVHStackEntry popped;
          do {
            popped = traversal_stack[stack_ptr];
            --stack_ptr;
          } while (popped.dist > isect->t);
          node_addr = popped.addr;
        }
        else {
          /* instance push */
          object = kernel_data_fetch(prim_object, -prim_addr - 1);
#if !BVH_FEATURE(BVH_MOTION) && !BVH_FEATURE(BVH_HAIR) && !BVH_FEATURE(BVH_POINTCLOUD)
          if (!kernel_data.bvh.use_bvh_tris) {
            object_position_offset = kernel_data_fetch(objects, object).position_offset;
          }
#endif

#if BVH_FEATURE(BVH_MOTION)
          bvh_instance_motion_push(kg, object, ray, &P, &dir, &idir);
#else
          bvh_instance_push(kg, object, ray, &P, &dir, &idir);
#endif
#if !BVH_FEATURE(BVH_HAIR)
          neg_ood = -P * idir;
#endif

          ++stack_ptr;
          kernel_assert(stack_ptr < BVH_STACK_SIZE);
          traversal_stack[stack_ptr] = {ENTRYPOINT_SENTINEL, -FLT_MAX};

          node_addr = kernel_data_fetch(object_node, object);
        }
      }
    } while (node_addr != ENTRYPOINT_SENTINEL);

    if (stack_ptr >= 0) {
      kernel_assert(object != OBJECT_NONE);

      /* instance pop */
      bvh_instance_pop(ray, &P, &dir, &idir);
#if !BVH_FEATURE(BVH_HAIR)
      neg_ood = -P * idir;
#endif

      object = OBJECT_NONE;
#if !BVH_FEATURE(BVH_MOTION) && !BVH_FEATURE(BVH_HAIR) && !BVH_FEATURE(BVH_POINTCLOUD)
      object_position_offset = 0;
#endif
      BVHStackEntry popped;
      do {
        popped = traversal_stack[stack_ptr];
        --stack_ptr;
      } while (popped.dist > isect->t);
      node_addr = popped.addr;
    }
  } while (node_addr != ENTRYPOINT_SENTINEL);

  return (isect->prim != PRIM_NONE);
}

ccl_device_inline bool BVH_FUNCTION_NAME(KernelGlobals kg,
                                         const ccl_private Ray *ray,
                                         ccl_private Intersection *isect,
                                         const uint visibility)
{
  return BVH_FUNCTION_FULL_NAME(BVH)(kg, ray, isect, visibility);
}

#undef BVH_FUNCTION_NAME
#undef BVH_FUNCTION_FEATURES
#undef NODE_INTERSECT
