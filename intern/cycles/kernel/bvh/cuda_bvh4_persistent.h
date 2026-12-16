/* SPDX-FileCopyrightText: 2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__) && __CUDA_ARCH__ >= 700 && \
    defined(__BVH2__) && (!defined(__KERNEL_SPEC_MODULE__) || defined(__KERNEL_SPEC_BVH_INTERSECT__))

#  ifndef __KERNEL_SPEC_BVH_HAVE_INSTANCING__
#    define __KERNEL_SPEC_BVH_HAVE_INSTANCING__ 1
#  endif

CCL_NAMESPACE_BEGIN

/* Global work cursors and block-completion counters for warp-persistent CUDA BVH4 traversal.
 * Reset atomically by the last exiting block of each launch (after __syncthreads + __threadfence),
 * requiring zero host/queue changes. */
static __device__ unsigned int g_cuda_bvh4_closest_cursor = 0;
static __device__ unsigned int g_cuda_bvh4_closest_blocks_done = 0;
static __device__ unsigned int g_cuda_bvh4_shadow_cursor = 0;
static __device__ unsigned int g_cuda_bvh4_shadow_blocks_done = 0;

/* Out-of-line post-intersection handler so MNEE/light-MIS/shader-classification registers
 * never bloat the hot BVH4 closest-hit traversal loop. */
ccl_device_noinline void cuda_bvh4_closest_post(KernelGlobals kg,
                                                IntegratorState state,
                                                const float ray_tmin,
                                                const float ray_tmax,
                                                const int last_isect_prim,
                                                const int last_isect_object,
                                                Intersection isect,
                                                const bool hit_in,
                                                ccl_global float *ccl_restrict render_buffer)
{
  bool hit = hit_in;
  if (!hit) {
    isect.prim = PRIM_NONE;
  }

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

#  ifdef __MNEE__
  if (kernel_data.integrator.use_caustics) {
    bool from_caustic_caster = false;
    bool from_caustic_receiver = false;
    if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) && last_isect_object != OBJECT_NONE) {
      const uint object_flags = kernel_data_fetch(object_flag, last_isect_object);
      from_caustic_receiver = (object_flags & SD_OBJECT_CAUSTICS_RECEIVER);
      from_caustic_caster = (object_flags & SD_OBJECT_CAUSTICS_CASTER);
    }

    const bool has_receiver_ancestor = INTEGRATOR_STATE(state, path, mnee) &
                                       PATH_MNEE_RECEIVER_ANCESTOR;
    INTEGRATOR_STATE_WRITE(state, path, mnee) &= ~PATH_MNEE_CULL_LIGHT_CONNECTION;
    if (from_caustic_caster && has_receiver_ancestor) {
      INTEGRATOR_STATE_WRITE(state, path, mnee) |= PATH_MNEE_CULL_LIGHT_CONNECTION;
    }
    if (from_caustic_receiver) {
      INTEGRATOR_STATE_WRITE(state, path, mnee) |= PATH_MNEE_RECEIVER_ANCESTOR;
    }
  }
#  endif /* __MNEE__ */

#  ifdef __KERNEL_SPEC_LIGHT_MASK__
  const uint32_t active_light_mask = (path_visibility & PATH_RAY_VISIBILITY_CAMERA) ?
                                         __KERNEL_SPEC_LIGHT_CAMERA_MASK__ :
                                         __KERNEL_SPEC_LIGHT_MIS_MASK__;
  if (active_light_mask != 0u && kernel_data.integrator.use_light_mis &&
      !integrator_intersect_skip_lights(kg, state))
#  else
  if (kernel_data.integrator.use_light_mis && !integrator_intersect_skip_lights(kg, state))
#  endif
  {
    Ray ray ccl_optional_struct_init;
    ray.P = INTEGRATOR_STATE(state, ray, P);
    ray.D = INTEGRATOR_STATE(state, ray, D);
    ray.tmin = ray_tmin;
    ray.tmax = ray_tmax;
#  ifdef __OBJECT_MOTION__
    ray.time = (kernel_data.cam.shuttertime == -1.0f) ? 0.5f :
                                                        float(INTEGRATOR_STATE(state, ray, time));
#  else
    ray.time = 0.0f;
#  endif
    ray.self.object = last_isect_object;
    ray.self.prim = last_isect_prim;
    ray.self.light_object = OBJECT_NONE;
    ray.self.light_prim = PRIM_NONE;

    const bool is_camera_primary =
        ((path_visibility & PATH_RAY_VISIBILITY_CAMERA) != 0) && (ray_tmin == 0.0f) &&
        ((kernel_data.kernel_features & (KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_NODE_PORTAL)) ==
         0) &&
        (kernel_data.cam.type != CAMERA_CUSTOM);
    const int last_type = is_camera_primary ? PRIMITIVE_NONE :
                                              INTEGRATOR_STATE(state, isect, type);
    hit = lights_intersect(kg,
                           state,
                           &ray,
                           &isect,
                           last_isect_prim,
                           last_isect_object,
                           last_type,
                           path_visibility,
                           path_flag) ||
          hit;
  }

  integrator_state_write_isect(state, &isect);
  integrator_intersect_next_kernel<DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST>(
      kg, state, &isect, render_buffer, hit);
}

#  ifndef __KERNEL_SPEC_BVH_INTERSECT__
ccl_device_noinline void cuda_bvh4_closest_fallback(
    const ccl_global int *ccl_restrict path_index_array,
    ccl_global float *ccl_restrict render_buffer,
    const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();
  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    integrator_intersect_closest(nullptr, state, render_buffer);
  }
}
#  endif

ccl_device_forceinline void cuda_bvh4_intersect_closest_persistent(
    const ccl_global int *ccl_restrict path_index_array,
    ccl_global float *ccl_restrict render_buffer,
    const int work_size)
{
  /* Bank-conflict-free SoA shared-memory top-of-stack:
   * 10 * 8 B * 256 = 20,480 B + 1,024 B sm_80+ reserved SMEM = 21,504 B/block ->
   * 64,512 B/SM fits 3 blocks/SM (80-reg cap) in the 64 KB SMEM tier (64 KB L1 left), the same
   * tier 3 blocks of a 7-deep stack already need, so the extra depth costs no L1. */
  constexpr int kBlockThreads = 256;
  constexpr int kSmemDepth = 10;
  constexpr int kRefillThreshold = 20;

  if (work_size <= 0) {
    return;
  }
#  ifndef __KERNEL_SPEC_BVH_INTERSECT__
  /* Static aligned triangle fast path; fall back out-of-line for motion/hair/points or non-1D/
   * unexpected launch geometry. */
  if (blockDim.x > (unsigned int)kBlockThreads || (blockDim.x & 31u) != 0u || gridDim.y != 1u ||
      gridDim.z != 1u || kernel_data.bvh.have_motion || kernel_data.bvh.have_curves ||
      kernel_data.bvh.have_points || !kernel_data.bvh.use_bvh_tris)
  {
    cuda_bvh4_closest_fallback(path_index_array, render_buffer, work_size);
    return;
  }
#  endif

  __shared__ int smem_addr[kSmemDepth][kBlockThreads];
  __shared__ float smem_dist[kSmemDepth][kBlockThreads];
  BVHDistStackEntry spill_stack[BVH_STACK_SIZE - kSmemDepth];

  const int tid = (int)threadIdx.x;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int lane_lt_mask = (1u << lane) - 1u;
  const int bvh_root = kernel_data.bvh.root;

  auto stack_store = [&](const int sp, const int addr, const float d) {
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = addr;
      smem_dist[sp][tid] = d;
    }
    else {
      spill_stack[sp - kSmemDepth] = {addr, d};
    }
  };
  auto stack_load = [&](const int sp) -> BVHDistStackEntry {
    if (sp < kSmemDepth) {
      return {smem_addr[sp][tid], smem_dist[sp][tid]};
    }
    return spill_stack[sp - kSmemDepth];
  };

  bool has_ray = false;
  bool ray_done = false;
  bool warp_exhausted = false;

  int state = 0;
  int last_isect_prim = PRIM_NONE;
  int last_isect_object = OBJECT_NONE;
  uint visibility = 0;
  float ray_tmin = 0.0f;
  float ray_tmax = 0.0f;
  float3 P = zero_float3();
  float3 dir = zero_float3();
  float3 idir = zero_float3();
  float3 neg_ood = zero_float3();
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
  int object = OBJECT_NONE;
#  endif
  int stack_ptr = 0;
  int node_addr = ENTRYPOINT_SENTINEL;
  Intersection isect ccl_optional_struct_init;
  isect.t = 0.0f;
  isect.u = 0.0f;
  isect.v = 0.0f;
  isect.prim = PRIM_NONE;
  isect.object = OBJECT_NONE;
  isect.type = PRIMITIVE_NONE;

  for (;;) {
    const unsigned int idle_mask = __ballot_sync(0xFFFFFFFFu, !has_ray || ray_done);
    const int num_idle = __popc(idle_mask);

    if (num_idle == 32 || (!warp_exhausted && num_idle >= kRefillThreshold)) {
      if (ray_done) {
        cuda_bvh4_closest_post(nullptr,
                               state,
                               ray_tmin,
                               ray_tmax,
                               last_isect_prim,
                               last_isect_object,
                               isect,
                               isect.prim != PRIM_NONE,
                               render_buffer);
        ray_done = false;
        has_ray = false;
      }

      if (!warp_exhausted) {
        const unsigned int need_mask = __ballot_sync(0xFFFFFFFFu, !has_ray);
        const int need_cnt = __popc(need_mask);
        if (need_cnt > 0) {
          const int leader = __ffs(need_mask) - 1;
          unsigned int base = 0;
          if ((int)lane == leader) {
            base = atomicAdd(&g_cuda_bvh4_closest_cursor, (unsigned int)need_cnt);
          }
          base = __shfl_sync(0xFFFFFFFFu, base, leader);
          if (base >= (unsigned int)work_size) {
            warp_exhausted = true;
          }
          else {
            if (!has_ray) {
              const unsigned int my_idx = base + (unsigned int)__popc(need_mask & lane_lt_mask);
              if (my_idx < (unsigned int)work_size) {
                state = (path_index_array) ? path_index_array[my_idx] : (int)my_idx;
#  ifdef __INTEGRATOR_GPU_VEC_STATE__
                const float4 ray_pt = *reinterpret_cast<const ccl_global float4 *>(
                    &INTEGRATOR_STATE(state, ray, P_tmin));
                const uint2 ray_dt = *reinterpret_cast<const ccl_global uint2 *>(
                    &INTEGRATOR_STATE(state, ray, D_tmax));
                const float3 ray_P = make_float3(ray_pt.x, ray_pt.y, ray_pt.z);
                packed_normal ray_dn;
                ray_dn.value = ray_dt.x;
                const float3 ray_D = ray_dn.decode();
                ray_tmin = ray_pt.w;
                ray_tmax = __uint_as_float(ray_dt.y);
                visibility = path_state_ray_visibility(state);
                const bool is_camera_primary =
                    ((visibility & PATH_RAY_VISIBILITY_CAMERA) != 0) && (ray_tmin == 0.0f) &&
                    ((kernel_data.kernel_features &
                      (KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_NODE_PORTAL)) == 0) &&
                    (kernel_data.cam.type != CAMERA_CUSTOM);
                if (is_camera_primary) {
                  last_isect_prim = PRIM_NONE;
                  last_isect_object = OBJECT_NONE;
                }
                else {
                  const int4 isect_c = *reinterpret_cast<const ccl_global int4 *>(
                      &INTEGRATOR_STATE(state, isect, core));
                  last_isect_prim = isect_c.x;
                  last_isect_object = isect_c.y;
                }
#  else
                const float3 ray_P = INTEGRATOR_STATE(state, ray, P);
                const float3 ray_D = INTEGRATOR_STATE(state, ray, D);
                ray_tmin = INTEGRATOR_STATE(state, ray, tmin);
                ray_tmax = INTEGRATOR_STATE(state, ray, tmax);
                visibility = path_state_ray_visibility(state);
                {
                  const bool is_camera_primary =
                      ((visibility & PATH_RAY_VISIBILITY_CAMERA) != 0) && (ray_tmin == 0.0f) &&
                      ((kernel_data.kernel_features &
                        (KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_NODE_PORTAL)) == 0) &&
                      (kernel_data.cam.type != CAMERA_CUSTOM);
                  last_isect_prim = is_camera_primary ? PRIM_NONE :
                                                        INTEGRATOR_STATE(state, isect, prim);
                  last_isect_object = is_camera_primary ? OBJECT_NONE :
                                                          INTEGRATOR_STATE(state, isect, object);
                }
#  endif

                if (path_state_ao_bounce(nullptr, state)) {
                  ray_tmax = kernel_data.integrator.ao_bounces_distance;
                  if (last_isect_object != OBJECT_NONE) {
                    const float object_ao_distance =
                        kernel_data_fetch(objects, last_isect_object).ao_distance;
                    if (object_ao_distance != 0.0f) {
                      ray_tmax = object_ao_distance;
                    }
                  }
                }

                if (ray_tmax > FLT_MAX) {
                  ray_tmax = FLT_MAX;
                }
                isect.t = ray_tmax;
                isect.u = 0.0f;
                isect.v = 0.0f;
                isect.prim = PRIM_NONE;
                isect.object = OBJECT_NONE;
                isect.type = PRIMITIVE_NONE;

                const bool ray_ok = isfinite_safe(ray_P.x) && isfinite_safe(ray_D.x) &&
                                    len_squared(ray_D) != 0.0f && ray_tmin < ray_tmax;
                has_ray = true;
                if (!ray_ok || bvh_root == ENTRYPOINT_SENTINEL) {
                  ray_done = true;
                }
                else {
                  P = ray_P;
                  dir = bvh_clamp_direction(ray_D);
                  idir = bvh_inverse_direction(dir);
                  neg_ood = -P * idir;
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
                  object = OBJECT_NONE;
#  endif
                  stack_ptr = 0;
                  stack_store(0, ENTRYPOINT_SENTINEL, -FLT_MAX);
                  node_addr = bvh_root;
                  ray_done = false;
                }
              }
            }
            if (base + (unsigned int)need_cnt >= (unsigned int)work_size) {
              warp_exhausted = true;
            }
          }
        }
      }

      if (!__any_sync(0xFFFFFFFFu, has_ray)) {
        break;
      }
    }

    if (has_ray && !ray_done) {
      /* Inner BVH4 traversal until a leaf or sentinel is reached. */
      while (node_addr >= 0 && node_addr != ENTRYPOINT_SENTINEL) {
        float dist[4];
        const int traverse_mask = bvh_aligned_node_intersect_fma(
            nullptr, neg_ood, idir, ray_tmin, isect.t, node_addr, visibility, dist);
        node_addr = bvh_next_node_dist_addr_smem<kSmemDepth, kBlockThreads>(nullptr,
                                                                            node_addr,
                                                                            dist,
                                                                            traverse_mask,
                                                                            isect.t,
                                                                            smem_addr,
                                                                            smem_dist,
                                                                            spill_stack,
                                                                            tid,
                                                                            &stack_ptr);
      }

      if (node_addr < 0) {
        const float4 leaf = BVH_FETCH_LEAF(-node_addr - 1);
        int prim_addr = __float_as_int(leaf.x);

#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
        if (prim_addr >= 0)
#  endif
        {
          const int prim_addr2 = __float_as_int(leaf.y);
          for (; prim_addr < prim_addr2; prim_addr++) {
            const int base = prim_addr * 3;
            const int4 t0 = BVH_FETCH_TRI(base + 0);
            const int4 t1 = BVH_FETCH_TRI(base + 1);
            const int4 t2 = BVH_FETCH_TRI(base + 2);
            const int prim = t0.w;
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
            const int prim_object = (object == OBJECT_NONE) ? t1.w : object;
#  else
            const int prim_object = t1.w;
#  endif
            if (prim == last_isect_prim && prim_object == last_isect_object) {
              continue;
            }
#  ifdef __VISIBILITY_FLAG__
            if ((static_cast<uint>(t2.w) & visibility) == 0u) {
              continue;
            }
#  endif
            const float3 tri_a = make_float3(
                __int_as_float(t0.x), __int_as_float(t0.y), __int_as_float(t0.z));
            const float3 tri_b = make_float3(
                __int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z));
            const float3 tri_c = make_float3(
                __int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z));
            triangle_intersect_packed(&isect,
                                      P,
                                      dir,
                                      ray_tmin,
                                      isect.t,
                                      visibility,
                                      prim_object,
                                      prim,
                                      static_cast<uint>(t2.w),
                                      tri_a,
                                      tri_b,
                                      tri_c);
          }

          BVHDistStackEntry popped;
          do {
            popped = stack_load(stack_ptr--);
          } while (popped.dist > isect.t);
          node_addr = popped.addr;
        }
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
        else {
          /* Instance push: fetch world ray from state to save 6 hot loop registers. */
          const int inst_object = __ldg(&kernel_data_fetch(prim_object, -prim_addr - 1));
          const int inst_root = __ldg(&kernel_data_fetch(object_node, inst_object));
          if (inst_root != ENTRYPOINT_SENTINEL) {
            object = inst_object;
            const Transform tfm = object_fetch_transform(nullptr, object, OBJECT_INVERSE_TRANSFORM);
            const float3 world_P = INTEGRATOR_STATE(state, ray, P);
            const float3 world_D = INTEGRATOR_STATE(state, ray, D);
            P = transform_point(&tfm, world_P);
            dir = bvh_clamp_direction(transform_direction(&tfm, world_D));
            idir = bvh_inverse_direction(dir);
            neg_ood = -P * idir;

            ++stack_ptr;
            kernel_assert(stack_ptr < BVH_STACK_SIZE);
            stack_store(stack_ptr, ENTRYPOINT_SENTINEL, -FLT_MAX);
            node_addr = inst_root;
          }
          else {
            BVHDistStackEntry popped;
            do {
              popped = stack_load(stack_ptr--);
            } while (popped.dist > isect.t);
            node_addr = popped.addr;
          }
        }
#  endif
      }

#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
      if (node_addr == ENTRYPOINT_SENTINEL && object != OBJECT_NONE) {
        /* Instance pop. */
        P = INTEGRATOR_STATE(state, ray, P);
        dir = bvh_clamp_direction(INTEGRATOR_STATE(state, ray, D));
        idir = bvh_inverse_direction(dir);
        neg_ood = -P * idir;
        object = OBJECT_NONE;

        BVHDistStackEntry popped;
        do {
          popped = stack_load(stack_ptr--);
        } while (popped.dist > isect.t);
        node_addr = popped.addr;
      }
#  endif

      if (node_addr == ENTRYPOINT_SENTINEL) {
        ray_done = true;
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&g_cuda_bvh4_closest_blocks_done, 1u) == (unsigned int)gridDim.x - 1u) {
      atomicExch(&g_cuda_bvh4_closest_cursor, 0u);
      atomicExch(&g_cuda_bvh4_closest_blocks_done, 0u);
      __threadfence();
    }
  }
}

/* Out-of-line shadow ray completion handler so film_write_direct_light & guiding never inflate
 * registers/stack inside shadow BVH4 traversal. */
ccl_device_noinline void cuda_bvh4_shadow_finish(KernelGlobals kg,
                                                 IntegratorShadowState state,
                                                 const bool opaque_hit,
                                                 const uint num_hits,
                                                 const float3 throughput,
                                                 const bool is_transparent,
                                                 ccl_global float *ccl_restrict render_buffer)
{
  if (is_transparent) {
    if (!isequal(throughput, one_float3())) {
      INTEGRATOR_STATE_WRITE(state, shadow_path, throughput) *= throughput;
    }
  }

  if (opaque_hit) {
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

#  ifdef __TRANSPARENT_SHADOWS__
  if (is_transparent) {
    const uint num_recorded_hits = min(num_hits, (uint)INTEGRATOR_SHADOW_ISECT_SIZE);
    if (num_recorded_hits > 0) {
      sort_shadow_intersections(state, num_recorded_hits);
    }
  }
#  endif

  if (num_hits == 0 && render_buffer != nullptr
#  ifdef __VOLUME__
      && integrator_state_shadow_volume_stack_is_empty(kg, state)
#  endif
  )
  {
    guiding_record_direct_light(kg, state);
    film_write_direct_light(kg, state, render_buffer);
    integrator_shadow_path_terminate(state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    return;
  }

  INTEGRATOR_STATE_WRITE(state, shadow_path, packed_num_hits) = num_hits;
  integrator_shadow_path_next(
      state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW);
}

#  ifndef __KERNEL_SPEC_BVH_INTERSECT__
ccl_device_noinline void cuda_bvh4_shadow_fallback(
    const ccl_global int *ccl_restrict path_index_array,
    ccl_global float *ccl_restrict render_buffer,
    const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();
  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    integrator_intersect_shadow(nullptr, state, render_buffer);
  }
}
#  endif

ccl_device_forceinline void cuda_bvh4_intersect_shadow_persistent(
    const ccl_global int *ccl_restrict path_index_array,
    ccl_global float *ccl_restrict render_buffer,
    const int work_size)
{
  /* Bank-conflict-free SoA shared-memory top-of-stack for shadow rays:
   * 15 * 4 B * 256 = 15,360 B + 1,024 B sm_80+ reserved SMEM = 16,384 B/block ->
   * 32,768 B/SM fits 2 full blocks/SM in the 32 KB SMEM tier (33.3% occ + 96 KB L1!). */
  constexpr int kBlockThreads = 256;
  constexpr int kSmemDepth = 15;
  constexpr int kRefillThreshold = 16;

  if (work_size <= 0) {
    return;
  }
#  ifndef __KERNEL_SPEC_BVH_INTERSECT__
  if (blockDim.x > (unsigned int)kBlockThreads || (blockDim.x & 31u) != 0u || gridDim.y != 1u ||
      gridDim.z != 1u || kernel_data.bvh.have_motion || kernel_data.bvh.have_curves ||
      kernel_data.bvh.have_points || !kernel_data.bvh.use_bvh_tris)
  {
    cuda_bvh4_shadow_fallback(path_index_array, render_buffer, work_size);
    return;
  }
#  endif

  __shared__ int smem_addr[kSmemDepth][kBlockThreads];
  int spill_stack[BVH_STACK_SIZE - kSmemDepth];

  const int tid = (int)threadIdx.x;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int lane_lt_mask = (1u << lane) - 1u;
  const int bvh_root = kernel_data.bvh.root;

  auto stack_store = [&](const int sp, const int addr) {
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = addr;
    }
    else {
      spill_stack[sp - kSmemDepth] = addr;
    }
  };
  auto stack_load = [&](const int sp) -> int {
    return (sp < kSmemDepth) ? smem_addr[sp][tid] : spill_stack[sp - kSmemDepth];
  };

#  if defined(__TRANSPARENT_SHADOWS__) && \
      (!defined(__KERNEL_SPEC_TRANSPARENT_SHADOWS__) || __KERNEL_SPEC_TRANSPARENT_SHADOWS__)
  const bool use_transparent = (kernel_data.integrator.transparent_shadows != 0);
#  else
  const bool use_transparent = false;
#  endif

  bool has_ray = false;
  bool ray_done = false;
  bool warp_exhausted = false;

  int state = 0;
  uint visibility = 0;
  RaySelfPrimitives ray_self;
  ray_self.object = OBJECT_NONE;
  ray_self.prim = PRIM_NONE;
  ray_self.light_object = OBJECT_NONE;
  ray_self.light_prim = PRIM_NONE;
  float ray_tmin = 0.0f;
  float ray_tmax = 0.0f;
  float3 P = zero_float3();
  float3 dir = zero_float3();
  float3 idir = zero_float3();
  float3 neg_ood = zero_float3();
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
  int object = OBJECT_NONE;
#  endif
  int stack_ptr = 0;
  int node_addr = ENTRYPOINT_SENTINEL;
  bool opaque_hit = false;

#  if defined(__TRANSPARENT_SHADOWS__) && \
      (!defined(__KERNEL_SPEC_TRANSPARENT_SHADOWS__) || __KERNEL_SPEC_TRANSPARENT_SHADOWS__)
  BVHShadowAllPayload payload;
#  endif

  for (;;) {
    const unsigned int idle_mask = __ballot_sync(0xFFFFFFFFu, !has_ray || ray_done);
    const int num_idle = __popc(idle_mask);

    if (num_idle == 32 || (!warp_exhausted && num_idle >= kRefillThreshold)) {
      if (ray_done) {
#  if defined(__TRANSPARENT_SHADOWS__) && \
      (!defined(__KERNEL_SPEC_TRANSPARENT_SHADOWS__) || __KERNEL_SPEC_TRANSPARENT_SHADOWS__)
        if (use_transparent) {
          const bool is_opaque = is_zero(payload.throughput);
          cuda_bvh4_shadow_finish(nullptr,
                                  state,
                                  is_opaque,
                                  is_opaque ? 0u : (uint)payload.num_recorded_hits,
                                  payload.throughput,
                                  true,
                                  render_buffer);
        }
        else
#  endif
        {
          cuda_bvh4_shadow_finish(
              nullptr, state, opaque_hit, 0u, one_float3(), false, render_buffer);
        }
        ray_done = false;
        has_ray = false;
      }

      if (!warp_exhausted) {
        const unsigned int need_mask = __ballot_sync(0xFFFFFFFFu, !has_ray);
        const int need_cnt = __popc(need_mask);
        if (need_cnt > 0) {
          const int leader = __ffs(need_mask) - 1;
          unsigned int base = 0;
          if ((int)lane == leader) {
            base = atomicAdd(&g_cuda_bvh4_shadow_cursor, (unsigned int)need_cnt);
          }
          base = __shfl_sync(0xFFFFFFFFu, base, leader);
          if (base >= (unsigned int)work_size) {
            warp_exhausted = true;
          }
          else {
            if (!has_ray) {
              const unsigned int my_idx = base + (unsigned int)__popc(need_mask & lane_lt_mask);
              if (my_idx < (unsigned int)work_size) {
                state = (path_index_array) ? path_index_array[my_idx] : (int)my_idx;
#  ifdef __INTEGRATOR_GPU_VEC_STATE__
                const float4 ray_pt = *reinterpret_cast<const ccl_global float4 *>(
                    &INTEGRATOR_STATE(state, shadow_ray, P_tmin));
                const uint2 ray_dt = *reinterpret_cast<const ccl_global uint2 *>(
                    &INTEGRATOR_STATE(state, shadow_ray, D_tmax));
                const float3 ray_P = make_float3(ray_pt.x, ray_pt.y, ray_pt.z);
                packed_normal ray_dn;
                ray_dn.value = ray_dt.x;
                const float3 ray_D = ray_dn.decode();
                ray_tmin = ray_pt.w;
                ray_tmax = __uint_as_float(ray_dt.y);
#  else
                const float3 ray_P = INTEGRATOR_STATE(state, shadow_ray, P);
                const float3 ray_D = INTEGRATOR_STATE(state, shadow_ray, D);
                ray_tmin = INTEGRATOR_STATE(state, shadow_ray, tmin);
                ray_tmax = INTEGRATOR_STATE(state, shadow_ray, tmax);
#  endif
                if (ray_tmax > FLT_MAX) {
                  ray_tmax = FLT_MAX;
                }
                Ray tmp_ray ccl_optional_struct_init;
                integrator_state_read_shadow_ray_self(state, &tmp_ray);
                ray_self = tmp_ray.self;

                const uint raw_vis = integrate_intersect_shadow_visibility(state);
                constexpr uint opaque_mask =
                    SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_SHADOW_OPAQUE) |
                    PATH_RAY_VISIBILITY_SHADOW_OPAQUE;
                visibility = use_transparent ? raw_vis : (raw_vis & opaque_mask);

                opaque_hit = false;
#  if defined(__TRANSPARENT_SHADOWS__) && \
      (!defined(__KERNEL_SPEC_TRANSPARENT_SHADOWS__) || __KERNEL_SPEC_TRANSPARENT_SHADOWS__)
                if (use_transparent) {
                  payload = BVHShadowAllPayload();
                  BVH_PAYLOAD_BASE(payload).ray_self = ray_self;
                  BVH_PAYLOAD_BASE(payload).ray_visibility = visibility;
                  payload.state = state;
                  payload.max_transparent_hits = integrate_shadow_max_transparent_hits(nullptr,
                                                                                       state);
                  payload.max_record_isect_t = ray_tmax;
                }
#  endif

                const bool ray_ok = isfinite_safe(ray_P.x) && isfinite_safe(ray_D.x) &&
                                    len_squared(ray_D) != 0.0f && ray_tmin < ray_tmax;
                has_ray = true;
                if (!ray_ok || bvh_root == ENTRYPOINT_SENTINEL) {
                  ray_done = true;
                }
                else {
                  P = ray_P;
                  dir = bvh_clamp_direction(ray_D);
                  idir = bvh_inverse_direction(dir);
                  neg_ood = -P * idir;
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
                  object = OBJECT_NONE;
#  endif
                  stack_ptr = 0;
                  stack_store(0, ENTRYPOINT_SENTINEL);
                  node_addr = bvh_root;
                  ray_done = false;
                }
              }
            }
            if (base + (unsigned int)need_cnt >= (unsigned int)work_size) {
              warp_exhausted = true;
            }
          }
        }
      }

      if (!__any_sync(0xFFFFFFFFu, has_ray)) {
        break;
      }
    }

    if (has_ray && !ray_done) {
      while (node_addr >= 0 && node_addr != ENTRYPOINT_SENTINEL) {
        float dist[4];
        const int traverse_mask = bvh_aligned_node_intersect_fma(
            nullptr, neg_ood, idir, ray_tmin, ray_tmax, node_addr, visibility, dist);
        node_addr = bvh_next_node_sorted_addr_smem<kSmemDepth, kBlockThreads>(
            nullptr, node_addr, dist, traverse_mask, smem_addr, spill_stack, tid, &stack_ptr);
      }

      if (node_addr < 0) {
        const float4 leaf = BVH_FETCH_LEAF(-node_addr - 1);
        int prim_addr = __float_as_int(leaf.x);

#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
        if (prim_addr >= 0)
#  endif
        {
          const int prim_addr2 = __float_as_int(leaf.y);
          node_addr = stack_load(stack_ptr--);

          for (; prim_addr < prim_addr2; prim_addr++) {
            const int base = prim_addr * 3;
            const int4 t0 = BVH_FETCH_TRI(base + 0);
            const int4 t1 = BVH_FETCH_TRI(base + 1);
            const int4 t2 = BVH_FETCH_TRI(base + 2);
            const int prim = t0.w;
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
            const int prim_object = (object == OBJECT_NONE) ? t1.w : object;
#  else
            const int prim_object = t1.w;
#  endif
            if (intersection_skip_self_shadow(ray_self, prim_object, prim)) {
              continue;
            }
#  ifdef __VISIBILITY_FLAG__
            if ((static_cast<uint>(t2.w) & visibility) == 0u) {
              continue;
            }
#  endif
#  ifdef __SHADOW_LINKING__
            if (intersection_skip_shadow_link(nullptr, ray_self, prim_object)) {
              continue;
            }
#  endif
            const float3 tri_a = make_float3(
                __int_as_float(t0.x), __int_as_float(t0.y), __int_as_float(t0.z));
            const float3 tri_b = make_float3(
                __int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z));
            const float3 tri_c = make_float3(
                __int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z));
            Intersection isect ccl_optional_struct_init;
            if (triangle_intersect_packed(&isect,
                                          P,
                                          dir,
                                          ray_tmin,
                                          ray_tmax,
                                          visibility,
                                          prim_object,
                                          prim,
                                          static_cast<uint>(t2.w),
                                          tri_a,
                                          tri_b,
                                          tri_c))
            {
#  if defined(__TRANSPARENT_SHADOWS__) && \
      (!defined(__KERNEL_SPEC_TRANSPARENT_SHADOWS__) || __KERNEL_SPEC_TRANSPARENT_SHADOWS__)
              if (use_transparent) {
                if (!bvh_shadow_all_anyhit_filter<ISECT_TEST_NONE, PRIMITIVE_TRIANGLE>(
                        nullptr, state, payload, ray_self, visibility, isect))
                {
                  ray_done = true;
                  break;
                }
              }
              else
#  endif
              {
                opaque_hit = true;
                ray_done = true;
                break;
              }
            }
          }
        }
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
        else {
          /* Instance push: fetch world shadow ray from state to save 6 hot loop registers. */
          const int inst_object = __ldg(&kernel_data_fetch(prim_object, -prim_addr - 1));
          const int inst_root = __ldg(&kernel_data_fetch(object_node, inst_object));
          if (inst_root != ENTRYPOINT_SENTINEL) {
            object = inst_object;
            const Transform tfm = object_fetch_transform(nullptr, object, OBJECT_INVERSE_TRANSFORM);
            P = transform_point(&tfm, INTEGRATOR_STATE(state, shadow_ray, P));
            dir = bvh_clamp_direction(
                transform_direction(&tfm, INTEGRATOR_STATE(state, shadow_ray, D)));
            idir = bvh_inverse_direction(dir);
            neg_ood = -P * idir;

            ++stack_ptr;
            kernel_assert(stack_ptr < BVH_STACK_SIZE);
            stack_store(stack_ptr, ENTRYPOINT_SENTINEL);
            node_addr = inst_root;
          }
          else {
            node_addr = stack_load(stack_ptr--);
          }
        }
#  endif
      }

      if (!ray_done) {
#  if __KERNEL_SPEC_BVH_HAVE_INSTANCING__
        if (node_addr == ENTRYPOINT_SENTINEL && object != OBJECT_NONE) {
          P = INTEGRATOR_STATE(state, shadow_ray, P);
          dir = bvh_clamp_direction(INTEGRATOR_STATE(state, shadow_ray, D));
          idir = bvh_inverse_direction(dir);
          neg_ood = -P * idir;
          object = OBJECT_NONE;
          node_addr = stack_load(stack_ptr--);
        }
#  endif

        if (node_addr == ENTRYPOINT_SENTINEL) {
          ray_done = true;
        }
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(&g_cuda_bvh4_shadow_blocks_done, 1u) == (unsigned int)gridDim.x - 1u) {
      atomicExch(&g_cuda_bvh4_shadow_cursor, 0u);
      atomicExch(&g_cuda_bvh4_shadow_blocks_done, 0u);
      __threadfence();
    }
  }
}

CCL_NAMESPACE_END

#endif /* defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__) && __CUDA_ARCH__ >= 700 && \
        * defined(__BVH2__) */
