/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

CCL_NAMESPACE_BEGIN

/* Given an array of states, build an array of indices for which the states
 * are active and sorted by a given key. The prefix sum of the number of active
 * states per key must have already been computed.
 *
 * TODO: there may be ways to optimize this to avoid this many atomic ops? */

#include "kernel/device/gpu/block_sizes.h"
#include "util/atomic.h"

ccl_device_inline void gpu_parallel_sort_bucket_pass_impl(const uint num_states,
                                                          const uint partition_size,
                                                          const uint max_shaders,
                                                          const uint queued_kernel,
#if defined(__KERNEL_METAL__) || defined(__KERNEL_ONEAPI__)
                                                          ccl_gpu_shared int *buckets,
#endif
#ifdef __KERNEL_METAL__
                                                          const ushort local_id,
                                                          const ushort local_size,
                                                          const uint grid_id,
#endif
                                                          ccl_global uint8_t *d_queued_kernel,
                                                          ccl_global uint16_t *d_shader_sort_key,
                                                          ccl_global int *partition_key_offsets)
{
#ifndef __KERNEL_METAL__
#  ifndef __KERNEL_ONEAPI__
  extern ccl_gpu_shared int buckets[];
#  endif

  const ushort local_id = ccl_gpu_thread_idx_x;
  const ushort local_size = ccl_gpu_block_dim_x;
  const uint grid_id = ccl_gpu_block_idx_x;
#endif

  /* Zero the bucket sizes. */
  for (uint i = local_id; i < max_shaders; i += local_size) {
    atomic_store_local(&buckets[i], 0);
  }

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (buckets) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Determine bucket sizes within the partitions. */

  const uint partition_start = partition_size * uint(grid_id);
  const uint partition_end = min(num_states, partition_start + partition_size);

  for (int state_index = partition_start + uint(local_id); state_index < partition_end;
       state_index += uint(local_size))
  {
    uint8_t kernel_index = d_queued_kernel[state_index];
    if (kernel_index == queued_kernel) {
      uint key = d_shader_sort_key[state_index];
      if (key >= max_shaders) {
        key %= max_shaders;
      }
#if defined(__KERNEL_CUDA__) && __CUDA_ARCH__ >= 700
      const uint active_mask = __activemask();
      const uint match_mask = __match_any_sync(active_mask, key);
      const uint leader = __ffs(match_mask) - 1;
      if ((threadIdx.x & 31) == leader) {
        atomic_fetch_and_add_uint32_shared(&buckets[key], __popc(match_mask));
      }
#else
      atomic_fetch_and_add_uint32_shared(&buckets[key], 1);
#endif
    }
  }

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (buckets) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Store raw per-shader counts and block total in parallel so Pass 2 can combine sub_blocks
   * belonging to the same logical partition without serial bottleneck. */
#if defined(__KERNEL_CUDA__) && __CUDA_ARCH__ >= 700
  {
    __shared__ int warp_sums[32];
    const uint lane_id = local_id & 31;
    const uint warp_id = local_id >> 5;
    const uint num_warps = local_size >> 5;
    ccl_global int *my_counts = partition_key_offsets + uint(grid_id) * (max_shaders + 1);

    int local_sum = 0;
    for (uint s = local_id; s < max_shaders; s += local_size) {
      const int c = atomic_load_local(&buckets[s]);
      my_counts[s] = c;
      local_sum += c;
    }

    for (int d = 16; d > 0; d >>= 1) {
      local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, d);
    }
    if (lane_id == 0) {
      warp_sums[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
      int total = (lane_id < num_warps) ? warp_sums[lane_id] : 0;
      for (int d = 16; d > 0; d >>= 1) {
        total += __shfl_down_sync(0xFFFFFFFFu, total, d);
      }
      if (lane_id == 0) {
        my_counts[max_shaders] = total;
      }
    }
  }
#else
  if (local_id == 0) {
    int offset = 0;
    for (int i = 0; i < max_shaders; i++) {
      partition_key_offsets[i + uint(grid_id) * (max_shaders + 1)] = offset;
      offset = offset + atomic_load_local(&buckets[i]);
    }

    /* Store the number of active states in this partition. */
    partition_key_offsets[max_shaders + uint(grid_id) * (max_shaders + 1)] = offset;
  }
#endif
}

#ifdef __KERNEL_METAL__

#  define gpu_parallel_sort_bucket_pass(num_states, \
                                        partition_size, \
                                        max_shaders, \
                                        queued_kernel, \
                                        d_queued_kernel, \
                                        d_shader_sort_key, \
                                        partition_key_offsets) \
    gpu_parallel_sort_bucket_pass_impl(num_states, \
                                       partition_size, \
                                       max_shaders, \
                                       queued_kernel, \
                                       (ccl_gpu_shared int *)threadgroup_array, \
                                       metal_local_id, \
                                       metal_local_size, \
                                       metal_grid_id, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets)

#elif defined(__KERNEL_ONEAPI__)

#  define gpu_parallel_sort_bucket_pass(num_states, \
                                        partition_size, \
                                        max_shaders, \
                                        queued_kernel, \
                                        d_queued_kernel, \
                                        d_shader_sort_key, \
                                        partition_key_offsets) \
    gpu_parallel_sort_bucket_pass_impl(num_states, \
                                       partition_size, \
                                       max_shaders, \
                                       queued_kernel, \
                                       (ccl_gpu_shared int *)threadgroup_array, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets)

#else

#  define gpu_parallel_sort_bucket_pass gpu_parallel_sort_bucket_pass_impl

#endif

ccl_device_inline void gpu_parallel_sort_write_pass_impl(const uint num_states,
                                                         const uint partition_size,
                                                         const int num_states_limit,
                                                         ccl_global int *indices,
                                                         const uint max_shaders,
                                                         const uint queued_kernel,
#if defined(__KERNEL_METAL__) || defined(__KERNEL_ONEAPI__)
                                                         ccl_gpu_shared int *local_offset,
#endif
#ifdef __KERNEL_METAL__
                                                         const ushort local_id,
                                                         const ushort local_size,
                                                         const uint grid_id,
#endif
                                                         ccl_global uint8_t *d_queued_kernel,
                                                         ccl_global uint16_t *d_shader_sort_key,
                                                         ccl_global int *partition_key_offsets,
                                                         const int sub_blocks = 1,
                                                         ccl_global int *d_num_queued_paths = nullptr)
{
#ifndef __KERNEL_METAL__
#  ifndef __KERNEL_ONEAPI__
  extern ccl_gpu_shared int local_offset[];
#  endif

  const ushort local_id = ccl_gpu_thread_idx_x;
  const ushort local_size = ccl_gpu_block_dim_x;
  const uint grid_id = ccl_gpu_block_idx_x;
#endif

  /* Calculate each partition's global offset from the prefix sum of the active state counts per
   * partition. */

#if defined(__KERNEL_CUDA__) && __CUDA_ARCH__ >= 700
  {
    __shared__ int warp_sums[33];
    __shared__ int shared_part_offset;
    const uint lane_id = local_id & 31;
    const uint warp_id = local_id >> 5;
    const uint num_warps = local_size >> 5;
    const uint sb = (sub_blocks > 1) ? uint(sub_blocks) : 1u;
    const uint logical_p = grid_id / sb;
    const uint p_start_block = logical_p * sb;
    const uint p_end_block = p_start_block + sb;
    const uint stride = max_shaders + 1;

    /* Sum total active states in all preceding logical partitions in parallel on warp 0. */
    if (warp_id == 0) {
      int sum = 0;
      for (uint b = lane_id; b < p_start_block; b += 32) {
        sum += partition_key_offsets[b * stride + max_shaders];
      }
      for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, d);
      }
      if (lane_id == 0) {
        shared_part_offset = sum;
      }
    }
    __syncthreads();

    const int partition_offset = shared_part_offset;
    int chunk_base = 0;

    for (uint base = 0; base < max_shaders; base += local_size) {
      const uint s = base + local_id;
      int before_me = 0;
      int part_total_s = 0;
      if (s < max_shaders) {
        if (sb == 1u) {
          part_total_s = partition_key_offsets[grid_id * stride + s];
        }
        else {
          for (uint b = p_start_block; b < grid_id; ++b) {
            before_me += partition_key_offsets[b * stride + s];
          }
          part_total_s = before_me;
          for (uint b = grid_id; b < p_end_block; ++b) {
            part_total_s += partition_key_offsets[b * stride + s];
          }
        }
      }

      int scan = part_total_s;
      for (int d = 1; d < 32; d <<= 1) {
        const int n = __shfl_up_sync(0xFFFFFFFFu, scan, d);
        if (lane_id >= d) {
          scan += n;
        }
      }
      const int excl = scan - part_total_s;
      if (lane_id == 31) {
        warp_sums[warp_id] = scan;
      }
      __syncthreads();

      if (warp_id == 0) {
        const int wval = (lane_id < num_warps) ? warp_sums[lane_id] : 0;
        int wsum = wval;
        for (int d = 1; d < 32; d <<= 1) {
          const int n = __shfl_up_sync(0xFFFFFFFFu, wsum, d);
          if (lane_id >= d) {
            wsum += n;
          }
        }
        if (lane_id < num_warps) {
          warp_sums[lane_id] = wsum - wval;
        }
        if (lane_id == num_warps - 1) {
          warp_sums[num_warps] = wsum;
        }
      }
      __syncthreads();

      if (s < max_shaders) {
        atomic_store_local(&local_offset[s],
                           partition_offset + chunk_base + warp_sums[warp_id] + excl + before_me);
      }
      chunk_base += warp_sums[num_warps];
      if (base + local_size < max_shaders) {
        __syncthreads();
      }
    }
    if (d_num_queued_paths != nullptr && grid_id == ccl_gpu_grid_dim_x - 1 && local_id == 0) {
      *d_num_queued_paths = min(partition_offset + chunk_base, num_states_limit);
    }
  }
#else
  (void)sub_blocks;
  (void)d_num_queued_paths;
  int partition_offset = 0;
  for (uint i = 0; i < grid_id; i++) {
    partition_offset += partition_key_offsets[max_shaders + i * (max_shaders + 1)];
  }

  ccl_global int *key_offsets = partition_key_offsets + grid_id * (max_shaders + 1);
  for (uint i = local_id; i < max_shaders; i += local_size) {
    atomic_store_local(&local_offset[i], key_offsets[i] + partition_offset);
  }
#endif

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (local_offset) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Write the sorted active indices. */

  const uint partition_start = partition_size * uint(grid_id);
  const uint partition_end = min(num_states, partition_start + partition_size);

  for (int state_index = partition_start + uint(local_id); state_index < partition_end;
       state_index += uint(local_size))
  {
    uint8_t kernel_index = d_queued_kernel[state_index];
    if (kernel_index == queued_kernel) {
      uint key = d_shader_sort_key[state_index];
      if (key >= max_shaders) {
        key %= max_shaders;
      }
#if defined(__KERNEL_CUDA__) && __CUDA_ARCH__ >= 700
      const uint active_mask = __activemask();
      const uint match_mask = __match_any_sync(active_mask, key);
      const uint lane_id = threadIdx.x & 31;
      const uint leader = __ffs(match_mask) - 1;
      int base_index = 0;
      if (lane_id == leader) {
        base_index = atomic_fetch_and_add_uint32_shared(&local_offset[key], __popc(match_mask));
      }
      const uint rank = __popc(match_mask & ((1u << lane_id) - 1u));
      const int index = __shfl_sync(match_mask, base_index, leader) + rank;
#else
      const int index = atomic_fetch_and_add_uint32_shared(&local_offset[key], 1);
#endif
      if (index < num_states_limit) {
        indices[index] = state_index;
      }
    }
  }
}

#ifdef __KERNEL_METAL__

#  define gpu_parallel_sort_write_pass(num_states, \
                                       partition_size, \
                                       num_states_limit, \
                                       indices, \
                                       max_shaders, \
                                       queued_kernel, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets) \
    gpu_parallel_sort_write_pass_impl(num_states, \
                                      partition_size, \
                                      num_states_limit, \
                                      indices, \
                                      max_shaders, \
                                      queued_kernel, \
                                      (ccl_gpu_shared int *)threadgroup_array, \
                                      metal_local_id, \
                                      metal_local_size, \
                                      metal_grid_id, \
                                      d_queued_kernel, \
                                      d_shader_sort_key, \
                                      partition_key_offsets)

#elif defined(__KERNEL_ONEAPI__)

#  define gpu_parallel_sort_write_pass(num_states, \
                                       partition_size, \
                                       num_states_limit, \
                                       indices, \
                                       max_shaders, \
                                       queued_kernel, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets) \
    gpu_parallel_sort_write_pass_impl(num_states, \
                                      partition_size, \
                                      num_states_limit, \
                                      indices, \
                                      max_shaders, \
                                      queued_kernel, \
                                      (ccl_gpu_shared int *)threadgroup_array, \
                                      d_queued_kernel, \
                                      d_shader_sort_key, \
                                      partition_key_offsets)

#else

#  define gpu_parallel_sort_write_pass gpu_parallel_sort_write_pass_impl

#endif

template<typename GetKeyOp>
__device__ void gpu_parallel_sorted_index_array(const uint state_index,
                                                const uint num_states,
                                                const int num_states_limit,
                                                ccl_global int *indices,
                                                ccl_global int *num_indices,
                                                ccl_global int *key_counter,
                                                ccl_global int *key_prefix_sum,
                                                GetKeyOp get_key_op)
{
  const int key = (state_index < num_states) ? get_key_op(state_index) :
                                               GPU_PARALLEL_SORTED_INDEX_INACTIVE_KEY;

  if (key != GPU_PARALLEL_SORTED_INDEX_INACTIVE_KEY) {
    const uint index = atomic_fetch_and_add_uint32(&key_prefix_sum[key], 1);
    if (index < num_states_limit) {
      /* Assign state index. */
      indices[index] = state_index;
    }
    else {
      /* Can't process this state now, increase the counter again
       * so that it will be handled in another iteration. */
      atomic_fetch_and_add_uint32(&key_counter[key], 1);
    }
  }
}

CCL_NAMESPACE_END
