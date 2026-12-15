/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "kernel/bvh/types.h"
#include "kernel/geom/object.h"
#include "kernel/globals.h"

CCL_NAMESPACE_BEGIN

// TODO(sergey): Look into avoid use of full Transform and use 3x3 matrix and
// 3-vector which might be faster.
ccl_device_forceinline Transform bvh_unaligned_node_fetch_space(KernelGlobals kg,
                                                                const int node_addr,
                                                                const int child)
{
  Transform space;
  const int child_addr = node_addr + child * 3;
  space.x = kernel_data_fetch(bvh_nodes, child_addr + 1);
  space.y = kernel_data_fetch(bvh_nodes, child_addr + 2);
  space.z = kernel_data_fetch(bvh_nodes, child_addr + 3);
  return space;
}

#if defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__)
#  define BVH_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#  define BVH_FMAX(a, b) fmaxf((a), (b))
#  define BVH_FMIN(a, b) fminf((a), (b))
#  define BVH_FETCH_NODE(idx) __ldg(&kernel_data_fetch(bvh_nodes, (idx)))
#  define BVH_FETCH_LEAF(idx) __ldg(&kernel_data_fetch(bvh_leaf_nodes, (idx)))
#  define BVH_FETCH_TRI(idx) __ldg(&kernel_data_fetch(bvh_tris, (idx)))
#else
#  define BVH_FMA(a, b, c) ((a) * (b) + (c))
#  define BVH_FMAX(a, b) max((a), (b))
#  define BVH_FMIN(a, b) min((a), (b))
#  define BVH_FETCH_NODE(idx) kernel_data_fetch(bvh_nodes, (idx))
#  define BVH_FETCH_LEAF(idx) kernel_data_fetch(bvh_leaf_nodes, (idx))
#  define BVH_FETCH_TRI(idx) kernel_data_fetch(bvh_tris, (idx))
#endif

ccl_device_forceinline int bvh_aligned_node_intersect_fma(KernelGlobals kg,
                                                          const float3 neg_ood,
                                                          const float3 idir,
                                                          const float tmin,
                                                          const float tmax,
                                                          const int node_addr,
                                                          const uint visibility,
                                                          float dist[4])
{
  /* Since all aligned BVH4 slots satisfy min <= max and bvh_clamp_direction guarantees finite
   * non-zero idir, indexing near/far planes by the ray direction sign bit eliminates 24 per-node
   * min/max instructions and halves the critical FMNMX dependency chain. */
  const int sx = (int)(__float_as_uint(idir.x) >> 31);
  const int sy = (int)(__float_as_uint(idir.y) >> 31);
  const int sz = (int)(__float_as_uint(idir.z) >> 31);

  float tmin0, tmax0, tmin1, tmax1, tmin2, tmax2, tmin3, tmax3;
  {
    const float4 near_x = BVH_FETCH_NODE(node_addr + 2 + sx);
    const float4 far_x = BVH_FETCH_NODE(node_addr + 3 - sx);
    tmin0 = BVH_FMAX(tmin, BVH_FMA(near_x.x, idir.x, neg_ood.x));
    tmax0 = BVH_FMIN(tmax, BVH_FMA(far_x.x, idir.x, neg_ood.x));
    tmin1 = BVH_FMAX(tmin, BVH_FMA(near_x.y, idir.x, neg_ood.x));
    tmax1 = BVH_FMIN(tmax, BVH_FMA(far_x.y, idir.x, neg_ood.x));
    tmin2 = BVH_FMAX(tmin, BVH_FMA(near_x.z, idir.x, neg_ood.x));
    tmax2 = BVH_FMIN(tmax, BVH_FMA(far_x.z, idir.x, neg_ood.x));
    tmin3 = BVH_FMAX(tmin, BVH_FMA(near_x.w, idir.x, neg_ood.x));
    tmax3 = BVH_FMIN(tmax, BVH_FMA(far_x.w, idir.x, neg_ood.x));
  }

  {
    const float4 near_y = BVH_FETCH_NODE(node_addr + 4 + sy);
    const float4 far_y = BVH_FETCH_NODE(node_addr + 5 - sy);
    tmin0 = BVH_FMAX(tmin0, BVH_FMA(near_y.x, idir.y, neg_ood.y));
    tmax0 = BVH_FMIN(tmax0, BVH_FMA(far_y.x, idir.y, neg_ood.y));
    tmin1 = BVH_FMAX(tmin1, BVH_FMA(near_y.y, idir.y, neg_ood.y));
    tmax1 = BVH_FMIN(tmax1, BVH_FMA(far_y.y, idir.y, neg_ood.y));
    tmin2 = BVH_FMAX(tmin2, BVH_FMA(near_y.z, idir.y, neg_ood.y));
    tmax2 = BVH_FMIN(tmax2, BVH_FMA(far_y.z, idir.y, neg_ood.y));
    tmin3 = BVH_FMAX(tmin3, BVH_FMA(near_y.w, idir.y, neg_ood.y));
    tmax3 = BVH_FMIN(tmax3, BVH_FMA(far_y.w, idir.y, neg_ood.y));
  }

  {
    const float4 near_z = BVH_FETCH_NODE(node_addr + 6 + sz);
    const float4 far_z = BVH_FETCH_NODE(node_addr + 7 - sz);
    tmin0 = BVH_FMAX(tmin0, BVH_FMA(near_z.x, idir.z, neg_ood.z));
    tmax0 = BVH_FMIN(tmax0, BVH_FMA(far_z.x, idir.z, neg_ood.z));
    tmin1 = BVH_FMAX(tmin1, BVH_FMA(near_z.y, idir.z, neg_ood.z));
    tmax1 = BVH_FMIN(tmax1, BVH_FMA(far_z.y, idir.z, neg_ood.z));
    tmin2 = BVH_FMAX(tmin2, BVH_FMA(near_z.z, idir.z, neg_ood.z));
    tmax2 = BVH_FMIN(tmax2, BVH_FMA(far_z.z, idir.z, neg_ood.z));
    tmin3 = BVH_FMAX(tmin3, BVH_FMA(near_z.w, idir.z, neg_ood.z));
    tmax3 = BVH_FMIN(tmax3, BVH_FMA(far_z.w, idir.z, neg_ood.z));
  }

  dist[0] = tmin0;
  dist[1] = tmin1;
  dist[2] = tmin2;
  dist[3] = tmin3;

#ifdef __VISIBILITY_FLAG__
  const float4 vis = BVH_FETCH_NODE(node_addr + 0);
  return (((tmax0 >= tmin0) && (__float_as_uint(vis.x) & visibility)) ? 1 : 0) |
         (((tmax1 >= tmin1) && (__float_as_uint(vis.y) & visibility)) ? 2 : 0) |
         (((tmax2 >= tmin2) && (__float_as_uint(vis.z) & visibility)) ? 4 : 0) |
         (((tmax3 >= tmin3) && (__float_as_uint(vis.w) & visibility)) ? 8 : 0);
#else
  const float4 cidx_f = BVH_FETCH_NODE(node_addr + 1);
  return (((tmax0 >= tmin0) && (__float_as_int(cidx_f.x) != 0)) ? 1 : 0) |
         (((tmax1 >= tmin1) && (__float_as_int(cidx_f.y) != 0)) ? 2 : 0) |
         (((tmax2 >= tmin2) && (__float_as_int(cidx_f.z) != 0)) ? 4 : 0) |
         (((tmax3 >= tmin3) && (__float_as_int(cidx_f.w) != 0)) ? 8 : 0);
#endif
}

#undef BVH_FMA
#undef BVH_FMAX
#undef BVH_FMIN

ccl_device_forceinline int bvh_aligned_node_intersect_vis(KernelGlobals kg,
                                                          const float3 P,
                                                          const float3 idir,
                                                          const float tmin,
                                                          const float tmax,
                                                          const int node_addr,
                                                          const float4 vis,
                                                          const uint visibility,
                                                          float dist[4],
                                                          int4 *cidx_out)
{
  const float4 cidx_f = kernel_data_fetch(bvh_nodes, node_addr + 1);
  *cidx_out = make_int4(__float_as_int(cidx_f.x),
                        __float_as_int(cidx_f.y),
                        __float_as_int(cidx_f.z),
                        __float_as_int(cidx_f.w));

  float4 tmin4 = make_float4(tmin, tmin, tmin, tmin);
  float4 tmax4 = make_float4(tmax, tmax, tmax, tmax);

  {
    const float4 minx = kernel_data_fetch(bvh_nodes, node_addr + 2);
    const float4 maxx = kernel_data_fetch(bvh_nodes, node_addr + 3);
    const float lo0 = (minx.x - P.x) * idir.x;
    const float hi0 = (maxx.x - P.x) * idir.x;
    const float lo1 = (minx.y - P.x) * idir.x;
    const float hi1 = (maxx.y - P.x) * idir.x;
    const float lo2 = (minx.z - P.x) * idir.x;
    const float hi2 = (maxx.z - P.x) * idir.x;
    const float lo3 = (minx.w - P.x) * idir.x;
    const float hi3 = (maxx.w - P.x) * idir.x;
    tmin4.x = max(tmin4.x, min(lo0, hi0));
    tmax4.x = min(tmax4.x, max(lo0, hi0));
    tmin4.y = max(tmin4.y, min(lo1, hi1));
    tmax4.y = min(tmax4.y, max(lo1, hi1));
    tmin4.z = max(tmin4.z, min(lo2, hi2));
    tmax4.z = min(tmax4.z, max(lo2, hi2));
    tmin4.w = max(tmin4.w, min(lo3, hi3));
    tmax4.w = min(tmax4.w, max(lo3, hi3));
  }

  {
    const float4 miny = kernel_data_fetch(bvh_nodes, node_addr + 4);
    const float4 maxy = kernel_data_fetch(bvh_nodes, node_addr + 5);
    const float lo0 = (miny.x - P.y) * idir.y;
    const float hi0 = (maxy.x - P.y) * idir.y;
    const float lo1 = (miny.y - P.y) * idir.y;
    const float hi1 = (maxy.y - P.y) * idir.y;
    const float lo2 = (miny.z - P.y) * idir.y;
    const float hi2 = (maxy.z - P.y) * idir.y;
    const float lo3 = (miny.w - P.y) * idir.y;
    const float hi3 = (maxy.w - P.y) * idir.y;
    tmin4.x = max(tmin4.x, min(lo0, hi0));
    tmax4.x = min(tmax4.x, max(lo0, hi0));
    tmin4.y = max(tmin4.y, min(lo1, hi1));
    tmax4.y = min(tmax4.y, max(lo1, hi1));
    tmin4.z = max(tmin4.z, min(lo2, hi2));
    tmax4.z = min(tmax4.z, max(lo2, hi2));
    tmin4.w = max(tmin4.w, min(lo3, hi3));
    tmax4.w = min(tmax4.w, max(lo3, hi3));
  }

  {
    const float4 minz = kernel_data_fetch(bvh_nodes, node_addr + 6);
    const float4 maxz = kernel_data_fetch(bvh_nodes, node_addr + 7);
    const float lo0 = (minz.x - P.z) * idir.z;
    const float hi0 = (maxz.x - P.z) * idir.z;
    const float lo1 = (minz.y - P.z) * idir.z;
    const float hi1 = (maxz.y - P.z) * idir.z;
    const float lo2 = (minz.z - P.z) * idir.z;
    const float hi2 = (maxz.z - P.z) * idir.z;
    const float lo3 = (minz.w - P.z) * idir.z;
    const float hi3 = (maxz.w - P.z) * idir.z;
    tmin4.x = max(tmin4.x, min(lo0, hi0));
    tmax4.x = min(tmax4.x, max(lo0, hi0));
    tmin4.y = max(tmin4.y, min(lo1, hi1));
    tmax4.y = min(tmax4.y, max(lo1, hi1));
    tmin4.z = max(tmin4.z, min(lo2, hi2));
    tmax4.z = min(tmax4.z, max(lo2, hi2));
    tmin4.w = max(tmin4.w, min(lo3, hi3));
    tmax4.w = min(tmax4.w, max(lo3, hi3));
  }

  dist[0] = tmin4.x;
  dist[1] = tmin4.y;
  dist[2] = tmin4.z;
  dist[3] = tmin4.w;

#ifdef __VISIBILITY_FLAG__
  return (((tmax4.x >= tmin4.x) && (__float_as_uint(vis.x) & visibility)) ? 1 : 0) |
         (((tmax4.y >= tmin4.y) && (__float_as_uint(vis.y) & visibility)) ? 2 : 0) |
         (((tmax4.z >= tmin4.z) && (__float_as_uint(vis.z) & visibility)) ? 4 : 0) |
         (((tmax4.w >= tmin4.w) && (__float_as_uint(vis.w) & visibility)) ? 8 : 0);
#else
  return (((tmax4.x >= tmin4.x) && (cidx_out->x != 0)) ? 1 : 0) |
         (((tmax4.y >= tmin4.y) && (cidx_out->y != 0)) ? 2 : 0) |
         (((tmax4.z >= tmin4.z) && (cidx_out->z != 0)) ? 4 : 0) |
         (((tmax4.w >= tmin4.w) && (cidx_out->w != 0)) ? 8 : 0);
#endif
}

ccl_device_forceinline int bvh_aligned_node_intersect(KernelGlobals kg,
                                                      const float3 P,
                                                      const float3 idir,
                                                      const float tmin,
                                                      const float tmax,
                                                      const int node_addr,
                                                      const uint visibility,
                                                      float dist[4],
                                                      int4 *cidx_out)
{
  const float4 vis = kernel_data_fetch(bvh_nodes, node_addr + 0);
  return bvh_aligned_node_intersect_vis(
      kg, P, idir, tmin, tmax, node_addr, vis, visibility, dist, cidx_out);
}

ccl_device_forceinline bool bvh_unaligned_node_intersect_child(KernelGlobals kg,
                                                               const float3 P,
                                                               const float3 dir,
                                                               const float tmin,
                                                               const float tmax,
                                                               const int node_addr,
                                                               const int child,
                                                               float dist[2])
{
  Transform space = bvh_unaligned_node_fetch_space(kg, node_addr, child);
  float3 aligned_dir = transform_direction(&space, dir);
  float3 aligned_P = transform_point(&space, P);
  float3 nrdir = -bvh_inverse_direction(aligned_dir);
  float3 lower_xyz = aligned_P * nrdir;
  float3 upper_xyz = lower_xyz - nrdir;
  const float near_x = min(lower_xyz.x, upper_xyz.x);
  const float near_y = min(lower_xyz.y, upper_xyz.y);
  const float near_z = min(lower_xyz.z, upper_xyz.z);
  const float far_x = max(lower_xyz.x, upper_xyz.x);
  const float far_y = max(lower_xyz.y, upper_xyz.y);
  const float far_z = max(lower_xyz.z, upper_xyz.z);
  const float tnear = max4(tmin, near_x, near_y, near_z);
  const float tfar = min4(tmax, far_x, far_y, far_z);
  *dist = tnear;
  return tnear <= tfar;
}

ccl_device_forceinline int bvh_unaligned_node_intersect(KernelGlobals kg,
                                                        const float3 P,
                                                        const float3 dir,
                                                        const float tmin,
                                                        const float tmax,
                                                        const int node_addr,
                                                        const uint visibility,
                                                        float dist[2])
{
  int mask = 0;
#ifdef __VISIBILITY_FLAG__
  float4 cnodes = kernel_data_fetch(bvh_nodes, node_addr + 0);
#endif
  if (bvh_unaligned_node_intersect_child(kg, P, dir, tmin, tmax, node_addr, 0, &dist[0])) {
#ifdef __VISIBILITY_FLAG__
    if ((__float_as_uint(cnodes.x) & visibility))
#endif
    {
      mask |= 1;
    }
  }
  if (bvh_unaligned_node_intersect_child(kg, P, dir, tmin, tmax, node_addr, 1, &dist[1])) {
#ifdef __VISIBILITY_FLAG__
    if ((__float_as_uint(cnodes.y) & visibility))
#endif
    {
      mask |= 2;
    }
  }
  return mask;
}

ccl_device_forceinline int bvh_node_intersect(KernelGlobals kg,
                                              const float3 P,
                                              const float3 dir,
                                              const float3 idir,
                                              const float tmin,
                                              const float tmax,
                                              const int node_addr,
                                              const uint visibility,
                                              float dist[4],
                                              int4 *cidx_out)
{
  const float4 node = kernel_data_fetch(bvh_nodes, node_addr);
  if (__float_as_uint(node.x) & PATH_RAY_VISIBILITY_NODE_UNALIGNED) {
    *cidx_out = make_int4(__float_as_int(node.z), __float_as_int(node.w), 0, 0);
    dist[2] = 0.0f;
    dist[3] = 0.0f;
    return bvh_unaligned_node_intersect(kg, P, dir, tmin, tmax, node_addr, visibility, dist);
  }
  return bvh_aligned_node_intersect_vis(
      kg, P, idir, tmin, tmax, node_addr, node, visibility, dist, cidx_out);
}

#define BVH4_ORDER_CHILDREN() \
  const float inf_dist = __int_as_float(0x7f800000); \
  int c0 = (mask & 1) ? cidx.x : ENTRYPOINT_SENTINEL; \
  int c1 = (mask & 2) ? cidx.y : ENTRYPOINT_SENTINEL; \
  int c2 = (mask & 4) ? cidx.z : ENTRYPOINT_SENTINEL; \
  int c3 = (mask & 8) ? cidx.w : ENTRYPOINT_SENTINEL; \
  float d0 = (mask & 1) ? dist[0] : inf_dist; \
  float d1 = (mask & 2) ? dist[1] : inf_dist; \
  float d2 = (mask & 4) ? dist[2] : inf_dist; \
  float d3 = (mask & 8) ? dist[3] : inf_dist; \
  BVH4_SWAP_IF(d0, c0, d2, c2); \
  BVH4_SWAP_IF(d1, c1, d3, c3); \
  BVH4_SWAP_IF(d0, c0, d1, c1); \
  BVH4_SWAP_IF(d2, c2, d3, c3); \
  BVH4_SWAP_IF(d1, c1, d2, c2);

#define BVH4_SWAP_IF(da, ca, db, cb) \
  if ((ca) == ENTRYPOINT_SENTINEL ? ((cb) != ENTRYPOINT_SENTINEL) : \
                                    ((cb) != ENTRYPOINT_SENTINEL && (db) < (da))) \
  { \
    const float td = (da); \
    (da) = (db); \
    (db) = td; \
    const int tc = (ca); \
    (ca) = (cb); \
    (cb) = tc; \
  }

struct alignas(8) BVHDistStackEntry {
  int addr;
  float dist;
};

template<typename StackEntry>
ccl_device_forceinline int bvh_next_node_dist(const int4 cidx,
                                              const float dist[4],
                                              const int mask,
                                              const float tmax,
                                              StackEntry *ccl_restrict stack,
                                              int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    int sp = *stack_ptr;
    StackEntry popped;
    do {
      popped = stack[sp--];
    } while (popped.dist > tmax);
    *stack_ptr = sp;
    return popped.addr;
  }
  if ((mask & (mask - 1)) == 0) {
    return (mask == 1) ? cidx.x : (mask == 2) ? cidx.y : (mask == 4) ? cidx.z : cidx.w;
  }

  BVH4_ORDER_CHILDREN()

  int sp = *stack_ptr;
  if (c3 != ENTRYPOINT_SENTINEL) {
    stack[++sp] = {c3, d3};
  }
  if (c2 != ENTRYPOINT_SENTINEL) {
    stack[++sp] = {c2, d2};
  }
  stack[++sp] = {c1, d1};
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return c0;
}

template<typename StackEntry>
ccl_device_forceinline int bvh_next_node_dist_addr(KernelGlobals kg,
                                                   const int node_addr,
                                                   const float dist[4],
                                                   const int mask,
                                                   const float tmax,
                                                   StackEntry *ccl_restrict stack,
                                                   int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    int sp = *stack_ptr;
    StackEntry popped;
    do {
      popped = stack[sp--];
    } while (popped.dist > tmax);
    *stack_ptr = sp;
    return popped.addr;
  }

  const float4 cidx_f = BVH_FETCH_NODE(node_addr + 1);
  if ((mask & (mask - 1)) == 0) {
    return (mask == 1) ? __float_as_int(cidx_f.x) :
           (mask == 2) ? __float_as_int(cidx_f.y) :
           (mask == 4) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
  }
  const int4 cidx = make_int4(__float_as_int(cidx_f.x),
                              __float_as_int(cidx_f.y),
                              __float_as_int(cidx_f.z),
                              __float_as_int(cidx_f.w));

  BVH4_ORDER_CHILDREN()

  int sp = *stack_ptr;
  if (c3 != ENTRYPOINT_SENTINEL) {
    stack[++sp] = {c3, d3};
  }
  if (c2 != ENTRYPOINT_SENTINEL) {
    stack[++sp] = {c2, d2};
  }
  stack[++sp] = {c1, d1};
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return c0;
}

#if defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__) && __CUDA_ARCH__ >= 700
template<int kSmemDepth, int kBlockThreads>
ccl_device_forceinline int bvh_next_node_dist_addr_smem(
    KernelGlobals kg,
    const int node_addr,
    const float dist[4],
    const int mask,
    const float tmax,
    int (*ccl_restrict smem_addr)[kBlockThreads],
    float (*ccl_restrict smem_dist)[kBlockThreads],
    BVHDistStackEntry *ccl_restrict spill_stack,
    const int tid,
    int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    int sp = *stack_ptr;
    int addr;
    float d;
    do {
      if (sp < kSmemDepth) {
        addr = smem_addr[sp][tid];
        d = smem_dist[sp][tid];
      }
      else {
        const BVHDistStackEntry e = spill_stack[sp - kSmemDepth];
        addr = e.addr;
        d = e.dist;
      }
      --sp;
    } while (d > tmax);
    *stack_ptr = sp;
    return addr;
  }

#define BVH4_SWAP_FINITE_IF(da, ca, db, cb) \
  if ((db) < (da)) { \
    const float td = (da); \
    (da) = (db); \
    (db) = td; \
    const int tc = (ca); \
    (ca) = (cb); \
    (cb) = tc; \
  }

  const float4 cidx_f = BVH_FETCH_NODE(node_addr + 1);
  const int rem = mask & (mask - 1);
  if (rem == 0) {
    return (mask == 1) ? __float_as_int(cidx_f.x) :
           (mask == 2) ? __float_as_int(cidx_f.y) :
           (mask == 4) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
  }
  if ((rem & (rem - 1)) == 0) {
    /* 2-hit fast path (~70% of multi-hit BVH4 nodes): 1 compare/swap + 1 push, register-only. */
    const int i0 = __ffs(mask) - 1;
    const int i1 = __ffs(rem) - 1;
    int c0 = (i0 == 0) ? __float_as_int(cidx_f.x) :
             (i0 == 1) ? __float_as_int(cidx_f.y) :
                         __float_as_int(cidx_f.z);
    int c1 = (i1 == 1) ? __float_as_int(cidx_f.y) :
             (i1 == 2) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
    float d0 = (i0 == 0) ? dist[0] : (i0 == 1) ? dist[1] : dist[2];
    float d1 = (i1 == 1) ? dist[1] : (i1 == 2) ? dist[2] : dist[3];
    BVH4_SWAP_FINITE_IF(d0, c0, d1, c1);
    const int sp = *stack_ptr + 1;
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = c1;
      smem_dist[sp][tid] = d1;
    }
    else {
      spill_stack[sp - kSmemDepth] = {c1, d1};
    }
    kernel_assert(sp < BVH_STACK_SIZE);
    *stack_ptr = sp;
    return c0;
  }

  /* 3- or 4-hit path: all hit distances are finite (<= FLT_MAX < +inf), missed slot is +inf. */
  const float inf_dist = __int_as_float(0x7f800000);
  int c0 = __float_as_int(cidx_f.x);
  int c1 = __float_as_int(cidx_f.y);
  int c2 = __float_as_int(cidx_f.z);
  int c3 = __float_as_int(cidx_f.w);
  float d0 = (mask & 1) ? dist[0] : inf_dist;
  float d1 = (mask & 2) ? dist[1] : inf_dist;
  float d2 = (mask & 4) ? dist[2] : inf_dist;
  float d3 = (mask & 8) ? dist[3] : inf_dist;
  BVH4_SWAP_FINITE_IF(d0, c0, d2, c2);
  BVH4_SWAP_FINITE_IF(d1, c1, d3, c3);
  BVH4_SWAP_FINITE_IF(d0, c0, d1, c1);
  BVH4_SWAP_FINITE_IF(d2, c2, d3, c3);
  BVH4_SWAP_FINITE_IF(d1, c1, d2, c2);

  int sp = *stack_ptr;
  auto push_entry = [&](const int addr, const float d) {
    ++sp;
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = addr;
      smem_dist[sp][tid] = d;
    }
    else {
      spill_stack[sp - kSmemDepth] = {addr, d};
    }
  };
  if (mask == 15) {
    push_entry(c3, d3);
  }
  push_entry(c2, d2);
  push_entry(c1, d1);
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return c0;
}

template<int kSmemDepth, int kBlockThreads>
ccl_device_forceinline int bvh_next_node_sorted_addr_smem(
    KernelGlobals kg,
    const int node_addr,
    const float dist[4],
    const int mask,
    int (*ccl_restrict smem_addr)[kBlockThreads],
    int *ccl_restrict spill_stack,
    const int tid,
    int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    const int sp = *stack_ptr;
    const int addr = (sp < kSmemDepth) ? smem_addr[sp][tid] : spill_stack[sp - kSmemDepth];
    *stack_ptr = sp - 1;
    return addr;
  }

  const float4 cidx_f = BVH_FETCH_NODE(node_addr + 1);
  const int rem = mask & (mask - 1);
  if (rem == 0) {
    return (mask == 1) ? __float_as_int(cidx_f.x) :
           (mask == 2) ? __float_as_int(cidx_f.y) :
           (mask == 4) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
  }
  if ((rem & (rem - 1)) == 0) {
    const int i0 = __ffs(mask) - 1;
    const int i1 = __ffs(rem) - 1;
    int c0 = (i0 == 0) ? __float_as_int(cidx_f.x) :
             (i0 == 1) ? __float_as_int(cidx_f.y) :
                         __float_as_int(cidx_f.z);
    int c1 = (i1 == 1) ? __float_as_int(cidx_f.y) :
             (i1 == 2) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
    const float d0 = (i0 == 0) ? dist[0] : (i0 == 1) ? dist[1] : dist[2];
    const float d1 = (i1 == 1) ? dist[1] : (i1 == 2) ? dist[2] : dist[3];
    if (d1 < d0) {
      const int tc = c0;
      c0 = c1;
      c1 = tc;
    }
    const int sp = *stack_ptr + 1;
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = c1;
    }
    else {
      spill_stack[sp - kSmemDepth] = c1;
    }
    kernel_assert(sp < BVH_STACK_SIZE);
    *stack_ptr = sp;
    return c0;
  }

  const float inf_dist = __int_as_float(0x7f800000);
  int c0 = __float_as_int(cidx_f.x);
  int c1 = __float_as_int(cidx_f.y);
  int c2 = __float_as_int(cidx_f.z);
  int c3 = __float_as_int(cidx_f.w);
  float d0 = (mask & 1) ? dist[0] : inf_dist;
  float d1 = (mask & 2) ? dist[1] : inf_dist;
  float d2 = (mask & 4) ? dist[2] : inf_dist;
  float d3 = (mask & 8) ? dist[3] : inf_dist;
  BVH4_SWAP_FINITE_IF(d0, c0, d2, c2);
  BVH4_SWAP_FINITE_IF(d1, c1, d3, c3);
  BVH4_SWAP_FINITE_IF(d0, c0, d1, c1);
  BVH4_SWAP_FINITE_IF(d2, c2, d3, c3);
  BVH4_SWAP_FINITE_IF(d1, c1, d2, c2);
#undef BVH4_SWAP_FINITE_IF

  int sp = *stack_ptr;
  auto push_addr = [&](const int addr) {
    ++sp;
    if (sp < kSmemDepth) {
      smem_addr[sp][tid] = addr;
    }
    else {
      spill_stack[sp - kSmemDepth] = addr;
    }
  };
  if (mask == 15) {
    push_addr(c3);
  }
  push_addr(c2);
  push_addr(c1);
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return c0;
}
#endif

ccl_device_forceinline int bvh_next_node(const int4 cidx,
                                         const int mask,
                                         int *ccl_restrict stack,
                                         int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    const int addr = stack[*stack_ptr];
    --(*stack_ptr);
    return addr;
  }
  if ((mask & (mask - 1)) == 0) {
    return (mask == 1) ? cidx.x : (mask == 2) ? cidx.y : (mask == 4) ? cidx.z : cidx.w;
  }

  const int first = (mask & 1) ? 0 : (mask & 2) ? 1 : 2;
  int sp = *stack_ptr;
  if (mask & 8) {
    stack[++sp] = cidx.w;
  }
  if ((mask & 4) && first != 2) {
    stack[++sp] = cidx.z;
  }
  if ((mask & 2) && first != 1) {
    stack[++sp] = cidx.y;
  }
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return (first == 0) ? cidx.x : (first == 1) ? cidx.y : cidx.z;
}

ccl_device_forceinline int bvh_next_node_addr(KernelGlobals kg,
                                              const int node_addr,
                                              const int mask,
                                              int *ccl_restrict stack,
                                              int *ccl_restrict stack_ptr)
{
  if (mask == 0) {
    const int addr = stack[*stack_ptr];
    --(*stack_ptr);
    return addr;
  }
  const float4 cidx_f = BVH_FETCH_NODE(node_addr + 1);
  if ((mask & (mask - 1)) == 0) {
    return (mask == 1) ? __float_as_int(cidx_f.x) :
           (mask == 2) ? __float_as_int(cidx_f.y) :
           (mask == 4) ? __float_as_int(cidx_f.z) :
                         __float_as_int(cidx_f.w);
  }
  const int4 cidx = make_int4(__float_as_int(cidx_f.x),
                              __float_as_int(cidx_f.y),
                              __float_as_int(cidx_f.z),
                              __float_as_int(cidx_f.w));
  const int first = (mask & 1) ? 0 : (mask & 2) ? 1 : 2;
  int sp = *stack_ptr;
  if (mask & 8) {
    stack[++sp] = cidx.w;
  }
  if ((mask & 4) && first != 2) {
    stack[++sp] = cidx.z;
  }
  if ((mask & 2) && first != 1) {
    stack[++sp] = cidx.y;
  }
  kernel_assert(sp < BVH_STACK_SIZE);
  *stack_ptr = sp;
  return (first == 0) ? cidx.x : (first == 1) ? cidx.y : cidx.z;
}

#undef BVH4_ORDER_CHILDREN
#undef BVH4_SWAP_IF

CCL_NAMESPACE_END
