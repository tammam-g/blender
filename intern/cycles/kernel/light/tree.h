/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* This code implements a modified version of the paper [Importance Sampling of Many Lights with
 * Adaptive Tree Splitting](https://fpsunflower.github.io/ckulla/data/many-lights-hpg2018.pdf)
 * by Alejandro Conty Estevez and Christopher Kulla.
 * The original paper traverses both children when the variance of a node is too high (called
 * splitting). However, Cycles does not support multiple lights per shading point. Therefore, we
 * adjust the importance computation: instead of using a conservative measure (i.e., the maximal
 * possible contribution a node could make to a shading point) as in the paper, we additionally
 * compute the minimal possible contribution and choose uniformly between these two measures. Also,
 * support for distant lights is added, which is not included in the paper.
 */

#pragma once

#include "kernel/light/area.h"
#include "kernel/light/background.h"
#include "kernel/light/common.h"
#include "kernel/light/point.h"
#include "kernel/light/spot.h"
#include "kernel/light/sun.h"
#include "kernel/light/triangle.h"

#include "util/math_fast.h"

CCL_NAMESPACE_BEGIN

#ifndef CUDA_SPEC_LIGHT_TYPE_ACTIVE
#  ifdef __KERNEL_SPEC_LIGHT_TYPE_MASK__
#    define CUDA_SPEC_LIGHT_TYPE_ACTIVE(t) ((((__KERNEL_SPEC_LIGHT_TYPE_MASK__) >> (uint)(t)) & 1u) != 0u)
#  else
#    define CUDA_SPEC_LIGHT_TYPE_ACTIVE(t) (true)
#  endif
#endif

#ifndef CUDA_SPEC_HAS_MESH_LIGHTS
#  ifdef __KERNEL_SPEC_HAS_MESH_LIGHTS__
#    define CUDA_SPEC_HAS_MESH_LIGHTS ((__KERNEL_SPEC_HAS_MESH_LIGHTS__) != 0)
#  else
#    define CUDA_SPEC_HAS_MESH_LIGHTS (true)
#  endif
#endif

#ifndef CUDA_SPEC_HAS_STD_LIGHTS
#  ifdef __KERNEL_SPEC_HAS_STD_LIGHTS__
#    define CUDA_SPEC_HAS_STD_LIGHTS ((__KERNEL_SPEC_HAS_STD_LIGHTS__) != 0)
#  else
#    define CUDA_SPEC_HAS_STD_LIGHTS (true)
#  endif
#endif

#ifdef __KERNEL_SPEC_HAS_LIGHT_TREE_MESH__
#  define CUDA_SPEC_HAS_LIGHT_TREE_MESH ((__KERNEL_SPEC_HAS_LIGHT_TREE_MESH__) != 0)
#else
#  define CUDA_SPEC_HAS_LIGHT_TREE_MESH (true)
#endif

#ifdef __KERNEL_SPEC_HAS_LIGHT_TREE_DISTANT__
#  define CUDA_SPEC_HAS_LIGHT_TREE_DISTANT ((__KERNEL_SPEC_HAS_LIGHT_TREE_DISTANT__) != 0)
#else
#  define CUDA_SPEC_HAS_LIGHT_TREE_DISTANT (true)
#endif

struct LightTreeNodeMeta {
  LightTreeNodeType type;
  int num_emitters;
  int child0; /* leaf.first_emitter / inner.left_child / instance.reference */
  int child1; /* inner.right_child */
};

ccl_device_forceinline LightTreeNodeMeta
light_tree_load_node_meta(const ccl_global KernelLightTreeNode *knode)
{
  LightTreeNodeMeta meta;
#ifdef __KERNEL_CUDA__
#  ifndef __CUDACC_RTC__
  static_assert(sizeof(KernelLightTreeNode) == 80, "Expected 80-byte KernelLightTreeNode");
  static_assert(offsetof(KernelLightTreeNode, bbox) == 0, "Unexpected bbox offset");
  static_assert(offsetof(KernelLightTreeNode, bcone) == 24, "Unexpected bcone offset");
  static_assert(offsetof(KernelLightTreeNode, energy) == 44, "Unexpected energy offset");
  static_assert(offsetof(KernelLightTreeNode, type) == 48, "Unexpected type offset");
  static_assert(offsetof(KernelLightTreeNode, num_emitters) == 52, "Unexpected num_emitters offset");
  static_assert(offsetof(KernelLightTreeNode, inner) == 56, "Unexpected inner offset");
  static_assert(offsetof(KernelLightTreeNode, bit_trail) == 64, "Unexpected bit_trail offset");
  static_assert(offsetof(KernelLightTreeNode, bit_skip) == 68, "Unexpected bit_skip offset");
#  endif
  const uint4 w3 = __ldg(reinterpret_cast<const ccl_global uint4 *>(knode) + 3);
  meta.type = (LightTreeNodeType)(w3.x & 0xffu);
  meta.num_emitters = (int)w3.y;
  meta.child0 = (int)w3.z;
  meta.child1 = (int)w3.w;
#else
  meta.type = knode->type;
  meta.num_emitters = knode->num_emitters;
  if (knode->type >= LIGHT_TREE_LEAF) {
    meta.child0 = knode->leaf.first_emitter;
    meta.child1 = 0;
  }
  else if (knode->type == LIGHT_TREE_INSTANCE) {
    meta.child0 = knode->instance.reference;
    meta.child1 = 0;
  }
  else {
    meta.child0 = knode->inner.left_child;
    meta.child1 = knode->inner.right_child;
  }
#endif
  return meta;
}

ccl_device_forceinline bool light_tree_is_leaf_type(const LightTreeNodeType type)
{
  /* The distant node is also considered a leaf node. */
  return type >= LIGHT_TREE_LEAF;
}

struct LightTreeEmitterData {
  float theta_o;
  float theta_e;
  float energy;
  int id;      /* triangle.id / light.id / mesh.object_id */
  int payload; /* triangle.emission_sampling / mesh.node_id */
  int object_id;
  int bit_trail;
};

ccl_device_forceinline LightTreeEmitterData
light_tree_load_emitter(const ccl_global KernelLightTreeEmitter *kemitter)
{
  LightTreeEmitterData em;
#ifdef __KERNEL_CUDA__
#  ifndef __CUDACC_RTC__
  static_assert(sizeof(KernelLightTreeEmitter) == 32, "Expected 32-byte KernelLightTreeEmitter");
  static_assert(offsetof(KernelLightTreeEmitter, theta_o) == 0, "Unexpected theta_o offset");
  static_assert(offsetof(KernelLightTreeEmitter, theta_e) == 4, "Unexpected theta_e offset");
  static_assert(offsetof(KernelLightTreeEmitter, energy) == 8, "Unexpected energy offset");
  static_assert(offsetof(KernelLightTreeEmitter, light) == 12, "Unexpected light offset");
  static_assert(offsetof(KernelLightTreeEmitter, object_id) == 20, "Unexpected object_id offset");
  static_assert(offsetof(KernelLightTreeEmitter, bit_trail) == 28, "Unexpected bit_trail offset");
#  endif
  const ccl_global uint4 *p = reinterpret_cast<const ccl_global uint4 *>(kemitter);
  const uint4 w0 = __ldg(p);
  const uint4 w1 = __ldg(p + 1);
  em.theta_o = __uint_as_float(w0.x);
  em.theta_e = __uint_as_float(w0.y);
  em.energy = __uint_as_float(w0.z);
  em.id = (int)w0.w;
  em.payload = (int)w1.x;
  em.object_id = (int)w1.y;
  em.bit_trail = (int)w1.w;
#else
  em.theta_o = kemitter->theta_o;
  em.theta_e = kemitter->theta_e;
  em.energy = kemitter->energy;
  em.object_id = kemitter->object_id;
  em.bit_trail = kemitter->bit_trail;
  if (kemitter->light.id < 0) {
    em.id = kemitter->light.id;
    em.payload = 0;
  }
  else if (kemitter->object_id == OBJECT_NONE) {
    em.id = kemitter->mesh.object_id;
    em.payload = kemitter->mesh.node_id;
  }
  else {
    em.id = kemitter->triangle.id;
    em.payload = (int)kemitter->triangle.emission_sampling;
  }
#endif
  return em;
}

ccl_device_forceinline void light_tree_load_light_type_co(const ccl_global KernelLight *klight,
                                                          ccl_private int &type,
                                                          ccl_private float3 &co)
{
#ifdef __KERNEL_CUDA__
#  ifndef __CUDACC_RTC__
  static_assert(offsetof(KernelLight, type) == 0 && offsetof(KernelLight, co) == 4,
                "Expected KernelLight type+co in first 16 bytes");
#  endif
  const uint4 w0 = __ldg(reinterpret_cast<const ccl_global uint4 *>(klight));
  type = (int)w0.x;
  co = make_float3(__uint_as_float(w0.y), __uint_as_float(w0.z), __uint_as_float(w0.w));
#else
  type = klight->type;
  co = klight->co;
#endif
}

/* Cosine of the angle subtended by the smallest enclosing sphere of the node bounding box. */
ccl_device float light_tree_cos_bound_subtended_angle(const KernelBoundingBox bbox,
                                                      const float3 centroid,
                                                      const float3 P)
{
  const float distance_to_center_sq = len_squared(P - centroid);
  const float radius_sq = len_squared(bbox.max - centroid);

  /* If P is inside the bounding sphere, `theta_u` covers the whole sphere and return -1.0
   * Otherwise compute cos(theta_u) by substituting our values into the cos_from_sin() formula on
   * the basis that `sin(theta_u) = radius / distance_to_center`. */
  return (distance_to_center_sq <= radius_sq) ?
             -1.0f :
             safe_sqrtf(1.0f - (radius_sq / distance_to_center_sq));
}

/* Compute vector v as in Fig .8. P_v is the corresponding point along the ray. */
ccl_device float3 compute_v(
    const float3 centroid, const float3 P, const float3 D, const float3 bcone_axis, const float t)
{
  const float3 unnormalized_v0 = P - centroid;
  const float3 unnormalized_v1 = unnormalized_v0 + D * fminf(t, 1e12f);
  const float3 v0 = normalize(unnormalized_v0);
  const float3 v1 = normalize(unnormalized_v1);

  const float3 o0 = v0;
  float3 o1;
  float3 o2;
  make_orthonormals_tangent(o0, v1, &o1, &o2);

  const float dot_o0_a = dot(o0, bcone_axis);
  const float dot_o1_a = dot(o1, bcone_axis);
  const float inv_len = inversesqrtf(sqr(dot_o0_a) + sqr(dot_o1_a));
  const float cos_phi0 = dot_o0_a * inv_len;

  return (dot_o1_a < 0 || dot(v0, v1) > cos_phi0) ? (dot_o0_a > dot(v1, bcone_axis) ? v0 : v1) :
                                                    cos_phi0 * o0 + dot_o1_a * inv_len * o1;
}

ccl_device_inline bool is_light(const ccl_global KernelLightTreeEmitter *kemitter)
{
  return kemitter->light.id < 0;
}

ccl_device_inline bool is_mesh(const ccl_global KernelLightTreeEmitter *kemitter)
{
  return !is_light(kemitter) && kemitter->object_id == OBJECT_NONE;
}

ccl_device_inline bool is_triangle(const ccl_global KernelLightTreeEmitter *kemitter)
{
  return !is_light(kemitter) && kemitter->object_id != OBJECT_NONE;
}

ccl_device_inline bool is_leaf(const ccl_global KernelLightTreeNode *knode)
{
  /* The distant node is also considered o leaf node. */
  return knode->type >= LIGHT_TREE_LEAF;
}

template<bool in_volume_segment>
ccl_device void light_tree_to_local_space(KernelGlobals kg,
                                          const int object_id,
                                          ccl_private float3 &P,
                                          ccl_private float3 &N_or_D,
                                          ccl_private float &t)
{
  const uint object_flag = kernel_data_fetch(object_flag, object_id);
  if (!(object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
#ifdef __OBJECT_MOTION__
    Transform itfm;
    object_fetch_transform_motion_test(kg, object_id, 0.5f, &itfm);
#else
    const Transform itfm = object_fetch_transform(kg, object_id, OBJECT_INVERSE_TRANSFORM);
#endif
    P = transform_point(&itfm, P);
    if (in_volume_segment) {
      /* Transform direction. */
      const float3 D_local = transform_direction(&itfm, N_or_D);
      float scale;
      N_or_D = normalize_len(D_local, &scale);

      t *= scale;
    }
    else if (!is_zero(N_or_D)) {
      /* Transform normal. */
      const Transform tfm = object_fetch_transform(kg, object_id, OBJECT_TRANSFORM);
      N_or_D = normalize(transform_direction_transposed(&tfm, N_or_D));
    }
  }
}

/* This is the general function for calculating the importance of either a cluster or an emitter.
 * Both of the specialized functions obtain the necessary data before calling this function. */
template<bool in_volume_segment>
ccl_device void light_tree_importance(const float3 N_or_D,
                                      const bool has_transmission,
                                      const float3 point_to_centroid,
                                      const float cos_theta_u,
                                      const KernelBoundingCone bcone,
                                      const float max_distance,
                                      const float min_distance,
                                      const float energy,
                                      const float theta_d,
                                      ccl_private float &max_importance,
                                      ccl_private float &min_importance)
{
  max_importance = 0.0f;
  min_importance = 0.0f;

  const float sin_theta_u = sin_from_cos(cos_theta_u);

  /* cos(theta_i') in the paper, omitted for volume. */
  float cos_min_incidence_angle = 1.0f;
  float cos_max_incidence_angle = 1.0f;

  if (!in_volume_segment) {
    const float3 N = N_or_D;
    const float cos_theta_i = has_transmission ? fabsf(dot(point_to_centroid, N)) :
                                                 dot(point_to_centroid, N);
    const float sin_theta_i = sin_from_cos(cos_theta_i);

    /* cos_min_incidence_angle = cos(max{theta_i - theta_u, 0}) = cos(theta_i') in the paper */
    cos_min_incidence_angle = cos_theta_i >= cos_theta_u ?
                                  1.0f :
                                  cos_theta_i * cos_theta_u + sin_theta_i * sin_theta_u;

    /* If the node is guaranteed to be behind the surface we're sampling, and the surface is
     * opaque, then we can give the node an importance of 0 as it contributes nothing to the
     * surface. This is more accurate than the bbox test if we are calculating the importance of
     * an emitter with radius. */
    if (!has_transmission && cos_min_incidence_angle < 0) {
      return;
    }

    /* cos_max_incidence_angle = cos(min{theta_i + theta_u, pi}) */
    cos_max_incidence_angle = fmaxf(cos_theta_i * cos_theta_u - sin_theta_i * sin_theta_u, 0.0f);
  }

  float cos_theta;
  float sin_theta;
  if (isequal(bcone.axis, -point_to_centroid)) {
    /* When `bcone.axis == -point_to_centroid`, dot(bcone.axis, -point_to_centroid) doesn't always
     * return 1 due to floating point precision issues. We account for that case here. */
    cos_theta = 1.0f;
    sin_theta = 0.0f;
  }
  else {
    cos_theta = dot(bcone.axis, -point_to_centroid);
    sin_theta = sin_from_cos(cos_theta);
  }

  /* cos(theta - theta_u) */
  const float cos_theta_minus_theta_u = cos_theta * cos_theta_u + sin_theta * sin_theta_u;

  float cos_theta_o;
  float sin_theta_o;
  fast_sincosf(bcone.theta_o, &sin_theta_o, &cos_theta_o);
  float cos_theta_e;
  float sin_theta_e;
  fast_sincosf(bcone.theta_e, &sin_theta_e, &cos_theta_e);
  const float cos_theta_o_plus_e = cos_theta_o * cos_theta_e - sin_theta_o * sin_theta_e;

  /* Minimum angle an emitter's axis would form with the direction to the shading point,
   * cos(theta') in the paper. */
  float cos_min_outgoing_angle;
  if ((cos_theta >= cos_theta_u) || (cos_theta_minus_theta_u >= cos_theta_o)) {
    /* theta - theta_o - theta_u <= 0 */
    kernel_assert((fast_acosf(cos_theta) - bcone.theta_o - fast_acosf(cos_theta_u)) < 1e-3f);
    cos_min_outgoing_angle = 1.0f;
  }
  else if ((bcone.theta_o + bcone.theta_e > M_PI_F) ||
           (cos_theta_minus_theta_u > cos_theta_o_plus_e))
  {
    /* theta' = theta - theta_o - theta_u < theta_e */
    kernel_assert(
        (fast_acosf(cos_theta) - bcone.theta_o - fast_acosf(cos_theta_u) - bcone.theta_e) < 5e-4f);
    const float sin_theta_minus_theta_u = sin_from_cos(cos_theta_minus_theta_u);
    cos_min_outgoing_angle = cos_theta_minus_theta_u * cos_theta_o +
                             sin_theta_minus_theta_u * sin_theta_o;
  }
  else {
    /* Cluster is invisible. */
    return;
  }

  /* TODO: find a good approximation for f_a. */
  const float f_a = 1.0f;
  /* Use `(theta_b - theta_a) / d` for volume, see Eq. (4) in the paper. */
  max_importance = fabsf(f_a * cos_min_incidence_angle * energy * cos_min_outgoing_angle *
                         (in_volume_segment ? theta_d / min_distance : 1.0f / sqr(min_distance)));

  /* TODO: compute proper min importance for volume. */
  if (in_volume_segment) {
    min_importance = 0.0f;
    return;
  }

  /* cos(theta + theta_o + theta_u) if theta + theta_o + theta_u < theta_e, 0 otherwise */
  float cos_max_outgoing_angle;
  const float cos_theta_plus_theta_u = cos_theta * cos_theta_u - sin_theta * sin_theta_u;
  const float cos_theta_e_minus_o = cos_theta_e * cos_theta_o + sin_theta_e * sin_theta_o;
  if (bcone.theta_e - bcone.theta_o < 0 || cos_theta < 0 || cos_theta_u < 0 ||
      cos_theta_plus_theta_u < cos_theta_e_minus_o)
  {
    min_importance = 0.0f;
  }
  else {
    const float sin_theta_plus_theta_u = sin_from_cos(cos_theta_plus_theta_u);
    cos_max_outgoing_angle = cos_theta_plus_theta_u * cos_theta_o -
                             sin_theta_plus_theta_u * sin_theta_o;
    min_importance = fabsf(f_a * cos_max_incidence_angle * energy * cos_max_outgoing_angle /
                           sqr(max_distance));
  }
}

template<bool in_volume_segment>
ccl_device bool compute_emitter_centroid_and_dir(KernelGlobals kg,
                                                 const LightTreeEmitterData &em,
                                                 const float3 P,
                                                 ccl_private float3 &centroid,
                                                 ccl_private packed_float3 &dir,
                                                 ccl_private float3 tri_vertices[3],
                                                 ccl_private int &light_type)
{
  if (em.id < 0) {
    if constexpr (CUDA_SPEC_HAS_STD_LIGHTS) {
      const ccl_global KernelLight *klight = &kernel_data_fetch(lights, ~(em.id));
      light_tree_load_light_type_co(klight, light_type, centroid);

      switch (light_type) {
        case LIGHT_SPOT:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_SPOT)) {
#ifdef __KERNEL_CUDA__
#  ifndef __CUDACC_RTC__
            static_assert(offsetof(KernelLight, spot) == 48 &&
                              offsetof(KernelSpotLight, dir) == 0,
                          "Expected KernelSpotLight::dir at offset 48");
#  endif
            const uint4 sd = __ldg(reinterpret_cast<const ccl_global uint4 *>(klight) + 3);
            dir = make_float3(__uint_as_float(sd.x), __uint_as_float(sd.y), __uint_as_float(sd.z));
#else
            dir = klight->spot.dir;
#endif
            break;
          }
          return false;
        case LIGHT_POINT:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_POINT)) {
            /* Disk-oriented normal. */
            dir = safe_normalize(P - centroid);
            break;
          }
          return false;
        case LIGHT_AREA:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_AREA)) {
#ifdef __KERNEL_CUDA__
#  ifndef __CUDACC_RTC__
            static_assert(offsetof(KernelLight, area) == 48 &&
                              offsetof(KernelAreaLight, dir) == 32,
                          "Expected KernelAreaLight::dir at offset 80");
#  endif
            const uint4 ad = __ldg(reinterpret_cast<const ccl_global uint4 *>(klight) + 5);
            dir = make_float3(__uint_as_float(ad.x), __uint_as_float(ad.y), __uint_as_float(ad.z));
#else
            dir = klight->area.dir;
#endif
            break;
          }
          return false;
        case LIGHT_BACKGROUND:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_BACKGROUND)) {
            /* Arbitrary centroid and direction. */
            centroid = make_float3(0.0f, 0.0f, 1.0f);
            dir = make_float3(0.0f, 0.0f, -1.0f);
            break;
          }
          return false;
        case LIGHT_SUN:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_SUN)) {
            dir = centroid;
            break;
          }
          return false;
        default:
          return false;
      }
    }
    else {
      return false;
    }
  }
  else {
    if constexpr (CUDA_SPEC_HAS_MESH_LIGHTS) {
      kernel_assert(em.object_id != OBJECT_NONE);
      const int object = em.object_id;
      triangle_vertices(kg, object, em.id, tri_vertices);
      centroid = (tri_vertices[0] + tri_vertices[1] + tri_vertices[2]) * (1.0f / 3.0f);

      const bool is_front_only = (em.payload == (int)EMISSION_SAMPLING_FRONT);
      const bool is_back_only = (em.payload == (int)EMISSION_SAMPLING_BACK);
      if (is_front_only || is_back_only) {
        dir = safe_normalize(cross(tri_vertices[1] - tri_vertices[0],
                                   tri_vertices[2] - tri_vertices[0]));
        if (is_back_only) {
          dir = -dir;
        }
#ifdef __KERNEL_CUDA__
        const uint object_flag = __ldg(&kernel_data_fetch(object_flag, object));
#else
        const uint object_flag = kernel_data_fetch(object_flag, object);
#endif
        if ((object_flag & SD_OBJECT_TRANSFORM_APPLIED) && (object_flag & SD_OBJECT_NEGATIVE_SCALE))
        {
          dir = -dir;
        }
      }
      else {
        /* Double-sided: any vector in the plane. */
        dir = safe_normalize(tri_vertices[0] - tri_vertices[1]);
      }
    }
    else {
      return false;
    }
  }
  return true;
}

template<bool in_volume_segment>
ccl_device void light_tree_node_importance(const float3 P,
                                           const float3 N_or_D,
                                           const float t,
                                           const bool has_transmission,
                                           const ccl_global KernelLightTreeNode *knode,
                                           const LightTreeNodeType node_type,
                                           ccl_private float &max_importance,
                                           ccl_private float &min_importance)
{
  KernelBoundingCone bcone;
  float energy;
  float3 point_to_centroid;
  float cos_theta_u;
  float distance;
  float theta_d;
#ifdef __KERNEL_CUDA__
  const ccl_global uint4 *p = reinterpret_cast<const ccl_global uint4 *>(knode);
#endif
  if (CUDA_SPEC_HAS_LIGHT_TREE_DISTANT && node_type == LIGHT_TREE_DISTANT) {
#ifdef __KERNEL_CUDA__
    const uint4 w1 = __ldg(p + 1);
    const uint4 w2 = __ldg(p + 2);
    bcone.axis = make_float3(__uint_as_float(w1.z), __uint_as_float(w1.w), __uint_as_float(w2.x));
    bcone.theta_o = __uint_as_float(w2.y);
    bcone.theta_e = __uint_as_float(w2.z);
    energy = __uint_as_float(w2.w);
#else
    bcone = knode->bcone;
    energy = knode->energy;
#endif
    point_to_centroid = -bcone.axis;
    cos_theta_u = fast_cosf(bcone.theta_o + bcone.theta_e);
    distance = 1.0f;
    /* For distant lights, the integral in Eq. (4) gives the ray length. */
    if (t == FLT_MAX) {
      /* In world volumes, distant lights can contribute to the lighting of the volume with
       * specific configurations of procedurally generated volumes. Use a ray length of 1.0 in this
       * case to give the distant light some weight, but one that isn't too high for a typical
       * world volume use case. */
      theta_d = 1.0f;
    }
    else {
      theta_d = t;
    }
  }
  else {
    KernelBoundingBox bbox;
#ifdef __KERNEL_CUDA__
    const uint4 w0 = __ldg(p);
    const uint4 w1 = __ldg(p + 1);
    bbox.min = make_float3(__uint_as_float(w0.x), __uint_as_float(w0.y), __uint_as_float(w0.z));
    bbox.max = make_float3(__uint_as_float(w0.w), __uint_as_float(w1.x), __uint_as_float(w1.y));
#else
    bbox = knode->bbox;
#endif
    const float3 centroid = 0.5f * (bbox.min + bbox.max);

    if (in_volume_segment) {
#ifdef __KERNEL_CUDA__
      const uint4 w2 = __ldg(p + 2);
      bcone.axis = make_float3(
          __uint_as_float(w1.z), __uint_as_float(w1.w), __uint_as_float(w2.x));
      bcone.theta_o = __uint_as_float(w2.y);
      bcone.theta_e = __uint_as_float(w2.z);
      energy = __uint_as_float(w2.w);
#else
      bcone = knode->bcone;
      energy = knode->energy;
#endif
      const float3 D = N_or_D;
      const float closest_t = dot(centroid - P, D);
      const float3 closest_point = P + D * clamp(closest_t, 0.0f, t);
      /* Minimal distance of the ray to the cluster. */
      distance = len(centroid - P - D * closest_t);

      /* Estimate `theta_b - theta_a` using the centroid of the cluster and the complete ray
       * segment in volume. */
      if (t == FLT_MAX) {
        theta_d = fast_atan2f(closest_t, distance) + M_PI_2_F;
      }
      else {
        /* Original equation is `theta_d = atan((t - closest) /d) + atan(closest / d)`, convert to
         * the below equation using the equality `atan(a) + atan(b) = atan2(a + b, 1 - a*b)` for
         * better precision at small angles. */
        theta_d = atan2f(t, distance - closest_t * safe_divide(t - closest_t, distance));
      }

      /* Vector that forms a minimal angle with the emitter centroid. */
      point_to_centroid = -compute_v(centroid, P, D, bcone.axis, t);
      cos_theta_u = light_tree_cos_bound_subtended_angle(bbox, centroid, closest_point);
    }
    else {
      const float3 N = N_or_D;
      const float3 bbox_extent = bbox.max - centroid;
      const float3 delta = centroid - P;
      const bool bbox_is_visible = has_transmission |
                                   (dot(N, delta) + dot(fabs(N), fabs(bbox_extent)) > 0);

      /* If the node is guaranteed to be behind the surface we're sampling, and the surface is
       * opaque, then we can give the node an importance of 0 as it contributes nothing to the
       * surface. */
      if (!bbox_is_visible) {
        return;
      }

#ifdef __KERNEL_CUDA__
      const uint4 w2 = __ldg(p + 2);
      bcone.axis = make_float3(
          __uint_as_float(w1.z), __uint_as_float(w1.w), __uint_as_float(w2.x));
      bcone.theta_o = __uint_as_float(w2.y);
      bcone.theta_e = __uint_as_float(w2.z);
      energy = __uint_as_float(w2.w);
#else
      bcone = knode->bcone;
      energy = knode->energy;
#endif

      const float distance_sq = len_squared(delta);
      const float radius_sq = len_squared(bbox_extent);
      const float inv_dist = (distance_sq > 0.0f) ? inversesqrtf(distance_sq) : 0.0f;
      distance = distance_sq * inv_dist;
      point_to_centroid = delta * inv_dist;
      cos_theta_u = (distance_sq <= radius_sq) ? -1.0f : safe_sqrtf(1.0f - (radius_sq / distance_sq));
      theta_d = 1.0f;
      /* Clamp distance to half the radius of the cluster when splitting is disabled. */
      distance = fmaxf(0.5f * sqrtf(radius_sq), distance);
    }
    if constexpr (in_volume_segment) {
      /* Clamp distance to half the radius of the cluster when splitting is disabled. */
      distance = fmaxf(0.5f * len(centroid - bbox.max), distance);
    }
  }
  /* TODO: currently max_distance = min_distance, max_importance = min_importance for the
   * nodes. Do we need better weights for complex scenes? */
  light_tree_importance<in_volume_segment>(N_or_D,
                                           has_transmission,
                                           point_to_centroid,
                                           cos_theta_u,
                                           bcone,
                                           distance,
                                           distance,
                                           energy,
                                           theta_d,
                                           max_importance,
                                           min_importance);
}

template<bool in_volume_segment>
ccl_device void light_tree_emitter_importance(KernelGlobals kg,
                                              const float3 P,
                                              const float3 N_or_D,
                                              const float t,
                                              const bool has_transmission,
                                              const int emitter_index,
                                              ccl_private float &max_importance,
                                              ccl_private float &min_importance)
{
  max_importance = 0.0f;
  min_importance = 0.0f;

  const ccl_global KernelLightTreeEmitter *kemitter = &kernel_data_fetch(light_tree_emitters,
                                                                         emitter_index);
  const LightTreeEmitterData em = light_tree_load_emitter(kemitter);

  if constexpr (CUDA_SPEC_HAS_LIGHT_TREE_MESH) {
    if (em.id >= 0 && em.object_id == OBJECT_NONE) {
      const ccl_global KernelLightTreeNode *knode = &kernel_data_fetch(light_tree_nodes,
                                                                       em.payload);
      LightTreeNodeType node_type = LIGHT_TREE_INNER;
      if constexpr (CUDA_SPEC_HAS_LIGHT_TREE_DISTANT) {
#ifdef __KERNEL_CUDA__
        node_type = (LightTreeNodeType)__ldg(reinterpret_cast<const ccl_global uint8_t *>(&knode->type));
#else
        node_type = knode->type;
#endif
      }
      light_tree_node_importance<in_volume_segment>(
          P, N_or_D, t, has_transmission, knode, node_type, max_importance, min_importance);
      return;
    }
  }

  KernelBoundingCone bcone;
  bcone.theta_o = em.theta_o;
  bcone.theta_e = em.theta_e;
  float cos_theta_u;
  float theta_d = 1.0f;
  float2 distance; /* distance.x = max_distance, distance.y = min_distance */
  float3 centroid;
  float3 point_to_centroid;
  float3 P_c = P;

  float3 tri_vertices[3];
  int light_type = 0;
  if (!compute_emitter_centroid_and_dir<in_volume_segment>(
          kg, em, P, centroid, bcone.axis, tri_vertices, light_type))
  {
    return;
  }

  if (in_volume_segment) {
    const float3 D = N_or_D;
    /* Closest point from ray to the emitter centroid. */
    const float closest_t = dot(centroid - P, D);
    P_c += D * clamp(closest_t, 0.0f, t);
    const float d = len(centroid - P - D * closest_t);
    if (t == FLT_MAX) {
      theta_d = fast_atan2f(closest_t, d) + M_PI_2_F;
    }
    else {
      theta_d = atan2f(t, d - closest_t * safe_divide(t - closest_t, d));
    }
  }

  /* Early out if the emitter is guaranteed to be invisible. */
  bool is_visible;
  float energy = em.energy;
  if (em.id >= 0 && em.object_id != OBJECT_NONE) {
    if constexpr (CUDA_SPEC_HAS_MESH_LIGHTS) {
      is_visible = triangle_light_tree_parameters<in_volume_segment>(tri_vertices,
                                                                     centroid,
                                                                     P_c,
                                                                     N_or_D,
                                                                     bcone,
                                                                     has_transmission,
                                                                     cos_theta_u,
                                                                     distance,
                                                                     point_to_centroid);
    }
    else {
      return;
    }
  }
  else {
    if constexpr (CUDA_SPEC_HAS_STD_LIGHTS) {
      kernel_assert(em.id < 0);
      const ccl_global KernelLight *klight = &kernel_data_fetch(lights, ~(em.id));
      switch (light_type) {
        /* Function templates only modifies cos_theta_u when in_volume_segment = true. */
        case LIGHT_SPOT:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_SPOT)) {
            is_visible = spot_light_tree_parameters<in_volume_segment>(
                klight, centroid, P_c, bcone, cos_theta_u, distance, point_to_centroid, energy);
            break;
          }
          return;
        case LIGHT_POINT:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_POINT)) {
            is_visible = point_light_tree_parameters<in_volume_segment>(
                klight, centroid, P_c, cos_theta_u, distance, point_to_centroid);
            bcone.theta_o = 0.0f;
            break;
          }
          return;
        case LIGHT_AREA:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_AREA)) {
            is_visible = area_light_tree_parameters<in_volume_segment>(klight,
                                                                       centroid,
                                                                       P_c,
                                                                       N_or_D,
                                                                       bcone.axis,
                                                                       has_transmission,
                                                                       cos_theta_u,
                                                                       distance,
                                                                       point_to_centroid);
            break;
          }
          return;
        case LIGHT_BACKGROUND:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_BACKGROUND)) {
            is_visible = background_light_tree_parameters<in_volume_segment>(
                centroid, t, cos_theta_u, distance, point_to_centroid, theta_d);
            break;
          }
          return;
        case LIGHT_SUN:
          if constexpr (CUDA_SPEC_LIGHT_TYPE_ACTIVE(LIGHT_SUN)) {
            is_visible = sun_light_tree_parameters<in_volume_segment>(
                centroid, bcone.theta_e, t, cos_theta_u, distance, point_to_centroid, theta_d);
            break;
          }
          return;
        default:
          return;
      }
    }
    else {
      return;
    }
  }

  is_visible |= has_transmission;
  if (!is_visible) {
    return;
  }

  if (in_volume_segment) {
    /* Vector that forms a minimal angle with the emitter centroid. */
    point_to_centroid = -compute_v(centroid, P, N_or_D, bcone.axis, t);

    if (em.id < 0 && light_type == LIGHT_SUN) {
      /* For sun light `theta_min` is 0, but due to numerical issues this is not always true.
       * Therefore explicitly assign `-bcone.axis` to `point_to_centroid` in this case. */
      point_to_centroid = -bcone.axis;
    }
  }

  light_tree_importance<in_volume_segment>(N_or_D,
                                           has_transmission,
                                           point_to_centroid,
                                           cos_theta_u,
                                           bcone,
                                           distance.x,
                                           distance.y,
                                           energy,
                                           theta_d,
                                           max_importance,
                                           min_importance);
}

template<bool in_volume_segment>
ccl_device void light_tree_child_importance(KernelGlobals kg,
                                            const float3 P,
                                            const float3 N_or_D,
                                            const float t,
                                            const bool has_transmission,
                                            const ccl_global KernelLightTreeNode *knode,
                                            ccl_private float &max_importance,
                                            ccl_private float &min_importance)
{
  max_importance = 0.0f;
  min_importance = 0.0f;

  const LightTreeNodeMeta meta = light_tree_load_node_meta(knode);
  if (meta.num_emitters == 1) {
    light_tree_emitter_importance<in_volume_segment>(
        kg, P, N_or_D, t, has_transmission, meta.child0, max_importance, min_importance);
  }
  else if (meta.num_emitters != 0) {
    light_tree_node_importance<in_volume_segment>(
        P, N_or_D, t, has_transmission, knode, meta.type, max_importance, min_importance);
  }
}

/* Select an element from the reservoir with probability proportional to its weight.
 * Expect `selected_index` to be initialized to -1, and stays -1 if all the weights are invalid. */
ccl_device void sample_reservoir(const int current_index,
                                 const float current_weight,
                                 ccl_private int &selected_index,
                                 ccl_private float &selected_weight,
                                 ccl_private float &total_weight,
                                 ccl_private float &rand)
{
  if (!(current_weight > 0.0f)) {
    return;
  }
  total_weight += current_weight;

  /* When `-ffast-math` is used it is possible that the threshold is almost 1 but not quite.
   * For this case we check the first valid element explicitly (instead of relying on the threshold
   * to be 1, giving it certain probability). */
  if (selected_index == -1) {
    selected_index = current_index;
    selected_weight = current_weight;
    /* The threshold is expected to be 1 in this case with strict mathematics, so no need to divide
     * the rand. In fact, division in such case could lead the rand to exceed 1 because of division
     * by something smaller than 1. */
    return;
  }

  const float thresh = current_weight / total_weight;
  if (rand <= thresh) {
    selected_index = current_index;
    selected_weight = current_weight;
    rand = rand / thresh;
  }
  else {
    rand = (rand - thresh) / (1.0f - thresh);
  }

  /* Ensure the `rand` is always within 0..1 range, which could be violated above when
   * `-ffast-math` is used. */
  rand = saturatef(rand);
}

/* Pick an emitter from a leaf node using reservoir sampling, keep two reservoirs for upper and
 * lower bounds. */
template<bool in_volume_segment>
ccl_device int light_tree_cluster_select_emitter(KernelGlobals kg,
                                                 ccl_private float &rand,
                                                 ccl_private float3 &P,
                                                 ccl_private float3 &N_or_D,
                                                 ccl_private float &t,
                                                 const bool has_transmission,
                                                 const int num_emitters,
                                                 const int first_emitter,
                                                 ccl_private int *node_index,
                                                 ccl_private float *pdf_factor)
{
  float selected_importance[2] = {0.0f, 0.0f};
  float total_importance[2] = {0.0f, 0.0f};
  int selected_index = -1;
  *node_index = -1;

  kernel_assert(num_emitters <= sizeof(uint) * 8);
  /* Mark emitters with valid importance. Used for reservoir when total minimum importance = 0. */
  uint has_importance = 0;

  const bool sample_max = (rand > 0.5f); /* Sampling using the maximum importance. */
  if (num_emitters > 1) {
    rand = rand * 2.0f - float(sample_max);
  }

  for (int i = 0; i < num_emitters; i++) {
    int current_index = first_emitter + i;
    /* maximum importance = importance[0], minimum importance = importance[1] */
    float importance[2];
    light_tree_emitter_importance<in_volume_segment>(
        kg, P, N_or_D, t, has_transmission, current_index, importance[0], importance[1]);

    sample_reservoir(current_index,
                     importance[!sample_max],
                     selected_index,
                     selected_importance[!sample_max],
                     total_importance[!sample_max],
                     rand);
    if (selected_index == current_index) {
      selected_importance[sample_max] = importance[sample_max];
    }
    total_importance[sample_max] += importance[sample_max];

    has_importance |= ((importance[0] > 0) << i);
  }

  if (!has_importance) {
    return -1;
  }

  if (total_importance[1] == 0.0f) {
    /* Uniformly sample emitters with positive maximum importance. */
    if (sample_max) {
      selected_importance[1] = 1.0f;
      total_importance[1] = float(popcount(has_importance));
    }
    else {
      selected_index = -1;
      for (int i = 0; i < num_emitters; i++) {
        const int current_index = first_emitter + i;
        sample_reservoir(current_index,
                         float(has_importance & 1),
                         selected_index,
                         selected_importance[1],
                         total_importance[1],
                         rand);
        has_importance >>= 1;
      }

      float discard;
      light_tree_emitter_importance<in_volume_segment>(
          kg, P, N_or_D, t, has_transmission, selected_index, selected_importance[0], discard);
    }
  }

  *pdf_factor *= 0.5f * (selected_importance[0] / total_importance[0] +
                         selected_importance[1] / total_importance[1]);

  if constexpr (CUDA_SPEC_HAS_LIGHT_TREE_MESH) {
    const ccl_global KernelLightTreeEmitter *kemitter = &kernel_data_fetch(light_tree_emitters,
                                                                           selected_index);
    const LightTreeEmitterData em = light_tree_load_emitter(kemitter);

    if (em.id >= 0 && em.object_id == OBJECT_NONE) {
      /* Transform ray from world to local space. */
      light_tree_to_local_space<in_volume_segment>(kg, em.id, P, N_or_D, t);

      *node_index = em.payload;
      const ccl_global KernelLightTreeNode *knode = &kernel_data_fetch(light_tree_nodes,
                                                                       *node_index);
      const LightTreeNodeMeta meta = light_tree_load_node_meta(knode);
      if (meta.type == LIGHT_TREE_INSTANCE) {
        /* Switch to the node with the subtree. */
        *node_index = meta.child0;
      }
    }
  }

  return selected_index;
}

template<bool in_volume_segment>
ccl_device bool get_left_probability(KernelGlobals kg,
                                     const float3 P,
                                     const float3 N_or_D,
                                     const float t,
                                     const bool has_transmission,
                                     const int left_index,
                                     const int right_index,
                                     ccl_private float &left_probability)
{
#if defined(__KERNEL_CUDA__) && defined(__KERNEL_SPEC_MODULE__)
  float min_left_importance = 0.0f;
  float max_left_importance = 0.0f;
  float min_right_importance = 0.0f;
  float max_right_importance = 0.0f;
#  pragma unroll 1
  for (int side = 0; side < 2; side++) {
    const ccl_global KernelLightTreeNode *child = &kernel_data_fetch(
        light_tree_nodes, (side == 0) ? left_index : right_index);
    float max_imp;
    float min_imp;
    light_tree_child_importance<in_volume_segment>(
        kg, P, N_or_D, t, has_transmission, child, max_imp, min_imp);
    if (side == 0) {
      max_left_importance = max_imp;
      min_left_importance = min_imp;
    }
    else {
      max_right_importance = max_imp;
      min_right_importance = min_imp;
    }
  }
#else
  const ccl_global KernelLightTreeNode *left = &kernel_data_fetch(light_tree_nodes, left_index);
  const ccl_global KernelLightTreeNode *right = &kernel_data_fetch(light_tree_nodes, right_index);

  float min_left_importance;
  float max_left_importance;
  float min_right_importance;
  float max_right_importance;
  light_tree_child_importance<in_volume_segment>(
      kg, P, N_or_D, t, has_transmission, left, max_left_importance, min_left_importance);
  light_tree_child_importance<in_volume_segment>(
      kg, P, N_or_D, t, has_transmission, right, max_right_importance, min_right_importance);
#endif

  const float total_max_importance = max_left_importance + max_right_importance;
  if (total_max_importance == 0.0f) {
    return false;
  }
  const float total_min_importance = min_left_importance + min_right_importance;

  /* Average two probabilities of picking the left child node using lower and upper bounds. */
  const float probability_max = max_left_importance / total_max_importance;
  const float probability_min = total_min_importance > 0 ?
                                    min_left_importance / total_min_importance :
                                    0.5f * (float(max_left_importance > 0) +
                                            float(max_right_importance == 0.0f));
  left_probability = 0.5f * (probability_max + probability_min);
  return true;
}

ccl_device int light_tree_root_node_index(KernelGlobals kg, const int object_receiver)
{
  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
    const uint receiver_light_set =
        (object_receiver != OBJECT_NONE) ?
            kernel_data_fetch(objects, object_receiver).receiver_light_set :
            0;
    return kernel_data.light_link_sets[receiver_light_set].light_tree_root;
  }

  return 0;
}

/* Pick a random light from the light tree from a given shading point P, write to the picked light
 * index and the probability of picking the light. */
#if defined(__KERNEL_CUDA__) && defined(__KERNEL_SPEC_MODULE__)
struct LightTreeSampleResult {
  float pdf_selection;
  int emitter_id;
  int object;
  int has_object;
};

template<bool in_volume_segment>
ccl_device_spec_noinline LightTreeSampleResult
light_tree_sample_impl(KernelGlobals kg,
                       const float rand,
                       const float3 P,
                       float3 N_or_D,
                       float t,
                       const int object_receiver,
                       const int runtime_flags)
{
  LightTreeSampleResult res = {0.0f, -1, OBJECT_NONE, 0};

  const bool has_transmission = (runtime_flags & SR_BSDF_HAS_TRANSMISSION);
  float pdf_leaf = 1.0f;
  float pdf_selection = 1.0f;
  int selected_emitter = -1;
  int node_index = light_tree_root_node_index(kg, object_receiver);
  float rand_selection = rand;

  float3 local_P = P;

  /* Traverse the light tree until a leaf node is reached. */
  while (true) {
    const ccl_global KernelLightTreeNode *knode = &kernel_data_fetch(light_tree_nodes, node_index);
    const LightTreeNodeMeta meta = light_tree_load_node_meta(knode);

    if (light_tree_is_leaf_type(meta.type)) {
      /* At a leaf node, we pick an emitter. */
      selected_emitter = light_tree_cluster_select_emitter<in_volume_segment>(
          kg,
          rand_selection,
          local_P,
          N_or_D,
          t,
          has_transmission,
          meta.num_emitters,
          meta.child0,
          &node_index,
          &pdf_selection);

      if (selected_emitter < 0) {
        return res;
      }

      if (node_index < 0) {
        break;
      }

      /* Continue with the picked mesh light. */
      res.object = __ldg(
          &kernel_data_fetch(light_tree_emitters, selected_emitter).mesh.object_id);
      res.has_object = 1;
      continue;
    }

    /* Inner node. */
    const int left_index = meta.child0;
    const int right_index = meta.child1;

    float left_prob;
    if (!get_left_probability<in_volume_segment>(
            kg, local_P, N_or_D, t, has_transmission, left_index, right_index, left_prob))
    {
      return res; /* Both child nodes have zero importance. */
    }

    float discard;
    float total_prob = left_prob;
    node_index = left_index;
    sample_reservoir(
        right_index, 1.0f - left_prob, node_index, discard, total_prob, rand_selection);
    pdf_leaf *= (node_index == left_index) ? left_prob : (1.0f - left_prob);
  }

  res.emitter_id = selected_emitter;
  res.pdf_selection = pdf_selection * pdf_leaf;
  return res;
}

template<bool in_volume_segment>
ccl_device_inline bool light_tree_sample(KernelGlobals kg,
                                         const float rand,
                                         const float3 P,
                                         float3 N_or_D,
                                         float t,
                                         const int object_receiver,
                                         const int runtime_flags,
                                         ccl_private LightSample *ls)
{
  if (!kernel_data.integrator.use_direct_light) {
    return false;
  }

  const LightTreeSampleResult res = light_tree_sample_impl<in_volume_segment>(
      kg, rand, P, N_or_D, t, object_receiver, runtime_flags);
  if (res.emitter_id < 0) {
    return false;
  }

  if (res.has_object) {
    ls->object = res.object;
  }
  ls->emitter_id = res.emitter_id;
  ls->pdf_selection = res.pdf_selection;
  return true;
}
#else
template<bool in_volume_segment>
ccl_device bool light_tree_sample(KernelGlobals kg,
                                  const float rand,
                                  const float3 P,
                                  float3 N_or_D,
                                  float t,
                                  const int object_receiver,
                                  const int runtime_flags,
                                  ccl_private LightSample *ls)
{
  if (!kernel_data.integrator.use_direct_light) {
    return false;
  }

  const bool has_transmission = (runtime_flags & SR_BSDF_HAS_TRANSMISSION);
  float pdf_leaf = 1.0f;
  float pdf_selection = 1.0f;
  int selected_emitter = -1;
  int node_index = light_tree_root_node_index(kg, object_receiver);
  float rand_selection = rand;

  float3 local_P = P;

  /* Traverse the light tree until a leaf node is reached. */
  while (true) {
    const ccl_global KernelLightTreeNode *knode = &kernel_data_fetch(light_tree_nodes, node_index);
    const LightTreeNodeMeta meta = light_tree_load_node_meta(knode);

    if (light_tree_is_leaf_type(meta.type)) {
      /* At a leaf node, we pick an emitter. */
      selected_emitter = light_tree_cluster_select_emitter<in_volume_segment>(
          kg,
          rand_selection,
          local_P,
          N_or_D,
          t,
          has_transmission,
          meta.num_emitters,
          meta.child0,
          &node_index,
          &pdf_selection);

      if (selected_emitter < 0) {
        return false;
      }

      if (node_index < 0) {
        break;
      }

      /* Continue with the picked mesh light. */
#  ifdef __KERNEL_CUDA__
      ls->object = __ldg(&kernel_data_fetch(light_tree_emitters, selected_emitter).mesh.object_id);
#  else
      ls->object = kernel_data_fetch(light_tree_emitters, selected_emitter).mesh.object_id;
#  endif
      continue;
    }

    /* Inner node. */
    const int left_index = meta.child0;
    const int right_index = meta.child1;

    float left_prob;
    if (!get_left_probability<in_volume_segment>(
            kg, local_P, N_or_D, t, has_transmission, left_index, right_index, left_prob))
    {
      return false; /* Both child nodes have zero importance. */
    }

    float discard;
    float total_prob = left_prob;
    node_index = left_index;
    sample_reservoir(
        right_index, 1.0f - left_prob, node_index, discard, total_prob, rand_selection);
    pdf_leaf *= (node_index == left_index) ? left_prob : (1.0f - left_prob);
  }

  ls->emitter_id = selected_emitter;
  ls->pdf_selection = pdf_selection * pdf_leaf;

  return true;
}
#endif

/* We need to be able to find the probability of selecting a given light for MIS. */
template<bool in_volume_segment>
ccl_device float light_tree_pdf(KernelGlobals kg,
                                float3 P,
                                float3 N,
                                const float dt,
                                const uint32_t path_flag,
                                const int object_emitter,
                                const uint index_emitter,
                                const int object_receiver)
{
  const bool has_transmission = (path_flag & PATH_RAY_MIS_HAD_TRANSMISSION);

  const ccl_global KernelLightTreeEmitter *kemitter = &kernel_data_fetch(light_tree_emitters,
                                                                         index_emitter);
  const LightTreeEmitterData target_em = light_tree_load_emitter(kemitter);
  int subtree_root_index;
  uint bit_trail;
  uint target_emitter;

  if (target_em.id >= 0 && target_em.object_id != OBJECT_NONE) {
    /* If the target is an emissive triangle, first traverse the top level tree to find the mesh
     * light emitter, then traverse the subtree. */
#ifdef __KERNEL_CUDA__
    target_emitter = __ldg(&kernel_data_fetch(light_to_tree, object_emitter));
#else
    target_emitter = kernel_data_fetch(light_to_tree, object_emitter);
#endif
    const ccl_global KernelLightTreeEmitter *kmesh = &kernel_data_fetch(light_tree_emitters,
                                                                        target_emitter);
    const LightTreeEmitterData mesh_em = light_tree_load_emitter(kmesh);
    subtree_root_index = mesh_em.payload;
    const ccl_global KernelLightTreeNode *kroot = &kernel_data_fetch(light_tree_nodes,
                                                                     subtree_root_index);
    const LightTreeNodeMeta root_meta = light_tree_load_node_meta(kroot);
#ifdef __KERNEL_CUDA__
    bit_trail = __ldg(&kroot->bit_trail);
#else
    bit_trail = kroot->bit_trail;
#endif

    if (root_meta.type == LIGHT_TREE_INSTANCE) {
      subtree_root_index = root_meta.child0;
    }
  }
  else {
    subtree_root_index = -1;
    bit_trail = (uint)target_em.bit_trail;
    target_emitter = index_emitter;
  }

  float pdf = 1.0f;
  int node_index = light_tree_root_node_index(kg, object_receiver);

  /* Traverse the light tree until we reach the target leaf node. */
  while (true) {
    const ccl_global KernelLightTreeNode *knode = &kernel_data_fetch(light_tree_nodes, node_index);
    const LightTreeNodeMeta meta = light_tree_load_node_meta(knode);

    if (light_tree_is_leaf_type(meta.type)) {
      /* Iterate through leaf node to find the probability of sampling the target emitter. */
      float target_max_importance = 0.0f;
      float target_min_importance = 0.0f;
      float total_max_importance = 0.0f;
      float total_min_importance = 0.0f;
      int num_has_importance = 0;
      const int num_emitters = meta.num_emitters;
      const int first_emitter = meta.child0;
      for (int i = 0; i < num_emitters; i++) {
        const int emitter = first_emitter + i;
        float max_importance;
        float min_importance;
        light_tree_emitter_importance<in_volume_segment>(
            kg, P, N, dt, has_transmission, emitter, max_importance, min_importance);
        num_has_importance += (max_importance > 0);
        if (emitter == target_emitter) {
          target_max_importance = max_importance;
          target_min_importance = min_importance;
        }
        total_max_importance += max_importance;
        total_min_importance += min_importance;
      }

      if (target_max_importance > 0.0f) {
        pdf *= 0.5f * (target_max_importance / total_max_importance +
                       (total_min_importance > 0 ? target_min_importance / total_min_importance :
                                                   1.0f / num_has_importance));
      }
      else {
        return 0.0f;
      }

      if (subtree_root_index != -1) {
        /* Arrived at the mesh light. Continue with the subtree. */
        float unused;
        light_tree_to_local_space<in_volume_segment>(kg, object_emitter, P, N, unused);

        node_index = subtree_root_index;
        subtree_root_index = -1;
        target_emitter = index_emitter;
        bit_trail = (uint)target_em.bit_trail;
        continue;
      }
      return pdf;
    }

    /* Inner node. */
    const int left_index = meta.child0;
    const int right_index = meta.child1;

    float left_prob;
    if (!get_left_probability<in_volume_segment>(
            kg, P, N, dt, has_transmission, left_index, right_index, left_prob))
    {
      return 0.0f;
    }

#ifdef __KERNEL_CUDA__
    bit_trail >>= __ldg(&knode->bit_skip);
#else
    bit_trail >>= knode->bit_skip;
#endif
    const bool go_left = (bit_trail & 1) == 0;
    bit_trail >>= 1;

    node_index = go_left ? left_index : right_index;
    pdf *= go_left ? left_prob : (1.0f - left_prob);

    if (pdf == 0) {
      return 0.0f;
    }
  }
}

/* If the function is called in volume, retrieve the previous point in volume segment, and compute
 * pdf from there. Otherwise compute from the current shading point. */
ccl_device float light_tree_pdf(KernelGlobals kg,
                                float3 P,
                                const float3 N,
                                const float dt,
                                const PathRayVisibility path_visibility,
                                const uint32_t path_flag,
                                const int emitter_object,
                                const uint emitter_id,
                                const int object_receiver)
{
#ifdef __VOLUME__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) &&
      (path_visibility & PATH_RAY_VISIBILITY_VOLUME_SCATTER))
  {
    const float3 D_times_t = N;
    const float3 D = normalize(D_times_t);
    P = P - D_times_t;
    return light_tree_pdf<true>(
        kg, P, D, dt, path_flag, emitter_object, emitter_id, object_receiver);
  }
#endif

  return light_tree_pdf<false>(
      kg, P, N, 0.0f, path_flag, emitter_object, emitter_id, object_receiver);
}

CCL_NAMESPACE_END
