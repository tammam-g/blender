/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

#include "kernel/features.h"
#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"

#include "scene/background.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "util/map.h"
#include "util/md5.h"
#include "util/set.h"
#include "util/string.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

struct CudaSvmSceneScan {
  bool has_du_dv = true;
  bool has_non_bump_du_dv = true;
  bool has_dpdu_dpdv = true;
  bool has_non_bump_dpdu_dpdv = true;
  bool shadow_uses_light_path = true;
  bool has_wireframe = true;
  bool has_custom_normal = true;
  bool uses_diffuse_bounce = true;
  bool uses_glossy_bounce = true;
  bool uses_transmission_bounce = true;
};

struct CudaSvmJitResult {
  string code;
  int surface_compiled = 0;
  int surface_total = 0;
  int surface_unique = 0;
  int surface_inlined = 0;
  int light_compiled = 0;
  int shadow_compiled = 0;
  int background_compiled = 0;
  int volume_compiled = 0;
  bool surface_complete = false;
  bool light_complete = false;
  bool shadow_complete = false;
  bool background_complete = false;
  bool volume_complete = false;
};

namespace {

enum SvmJitWordKind : uint8_t {
  SVM_JIT_WORD_LITERAL = 0, /* Compile-time constant literal word. */
  SVM_JIT_WORD_PARAM_U = 1, /* Runtime uniform __ldg uint/float load from svm_nodes[base + rel]. */
  SVM_JIT_WORD_PARAM_F = 2, /* Runtime uniform __ldg unlinked SVMInputFloat (__builtin_assume). */
};

static inline bool svm_jit_input_is_linked(const uint bits)
{
  return (bits >> 8) == (SVM_INPUT_STACK_OFFSET_MASK >> 8);
}

static inline float svm_jit_bits_to_float(const uint bits)
{
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

template<typename T>
static void svm_jit_mark_words_u(uint8_t *kinds, const size_t byte_off, const size_t byte_size)
{
  const size_t w0 = byte_off / sizeof(uint);
  const size_t wn = byte_size / sizeof(uint);
  for (size_t i = 0; i < wn; i++) {
    kinds[w0 + i] = SVM_JIT_WORD_PARAM_U;
  }
}

static void svm_jit_mark_input_f(uint8_t *kinds, const size_t byte_off, const SVMInputFloat v)
{
  if (!svm_jit_input_is_linked(v.bits)) {
    kinds[byte_off / sizeof(uint)] = SVM_JIT_WORD_PARAM_F;
  }
}

template<typename Pred>
static void svm_jit_mark_input_f_gated(uint8_t *kinds,
                                       const size_t byte_off,
                                       const SVMInputFloat v,
                                       Pred keep_literal_pred)
{
  if (!svm_jit_input_is_linked(v.bits) && !keep_literal_pred(svm_jit_bits_to_float(v.bits))) {
    kinds[byte_off / sizeof(uint)] = SVM_JIT_WORD_PARAM_F;
  }
}

static void svm_jit_mark_input_f3(uint8_t *kinds, const size_t byte_off, const SVMInputFloat3 v)
{
  if (!svm_jit_input_is_linked(v.x.bits)) {
    const size_t w = byte_off / sizeof(uint);
    kinds[w + 0] = SVM_JIT_WORD_PARAM_F;
    kinds[w + 1] = SVM_JIT_WORD_PARAM_U;
    kinds[w + 2] = SVM_JIT_WORD_PARAM_U;
  }
}

template<typename Pred>
static void svm_jit_mark_input_f3_gated(uint8_t *kinds,
                                        const size_t byte_off,
                                        const SVMInputFloat3 v,
                                        Pred keep_literal_pred)
{
  if (!svm_jit_input_is_linked(v.x.bits)) {
    const float x = svm_jit_bits_to_float(v.x.bits);
    const float y = svm_jit_bits_to_float(v.y.bits);
    const float z = svm_jit_bits_to_float(v.z.bits);
    if (!keep_literal_pred(x, y, z)) {
      const size_t w = byte_off / sizeof(uint);
      kinds[w + 0] = SVM_JIT_WORD_PARAM_F;
      kinds[w + 1] = SVM_JIT_WORD_PARAM_U;
      kinds[w + 2] = SVM_JIT_WORD_PARAM_U;
    }
  }
}

#define SVM_JIT_MARK_U(StructT, field) \
  svm_jit_mark_words_u<StructT>(kinds, offsetof(StructT, field), sizeof(((StructT *)0)->field))
#define SVM_JIT_MARK_F(StructT, field, node) \
  svm_jit_mark_input_f(kinds, offsetof(StructT, field), (node).field)
#define SVM_JIT_MARK_FG(StructT, field, node, pred) \
  svm_jit_mark_input_f_gated(kinds, offsetof(StructT, field), (node).field, pred)
#define SVM_JIT_MARK_F3(StructT, field, node) \
  svm_jit_mark_input_f3(kinds, offsetof(StructT, field), (node).field)
#define SVM_JIT_MARK_F3G(StructT, field, node, pred) \
  svm_jit_mark_input_f3_gated(kinds, offsetof(StructT, field), (node).field, pred)

/* Classify which words of a node struct are runtime parameters (loaded via __ldg from
 * svm_nodes[base + rel]) vs compile-time structural literals (opcodes, stack offsets,
 * enums, disabled BSDF lobes). */
static void svm_jit_classify_bsdf_data(const ClosureType ct,
                                       const int *nodes,
                                       const int data_pos,
                                       uint8_t *kinds)
{
  switch (ct) {
    case CLOSURE_BSDF_PRINCIPLED_ID: {
      SVMNodePrincipledBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, ior, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, roughness, d);
      SVM_JIT_MARK_F3(SVMNodePrincipledBsdfData, base_color, d);
      SVM_JIT_MARK_F3(SVMNodePrincipledBsdfData, specular_tint, d);
      SVM_JIT_MARK_F3(SVMNodePrincipledBsdfData, emission_color, d);
      SVM_JIT_MARK_F3(SVMNodePrincipledBsdfData, sheen_tint, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, sheen_roughness, d);
      SVM_JIT_MARK_F3G(SVMNodePrincipledBsdfData,
                       coat_tint,
                       d,
                       [](float x, float y, float z) { return x == 1.0f && y == 1.0f && z == 1.0f; });
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, coat_roughness, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, coat_ior, d);
      SVM_JIT_MARK_F3(SVMNodePrincipledBsdfData, subsurface_radius, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, subsurface_scale, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, subsurface_ior, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, subsurface_anisotropy, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, thin_film_ior, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, transmission_dispersion_scale, d);
      SVM_JIT_MARK_F(SVMNodePrincipledBsdfData, transmission_dispersion_abbe_number, d);
      /* Keep lobe-gating zero/canonical defaults literal so dead lobes constant-fold out. */
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      alpha,
                      d,
                      [](float v) { return v >= 1.0f || v <= CLOSURE_WEIGHT_CUTOFF; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      sheen_weight,
                      d,
                      [](float v) { return v <= CLOSURE_WEIGHT_CUTOFF; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      coat_weight,
                      d,
                      [](float v) { return v <= CLOSURE_WEIGHT_CUTOFF; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      metallic,
                      d,
                      [](float v) {
                        return v <= CLOSURE_WEIGHT_CUTOFF || v >= 1.0f - CLOSURE_WEIGHT_CUTOFF;
                      });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      transmission_weight,
                      d,
                      [](float v) {
                        return v <= CLOSURE_WEIGHT_CUTOFF || v >= 1.0f - CLOSURE_WEIGHT_CUTOFF;
                      });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      subsurface_weight,
                      d,
                      [](float v) { return v <= CLOSURE_WEIGHT_CUTOFF; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      emission_strength,
                      d,
                      [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      anisotropic,
                      d,
                      [](float v) { return v <= 0.0f; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      anisotropic_rotation,
                      d,
                      [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      thin_film_thickness,
                      d,
                      [](float v) { return v <= THINFILM_THICKNESS_CUTOFF; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      diffuse_roughness,
                      d,
                      [](float v) { return v <= 1e-4f; });
      SVM_JIT_MARK_FG(SVMNodePrincipledBsdfData,
                      specular_ior_level,
                      d,
                      [](float v) { return v == 0.5f; });
      break;
    }
    case CLOSURE_BSDF_DIFFUSE_ID:
    case CLOSURE_BSDF_OREN_NAYAR_ID:
    case CLOSURE_BSDF_BURLEY_ID: {
      SVMNodeDiffuseBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeDiffuseBsdfData, color, d);
      SVM_JIT_MARK_FG(SVMNodeDiffuseBsdfData, roughness, d, [](float v) { return v <= 1e-4f; });
      break;
    }
    case CLOSURE_BSDF_MICROFACET_GGX_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
    case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID: {
      SVMNodeGlossyBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeGlossyBsdfData, color, d);
      SVM_JIT_MARK_F(SVMNodeGlossyBsdfData, roughness, d);
      SVM_JIT_MARK_FG(
          SVMNodeGlossyBsdfData, anisotropy, d, [](float v) { return fabsf(v) <= 1e-4f; });
      SVM_JIT_MARK_FG(SVMNodeGlossyBsdfData, rotation, d, [](float v) { return v == 0.0f; });
      break;
    }
    case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID: {
      SVMNodeGlassBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeGlassBsdfData, color, d);
      SVM_JIT_MARK_F(SVMNodeGlassBsdfData, roughness, d);
      SVM_JIT_MARK_FG(
          SVMNodeGlassBsdfData, anisotropy, d, [](float v) { return fabsf(v) <= 1e-4f; });
      SVM_JIT_MARK_FG(SVMNodeGlassBsdfData, rotation, d, [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_F(SVMNodeGlassBsdfData, ior, d);
      SVM_JIT_MARK_FG(SVMNodeGlassBsdfData,
                      thin_film_thickness,
                      d,
                      [](float v) { return v <= THINFILM_THICKNESS_CUTOFF; });
      SVM_JIT_MARK_F(SVMNodeGlassBsdfData, thin_film_ior, d);
      break;
    }
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID: {
      SVMNodeRefractionBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeRefractionBsdfData, roughness, d);
      SVM_JIT_MARK_F(SVMNodeRefractionBsdfData, ior, d);
      break;
    }
    case CLOSURE_BSDF_SHEEN_ID:
    case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
    case CLOSURE_BSDF_TRANSLUCENT_ID:
    case CLOSURE_BSDF_TRANSPARENT_ID: {
      SVMNodeSimpleBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeSimpleBsdfData, param1, d);
      break;
    }
    case CLOSURE_BSDF_PHYSICAL_CONDUCTOR:
    case CLOSURE_BSDF_F82_CONDUCTOR: {
      SVMNodeMetallicBsdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMetallicBsdfData, base_ior, d);
      SVM_JIT_MARK_F3(SVMNodeMetallicBsdfData, edge_tint_k, d);
      SVM_JIT_MARK_F(SVMNodeMetallicBsdfData, roughness, d);
      SVM_JIT_MARK_FG(SVMNodeMetallicBsdfData, anisotropy, d, [](float v) { return v <= 0.0f; });
      SVM_JIT_MARK_FG(SVMNodeMetallicBsdfData, rotation, d, [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_FG(SVMNodeMetallicBsdfData,
                      thin_film_thickness,
                      d,
                      [](float v) { return v <= THINFILM_THICKNESS_CUTOFF; });
      SVM_JIT_MARK_F(SVMNodeMetallicBsdfData, thin_film_ior, d);
      break;
    }
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID: {
      SVMNodeBssrdfData d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeBssrdfData, radius, d);
      SVM_JIT_MARK_F(SVMNodeBssrdfData, scale, d);
      SVM_JIT_MARK_F(SVMNodeBssrdfData, ior, d);
      SVM_JIT_MARK_F(SVMNodeBssrdfData, anisotropy, d);
      SVM_JIT_MARK_F(SVMNodeBssrdfData, roughness, d);
      break;
    }
    default:
      break;
  }
}

static void svm_jit_classify_node(const uint node_type,
                                  const int *nodes,
                                  const int data_pos,
                                  uint8_t *kinds)
{
  switch (node_type) {
    case NODE_VALUE_F:
    case NODE_VALUE_F_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeValueF, value);
      break;
    case NODE_VALUE_V:
    case NODE_VALUE_V_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeValueV, value);
      break;
    case NODE_CLOSURE_SET_WEIGHT:
      SVM_JIT_MARK_U(SVMNodeClosureSetWeight, rgb);
      break;
    case NODE_TEX_IMAGE:
    case NODE_TEX_IMAGE_DERIVATIVE: {
      SVMNodeTexImage d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_U(SVMNodeTexImage, id);
      SVM_JIT_MARK_F3(SVMNodeTexImage, missing, d);
      SVM_JIT_MARK_F(SVMNodeTexImage, missing_alpha, d);
      break;
    }
    case NODE_TEX_IMAGE_BOX:
    case NODE_TEX_IMAGE_BOX_DERIVATIVE: {
      SVMNodeTexImageBox d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_U(SVMNodeTexImageBox, id);
      SVM_JIT_MARK_U(SVMNodeTexImageBox, blend);
      SVM_JIT_MARK_F3(SVMNodeTexImageBox, missing, d);
      SVM_JIT_MARK_F(SVMNodeTexImageBox, missing_alpha, d);
      break;
    }
    case NODE_TEX_ENVIRONMENT:
    case NODE_TEX_ENVIRONMENT_DERIVATIVE: {
      SVMNodeTexEnvironment d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_U(SVMNodeTexEnvironment, id);
      SVM_JIT_MARK_F3(SVMNodeTexEnvironment, missing, d);
      SVM_JIT_MARK_F(SVMNodeTexEnvironment, missing_alpha, d);
      break;
    }
    case NODE_ATTR:
    case NODE_ATTR_DERIVATIVE: {
      SVMNodeAttr d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_U(SVMNodeAttr, attr);
      SVM_JIT_MARK_F3(SVMNodeAttr, missing, d);
      SVM_JIT_MARK_F(SVMNodeAttr, missing_alpha, d);
      SVM_JIT_MARK_U(SVMNodeAttr, bump_filter_width);
      break;
    }
    case NODE_MAPPING:
    case NODE_MAPPING_DERIVATIVE: {
      SVMNodeMapping d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMapping, vector, d);
      SVM_JIT_MARK_F3(SVMNodeMapping, location, d);
      SVM_JIT_MARK_F3(SVMNodeMapping, rotation, d);
      SVM_JIT_MARK_F3(SVMNodeMapping, scale, d);
      break;
    }
    case NODE_TEXTURE_MAPPING:
    case NODE_TEXTURE_MAPPING_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeTextureMapping, tfm);
      break;
    case NODE_MATH: {
      SVMNodeMath d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeMath, value1, d);
      SVM_JIT_MARK_F(SVMNodeMath, value2, d);
      SVM_JIT_MARK_F(SVMNodeMath, value3, d);
      break;
    }
    case NODE_VECTOR_MATH:
    case NODE_VECTOR_MATH_DERIVATIVE: {
      SVMNodeVectorMath d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeVectorMath, a, d);
      SVM_JIT_MARK_F3(SVMNodeVectorMath, b, d);
      SVM_JIT_MARK_F3(SVMNodeVectorMath, c, d);
      SVM_JIT_MARK_F(SVMNodeVectorMath, param1, d);
      break;
    }
    case NODE_MIX: {
      SVMNodeMix d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMix, c1, d);
      SVM_JIT_MARK_F3(SVMNodeMix, c2, d);
      SVM_JIT_MARK_F(SVMNodeMix, fac, d);
      break;
    }
    case NODE_MIX_COLOR: {
      SVMNodeMixColor d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMixColor, a, d);
      SVM_JIT_MARK_F3(SVMNodeMixColor, b, d);
      SVM_JIT_MARK_F(SVMNodeMixColor, fac, d);
      break;
    }
    case NODE_MIX_FLOAT: {
      SVMNodeMixFloat d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeMixFloat, fac, d);
      SVM_JIT_MARK_F(SVMNodeMixFloat, a, d);
      SVM_JIT_MARK_F(SVMNodeMixFloat, b, d);
      break;
    }
    case NODE_MIX_VECTOR: {
      SVMNodeMixVector d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMixVector, a, d);
      SVM_JIT_MARK_F3(SVMNodeMixVector, b, d);
      SVM_JIT_MARK_F(SVMNodeMixVector, fac, d);
      break;
    }
    case NODE_MIX_VECTOR_NON_UNIFORM: {
      SVMNodeMixVectorNonUniform d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeMixVectorNonUniform, a, d);
      SVM_JIT_MARK_F3(SVMNodeMixVectorNonUniform, b, d);
      SVM_JIT_MARK_F3(SVMNodeMixVectorNonUniform, fac, d);
      break;
    }
    case NODE_MAP_RANGE: {
      SVMNodeMapRange d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeMapRange, value, d);
      SVM_JIT_MARK_F(SVMNodeMapRange, from_min, d);
      SVM_JIT_MARK_F(SVMNodeMapRange, from_max, d);
      SVM_JIT_MARK_F(SVMNodeMapRange, to_min, d);
      SVM_JIT_MARK_F(SVMNodeMapRange, to_max, d);
      SVM_JIT_MARK_F(SVMNodeMapRange, steps, d);
      break;
    }
    case NODE_CLAMP: {
      SVMNodeClamp d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeClamp, min, d);
      SVM_JIT_MARK_F(SVMNodeClamp, max, d);
      SVM_JIT_MARK_F(SVMNodeClamp, value, d);
      break;
    }
    case NODE_HSV: {
      SVMNodeHSV d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeHSV, color, d);
      SVM_JIT_MARK_F(SVMNodeHSV, hue, d);
      SVM_JIT_MARK_F(SVMNodeHSV, sat, d);
      SVM_JIT_MARK_F(SVMNodeHSV, val, d);
      SVM_JIT_MARK_F(SVMNodeHSV, fac, d);
      break;
    }
    case NODE_GAMMA: {
      SVMNodeGamma d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeGamma, color, d);
      SVM_JIT_MARK_F(SVMNodeGamma, gamma, d);
      break;
    }
    case NODE_BRIGHTCONTRAST: {
      SVMNodeBrightContrast d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeBrightContrast, color, d);
      SVM_JIT_MARK_F(SVMNodeBrightContrast, bright, d);
      SVM_JIT_MARK_F(SVMNodeBrightContrast, contrast, d);
      break;
    }
    case NODE_INVERT: {
      SVMNodeInvert d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeInvert, color, d);
      SVM_JIT_MARK_F(SVMNodeInvert, fac, d);
      break;
    }
    case NODE_FRESNEL: {
      SVMNodeFresnel d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeFresnel, ior, d);
      break;
    }
    case NODE_LAYER_WEIGHT: {
      SVMNodeLayerWeight d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeLayerWeight, blend, d);
      break;
    }
    case NODE_NORMAL_MAP: {
      SVMNodeNormalMap d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_U(SVMNodeNormalMap, attr);
      SVM_JIT_MARK_U(SVMNodeNormalMap, attr_sign);
      SVM_JIT_MARK_F3(SVMNodeNormalMap, color, d);
      SVM_JIT_MARK_F(SVMNodeNormalMap, strength, d);
      break;
    }
    case NODE_SET_BUMP: {
      SVMNodeSetBump d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeSetBump, scale, d);
      SVM_JIT_MARK_F(SVMNodeSetBump, strength, d);
      SVM_JIT_MARK_U(SVMNodeSetBump, bump_filter_width);
      break;
    }
    case NODE_TEX_NOISE: {
      SVMNodeTexNoise d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeTexNoise, w, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, scale, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, detail, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, roughness, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, lacunarity, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, offset, d);
      SVM_JIT_MARK_F(SVMNodeTexNoise, gain, d);
      SVM_JIT_MARK_FG(SVMNodeTexNoise, distortion, d, [](float v) { return v == 0.0f; });
      break;
    }
    case NODE_TEX_VORONOI: {
      SVMNodeTexVoronoi d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, w, d);
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, scale, d);
      SVM_JIT_MARK_FG(SVMNodeTexVoronoi, detail, d, [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, roughness, d);
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, lacunarity, d);
      SVM_JIT_MARK_FG(SVMNodeTexVoronoi, smoothness, d, [](float v) { return v == 0.0f; });
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, exponent, d);
      SVM_JIT_MARK_F(SVMNodeTexVoronoi, randomness, d);
      break;
    }
    case NODE_RGB_RAMP: {
      SVMNodeRGBRamp d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeRGBRamp, fac, d);
      break;
    }
    case NODE_CURVES: {
      SVMNodeCurves d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F3(SVMNodeCurves, color, d);
      SVM_JIT_MARK_F(SVMNodeCurves, fac, d);
      SVM_JIT_MARK_U(SVMNodeCurves, min_x);
      SVM_JIT_MARK_U(SVMNodeCurves, max_x);
      break;
    }
    case NODE_FLOAT_CURVE: {
      SVMNodeFloatCurve d;
      memcpy(&d, &nodes[data_pos], sizeof(d));
      SVM_JIT_MARK_F(SVMNodeFloatCurve, fac, d);
      SVM_JIT_MARK_F(SVMNodeFloatCurve, value_in, d);
      SVM_JIT_MARK_U(SVMNodeFloatCurve, min_x);
      SVM_JIT_MARK_U(SVMNodeFloatCurve, max_x);
      break;
    }
    case NODE_TEX_COORD:
    case NODE_TEX_COORD_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeTexCoord, bump_filter_width);
      break;
    case NODE_GEOMETRY:
    case NODE_GEOMETRY_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeGeometry, bump_filter_width);
      break;
    case NODE_TANGENT:
    case NODE_TANGENT_DERIVATIVE:
      SVM_JIT_MARK_U(SVMNodeTangent, attr);
      break;
    default:
      break;
  }
}

#undef SVM_JIT_MARK_U
#undef SVM_JIT_MARK_F
#undef SVM_JIT_MARK_FG
#undef SVM_JIT_MARK_F3
#undef SVM_JIT_MARK_F3G

static void svm_jit_append_node_load(string &out,
                                     const char *var_name,
                                     const char *type_name,
                                     const int *nodes,
                                     const int offset,
                                     const int rel_offset,
                                     const int num_words,
                                     const uint8_t *kinds)
{
  out += string_printf("  const uint _w%s[%d] = {", var_name, num_words);
  for (int i = 0; i < num_words; i++) {
    if (i > 0) {
      out += ',';
    }
    const uint8_t k = kinds ? kinds[i] : SVM_JIT_WORD_LITERAL;
    if (k == SVM_JIT_WORD_PARAM_F) {
      out += string_printf("svm_jit_param_f(kg,_base+%d)", rel_offset + i);
    }
    else if (k == SVM_JIT_WORD_PARAM_U) {
      out += string_printf("svm_jit_param_u(kg,_base+%d)", rel_offset + i);
    }
    else {
      out += string_printf("0x%xu", (uint)nodes[offset + i]);
    }
  }
  out += string_printf("};\n  const %s %s = svm_jit_load<%s>(_w%s);\n",
                       type_name,
                       var_name,
                       type_name,
                       var_name);
}

static bool svm_jit_bsdf_data_type(const ClosureType ct,
                                   const char *&out_type_name,
                                   int &out_words)
{
  switch (ct) {
    case CLOSURE_BSDF_PRINCIPLED_ID:
      out_type_name = "SVMNodePrincipledBsdfData";
      out_words = sizeof(SVMNodePrincipledBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_HAIR_CHIANG_ID:
    case CLOSURE_BSDF_HAIR_HUANG_ID:
      out_type_name = "SVMNodePrincipledHairBsdfData";
      out_words = sizeof(SVMNodePrincipledHairBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_PHYSICAL_CONDUCTOR:
    case CLOSURE_BSDF_F82_CONDUCTOR:
      out_type_name = "SVMNodeMetallicBsdfData";
      out_words = sizeof(SVMNodeMetallicBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_DIFFUSE_ID:
    case CLOSURE_BSDF_OREN_NAYAR_ID:
    case CLOSURE_BSDF_BURLEY_ID:
      out_type_name = "SVMNodeDiffuseBsdfData";
      out_words = sizeof(SVMNodeDiffuseBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_SHEEN_ID:
    case CLOSURE_BSDF_ASHIKHMIN_VELVET_ID:
    case CLOSURE_BSDF_TRANSLUCENT_ID:
    case CLOSURE_BSDF_TRANSPARENT_ID:
      out_type_name = "SVMNodeSimpleBsdfData";
      out_words = sizeof(SVMNodeSimpleBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_RAY_PORTAL_ID:
      out_type_name = "SVMNodeRayPortalBsdfData";
      out_words = sizeof(SVMNodeRayPortalBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_MICROFACET_GGX_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_ID:
    case CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID:
      out_type_name = "SVMNodeGlossyBsdfData";
      out_words = sizeof(SVMNodeGlossyBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID:
      out_type_name = "SVMNodeRefractionBsdfData";
      out_words = sizeof(SVMNodeRefractionBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID:
    case CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID:
      out_type_name = "SVMNodeGlassBsdfData";
      out_words = sizeof(SVMNodeGlassBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_GLOSSY_TOON_ID:
    case CLOSURE_BSDF_DIFFUSE_TOON_ID:
      out_type_name = "SVMNodeToonBsdfData";
      out_words = sizeof(SVMNodeToonBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSDF_HAIR_REFLECTION_ID:
    case CLOSURE_BSDF_HAIR_TRANSMISSION_ID:
      out_type_name = "SVMNodeHairBsdfData";
      out_words = sizeof(SVMNodeHairBsdfData) / sizeof(uint);
      return true;
    case CLOSURE_BSSRDF_BURLEY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID:
    case CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID:
      out_type_name = "SVMNodeBssrdfData";
      out_words = sizeof(SVMNodeBssrdfData) / sizeof(uint);
      return true;
    default:
      out_type_name = "SVMNodeSimpleBsdfData";
      out_words = sizeof(SVMNodeSimpleBsdfData) / sizeof(uint);
      return true;
  }
}

static int svm_jit_node_size_words(const int *nodes,
                                   const int total_words,
                                   const int pos,
                                   bool &is_heavy,
                                   int &jump_target_out)
{
  jump_target_out = -1;
  if (pos < 0 || pos >= total_words) {
    return -1;
  }
  const uint node_type = (uint)nodes[pos];
  const int data_pos = pos + 1;

  auto fixed = [&](const size_t bytes) -> int {
    const int words = (int)(bytes / sizeof(uint));
    return (data_pos + words <= total_words) ? (1 + words) : -1;
  };

  switch (node_type) {
    case NODE_END:
      return 1;
    case NODE_CLOSURE_BSDF: {
      const int head = (int)(sizeof(SVMNodeClosureBsdf) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeClosureBsdf bn;
      memcpy(&bn, &nodes[data_pos], sizeof(bn));
      const char *dtype = nullptr;
      int dwords = 0;
      svm_jit_bsdf_data_type(bn.closure_type, dtype, dwords);
      if (bn.closure_type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
          bn.closure_type == CLOSURE_BSDF_HAIR_HUANG_ID || CLOSURE_IS_BSSRDF(bn.closure_type))
      {
        is_heavy = true;
      }
      return (data_pos + head + dwords <= total_words) ? (1 + head + dwords) : -1;
    }
    case NODE_CLOSURE_EMISSION:
      return fixed(sizeof(SVMNodeClosureEmission));
    case NODE_CLOSURE_BACKGROUND:
      return fixed(sizeof(SVMNodeClosureBackground));
    case NODE_CLOSURE_SET_WEIGHT:
      return fixed(sizeof(SVMNodeClosureSetWeight));
    case NODE_CLOSURE_WEIGHT:
      return fixed(sizeof(SVMNodeClosureWeight));
    case NODE_EMISSION_WEIGHT:
      return fixed(sizeof(SVMNodeEmissionWeight));
    case NODE_MIX_CLOSURE:
      return fixed(sizeof(SVMNodeMixClosure));
    case NODE_JUMP_IF_ZERO: {
      const int w = fixed(sizeof(SVMNodeJumpIfZero));
      if (w < 0) {
        return -1;
      }
      SVMNodeJumpIfZero j;
      memcpy(&j, &nodes[data_pos], sizeof(j));
      if (j.jump_offset < 0) {
        return -1;
      }
      jump_target_out = pos + w + j.jump_offset;
      return w;
    }
    case NODE_JUMP_IF_ONE: {
      const int w = fixed(sizeof(SVMNodeJumpIfOne));
      if (w < 0) {
        return -1;
      }
      SVMNodeJumpIfOne j;
      memcpy(&j, &nodes[data_pos], sizeof(j));
      if (j.jump_offset < 0) {
        return -1;
      }
      jump_target_out = pos + w + j.jump_offset;
      return w;
    }
    case NODE_GEOMETRY:
    case NODE_GEOMETRY_DERIVATIVE:
      return fixed(sizeof(SVMNodeGeometry));
    case NODE_CONVERT:
    case NODE_CONVERT_DERIVATIVE:
      return fixed(sizeof(SVMNodeConvert));
    case NODE_TEX_COORD:
    case NODE_TEX_COORD_DERIVATIVE: {
      const int head = (int)(sizeof(SVMNodeTexCoord) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeTexCoord tc;
      memcpy(&tc, &nodes[data_pos], sizeof(tc));
      const int extra = (tc.texco_type == NODE_TEXCO_OBJECT_WITH_TRANSFORM) ?
                            (int)(sizeof(PackedTransform) / sizeof(uint)) :
                            0;
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_VALUE_F:
    case NODE_VALUE_F_DERIVATIVE:
      return fixed(sizeof(SVMNodeValueF));
    case NODE_VALUE_V:
    case NODE_VALUE_V_DERIVATIVE:
      return fixed(sizeof(SVMNodeValueV));
    case NODE_ATTR:
    case NODE_ATTR_DERIVATIVE:
      return fixed(sizeof(SVMNodeAttr));
    case NODE_SET_DISPLACEMENT:
      return fixed(sizeof(SVMNodeSetDisplacement));
    case NODE_DISPLACEMENT:
      return fixed(sizeof(SVMNodeDisplacement));
    case NODE_VECTOR_DISPLACEMENT:
      return fixed(sizeof(SVMNodeVectorDisplacement));
    case NODE_TEX_IMAGE:
    case NODE_TEX_IMAGE_DERIVATIVE:
      return fixed(sizeof(SVMNodeTexImage));
    case NODE_TEX_IMAGE_BOX:
    case NODE_TEX_IMAGE_BOX_DERIVATIVE:
      return fixed(sizeof(SVMNodeTexImageBox));
    case NODE_TEX_NOISE:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexNoise));
    case NODE_SET_BUMP:
      is_heavy = true;
      return fixed(sizeof(SVMNodeSetBump));
    case NODE_CLOSURE_SET_NORMAL:
      return fixed(sizeof(SVMNodeClosureSetNormal));
    case NODE_ENTER_BUMP_EVAL:
      is_heavy = true;
      return fixed(sizeof(SVMNodeEnterBumpEval));
    case NODE_LEAVE_BUMP_EVAL:
      is_heavy = true;
      return fixed(sizeof(SVMNodeLeaveBumpEval));
    case NODE_HSV:
      return fixed(sizeof(SVMNodeHSV));
    case NODE_CLOSURE_HOLDOUT:
      return fixed(sizeof(SVMNodeClosureHoldout));
    case NODE_FRESNEL:
      return fixed(sizeof(SVMNodeFresnel));
    case NODE_LAYER_WEIGHT:
      return fixed(sizeof(SVMNodeLayerWeight));
    case NODE_CLOSURE_VOLUME:
      return fixed(sizeof(SVMNodeClosureVolume));
    case NODE_VOLUME_COEFFICIENTS:
      return fixed(sizeof(SVMNodeVolumeCoefficients));
    case NODE_PRINCIPLED_VOLUME:
      is_heavy = true;
      return fixed(sizeof(SVMNodePrincipledVolume));
    case NODE_MATH:
      return fixed(sizeof(SVMNodeMath));
    case NODE_BOOLEAN_MATH:
      return fixed(sizeof(SVMNodeBooleanMath));
    case NODE_INTEGER_MATH:
      return fixed(sizeof(SVMNodeIntegerMath));
    case NODE_VECTOR_MATH:
    case NODE_VECTOR_MATH_DERIVATIVE:
      return fixed(sizeof(SVMNodeVectorMath));
    case NODE_RGB_RAMP: {
      const int head = (int)(sizeof(SVMNodeRGBRamp) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeRGBRamp r;
      memcpy(&r, &nodes[data_pos], sizeof(r));
      const int extra = r.table_size * 4;
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_GAMMA:
      return fixed(sizeof(SVMNodeGamma));
    case NODE_BRIGHTCONTRAST:
      return fixed(sizeof(SVMNodeBrightContrast));
    case NODE_LIGHT_PATH:
      return fixed(sizeof(SVMNodeLightPath));
    case NODE_OBJECT_INFO:
      return fixed(sizeof(SVMNodeObjectInfo));
    case NODE_PARTICLE_INFO:
      return fixed(sizeof(SVMNodeParticleInfo));
    case NODE_HAIR_INFO:
      return fixed(sizeof(SVMNodeHairInfo));
    case NODE_POINT_INFO:
      return fixed(sizeof(SVMNodePointInfo));
    case NODE_TEXTURE_MAPPING:
    case NODE_TEXTURE_MAPPING_DERIVATIVE:
      return fixed(sizeof(SVMNodeTextureMapping));
    case NODE_MAPPING:
    case NODE_MAPPING_DERIVATIVE:
      return fixed(sizeof(SVMNodeMapping));
    case NODE_MIN_MAX:
      return fixed(sizeof(SVMNodeMinMax));
    case NODE_CAMERA:
      return fixed(sizeof(SVMNodeCamera));
    case NODE_TEX_ENVIRONMENT:
    case NODE_TEX_ENVIRONMENT_DERIVATIVE:
      return fixed(sizeof(SVMNodeTexEnvironment));
    case NODE_TEX_SKY: {
      is_heavy = true;
      const int head = (int)(sizeof(SVMNodeTexSky) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeTexSky s;
      memcpy(&s, &nodes[data_pos], sizeof(s));
      const int extra = (s.sky_type == NODE_SKY_PREETHAM || s.sky_type == NODE_SKY_HOSEK) ?
                            (int)(sizeof(SVMNodeTexSkyPreethamData) / sizeof(uint)) :
                            (int)(sizeof(SVMNodeTexSkyNishitaData) / sizeof(uint));
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_TEX_GRADIENT:
      return fixed(sizeof(SVMNodeTexGradient));
    case NODE_TEX_VORONOI:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexVoronoi));
    case NODE_TEX_GABOR:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexGabor));
    case NODE_TEX_WAVE:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexWave));
    case NODE_TEX_MAGIC:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexMagic));
    case NODE_TEX_CHECKER:
      return fixed(sizeof(SVMNodeTexChecker));
    case NODE_TEX_BRICK:
      is_heavy = true;
      return fixed(sizeof(SVMNodeTexBrick));
    case NODE_TEX_WHITE_NOISE:
      return fixed(sizeof(SVMNodeTexWhiteNoise));
    case NODE_NORMAL:
      return fixed(sizeof(SVMNodeNormal));
    case NODE_LIGHT_FALLOFF:
      return fixed(sizeof(SVMNodeLightFalloff));
    case NODE_IES:
      return fixed(sizeof(SVMNodeIES));
    case NODE_CURVES: {
      const int head = (int)(sizeof(SVMNodeCurves) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeCurves c;
      memcpy(&c, &nodes[data_pos], sizeof(c));
      const int extra = c.table_size * 4;
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_TANGENT:
    case NODE_TANGENT_DERIVATIVE:
      return fixed(sizeof(SVMNodeTangent));
    case NODE_NORMAL_MAP:
      return fixed(sizeof(SVMNodeNormalMap));
    case NODE_RADIAL_TILING:
      return fixed(sizeof(SVMNodeRadialTiling));
    case NODE_INVERT:
      return fixed(sizeof(SVMNodeInvert));
    case NODE_MIX:
      return fixed(sizeof(SVMNodeMix));
    case NODE_SEPARATE_COLOR:
      return fixed(sizeof(SVMNodeSeparateColor));
    case NODE_COMBINE_COLOR:
      return fixed(sizeof(SVMNodeCombineColor));
    case NODE_SEPARATE_VECTOR:
    case NODE_SEPARATE_VECTOR_DERIVATIVE:
      return fixed(sizeof(SVMNodeSeparateVector));
    case NODE_COMBINE_VECTOR:
    case NODE_COMBINE_VECTOR_DERIVATIVE:
      return fixed(sizeof(SVMNodeCombineVector));
    case NODE_GET_VECTOR_COMPONENT:
    case NODE_GET_VECTOR_COMPONENT_DERIVATIVE:
      return fixed(sizeof(SVMNodeGetVectorComponent));
    case NODE_VECTOR_ROTATE:
      return fixed(sizeof(SVMNodeVectorRotate));
    case NODE_VECTOR_TRANSFORM:
      return fixed(sizeof(SVMNodeVectorTransform));
    case NODE_WIREFRAME:
      return fixed(sizeof(SVMNodeWireframe));
    case NODE_WAVELENGTH:
      return fixed(sizeof(SVMNodeWavelength));
    case NODE_BLACKBODY:
      return fixed(sizeof(SVMNodeBlackbody));
    case NODE_MAP_RANGE:
      return fixed(sizeof(SVMNodeMapRange));
    case NODE_VECTOR_MAP_RANGE:
      return fixed(sizeof(SVMNodeVectorMapRange));
    case NODE_CLAMP:
      return fixed(sizeof(SVMNodeClamp));
    case NODE_BEVEL:
      is_heavy = true;
      return fixed(sizeof(SVMNodeBevel));
    case NODE_AMBIENT_OCCLUSION:
      is_heavy = true;
      return fixed(sizeof(SVMNodeAmbientOcclusion));
    case NODE_RAYCAST: {
      is_heavy = true;
      const int head = (int)(sizeof(SVMNodeRaycast) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeRaycast rc;
      memcpy(&rc, &nodes[data_pos], sizeof(rc));
      const int extra = (int)rc.num_attributes * (1 + (int)(sizeof(SVMNodeAttr) / sizeof(uint)));
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_AOV_START:
      return 1;
    case NODE_AOV_COLOR:
      return fixed(sizeof(SVMNodeAOVColor));
    case NODE_AOV_VALUE:
      return fixed(sizeof(SVMNodeAOVValue));
    case NODE_FLOAT_CURVE: {
      const int head = (int)(sizeof(SVMNodeFloatCurve) / sizeof(uint));
      if (data_pos + head > total_words) {
        return -1;
      }
      SVMNodeFloatCurve fc;
      memcpy(&fc, &nodes[data_pos], sizeof(fc));
      const int extra = fc.table_size;
      return (data_pos + head + extra <= total_words) ? (1 + head + extra) : -1;
    }
    case NODE_MIX_COLOR:
      return fixed(sizeof(SVMNodeMixColor));
    case NODE_MIX_FLOAT:
      return fixed(sizeof(SVMNodeMixFloat));
    case NODE_MIX_VECTOR:
      return fixed(sizeof(SVMNodeMixVector));
    case NODE_MIX_VECTOR_NON_UNIFORM:
      return fixed(sizeof(SVMNodeMixVectorNonUniform));
    case NODE_SCENE_TIME:
      return fixed(sizeof(SVMNodeSceneTime));
    default:
      return -1;
  }
}

static bool svm_jit_compile_shader_body(const int *nodes,
                                        const int total_words,
                                        const int start_offset,
                                        const ShaderType shader_type,
                                        const int stack_size,
                                        const uint64_t spec_features,
                                        const int max_nodes,
                                        const bool parametric,
                                        string &out_body,
                                        int &out_num_nodes,
                                        bool &out_is_heavy)
{
  /* Pass 1: validate opcodes, count nodes, collect forward jump targets. */
  set<int> valid_offsets;
  set<int> jump_targets;
  int pos = start_offset;
  int num_nodes = 0;
  bool is_heavy = false;

  while (true) {
    if (pos < 0 || pos >= total_words || num_nodes > max_nodes) {
      return false;
    }
    valid_offsets.insert(pos);
    int jtarget = -1;
    const int step = svm_jit_node_size_words(nodes, total_words, pos, is_heavy, jtarget);
    if (step <= 0) {
      return false;
    }
    if (jtarget >= 0) {
      jump_targets.insert(jtarget);
    }
    const uint node_type = (uint)nodes[pos];
    if (node_type == NODE_END) {
      break;
    }
    pos += step;
    num_nodes++;
  }

  for (int tgt : jump_targets) {
    if (valid_offsets.find(tgt) == valid_offsets.end()) {
      return false;
    }
  }

  /* Pass 2: emit straight-line C++ body calling existing inlined svm_node_* helpers.
   * All jump labels and parametric loads are relative to start_offset (`_base`), so shaders
   * sharing the same topology & active BSDF lobes produce byte-identical archetype bodies. */
  string body;
  body.reserve(num_nodes * 180 + 256);
  const int safe_stack = clamp(stack_size, 1, SVM_STACK_SIZE);
  body += string_printf("  float stack[%d];\n", safe_stack);
  body += "  Spectrum closure_weight = zero_spectrum();\n";
  body += "  (void)kg; (void)state; (void)sd; (void)render_buffer; "
          "(void)path_visibility; (void)path_flag; (void)_base; (void)stack; (void)closure_weight;\n";

  auto emit_node = [&](const char *type_name, const uint node_type, const int data_pos, const int nwords) {
    uint8_t kinds[64] = {};
    if (parametric && nwords <= 64) {
      svm_jit_classify_node(node_type, nodes, data_pos, kinds);
    }
    svm_jit_append_node_load(
        body, "_n", type_name, nodes, data_pos, data_pos - start_offset, nwords, parametric ? kinds : nullptr);
  };

  pos = start_offset;
  while (true) {
    if (jump_targets.find(pos) != jump_targets.end()) {
      body += string_printf("L_%d:;\n", pos - start_offset);
    }

    const uint node_type = (uint)nodes[pos];
    const int data_pos = pos + 1;
    int dummy_j = -1;
    bool dummy_h = false;
    const int step = svm_jit_node_size_words(nodes, total_words, pos, dummy_h, dummy_j);

    if (node_type == NODE_END) {
      body += "  return;\n";
      break;
    }

    body += "{\n";
    switch (node_type) {
      case NODE_CLOSURE_BSDF: {
        const int head_w = (int)(sizeof(SVMNodeClosureBsdf) / sizeof(uint));
        SVMNodeClosureBsdf bn;
        memcpy(&bn, &nodes[data_pos], sizeof(bn));
        const char *dtype = nullptr;
        int dwords = 0;
        svm_jit_bsdf_data_type(bn.closure_type, dtype, dwords);
        svm_jit_append_node_load(
            body, "_bn", "SVMNodeClosureBsdf", nodes, data_pos, data_pos - start_offset, head_w, nullptr);
        uint8_t dkinds[64] = {};
        if (parametric && dwords <= 64) {
          svm_jit_classify_bsdf_data(bn.closure_type, nodes, data_pos + head_w, dkinds);
        }
        svm_jit_append_node_load(body,
                                 "_dn",
                                 dtype,
                                 nodes,
                                 data_pos + head_w,
                                 data_pos + head_w - start_offset,
                                 dwords,
                                 parametric ? dkinds : nullptr);
        body += (shader_type == SHADER_TYPE_VOLUME) ?
                    "  svm_node_closure_bsdf_const<node_feature_mask, SHADER_TYPE_VOLUME>("
                    "kg, sd, stack, closure_weight, _bn, _dn, path_visibility, path_flag);\n" :
                    "  svm_node_closure_bsdf_const<node_feature_mask, SHADER_TYPE_SURFACE>("
                    "kg, sd, stack, closure_weight, _bn, _dn, path_visibility, path_flag);\n";
        break;
      }
      case NODE_CLOSURE_EMISSION:
        emit_node("SVMNodeClosureEmission", node_type, data_pos, sizeof(SVMNodeClosureEmission) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(EMISSION) { svm_node_closure_emission("
                "kg, sd, stack, closure_weight, _n, path_visibility, path_flag); }\n";
        break;
      case NODE_CLOSURE_BACKGROUND:
        emit_node(
            "SVMNodeClosureBackground", node_type, data_pos, sizeof(SVMNodeClosureBackground) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(EMISSION) { svm_node_closure_background("
                "sd, stack, closure_weight, _n); }\n";
        break;
      case NODE_CLOSURE_SET_WEIGHT:
        emit_node(
            "SVMNodeClosureSetWeight", node_type, data_pos, sizeof(SVMNodeClosureSetWeight) / 4);
        body += "  svm_node_closure_set_weight(&closure_weight, _n);\n";
        break;
      case NODE_CLOSURE_WEIGHT:
        emit_node("SVMNodeClosureWeight", node_type, data_pos, sizeof(SVMNodeClosureWeight) / 4);
        body += "  svm_node_closure_weight(stack, &closure_weight, _n);\n";
        break;
      case NODE_EMISSION_WEIGHT:
        emit_node("SVMNodeEmissionWeight", node_type, data_pos, sizeof(SVMNodeEmissionWeight) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(EMISSION) { "
                "svm_node_emission_weight(stack, &closure_weight, _n); }\n";
        break;
      case NODE_MIX_CLOSURE:
        emit_node("SVMNodeMixClosure", node_type, data_pos, sizeof(SVMNodeMixClosure) / 4);
        body += "  svm_node_mix_closure(stack, _n);\n";
        break;
      case NODE_JUMP_IF_ZERO: {
        SVMNodeJumpIfZero j;
        memcpy(&j, &nodes[data_pos], sizeof(j));
        body += string_printf("  if (stack_load_float(stack, %uu) <= 0.0f) goto L_%d;\n",
                              (uint)j.stack_offset,
                              (pos + step + j.jump_offset) - start_offset);
        break;
      }
      case NODE_JUMP_IF_ONE: {
        SVMNodeJumpIfOne j;
        memcpy(&j, &nodes[data_pos], sizeof(j));
        body += string_printf("  if (stack_load_float(stack, %uu) >= 1.0f) goto L_%d;\n",
                              (uint)j.stack_offset,
                              (pos + step + j.jump_offset) - start_offset);
        break;
      }
      case NODE_GEOMETRY:
        emit_node("SVMNodeGeometry", node_type, data_pos, sizeof(SVMNodeGeometry) / 4);
        body += "  svm_node_geometry<float3>(kg, sd, stack, _n);\n";
        break;
      case NODE_GEOMETRY_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeGeometry", node_type, data_pos, sizeof(SVMNodeGeometry) / 4);
          body += "  svm_node_geometry<dual3>(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_CONVERT:
        emit_node("SVMNodeConvert", node_type, data_pos, sizeof(SVMNodeConvert) / 4);
        body += "  svm_node_convert<float, float3>(kg, stack, _n);\n";
        break;
      case NODE_CONVERT_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeConvert", node_type, data_pos, sizeof(SVMNodeConvert) / 4);
          body += "  svm_node_convert<dual1, dual3>(kg, stack, _n);\n";
        }
        break;
      case NODE_TEX_COORD: {
        const int head_w = (int)(sizeof(SVMNodeTexCoord) / sizeof(uint));
        emit_node("SVMNodeTexCoord", node_type, data_pos, head_w);
        body += string_printf(
            "  svm_node_tex_coord(kg, sd, path_visibility, stack, _n, _base+%d);\n",
            data_pos + head_w - start_offset);
        break;
      }
      case NODE_TEX_COORD_DERIVATIVE: {
        if (shader_type != SHADER_TYPE_VOLUME) {
          const int head_w = (int)(sizeof(SVMNodeTexCoord) / sizeof(uint));
          emit_node("SVMNodeTexCoord", node_type, data_pos, head_w);
          body += string_printf(
              "  svm_node_tex_coord_derivative(kg, sd, path_visibility, stack, _n, _base+%d);\n",
              data_pos + head_w - start_offset);
        }
        break;
      }
      case NODE_VALUE_F:
        emit_node("SVMNodeValueF", node_type, data_pos, sizeof(SVMNodeValueF) / 4);
        body += "  svm_node_value_f<float>(stack, _n);\n";
        break;
      case NODE_VALUE_F_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeValueF", node_type, data_pos, sizeof(SVMNodeValueF) / 4);
          body += "  svm_node_value_f<dual1>(stack, _n);\n";
        }
        break;
      case NODE_VALUE_V:
        emit_node("SVMNodeValueV", node_type, data_pos, sizeof(SVMNodeValueV) / 4);
        body += "  svm_node_value_v<float3>(stack, _n);\n";
        break;
      case NODE_VALUE_V_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeValueV", node_type, data_pos, sizeof(SVMNodeValueV) / 4);
          body += "  svm_node_value_v<dual3>(stack, _n);\n";
        }
        break;
      case NODE_ATTR:
        emit_node("SVMNodeAttr", node_type, data_pos, sizeof(SVMNodeAttr) / 4);
        if (shader_type == SHADER_TYPE_VOLUME) {
          body += "  IF_KERNEL_NODES_FEATURE(VOLUME) {\n"
                  "#ifdef __VOLUME__\n"
                  "    svm_node_attr_volume(kg, sd, stack, _n);\n"
                  "#endif\n"
                  "  }\n"
                  "  else { svm_node_attr_surface(kg, sd, stack, _n); }\n";
        }
        else {
          body += "  svm_node_attr_surface(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_ATTR_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeAttr", node_type, data_pos, sizeof(SVMNodeAttr) / 4);
          body += "  svm_node_attr_derivative(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_SET_DISPLACEMENT:
        emit_node(
            "SVMNodeSetDisplacement", node_type, data_pos, sizeof(SVMNodeSetDisplacement) / 4);
        body += "  svm_node_set_displacement<node_feature_mask>(sd, stack, _n);\n";
        break;
      case NODE_DISPLACEMENT:
        emit_node("SVMNodeDisplacement", node_type, data_pos, sizeof(SVMNodeDisplacement) / 4);
        body += "  svm_node_displacement<node_feature_mask>(kg, sd, stack, _n);\n";
        break;
      case NODE_VECTOR_DISPLACEMENT:
        emit_node(
            "SVMNodeVectorDisplacement", node_type, data_pos, sizeof(SVMNodeVectorDisplacement) / 4);
        body += "  svm_node_vector_displacement<node_feature_mask>(kg, sd, stack, _n);\n";
        break;
      case NODE_TEX_IMAGE:
        emit_node("SVMNodeTexImage", node_type, data_pos, sizeof(SVMNodeTexImage) / 4);
        body += "  svm_node_tex_image<float3>(kg, sd, stack, _n);\n";
        break;
      case NODE_TEX_IMAGE_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeTexImage", node_type, data_pos, sizeof(SVMNodeTexImage) / 4);
          body += "  svm_node_tex_image<dual3>(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_TEX_IMAGE_BOX:
        emit_node("SVMNodeTexImageBox", node_type, data_pos, sizeof(SVMNodeTexImageBox) / 4);
        body += "  svm_node_tex_image_box<float3>(kg, sd, stack, _n);\n";
        break;
      case NODE_TEX_IMAGE_BOX_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeTexImageBox", node_type, data_pos, sizeof(SVMNodeTexImageBox) / 4);
          body += "  svm_node_tex_image_box<dual3>(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_TEX_NOISE: {
        SVMNodeTexNoise d;
        memcpy(&d, &nodes[data_pos], sizeof(d));
        emit_node("SVMNodeTexNoise", node_type, data_pos, sizeof(SVMNodeTexNoise) / 4);
        if (d.dimensions >= 1 && d.dimensions <= 4 && (uint)d.noise_type <= 4u) {
          body += string_printf("  svm_node_tex_noise_spec<%d, %d, %s, %s, %s>(stack, _n);\n",
                                (int)d.dimensions,
                                (int)d.noise_type,
                                d.normalize ? "true" : "false",
                                (d.value_offset != SVM_STACK_INVALID) ? "true" : "false",
                                (d.color_offset != SVM_STACK_INVALID) ? "true" : "false");
        }
        else {
          body += "  svm_node_tex_noise(stack, _n);\n";
        }
        break;
      }
      case NODE_SET_BUMP:
        emit_node("SVMNodeSetBump", node_type, data_pos, sizeof(SVMNodeSetBump) / 4);
        body += "  svm_node_set_bump<node_feature_mask>(kg, sd, stack, _n);\n";
        break;
      case NODE_CLOSURE_SET_NORMAL:
        emit_node(
            "SVMNodeClosureSetNormal", node_type, data_pos, sizeof(SVMNodeClosureSetNormal) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(BUMP) { svm_node_set_normal(sd, stack, _n); }\n";
        break;
      case NODE_ENTER_BUMP_EVAL:
        emit_node("SVMNodeEnterBumpEval", node_type, data_pos, sizeof(SVMNodeEnterBumpEval) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(BUMP_STATE) { "
                "svm_node_enter_bump_eval(kg, sd, stack, _n); }\n";
        break;
      case NODE_LEAVE_BUMP_EVAL:
        emit_node("SVMNodeLeaveBumpEval", node_type, data_pos, sizeof(SVMNodeLeaveBumpEval) / 4);
        body += "  IF_KERNEL_NODES_FEATURE(BUMP_STATE) { "
                "svm_node_leave_bump_eval(sd, stack, _n); }\n";
        break;
      case NODE_HSV:
        emit_node("SVMNodeHSV", node_type, data_pos, sizeof(SVMNodeHSV) / 4);
        body += "  svm_node_hsv(stack, _n);\n";
        break;
      case NODE_CLOSURE_HOLDOUT:
        emit_node(
            "SVMNodeClosureHoldout", node_type, data_pos, sizeof(SVMNodeClosureHoldout) / 4);
        body += "  svm_node_closure_holdout(sd, stack, closure_weight, _n);\n";
        break;
      case NODE_FRESNEL:
        emit_node("SVMNodeFresnel", node_type, data_pos, sizeof(SVMNodeFresnel) / 4);
        body += "  svm_node_fresnel(sd, stack, _n);\n";
        break;
      case NODE_LAYER_WEIGHT:
        emit_node("SVMNodeLayerWeight", node_type, data_pos, sizeof(SVMNodeLayerWeight) / 4);
        body += "  svm_node_layer_weight(sd, stack, _n);\n";
        break;
      case NODE_CLOSURE_VOLUME:
        if (shader_type == SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeClosureVolume", node_type, data_pos, sizeof(SVMNodeClosureVolume) / 4);
          body += "  IF_KERNEL_NODES_FEATURE(VOLUME) { "
                  "svm_node_closure_volume<SHADER_TYPE_VOLUME>("
                  "kg, sd, stack, closure_weight, _n); }\n";
        }
        break;
      case NODE_VOLUME_COEFFICIENTS:
        if (shader_type == SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeVolumeCoefficients",
                    node_type,
                    data_pos,
                    sizeof(SVMNodeVolumeCoefficients) / 4);
          body += "  IF_KERNEL_NODES_FEATURE(VOLUME) { "
                  "svm_node_volume_coefficients<SHADER_TYPE_VOLUME>("
                  "kg, sd, stack, closure_weight, _n, path_visibility, path_flag); }\n";
        }
        break;
      case NODE_PRINCIPLED_VOLUME:
        if (shader_type == SHADER_TYPE_VOLUME) {
          emit_node(
              "SVMNodePrincipledVolume", node_type, data_pos, sizeof(SVMNodePrincipledVolume) / 4);
          body += "  IF_KERNEL_NODES_FEATURE(VOLUME) { "
                  "svm_node_principled_volume<SHADER_TYPE_VOLUME>("
                  "kg, sd, stack, closure_weight, _n, path_visibility, path_flag); }\n";
        }
        break;
      case NODE_MATH:
        emit_node("SVMNodeMath", node_type, data_pos, sizeof(SVMNodeMath) / 4);
        body += "  svm_node_math(stack, _n);\n";
        break;
      case NODE_BOOLEAN_MATH:
        emit_node("SVMNodeBooleanMath", node_type, data_pos, sizeof(SVMNodeBooleanMath) / 4);
        body += "  svm_node_boolean_math(stack, _n);\n";
        break;
      case NODE_INTEGER_MATH:
        emit_node("SVMNodeIntegerMath", node_type, data_pos, sizeof(SVMNodeIntegerMath) / 4);
        body += "  svm_node_integer_math(stack, _n);\n";
        break;
      case NODE_VECTOR_MATH:
        emit_node("SVMNodeVectorMath", node_type, data_pos, sizeof(SVMNodeVectorMath) / 4);
        body += "  svm_node_vector_math<float3>(stack, _n);\n";
        break;
      case NODE_VECTOR_MATH_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeVectorMath", node_type, data_pos, sizeof(SVMNodeVectorMath) / 4);
          body += "  svm_node_vector_math<dual3>(stack, _n);\n";
        }
        break;
      case NODE_RGB_RAMP: {
        const int head_w = (int)(sizeof(SVMNodeRGBRamp) / sizeof(uint));
        emit_node("SVMNodeRGBRamp", node_type, data_pos, head_w);
        body += string_printf(
            "  svm_node_rgb_ramp(kg, stack, _n, _base+%d);\n", data_pos + head_w - start_offset);
        break;
      }
      case NODE_GAMMA:
        emit_node("SVMNodeGamma", node_type, data_pos, sizeof(SVMNodeGamma) / 4);
        body += "  svm_node_gamma(stack, _n);\n";
        break;
      case NODE_BRIGHTCONTRAST:
        emit_node("SVMNodeBrightContrast", node_type, data_pos, sizeof(SVMNodeBrightContrast) / 4);
        body += "  svm_node_brightness(stack, _n);\n";
        break;
      case NODE_LIGHT_PATH:
        emit_node("SVMNodeLightPath", node_type, data_pos, sizeof(SVMNodeLightPath) / 4);
        body += "  svm_node_light_path<node_feature_mask>("
                "kg, state, sd, stack, _n, path_visibility, path_flag);\n";
        break;
      case NODE_OBJECT_INFO:
        emit_node("SVMNodeObjectInfo", node_type, data_pos, sizeof(SVMNodeObjectInfo) / 4);
        body += "  svm_node_object_info(kg, sd, stack, _n);\n";
        break;
      case NODE_PARTICLE_INFO:
        emit_node("SVMNodeParticleInfo", node_type, data_pos, sizeof(SVMNodeParticleInfo) / 4);
        body += "  svm_node_particle_info(kg, sd, stack, _n);\n";
        break;
      case NODE_HAIR_INFO:
        emit_node("SVMNodeHairInfo", node_type, data_pos, sizeof(SVMNodeHairInfo) / 4);
        body += "  svm_node_hair_info(kg, sd, stack, _n);\n";
        break;
      case NODE_POINT_INFO:
        emit_node("SVMNodePointInfo", node_type, data_pos, sizeof(SVMNodePointInfo) / 4);
        body += "  svm_node_point_info(kg, sd, stack, _n);\n";
        break;
      case NODE_TEXTURE_MAPPING:
        emit_node("SVMNodeTextureMapping", node_type, data_pos, sizeof(SVMNodeTextureMapping) / 4);
        body += "  svm_node_texture_mapping<float3>(stack, _n);\n";
        break;
      case NODE_TEXTURE_MAPPING_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node(
              "SVMNodeTextureMapping", node_type, data_pos, sizeof(SVMNodeTextureMapping) / 4);
          body += "  svm_node_texture_mapping<dual3>(stack, _n);\n";
        }
        break;
      case NODE_MAPPING:
        emit_node("SVMNodeMapping", node_type, data_pos, sizeof(SVMNodeMapping) / 4);
        body += "  svm_node_mapping<float3>(stack, _n);\n";
        break;
      case NODE_MAPPING_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeMapping", node_type, data_pos, sizeof(SVMNodeMapping) / 4);
          body += "  svm_node_mapping<dual3>(stack, _n);\n";
        }
        break;
      case NODE_MIN_MAX:
        emit_node("SVMNodeMinMax", node_type, data_pos, sizeof(SVMNodeMinMax) / 4);
        body += "  svm_node_min_max(stack, _n);\n";
        break;
      case NODE_CAMERA:
        emit_node("SVMNodeCamera", node_type, data_pos, sizeof(SVMNodeCamera) / 4);
        body += "  svm_node_camera(kg, sd, stack, _n);\n";
        break;
      case NODE_TEX_ENVIRONMENT:
        emit_node("SVMNodeTexEnvironment", node_type, data_pos, sizeof(SVMNodeTexEnvironment) / 4);
        body += "  svm_node_tex_environment<float3>(kg, sd, stack, _n);\n";
        break;
      case NODE_TEX_ENVIRONMENT_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node(
              "SVMNodeTexEnvironment", node_type, data_pos, sizeof(SVMNodeTexEnvironment) / 4);
          body += "  svm_node_tex_environment<dual3>(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_TEX_SKY: {
        const int head_w = (int)(sizeof(SVMNodeTexSky) / sizeof(uint));
        emit_node("SVMNodeTexSky", node_type, data_pos, head_w);
        body += string_printf("  svm_node_tex_sky(kg, sd, path_flag, stack, _n, _base+%d);\n",
                              data_pos + head_w - start_offset);
        break;
      }
      case NODE_TEX_GRADIENT:
        emit_node("SVMNodeTexGradient", node_type, data_pos, sizeof(SVMNodeTexGradient) / 4);
        body += "  svm_node_tex_gradient(stack, _n);\n";
        break;
      case NODE_TEX_VORONOI: {
        SVMNodeTexVoronoi d;
        memcpy(&d, &nodes[data_pos], sizeof(d));
        emit_node("SVMNodeTexVoronoi", node_type, data_pos, sizeof(SVMNodeTexVoronoi) / 4);
        if (d.dimensions >= 1 && d.dimensions <= 4 && (uint)d.feature <= 4u && (uint)d.metric <= 3u)
        {
          body += string_printf(
              "  svm_node_tex_voronoi_spec<node_feature_mask, %d, %d, %d, %s>(stack, _n);\n",
              (int)d.dimensions,
              (int)d.feature,
              (int)d.metric,
              d.normalize ? "true" : "false");
        }
        else {
          body += "  svm_node_tex_voronoi<node_feature_mask>(stack, _n);\n";
        }
        break;
      }
      case NODE_TEX_GABOR:
        emit_node("SVMNodeTexGabor", node_type, data_pos, sizeof(SVMNodeTexGabor) / 4);
        body += "  svm_node_tex_gabor(stack, _n);\n";
        break;
      case NODE_TEX_WAVE:
        emit_node("SVMNodeTexWave", node_type, data_pos, sizeof(SVMNodeTexWave) / 4);
        body += "  svm_node_tex_wave(stack, _n);\n";
        break;
      case NODE_TEX_MAGIC:
        emit_node("SVMNodeTexMagic", node_type, data_pos, sizeof(SVMNodeTexMagic) / 4);
        body += "  svm_node_tex_magic(stack, _n);\n";
        break;
      case NODE_TEX_CHECKER:
        emit_node("SVMNodeTexChecker", node_type, data_pos, sizeof(SVMNodeTexChecker) / 4);
        body += "  svm_node_tex_checker(stack, _n);\n";
        break;
      case NODE_TEX_BRICK:
        emit_node("SVMNodeTexBrick", node_type, data_pos, sizeof(SVMNodeTexBrick) / 4);
        body += "  svm_node_tex_brick(stack, _n);\n";
        break;
      case NODE_TEX_WHITE_NOISE:
        emit_node("SVMNodeTexWhiteNoise", node_type, data_pos, sizeof(SVMNodeTexWhiteNoise) / 4);
        body += "  svm_node_tex_white_noise(stack, _n);\n";
        break;
      case NODE_NORMAL:
        emit_node("SVMNodeNormal", node_type, data_pos, sizeof(SVMNodeNormal) / 4);
        body += "  svm_node_normal(stack, _n);\n";
        break;
      case NODE_LIGHT_FALLOFF:
        emit_node("SVMNodeLightFalloff", node_type, data_pos, sizeof(SVMNodeLightFalloff) / 4);
        body += "  svm_node_light_falloff(sd, stack, _n);\n";
        break;
      case NODE_IES:
        emit_node("SVMNodeIES", node_type, data_pos, sizeof(SVMNodeIES) / 4);
        body += "  svm_node_ies(kg, sd, stack, _n);\n";
        break;
      case NODE_CURVES: {
        const int head_w = (int)(sizeof(SVMNodeCurves) / sizeof(uint));
        emit_node("SVMNodeCurves", node_type, data_pos, head_w);
        body += string_printf(
            "  svm_node_curves(kg, stack, _n, _base+%d);\n", data_pos + head_w - start_offset);
        break;
      }
      case NODE_TANGENT:
        emit_node("SVMNodeTangent", node_type, data_pos, sizeof(SVMNodeTangent) / 4);
        body += "  svm_node_tangent<float3>(kg, sd, stack, _n);\n";
        break;
      case NODE_TANGENT_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeTangent", node_type, data_pos, sizeof(SVMNodeTangent) / 4);
          body += "  svm_node_tangent<dual3>(kg, sd, stack, _n);\n";
        }
        break;
      case NODE_NORMAL_MAP:
        emit_node("SVMNodeNormalMap", node_type, data_pos, sizeof(SVMNodeNormalMap) / 4);
        body += "  svm_node_normal_map(kg, sd, stack, _n);\n";
        break;
      case NODE_RADIAL_TILING:
        emit_node("SVMNodeRadialTiling", node_type, data_pos, sizeof(SVMNodeRadialTiling) / 4);
        body += "  svm_node_radial_tiling<node_feature_mask>(stack, _n);\n";
        break;
      case NODE_INVERT:
        emit_node("SVMNodeInvert", node_type, data_pos, sizeof(SVMNodeInvert) / 4);
        body += "  svm_node_invert(stack, _n);\n";
        break;
      case NODE_MIX:
        emit_node("SVMNodeMix", node_type, data_pos, sizeof(SVMNodeMix) / 4);
        body += "  svm_node_mix(stack, _n);\n";
        break;
      case NODE_SEPARATE_COLOR:
        emit_node("SVMNodeSeparateColor", node_type, data_pos, sizeof(SVMNodeSeparateColor) / 4);
        body += "  svm_node_separate_color(stack, _n);\n";
        break;
      case NODE_COMBINE_COLOR:
        emit_node("SVMNodeCombineColor", node_type, data_pos, sizeof(SVMNodeCombineColor) / 4);
        body += "  svm_node_combine_color(stack, _n);\n";
        break;
      case NODE_SEPARATE_VECTOR:
        emit_node("SVMNodeSeparateVector", node_type, data_pos, sizeof(SVMNodeSeparateVector) / 4);
        body += "  svm_node_separate_vector<float3>(stack, _n);\n";
        break;
      case NODE_SEPARATE_VECTOR_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node(
              "SVMNodeSeparateVector", node_type, data_pos, sizeof(SVMNodeSeparateVector) / 4);
          body += "  svm_node_separate_vector<dual3>(stack, _n);\n";
        }
        break;
      case NODE_COMBINE_VECTOR:
        emit_node("SVMNodeCombineVector", node_type, data_pos, sizeof(SVMNodeCombineVector) / 4);
        body += "  svm_node_combine_vector<float3>(stack, _n);\n";
        break;
      case NODE_COMBINE_VECTOR_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeCombineVector", node_type, data_pos, sizeof(SVMNodeCombineVector) / 4);
          body += "  svm_node_combine_vector<dual3>(stack, _n);\n";
        }
        break;
      case NODE_GET_VECTOR_COMPONENT:
        emit_node(
            "SVMNodeGetVectorComponent", node_type, data_pos, sizeof(SVMNodeGetVectorComponent) / 4);
        body += "  svm_node_get_vector_component<float3>(stack, _n);\n";
        break;
      case NODE_GET_VECTOR_COMPONENT_DERIVATIVE:
        if (shader_type != SHADER_TYPE_VOLUME) {
          emit_node("SVMNodeGetVectorComponent",
                    node_type,
                    data_pos,
                    sizeof(SVMNodeGetVectorComponent) / 4);
          body += "  svm_node_get_vector_component<dual3>(stack, _n);\n";
        }
        break;
      case NODE_VECTOR_ROTATE:
        emit_node("SVMNodeVectorRotate", node_type, data_pos, sizeof(SVMNodeVectorRotate) / 4);
        body += "  svm_node_vector_rotate(stack, _n);\n";
        break;
      case NODE_VECTOR_TRANSFORM:
        emit_node("SVMNodeVectorTransform", node_type, data_pos, sizeof(SVMNodeVectorTransform) / 4);
        body += "  svm_node_vector_transform(kg, sd, stack, _n);\n";
        break;
      case NODE_WIREFRAME:
        emit_node("SVMNodeWireframe", node_type, data_pos, sizeof(SVMNodeWireframe) / 4);
        body += "  svm_node_wireframe(kg, sd, stack, _n);\n";
        break;
      case NODE_WAVELENGTH:
        emit_node("SVMNodeWavelength", node_type, data_pos, sizeof(SVMNodeWavelength) / 4);
        body += "  svm_node_wavelength(kg, stack, _n);\n";
        break;
      case NODE_BLACKBODY:
        emit_node("SVMNodeBlackbody", node_type, data_pos, sizeof(SVMNodeBlackbody) / 4);
        body += "  svm_node_blackbody(kg, stack, _n);\n";
        break;
      case NODE_MAP_RANGE:
        emit_node("SVMNodeMapRange", node_type, data_pos, sizeof(SVMNodeMapRange) / 4);
        body += "  svm_node_map_range(stack, _n);\n";
        break;
      case NODE_VECTOR_MAP_RANGE:
        emit_node("SVMNodeVectorMapRange", node_type, data_pos, sizeof(SVMNodeVectorMapRange) / 4);
        body += "  svm_node_vector_map_range(stack, _n);\n";
        break;
      case NODE_CLAMP:
        emit_node("SVMNodeClamp", node_type, data_pos, sizeof(SVMNodeClamp) / 4);
        body += "  svm_node_clamp(stack, _n);\n";
        break;
      case NODE_BEVEL:
        if (spec_features & KERNEL_FEATURE_NODE_RAYTRACE) {
          emit_node("SVMNodeBevel", node_type, data_pos, sizeof(SVMNodeBevel) / 4);
          body += "  svm_node_bevel<node_feature_mask>(kg, state, sd, stack, _n);\n";
        }
        break;
      case NODE_AMBIENT_OCCLUSION:
        if (spec_features & KERNEL_FEATURE_NODE_RAYTRACE) {
          emit_node("SVMNodeAmbientOcclusion",
                    node_type,
                    data_pos,
                    sizeof(SVMNodeAmbientOcclusion) / 4);
          body += "  svm_node_ao<node_feature_mask>(kg, state, sd, stack, _n);\n";
        }
        break;
      case NODE_RAYCAST:
        if (spec_features & KERNEL_FEATURE_NODE_RAYTRACE) {
          const int head_w = (int)(sizeof(SVMNodeRaycast) / sizeof(uint));
          emit_node("SVMNodeRaycast", node_type, data_pos, head_w);
          body += string_printf(
              "  svm_node_raycast<node_feature_mask>(kg, state, sd, stack, _n, _base+%d);\n",
              data_pos + head_w - start_offset);
        }
        break;
      case NODE_AOV_START:
        body += "  if (!svm_node_aov_check(path_flag, render_buffer)) return;\n";
        break;
      case NODE_AOV_COLOR:
        emit_node("SVMNodeAOVColor", node_type, data_pos, sizeof(SVMNodeAOVColor) / 4);
        body += "  svm_node_aov_color<node_feature_mask>(kg, sd, state, stack, _n, render_buffer);\n";
        break;
      case NODE_AOV_VALUE:
        emit_node("SVMNodeAOVValue", node_type, data_pos, sizeof(SVMNodeAOVValue) / 4);
        body += "  svm_node_aov_value<node_feature_mask>(kg, sd, state, stack, _n, render_buffer);\n";
        break;
      case NODE_FLOAT_CURVE: {
        const int head_w = (int)(sizeof(SVMNodeFloatCurve) / sizeof(uint));
        emit_node("SVMNodeFloatCurve", node_type, data_pos, head_w);
        body += string_printf(
            "  svm_node_curve(kg, stack, _n, _base+%d);\n", data_pos + head_w - start_offset);
        break;
      }
      case NODE_MIX_COLOR:
        emit_node("SVMNodeMixColor", node_type, data_pos, sizeof(SVMNodeMixColor) / 4);
        body += "  svm_node_mix_color(stack, _n);\n";
        break;
      case NODE_MIX_FLOAT:
        emit_node("SVMNodeMixFloat", node_type, data_pos, sizeof(SVMNodeMixFloat) / 4);
        body += "  svm_node_mix_float(stack, _n);\n";
        break;
      case NODE_MIX_VECTOR:
        emit_node("SVMNodeMixVector", node_type, data_pos, sizeof(SVMNodeMixVector) / 4);
        body += "  svm_node_mix_vector(stack, _n);\n";
        break;
      case NODE_MIX_VECTOR_NON_UNIFORM:
        emit_node("SVMNodeMixVectorNonUniform",
                  node_type,
                  data_pos,
                  sizeof(SVMNodeMixVectorNonUniform) / 4);
        body += "  svm_node_mix_vector_non_uniform(stack, _n);\n";
        break;
      case NODE_SCENE_TIME:
        emit_node("SVMNodeSceneTime", node_type, data_pos, sizeof(SVMNodeSceneTime) / 4);
        body += "  svm_node_scene_time(kg, stack, _n);\n";
        break;
      default:
        return false;
    }
    body += "}\n";

    pos += step;
  }

  out_body = std::move(body);
  out_num_nodes = num_nodes;
  out_is_heavy = is_heavy;
  return true;
}

}  // namespace

static bool svm_jit_is_derivative_node(const uint node_type)
{
  switch (node_type) {
#define SHADER_NODE_TYPE(name)
#define SHADER_NODE_TYPE_DERIVATIVE(name) case name##_DERIVATIVE:
#include "kernel/svm/node_types_template.h"
#undef SHADER_NODE_TYPE
#undef SHADER_NODE_TYPE_DERIVATIVE
    case NODE_ENTER_BUMP_EVAL:
    case NODE_LEAVE_BUMP_EVAL:
    case NODE_SET_BUMP:
      return true;
    default:
      return false;
  }
}

static CudaSvmSceneScan cuda_svm_scan_scene(Scene *scene,
                                            const uint64_t spec_features,
                                            const bool has_tiled_images)
{
  CudaSvmSceneScan scan;
  const bool has_lp_feature = ((spec_features & KERNEL_FEATURE_NODE_LIGHT_PATH) != 0);
  scan.shadow_uses_light_path = has_lp_feature;
  scan.uses_diffuse_bounce = has_lp_feature;
  scan.uses_glossy_bounce = has_lp_feature;
  scan.uses_transmission_bounce = has_lp_feature;
  if (!scene || !scene->dscene.svm_nodes.data() || scene->dscene.svm_nodes.size() == 0) {
    return scan;
  }

  const int *nodes = scene->dscene.svm_nodes.data();
  const int total_words = (int)scene->dscene.svm_nodes.size();
  const int num_shaders = (int)scene->shaders.size();
  const int jump_node_size = 1 + (int)(sizeof(SVMNodeShaderJump) / sizeof(uint));
  if (num_shaders <= 0 || num_shaders * jump_node_size > total_words) {
    return scan;
  }

  const KernelShader *kshaders = (scene->dscene.shaders.data() != nullptr &&
                                  scene->dscene.shaders.size() >= (size_t)num_shaders) ?
                                     scene->dscene.shaders.data() :
                                     nullptr;

  /* Identify shaders that can execute in shadow/light_nee kernels. */
  set<int> shadow_or_light_ids;
  if (scene->dscene.lights.size() > 0 && scene->dscene.lights.data() == nullptr) {
    /* Conservative if lights array is unavailable on host. */
    for (int sid = 0; sid < num_shaders; sid++) {
      shadow_or_light_ids.insert(sid);
    }
  }
  else {
    const int bg_shader_id = scene->dscene.data.background.surface_shader & SHADER_MASK;
    if (bg_shader_id >= 0 && bg_shader_id < num_shaders) {
      shadow_or_light_ids.insert(bg_shader_id);
    }
    if ((spec_features & KERNEL_FEATURE_VOLUME) &&
        scene->dscene.data.background.volume_shader != SHADER_NONE)
    {
      const int bg_vol_id = scene->dscene.data.background.volume_shader & SHADER_MASK;
      if (bg_vol_id >= 0 && bg_vol_id < num_shaders) {
        shadow_or_light_ids.insert(bg_vol_id);
      }
    }
    if (scene->dscene.lights.data()) {
      const KernelLight *klights = scene->dscene.lights.data();
      const size_t num_klights = scene->dscene.lights.size();
      for (size_t li = 0; li < num_klights; li++) {
        const int sid = klights[li].shader_id & SHADER_MASK;
        if (sid >= 0 && sid < num_shaders) {
          shadow_or_light_ids.insert(sid);
        }
      }
    }
    if (scene->default_surface && scene->default_surface->id < (uint)num_shaders) {
      shadow_or_light_ids.insert((int)scene->default_surface->id);
    }
    if (scene->default_light && scene->default_light->id < (uint)num_shaders) {
      shadow_or_light_ids.insert((int)scene->default_light->id);
    }
    for (int i = 0; i < num_shaders; i++) {
      Shader *sh = scene->shaders[i];
      if (!sh || sh->id >= (uint)num_shaders) {
        continue;
      }
      const int sid = (int)sh->id;
      if (sh->emission_sampling != EMISSION_SAMPLING_NONE || !is_zero(sh->emission_estimate) ||
          sh->has_surface_transparent || sh->has_surface_shadow_transparency() ||
          ((spec_features & KERNEL_FEATURE_VOLUME) && sh->has_volume))
      {
        shadow_or_light_ids.insert(sid);
      }
    }
  }

  const bool has_hair = ((spec_features & KERNEL_FEATURE_HAIR) != 0);
  bool has_du_dv = has_tiled_images;
  bool has_non_bump_du_dv = has_tiled_images;
  bool has_dpdu_dpdv = has_tiled_images || has_hair;
  bool has_non_bump_dpdu_dpdv = has_tiled_images || has_hair;
  bool shadow_uses_light_path = false;
  bool has_wireframe = false;
  bool has_custom_normal = ((spec_features & (KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_HAIR)) !=
                            0);
  bool uses_diffuse_bounce = false;
  bool uses_glossy_bounce = false;
  bool uses_transmission_bounce = false;

  auto scan_graph = [&](const int start_offset,
                        bool &out_deriv,
                        bool &out_vec_disp,
                        bool &out_light_path,
                        bool &out_wireframe,
                        bool &out_custom_normal,
                        bool &out_lp_diffuse,
                        bool &out_lp_glossy,
                        bool &out_lp_transmission) -> bool {
    int pos = start_offset;
    int steps = 0;
    while (true) {
      if (pos < 0 || pos >= total_words || steps > 16384) {
        return false;
      }
      int jtarget = -1;
      bool dummy_heavy = false;
      const int step = svm_jit_node_size_words(nodes, total_words, pos, dummy_heavy, jtarget);
      if (step <= 0) {
        return false;
      }
      const uint node_type = (uint)nodes[pos];
      if (node_type == NODE_END) {
        return true;
      }
      if (svm_jit_is_derivative_node(node_type)) {
        out_deriv = true;
      }
      if (node_type == NODE_WIREFRAME) {
        out_wireframe = true;
      }
      if (node_type == NODE_SET_BUMP || node_type == NODE_CLOSURE_SET_NORMAL ||
          node_type == NODE_NORMAL_MAP || node_type == NODE_BEVEL ||
          node_type == NODE_SET_DISPLACEMENT || node_type == NODE_DISPLACEMENT ||
          node_type == NODE_VECTOR_DISPLACEMENT)
      {
        out_custom_normal = true;
      }
      if (node_type == NODE_VECTOR_DISPLACEMENT) {
        out_vec_disp = true;
      }
      if (node_type == NODE_GEOMETRY) {
        SVMNodeGeometry g;
        memcpy(&g, &nodes[pos + 1], sizeof(g));
        if (g.geom_type == NODE_GEOM_T) {
          out_vec_disp = true;
        }
      }
      if (node_type == NODE_CLOSURE_BSDF) {
        SVMNodeClosureBsdf bn;
        memcpy(&bn, &nodes[pos + 1], sizeof(bn));
        if (bn.closure_type == CLOSURE_BSDF_HAIR_REFLECTION_ID ||
            bn.closure_type == CLOSURE_BSDF_HAIR_TRANSMISSION_ID ||
            bn.closure_type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
            bn.closure_type == CLOSURE_BSDF_HAIR_HUANG_ID)
        {
          out_vec_disp = true;
        }
        const int dpos = pos + 1 + (int)(sizeof(SVMNodeClosureBsdf) / sizeof(uint));
        if (bn.closure_type == CLOSURE_BSDF_PRINCIPLED_ID) {
          if (dpos + (int)(sizeof(SVMNodePrincipledBsdfData) / sizeof(uint)) > total_words) {
            return false;
          }
          SVMNodePrincipledBsdfData pd;
          memcpy(&pd, &nodes[dpos], sizeof(pd));
          float sheen_w = 0.0f;
          memcpy(&sheen_w, &pd.sheen_weight.bits, sizeof(sheen_w));
          const bool has_sheen =
              ((pd.sheen_weight.bits & SVM_INPUT_STACK_OFFSET_MASK) ==
               SVM_INPUT_STACK_OFFSET_MASK) ||
              (sheen_w > 0.0f);
          if (pd.normal_offset != SVM_STACK_INVALID ||
              pd.coat_normal_offset != SVM_STACK_INVALID || has_sheen)
          {
            out_custom_normal = true;
          }
        }
        else if (bn.closure_type == CLOSURE_BSDF_DIFFUSE_ID ||
                 bn.closure_type == CLOSURE_BSDF_OREN_NAYAR_ID)
        {
          if (dpos + (int)(sizeof(SVMNodeDiffuseBsdfData) / sizeof(uint)) > total_words) {
            return false;
          }
          SVMNodeDiffuseBsdfData dd;
          memcpy(&dd, &nodes[dpos], sizeof(dd));
          if (dd.normal_offset != SVM_STACK_INVALID) {
            out_custom_normal = true;
          }
        }
        else if (bn.closure_type == CLOSURE_BSDF_BURLEY_ID ||
                 bn.closure_type == CLOSURE_BSDF_TRANSLUCENT_ID ||
                 bn.closure_type == CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID ||
                 bn.closure_type == CLOSURE_BSDF_SHEEN_ID ||
                 bn.closure_type == CLOSURE_BSDF_ASHIKHMIN_VELVET_ID ||
                 bn.closure_type == CLOSURE_BSDF_DIFFUSE_TOON_ID ||
                 bn.closure_type == CLOSURE_BSDF_DIFFUSE_RAMP_ID)
        {
          out_custom_normal = true;
        }
      }
      if (node_type == NODE_LIGHT_PATH) {
        if (pos + 1 + (int)(sizeof(SVMNodeLightPath) / sizeof(uint)) > total_words) {
          return false;
        }
        SVMNodeLightPath lp;
        memcpy(&lp, &nodes[pos + 1], sizeof(lp));
        if (lp.path_type == NODE_LP_ray_diffuse) {
          out_lp_diffuse = true;
          out_light_path = true;
        }
        else if (lp.path_type == NODE_LP_ray_glossy) {
          out_lp_glossy = true;
          out_light_path = true;
        }
        else if (lp.path_type == NODE_LP_ray_transmission) {
          out_lp_transmission = true;
          out_light_path = true;
        }
        else if (lp.path_type == NODE_LP_ray_transparent || lp.path_type == NODE_LP_ray_depth) {
          out_light_path = true;
        }
      }
      pos += step;
      steps++;
    }
  };

  for (int sid = 0; sid < num_shaders; sid++) {
    const int jbase = sid * jump_node_size;
    if ((uint)nodes[jbase] != NODE_SHADER_JUMP) {
      return scan;
    }
    SVMNodeShaderJump jump;
    memcpy(&jump, &nodes[jbase + 1], sizeof(jump));

    const bool is_bump = (kshaders != nullptr) && ((kshaders[sid].flags & SD_HAS_BUMP) != 0);
    const bool is_shadow_or_light = (shadow_or_light_ids.find(sid) != shadow_or_light_ids.end());

    bool deriv = false;
    bool vec_disp = false;
    bool light_path = false;
    bool wireframe = false;
    bool custom_normal = is_bump;
    if (!scan_graph(jump.offset_surface,
                    deriv,
                    vec_disp,
                    light_path,
                    wireframe,
                    custom_normal,
                    uses_diffuse_bounce,
                    uses_glossy_bounce,
                    uses_transmission_bounce))
    {
      return scan;
    }
    if ((spec_features & KERNEL_FEATURE_VOLUME) != 0) {
      bool vol_deriv = false;
      bool vol_vec_disp = false;
      bool vol_wireframe = false;
      bool vol_custom_normal = false;
      if (!scan_graph(jump.offset_volume,
                      vol_deriv,
                      vol_vec_disp,
                      light_path,
                      vol_wireframe,
                      vol_custom_normal,
                      uses_diffuse_bounce,
                      uses_glossy_bounce,
                      uses_transmission_bounce))
      {
        return scan;
      }
    }

    if (deriv) {
      has_du_dv = true;
      has_dpdu_dpdv = true;
      if (!is_bump) {
        has_non_bump_du_dv = true;
        has_non_bump_dpdu_dpdv = true;
      }
    }
    if (vec_disp) {
      has_dpdu_dpdv = true;
      has_non_bump_dpdu_dpdv = true;
    }
    if (wireframe) {
      has_wireframe = true;
    }
    if (custom_normal) {
      has_custom_normal = true;
    }
    if (is_shadow_or_light && light_path) {
      shadow_uses_light_path = true;
    }
  }

  scan.has_du_dv = has_du_dv;
  scan.has_non_bump_du_dv = has_non_bump_du_dv;
  scan.has_dpdu_dpdv = has_dpdu_dpdv;
  scan.has_non_bump_dpdu_dpdv = has_non_bump_dpdu_dpdv;
  scan.shadow_uses_light_path = shadow_uses_light_path;
  scan.has_wireframe = has_wireframe;
  scan.has_custom_normal = has_custom_normal;
  scan.uses_diffuse_bounce = uses_diffuse_bounce;
  scan.uses_glossy_bounce = uses_glossy_bounce;
  scan.uses_transmission_bounce = uses_transmission_bounce;
  return scan;
}

static CudaSvmJitResult cuda_svm_jit_generate(Scene *scene,
                                              const uint64_t spec_features,
                                              const int inline_max_nodes,
                                              const int inline_budget,
                                              const int max_shader_nodes,
                                              const int max_shaders,
                                              const bool parametric)
{
  CudaSvmJitResult res;
  if (!scene || !scene->dscene.svm_nodes.data() || scene->dscene.svm_nodes.size() == 0) {
    return res;
  }

  const int *nodes = scene->dscene.svm_nodes.data();
  const int total_words = (int)scene->dscene.svm_nodes.size();
  const int num_shaders = (int)scene->shaders.size();
  const int jump_node_size = 1 + (int)(sizeof(SVMNodeShaderJump) / sizeof(uint));
  if (num_shaders <= 0 || num_shaders * jump_node_size > total_words) {
    return res;
  }

  /* Collect shader ID sets per shading kernel category. */
  set<int> bg_ids;
  set<int> light_ids;
  set<int> shadow_ids;
  set<int> surface_ids;
  set<int> volume_ids;

  const int bg_shader_id = scene->dscene.data.background.surface_shader & SHADER_MASK;
  if (bg_shader_id >= 0 && bg_shader_id < num_shaders) {
    bg_ids.insert(bg_shader_id);
    light_ids.insert(bg_shader_id);
  }
  if ((spec_features & KERNEL_FEATURE_VOLUME) &&
      scene->dscene.data.background.volume_shader != SHADER_NONE)
  {
    const int bg_vol_id = scene->dscene.data.background.volume_shader & SHADER_MASK;
    if (bg_vol_id >= 0 && bg_vol_id < num_shaders) {
      volume_ids.insert(bg_vol_id);
    }
  }
  if (scene->dscene.lights.data()) {
    const KernelLight *klights = scene->dscene.lights.data();
    const size_t num_klights = scene->dscene.lights.size();
    for (size_t li = 0; li < num_klights; li++) {
      const int sid = klights[li].shader_id & SHADER_MASK;
      if (sid >= 0 && sid < num_shaders) {
        light_ids.insert(sid);
      }
    }
  }
  if (scene->default_surface && scene->default_surface->id < (uint)num_shaders) {
    surface_ids.insert((int)scene->default_surface->id);
    light_ids.insert((int)scene->default_surface->id);
  }
  if (scene->default_light && scene->default_light->id < (uint)num_shaders) {
    light_ids.insert((int)scene->default_light->id);
  }

  for (int i = 0; i < num_shaders; i++) {
    Shader *sh = scene->shaders[i];
    if (!sh || sh->id >= (uint)num_shaders) {
      continue;
    }
    const int sid = (int)sh->id;
    if (sh->has_surface) {
      surface_ids.insert(sid);
    }
    if (sh->emission_sampling != EMISSION_SAMPLING_NONE || !is_zero(sh->emission_estimate)) {
      light_ids.insert(sid);
    }
    if (sh->has_surface_transparent || sh->has_surface_shadow_transparency() ||
        (sh->has_surface && sh->has_volume))
    {
      shadow_ids.insert(sid);
    }
    if ((spec_features & KERNEL_FEATURE_VOLUME) && sh->has_volume) {
      volume_ids.insert(sid);
    }
  }

  set<int> all_ids;
  all_ids.insert(bg_ids.begin(), bg_ids.end());
  all_ids.insert(light_ids.begin(), light_ids.end());
  all_ids.insert(shadow_ids.begin(), shadow_ids.end());
  all_ids.insert(surface_ids.begin(), surface_ids.end());

  const int default_stack = scene->shader_manager ?
                                scene->shader_manager->get_max_svm_stack_usage() :
                                SVM_STACK_SIZE;

  struct CompiledFn {
    int fn_id = -1;
    string body;
    int num_nodes = 0;
    int use_count = 0;
    bool is_heavy = false;
    bool is_inline = false;
    bool used_by_surface = false;
  };

  map<string, int> body_hash_to_fn;
  vector<CompiledFn> unique_fns;
  map<int, int> shader_to_fn;
  map<int, int> shader_to_base;
  map<int, int> vol_shader_to_fn;
  map<int, int> vol_shader_to_base;

  auto register_fn = [&](string &&body,
                         const int n_nodes,
                         const bool is_heavy,
                         const bool used_by_surface) -> int {
    MD5Hash h;
    h.append(body);
    const string key = h.get_hex();
    auto it = body_hash_to_fn.find(key);
    if (it != body_hash_to_fn.end()) {
      const int fn_id = it->second;
      unique_fns[fn_id].use_count++;
      if (used_by_surface) {
        unique_fns[fn_id].used_by_surface = true;
      }
      return fn_id;
    }
    const int fn_id = (int)unique_fns.size();
    CompiledFn fn;
    fn.fn_id = fn_id;
    fn.body = std::move(body);
    fn.num_nodes = n_nodes;
    fn.use_count = 1;
    fn.is_heavy = is_heavy;
    fn.used_by_surface = used_by_surface;
    unique_fns.push_back(std::move(fn));
    body_hash_to_fn[key] = fn_id;
    return fn_id;
  };

  const bool allow_surface_jit = ((int)surface_ids.size() <= max_shaders);

  for (int sid : all_ids) {
    const bool in_small_set = (bg_ids.count(sid) || light_ids.count(sid) || shadow_ids.count(sid));
    if (!in_small_set && !allow_surface_jit) {
      continue;
    }

    const int jbase = sid * jump_node_size;
    if ((uint)nodes[jbase] != NODE_SHADER_JUMP) {
      continue;
    }
    SVMNodeShaderJump jump;
    memcpy(&jump, &nodes[jbase + 1], sizeof(jump));

    const int sh_stack = scene->shader_manager ?
                             scene->shader_manager->get_shader_svm_stack_usage(sid, default_stack) :
                             default_stack;

    string body;
    int n_nodes = 0;
    bool is_heavy = false;
    if (!svm_jit_compile_shader_body(nodes,
                                     total_words,
                                     jump.offset_surface,
                                     SHADER_TYPE_SURFACE,
                                     sh_stack,
                                     spec_features,
                                     max_shader_nodes,
                                     parametric,
                                     body,
                                     n_nodes,
                                     is_heavy))
    {
      continue;
    }

    const int fn_id = register_fn(std::move(body), n_nodes, is_heavy, true);
    shader_to_fn[sid] = fn_id;
    shader_to_base[sid] = jump.offset_surface;
  }

  for (int sid : volume_ids) {
    const int jbase = sid * jump_node_size;
    if ((uint)nodes[jbase] != NODE_SHADER_JUMP) {
      continue;
    }
    SVMNodeShaderJump jump;
    memcpy(&jump, &nodes[jbase + 1], sizeof(jump));

    const int sh_stack = scene->shader_manager ?
                             scene->shader_manager->get_shader_svm_stack_usage(sid, default_stack) :
                             default_stack;

    string body;
    int n_nodes = 0;
    bool is_heavy = false;
    if (!svm_jit_compile_shader_body(nodes,
                                     total_words,
                                     jump.offset_volume,
                                     SHADER_TYPE_VOLUME,
                                     sh_stack,
                                     spec_features,
                                     max_shader_nodes,
                                     parametric,
                                     body,
                                     n_nodes,
                                     is_heavy))
    {
      continue;
    }

    const int fn_id = register_fn(std::move(body), n_nodes, is_heavy, false);
    vol_shader_to_fn[sid] = fn_id;
    vol_shader_to_base[sid] = jump.offset_volume;
  }

  /* Cap inlined surface archetypes to keep NVRTC compile time bounded and I-cache tight.
   * Prioritize archetypes shared by the most shaders (and smallest node counts).
   * Volume-only archetypes are small and only called in shade_shadow/shade_volume. */
  vector<int> inline_candidates;
  int surface_unique_cnt = 0;
  for (int i = 0; i < (int)unique_fns.size(); i++) {
    if (unique_fns[i].used_by_surface) {
      surface_unique_cnt++;
      if (!unique_fns[i].is_heavy && unique_fns[i].num_nodes <= inline_max_nodes) {
        inline_candidates.push_back(i);
      }
    }
    else if (!unique_fns[i].is_heavy && unique_fns[i].num_nodes <= inline_max_nodes) {
      unique_fns[i].is_inline = true;
    }
  }
  std::sort(inline_candidates.begin(), inline_candidates.end(), [&](int a, int b) {
    if (unique_fns[a].use_count != unique_fns[b].use_count) {
      return unique_fns[a].use_count > unique_fns[b].use_count;
    }
    return unique_fns[a].num_nodes < unique_fns[b].num_nodes;
  });
  const int num_to_inline = min((int)inline_candidates.size(), inline_budget);
  for (int i = 0; i < num_to_inline; i++) {
    unique_fns[inline_candidates[i]].is_inline = true;
  }

  auto check_complete = [&](const set<int> &ids,
                            const map<int, int> &s2fn,
                            int &compiled_out) -> bool {
    compiled_out = 0;
    for (int sid : ids) {
      if (s2fn.count(sid)) {
        compiled_out++;
      }
    }
    return (compiled_out == (int)ids.size());
  };

  res.surface_total = (int)surface_ids.size();
  res.background_complete = check_complete(bg_ids, shader_to_fn, res.background_compiled);
  res.light_complete = check_complete(light_ids, shader_to_fn, res.light_compiled);
  res.shadow_complete = ((spec_features & KERNEL_FEATURE_MNEE) == 0) &&
                        check_complete(shadow_ids, shader_to_fn, res.shadow_compiled);
  res.surface_complete = allow_surface_jit &&
                         check_complete(surface_ids, shader_to_fn, res.surface_compiled);
  res.volume_complete = check_complete(volume_ids, vol_shader_to_fn, res.volume_compiled);
  res.surface_unique = surface_unique_cnt;
  res.surface_inlined = num_to_inline;

  if (unique_fns.empty()) {
    return res;
  }

  string code;
  code.reserve(unique_fns.size() * 2048 + 4096);

  /* Helpers for compile-time structural words and zero-branch __ldg parameter loads. */
  code += R"(
ccl_device_forceinline uint svm_jit_param_u(KernelGlobals kg, const int idx)
{
  return __ldg(reinterpret_cast<const uint *>(&kernel_data_fetch(svm_nodes, idx)));
}

ccl_device_forceinline uint svm_jit_param_f(KernelGlobals kg, const int idx)
{
  const uint u = __ldg(reinterpret_cast<const uint *>(&kernel_data_fetch(svm_nodes, idx)));
  __builtin_assume((u >> 8) != (SVM_INPUT_STACK_OFFSET_MASK >> 8));
  return u;
}

template<typename T, int N>
ccl_device_forceinline T svm_jit_load(const uint (&w)[N])
{
  static_assert(sizeof(T) == N * sizeof(uint));
  T _out;
  uint *_dst = reinterpret_cast<uint *>(&_out);
#pragma unroll
  for (int _i = 0; _i < N; _i++) {
    _dst[_i] = w[_i];
  }
  return _out;
}
)";

  /* Emit unique parametric archetype functions. */
  for (const CompiledFn &fn : unique_fns) {
    code += string_printf(
        "\ntemplate<uint64_t node_feature_mask, typename ConstIntegratorGenericState>\n"
        "%s void svm_jit_fn_%d(KernelGlobals kg,\n"
        "                      ConstIntegratorGenericState state,\n"
        "                      ccl_private ShaderData *sd,\n"
        "                      ccl_global float *render_buffer,\n"
        "                      const PathRayVisibility path_visibility,\n"
        "                      const uint32_t path_flag,\n"
        "                      const int _base)\n"
        "{\n",
        fn.is_inline ? "ccl_device_inline" : "ccl_device_noinline_always",
        fn.fn_id);
    code += fn.body;
    code += "}\n";
  }

  auto emit_dispatch = [&](const char *fn_name,
                           const set<int> &ids,
                           const map<int, int> &s2fn,
                           const map<int, int> &s2base,
                           const int jump_field_offset,
                           const bool complete) {
    /* Group shader IDs by archetype fn_id so every shader sharing an archetype shares ONE
     * single switch case body (one single inlined copy in PTX!). */
    map<int, vector<int>> fn_to_sids;
    for (int sid : ids) {
      auto it = s2fn.find(sid);
      if (it != s2fn.end()) {
        fn_to_sids[it->second].push_back(sid);
      }
    }

    code += string_printf(
        "\ntemplate<uint64_t node_feature_mask, typename ConstIntegratorGenericState>\n"
        "ccl_device_inline bool %s(KernelGlobals kg,\n"
        "                          ConstIntegratorGenericState state,\n"
        "                          ccl_private ShaderData *sd,\n"
        "                          ccl_global float *render_buffer,\n"
        "                          const PathRayVisibility path_visibility,\n"
        "                          const uint32_t path_flag)\n"
        "{\n",
        fn_name);
    if (fn_to_sids.empty()) {
      code += "  (void)kg; (void)state; (void)sd; (void)render_buffer;\n"
              "  (void)path_visibility; (void)path_flag;\n"
              "  return " +
              string(complete ? "true" : "false") + ";\n}\n";
      return;
    }
    if (fn_to_sids.size() == 1 && complete) {
      const int only_fn = fn_to_sids.begin()->first;
      const vector<int> &sids = fn_to_sids.begin()->second;
      if (sids.size() == 1) {
        code += string_printf(
            "  svm_jit_fn_%d<node_feature_mask>(kg, state, sd, render_buffer, path_visibility, "
            "path_flag, %d);\n"
            "  return true;\n}\n",
            only_fn,
            s2base.at(sids[0]));
      }
      else {
        code += string_printf(
            "  const int _base = __ldg(&kernel_data_fetch(svm_nodes, (sd->shader & SHADER_MASK) * "
            "%d + %d));\n"
            "  svm_jit_fn_%d<node_feature_mask>(kg, state, sd, render_buffer, path_visibility, "
            "path_flag, _base);\n"
            "  return true;\n}\n",
            jump_node_size,
            jump_field_offset,
            only_fn);
      }
      return;
    }

    code += string_printf(
        "  const int _sid = sd->shader & SHADER_MASK;\n"
        "  const int _base = __ldg(&kernel_data_fetch(svm_nodes, _sid * %d + %d));\n"
        "  switch (_sid) {\n",
        jump_node_size,
        jump_field_offset);
    for (const auto &kv : fn_to_sids) {
      for (int sid : kv.second) {
        code += string_printf("    case %d:\n", sid);
      }
      code += string_printf(
          "      svm_jit_fn_%d<node_feature_mask>(kg, state, sd, render_buffer, path_visibility, "
          "path_flag, _base);\n"
          "      return true;\n",
          kv.first);
    }
    code += "    default:\n";
    code += complete ? "      return true;\n" : "      return false;\n";
    code += "  }\n}\n";
  };

  emit_dispatch("svm_jit_eval_background", bg_ids, shader_to_fn, shader_to_base, 1, res.background_complete);
  emit_dispatch("svm_jit_eval_light", light_ids, shader_to_fn, shader_to_base, 1, res.light_complete);
  emit_dispatch("svm_jit_eval_shadow", shadow_ids, shader_to_fn, shader_to_base, 1, res.shadow_complete);
  emit_dispatch("svm_jit_eval_surface_main", surface_ids, shader_to_fn, shader_to_base, 1, res.surface_complete);
  emit_dispatch("svm_jit_eval_volume", volume_ids, vol_shader_to_fn, vol_shader_to_base, 2, res.volume_complete);

  code += string_printf(R"(
ccl_device_inline constexpr bool svm_jit_volume_complete()
{
  return %s;
}

template<uint64_t node_feature_mask>
ccl_device_inline constexpr bool svm_jit_surface_complete()
{
  if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_BACKGROUND) {
    return %s;
  }
  else if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT) {
    return %s;
  }
  else if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW) {
    return %s;
  }
  else {
    return %s;
  }
}

template<uint64_t node_feature_mask, typename ConstIntegratorGenericState>
ccl_device_inline bool svm_jit_eval_surface(KernelGlobals kg,
                                            ConstIntegratorGenericState state,
                                            ccl_private ShaderData *sd,
                                            ccl_global float *render_buffer,
                                            const PathRayVisibility path_visibility,
                                            const uint32_t path_flag)
{
  if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_BACKGROUND) {
    return svm_jit_eval_background<node_feature_mask>(
        kg, state, sd, render_buffer, path_visibility, path_flag);
  }
  else if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT) {
    return svm_jit_eval_light<node_feature_mask>(
        kg, state, sd, render_buffer, path_visibility, path_flag);
  }
  else if constexpr (node_feature_mask == KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW) {
    return svm_jit_eval_shadow<node_feature_mask>(
        kg, state, sd, render_buffer, path_visibility, path_flag);
  }
  else {
    return svm_jit_eval_surface_main<node_feature_mask>(
        kg, state, sd, render_buffer, path_visibility, path_flag);
  }
}
)",
                        res.volume_complete ? "true" : "false",
                        res.background_complete ? "true" : "false",
                        res.light_complete ? "true" : "false",
                        res.shadow_complete ? "true" : "false",
                        res.surface_complete ? "true" : "false");

  res.code = std::move(code);
  return res;
}

CCL_NAMESPACE_END
