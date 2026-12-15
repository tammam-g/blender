/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/geom/attribute.h"
#include "kernel/geom/object.h"
#include "kernel/geom/primitive.h"

#include "kernel/svm/node_types.h"
#include "kernel/svm/util.h"

#include "kernel/util/differential.h"

CCL_NAMESPACE_BEGIN

/* Bump Eval Nodes */

struct SvmBumpSavedState {
  float3 P;
  float3 dx;
  float3 dy;
  float dP;
  bool has_attr;
};

ccl_device_spec_noinline SvmBumpSavedState svm_enter_bump_eval_setup(KernelGlobals kg,
                                                                     ccl_private ShaderData *sd)
{
  SvmBumpSavedState saved;
  saved.P = sd->P;
  saved.dP = sd->dP;
  saved.dx = zero_float3();
  saved.dy = zero_float3();
  saved.has_attr = false;

  /* Set position as if undisplaced. */
  const AttributeDescriptor desc = find_attribute(kg, sd, ATTR_STD_POSITION_UNDISPLACED);
  if (is_attribute_found(desc)) {
    dual3 attr = primitive_surface_attribute<dual3>(kg, sd, desc);
    object_position_transform(kg, sd, &attr);

    sd->P = attr.val;
    sd->dP = differential_make_compact(attr);

    saved.dx = attr.dx;
    saved.dy = attr.dy;
    saved.has_attr = true;

    /* Set normal as if undisplaced. Note this does not need to be restored,
     * because the bump evaluation will write to sd->N. */
    primitive_normal_set_undisplaced(kg, sd, desc.offset);
  }
  return saved;
}

ccl_device_jit_node_inline void svm_node_enter_bump_eval(KernelGlobals kg,
                                                  ccl_private ShaderData *sd,
                                                  ccl_private float *stack,
                                                  const ccl_global SVMNodeEnterBumpEval &node)
{
  const uint offset = node.state_offset;
  const SvmBumpSavedState saved = svm_enter_bump_eval_setup(kg, sd);

  /* save state */
  stack_store_float3(stack, offset + 0, saved.P);
  stack_store_float(stack, offset + 3, saved.dP);
  if (saved.has_attr) {
    /* Save the full differential, the compact form isn't enough for svm_node_set_bump. */
    stack_store_float3(stack, offset + 4, saved.dx);
    stack_store_float3(stack, offset + 7, saved.dy);
  }
}

ccl_device_jit_node_inline void svm_node_leave_bump_eval(ccl_private ShaderData *sd,
                                                  ccl_private float *stack,
                                                  const ccl_global SVMNodeLeaveBumpEval &node)
{
  const uint offset = node.state_offset;

  /* restore state */
  sd->P = stack_load_float3(stack, offset + 0);
  sd->dP = stack_load_float(stack, offset + 3);
}

CCL_NAMESPACE_END
