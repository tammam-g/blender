/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Scene-specialized CUDA shading kernel entry points (compiled via NVRTC). */

#ifdef __CUDA_ARCH__

#  define __KERNEL_SPEC_MODULE__ 1

#  include "kernel/device/cuda/compat.h"
#  include "kernel/device/cuda/config.h"
#  include "kernel/device/cuda/globals.h"

/* __CUDA_SPEC_CONSTANTS__ */

#  include "kernel/device/gpu/image.h"

#  include "kernel/sample/lcg.h"
#  include "kernel/tables.h"

#  define __KERNEL_SPEC_COMPACT_STATES__
#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"

/* Include unconditionally before any #ifdef-guarded headers (e.g. __SHADER_RAYTRACE__ in svm.h)
 * so path_source_replace_includes does not #pragma-once swallow them inside disabled branches. */
#  include "util/math_intersect.h"
#  include "kernel/bvh/bvh.h"
#  include "kernel/geom/shader_data.h"
#  include "kernel/integrator/path_state.h"

#  ifndef __KERNEL_SPEC_FRESNEL_MASK__
#    define __KERNEL_SPEC_FRESNEL_MASK__ 0xffffffffu
#  endif
#  ifndef __KERNEL_SPEC_THIN_FILM__
#    define __KERNEL_SPEC_THIN_FILM__ 1
#  endif
#  ifndef __KERNEL_SPEC_ANISOTROPIC__
#    define __KERNEL_SPEC_ANISOTROPIC__ 1
#  endif
#  ifndef __KERNEL_SPEC_SHADOW_TERMINATOR_SHADING__
#    define __KERNEL_SPEC_SHADOW_TERMINATOR_SHADING__ 1
#  endif
#  ifndef __KERNEL_SPEC_SPLIT_REFLECT_GGX__
#    define __KERNEL_SPEC_SPLIT_REFLECT_GGX__ 1
#  endif

#  include "kernel/integrator/shade_background.h"
#  include "kernel/integrator/shade_light.h"
#  include "kernel/integrator/shade_shadow.h"
#  include "kernel/integrator/shade_surface.h"
#  ifdef __KERNEL_SPEC_BVH_INTERSECT__
#    include "kernel/integrator/intersect_closest.h"
#    include "kernel/integrator/intersect_shadow.h"
#    include "kernel/integrator/intersect_subsurface.h"
#    include "kernel/bvh/cuda_bvh4_persistent.h"
#  endif

#  ifndef GPU_SPEC_SURFACE_BLOCK_THREADS
#    define GPU_SPEC_SURFACE_BLOCK_THREADS 384
#  endif
#  ifndef GPU_SPEC_SURFACE_MIN_BLOCKS
#    define GPU_SPEC_SURFACE_MIN_BLOCKS 1
#  endif
#  ifndef GPU_SPEC_OTHER_BLOCK_THREADS
#    define GPU_SPEC_OTHER_BLOCK_THREADS 256
#  endif
#  ifndef GPU_SPEC_OTHER_MIN_BLOCKS
#    define GPU_SPEC_OTHER_MIN_BLOCKS 2
#  endif

#  define ccl_gpu_spec_kernel(block_threads, min_blocks) \
    extern "C" __global__ void __launch_bounds__(block_threads, min_blocks)

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_background,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_background(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_light_nee,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_light_nee(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_light_forward,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_light_forward(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_shadow,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_shadow(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_SURFACE_BLOCK_THREADS, GPU_SPEC_SURFACE_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_surface,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size,
                             const ccl_global int *d_work_size)
{
  const int global_index = ccl_gpu_global_id_x();
  const int active_work_size = (d_work_size) ? *d_work_size : work_size;

  if (ccl_gpu_kernel_within_bounds(global_index, active_work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_surface(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_compact_states,
                             const ccl_global int *active_terminated_states,
                             const int active_states_offset,
                             const int terminated_states_offset,
                             const ccl_global int *num_compact_states)
{
  const int global_index = ccl_gpu_global_id_x();
  const int work_size = *num_compact_states;

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int from_state = active_terminated_states[active_states_offset + global_index];
    const int to_state = active_terminated_states[terminated_states_offset + global_index];

    ccl_gpu_kernel_call(integrator_state_move(nullptr, to_state, from_state));
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(GPU_SPEC_OTHER_BLOCK_THREADS, GPU_SPEC_OTHER_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_compact_shadow_states,
                             const ccl_global int *active_terminated_states,
                             const int active_states_offset,
                             const int terminated_states_offset,
                             const ccl_global int *num_compact_states)
{
  const int global_index = ccl_gpu_global_id_x();
  const int work_size = *num_compact_states;

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int from_state = active_terminated_states[active_states_offset + global_index];
    const int to_state = active_terminated_states[terminated_states_offset + global_index];

    ccl_gpu_kernel_call(integrator_shadow_state_move(nullptr, to_state, from_state));
  }
}
ccl_gpu_kernel_postfix

#  ifdef __KERNEL_SPEC_BVH_INTERSECT__
/* 3 blocks/SM: caps registers at 80 (specialized closest needs ~82), raising resident warps from
 * 16 to 24 per SM; the host carveout logic sizes shared memory for 3 x 15 KB stacks. */
ccl_gpu_spec_kernel(256, 3)
    ccl_gpu_kernel_signature(integrator_intersect_closest,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  cuda_bvh4_intersect_closest_persistent(path_index_array, render_buffer, work_size);
}
ccl_gpu_kernel_postfix

ccl_gpu_spec_kernel(256, 2)
    ccl_gpu_kernel_signature(integrator_intersect_shadow,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  cuda_bvh4_intersect_shadow_persistent(path_index_array, render_buffer, work_size);
}
ccl_gpu_kernel_postfix

#    ifdef __SUBSURFACE__
/* Scene-specialized SSS: static triangle-only BVH and constant-folded scene features shrink the
 * random-walk + local BVH traversal compared to the generic 128-register cubin kernel. */
ccl_gpu_spec_kernel(256, 2)
    ccl_gpu_kernel_signature(integrator_intersect_subsurface,
                             const ccl_global int *path_index_array,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_intersect_subsurface(nullptr, state));
  }
}
ccl_gpu_kernel_postfix
#    endif
#  endif

#endif
