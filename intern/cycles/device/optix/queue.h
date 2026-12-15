/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_OPTIX

#  include "device/cuda/queue.h"

CCL_NAMESPACE_BEGIN

class OptiXDevice;

/* Base class for CUDA queues. */
class OptiXDeviceQueue : public CUDADeviceQueue {
 public:
  OptiXDeviceQueue(OptiXDevice *device);
  ~OptiXDeviceQueue() override;

  void init_execution() override;

  bool enqueue(DeviceKernel kernel,
               const int work_size,
               const DeviceKernelArguments &args) override;

  bool synchronize() override;

 protected:
  static constexpr size_t kPinnedStagingBytes = 4096;

  uint8_t *pinned_staging_ = nullptr;
  size_t pinned_staging_used_ = 0;

  device_ptr cached_launch_params_ptr_ = 0;
  uint8_t cached_fields_mask_ = 0;
  device_ptr cached_path_index_array_ = 0;
  device_ptr cached_render_buffer_ = 0;
  device_ptr cached_shader_eval_cache_miss_ = 0;
  device_ptr cached_indirect_work_size_ = 0;
  int32_t cached_shader_eval_offset_ = 0;
  int32_t cached_num_tiles_ = 0;
  int32_t cached_max_tile_work_size_ = 0;
};

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
