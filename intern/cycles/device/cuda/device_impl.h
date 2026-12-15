/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include <atomic>
#  include <thread>

#  include "device/cuda/kernel.h"
#  include "device/cuda/queue.h"
#  include "device/cuda/util.h"
#  include "device/device.h"

#  ifdef WITH_CUDA_DYNLOAD
#    include "cuew.h"
#  else
#    include <cuda.h>
#    include <cudaGL.h>
#  endif

CCL_NAMESPACE_BEGIN

class DeviceQueue;

class CUDADevice : public GPUDevice {

  friend class CUDAContextScope;

 public:
  CUdevice cuDevice;
  CUcontext cuContext;
  CUmodule cuModule;
  CUmodule cuModuleSpecialized = nullptr;
  bool specialized_active_ = false;
  string specialized_cache_key_;
  KernelData specialized_kernel_data_ = {};
  bool integrated_gpu = false;
  int pitch_alignment;
  int max_shared_mem_bytes = 0;
  int cuDevId;
  int cuDevArchitecture;
  bool first_error;
  int scene_max_shaders_ = 0;

  CUDADeviceKernels kernels;

  static bool have_precompiled_kernels();

  BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const override;

  void set_error(const string &error) override;

  CUDADevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless);

  ~CUDADevice() override;

  bool support_device(const uint64_t kernel_features);

  bool check_peer_access(Device *peer_device) override;

  bool use_adaptive_compilation();

  string compile_kernel_get_common_cflags(uint64_t kernel_features);

  string find_precompiled_cubin(const char *name);

  string compile_kernel(const string &cflags, const char *name, bool optix = false);

  void preload_kernels() override;
  void wait_preload_kernels();
  bool load_kernels(uint64_t kernel_features) override;
  void optimize_for_scene(Scene *scene) override;
  void reserve_local_memory(uint64_t kernel_features);

  /* All memory types. */
  void mem_alloc(device_memory &mem) override;
  void mem_copy_to(device_memory &mem) override;
  void mem_move_to_host(device_memory &mem) override;
  void mem_copy_from(
      device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem) override;
  void mem_zero(device_memory &mem) override;
  void mem_free(device_memory &mem) override;

  device_ptr mem_alloc_sub_ptr(device_memory &mem, const size_t offset, size_t /*size*/) override;

  /* Global memory. */
  void global_alloc(device_memory &mem);
  void global_copy_to(device_memory &mem);
  void global_free(device_memory &mem);

  /* Image memory. */
  void image_alloc(device_image &mem);
  void image_copy_to(device_image &mem);
  void image_free(device_image &mem);

  /* Device side memory. */
  GPUDevice::Mem *generic_alloc(device_memory &mem, const size_t pitch_padding = 0) override;
  void get_device_memory_info(size_t &total, size_t &free) override;
  bool alloc_device(void *&device_pointer, const size_t size) override;
  void free_device(void *device_pointer) override;

  /* Shared memory. */
  bool shared_alloc(void *&shared_pointer, const size_t size) override;
  void shared_free(void *shared_pointer, const size_t size) override;
  void *shared_to_device_pointer(const void *shared_pointer) override;

  /* Memory copy. */
  void copy_host_to_device(void *device_pointer, void *host_pointer, const size_t size) override;
  void const_copy_to(const char *name, void *host, const size_t size) override;
  bool supports_fast_d2h() const override
  {
    return true;
  }
  bool copy_device_ptr_to_host_fast(void *host_dst,
                                    device_ptr device_src,
                                    size_t num_bytes) override;

  bool should_use_graphics_interop(const GraphicsInteropDevice &interop_device,
                                   const bool log) override;

  unique_ptr<DeviceQueue> gpu_queue_create() override;

  int get_num_multiprocessors();
  int get_max_num_threads_per_multiprocessor();

 protected:
  bool ensure_pinned_staging_locked();
  bool copy_host_to_device_fast(CUdeviceptr device_dst, const void *host_src, size_t num_bytes);
  bool copy_host_to_device_2d_fast(CUdeviceptr device_dst,
                                   size_t dst_pitch,
                                   const void *host_src,
                                   size_t src_pitch,
                                   size_t height);

  thread_mutex pinned_staging_mutex_;
  CUstream pinned_d2h_stream_ = nullptr;
  CUevent pinned_d2h_events_[2] = {nullptr, nullptr};
  void *pinned_d2h_buf_[2] = {nullptr, nullptr};
  size_t pinned_d2h_chunk_bytes_ = 0;

  virtual bool needs_extra_preload() const
  {
    return false;
  }
  virtual void preload_extra_on_worker() {}

  std::thread preload_thread_;
  thread_mutex preload_mutex_;
  std::atomic<bool> preload_active_{false};
  bool preload_attempted_ = false;
  bool preload_cubin_attempted_ = false;
  bool preload_reserved_raytrace_ = false;
  CUresult preload_result_ = CUDA_SUCCESS;

  bool get_device_attribute(CUdevice_attribute attribute, int *value);
  int get_device_default_attribute(CUdevice_attribute attribute, const int default_value);
};

CCL_NAMESPACE_END

#endif
