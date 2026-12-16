/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include "device/cuda/kernel.h"
#  include "device/cuda/device_impl.h"

CCL_NAMESPACE_BEGIN

static void cuda_set_smem_carveout(CUDADevice *device, CUfunction fn, const int default_carveout)
{
  /* Kernels with large static shared memory (e.g. CUDA BVH4 ~15 KB SMEM top-of-stack)
   * get throttled to 1 block/SM under CU_FUNC_CACHE_PREFER_L1 because the driver picks
   * the minimum carveout that fits one block (16 KB on sm_89). Request enough carveout
   * (including sm_80+ 1 KB per-block reserved SMEM) to fit 2 concurrent blocks/SM while
   * preserving the rest of the unified cache as L1 (32 KB SMEM / 96 KB L1 on sm_89 ->
   * doubles active warps/SM from 8 to 16). */
  int static_smem = 0;
  if (cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn) == CUDA_SUCCESS &&
      static_smem >= 8192)
  {
    int max_smem_per_sm = 0;
    if (cuDeviceGetAttribute(&max_smem_per_sm,
                             CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
                             device->cuDevice) == CUDA_SUCCESS &&
        max_smem_per_sm > 0)
    {
      /* CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK = 111 (CUDA 11+, sm_80+). */
      int reserved_smem = 0;
      if (cuDeviceGetAttribute(
              &reserved_smem, static_cast<CUdevice_attribute>(111), device->cuDevice) !=
          CUDA_SUCCESS)
      {
        reserved_smem = (device->cuDevArchitecture >= 800) ? 1024 : 0;
      }
      /* Size the carveout for as many blocks as registers allow (at least 2), so kernels
       * register-capped for 3 blocks/SM are not throttled back to 2 by shared memory. */
      int target_blocks = 2;
      int num_regs = 0;
      int max_threads = 0;
      if (cuFuncGetAttribute(&num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn) == CUDA_SUCCESS &&
          cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn) ==
              CUDA_SUCCESS &&
          num_regs > 0 && max_threads >= 256)
      {
        const int regs_per_block = ((num_regs + 7) / 8) * 8 * 256;
        const int blocks_by_regs = 65536 / regs_per_block;
        const int blocks_by_smem = max_smem_per_sm / (static_smem + reserved_smem);
        /* At least one block; on SMs too small for two, fall back to the default carveout. */
        target_blocks = max(1, min(min(blocks_by_regs, blocks_by_smem), 6));
      }
      const int needed_for_2 = target_blocks * (static_smem + reserved_smem);
      if (target_blocks >= 2 && needed_for_2 <= max_smem_per_sm) {
        const int carveout = min(
            100, (int)(((int64_t)needed_for_2 * 100 + max_smem_per_sm - 1) / max_smem_per_sm));
        cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, carveout);
        return;
      }
    }
  }

  if (default_carveout >= 0) {
    cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, default_carveout);
  }
}

void CUDADeviceKernels::load(CUDADevice *device)
{
  CUmodule cuModule = device->cuModule;

  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; i++) {
    CUDADeviceKernel &kernel = kernels_[i];

    if (!device_kernel_has_gpu_function((DeviceKernel)i)) {
      continue;
    }

    const std::string function_name = std::string("kernel_gpu_") +
                                      device_kernel_as_string((DeviceKernel)i);
    cuda_device_assert(device,
                       cuModuleGetFunction(&kernel.function, cuModule, function_name.c_str()));

    if (kernel.function) {
      cuda_device_assert(device, cuFuncSetCacheConfig(kernel.function, CU_FUNC_CACHE_PREFER_L1));
      cuda_set_smem_carveout(device, kernel.function, -1);

      cuda_device_assert(
          device,
          cuOccupancyMaxPotentialBlockSize(
              &kernel.min_blocks, &kernel.num_threads_per_block, kernel.function, nullptr, 0, 0));
    }
    else {
      LOG_ERROR << "Unable to load kernel " << function_name;
    }

    generic_kernels_[i] = kernel;
  }

  loaded = true;
}

bool CUDADeviceKernels::override_kernel(CUDADevice *device,
                                        CUmodule module,
                                        const DeviceKernel kernel_id)
{
  const std::string function_name = std::string("kernel_gpu_") +
                                    device_kernel_as_string(kernel_id);
  CUfunction fn = nullptr;
  CUresult result = cuModuleGetFunction(&fn, module, function_name.c_str());
  if (result != CUDA_SUCCESS || fn == nullptr) {
    return false;
  }

  CUDADeviceKernel spec_kernel;
  spec_kernel.function = fn;
  cuda_device_assert(device, cuFuncSetCacheConfig(fn, CU_FUNC_CACHE_PREFER_L1));
  cuda_set_smem_carveout(device, fn, 0);

  int static_smem = 0;
  cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);

  if ((kernel_id == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST ||
       kernel_id == DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW) &&
      static_smem >= 8192)
  {
    /* Persistent BVH4 uses a fixed [kSmemDepth][256] SMEM stack and 32 KB carveout (2 blocks/SM).
     * Never let cuOccupancyMaxPotentialBlockSize pick a sub-256 block size (e.g. 160) that wastes
     * SMEM lanes and collapses runtime occupancy under the 2-block SMEM carveout. */
    spec_kernel.num_threads_per_block = 256;
    int blocks_per_sm = 0;
    if (cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fn, 256, 0) != CUDA_SUCCESS ||
        blocks_per_sm <= 0)
    {
      /* Persistent kernels fetch work through a global cursor, so any grid size is correct;
       * one resident block per SM is the safe lower bound. */
      blocks_per_sm = 1;
    }
    int num_sms = 1;
    cuDeviceGetAttribute(&num_sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device->cuDevice);
    spec_kernel.min_blocks = blocks_per_sm * max(num_sms, 1);
  }
  else {
    cuda_device_assert(
        device,
        cuOccupancyMaxPotentialBlockSize(
            &spec_kernel.min_blocks, &spec_kernel.num_threads_per_block, fn, nullptr, 0, 0));
  }

  int num_regs = 0;
  int local_bytes = 0;
  cuFuncGetAttribute(&num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
  cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
  LOG_INFO << "CUDA specialized kernel " << function_name << ": regs=" << num_regs
           << ", local=" << local_bytes << " B, smem=" << static_smem
           << " B, blk=" << spec_kernel.num_threads_per_block
           << ", min_blocks=" << spec_kernel.min_blocks;

  kernels_[(int)kernel_id] = spec_kernel;
  return true;
}

void CUDADeviceKernels::restore_generic()
{
  for (int i = 0; i < (int)DEVICE_KERNEL_NUM; i++) {
    kernels_[i] = generic_kernels_[i];
  }
}

const CUDADeviceKernel &CUDADeviceKernels::get(DeviceKernel kernel) const
{
  return kernels_[(int)kernel];
}

bool CUDADeviceKernels::available(DeviceKernel kernel) const
{
  return kernels_[(int)kernel].function != nullptr;
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
