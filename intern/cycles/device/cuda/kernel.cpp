/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include "device/cuda/kernel.h"
#  include "device/cuda/device_impl.h"

CCL_NAMESPACE_BEGIN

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
  cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 0);
  cuda_device_assert(
      device,
      cuOccupancyMaxPotentialBlockSize(
          &spec_kernel.min_blocks, &spec_kernel.num_threads_per_block, fn, nullptr, 0, 0));

  int num_regs = 0;
  int local_bytes = 0;
  cuFuncGetAttribute(&num_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
  cuFuncGetAttribute(&local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
  LOG_INFO << "CUDA specialized kernel " << function_name << ": regs=" << num_regs
           << ", local=" << local_bytes << " B, blk=" << spec_kernel.num_threads_per_block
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
