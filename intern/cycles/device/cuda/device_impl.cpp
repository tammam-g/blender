/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include <cmath>
#  include <cstdio>
#  include <cstdlib>
#  include <cstring>
#  include <iomanip>

#  ifdef WITH_OSL
#    include <OSL/oslversion.h>
#    include <OpenImageIO/oiioversion.h>
#  endif

#  include "device/cuda/device.h"
#  include "device/cuda/device_impl.h"
#  include "device/cuda/svm_jit.h"

#  include "scene/scene.h"
#  include "scene/shader.h"
#  include "scene/shader_graph.h"
#  include "scene/shader_nodes.h"

#  include "util/debug.h"
#  include "util/log.h"
#  include "util/md5.h"
#  include "util/path.h"
#  include "util/string.h"
#  include "util/system.h"
#  include "util/tbb.h"
#  include "util/time.h"
#  include "util/types.h"
#  include "util/types_image.h"

#  ifdef _WIN32
#    include "util/windows.h"
#  elif !defined(__APPLE__)
#    include <dlfcn.h>
#  endif

#  include "kernel/device/cuda/globals.h"

#  include "session/display_driver.h"

CCL_NAMESPACE_BEGIN

class CUDADevice;

bool CUDADevice::have_precompiled_kernels()
{
  string cubins_path = path_get("lib");
  return path_exists(cubins_path);
}

BVHLayoutMask CUDADevice::get_bvh_layout_mask(const uint64_t /*kernel_features*/) const
{
  return BVH_LAYOUT_BVH2;
}

void CUDADevice::set_error(const string &error)
{
  Device::set_error(error);

  if (first_error) {
    LOG_ERROR << "Refer to the Cycles GPU rendering documentation for possible solutions:\n"
                 "https://docs.blender.org/manual/en/latest/render/cycles/gpu_rendering.html\n";
    first_error = false;
  }
}

CUDADevice::CUDADevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless)
    : GPUDevice(info, stats, profiler, headless)
{
  /* Verify that base class types can be used with specific backend types */
  static_assert(sizeof(texMemObject) == sizeof(CUtexObject));
  static_assert(sizeof(arrayMemObject) == sizeof(CUarray));

  first_error = true;

  cuDevId = info.num;
  cuDevice = 0;
  cuContext = nullptr;

  cuModule = nullptr;

  need_image_info = false;

  pitch_alignment = 0;

  /* Initialize CUDA. */
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to initialize CUDA runtime (%s)", cuewErrorString(result)));
    return;
  }

  /* Setup device and context. */
  result = cuDeviceGet(&cuDevice, cuDevId);
  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to get CUDA device handle from ordinal (%s)",
                            cuewErrorString(result)));
    return;
  }

  /* CU_CTX_MAP_HOST for mapping host memory when out of device memory.
   * CU_CTX_LMEM_RESIZE_TO_MAX for reserving local memory ahead of render,
   * so we can predict which memory to map to host. */
  int value;
  cuda_assert(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY, cuDevice));
  can_map_host = value != 0;

  cuda_assert(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_INTEGRATED, cuDevice));
  integrated_gpu = value != 0;

  cuda_assert(cuDeviceGetAttribute(
      &pitch_alignment, CU_DEVICE_ATTRIBUTE_TEXTURE_PITCH_ALIGNMENT, cuDevice));

  cuda_assert(cuDeviceGetAttribute(
      &max_shared_mem_bytes, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, cuDevice));

  if (can_map_host) {
    init_host_memory();
  }

  /* Let a pending prewarm finish creating the context, rather than racing it. */
  device_cuda_prewarm_wait(cuDevId);

  int active = 0;
  unsigned int ctx_flags = 0;
  cuda_assert(cuDevicePrimaryCtxGetState(cuDevice, &ctx_flags, &active));

  /* Configure primary context only once. */
  if (active == 0) {
    ctx_flags |= CU_CTX_LMEM_RESIZE_TO_MAX;
    result = cuDevicePrimaryCtxSetFlags(cuDevice, ctx_flags);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE) {
      set_error(string_printf("Failed to configure CUDA context (%s)", cuewErrorString(result)));
      return;
    }
  }

  /* Create context. */
  result = cuDevicePrimaryCtxRetain(&cuContext, cuDevice);
  device_cuda_prewarm_release(cuDevId);

  if (result != CUDA_SUCCESS) {
    set_error(string_printf("Failed to retain CUDA context (%s)", cuewErrorString(result)));
    return;
  }

  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);
  cuDevArchitecture = major * 100 + minor * 10;
}

CUDADevice::~CUDADevice()
{
  wait_preload_kernels();
  image_info.free();
  if (cuContext) {
    const CUDAContextScope scope(this);
    for (int i = 0; i < 2; ++i) {
      if (pinned_d2h_buf_[i]) {
        cuMemFreeHost(pinned_d2h_buf_[i]);
        pinned_d2h_buf_[i] = nullptr;
      }
      if (pinned_d2h_events_[i]) {
        cuEventDestroy(pinned_d2h_events_[i]);
        pinned_d2h_events_[i] = nullptr;
      }
    }
    if (pinned_d2h_stream_) {
      cuStreamDestroy(pinned_d2h_stream_);
      pinned_d2h_stream_ = nullptr;
    }
    if (cuModuleSpecialized) {
      cuda_assert(cuModuleUnload(cuModuleSpecialized));
      cuModuleSpecialized = nullptr;
    }
  }
  if (cuModule) {
    cuda_assert(cuModuleUnload(cuModule));
  }
  cuda_assert(cuDevicePrimaryCtxRelease(cuDevice));
}

bool CUDADevice::support_device(const uint64_t /*kernel_features*/)
{
  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);

  /* We only support sm_50 and above */
  if (major < 5) {
    set_error(string_printf(
        "CUDA backend requires compute capability 5.0 or up, but found %d.%d.", major, minor));
    return false;
  }

  return true;
}

bool CUDADevice::check_peer_access(Device *peer_device)
{
  if (peer_device == this) {
    return false;
  }
  if (peer_device->info.type != DEVICE_CUDA && peer_device->info.type != DEVICE_OPTIX) {
    return false;
  }

  CUDADevice *const peer_device_cuda = static_cast<CUDADevice *>(peer_device);

  int can_access = 0;
  cuda_assert(cuDeviceCanAccessPeer(&can_access, cuDevice, peer_device_cuda->cuDevice));
  if (can_access == 0) {
    return false;
  }

  // Ensure array access over the link is possible as well (for 3D images)
  cuda_assert(cuDeviceGetP2PAttribute(&can_access,
                                      CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED,
                                      cuDevice,
                                      peer_device_cuda->cuDevice));
  if (can_access == 0) {
    return false;
  }

  // Enable peer access in both directions
  {
    const CUDAContextScope scope(this);
    CUresult result = cuCtxEnablePeerAccess(peer_device_cuda->cuContext, 0);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
      set_error(string_printf("Failed to enable peer access on CUDA context (%s)",
                              cuewErrorString(result)));
      return false;
    }
  }
  {
    const CUDAContextScope scope(peer_device_cuda);
    CUresult result = cuCtxEnablePeerAccess(cuContext, 0);
    if (result != CUDA_SUCCESS && result != CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
      set_error(string_printf("Failed to enable peer access on CUDA context (%s)",
                              cuewErrorString(result)));
      return false;
    }
  }

  return true;
}

bool CUDADevice::use_adaptive_compilation()
{
  return DebugFlags().cuda.adaptive_compile;
}

/* Common NVCC flags which stays the same regardless of shading model,
 * kernel sources md5 and only depends on compiler or compilation settings.
 */
string CUDADevice::compile_kernel_get_common_cflags(const uint64_t kernel_features)
{
  const int machine = system_cpu_bits();
  const string source_path = path_get("source");
  const string include_path = source_path;
  string cflags = string_printf(
      "-std=c++17 "
      "-m%d "
      "--ptxas-options=\"-v\" "
      "--use_fast_math "
      "-DNVCC "
      "-I\"%s\"",
      machine,
      include_path.c_str());
  if (use_adaptive_compilation()) {
    cflags += " -D__KERNEL_FEATURES__=" + to_string(kernel_features);
  }
  const char *extra_cflags = getenv("CYCLES_CUDA_EXTRA_CFLAGS");
  if (extra_cflags) {
    cflags += string(" ") + string(extra_cflags);
  }

#  ifdef WITH_NANOVDB
  cflags += " -DWITH_NANOVDB";
#  endif

#  ifdef WITH_OSL
  cflags += string_printf(
      " -DOSL_LIBRARY_VERSION_CODE=%d -DOIIO_VERSION=%d", OSL_LIBRARY_VERSION_CODE, OIIO_VERSION);
#  endif

#  ifdef WITH_CYCLES_DEBUG
  cflags += " -DWITH_CYCLES_DEBUG";
#  endif

  return cflags;
}

string CUDADevice::compile_kernel(const string &common_cflags, const char *name, bool optix)
{
  /* Compute kernel name. */
  int major, minor;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);

  if (optix) {
    /* CUDA 13 introduced PTX verification for compute_90+, which is not compatible with OptiX
     * device intrinsics, so avoid triggering it by targeting a lower version. */
    if (major >= 9) {
      major = 8;
      minor = 9;
    }
  }
  /* Attempt to use kernel provided with Blender. */
  else if (!use_adaptive_compilation()) {
    /* Binaries within a major version are compatible, so find the closest one. */
    int cubin_minor = minor;
    while (cubin_minor >= 0) {
      const string cubin = path_get(
          string_printf("lib/%s_sm_%d%d.cubin.zst", name, major, cubin_minor));
      LOG_INFO << "Testing for pre-compiled kernel " << cubin << ".";
      if (path_exists(cubin)) {
        LOG_INFO << "Using precompiled kernel.";
        return cubin;
      }

      cubin_minor--;
    }

    /* The driver can JIT-compile PTX generated for older generations, so find the closest one. */
    int ptx_major = major, ptx_minor = minor;
    while (ptx_major >= 5) {
      const string ptx = path_get(
          string_printf("lib/%s_compute_%d%d.ptx.zst", name, ptx_major, ptx_minor));
      LOG_INFO << "Testing for pre-compiled kernel " << ptx << ".";
      if (path_exists(ptx)) {
        LOG_INFO << "Using precompiled kernel.";
        return ptx;
      }

      if (ptx_minor > 0) {
        ptx_minor--;
      }
      else {
        ptx_major--;
        ptx_minor = 9;
      }
    }
  }

  /* Try to use locally compiled kernel. */
  string source_path = path_get("source");
  const string source_md5 = path_files_md5_hash(source_path);

  /* We include cflags into md5 so changing cuda toolkit or changing other
   * compiler command line arguments makes sure cubin gets re-built.
   */
  const string kernel_md5 = util_md5_string(source_md5 + common_cflags);

  const char *const kernel_ext = optix ? "ptx" : "cubin";
  const char *const kernel_arch = optix ? "compute" : "sm";
  const string cubin_file = string_printf(
      "cycles_%s_%s_%d%d_%s.%s", name, kernel_arch, major, minor, kernel_md5.c_str(), kernel_ext);
  const string cubin = path_cache_get(path_join("kernels", cubin_file));
  LOG_INFO << "Testing for locally compiled kernel " << cubin << ".";
  if (path_exists(cubin)) {
    LOG_INFO << "Using locally compiled kernel.";
    return cubin;
  }

#  ifdef _WIN32
  if (!use_adaptive_compilation() && have_precompiled_kernels()) {
    if (major < 5) {
      set_error(
          string_printf("CUDA backend requires compute capability 5.0 or up, but found %d.%d. "
                        "Your GPU is not supported.",
                        major,
                        minor));
    }
    else {
      set_error(
          string_printf("CUDA binary kernel for this graphics card compute "
                        "capability (%d.%d) not found.",
                        major,
                        minor));
    }
    return string();
  }
#  endif

  /* Compile. */
  const char *const nvcc = cuewCompilerPath();
  if (nvcc == nullptr) {
    set_error(
        "CUDA nvcc compiler not found. "
        "Install CUDA toolkit in default location.");
    return string();
  }

  const int nvcc_cuda_version = cuewCompilerVersion();
  LOG_INFO << "Found nvcc " << nvcc << ", CUDA version " << nvcc_cuda_version << ".";
  if (nvcc_cuda_version < 101) {
    LOG_ERROR << "Unsupported CUDA version " << nvcc_cuda_version / 10 << "."
              << nvcc_cuda_version % 10 << ", you need CUDA 10.1 or newer";
    return string();
  }
  if (!(nvcc_cuda_version >= 102 && nvcc_cuda_version < 130)) {
    LOG_ERROR << "CUDA version " << nvcc_cuda_version / 10 << "." << nvcc_cuda_version % 10
              << " detected, build may succeed but only CUDA 10.1 to 12 are officially supported.";
  }

  double starttime = time_dt();

  path_create_directories(cubin);

  source_path = path_join(
      path_join(source_path, "kernel"),
      path_join("device", path_join(optix ? "optix" : "cuda", string_printf("%s.cu", name))));

  string command = string_printf(
      "\"%s\" "
      "-arch=%s_%d%d "
      "--%s \"%s\" "
      "-o \"%s\" "
      "%s",
      nvcc,
      kernel_arch,
      major,
      minor,
      kernel_ext,
      source_path.c_str(),
      cubin.c_str(),
      common_cflags.c_str());

  LOG_INFO_IMPORTANT << "Compiling " << ((use_adaptive_compilation()) ? "adaptive " : "")
                     << "CUDA kernel ...";
  LOG_INFO_IMPORTANT << command;

#  ifdef _WIN32
  command = "call " + command;
#  endif
  if (system(command.c_str()) != 0) {
    set_error(
        "Failed to execute compilation command, "
        "see console for details.");
    return string();
  }

  /* Verify if compilation succeeded */
  if (!path_exists(cubin)) {
    set_error(
        "CUDA kernel compilation failed, "
        "see console for details.");
    return string();
  }

  LOG_INFO_IMPORTANT << "Kernel compilation finished in " << std::fixed << std::setprecision(2)
                     << time_dt() - starttime << "s";

  return cubin;
}

string CUDADevice::find_precompiled_cubin(const char *name)
{
  int major = 0, minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);

  /* Binaries within a major version are compatible, so find the closest one. */
  int cubin_minor = minor;
  while (cubin_minor >= 0) {
    const string cubin = path_get(
        string_printf("lib/%s_sm_%d%d.cubin.zst", name, major, cubin_minor));
    if (path_exists(cubin)) {
      return cubin;
    }
    cubin_minor--;
  }

  /* The driver can JIT-compile PTX generated for older generations, so find the closest one. */
  int ptx_major = major, ptx_minor = minor;
  while (ptx_major >= 5) {
    const string ptx = path_get(
        string_printf("lib/%s_compute_%d%d.ptx.zst", name, ptx_major, ptx_minor));
    if (path_exists(ptx)) {
      return ptx;
    }
    if (ptx_minor > 0) {
      ptx_minor--;
    }
    else {
      ptx_major--;
      ptx_minor = 9;
    }
  }

  return string();
}

void CUDADevice::preload_kernels()
{
  const thread_scoped_lock lock(preload_mutex_);
  if (preload_attempted_ || cuContext == nullptr) {
    return;
  }

  string cubin;
  if (cuModule == nullptr && !use_adaptive_compilation() && support_device(0)) {
    cubin = find_precompiled_cubin("kernel");
  }

  if (cubin.empty() && !needs_extra_preload()) {
    return;
  }

  preload_attempted_ = true;
  preload_cubin_attempted_ = !cubin.empty();
  preload_result_ = cubin.empty() ? CUDA_SUCCESS : CUDA_ERROR_UNKNOWN;
  preload_active_.store(true, std::memory_order_release);

  preload_thread_ = std::thread([this, cubin]() {
    std::thread extra_thread;
    if (needs_extra_preload()) {
      extra_thread = std::thread([this]() { preload_extra_on_worker(); });
    }
    CUmodule mod = nullptr;
    CUresult result = CUDA_SUCCESS;
    if (!cubin.empty()) {
      vector<uint8_t> cubin_data;
      result = CUDA_ERROR_FILE_NOT_FOUND;
      if (path_exists(cubin) && path_read_compressed_binary(cubin, cubin_data)) {
        cubin_data.push_back(0);
        const CUDAContextScope scope(this);
        result = cuModuleLoadData(&mod, cubin_data.data());
      }
      preload_result_ = result;
    }
    if (extra_thread.joinable()) {
      extra_thread.join();
    }
    if (mod != nullptr && result == CUDA_SUCCESS) {
      const CUDAContextScope scope(this);
      cuModule = mod;
      kernels.load(this);
      reserve_local_memory(0);
    }
  });
}

void CUDADevice::wait_preload_kernels()
{
  if (!preload_active_.load(std::memory_order_acquire)) {
    return;
  }
  const thread_scoped_lock lock(preload_mutex_);
  if (preload_thread_.joinable()) {
    preload_thread_.join();
  }
  preload_active_.store(false, std::memory_order_release);
}

bool CUDADevice::load_kernels(const uint64_t kernel_features)
{
  wait_preload_kernels();

  /* TODO(sergey): Support kernels re-load for CUDA devices adaptive compile.
   *
   * Currently re-loading kernel will invalidate memory pointers,
   * causing problems in cuCtxSynchronize.
   */
  if (cuModule) {
    if (preload_cubin_attempted_ && preload_result_ == CUDA_SUCCESS &&
        (kernel_features & KERNEL_FEATURE_NODE_RAYTRACE) != 0 && !preload_reserved_raytrace_)
    {
      reserve_local_memory(kernel_features);
      preload_reserved_raytrace_ = true;
    }
    else if (use_adaptive_compilation()) {
      LOG_INFO << "Skipping CUDA kernel reload for adaptive compilation, not currently supported.";
    }
    return true;
  }

  /* check if cuda init succeeded */
  if (cuContext == nullptr) {
    return false;
  }

  /* check if GPU is supported */
  if (!support_device(kernel_features)) {
    return false;
  }

  /* get kernel */
  const char *kernel_name = "kernel";
  string cflags = compile_kernel_get_common_cflags(kernel_features);
  string cubin = compile_kernel(cflags, kernel_name);
  if (cubin.empty()) {
    return false;
  }

  /* open module */
  CUDAContextScope scope(this);

  vector<uint8_t> cubin_data;
  CUresult result;

  if (path_exists(cubin) && path_read_compressed_binary(cubin, cubin_data)) {
    cubin_data.push_back(0);
    result = cuModuleLoadData(&cuModule, cubin_data.data());
  }
  else {
    result = CUDA_ERROR_FILE_NOT_FOUND;
  }

  if (result != CUDA_SUCCESS) {
    set_error(string_printf(
        "Failed to load CUDA kernel from '%s' (%s)", cubin.c_str(), cuewErrorString(result)));
  }

  if (result == CUDA_SUCCESS) {
    kernels.load(this);
    reserve_local_memory(kernel_features);
  }

  return (result == CUDA_SUCCESS);
}

namespace {

static string cuda_spec_format_float(const float v)
{
  if (std::isfinite(v)) {
    return string_printf("%af", (double)v);
  }
  uint32_t bits = 0;
  memcpy(&bits, &v, sizeof(bits));
  return string_printf("__int_as_float(0x%08xu)", bits);
}

static void cuda_spec_emit_const(string &out, const char *parent, const char *name, const int v)
{
  out += string_printf("static constexpr int kernel_data_%s_%s = %d;\n", parent, name, v);
}

static void cuda_spec_emit_const(string &out, const char *parent, const char *name, const float v)
{
  if (std::isfinite(v)) {
    out += string_printf(
        "static constexpr float kernel_data_%s_%s = %af;\n", parent, name, (double)v);
  }
  else {
    out += string_printf("#define kernel_data_%s_%s (%s)\n",
                         parent,
                         name,
                         cuda_spec_format_float(v).c_str());
  }
}

static void cuda_spec_emit_const(string &out,
                                 const char *parent,
                                 const char *name,
                                 const float2 &v)
{
  out += string_printf("#define kernel_data_%s_%s make_float2(%s, %s)\n",
                       parent,
                       name,
                       cuda_spec_format_float(v.x).c_str(),
                       cuda_spec_format_float(v.y).c_str());
}

static void cuda_spec_emit_const(string &out,
                                 const char *parent,
                                 const char *name,
                                 const float4 &v)
{
  out += string_printf("#define kernel_data_%s_%s make_float4(%s, %s, %s, %s)\n",
                       parent,
                       name,
                       cuda_spec_format_float(v.x).c_str(),
                       cuda_spec_format_float(v.y).c_str(),
                       cuda_spec_format_float(v.z).c_str(),
                       cuda_spec_format_float(v.w).c_str());
}

static bool cuda_spec_data_matches(const KernelData &a, const KernelData &b)
{
  if (a.kernel_features != b.kernel_features) {
    return false;
  }

  bool next_member_is_specialized = true;
#  define KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE next_member_is_specialized = false;
#  define KERNEL_STRUCT_MEMBER(parent, _type, name) \
    if (next_member_is_specialized) { \
      if (memcmp(&a.parent.name, &b.parent.name, sizeof(a.parent.name)) != 0) { \
        return false; \
      } \
    } \
    else { \
      next_member_is_specialized = true; \
    }
#  include "kernel/data_template.h"
#  undef KERNEL_STRUCT_MEMBER
#  undef KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE

  return true;
}

static uint64_t cuda_spec_closure_bit(const ClosureType id)
{
  return (uint(id) < 64u) ? (1ULL << uint64_t(id)) : 0ULL;
}

static bool cuda_spec_float_socket_gt(ShaderNode *node, const char *socket_name, const float thresh)
{
  ShaderInput *in = node->input(socket_name);
  if (!in) {
    return true;
  }
  return (in->link != nullptr) || (node->get_float(in->socket_type) > thresh);
}

static bool cuda_spec_float_socket_lt(ShaderNode *node, const char *socket_name, const float thresh)
{
  ShaderInput *in = node->input(socket_name);
  if (!in) {
    return true;
  }
  return (in->link != nullptr) || (node->get_float(in->socket_type) < thresh);
}

static bool cuda_spec_int_socket_nonzero(ShaderNode *node, const char *socket_name)
{
  ShaderInput *in = node->input(socket_name);
  if (!in) {
    return true;
  }
  return (in->link != nullptr) || (node->get_int(in->socket_type) != 0);
}

static bool cuda_spec_opt_float_socket_gt(ShaderNode *node,
                                          const char *socket_name,
                                          const float thresh)
{
  ShaderInput *in = node->input(socket_name);
  if (!in) {
    return false;
  }
  return (in->link != nullptr) || (node->get_float(in->socket_type) > thresh);
}

static bool cuda_spec_opt_float_socket_abs_gt(ShaderNode *node,
                                              const char *socket_name,
                                              const float thresh)
{
  ShaderInput *in = node->input(socket_name);
  if (!in) {
    return false;
  }
  return (in->link != nullptr) || (fabsf(node->get_float(in->socket_type)) > thresh);
}

static int cuda_spec_env_int(const char *name, const int default_val)
{
  const char *val = getenv(name);
  if (!val || val[0] == '\0') {
    return default_val;
  }
  const int parsed = atoi(val);
  return (parsed > 0) ? parsed : default_val;
}

static int cuda_spec_env_int_nonneg(const char *name, const int default_val)
{
  const char *val = getenv(name);
  if (!val || val[0] == '\0') {
    return default_val;
  }
  const int parsed = atoi(val);
  return (parsed >= 0) ? parsed : default_val;
}

static const string &cuda_spec_get_template_source()
{
  static thread_mutex template_mutex;
  static string cached_template;

  thread_scoped_lock lock(template_mutex);
  if (!cached_template.empty()) {
    return cached_template;
  }

  string source = "\n#include \"kernel/device/cuda/kernel_specialized.cu\"\n";
  source = path_source_replace_includes(source, path_get("source"));

#  define KERNEL_STRUCT_BEGIN(name, parent) \
    string_replace_same_length(source, "kernel_data." #parent ".", "kernel_data_" #parent "_");

  bool next_member_is_specialized = true;
#  define KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE next_member_is_specialized = false;
#  define KERNEL_STRUCT_MEMBER(parent, _type, name) \
    if (!next_member_is_specialized) { \
      string_replace( \
          source, "kernel_data_" #parent "_" #name, "kernel_data." #parent ".__unused_" #name); \
      next_member_is_specialized = true; \
    }
#  include "kernel/data_template.h"
#  undef KERNEL_STRUCT_MEMBER
#  undef KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE
#  undef KERNEL_STRUCT_BEGIN

  string_replace_same_length(source, "kernel_data.kernel_features", "kernel_data_kernel_features");

  cached_template = std::move(source);
  return cached_template;
}

}  // namespace

void CUDADevice::optimize_for_scene(Scene *scene)
{
  wait_preload_kernels();
  if (!cuModule || have_error() || !scene) {
    return;
  }

  const char *spec_env = getenv("CYCLES_CUDA_SPECIALIZE");
  if (spec_env && strcmp(spec_env, "0") == 0) {
    return;
  }

  const KernelData &kdata = scene->dscene.data;
  if (kdata.kernel_features & KERNEL_FEATURE_OSL_SHADING) {
    return;
  }

  const double start_time = time_dt();

  /* Analyze active closures and tight surface closure bound across scene shaders. */
  uint64_t spec_features = kdata.kernel_features;
  if (!kdata.integrator.use_light_tree) {
    spec_features &= ~uint64_t(KERNEL_FEATURE_LIGHT_TREE);
  }
  /* MicrofacetFresnel bit positions matching kernel/closure/bsdf_microfacet.h. */
  constexpr uint FRESNEL_BIT_NONE = (1u << 0);
  constexpr uint FRESNEL_BIT_DIELECTRIC = (1u << 1);
  constexpr uint FRESNEL_BIT_CONDUCTOR = (1u << 3);
  constexpr uint FRESNEL_BIT_GENERALIZED_SCHLICK = (1u << 4);
  constexpr uint FRESNEL_BIT_F82_TINT = (1u << 5);
  constexpr uint FRESNEL_BIT_ALL_SVM = FRESNEL_BIT_NONE | FRESNEL_BIT_DIELECTRIC |
                                       FRESNEL_BIT_CONDUCTOR | FRESNEL_BIT_GENERALIZED_SCHLICK |
                                       FRESNEL_BIT_F82_TINT;

  uint64_t closure_mask = cuda_spec_closure_bit(CLOSURE_BSDF_DIFFUSE_ID);
  uint fresnel_mask = 0u;
  bool has_thin_film = false;
  bool has_anisotropic = false;
  uint noise_dim_mask = 0u;
  uint noise_type_mask = 0u;
  uint noise_norm_mask = 0u;
  uint voronoi_dim_mask = 0u;
  uint voronoi_feature_mask = 0u;
  uint voronoi_metric_mask = 0u;
  bool has_dispersion = false;
  const int min_surface_closures = (spec_features & KERNEL_FEATURE_MNEE) ? CAUSTICS_MAX_CLOSURE :
                                                                           1;
  int max_surface_closures = min_surface_closures;

  for (Shader *shader : scene->shaders) {
    if (!shader) {
      continue;
    }
    if (shader->has_dispersion) {
      has_dispersion = true;
    }
    if (!shader->graph) {
      has_dispersion = true;
      noise_dim_mask = 0x1Eu;
      noise_type_mask = 0x1Fu;
      noise_norm_mask = 0x3u;
      voronoi_dim_mask = 0x1Eu;
      voronoi_feature_mask = 0x1Fu;
      voronoi_metric_mask = 0xFu;
      if (shader->has_surface) {
        closure_mask = ~uint64_t(0);
        fresnel_mask = FRESNEL_BIT_ALL_SVM;
        has_thin_film = true;
        has_anisotropic = true;
        max_surface_closures = MAX_CLOSURE;
      }
      continue;
    }
    for (ShaderNode *node : shader->graph->nodes) {
      if (node->type == NoiseTextureNode::get_node_type()) {
        const NoiseTextureNode *nn = static_cast<const NoiseTextureNode *>(node);
        const int dims = nn->get_dimensions();
        if (dims >= 1 && dims <= 4) {
          noise_dim_mask |= (1u << dims);
        }
        const int ntype = (int)nn->get_type();
        if (ntype >= 0 && ntype < 5) {
          noise_type_mask |= (1u << ntype);
        }
        noise_norm_mask |= nn->get_use_normalize() ? 2u : 1u;
      }
      else if (node->type == VoronoiTextureNode::get_node_type()) {
        const VoronoiTextureNode *vn = static_cast<const VoronoiTextureNode *>(node);
        const int dims = vn->get_dimensions();
        if (dims >= 1 && dims <= 4) {
          voronoi_dim_mask |= (1u << dims);
        }
        const int vfeat = (int)vn->get_feature();
        if (vfeat >= 0 && vfeat < 5) {
          voronoi_feature_mask |= (1u << vfeat);
        }
        const int vmet = (int)vn->get_metric();
        if (vmet >= 0 && vmet < 4) {
          voronoi_metric_mask |= (1u << vmet);
        }
      }
    }
    if (!shader->has_surface) {
      continue;
    }
    int surface_slots = 0;
    for (ShaderNode *node : shader->graph->nodes) {
      const ClosureType ct = node->get_closure_type();
      if (ct == CLOSURE_NONE_ID || CLOSURE_IS_VOLUME(ct)) {
        continue;
      }

      closure_mask |= cuda_spec_closure_bit(ct);

      if (CLOSURE_IS_PRINCIPLED(ct)) {
        if (cuda_spec_opt_float_socket_gt(node, "Anisotropic", 0.0f)) {
          has_anisotropic = true;
        }
        if (cuda_spec_opt_float_socket_gt(node, "Thin Film Thickness", THINFILM_THICKNESS_CUTOFF))
        {
          has_thin_film = true;
        }
      }
      else if (CLOSURE_IS_BSDF_MICROFACET(ct) || CLOSURE_IS_BSDF_MULTISCATTER(ct) ||
               ct == CLOSURE_BSDF_PHYSICAL_CONDUCTOR || ct == CLOSURE_BSDF_F82_CONDUCTOR)
      {
        if (cuda_spec_opt_float_socket_abs_gt(node, "Anisotropy", 0.0f)) {
          has_anisotropic = true;
        }
        if (cuda_spec_opt_float_socket_gt(node, "Thin Film Thickness", THINFILM_THICKNESS_CUTOFF))
        {
          has_thin_film = true;
        }
      }

      if (CLOSURE_IS_BSSRDF(ct)) {
        surface_slots += 3;
        closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_DIFFUSE_ID);
      }
      else if (CLOSURE_IS_PRINCIPLED(ct)) {
        closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_DIFFUSE_ID) |
                        cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
        fresnel_mask |= FRESNEL_BIT_GENERALIZED_SCHLICK;
        surface_slots += 3; /* specular (2) + diffuse (1) */

        if (cuda_spec_float_socket_gt(node, "Diffuse Roughness", 0.0f)) {
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_OREN_NAYAR_ID);
        }
        if (cuda_spec_float_socket_lt(node, "Alpha", 1.0f)) {
          surface_slots += 1;
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_TRANSPARENT_ID);
        }
        if (cuda_spec_float_socket_gt(node, "Sheen Weight", CLOSURE_WEIGHT_CUTOFF)) {
          surface_slots += 1;
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_SHEEN_ID);
        }
        if (cuda_spec_float_socket_gt(node, "Coat Weight", CLOSURE_WEIGHT_CUTOFF)) {
          surface_slots += 2;
          fresnel_mask |= FRESNEL_BIT_DIELECTRIC;
        }
        if (cuda_spec_float_socket_gt(node, "Metallic", CLOSURE_WEIGHT_CUTOFF)) {
          surface_slots += 2;
          fresnel_mask |= FRESNEL_BIT_F82_TINT;
        }
        const bool thin_wall = cuda_spec_int_socket_nonzero(node, "Thin Wall");
        if (cuda_spec_float_socket_gt(node, "Transmission Weight", CLOSURE_WEIGHT_CUTOFF)) {
          surface_slots += thin_wall ? 3 : 2;
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
          if (thin_wall) {
            closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID);
            fresnel_mask |= FRESNEL_BIT_NONE;
          }
        }
        if ((spec_features & KERNEL_FEATURE_SUBSURFACE) &&
            cuda_spec_float_socket_gt(node, "Subsurface Weight", CLOSURE_WEIGHT_CUTOFF))
        {
          surface_slots += 3;
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSSRDF_BURLEY_ID) |
                          cuda_spec_closure_bit(CLOSURE_BSSRDF_RANDOM_WALK_ID) |
                          cuda_spec_closure_bit(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) |
                          cuda_spec_closure_bit(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
          if (thin_wall) {
            closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_TRANSLUCENT_ID) |
                            cuda_spec_closure_bit(CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID);
          }
        }
      }
      else if (CLOSURE_IS_BSDF_MULTISCATTER(ct)) {
        surface_slots += 2;
        if (ct == CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID) {
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
          fresnel_mask |= FRESNEL_BIT_NONE;
        }
        else if (ct == CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID) {
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID);
          fresnel_mask |= FRESNEL_BIT_GENERALIZED_SCHLICK | FRESNEL_BIT_DIELECTRIC;
        }
      }
      else if (ct == CLOSURE_BSDF_PHYSICAL_CONDUCTOR || ct == CLOSURE_BSDF_F82_CONDUCTOR) {
        surface_slots += 2;
        closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_GGX_ID) |
                        cuda_spec_closure_bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID) |
                        cuda_spec_closure_bit(CLOSURE_BSDF_PHYSICAL_CONDUCTOR) |
                        cuda_spec_closure_bit(CLOSURE_BSDF_F82_CONDUCTOR);
        fresnel_mask |= FRESNEL_BIT_CONDUCTOR | FRESNEL_BIT_F82_TINT;
      }
      else if (ct == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
               ct == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID || ct == CLOSURE_BSDF_HAIR_CHIANG_ID ||
               ct == CLOSURE_BSDF_HAIR_HUANG_ID)
      {
        surface_slots += 2;
        if (ct == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
            ct == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID)
        {
          fresnel_mask |= FRESNEL_BIT_GENERALIZED_SCHLICK | FRESNEL_BIT_DIELECTRIC;
        }
      }
      else if (ct == CLOSURE_BSDF_MICROFACET_GGX_ID || ct == CLOSURE_BSDF_MICROFACET_BECKMANN_ID ||
               ct == CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID ||
               ct == CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID)
      {
        surface_slots += 1;
        fresnel_mask |= FRESNEL_BIT_NONE;
      }
      else if (ct == CLOSURE_BSDF_DIFFUSE_ID) {
        surface_slots += 1;
        if (cuda_spec_float_socket_gt(node, "Roughness", 0.0f)) {
          closure_mask |= cuda_spec_closure_bit(CLOSURE_BSDF_OREN_NAYAR_ID);
        }
      }
      else {
        surface_slots += 1;
      }
    }
    max_surface_closures = max(max_surface_closures, surface_slots);
  }

  bool has_shadow_terminator_shading = (scene->dscene.objects.data() == nullptr);
  bool has_shadow_terminator_geometry = (scene->dscene.objects.data() == nullptr);
  if (scene->dscene.objects.data() != nullptr) {
    const KernelObject *kobjects = scene->dscene.objects.data();
    const size_t num_kobjects = scene->dscene.objects.size();
    for (size_t i = 0; i < num_kobjects; i++) {
      if (kobjects[i].shadow_terminator_shading_offset != 1.0f) {
        has_shadow_terminator_shading = true;
      }
      if (kobjects[i].shadow_terminator_geometry_offset > 0.0f) {
        has_shadow_terminator_geometry = true;
      }
      if (has_shadow_terminator_shading && has_shadow_terminator_geometry) {
        break;
      }
    }
  }

  uint light_type_mask = 0u;
  bool has_sun_light_mis = false;
  bool has_non_constant_sun_lights = false;
  bool has_non_constant_std_lights = false;
  if (scene->dscene.lights.size() > 0) {
    if (scene->dscene.lights.data() == nullptr) {
      light_type_mask = ~0u;
      has_sun_light_mis = true;
      has_non_constant_sun_lights = true;
      has_non_constant_std_lights = true;
    }
    else {
      const KernelLight *klights = scene->dscene.lights.data();
      const size_t num_klights = scene->dscene.lights.size();
      const KernelShader *kshaders = scene->dscene.shaders.data();
      const size_t num_kshaders = scene->dscene.shaders.size();
      for (size_t i = 0; i < num_klights; i++) {
        const uint t = (uint)klights[i].type;
        if (t < 32u) {
          light_type_mask |= (1u << t);
        }
        const int sid = klights[i].shader_id & SHADER_MASK;
        const bool is_const_em = (kshaders != nullptr && sid >= 0 && (size_t)sid < num_kshaders) ?
                                     ((kshaders[sid].flags & SD_HAS_CONSTANT_EMISSION) != 0) :
                                     false;
        if (klights[i].type == LIGHT_SUN && (klights[i].shader_id & SHADER_USE_MIS)) {
          has_sun_light_mis = true;
          if (!is_const_em) {
            has_non_constant_sun_lights = true;
          }
        }
        if (klights[i].type != LIGHT_BACKGROUND && !is_const_em) {
          has_non_constant_std_lights = true;
        }
      }
    }
  }

  bool has_mesh_lights = false;
  bool has_std_lights = false;
  bool has_light_tree_mesh = false;
  bool has_light_tree_distant = false;
  if (kdata.integrator.use_light_tree) {
    if (scene->dscene.light_tree_emitters.size() > 0) {
      if (scene->dscene.light_tree_emitters.data() == nullptr) {
        has_mesh_lights = true;
        has_std_lights = true;
        has_light_tree_mesh = true;
      }
      else {
        const KernelLightTreeEmitter *emitters = scene->dscene.light_tree_emitters.data();
        const size_t num_emitters = scene->dscene.light_tree_emitters.size();
        for (size_t i = 0; i < num_emitters; i++) {
          if (emitters[i].light.id < 0) {
            has_std_lights = true;
          }
          else {
            has_mesh_lights = true;
            if (emitters[i].object_id == OBJECT_NONE) {
              has_light_tree_mesh = true;
            }
          }
        }
      }
    }
    if (scene->dscene.light_tree_nodes.size() > 0) {
      if (scene->dscene.light_tree_nodes.data() == nullptr) {
        has_light_tree_distant = true;
      }
      else {
        const KernelLightTreeNode *nodes = scene->dscene.light_tree_nodes.data();
        const size_t num_nodes = scene->dscene.light_tree_nodes.size();
        for (size_t i = 0; i < num_nodes; i++) {
          if (nodes[i].type == LIGHT_TREE_DISTANT) {
            has_light_tree_distant = true;
            break;
          }
        }
      }
    }
  }
  else {
    const size_t num_dist = (kdata.integrator.num_distribution > 0) ?
                                (size_t)kdata.integrator.num_distribution :
                                0;
    if (num_dist > 0) {
      if (scene->dscene.light_distribution.data() == nullptr) {
        has_mesh_lights = true;
        has_std_lights = true;
      }
      else {
        const KernelLightDistribution *dist = scene->dscene.light_distribution.data();
        const size_t n = min(num_dist, scene->dscene.light_distribution.size());
        for (size_t i = 0; i < n; i++) {
          if (dist[i].prim >= 0) {
            has_mesh_lights = true;
          }
          else {
            has_std_lights = true;
          }
          if (has_mesh_lights && has_std_lights) {
            break;
          }
        }
      }
    }
  }

  bool has_tiled_images = (scene->dscene.image_textures.size() > 0 &&
                           scene->dscene.image_textures.data() == nullptr);
  bool has_bicubic_images = has_tiled_images;
  bool has_any_loaded_image = has_tiled_images;
  if (scene->dscene.image_textures.data() != nullptr) {
    const KernelImageTexture *ktexs = scene->dscene.image_textures.data();
    const size_t num_ktexs = scene->dscene.image_textures.size();
    for (size_t i = 0; i < num_ktexs; i++) {
      if (ktexs[i].tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
        has_tiled_images = true;
        has_any_loaded_image = true;
      }
      if (ktexs[i].image_info_id != KERNEL_IMAGE_NONE) {
        has_any_loaded_image = true;
      }
      if (ktexs[i].interpolation == INTERPOLATION_CUBIC ||
          ktexs[i].interpolation == INTERPOLATION_SMART)
      {
        has_bicubic_images = true;
      }
    }
  }
  const bool has_udim_images = (scene->dscene.image_texture_udims.size() > 0);
  bool has_vec4_images = has_tiled_images;
  bool has_scalar_images = has_tiled_images;
  bool has_3d_images = false;
  {
    thread_scoped_lock lock(image_info_mutex);
    if (has_any_loaded_image && image_info.size() == 0) {
      has_vec4_images = true;
      has_scalar_images = true;
      has_bicubic_images = true;
      has_3d_images = true;
    }
    else {
      for (size_t i = 0; i < image_info.size(); i++) {
        const KernelImageInfo &info = image_info[i];
        if (is_nanovdb_type((int)info.data_type)) {
          has_3d_images = true;
          continue;
        }
        if (info.data == 0) {
          continue;
        }
        if (info.interpolation == INTERPOLATION_CUBIC ||
            info.interpolation == INTERPOLATION_SMART)
        {
          has_bicubic_images = true;
        }
        if (info.data_type == IMAGE_DATA_TYPE_FLOAT4 || info.data_type == IMAGE_DATA_TYPE_BYTE4 ||
            info.data_type == IMAGE_DATA_TYPE_HALF4 || info.data_type == IMAGE_DATA_TYPE_USHORT4)
        {
          has_vec4_images = true;
        }
        else {
          has_scalar_images = true;
        }
      }
    }
  }
  const bool need_lcg_state = has_tiled_images || has_3d_images ||
                              ((spec_features & KERNEL_FEATURE_HAIR) != 0);
  const bool has_transparent_shadows = (kdata.integrator.transparent_shadows != 0);
  const bool has_adaptive_sampling = (kdata.film.pass_adaptive_aux_buffer != PASS_UNUSED);
  const bool has_lightgroups = (kdata.film.pass_lightgroup != PASS_UNUSED);
  const bool has_volume_scatter_pass = (kdata.film.pass_volume_scatter != PASS_UNUSED);
  const CudaSvmSceneScan svm_scan = cuda_svm_scan_scene(scene, spec_features, has_tiled_images);
  const bool need_ray_diff =
      svm_scan.has_du_dv || svm_scan.has_wireframe || has_tiled_images || has_3d_images ||
      ((spec_features &
        (KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_MNEE |
         KERNEL_FEATURE_HAIR | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR | KERNEL_FEATURE_NODE_RAYTRACE |
         KERNEL_FEATURE_POINTCLOUD | KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_NODE_PORTAL)) !=
       0);
  const bool has_motion_blur = (kdata.cam.shuttertime != -1.0f) ||
                               ((spec_features & KERNEL_FEATURE_OBJECT_MOTION) != 0);
  const bool has_custom_normal = svm_scan.has_custom_normal;

  bool has_volume_attributes = (scene->dscene.object_flag.data() == nullptr);
  bool has_holdout_objects = (scene->dscene.object_flag.data() == nullptr);
  if (scene->dscene.object_flag.data() != nullptr) {
    const uint *obj_flags = scene->dscene.object_flag.data();
    const size_t num_obj_flags = scene->dscene.object_flag.size();
    for (size_t i = 0; i < num_obj_flags; i++) {
      if (obj_flags[i] & SD_OBJECT_HAS_VOLUME_ATTRIBUTES) {
        has_volume_attributes = true;
      }
      if (obj_flags[i] & SD_OBJECT_HOLDOUT_MASK) {
        has_holdout_objects = true;
      }
      if (has_volume_attributes && has_holdout_objects) {
        break;
      }
    }
  }
  const bool has_holdout = has_holdout_objects ||
                           ((closure_mask & cuda_spec_closure_bit(CLOSURE_HOLDOUT_ID)) != 0ULL);

  const int spec_max_closures = clamp(
      max(max_surface_closures, min_surface_closures), min_surface_closures, MAX_CLOSURE);

  const int raw_svm_stack = scene->shader_manager ?
                                scene->shader_manager->get_max_svm_stack_usage() :
                                SVM_STACK_SIZE;
  const int spec_svm_stack = clamp(
      (int)align_up((size_t)max(raw_svm_stack, 16), 8), 16, SVM_STACK_SIZE);

  const int surface_blk = cuda_spec_env_int("CYCLES_CUDA_SPEC_SURFACE_THREADS", 256);
  /* Target at most 128 registers per thread for shade_surface: as many resident blocks as the
   * register file allows at that budget (2 x 256 threads on 64K-register SMs). */
  int default_surface_min_blk = 2;
  {
    int regs_per_sm = 0;
    if (cuDeviceGetAttribute(
            &regs_per_sm, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, cuDevice) ==
            CUDA_SUCCESS &&
        regs_per_sm > 0 && surface_blk > 0)
    {
      default_surface_min_blk = max(1, regs_per_sm / (surface_blk * 128));
    }
  }
  const int surface_min_blk = cuda_spec_env_int("CYCLES_CUDA_SPEC_SURFACE_MIN_BLOCKS",
                                                default_surface_min_blk);
  const int other_blk = cuda_spec_env_int("CYCLES_CUDA_SPEC_OTHER_THREADS", 256);
  const int other_min_blk = cuda_spec_env_int("CYCLES_CUDA_SPEC_OTHER_MIN_BLOCKS", 2);
  const char *inline_env = getenv("CYCLES_CUDA_SPEC_INLINE_SVM");
  const bool inline_svm = !(inline_env != nullptr && strcmp(inline_env, "0") == 0);

  const char *svm_jit_env = getenv("CYCLES_CUDA_SPEC_SVM_JIT");
  const bool svm_jit_enabled = !(svm_jit_env != nullptr && strcmp(svm_jit_env, "0") == 0);
  const char *svm_jit_param_env = getenv("CYCLES_CUDA_SPEC_SVM_JIT_PARAMETRIC");
  const bool svm_jit_parametric = !(svm_jit_param_env != nullptr &&
                                    strcmp(svm_jit_param_env, "0") == 0);
  const int svm_jit_inline_max = cuda_spec_env_int_nonneg(
      "CYCLES_CUDA_SPEC_SVM_JIT_INLINE_MAX_NODES", 20);
  const int svm_jit_inline_budget = cuda_spec_env_int_nonneg(
      "CYCLES_CUDA_SPEC_SVM_JIT_INLINE_BUDGET", 16);
  const int svm_jit_max_nodes = cuda_spec_env_int("CYCLES_CUDA_SPEC_SVM_JIT_MAX_NODES", 256);
  const int svm_jit_max_shaders = cuda_spec_env_int("CYCLES_CUDA_SPEC_SVM_JIT_MAX_SHADERS", 256);

  CudaSvmJitResult svm_jit;
  if (svm_jit_enabled) {
    svm_jit = cuda_svm_jit_generate(scene,
                                    spec_features,
                                    svm_jit_inline_max,
                                    svm_jit_inline_budget,
                                    svm_jit_max_nodes,
                                    svm_jit_max_shaders,
                                    svm_jit_parametric);
  }
  const bool use_svm_jit = !svm_jit.code.empty();
  const bool outlined_noinline = use_svm_jit &&
                                 (svm_jit.surface_unique > svm_jit.surface_inlined);

  const char *split_ggx_env = getenv("CYCLES_CUDA_SPEC_SPLIT_REFLECT_GGX");
  const bool split_reflect_ggx = !(split_ggx_env != nullptr && strcmp(split_ggx_env, "0") == 0);
  const char *sep_closures_env = getenv("CYCLES_CUDA_SPEC_SEPARATE_CLOSURES");
  const bool separate_closures =
      (sep_closures_env != nullptr && sep_closures_env[0] != '\0') ?
          (strcmp(sep_closures_env, "0") != 0) :
          !outlined_noinline;
  const bool has_large_closure =
      has_anisotropic ||
      ((closure_mask & cuda_spec_closure_bit(CLOSURE_BSDF_SHEEN_ID)) != 0ULL) ||
      ((spec_features & (KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR)) !=
       0ULL);
  const char *compact_cl_env = getenv("CYCLES_CUDA_SPEC_COMPACT_CLOSURE");
  const bool compact_closure = !has_large_closure &&
                               !(compact_cl_env != nullptr && strcmp(compact_cl_env, "0") == 0);

  string global_defines;
  global_defines += string_printf("#define __KERNEL_FEATURES__ %lluULL\n",
                                  (unsigned long long)spec_features);
  global_defines += string_printf("#define __MAX_CLOSURE__ %d\n", spec_max_closures);
  global_defines += string_printf("#define __KERNEL_SPEC_SEPARATE_CLOSURES__ %d\n",
                                  separate_closures ? 1 : 0);
  if (compact_closure) {
    global_defines += "#define __KERNEL_SPEC_CLOSURE_PAD_BYTES__ 32\n";
  }
  global_defines += string_printf("#define __SVM_EVAL_STACK_SIZE__ %d\n", spec_svm_stack);
  global_defines += string_printf("#define __KERNEL_CLOSURE_MASK__ %lluULL\n",
                                  (unsigned long long)closure_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_FRESNEL_MASK__ %uu\n", fresnel_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_THIN_FILM__ %d\n",
                                  has_thin_film ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_ANISOTROPIC__ %d\n",
                                  has_anisotropic ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_SHADOW_TERMINATOR_SHADING__ %d\n",
                                  has_shadow_terminator_shading ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_SHADOW_TERMINATOR_GEOMETRY__ %d\n",
                                  has_shadow_terminator_geometry ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_LIGHT_TYPE_MASK__ %uu\n", light_type_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_SUN_LIGHT_MIS__ %d\n",
                                  has_sun_light_mis ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_NON_CONSTANT_SUN_LIGHTS__ %d\n",
                                  has_non_constant_sun_lights ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_NON_CONSTANT_STD_LIGHTS__ %d\n",
                                  has_non_constant_std_lights ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_HOLDOUT__ %d\n",
                                  has_holdout ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_MESH_LIGHTS__ %d\n",
                                  has_mesh_lights ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_STD_LIGHTS__ %d\n",
                                  has_std_lights ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_LIGHT_TREE_MESH__ %d\n",
                                  has_light_tree_mesh ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_LIGHT_TREE_DISTANT__ %d\n",
                                  has_light_tree_distant ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_TILED_IMAGES__ %d\n",
                                  has_tiled_images ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_UDIM_IMAGES__ %d\n",
                                  has_udim_images ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_BICUBIC_IMAGES__ %d\n",
                                  has_bicubic_images ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_VEC4_IMAGES__ %d\n",
                                  has_vec4_images ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_SCALAR_IMAGES__ %d\n",
                                  has_scalar_images ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_NEED_LCG_STATE__ %d\n",
                                  need_lcg_state ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_DU_DV__ %d\n",
                                  svm_scan.has_du_dv ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_NON_BUMP_DU_DV__ %d\n",
                                  svm_scan.has_non_bump_du_dv ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_DPDU_DPDV__ %d\n",
                                  svm_scan.has_dpdu_dpdv ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_NON_BUMP_DPDU_DPDV__ %d\n",
                                  svm_scan.has_non_bump_dpdu_dpdv ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_SHADOW_USES_LIGHT_PATH__ %d\n",
                                  svm_scan.shadow_uses_light_path ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_LP_DIFFUSE_BOUNCE__ %d\n",
                                  svm_scan.uses_diffuse_bounce ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_LP_GLOSSY_BOUNCE__ %d\n",
                                  svm_scan.uses_glossy_bounce ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_LP_TRANSMISSION_BOUNCE__ %d\n",
                                  svm_scan.uses_transmission_bounce ? 1 : 0);
  global_defines += string_printf(
      "#define __KERNEL_SPEC_HAS_TRANSPARENT_SURFACE__ %d\n",
      ((closure_mask & cuda_spec_closure_bit(CLOSURE_BSDF_TRANSPARENT_ID)) != 0ULL) ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_NEED_RAY_DIFF__ %d\n",
                                  need_ray_diff ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_MOTION_BLUR__ %d\n",
                                  has_motion_blur ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_CUSTOM_NORMAL__ %d\n",
                                  has_custom_normal ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_TRANSPARENT_SHADOWS__ %d\n",
                                  has_transparent_shadows ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_ADAPTIVE_SAMPLING__ %d\n",
                                  has_adaptive_sampling ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_LIGHTGROUPS__ %d\n",
                                  has_lightgroups ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_HAS_VOLUME_SCATTER_PASS__ %d\n",
                                  has_volume_scatter_pass ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_SPLIT_REFLECT_GGX__ %d\n",
                                  split_reflect_ggx ? 1 : 0);
  global_defines += string_printf("#define __KERNEL_SPEC_NO_LIGHT_PASSES__ %d\n",
                                  (spec_features & KERNEL_FEATURE_LIGHT_PASSES) ? 0 : 1);
  global_defines += string_printf("#define __KERNEL_SPEC_NO_SPECTRAL__ %d\n",
                                  has_dispersion ? 0 : 1);
  global_defines += string_printf("#define __KERNEL_SPEC_NOISE_DIM_MASK__ %uu\n", noise_dim_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_NOISE_TYPE_MASK__ %uu\n", noise_type_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_NOISE_NORM_MASK__ %uu\n", noise_norm_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_VORONOI_DIM_MASK__ %uu\n",
                                  voronoi_dim_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_VORONOI_FEATURE_MASK__ %uu\n",
                                  voronoi_feature_mask);
  global_defines += string_printf("#define __KERNEL_SPEC_VORONOI_METRIC_MASK__ %uu\n",
                                  voronoi_metric_mask);
  global_defines += "#define __KERNEL_USE_DATA_CONSTANTS__\n";
  global_defines += string_printf("#define GPU_SPEC_SURFACE_BLOCK_THREADS %d\n", surface_blk);
  global_defines += string_printf("#define GPU_SPEC_SURFACE_MIN_BLOCKS %d\n", surface_min_blk);
  global_defines += string_printf("#define GPU_SPEC_OTHER_BLOCK_THREADS %d\n", other_blk);
  global_defines += string_printf("#define GPU_SPEC_OTHER_MIN_BLOCKS %d\n", other_min_blk);
  if (inline_svm) {
    global_defines += "#define __KERNEL_CUDA_INLINE_SVM__\n";
  }
  if (use_svm_jit) {
    global_defines += "#define __KERNEL_CUDA_SVM_JIT__\n";
  }
  const bool spec_bvh_intersect = (kdata.bvh.bvh_layout == BVH_LAYOUT_BVH2) &&
                                  !kdata.bvh.have_motion && !kdata.bvh.have_curves &&
                                  !kdata.bvh.have_points && (kdata.bvh.use_bvh_tris != 0);
  bool spec_bvh_have_instancing = true;
  if (spec_bvh_intersect && scene->dscene.bvh_leaf_nodes.data() != nullptr) {
    spec_bvh_have_instancing = false;
    const int4 *leaves = scene->dscene.bvh_leaf_nodes.data();
    const size_t num_leaves = scene->dscene.bvh_leaf_nodes.size();
    for (size_t i = 0; i < num_leaves; i++) {
      if (leaves[i].x < 0) {
        spec_bvh_have_instancing = true;
        break;
      }
    }
  }
  bool use_spec_light_mask = false;
  uint32_t spec_light_camera_mask = 0u;
  uint32_t spec_light_mis_mask = 0u;
  if (spec_bvh_intersect && kdata.integrator.num_lights >= 0 &&
      kdata.integrator.num_lights <= 32 &&
      (kdata.integrator.num_lights == 0 || scene->dscene.lights.data() != nullptr))
  {
    use_spec_light_mask = true;
    const KernelLight *klights = scene->dscene.lights.data();
    const int num_lights = min(kdata.integrator.num_lights, (int)scene->dscene.lights.size());
    for (int lamp = 0; lamp < num_lights; lamp++) {
      const LightType ltype = (LightType)klights[lamp].type;
      const bool traceable = ((ltype == LIGHT_SPOT || ltype == LIGHT_POINT) &&
                              klights[lamp].spot.radius != 0.0f) ||
                             (ltype == LIGHT_AREA && klights[lamp].area.invarea != 0.0f);
      if (traceable) {
        if ((klights[lamp].shader_id & SHADER_EXCLUDE_CAMERA) == 0) {
          spec_light_camera_mask |= (1u << lamp);
        }
        if ((klights[lamp].shader_id & SHADER_USE_MIS) != 0) {
          spec_light_mis_mask |= (1u << lamp);
        }
      }
    }
  }

  global_defines += string_printf("#define __KERNEL_SPEC_OUTLINED_NOINLINE__ %d\n",
                                  outlined_noinline ? 1 : 0);
  if (spec_bvh_intersect) {
    global_defines += "#define __KERNEL_SPEC_BVH_INTERSECT__ 1\n";
    global_defines += string_printf("#define __KERNEL_SPEC_BVH_HAVE_INSTANCING__ %d\n",
                                    spec_bvh_have_instancing ? 1 : 0);
  }
  if (use_spec_light_mask) {
    global_defines += "#define __KERNEL_SPEC_LIGHT_MASK__ 1\n";
    global_defines += string_printf("#define __KERNEL_SPEC_LIGHT_CAMERA_MASK__ %uu\n",
                                    spec_light_camera_mask);
    global_defines += string_printf("#define __KERNEL_SPEC_LIGHT_MIS_MASK__ %uu\n",
                                    spec_light_mis_mask);
  }
#  ifdef WITH_NANOVDB
  if ((spec_features & KERNEL_FEATURE_VOLUME) && has_volume_attributes) {
    global_defines += "#define WITH_NANOVDB\n";
  }
#  endif
#  ifdef WITH_CYCLES_DEBUG
  global_defines += "#define WITH_CYCLES_DEBUG\n";
#  endif

  string const_defs;
  const_defs.reserve(8192);
  const_defs += string_printf("static constexpr uint64_t kernel_data_kernel_features = %lluULL;\n",
                              (unsigned long long)kdata.kernel_features);
  {
    bool next_member_is_specialized = true;
#  define KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE next_member_is_specialized = false;
#  define KERNEL_STRUCT_MEMBER(parent, _type, name) \
    if (next_member_is_specialized) { \
      cuda_spec_emit_const(const_defs, #parent, #name, kdata.parent.name); \
    } \
    else { \
      next_member_is_specialized = true; \
    }
#  include "kernel/data_template.h"
#  undef KERNEL_STRUCT_MEMBER
#  undef KERNEL_STRUCT_MEMBER_DONT_SPECIALIZE
  }

  int major = 0, minor = 0;
  cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, cuDevId);
  cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, cuDevId);
  int driver_version = 0;
  cuDriverGetVersion(&driver_version);

  const double hash_start = time_dt();
  const string source_md5 = path_files_md5_hash(path_join(path_get("source"), "kernel"));
  const double hash_time = time_dt() - hash_start;

  MD5Hash md5;
  md5.append("cuda_spec_v4");
  md5.append(string_printf("sm_%d%d_drv_%d", major, minor, driver_version));
  md5.append(source_md5);
  md5.append(global_defines);
  md5.append(const_defs);
  if (use_svm_jit) {
    md5.append(svm_jit.code);
  }
  const string cache_key = md5.get_hex();

  if (specialized_active_ && cuModuleSpecialized && specialized_cache_key_ == cache_key) {
    specialized_kernel_data_ = kdata;
    return;
  }

  const string cubin_file = string_printf(
      "cycles_cuda_spec_sm_%d%d_%s.cubin", major, minor, cache_key.c_str());
  const string cubin_path = path_cache_get(path_join("kernels", cubin_file));

  vector<uint8_t> cubin_bytes;
  bool from_cache = false;
  if (path_exists(cubin_path) && path_read_binary(cubin_path, cubin_bytes) && !cubin_bytes.empty())
  {
    from_cache = true;
  }
  else {
#  ifdef WITH_CUDA_DYNLOAD
    static thread_mutex nvrtc_init_mutex;
    static bool nvrtc_initialized = false;
    static bool nvrtc_available = false;
    {
      thread_scoped_lock lock(nvrtc_init_mutex);
      if (!nvrtc_initialized) {
        nvrtc_initialized = true;
        nvrtc_available = (cuewInit(CUEW_INIT_NVRTC) == CUEW_SUCCESS) &&
                          (nvrtcCreateProgram != nullptr) && (nvrtcCompileProgram != nullptr) &&
                          (nvrtcGetPTXSize != nullptr) && (nvrtcGetPTX != nullptr);
#    if !defined(_WIN32) && !defined(__APPLE__)
        if (nvrtc_available) {
          /* Preload libnvrtc-builtins.so from the same directory as libnvrtc.so so
           * nvrtcCompileProgram works even when LD_LIBRARY_PATH omits CUDA's lib64 dir. */
          Dl_info dli;
          if (dladdr((void *)nvrtcCompileProgram, &dli) && dli.dli_fname) {
            const string builtins_path = path_join(path_dirname(dli.dli_fname),
                                                   "libnvrtc-builtins.so");
            dlopen(builtins_path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
          }
        }
#    endif
      }
    }
    if (!nvrtc_available) {
      LOG_INFO << "CUDA specialization skipped: NVRTC library not available.";
      return;
    }
#  endif

    const double compile_start = time_dt();
    const string &tmpl = cuda_spec_get_template_source();
    const string marker = "/* __CUDA_SPEC_CONSTANTS__ */";
    const size_t marker_pos = tmpl.find(marker);
    if (marker_pos == string::npos) {
      LOG_WARNING << "CUDA specialization: marker not found in kernel_specialized.cu.";
      return;
    }

    string full_source;
    full_source.reserve(global_defines.size() + tmpl.size() + const_defs.size() +
                        svm_jit.code.size() + 64);
    full_source += global_defines;
    full_source.append(tmpl, 0, marker_pos);
    full_source += const_defs;
    full_source.append(tmpl, marker_pos + marker.size(), string::npos);

    if (use_svm_jit) {
      const string jit_marker = "/* __CUDA_SVM_JIT_CODE__ */";
      const size_t jit_pos = full_source.find(jit_marker);
      if (jit_pos == string::npos) {
        LOG_WARNING << "CUDA specialization: SVM JIT marker not found in kernel_specialized.cu.";
        return;
      }
      full_source.replace(jit_pos, jit_marker.size(), svm_jit.code);
    }

    nvrtcProgram prog = nullptr;
    nvrtcResult nres = nvrtcCreateProgram(
        &prog, full_source.c_str(), "kernel_specialized.cu", 0, nullptr, nullptr);
    if (nres != NVRTC_SUCCESS || !prog) {
      LOG_WARNING << "CUDA specialization: nvrtcCreateProgram failed ("
                  << nvrtcGetErrorString(nres) << ")";
      return;
    }

    const string arch_opt = string_printf("--gpu-architecture=compute_%d%d", major, minor);
    const char *options[] = {
        "-std=c++17",
        "-default-device",
        arch_opt.c_str(),
        "--use_fast_math",
        "-DNVCC",
        "-DCCL_NAMESPACE_BEGIN=",
        "-DCCL_NAMESPACE_END=",
    };

    nres = nvrtcCompileProgram(prog, sizeof(options) / sizeof(options[0]), options);
    if (nres != NVRTC_SUCCESS) {
      size_t log_size = 0;
      nvrtcGetProgramLogSize(prog, &log_size);
      string log_str(log_size, '\0');
      if (log_size > 1) {
        nvrtcGetProgramLog(prog, log_str.data());
      }
      LOG_WARNING << "CUDA specialization: nvrtcCompileProgram failed ("
                  << nvrtcGetErrorString(nres) << "):\n"
                  << log_str;
      nvrtcDestroyProgram(&prog);
      return;
    }

    size_t ptx_size = 0;
    nres = nvrtcGetPTXSize(prog, &ptx_size);
    if (nres != NVRTC_SUCCESS || ptx_size == 0) {
      nvrtcDestroyProgram(&prog);
      return;
    }
    string ptx(ptx_size, '\0');
    nres = nvrtcGetPTX(prog, ptx.data());
    nvrtcDestroyProgram(&prog);
    if (nres != NVRTC_SUCCESS) {
      return;
    }

    const double ptx_time = time_dt() - compile_start;

    /* Link PTX to native cubin via CUDA driver JIT so we can cache cubin on disk. */
    CUDAContextScope scope(this);
    char jit_err[8192] = {};
    CUjit_option jit_opts[3] = {
        CU_JIT_OPTIMIZATION_LEVEL,
        CU_JIT_ERROR_LOG_BUFFER,
        CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
    };
    void *jit_vals[3] = {
        (void *)(uintptr_t)4,
        (void *)jit_err,
        (void *)(uintptr_t)sizeof(jit_err),
    };

    CUlinkState link_state = nullptr;
    CUresult lres = cuLinkCreate(3, jit_opts, jit_vals, &link_state);
    if (lres != CUDA_SUCCESS) {
      LOG_WARNING << "CUDA specialization: cuLinkCreate failed (" << cuewErrorString(lres) << ")";
      return;
    }

    lres = cuLinkAddData(link_state,
                         CU_JIT_INPUT_PTX,
                         (void *)ptx.data(),
                         ptx.size(),
                         "kernel_specialized.ptx",
                         0,
                         nullptr,
                         nullptr);
    void *linked_cubin = nullptr;
    size_t linked_size = 0;
    if (lres == CUDA_SUCCESS) {
      lres = cuLinkComplete(link_state, &linked_cubin, &linked_size);
    }
    if (lres != CUDA_SUCCESS || !linked_cubin || linked_size == 0) {
      LOG_WARNING << "CUDA specialization: cuLink failed (" << cuewErrorString(lres) << "): "
                  << jit_err;
      cuLinkDestroy(link_state);
      return;
    }

    cubin_bytes.resize(linked_size);
    memcpy(cubin_bytes.data(), linked_cubin, linked_size);
    cuLinkDestroy(link_state);

    /* Atomically save cubin to cache. */
    path_create_directories(cubin_path);
    const string tmp_path = cubin_path +
                            string_printf(".tmp.%llu", (unsigned long long)(time_dt() * 1e6));
    if (path_write_binary(tmp_path, cubin_bytes)) {
      if (rename(tmp_path.c_str(), cubin_path.c_str()) != 0) {
        path_remove(tmp_path);
      }
    }

    LOG_INFO << "CUDA specialized shading cubin compiled in " << std::fixed << std::setprecision(3)
             << (time_dt() - compile_start) << "s (NVRTC=" << ptx_time
             << "s, ptxas=" << (time_dt() - compile_start - ptx_time) << "s, size="
             << string_human_readable_size(cubin_bytes.size()) << ")";
  }

  /* Load specialized module and mirror kernel_params from generic cuModule. */
  CUDAContextScope scope(this);
  CUmodule new_module = nullptr;
  CUresult mres = cuModuleLoadData(&new_module, cubin_bytes.data());
  if (mres != CUDA_SUCCESS || !new_module) {
    LOG_WARNING << "CUDA specialization: cuModuleLoadData failed (" << cuewErrorString(mres)
                << ")";
    return;
  }

  CUdeviceptr generic_params = 0, spec_params = 0;
  size_t generic_bytes = 0, spec_bytes = 0;
  if (cuModuleGetGlobal(&generic_params, &generic_bytes, cuModule, "kernel_params") !=
          CUDA_SUCCESS ||
      cuModuleGetGlobal(&spec_params, &spec_bytes, new_module, "kernel_params") != CUDA_SUCCESS ||
      generic_bytes != spec_bytes)
  {
    LOG_WARNING << "CUDA specialization: kernel_params mismatch (generic=" << generic_bytes
                << ", spec=" << spec_bytes << ")";
    cuModuleUnload(new_module);
    return;
  }

  if (cuMemcpyDtoD(spec_params, generic_params, generic_bytes) != CUDA_SUCCESS) {
    cuModuleUnload(new_module);
    return;
  }

  kernels.restore_generic();
  if (cuModuleSpecialized) {
    cuModuleUnload(cuModuleSpecialized);
    cuModuleSpecialized = nullptr;
  }

  cuModuleSpecialized = new_module;
  specialized_cache_key_ = cache_key;
  specialized_kernel_data_ = kdata;
  specialized_active_ = true;

  const DeviceKernel spec_kernels[] = {
      DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE,
      DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE,
      DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD,
      DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW,
      DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND,
      DEVICE_KERNEL_INTEGRATOR_COMPACT_STATES,
      DEVICE_KERNEL_INTEGRATOR_COMPACT_SHADOW_STATES,
  };
  for (DeviceKernel k : spec_kernels) {
    kernels.override_kernel(this, cuModuleSpecialized, k);
  }
  if (spec_bvh_intersect) {
    kernels.override_kernel(this, cuModuleSpecialized, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
    kernels.override_kernel(this, cuModuleSpecialized, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW);
    if (spec_features & KERNEL_FEATURE_SUBSURFACE) {
      kernels.override_kernel(
          this, cuModuleSpecialized, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE);
    }
  }

  LOG_INFO << "CUDA specialized shading kernels active (" << (from_cache ? "cached" : "compiled")
           << ", total=" << std::fixed << std::setprecision(3) << (time_dt() - start_time)
           << "s, hash=" << hash_time << "s, max_closures=" << spec_max_closures
           << ", cl_bytes=" << (compact_closure ? 64 : 80)
           << ", sep_cl=" << (separate_closures ? 1 : 0)
           << ", svm_stack=" << spec_svm_stack << ", closure_mask=0x" << std::hex << closure_mask
           << ", fresnel_mask=0x" << fresnel_mask << std::dec
           << ", thin_film=" << (has_thin_film ? 1 : 0)
           << ", aniso=" << (has_anisotropic ? 1 : 0)
           << ", sterm=" << (has_shadow_terminator_shading ? 1 : 0)
           << "/" << (has_shadow_terminator_geometry ? 1 : 0)
           << ", lmask=0x" << std::hex << light_type_mask << std::dec
           << ", sun=" << (has_sun_light_mis ? 1 : 0) << "/"
           << (has_non_constant_sun_lights ? 1 : 0)
           << ", std_nc=" << (has_non_constant_std_lights ? 1 : 0)
           << ", holdout=" << (has_holdout ? 1 : 0)
           << ", mesh_l=" << (has_mesh_lights ? 1 : 0)
           << ", std_l=" << (has_std_lights ? 1 : 0)
           << ", img=(t:" << (has_tiled_images ? 1 : 0) << ",u:" << (has_udim_images ? 1 : 0)
           << ",b:" << (has_bicubic_images ? 1 : 0) << ",v4:" << (has_vec4_images ? 1 : 0)
           << ",s1:" << (has_scalar_images ? 1 : 0) << ")"
           << ", lcg=" << (need_lcg_state ? 1 : 0)
           << ", dudv=" << (svm_scan.has_du_dv ? 1 : 0) << "/"
           << (svm_scan.has_non_bump_du_dv ? 1 : 0)
           << ", dpdu=" << (svm_scan.has_dpdu_dpdv ? 1 : 0) << "/"
           << (svm_scan.has_non_bump_dpdu_dpdv ? 1 : 0)
           << ", shlp=" << (svm_scan.shadow_uses_light_path ? 1 : 0)
           << ", rdiff=" << (need_ray_diff ? 1 : 0)
           << ", mblur=" << (has_motion_blur ? 1 : 0)
           << ", cnorm=" << (has_custom_normal ? 1 : 0)
           << ", tshad=" << (has_transparent_shadows ? 1 : 0)
           << ", split_ggx=" << (split_reflect_ggx ? 1 : 0)
           << ", bvh_spec=" << (spec_bvh_intersect ? 1 : 0)
           << "/" << (spec_bvh_have_instancing ? 1 : 0)
           << ", lcmask=0x" << std::hex << spec_light_camera_mask
           << "/0x" << spec_light_mis_mask << std::dec
           << ", inline_svm=" << (inline_svm ? 1 : 0) << ", svm_jit=(surf="
           << svm_jit.surface_compiled << "/" << svm_jit.surface_total
           << " uniq=" << svm_jit.surface_unique << " inl=" << svm_jit.surface_inlined
           << " comp=" << (svm_jit.surface_complete ? 1 : 0)
           << ", light=" << svm_jit.light_compiled << " comp=" << (svm_jit.light_complete ? 1 : 0)
           << ", shadow=" << svm_jit.shadow_compiled
           << " comp=" << (svm_jit.shadow_complete ? 1 : 0)
           << ", bg=" << svm_jit.background_compiled
           << " comp=" << (svm_jit.background_complete ? 1 : 0)
           << ", vol=" << svm_jit.volume_compiled
           << " comp=" << (svm_jit.volume_complete ? 1 : 0)
           << ", param=" << (svm_jit_parametric ? 1 : 0) << "))";
}

void CUDADevice::reserve_local_memory(const uint64_t kernel_features)
{
  /* Together with CU_CTX_LMEM_RESIZE_TO_MAX, this reserves local memory
   * needed for kernel launches, so that we can reliably figure out when
   * to allocate scene data in mapped host memory. */
  size_t total = 0, free_before = 0, free_after = 0;

  {
    CUDAContextScope scope(this);
    cuMemGetInfo(&free_before, &total);
  }

  {
    /* Use the biggest kernel for estimation. */
    const DeviceKernel test_kernel = (kernel_features & KERNEL_FEATURE_NODE_RAYTRACE) ?
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE :
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;

    /* Launch kernel, using just 1 block appears sufficient to reserve memory for all
     * multiprocessors. It would be good to do this in parallel for the multi GPU case
     * still to make it faster. */
    CUDADeviceQueue queue(this);

    device_ptr d_path_index = 0;
    device_ptr d_render_buffer = 0;
    int d_work_size = 0;
    device_ptr d_indirect_work_size = 0;

    queue.init_execution();
    if (test_kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE) {
      DeviceKernelArguments args(
          &d_path_index, &d_render_buffer, &d_work_size, &d_indirect_work_size);
      queue.enqueue(test_kernel, 1, args);
    }
    else {
      DeviceKernelArguments args(&d_path_index, &d_render_buffer, &d_work_size);
      queue.enqueue(test_kernel, 1, args);
    }
    queue.synchronize();
  }

  {
    CUDAContextScope scope(this);
    cuMemGetInfo(&free_after, &total);
  }

  LOG_INFO << "Local memory reserved " << string_human_readable_number(free_before - free_after)
           << " bytes. (" << string_human_readable_size(free_before - free_after) << ")";

#  if 0
  /* For testing mapped host memory, fill up device memory. */
  const size_t keep_mb = 1024;

  while (free_after > keep_mb * 1024 * 1024LL) {
    CUdeviceptr tmp;
    cuda_assert(cuMemAlloc(&tmp, 10 * 1024 * 1024LL));
    cuMemGetInfo(&free_after, &total);
  }
#  endif
}

GPUDevice::Mem *CUDADevice::generic_alloc(device_memory &mem, const size_t pitch_padding)
{
  /* Force frequently copied allocations into shared memory on integrated GPUs. */
  if (integrated_gpu && mem.type == MEM_READ_WRITE && mem.host_pointer) {
    mem.move_to_host = true;
    Mem *const cmem = GPUDevice::generic_alloc(mem, pitch_padding);
    mem.move_to_host = false;

    if (cmem && mem.shared_pointer && mem.host_pointer != mem.shared_pointer) {
      memcpy(mem.shared_pointer, mem.host_pointer, mem.memory_size());
      host_free(mem.type, mem.host_pointer, mem.memory_size());
      mem.host_pointer = mem.shared_pointer;
    }
    return cmem;
  }

  return GPUDevice::generic_alloc(mem, pitch_padding);
}

void CUDADevice::get_device_memory_info(size_t &total, size_t &free)
{
  wait_preload_kernels();
  CUDAContextScope scope(this);

  cuMemGetInfo(&free, &total);
}

bool CUDADevice::alloc_device(void *&device_pointer, const size_t size)
{
  wait_preload_kernels();
  CUDAContextScope scope(this);

  CUresult mem_alloc_result = cuMemAlloc((CUdeviceptr *)&device_pointer, size);
  return mem_alloc_result == CUDA_SUCCESS;
}

void CUDADevice::free_device(void *device_pointer)
{
  wait_preload_kernels();
  CUDAContextScope scope(this);

  cuda_assert(cuMemFree((CUdeviceptr)device_pointer));
}

bool CUDADevice::shared_alloc(void *&shared_pointer, const size_t size)
{
  wait_preload_kernels();
  const CUDAContextScope scope(this);

#  if 1
  /* Register memory aligned to large page boundaries, since on integrated GPUs that is currently
   * the most optimal path for performance. */
  shared_pointer = util_page_aligned_malloc(size);
  if (!shared_pointer) {
    return false;
  }
  const unsigned int flags = CU_MEMHOSTREGISTER_PORTABLE | CU_MEMHOSTREGISTER_DEVICEMAP;
  if (cuMemHostRegister(shared_pointer, size, flags) == CUDA_SUCCESS) {
    return true;
  }
  util_page_aligned_free(shared_pointer, size);
  shared_pointer = nullptr;
  return false;
#  else
  const unsigned int flags = CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP;
  CUresult mem_alloc_result = cuMemHostAlloc(&shared_pointer, size, flags);
  return mem_alloc_result == CUDA_SUCCESS;
#  endif
}

void CUDADevice::shared_free(void *shared_pointer, const size_t size)
{
  const CUDAContextScope scope(this);

#  if 1
  cuMemHostUnregister(shared_pointer);
  util_page_aligned_free(shared_pointer, size);
#  else
  cuMemFreeHost(shared_pointer);
#  endif
}

void *CUDADevice::shared_to_device_pointer(const void *shared_pointer)
{
  const CUDAContextScope scope(this);

  void *device_pointer = nullptr;
  cuda_assert(
      cuMemHostGetDevicePointer((CUdeviceptr *)&device_pointer, (void *)shared_pointer, 0));
  return device_pointer;
}

void CUDADevice::copy_host_to_device(void *device_pointer, void *host_pointer, const size_t size)
{
  wait_preload_kernels();
  if (size >= 2 * 1024 * 1024) {
    if (copy_host_to_device_fast((CUdeviceptr)device_pointer, host_pointer, size)) {
      return;
    }
  }

  const CUDAContextScope scope(this);

  cuda_assert(cuMemcpyHtoD((CUdeviceptr)device_pointer, host_pointer, size));
}

void CUDADevice::mem_alloc(device_memory &mem)
{
  if (mem.type == MEM_IMAGE_TEXTURE) {
    assert(!"mem_alloc not supported for images.");
  }
  else if (mem.type == MEM_GLOBAL) {
    assert(!"mem_alloc not supported for global memory.");
  }
  else {
    generic_alloc(mem);
  }
}

void CUDADevice::mem_copy_to(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_copy_to(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_copy_to((device_image &)mem);
  }
  else {
    if (!mem.device_pointer) {
      generic_alloc(mem);
      generic_copy_to(mem);
    }
    else if (mem.is_resident(this)) {
      generic_copy_to(mem);
    }
  }
}

void CUDADevice::mem_move_to_host(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_free(mem);
    global_alloc(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_free((device_image &)mem);
    image_alloc((device_image &)mem);
  }
  else {
    assert(!"mem_move_to_host only supported for image and global memory");
  }
}

void CUDADevice::mem_copy_from(
    device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem)
{
  if (mem.type == MEM_IMAGE_TEXTURE) {
    assert(!"mem_copy_from not supported for images.");
    return;
  }

  const size_t size = elem * w * h;
  const size_t offset = elem * y * w;

  if (!mem.host_pointer) {
    return;
  }
  if (!mem.device_pointer) {
    memset((char *)mem.host_pointer + offset, 0, size);
    return;
  }

  if (mem.is_shared(this) && mem.host_pointer == mem.shared_pointer) {
    return;
  }

  if (size >= 2 * 1024 * 1024) {
    if (copy_device_ptr_to_host_fast(
            (char *)mem.host_pointer + offset, mem.device_pointer + offset, size))
    {
      return;
    }
  }

  const CUDAContextScope scope(this);

  cuda_assert(cuMemcpyDtoH(
      (char *)mem.host_pointer + offset, (CUdeviceptr)mem.device_pointer + offset, size));
}

bool CUDADevice::ensure_pinned_staging_locked()
{
  constexpr size_t kChunkBytes = 4 * 1024 * 1024;
  if (!pinned_d2h_stream_) {
    /* Use CU_STREAM_DEFAULT so transfers are properly ordered with default-stream callers. */
    if (cuStreamCreate(&pinned_d2h_stream_, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
      return false;
    }
  }
  for (int i = 0; i < 2; ++i) {
    if (!pinned_d2h_events_[i]) {
      if (cuEventCreate(&pinned_d2h_events_[i], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        return false;
      }
    }
    if (!pinned_d2h_buf_[i]) {
      if (cuMemHostAlloc(&pinned_d2h_buf_[i], kChunkBytes, 0) != CUDA_SUCCESS) {
        return false;
      }
      pinned_d2h_chunk_bytes_ = kChunkBytes;
    }
  }
  return true;
}

static void parallel_memcpy(void *dst_void, const void *src_void, const size_t bytes)
{
  constexpr size_t kSliceBytes = 256 * 1024;
  if (bytes <= kSliceBytes) {
    memcpy(dst_void, src_void, bytes);
    return;
  }
  char *dst = static_cast<char *>(dst_void);
  const char *src = static_cast<const char *>(src_void);
  const size_t num_slices = (bytes + kSliceBytes - 1) / kSliceBytes;
  parallel_for(static_cast<size_t>(0), num_slices, [&](const size_t s) {
    const size_t s_off = s * kSliceBytes;
    const size_t s_len = min(kSliceBytes, bytes - s_off);
    memcpy(dst + s_off, src + s_off, s_len);
  });
}

bool CUDADevice::copy_host_to_device_fast(CUdeviceptr device_dst,
                                          const void *host_src,
                                          size_t num_bytes)
{
  if (num_bytes == 0) {
    return true;
  }
  if (!host_src || !device_dst) {
    return false;
  }

  const thread_scoped_lock staging_lock(pinned_staging_mutex_);
  const CUDAContextScope scope(this);

  if (!ensure_pinned_staging_locked()) {
    return false;
  }

  const size_t chunk_bytes = pinned_d2h_chunk_bytes_;
  const size_t num_chunks = (num_bytes + chunk_bytes - 1) / chunk_bytes;
  const char *src_bytes = static_cast<const char *>(host_src);

  for (size_t c = 0; c < num_chunks; ++c) {
    const size_t offset = c * chunk_bytes;
    const size_t bytes = min(chunk_bytes, num_bytes - offset);
    const int slot = static_cast<int>(c & 1);
    if (c >= 2) {
      if (cuEventSynchronize(pinned_d2h_events_[slot]) != CUDA_SUCCESS) {
        return false;
      }
    }
    parallel_memcpy(pinned_d2h_buf_[slot], src_bytes + offset, bytes);
    if (cuMemcpyHtoDAsync(device_dst + offset, pinned_d2h_buf_[slot], bytes, pinned_d2h_stream_) !=
        CUDA_SUCCESS)
    {
      return false;
    }
    if (cuEventRecord(pinned_d2h_events_[slot], pinned_d2h_stream_) != CUDA_SUCCESS) {
      return false;
    }
  }

  const int last_slot = static_cast<int>((num_chunks - 1) & 1);
  return cuEventSynchronize(pinned_d2h_events_[last_slot]) == CUDA_SUCCESS;
}

bool CUDADevice::copy_host_to_device_2d_fast(CUdeviceptr device_dst,
                                             size_t dst_pitch,
                                             const void *host_src,
                                             size_t src_pitch,
                                             size_t height)
{
  if (height == 0 || src_pitch == 0) {
    return true;
  }
  if (src_pitch == dst_pitch) {
    return copy_host_to_device_fast(device_dst, host_src, src_pitch * height);
  }
  if (!host_src || !device_dst) {
    return false;
  }

  const thread_scoped_lock staging_lock(pinned_staging_mutex_);
  const CUDAContextScope scope(this);

  if (!ensure_pinned_staging_locked()) {
    return false;
  }

  const size_t chunk_bytes = pinned_d2h_chunk_bytes_;
  if (src_pitch > chunk_bytes) {
    return false;
  }

  const size_t rows_per_chunk = max<size_t>(1, chunk_bytes / src_pitch);
  const char *src_bytes = static_cast<const char *>(host_src);
  size_t chunk_idx = 0;

  for (size_t y = 0; y < height; y += rows_per_chunk, ++chunk_idx) {
    const size_t rows = min(rows_per_chunk, height - y);
    const size_t bytes = rows * src_pitch;
    const int slot = static_cast<int>(chunk_idx & 1);
    if (chunk_idx >= 2) {
      if (cuEventSynchronize(pinned_d2h_events_[slot]) != CUDA_SUCCESS) {
        return false;
      }
    }
    parallel_memcpy(pinned_d2h_buf_[slot], src_bytes + y * src_pitch, bytes);

    CUDA_MEMCPY2D param;
    memset(&param, 0, sizeof(param));
    param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    param.dstDevice = device_dst + y * dst_pitch;
    param.dstPitch = dst_pitch;
    param.srcMemoryType = CU_MEMORYTYPE_HOST;
    param.srcHost = pinned_d2h_buf_[slot];
    param.srcPitch = src_pitch;
    param.WidthInBytes = src_pitch;
    param.Height = rows;
    if (cuMemcpy2DAsync(&param, pinned_d2h_stream_) != CUDA_SUCCESS) {
      return false;
    }
    if (cuEventRecord(pinned_d2h_events_[slot], pinned_d2h_stream_) != CUDA_SUCCESS) {
      return false;
    }
  }

  const int last_slot = static_cast<int>((chunk_idx - 1) & 1);
  return cuEventSynchronize(pinned_d2h_events_[last_slot]) == CUDA_SUCCESS;
}

bool CUDADevice::copy_device_ptr_to_host_fast(void *host_dst,
                                              device_ptr device_src,
                                              size_t num_bytes)
{
  if (num_bytes == 0) {
    return true;
  }
  if (!host_dst || !device_src) {
    return false;
  }

  const thread_scoped_lock staging_lock(pinned_staging_mutex_);
  const CUDAContextScope scope(this);

  if (!ensure_pinned_staging_locked()) {
    return false;
  }

  const size_t chunk_bytes = pinned_d2h_chunk_bytes_;
  const size_t num_chunks = (num_bytes + chunk_bytes - 1) / chunk_bytes;
  char *dst_bytes = static_cast<char *>(host_dst);

  auto enqueue_chunk = [&](const size_t c) -> bool {
    const size_t offset = c * chunk_bytes;
    const size_t bytes = min(chunk_bytes, num_bytes - offset);
    const int slot = static_cast<int>(c & 1);
    if (cuMemcpyDtoHAsync(pinned_d2h_buf_[slot],
                          static_cast<CUdeviceptr>(device_src + offset),
                          bytes,
                          pinned_d2h_stream_) != CUDA_SUCCESS)
    {
      return false;
    }
    return cuEventRecord(pinned_d2h_events_[slot], pinned_d2h_stream_) == CUDA_SUCCESS;
  };

  auto copy_chunk_to_dst = [&](const size_t c) {
    const size_t offset = c * chunk_bytes;
    const size_t bytes = min(chunk_bytes, num_bytes - offset);
    const int slot = static_cast<int>(c & 1);
    parallel_memcpy(dst_bytes + offset, pinned_d2h_buf_[slot], bytes);
  };

  if (!enqueue_chunk(0)) {
    return false;
  }

  for (size_t c = 1; c < num_chunks; ++c) {
    /* Overlap next chunk's pinned PCIe D2H with parallel CPU copy of previous chunk. */
    if (!enqueue_chunk(c)) {
      return false;
    }
    const int prev_slot = static_cast<int>((c - 1) & 1);
    if (cuEventSynchronize(pinned_d2h_events_[prev_slot]) != CUDA_SUCCESS) {
      return false;
    }
    copy_chunk_to_dst(c - 1);
  }

  const int last_slot = static_cast<int>((num_chunks - 1) & 1);
  if (cuEventSynchronize(pinned_d2h_events_[last_slot]) != CUDA_SUCCESS) {
    return false;
  }
  copy_chunk_to_dst(num_chunks - 1);

  return true;
}

void CUDADevice::mem_zero(device_memory &mem)
{
  if (!mem.device_pointer) {
    mem_alloc(mem);
  }
  if (!mem.device_pointer) {
    return;
  }

  if (mem.is_shared(this) && mem.host_pointer == mem.shared_pointer) {
    memset(mem.host_pointer, 0, mem.memory_size());
    return;
  }

  const CUDAContextScope scope(this);

  cuda_assert(cuMemsetD8((CUdeviceptr)mem.device_pointer, 0, mem.memory_size()));
}

void CUDADevice::mem_free(device_memory &mem)
{
  if (mem.type == MEM_GLOBAL) {
    global_free(mem);
  }
  else if (mem.type == MEM_IMAGE_TEXTURE) {
    image_free((device_image &)mem);
  }
  else {
    generic_free(mem);
  }
}

device_ptr CUDADevice::mem_alloc_sub_ptr(device_memory &mem, const size_t offset, size_t /*size*/)
{
  return (device_ptr)(((char *)mem.device_pointer) + mem.memory_elements_size(offset));
}

void CUDADevice::const_copy_to(const char *name, void *host, const size_t size)
{
  wait_preload_kernels();
  CUDAContextScope scope(this);
  CUdeviceptr mem;
  size_t bytes;

  cuda_assert(cuModuleGetGlobal(&mem, &bytes, cuModule, "kernel_params"));
  assert(bytes == sizeof(KernelParamsCUDA));

  if (strcmp(name, "data") == 0) {
    /* We need this value for shared memory size when launching integrator_sort_bucket_pass
     * and integrator_sort_write_pass kernels. */
    const KernelData *new_data = static_cast<const KernelData *>(host);
    scene_max_shaders_ = new_data->max_shaders;

    if (specialized_active_ && cuModuleSpecialized &&
        !cuda_spec_data_matches(*new_data, specialized_kernel_data_))
    {
      kernels.restore_generic();
      specialized_active_ = false;
    }
  }

  CUdeviceptr spec_mem = 0;
  size_t spec_bytes = 0;
  const bool mirror_spec =
      (specialized_active_ && cuModuleSpecialized &&
       cuModuleGetGlobal(&spec_mem, &spec_bytes, cuModuleSpecialized, "kernel_params") ==
           CUDA_SUCCESS &&
       spec_bytes == bytes);

  /* Update data storage pointers in launch parameters. */
#  define KERNEL_DATA_ARRAY(data_type, data_name) \
    if (strcmp(name, #data_name) == 0) { \
      cuda_assert(cuMemcpyHtoD(mem + offsetof(KernelParamsCUDA, data_name), host, size)); \
      if (mirror_spec) { \
        cuda_assert(cuMemcpyHtoD(spec_mem + offsetof(KernelParamsCUDA, data_name), host, size)); \
      } \
      return; \
    }
  KERNEL_DATA_ARRAY(KernelData, data)
  KERNEL_DATA_ARRAY(IntegratorStateGPU, integrator_state)
#  include "kernel/data_arrays.h"
#  undef KERNEL_DATA_ARRAY
}

void CUDADevice::global_alloc(device_memory &mem)
{
  if (mem.is_resident(this)) {
    generic_alloc(mem);
    generic_copy_to(mem);
  }

  const_copy_to(mem.global_name(), &mem.device_pointer, sizeof(mem.device_pointer));
}

void CUDADevice::global_copy_to(device_memory &mem)
{
  if (!mem.device_pointer) {
    generic_alloc(mem);
    generic_copy_to(mem);
  }
  else if (mem.is_resident(this)) {
    generic_copy_to(mem);
  }

  const_copy_to(mem.global_name(), &mem.device_pointer, sizeof(mem.device_pointer));
}

void CUDADevice::global_free(device_memory &mem)
{
  if (mem.is_resident(this) && mem.device_pointer) {
    generic_free(mem);
  }
}

static size_t tex_src_pitch(const device_image &mem)
{
  return mem.data_width * datatype_size(mem.data_type) * mem.data_elements;
}

static CUDA_MEMCPY2D tex_2d_copy_param(const device_image &mem, const int pitch_alignment)
{
  /* 2D image using pitch aligned linear memory. */
  const size_t src_pitch = tex_src_pitch(mem);
  const size_t dst_pitch = align_up(src_pitch, pitch_alignment);

  CUDA_MEMCPY2D param;
  memset(&param, 0, sizeof(param));
  param.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  param.dstDevice = mem.device_pointer;
  param.dstPitch = dst_pitch;
  param.srcMemoryType = CU_MEMORYTYPE_HOST;
  param.srcHost = mem.host_pointer;
  param.srcPitch = src_pitch;
  param.WidthInBytes = param.srcPitch;
  param.Height = mem.data_height;

  return param;
}

void CUDADevice::image_alloc(device_image &mem)
{
  wait_preload_kernels();
  CUDAContextScope scope(this);

  CUaddress_mode address_mode = CU_TR_ADDRESS_MODE_WRAP;
  switch (mem.info.extension) {
    case EXTENSION_REPEAT:
      address_mode = CU_TR_ADDRESS_MODE_WRAP;
      break;
    case EXTENSION_EXTEND:
      address_mode = CU_TR_ADDRESS_MODE_CLAMP;
      break;
    case EXTENSION_CLIP:
      address_mode = CU_TR_ADDRESS_MODE_BORDER;
      break;
    case EXTENSION_MIRROR:
      address_mode = CU_TR_ADDRESS_MODE_MIRROR;
      break;
    default:
      assert(0);
      break;
  }

  CUfilter_mode filter_mode;
  if (mem.info.interpolation == INTERPOLATION_CLOSEST) {
    filter_mode = CU_TR_FILTER_MODE_POINT;
  }
  else {
    filter_mode = CU_TR_FILTER_MODE_LINEAR;
  }

  /* Image Texture Storage
   *
   * Cycles expects to read all image data as normalized float values in
   * kernel/device/gpu/image.h. But storing all data as floats would be very inefficient due to the
   * huge size of float images. So in the code below, we define different texture types including
   * integer types, with the aim of using CUDA's default promotion behavior of integer data to
   * floating point data in the range [0, 1], as noted in the CUDA documentation on
   * cuTexObjectCreate API Call.
   *
   * Note that 32-bit integers are not supported by this promotion behavior and cannot be used
   * with Cycles's current implementation in kernel/device/gpu/image.h.
   */
  CUarray_format_enum format;
  switch (mem.data_type) {
    case TYPE_UCHAR:
      format = CU_AD_FORMAT_UNSIGNED_INT8;
      break;
    case TYPE_UINT16:
      format = CU_AD_FORMAT_UNSIGNED_INT16;
      break;
    case TYPE_FLOAT:
      format = CU_AD_FORMAT_FLOAT;
      break;
    case TYPE_HALF:
      format = CU_AD_FORMAT_HALF;
      break;
    default:
      assert(0);
      return;
  }

  Mem *cmem = nullptr;

  if (!mem.is_resident(this)) {
    thread_scoped_lock lock(device_mem_map_mutex);
    cmem = &device_mem_map[&mem];
    cmem->texobject = 0;
  }
  else if (mem.data_height > 0) {
    /* 2D image, using pitch aligned linear memory. */
    const size_t dst_pitch = align_up(tex_src_pitch(mem), pitch_alignment);
    const size_t dst_size = dst_pitch * mem.data_height;

    cmem = generic_alloc(mem, dst_size - mem.memory_size());
    if (!cmem) {
      return;
    }

    if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
      const size_t src_pitch = tex_src_pitch(mem);
      if (src_pitch * mem.data_height < 2 * 1024 * 1024 ||
          !copy_host_to_device_2d_fast(
              mem.device_pointer, dst_pitch, mem.host_pointer, src_pitch, mem.data_height))
      {
        const CUDA_MEMCPY2D param = tex_2d_copy_param(mem, pitch_alignment);
        cuda_assert(cuMemcpy2DUnaligned(&param));
      }
    }
  }
  else {
    /* 1D image, using linear memory. */
    cmem = generic_alloc(mem);
    if (!cmem) {
      return;
    }

    if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
      if (mem.memory_size() < 2 * 1024 * 1024 ||
          !copy_host_to_device_fast(mem.device_pointer, mem.host_pointer, mem.memory_size()))
      {
        cuda_assert(cuMemcpyHtoD(mem.device_pointer, mem.host_pointer, mem.memory_size()));
      }
    }
  }

  /* Set Mapping and tag that we need to (re-)upload to device */
  KernelImageInfo tex_info = mem.info;

  if (!is_nanovdb_type(mem.info.data_type)) {
    CUDA_RESOURCE_DESC resDesc;
    memset(&resDesc, 0, sizeof(resDesc));

    if (mem.data_height > 0) {
      const size_t dst_pitch = align_up(tex_src_pitch(mem), pitch_alignment);

      resDesc.resType = CU_RESOURCE_TYPE_PITCH2D;
      resDesc.res.pitch2D.devPtr = mem.device_pointer;
      resDesc.res.pitch2D.format = format;
      resDesc.res.pitch2D.numChannels = mem.data_elements;
      resDesc.res.pitch2D.height = mem.data_height;
      resDesc.res.pitch2D.width = mem.data_width;
      resDesc.res.pitch2D.pitchInBytes = dst_pitch;
    }
    else {
      resDesc.resType = CU_RESOURCE_TYPE_LINEAR;
      resDesc.res.linear.devPtr = mem.device_pointer;
      resDesc.res.linear.format = format;
      resDesc.res.linear.numChannels = mem.data_elements;
      resDesc.res.linear.sizeInBytes = mem.device_size;
    }

    CUDA_TEXTURE_DESC texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.addressMode[0] = address_mode;
    texDesc.addressMode[1] = address_mode;
    texDesc.addressMode[2] = address_mode;
    texDesc.filterMode = filter_mode;
    /* CUDA's flag CU_TRSF_READ_AS_INTEGER is intentionally not used and it is
     * significant, see above an explanation about how Blender treat images. */
    texDesc.flags = CU_TRSF_NORMALIZED_COORDINATES;

    thread_scoped_lock lock(device_mem_map_mutex);
    cmem = &device_mem_map[&mem];

    cuda_assert(cuTexObjectCreate(&cmem->texobject, &resDesc, &texDesc, nullptr));

    tex_info.data = (uint64_t)cmem->texobject;
  }
  else {
    tex_info.data = (uint64_t)mem.device_pointer;
  }

  /* Update image info. */
  image_info_update(mem.image_info_id, tex_info);
}

void CUDADevice::image_copy_to(device_image &mem)
{
  if (!mem.device_pointer) {
    /* Not yet allocated on device. */
    image_alloc(mem);
  }
  else if (!mem.is_resident(this)) {
    /* Peering with another device, may still need to create image info and object. */
    bool image_allocated = false;
    {
      thread_scoped_lock lock(image_info_mutex);
      image_allocated = mem.image_info_id < image_info.size() &&
                        image_info[mem.image_info_id].data != 0;
    }
    if (!image_allocated) {
      image_alloc(mem);
    }
  }
  else if (!(mem.is_shared(this) && mem.host_pointer == mem.shared_pointer)) {
    /* Resident and fully allocated, only copy. */
    if (mem.data_height > 0) {
      const size_t src_pitch = tex_src_pitch(mem);
      const size_t dst_pitch = align_up(src_pitch, pitch_alignment);
      if (src_pitch * mem.data_height < 2 * 1024 * 1024 ||
          !copy_host_to_device_2d_fast(
              mem.device_pointer, dst_pitch, mem.host_pointer, src_pitch, mem.data_height))
      {
        CUDAContextScope scope(this);
        const CUDA_MEMCPY2D param = tex_2d_copy_param(mem, pitch_alignment);
        cuda_assert(cuMemcpy2DUnaligned(&param));
      }
    }
    else {
      generic_copy_to(mem);
    }
  }
}

void CUDADevice::image_free(device_image &mem)
{
  CUDAContextScope scope(this);
  thread_scoped_lock lock(device_mem_map_mutex);

  /* Check if the memory was allocated for this device. */
  auto it = device_mem_map.find(&mem);
  if (it == device_mem_map.end()) {
    return;
  }

  const Mem &cmem = it->second;

  /* Always clear image info and image object, regardless of residency. */
  {
    thread_scoped_lock lock(image_info_mutex);
    image_info[mem.image_info_id] = KernelImageInfo();
  }

  if (cmem.texobject) {
    /* Free bindless texture. */
    cuTexObjectDestroy(cmem.texobject);
  }

  if (!mem.is_resident(this)) {
    /* Do not free memory here, since it was allocated on a different device. */
    device_mem_map.erase(device_mem_map.find(&mem));
  }
  else if (cmem.array) {
    /* Free array. */
    cuArrayDestroy(reinterpret_cast<CUarray>(cmem.array));
    stats.mem_free(mem.device_size);
    mem.device_pointer = 0;
    mem.device_size = 0;

    device_mem_map.erase(device_mem_map.find(&mem));
  }
  else {
    lock.unlock();
    generic_free(mem);
  }
}

unique_ptr<DeviceQueue> CUDADevice::gpu_queue_create()
{
  wait_preload_kernels();
  return make_unique<CUDADeviceQueue>(this);
}

bool CUDADevice::should_use_graphics_interop(const GraphicsInteropDevice &interop_device,
                                             const bool log)
{
  if (headless) {
    /* Avoid any call which might involve interaction with a graphics backend when we know that
     * we don't have active graphics context. This avoid crash on certain platforms when calling
     * cuGLGetDevices(). */
    return false;
  }

  CUDAContextScope scope(this);

  switch (interop_device.type) {
    case GraphicsInteropDevice::OPENGL: {
      /* Check whether this device is part of OpenGL context.
       *
       * Using CUDA device for graphics interoperability which is not part of the OpenGL context is
       * possible, but from the empiric measurements it can be considerably slower than using naive
       * pixels copy. */
      int num_all_devices = 0;
      cuda_assert(cuDeviceGetCount(&num_all_devices));

      if (num_all_devices == 0) {
        return false;
      }

      vector<CUdevice> gl_devices(num_all_devices);
      uint num_gl_devices = 0;
      cuGLGetDevices(&num_gl_devices, gl_devices.data(), num_all_devices, CU_GL_DEVICE_LIST_ALL);

      bool found = false;
      for (uint i = 0; i < num_gl_devices; ++i) {
        if (gl_devices[i] == cuDevice) {
          found = true;
          break;
        }
      }

      if (log) {
        if (found) {
          LOG_INFO << "Graphics interop: found matching OpenGL device for CUDA";
        }
        else {
          LOG_INFO << "Graphics interop: no matching OpenGL device for CUDA";
        }
      }

      return found;
    }
    case ccl::GraphicsInteropDevice::VULKAN: {
      /* Only do interop with matching device UUID. */
      CUuuid uuid = {};
      cuDeviceGetUuid(&uuid, cuDevice);
      const bool found = (sizeof(uuid.bytes) == interop_device.uuid.size() &&
                          memcmp(uuid.bytes, interop_device.uuid.data(), sizeof(uuid.bytes)) == 0);

      if (log) {
        if (found) {
          LOG_INFO << "Graphics interop: found matching Vulkan device for CUDA";
        }
        else {
          LOG_INFO << "Graphics interop: no matching Vulkan device for CUDA";
        }

        LOG_INFO << "Graphics Interop: CUDA UUID "
                 << string_hex(reinterpret_cast<uint8_t *>(uuid.bytes), sizeof(uuid.bytes))
                 << ", Vulkan UUID "
                 << string_hex(interop_device.uuid.data(), interop_device.uuid.size());
      }

      return found;
    }
    case GraphicsInteropDevice::METAL:
    case GraphicsInteropDevice::NONE: {
      return false;
    }
  }

  return false;
}

int CUDADevice::get_num_multiprocessors()
{
  return get_device_default_attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 0);
}

int CUDADevice::get_max_num_threads_per_multiprocessor()
{
  return get_device_default_attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, 0);
}

bool CUDADevice::get_device_attribute(CUdevice_attribute attribute, int *value)
{
  CUDAContextScope scope(this);

  return cuDeviceGetAttribute(value, attribute, cuDevice) == CUDA_SUCCESS;
}

int CUDADevice::get_device_default_attribute(CUdevice_attribute attribute, const int default_value)
{
  int value = 0;
  if (!get_device_attribute(attribute, &value)) {
    return default_value;
  }
  return value;
}

CCL_NAMESPACE_END

#endif
