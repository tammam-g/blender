/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/string.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceInfo;
class Profiler;
class Stats;

bool device_cuda_init();

unique_ptr<Device> device_cuda_create(const DeviceInfo &info,
                                      Stats &stats,
                                      Profiler &profiler,
                                      bool headless);

void device_cuda_info(vector<DeviceInfo> &devices);

string device_cuda_capabilities();

/* Retain the primary context of a CUDA device on a background thread, so that creating the
 * device later does not have to wait for context creation. */
void device_cuda_prewarm(const int ordinal);
/* Wait for a pending prewarm of the device. */
void device_cuda_prewarm_wait(const int ordinal);
/* Wait for a pending prewarm of the device and drop its context reference, once the device
 * holds its own. */
void device_cuda_prewarm_release(const int ordinal);
/* Drop all prewarmed contexts. */
void device_cuda_prewarm_free();

CCL_NAMESPACE_END
