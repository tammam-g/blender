/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* Interpolated lookup table access */

ccl_device_forceinline float lookup_table_fetch(KernelGlobals kg, const int index)
{
#ifdef __KERNEL_CUDA__
  return __ldg(&kernel_data_fetch(lookup_table, index));
#else
  return kernel_data_fetch(lookup_table, index);
#endif
}

ccl_device float lookup_table_read(KernelGlobals kg, float x, const int offset, const int size)
{
  x = saturatef(x) * (size - 1);

  const int index = min(float_to_int(x), size - 1);
  const int nindex = min(index + 1, size - 1);
  const float t = x - index;

  const float data0 = lookup_table_fetch(kg, index + offset);
  const float data1 = lookup_table_fetch(kg, nindex + offset);
  return mix(data0, data1, t);
}

ccl_device float lookup_table_read_2D(
    KernelGlobals kg, float x, float y, const int offset, const int xsize, const int ysize)
{
  x = saturatef(x) * (xsize - 1);
  y = saturatef(y) * (ysize - 1);

  const int ix = min(float_to_int(x), xsize - 1);
  const int nix = min(ix + 1, xsize - 1);
  const float tx = x - ix;

  const int iy = min(float_to_int(y), ysize - 1);
  const int niy = min(iy + 1, ysize - 1);
  const float ty = y - iy;

  const int row0 = offset + xsize * iy;
  const int row1 = offset + xsize * niy;

  const float d0 = mix(lookup_table_fetch(kg, row0 + ix), lookup_table_fetch(kg, row0 + nix), tx);
  const float d1 = mix(lookup_table_fetch(kg, row1 + ix), lookup_table_fetch(kg, row1 + nix), tx);
  return mix(d0, d1, ty);
}

ccl_device float3 lookup_table_read_2D_3ch(KernelGlobals kg,
                                           float x,
                                           float y,
                                           const int offset,
                                           const int xsize,
                                           const int ysize)
{
  x = saturatef(x) * (xsize - 1);
  y = saturatef(y) * (ysize - 1);

  const int ix = min(float_to_int(x), xsize - 1);
  const int nix = min(ix + 1, xsize - 1);
  const float tx = x - ix;

  const int iy = min(float_to_int(y), ysize - 1);
  const int niy = min(iy + 1, ysize - 1);
  const float ty = y - iy;

  const int stride = xsize * ysize;
  const int o00 = offset + xsize * iy + ix;
  const int o01 = offset + xsize * iy + nix;
  const int o10 = offset + xsize * niy + ix;
  const int o11 = offset + xsize * niy + nix;

  const float c0 = mix(mix(lookup_table_fetch(kg, o00), lookup_table_fetch(kg, o01), tx),
                       mix(lookup_table_fetch(kg, o10), lookup_table_fetch(kg, o11), tx),
                       ty);
  const float c1 = mix(
      mix(lookup_table_fetch(kg, o00 + stride), lookup_table_fetch(kg, o01 + stride), tx),
      mix(lookup_table_fetch(kg, o10 + stride), lookup_table_fetch(kg, o11 + stride), tx),
      ty);
  const float c2 = mix(
      mix(lookup_table_fetch(kg, o00 + 2 * stride), lookup_table_fetch(kg, o01 + 2 * stride), tx),
      mix(lookup_table_fetch(kg, o10 + 2 * stride), lookup_table_fetch(kg, o11 + 2 * stride), tx),
      ty);
  return make_float3(c0, c1, c2);
}

ccl_device float lookup_table_read_3D(KernelGlobals kg,
                                      float x,
                                      float y,
                                      float z,
                                      const int offset,
                                      const int xsize,
                                      const int ysize,
                                      const int zsize)
{
  x = saturatef(x) * (xsize - 1);
  y = saturatef(y) * (ysize - 1);
  z = saturatef(z) * (zsize - 1);

  const int ix = min(float_to_int(x), xsize - 1);
  const int nix = min(ix + 1, xsize - 1);
  const float tx = x - ix;

  const int iy = min(float_to_int(y), ysize - 1);
  const int niy = min(iy + 1, ysize - 1);
  const float ty = y - iy;

  const int iz = min(float_to_int(z), zsize - 1);
  const int niz = min(iz + 1, zsize - 1);
  const float tz = z - iz;

  const int slice_stride = xsize * ysize;
  const int s0 = offset + slice_stride * iz;
  const int s1 = offset + slice_stride * niz;

  const int r00 = s0 + xsize * iy;
  const int r01 = s0 + xsize * niy;
  const float d0 = mix(
      mix(lookup_table_fetch(kg, r00 + ix), lookup_table_fetch(kg, r00 + nix), tx),
      mix(lookup_table_fetch(kg, r01 + ix), lookup_table_fetch(kg, r01 + nix), tx),
      ty);

  const int r10 = s1 + xsize * iy;
  const int r11 = s1 + xsize * niy;
  const float d1 = mix(
      mix(lookup_table_fetch(kg, r10 + ix), lookup_table_fetch(kg, r10 + nix), tx),
      mix(lookup_table_fetch(kg, r11 + ix), lookup_table_fetch(kg, r11 + nix), tx),
      ty);

  return mix(d0, d1, tz);
}

CCL_NAMESPACE_END
