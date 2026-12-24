/**
 * Copyright 2009-2011  Karel Vesely;  Petr Motlicek;  Microsoft Corporation
 *                2013  Johns Hopkins University (author: Daniel Povey)
 *                2014  IMSL, PKU-HKUST (author: Wei Shi)
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/feature-functions.cc
 *
 * See LICENSE for clarification regarding multiple authors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kaldi-native-fbank/csrc/feature-functions.h"

#include <cstdint>
#include <vector>

namespace knf {

void ComputePowerSpectrum(std::vector<float> *complex_fft) {
  int32_t dim = complex_fft->size();

  // now we have in complex_fft, first half of complex spectrum
  // it's stored as [real0, realN/2, real1, im1, real2, im2, ...]

  float *p = complex_fft->data();
  int32_t half_dim = dim / 2;
  float first_energy = p[0] * p[0];
  float last_energy = p[1] * p[1];  // handle this special case

  int32_t i = 1;
  // Unroll by 4 and load before storing so compilers do not fall back to a
  // scalar loop on the in-place p[i] vs p[2*i] alias check.
  for (; i + 4 <= half_dim; i += 4) {
    float r0 = p[2 * i];
    float im0 = p[2 * i + 1];
    float r1 = p[2 * i + 2];
    float im1 = p[2 * i + 3];
    float r2 = p[2 * i + 4];
    float im2 = p[2 * i + 5];
    float r3 = p[2 * i + 6];
    float im3 = p[2 * i + 7];
    p[i] = r0 * r0 + im0 * im0;
    p[i + 1] = r1 * r1 + im1 * im1;
    p[i + 2] = r2 * r2 + im2 * im2;
    p[i + 3] = r3 * r3 + im3 * im3;
  }
  for (; i < half_dim; ++i) {
    float real = p[i * 2];
    float im = p[i * 2 + 1];
    p[i] = real * real + im * im;
  }
  p[0] = first_energy;
  p[half_dim] = last_energy;  // Will actually never be used, and anyway
  // if the signal has been bandlimited sensibly this should be zero.
}

}  // namespace knf
