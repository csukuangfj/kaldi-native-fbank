/**
 * Copyright      2026  Xiaomi Corporation (authors: Fangjun Kuang)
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

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/istft.h"
#include "kaldi-native-fbank/csrc/stft.h"

namespace knf {

static StftConfig GetConfig(bool center) {
  StftConfig config;
  config.n_fft = 16;
  config.hop_length = 4;
  config.win_length = 16;
  config.window_type = "hann";
  config.center = center;
  return config;
}

TEST(Stft, NoCenterInputShorterThanFftHasNoFrames) {
  Stft stft(GetConfig(false));

  // All samples are in a larger buffer, so reading past n is well defined and
  // the test fails even without a sanitizer.
  std::vector<float> samples(64, 1.0f);
  for (int32_t n = 0; n != 16; ++n) {
    StftResult r = stft.Compute(samples.data(), n);
    EXPECT_EQ(r.num_frames, 0) << n;
    EXPECT_TRUE(r.real.empty()) << n;
    EXPECT_TRUE(r.imag.empty()) << n;
  }

  EXPECT_EQ(stft.Compute(samples.data(), 16).num_frames, 1);
  EXPECT_EQ(stft.Compute(samples.data(), 19).num_frames, 1);
  EXPECT_EQ(stft.Compute(samples.data(), 20).num_frames, 2);
}

TEST(Stft, ReflectNeedsMoreThanHalfFftSamples) {
  Stft stft(GetConfig(true));

  std::vector<float> samples(64, 1.0f);
  const float *data = samples.data() + 32;
  for (int32_t n = 0; n != 9; ++n) {
    EXPECT_THROW(stft.Compute(data, n), std::invalid_argument) << n;
  }

  EXPECT_EQ(stft.Compute(data, 9).num_frames, 3);
}

TEST(Stft, ReplicateNeedsOneSample) {
  StftConfig config = GetConfig(true);
  config.pad_mode = "replicate";
  Stft stft(config);

  std::vector<float> samples(64, 1.0f);
  const float *data = samples.data() + 32;
  EXPECT_THROW(stft.Compute(data, 0), std::invalid_argument);

  // The padded signal is constant, so bin 0 is the sum of the window.
  StftResult r = stft.Compute(data, 1);
  ASSERT_EQ(r.num_frames, 1);
  EXPECT_NEAR(r.real[0], 8, 1e-4);
}

TEST(IStft, NoFramesGivesNoSamples) {
  EXPECT_TRUE(IStft(GetConfig(true)).Compute(StftResult{}).empty());
  EXPECT_TRUE(IStft(GetConfig(false)).Compute(StftResult{}).empty());
}

}  // namespace knf
