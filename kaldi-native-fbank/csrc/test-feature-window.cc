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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-window.h"

namespace knf {

static std::vector<float> GetSamples(int32_t n) {
  std::vector<float> samples(n);
  for (int32_t i = 0; i != n; ++i) {
    samples[i] = std::sin(0.3f * i) + 0.1f;
  }
  return samples;
}

TEST(ExtractWindow, IgnoresPreviousContentOfWindow) {
  std::vector<float> samples = GetSamples(600);

  FrameExtractionOptions opts;
  opts.dither = 0;

  for (bool round_to_power_of_two : {true, false}) {
    for (bool snip_edges : {true, false}) {
      opts.round_to_power_of_two = round_to_power_of_two;
      opts.snip_edges = snip_edges;
      FeatureWindowFunction window_function(opts);

      std::vector<float> expected;
      ExtractWindow(0, samples, 0, opts, window_function, &expected);
      ASSERT_EQ(expected.size(), opts.PaddedWindowSize());
      for (size_t i = opts.WindowSize(); i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], 0) << i;
      }

      std::vector<float> reused(opts.PaddedWindowSize(), 100.0f);
      ExtractWindow(0, samples, 0, opts, window_function, &reused);
      EXPECT_EQ(reused, expected);
    }
  }
}

// FbankComputer::Compute() uses the window as its workspace.
TEST(ExtractWindow, WindowCanBeReusedForAllFrames) {
  std::vector<float> samples = GetSamples(16000);

  FbankOptions opts;
  opts.frame_opts.dither = 0;
  FbankComputer computer(opts);
  FeatureWindowFunction window_function(opts.frame_opts);

  std::vector<float> reused;
  std::vector<float> actual(computer.Dim());
  std::vector<float> expected(computer.Dim());
  int32_t num_frames = NumFrames(samples.size(), opts.frame_opts);
  ASSERT_EQ(num_frames, 98);

  for (int32_t f = 0; f != num_frames; ++f) {
    ExtractWindow(0, samples, f, opts.frame_opts, window_function, &reused);
    computer.Compute(0, 1.0f, &reused, actual.data());

    std::vector<float> fresh;
    ExtractWindow(0, samples, f, opts.frame_opts, window_function, &fresh);
    computer.Compute(0, 1.0f, &fresh, expected.data());

    ASSERT_EQ(actual, expected) << f;
  }
}

}  // namespace knf
