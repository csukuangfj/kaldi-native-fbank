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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/feature-window.h"
#include "kaldi-native-fbank/csrc/online-feature.h"

namespace knf {

static std::vector<float> GetSamples(int32_t n) {
  std::vector<float> samples(n);
  for (int32_t i = 0; i != n; ++i) {
    // The amplitude and the mean change from frame to frame
    samples[i] = 1e-4f * i * std::sin(0.3f * i) + 1e-3f * (i % 1000);
  }
  return samples;
}

TEST(ExtractFourWindows, SameAsExtractWindow) {
  std::vector<float> samples = GetSamples(2000);

  FrameExtractionOptions opts;
  opts.dither = 0;

  for (bool remove_dc_offset : {true, false}) {
    for (bool snip_edges : {true, false}) {
      opts.remove_dc_offset = remove_dc_offset;
      opts.snip_edges = snip_edges;
      FeatureWindowFunction window_function(opts);

      int32_t num_frames = NumFrames(samples.size(), opts);
      for (int32_t f = 0; f + 4 <= num_frames; ++f) {
        std::vector<float> windows[4];
        float log_energy[4] = {};
        ExtractFourWindows(0, samples, f, opts, window_function, windows,
                           log_energy);

        for (int32_t k = 0; k != 4; ++k) {
          std::vector<float> window;
          float expected = 0;
          ExtractWindow(0, samples, f + k, opts, window_function, &window,
                        &expected);
          EXPECT_EQ(windows[k], window) << f << " " << k;
          EXPECT_NEAR(log_energy[k], expected, 1e-5) << f << " " << k;

          // Independent double-precision reference for pre-window log energy.
          if (snip_edges) {
            int64_t start = FirstSampleOfFrame(f + k, opts);
            int32_t win_len = opts.WindowSize();
            double mean = 0;
            if (remove_dc_offset) {
              for (int32_t i = 0; i != win_len; ++i) {
                mean += samples[start + i];
              }
              mean /= win_len;
            }
            double sum_sq = 0;
            for (int32_t i = 0; i != win_len; ++i) {
              double x = samples[start + i] - mean;
              sum_sq += x * x;
            }
            EXPECT_NEAR(log_energy[k], std::log(sum_sq), 1e-4) << f << " " << k;
          }
        }
      }
    }
  }
}

TEST(ExtractFourWindows, DithersEachWindow) {
  std::vector<float> samples(2000, 100.0f);

  FrameExtractionOptions opts;
  opts.dither = 1;
  opts.preemph_coeff = 0;
  opts.window_type = "rectangular";
  FeatureWindowFunction window_function(opts);

  std::vector<float> windows[4];
  ExtractFourWindows(0, samples, 0, opts, window_function, windows);

  // The input is constant and its mean is removed, so only noise is left.
  for (int32_t k = 0; k != 4; ++k) {
    double energy = 0;
    for (int32_t i = 0; i != opts.WindowSize(); ++i) {
      energy += windows[k][i] * windows[k][i];
    }
    EXPECT_NEAR(energy / opts.WindowSize(), 1, 0.5) << k;
    EXPECT_NE(windows[k], windows[(k + 1) % 4]) << k;
  }
}

TEST(ExtractEightWindows, SameAsExtractWindow) {
  std::vector<float> samples = GetSamples(3200);

  FrameExtractionOptions opts;
  opts.dither = 0;

  for (bool remove_dc_offset : {true, false}) {
    for (bool snip_edges : {true, false}) {
      for (float preemph : {0.97f, 0.0f}) {
        for (bool round_pow2 : {true, false}) {
          opts.remove_dc_offset = remove_dc_offset;
          opts.snip_edges = snip_edges;
          opts.preemph_coeff = preemph;
          opts.round_to_power_of_two = round_pow2;
          FeatureWindowFunction window_function(opts);

          int32_t num_frames = NumFrames(samples.size(), opts);
          int32_t padded = opts.PaddedWindowSize();
          for (int32_t f = 0; f + 8 <= num_frames; ++f) {
            std::vector<float> windows[8];
            // Pre-fill with non-zero sentinel values to verify FFT tail
            // zero-padding is written even when reusing dirty buffers.
            for (auto &w : windows) {
              w.assign(padded, 123.0f);
            }
            float log_energy[8] = {};
            ExtractEightWindows(0, samples, f, opts, window_function, windows,
                                log_energy);

            for (int32_t k = 0; k != 8; ++k) {
              std::vector<float> window(padded, -456.0f);
              float expected = 0;
              ExtractWindow(0, samples, f + k, opts, window_function, &window,
                            &expected);
              EXPECT_EQ(windows[k], window)
                  << f << " " << k << " dc=" << remove_dc_offset
                  << " snip=" << snip_edges << " pre=" << preemph;
              EXPECT_EQ(log_energy[k], expected)
                  << f << " " << k << " dc=" << remove_dc_offset
                  << " snip=" << snip_edges << " pre=" << preemph;
            }
          }
        }
      }
    }
  }
}

TEST(ExtractEightWindows, DithersEachWindow) {
  std::vector<float> samples(3200, 100.0f);

  FrameExtractionOptions opts;
  opts.dither = 1;
  opts.preemph_coeff = 0;
  opts.window_type = "rectangular";
  FeatureWindowFunction window_function(opts);

  std::vector<float> windows[8];
  ExtractEightWindows(0, samples, 0, opts, window_function, windows);

  for (int32_t k = 0; k != 8; ++k) {
    double energy = 0;
    for (int32_t i = 0; i != opts.WindowSize(); ++i) {
      energy += windows[k][i] * windows[k][i];
    }
    EXPECT_NEAR(energy / opts.WindowSize(), 1, 0.5) << k;
    EXPECT_NE(windows[k], windows[(k + 1) % 8]) << k;
  }
}

// If the whole waveform is given at once, most frames are processed in groups
// of eight. Medium chunks exercise groups of four, and small pieces process
// frames one by one.
TEST(OnlineFbank, ChunkSizeDoesNotMatter) {
  std::vector<float> samples = GetSamples(8000);

  FbankOptions opts;
  opts.frame_opts.dither = 0;
  opts.use_energy = true;

  for (bool snip_edges : {true, false}) {
    opts.frame_opts.snip_edges = snip_edges;

    OnlineFbank whole(opts);
    whole.AcceptWaveform(16000, samples.data(), samples.size());
    whole.InputFinished();

    OnlineFbank medium(opts);
    for (int32_t i = 0; i < static_cast<int32_t>(samples.size()); i += 640) {
      int32_t n = std::min<int32_t>(640, samples.size() - i);
      medium.AcceptWaveform(16000, samples.data() + i, n);
    }
    medium.InputFinished();

    OnlineFbank pieces(opts);
    int32_t chunk = 100;  // less than the frame shift
    for (int32_t i = 0; i < static_cast<int32_t>(samples.size()); i += chunk) {
      pieces.AcceptWaveform(16000, samples.data() + i, chunk);
    }
    pieces.InputFinished();

    ASSERT_EQ(whole.NumFramesReady(), snip_edges ? 48 : 50);
    ASSERT_EQ(whole.NumFramesReady(), medium.NumFramesReady());
    ASSERT_EQ(whole.NumFramesReady(), pieces.NumFramesReady());
    for (int32_t f = 0; f != whole.NumFramesReady(); ++f) {
      const float *actual = whole.GetFrame(f);
      const float *mid = medium.GetFrame(f);
      const float *expected = pieces.GetFrame(f);
      for (int32_t k = 0; k != whole.Dim(); ++k) {
        ASSERT_EQ(actual[k], expected[k]) << f << " " << k;
        ASSERT_EQ(mid[k], expected[k]) << f << " " << k;
      }
    }
  }
}

}  // namespace knf
