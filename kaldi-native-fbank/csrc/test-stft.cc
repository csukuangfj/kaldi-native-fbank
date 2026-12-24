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
#include "kaldi-native-fbank/csrc/feature-window.h"
#include "kaldi-native-fbank/csrc/istft.h"
#include "kaldi-native-fbank/csrc/stft.h"

namespace knf {

static std::vector<float> GetSamples() {
  return {1, -1, 3, 8, 20, 6, 0, 2, 9, 5, -4, 7};
}

// The expected values are from
//
//   x = torch.tensor([1., -1, 3, 8, 20, 6, 0, 2, 9, 5, -4, 7])
//   torch.stft(x, n_fft=8, hop_length=4, win_length=5,
//              window=torch.hann_window(5), center=False,
//              return_complex=True).T
TEST(Stft, WindowShorterThanFft) {
  const float real[2][5] = {
      {28.435661f, -24.672638f, 17.053696f, -11.507702f, 9.817628f},
      {11.677051f, -10.641241f, 8.140576f, -5.639912f, 4.604102f}};
  const float imag[2][5] = {{0, -4.687351f, 5.163119f, -2.614402f, 0},
                            {0, -0.057671f, 0.081560f, -0.057671f, 0}};

  StftConfig config;
  config.n_fft = 8;
  config.hop_length = 4;
  config.center = false;

  for (bool explicit_window : {false, true}) {
    if (explicit_window) {
      config.win_length = 0;
      config.window_type = "";
      config.window = GetWindow("hann", 5);
    } else {
      config.win_length = 5;
      config.window_type = "hann";
    }

    std::vector<float> samples = GetSamples();
    StftResult r = Stft(config).Compute(samples.data(), samples.size());
    ASSERT_EQ(r.num_frames, 2);
    for (int32_t t = 0; t != 2; ++t) {
      for (int32_t k = 0; k != 5; ++k) {
        EXPECT_NEAR(r.real[t * 5 + k], real[t][k], 1e-4) << t << " " << k;
        EXPECT_NEAR(r.imag[t * 5 + k], imag[t][k], 1e-4) << t << " " << k;
      }
    }
  }
}

TEST(Stft, WindowLongerThanFftThrows) {
  StftConfig config;
  config.n_fft = 8;
  config.hop_length = 4;
  config.win_length = 9;
  config.window_type = "hann";
  EXPECT_THROW(Stft{config}, std::invalid_argument);
  EXPECT_THROW(IStft{config}, std::invalid_argument);

  config.win_length = 8;
  config.window.assign(9, 1.0f);
  EXPECT_THROW(Stft{config}, std::invalid_argument);
  EXPECT_THROW(IStft{config}, std::invalid_argument);
}

TEST(IStft, WindowShorterThanFftRoundTrip) {
  StftConfig config;
  config.n_fft = 8;
  config.hop_length = 2;
  config.win_length = 5;
  config.window_type = "hann";

  std::vector<float> samples = GetSamples();
  StftResult r = Stft(config).Compute(samples.data(), samples.size());
  std::vector<float> actual = IStft(config).Compute(r);

  ASSERT_EQ(actual.size(), samples.size());
  for (size_t i = 0; i != samples.size(); ++i) {
    EXPECT_NEAR(actual[i], samples[i], 1e-4) << i;
  }
}

}  // namespace knf
