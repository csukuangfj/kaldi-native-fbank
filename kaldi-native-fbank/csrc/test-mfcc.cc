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
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-mfcc.h"

namespace knf {

// Without energy and liftering, MFCC is the DCT of the log mel energies.
TEST(MfccComputer, IsDctOfLogMelEnergies) {
  constexpr double kPi = 3.14159265358979323846;

  for (int32_t num_bins : {23, 40}) {
    FbankOptions fbank_opts;
    fbank_opts.frame_opts.dither = 0;
    fbank_opts.mel_opts.num_bins = num_bins;

    std::vector<float> frame(fbank_opts.frame_opts.PaddedWindowSize());
    for (int32_t i = 0; i != fbank_opts.frame_opts.WindowSize(); ++i) {
      frame[i] = std::sin(0.002f * i * i) + 0.1f;
    }

    std::vector<float> log_mel(num_bins);
    std::vector<float> tmp = frame;
    FbankComputer(fbank_opts).Compute(0, 1.0f, &tmp, log_mel.data());

    // MfccComputer processes the rows of the DCT matrix in blocks, so test
    // sizes around a multiple of the block size.
    for (int32_t num_ceps : {1, 7, 8, 9, 13, 16, 17, 23}) {
      MfccOptions opts;
      opts.frame_opts = fbank_opts.frame_opts;
      opts.mel_opts = fbank_opts.mel_opts;
      opts.num_ceps = num_ceps;
      opts.use_energy = false;
      opts.cepstral_lifter = 0;

      // The last element must not be written to
      std::vector<float> mfcc(num_ceps + 1, 100.0f);
      tmp = frame;
      MfccComputer(opts).Compute(0, 1.0f, &tmp, mfcc.data());

      for (int32_t k = 0; k != num_ceps; ++k) {
        double expected = 0;
        for (int32_t n = 0; n != num_bins; ++n) {
          expected += log_mel[n] * std::cos(kPi / num_bins * (n + 0.5) * k);
        }
        expected *= std::sqrt((k == 0 ? 1.0 : 2.0) / num_bins);
        EXPECT_NEAR(mfcc[k], expected, 1e-4)
            << num_bins << " " << num_ceps << " " << k;
      }
      EXPECT_EQ(mfcc[num_ceps], 100.0f);
    }
  }
}

}  // namespace knf
