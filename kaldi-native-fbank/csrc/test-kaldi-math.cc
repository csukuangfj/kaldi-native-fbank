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

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/kaldi-math.h"

namespace knf {

// On Windows, Rand() always calls rand() and ignores its argument.
#if !defined(_WIN32)

// Dither() calls RandGauss(&state) for each sample. Rand(&state) must use only
// the given state, not the state of rand(), which all threads share.
TEST(Rand, UsesOnlyTheGivenState) {
  RandomState a;
  RandomState b;
  a.seed = 1234;
  b.seed = 1234;

  for (int32_t i = 0; i != 100; ++i) {
    int r = Rand(&a);
    Rand();  // advances the state of rand()
    ASSERT_EQ(Rand(&b), r) << i;
  }

  EXPECT_NE(a.seed, 1234u);
  EXPECT_EQ(a.seed, b.seed);
}

#endif  // !defined(_WIN32)

TEST(Rand, GaussHasUnitVariance) {
  RandomState state;
  state.seed = 1;

  constexpr int32_t kN = 200000;
  double sum = 0;
  double sumsq = 0;
  for (int32_t i = 0; i != kN; ++i) {
    double x = RandGauss(&state);
    sum += x;
    sumsq += x * x;
  }

  EXPECT_NEAR(sum / kN, 0, 0.02);
  EXPECT_NEAR(sumsq / kN, 1, 0.02);
}

}  // namespace knf
