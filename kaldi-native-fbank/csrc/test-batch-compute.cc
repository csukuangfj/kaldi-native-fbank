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
#include <limits>
#include <stdexcept>
#include <vector>

#include "gtest/gtest.h"
#include "kaldi-native-fbank/csrc/feature-fbank.h"
#include "kaldi-native-fbank/csrc/feature-functions.h"
#include "kaldi-native-fbank/csrc/feature-mfcc.h"
#include "kaldi-native-fbank/csrc/mel-computations.h"
#include "kaldi-native-fbank/csrc/online-feature.h"
#include "kaldi-native-fbank/csrc/rfft.h"
#include "kaldi-native-fbank/csrc/whisper-feature.h"

namespace knf {

namespace {

std::vector<float> MakeSamples(int32_t n) {
  std::vector<float> samples(n);
  for (int32_t i = 0; i != n; ++i) {
    samples[i] = 0.4f * std::sin(0.017f * i) + 0.2f * std::cos(0.073f * i) +
                 1e-3f * ((i % 97) - 48);
  }
  return samples;
}

}  // namespace

TEST(ComputePowerSpectrum, MatchesReferenceAcrossSizes) {
  for (int32_t dim : {4, 6, 8, 10, 12, 14, 16, 18, 20, 400, 512}) {
    int32_t half = dim / 2;
    std::vector<float> in(dim);
    for (int32_t i = 0; i != dim; ++i) {
      in[i] = 0.1f * static_cast<float>(i - half) + 0.03f * std::sin(0.5f * i);
    }

    std::vector<float> expected(half + 1);
    expected[0] = in[0] * in[0];
    expected[half] = in[1] * in[1];
    for (int32_t i = 1; i != half; ++i) {
      expected[i] = in[2 * i] * in[2 * i] + in[2 * i + 1] * in[2 * i + 1];
    }

    std::vector<float> actual = in;
    ComputePowerSpectrum(&actual);
    for (int32_t i = 0; i <= half; ++i) {
      EXPECT_EQ(actual[i], expected[i]) << "dim=" << dim << " i=" << i;
    }

    Rfft rfft(dim);
    std::vector<float> via_rfft = in;
    rfft.Compute(via_rfft.data());
    ComputePowerSpectrum(&via_rfft);

    std::vector<float> direct(half + 1);
    rfft.ComputePowerSpectrum(in.data(), direct.data());
    for (int32_t i = 0; i <= half; ++i) {
      EXPECT_EQ(direct[i], via_rfft[i]) << "rfft dim=" << dim << " i=" << i;
    }

    // Also verify in-place aliasing (in == power_out).
    std::vector<float> inplace = in;
    rfft.ComputePowerSpectrum(inplace.data(), inplace.data());
    for (int32_t i = 0; i <= half; ++i) {
      EXPECT_EQ(inplace[i], via_rfft[i]) << "inplace dim=" << dim << " i=" << i;
    }
  }
}

TEST(MelBanksBatch, MatchesSingleFrame) {
  std::vector<float> samples = MakeSamples(3200);
  FrameExtractionOptions frame_opts;
  frame_opts.dither = 0.0f;
  FeatureWindowFunction win_fn(frame_opts);
  Rfft rfft(frame_opts.PaddedWindowSize());

  constexpr int32_t kNumFrames = 13;
  std::vector<float> ps[kNumFrames];
  const float *ps_ptrs[kNumFrames];
  for (int32_t f = 0; f != kNumFrames; ++f) {
    ExtractWindow(0, samples, f, frame_opts, win_fn, &ps[f]);
    rfft.Compute(ps[f].data());
    ComputePowerSpectrum(&ps[f]);
    ps_ptrs[f] = ps[f].data();
  }

  for (bool is_librosa : {false, true}) {
    for (bool htk_mode : {false, true}) {
      for (int32_t num_bins : {23, 80}) {
        MelBanksOptions mel_opts;
        mel_opts.num_bins = num_bins;
        mel_opts.is_librosa = is_librosa;
        mel_opts.htk_mode = htk_mode;
        if (is_librosa) {
          mel_opts.low_freq = 0.0f;
        }
        MelBanks mel(mel_opts, frame_opts, 1.0f);

        std::vector<float> expected[kNumFrames];
        std::vector<float> actual[kNumFrames];
        float *actual_ptrs[kNumFrames];
        for (int32_t f = 0; f != kNumFrames; ++f) {
          expected[f].resize(num_bins);
          actual[f].resize(num_bins);
          actual_ptrs[f] = actual[f].data();
          mel.Compute(ps[f].data(), expected[f].data());
        }

        // Exercise 8 + 4 + 1 dispatch in a single ComputeBatch call.
        mel.ComputeBatch(ps_ptrs, actual_ptrs, kNumFrames);
        for (int32_t f = 0; f != kNumFrames; ++f) {
          EXPECT_EQ(actual[f], expected[f])
              << "librosa=" << is_librosa << " htk=" << htk_mode
              << " bins=" << num_bins << " f=" << f;
        }
      }
    }
  }
}

TEST(MelBanksBatch, ThrowsOnNaN) {
  FrameExtractionOptions frame_opts;
  MelBanksOptions mel_opts;
  mel_opts.num_bins = 23;
  MelBanks mel(mel_opts, frame_opts, 1.0f);

  int32_t ps_size = frame_opts.PaddedWindowSize() / 2 + 1;
  std::vector<float> good(ps_size, 1.0f);
  std::vector<float> bad(ps_size, 1.0f);
  bad[5] = std::numeric_limits<float>::quiet_NaN();

  const float *ps_ptrs[4] = {good.data(), good.data(), bad.data(), good.data()};
  std::vector<float> out[4];
  float *out_ptrs[4];
  for (int32_t k = 0; k != 4; ++k) {
    out[k].resize(23);
    out_ptrs[k] = out[k].data();
  }
  EXPECT_THROW(mel.ComputeBatch(ps_ptrs, out_ptrs, 4), std::runtime_error);
}

TEST(BatchCompute, OnlineFbankChunkSizeInvariance) {
  std::vector<float> samples = MakeSamples(8000);
  for (int32_t num_bins : {23, 80}) {
    for (bool use_energy : {false, true}) {
      for (bool raw_energy : {true, false}) {
        FbankOptions opts;
        opts.mel_opts.num_bins = num_bins;
        opts.frame_opts.dither = 0.0f;
        opts.use_energy = use_energy;
        opts.raw_energy = raw_energy;

        OnlineFbank whole(opts);
        whole.AcceptWaveform(16000, samples.data(), samples.size());
        whole.InputFinished();

        OnlineFbank chunk640(opts);
        for (size_t i = 0; i < samples.size(); i += 640) {
          int32_t n = std::min<int32_t>(640, samples.size() - i);
          chunk640.AcceptWaveform(16000, samples.data() + i, n);
        }
        chunk640.InputFinished();

        OnlineFbank chunk100(opts);
        for (size_t i = 0; i < samples.size(); i += 100) {
          int32_t n = std::min<int32_t>(100, samples.size() - i);
          chunk100.AcceptWaveform(16000, samples.data() + i, n);
        }
        chunk100.InputFinished();

        ASSERT_EQ(whole.NumFramesReady(), chunk640.NumFramesReady());
        ASSERT_EQ(whole.NumFramesReady(), chunk100.NumFramesReady());
        for (int32_t f = 0; f != whole.NumFramesReady(); ++f) {
          for (int32_t d = 0; d != whole.Dim(); ++d) {
            ASSERT_EQ(whole.GetFrame(f)[d], chunk100.GetFrame(f)[d])
                << "bins=" << num_bins << " f=" << f << " d=" << d;
            ASSERT_EQ(chunk640.GetFrame(f)[d], chunk100.GetFrame(f)[d])
                << "bins=" << num_bins << " f=" << f << " d=" << d;
          }
        }
      }
    }
  }
}

TEST(BatchCompute, OnlineMfccChunkSizeInvariance) {
  std::vector<float> samples = MakeSamples(8000);
  for (bool use_energy : {true, false}) {
    for (bool htk_compat : {false, true}) {
      MfccOptions opts;
      opts.frame_opts.dither = 0.0f;
      opts.use_energy = use_energy;
      opts.htk_compat = htk_compat;

      OnlineMfcc whole(opts);
      whole.AcceptWaveform(16000, samples.data(), samples.size());
      whole.InputFinished();

      OnlineMfcc chunk100(opts);
      for (size_t i = 0; i < samples.size(); i += 100) {
        int32_t n = std::min<int32_t>(100, samples.size() - i);
        chunk100.AcceptWaveform(16000, samples.data() + i, n);
      }
      chunk100.InputFinished();

      ASSERT_EQ(whole.NumFramesReady(), chunk100.NumFramesReady());
      for (int32_t f = 0; f != whole.NumFramesReady(); ++f) {
        for (int32_t d = 0; d != whole.Dim(); ++d) {
          ASSERT_EQ(whole.GetFrame(f)[d], chunk100.GetFrame(f)[d])
              << "eng=" << use_energy << " htk=" << htk_compat << " f=" << f
              << " d=" << d;
        }
      }
    }
  }
}

TEST(BatchCompute, OnlineWhisperChunkSizeInvariance) {
  std::vector<float> samples = MakeSamples(8000);
  WhisperFeatureOptions opts;

  OnlineWhisperFbank whole(opts);
  whole.AcceptWaveform(16000, samples.data(), samples.size());
  whole.InputFinished();

  OnlineWhisperFbank chunk100(opts);
  for (size_t i = 0; i < samples.size(); i += 100) {
    int32_t n = std::min<int32_t>(100, samples.size() - i);
    chunk100.AcceptWaveform(16000, samples.data() + i, n);
  }
  chunk100.InputFinished();

  ASSERT_EQ(whole.NumFramesReady(), chunk100.NumFramesReady());
  for (int32_t f = 0; f != whole.NumFramesReady(); ++f) {
    for (int32_t d = 0; d != whole.Dim(); ++d) {
      ASSERT_EQ(whole.GetFrame(f)[d], chunk100.GetFrame(f)[d])
          << "f=" << f << " d=" << d;
    }
  }
}

}  // namespace knf
