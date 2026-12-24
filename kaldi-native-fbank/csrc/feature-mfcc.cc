/**
 * Copyright 2009-2011  Karel Vesely;  Petr Motlicek
 *                2016  Johns Hopkins University (author: Daniel Povey)
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/feature-mfcc.cc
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

//
#include "kaldi-native-fbank/csrc/feature-mfcc.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-functions.h"
#include "kaldi-native-fbank/csrc/feature-window.h"
#include "kaldi-native-fbank/csrc/kaldi-math.h"

namespace knf {

static std::vector<float> ComputeDctMatrix(int32_t num_rows, int32_t num_cols) {
  // this function is copied from
  // https://github.com/kaldi-asr/kaldi/blob/master/src/matrix/matrix-functions.cc#L592

  std::vector<float> ans(num_rows * num_cols);
  float *p = ans.data();

  float normalizer = std::sqrt(1.0 / num_cols);  // normalizer for X_0

  for (int32_t i = 0; i != num_cols; ++i) {
    p[i] = normalizer;
  }

  normalizer = std::sqrt(2.0 / num_cols);  // normalizer for other elements

  for (int32_t k = 1; k != num_rows; ++k) {
    for (int32_t n = 0; n != num_cols; ++n) {
      *(p + k * num_cols + n) =
          normalizer *
          std::cos(static_cast<double>(M_PI) / num_cols * (n + 0.5) * k);
    }
  }

  return ans;
}

std::ostream &operator<<(std::ostream &os, const MfccOptions &opts) {
  os << opts.ToString();
  return os;
}

MfccComputer::MfccComputer(const MfccOptions &opts)
    : opts_(opts),
      rfft_(opts.frame_opts.PaddedWindowSize()),
      mel_energies_(opts.mel_opts.num_bins) {
  if (opts.energy_floor > 0.0f) {
    log_energy_floor_ = logf(opts.energy_floor);
  }

  // We'll definitely need the filterbanks info for VTLN warping factor 1.0.
  // [note: this call caches it.]
  default_mel_banks_ = GetMelBanks(1.0f);

  int32_t num_bins = opts.mel_opts.num_bins;

  if (opts.num_ceps > num_bins) {
    std::ostringstream os;
    os << "num-ceps cannot be larger than num-mel-bins."
       << " It should be smaller or equal. You provided num-ceps: "
       << opts.num_ceps << "  and num-mel-bins: " << num_bins;
    throw std::invalid_argument(os.str());
  }

  dct_matrix_ = ComputeDctMatrix(opts.num_ceps, num_bins);

  if (opts.cepstral_lifter != 0.0) {
    lifter_coeffs_ = std::vector<float>(opts.num_ceps);
    // torch::empty({1, opts.num_ceps}, torch::kFloat32);
    ComputeLifterCoeffs(opts.cepstral_lifter, &lifter_coeffs_);
  }
}

MfccComputer::~MfccComputer() {
  for (auto &kv : mel_banks_) {
    delete kv.second;
  }
}

const MelBanks *MfccComputer::GetMelBanks(float vtln_warp) {
  if (vtln_warp == 1.0f && default_mel_banks_ != nullptr) {
    return default_mel_banks_;
  }
  MelBanks *this_mel_banks = nullptr;

  // std::map<float, MelBanks *>::iterator iter = mel_banks_.find(vtln_warp);
  auto iter = mel_banks_.find(vtln_warp);
  if (iter == mel_banks_.end()) {
    this_mel_banks = new MelBanks(opts_.mel_opts, opts_.frame_opts, vtln_warp);
    mel_banks_[vtln_warp] = this_mel_banks;
  } else {
    this_mel_banks = iter->second;
  }
  return this_mel_banks;
}

void MfccComputer::Compute(float signal_raw_log_energy, float vtln_warp,
                           std::vector<float> *signal_frame, float *feature) {
  const MelBanks &mel_banks = *(GetMelBanks(vtln_warp));

  if (signal_frame->size() !=
      static_cast<size_t>(opts_.frame_opts.PaddedWindowSize())) {
    throw std::runtime_error("signal_frame has an unexpected size");
  }

  // Compute energy after window function (not the raw one).
  if (opts_.use_energy && !opts_.raw_energy) {
    signal_raw_log_energy = std::log(
        std::max<float>(InnerProduct(signal_frame->data(), signal_frame->data(),
                                     signal_frame->size()),
                        std::numeric_limits<float>::epsilon()));
  }
  rfft_.ComputePowerSpectrum(signal_frame->data(), signal_frame->data());

  // Sum with mel filter banks over the power spectrum
  mel_banks.Compute(signal_frame->data(), mel_energies_.data());

  // Avoid log of zero (which should be prevented anyway by dithering).
  for (int32_t i = 0; i != opts_.mel_opts.num_bins; ++i) {
    auto t = std::max(mel_energies_[i], std::numeric_limits<float>::epsilon());
    mel_energies_[i] = std::log(t);
  }

  // feature = dct_matrix_ * mel_energies [which now have log]
  for (int32_t i = 0; i != opts_.num_ceps; ++i) {
    feature[i] = InnerProduct(dct_matrix_.data() + i * opts_.mel_opts.num_bins,
                              mel_energies_.data(), opts_.mel_opts.num_bins);
  }

  if (opts_.cepstral_lifter != 0.0) {
    for (int32_t i = 0; i != opts_.num_ceps; ++i) {
      feature[i] *= lifter_coeffs_[i];
    }
  }

  if (opts_.use_energy) {
    if (opts_.energy_floor > 0.0 && signal_raw_log_energy < log_energy_floor_) {
      signal_raw_log_energy = log_energy_floor_;
    }
    feature[0] = signal_raw_log_energy;
  }

  if (opts_.htk_compat) {
    double energy = feature[0];

    for (int32_t i = 0; i < opts_.num_ceps - 1; ++i) {
      feature[i] = feature[i + 1];
    }

    if (!opts_.use_energy) {
      energy *= M_SQRT2;  // scale on C0 (actually removing a scale
    }
    // we previously added that's part of one common definition of
    // the cosine transform.)
    feature[opts_.num_ceps - 1] = static_cast<float>(energy);
  }
}

namespace {

template <int32_t N>
void ComputeDctSoABatchN(const float *dct_matrix, int32_t num_ceps,
                         int32_t num_bins, const float *mel_soa,
                         float *const *features) {
  for (int32_t i = 0; i != num_ceps; ++i) {
    const float *row = dct_matrix + i * num_bins;
    const float *m = mel_soa;
    float sum[N] = {};
    for (int32_t j = 0; j != num_bins; ++j, m += N) {
      float w = row[j];
      for (int32_t k = 0; k != N; ++k) {
        sum[k] += w * m[k];
      }
    }
    for (int32_t k = 0; k != N; ++k) {
      features[k][i] = sum[k];
    }
  }
}

}  // namespace

void MfccComputer::ComputeBatch(const float *signal_raw_log_energy,
                                float vtln_warp,
                                std::vector<float> *signal_frames,
                                float *const *features, int32_t num_frames) {
  if (num_frames <= 1) {
    if (num_frames == 1) {
      Compute(signal_raw_log_energy[0], vtln_warp, &signal_frames[0],
              features[0]);
    }
    return;
  }

  const MelBanks &mel_banks = *(GetMelBanks(vtln_warp));
  size_t expected_size =
      static_cast<size_t>(opts_.frame_opts.PaddedWindowSize());
  int32_t num_bins = opts_.mel_opts.num_bins;
  int32_t num_ceps = opts_.num_ceps;

  constexpr int32_t kMaxChunk = 8;
  constexpr int32_t kStackBins = 128;
  alignas(16) float mel_stack[kMaxChunk * kStackBins];
  alignas(16) float mel_soa_stack[kMaxChunk * kStackBins];
  std::vector<float> mel_heap;
  std::vector<float> mel_soa_heap;
  float *mel_buf = mel_stack;
  float *mel_soa = mel_soa_stack;
  if (num_bins > kStackBins) {
    mel_heap.resize(static_cast<size_t>(kMaxChunk) * num_bins);
    mel_soa_heap.resize(static_cast<size_t>(kMaxChunk) * num_bins);
    mel_buf = mel_heap.data();
    mel_soa = mel_soa_heap.data();
  }

  for (int32_t base = 0; base < num_frames; base += kMaxChunk) {
    int32_t n = std::min(kMaxChunk, num_frames - base);
    float raw_energy[kMaxChunk];
    const float *ps_ptrs[kMaxChunk];
    float *mel_ptrs[kMaxChunk];

    for (int32_t k = 0; k != n; ++k) {
      std::vector<float> *frame = &signal_frames[base + k];
      if (frame->size() != expected_size) {
        throw std::runtime_error("signal_frame has an unexpected size");
      }

      float log_e = signal_raw_log_energy[base + k];
      if (opts_.use_energy && !opts_.raw_energy) {
        log_e = std::log(
            std::max<float>(InnerProduct(frame->data(), frame->data(),
                                         static_cast<int32_t>(frame->size())),
                            std::numeric_limits<float>::epsilon()));
      }
      raw_energy[k] = log_e;

      rfft_.ComputePowerSpectrum(frame->data(), frame->data());

      ps_ptrs[k] = frame->data();
      mel_ptrs[k] = mel_buf + k * num_bins;
    }

    mel_banks.ComputeBatch(ps_ptrs, mel_ptrs, n);

    if (n == 8 || n == 4) {
      for (int32_t k = 0; k != n; ++k) {
        const float *m = mel_ptrs[k];
        for (int32_t i = 0; i != num_bins; ++i) {
          float t = std::max(m[i], std::numeric_limits<float>::epsilon());
          mel_soa[i * n + k] = std::log(t);
        }
      }
      if (n == 8) {
        ComputeDctSoABatchN<8>(dct_matrix_.data(), num_ceps, num_bins, mel_soa,
                               features + base);
      } else {
        ComputeDctSoABatchN<4>(dct_matrix_.data(), num_ceps, num_bins, mel_soa,
                               features + base);
      }
    } else {
      for (int32_t k = 0; k != n; ++k) {
        float *m = mel_ptrs[k];
        for (int32_t i = 0; i != num_bins; ++i) {
          float t = std::max(m[i], std::numeric_limits<float>::epsilon());
          m[i] = std::log(t);
        }
        for (int32_t i = 0; i != num_ceps; ++i) {
          features[base + k][i] =
              InnerProduct(dct_matrix_.data() + i * num_bins, m, num_bins);
        }
      }
    }

    for (int32_t k = 0; k != n; ++k) {
      float *feature = features[base + k];
      if (opts_.cepstral_lifter != 0.0) {
        for (int32_t i = 0; i != num_ceps; ++i) {
          feature[i] *= lifter_coeffs_[i];
        }
      }

      if (opts_.use_energy) {
        float log_e = raw_energy[k];
        if (opts_.energy_floor > 0.0 && log_e < log_energy_floor_) {
          log_e = log_energy_floor_;
        }
        feature[0] = log_e;
      }

      if (opts_.htk_compat) {
        double energy = feature[0];
        for (int32_t i = 0; i < num_ceps - 1; ++i) {
          feature[i] = feature[i + 1];
        }
        if (!opts_.use_energy) {
          energy *= M_SQRT2;
        }
        feature[num_ceps - 1] = static_cast<float>(energy);
      }
    }
  }
}

}  // namespace knf
