/**
 * Copyright 2009-2012  Karel Vesely
 *                2016  Johns Hopkins University (author: Daniel Povey)
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/feature-fbank.cc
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
#include "kaldi-native-fbank/csrc/feature-fbank.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-functions.h"
#include "kaldi-native-fbank/csrc/kaldi-math.h"

namespace knf {

std::ostream &operator<<(std::ostream &os, const FbankOptions &opts) {
  os << opts.ToString();
  return os;
}

FbankComputer::FbankComputer(const FbankOptions &opts)
    : opts_(opts), rfft_(opts.frame_opts.PaddedWindowSize()) {
  if (opts.energy_floor > 0.0f) {
    log_energy_floor_ = logf(opts.energy_floor);
  }

  // We'll definitely need the filterbanks info for VTLN warping factor 1.0.
  // [note: this call caches it.]
  default_mel_banks_ = GetMelBanks(1.0f);
}

FbankComputer::~FbankComputer() {
  for (auto &kv : mel_banks_) {
    delete kv.second;
  }
}

const MelBanks *FbankComputer::GetMelBanks(float vtln_warp) {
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

void FbankComputer::Compute(float signal_raw_log_energy, float vtln_warp,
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

  // Use magnitude instead of power if requested.
  if (!opts_.use_power) {
    Sqrt(signal_frame->data(), signal_frame->size() / 2 + 1);
  }

  int32_t mel_offset = ((opts_.use_energy && !opts_.htk_compat) ? 1 : 0);

  // Its length is opts_.mel_opts.num_bins
  float *mel_energies = feature + mel_offset;

  // Sum with mel filter banks over the power spectrum
  mel_banks.Compute(signal_frame->data(), mel_energies);

  if (opts_.use_log_fbank) {
    // Guard against log(0). Kaldi clamps to a hard floor; NeMo uses an
    // additive guard with eps = FLT_EPSILON / 2 (2^-24).
    for (int32_t i = 0; i != opts_.mel_opts.num_bins; ++i) {
      if (opts_.use_log_floor) {
        mel_energies[i] = std::log(std::max(mel_energies[i], opts_.eps));
      } else {
        mel_energies[i] = std::log(mel_energies[i] + opts_.eps);
      }
    }
  }

  // Copy energy as first value (or the last, if htk_compat == true).
  if (opts_.use_energy) {
    if (opts_.energy_floor > 0.0 && signal_raw_log_energy < log_energy_floor_) {
      signal_raw_log_energy = log_energy_floor_;
    }
    int32_t energy_index = opts_.htk_compat ? opts_.mel_opts.num_bins : 0;
    feature[energy_index] = signal_raw_log_energy;
  }
}

void FbankComputer::ComputeBatch(const float *signal_raw_log_energy,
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
  int32_t mel_offset = ((opts_.use_energy && !opts_.htk_compat) ? 1 : 0);
  int32_t num_bins = opts_.mel_opts.num_bins;
  int32_t energy_index = opts_.htk_compat ? num_bins : 0;

  constexpr int32_t kMaxChunk = 8;
  for (int32_t base = 0; base < num_frames; base += kMaxChunk) {
    int32_t n = std::min(kMaxChunk, num_frames - base);
    float raw_energy[kMaxChunk];
    const float *ps_ptrs[kMaxChunk];
    float *mel_out_ptrs[kMaxChunk];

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
      if (!opts_.use_power) {
        Sqrt(frame->data(), static_cast<int32_t>(frame->size()) / 2 + 1);
      }

      ps_ptrs[k] = frame->data();
      mel_out_ptrs[k] = features[base + k] + mel_offset;
    }

    mel_banks.ComputeBatch(ps_ptrs, mel_out_ptrs, n);

    for (int32_t k = 0; k != n; ++k) {
      float *mel_energies = mel_out_ptrs[k];
      if (opts_.use_log_fbank) {
        if (opts_.use_log_floor) {
          for (int32_t i = 0; i != num_bins; ++i) {
            mel_energies[i] = std::log(std::max(mel_energies[i], opts_.eps));
          }
        } else {
          for (int32_t i = 0; i != num_bins; ++i) {
            mel_energies[i] = std::log(mel_energies[i] + opts_.eps);
          }
        }
      }

      if (opts_.use_energy) {
        float log_e = raw_energy[k];
        if (opts_.energy_floor > 0.0 && log_e < log_energy_floor_) {
          log_e = log_energy_floor_;
        }
        features[base + k][energy_index] = log_e;
      }
    }
  }
}

}  // namespace knf
