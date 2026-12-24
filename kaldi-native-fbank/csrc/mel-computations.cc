/**
 * Copyright 2009-2011  Phonexia s.r.o.;  Karel Vesely;  Microsoft Corporation
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/mel-computations.cc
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

#include "kaldi-native-fbank/csrc/mel-computations.h"

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-window.h"
#include "kaldi-native-fbank/csrc/kaldi-math.h"
#include "kaldi-native-fbank/csrc/macros.h"

namespace knf {

std::ostream &operator<<(std::ostream &os, const MelBanksOptions &opts) {
  os << opts.ToString();
  return os;
}

float MelBanks::VtlnWarpFreq(
    float vtln_low_cutoff,  // upper+lower frequency cutoffs for VTLN.
    float vtln_high_cutoff,
    float low_freq,  // upper+lower frequency cutoffs in mel computation
    float high_freq, float vtln_warp_factor, float freq) {
  /// This computes a VTLN warping function that is not the same as HTK's one,
  /// but has similar inputs (this function has the advantage of never producing
  /// empty bins).

  /// This function computes a warp function F(freq), defined between low_freq
  /// and high_freq inclusive, with the following properties:
  ///  F(low_freq) == low_freq
  ///  F(high_freq) == high_freq
  /// The function is continuous and piecewise linear with two inflection
  ///   points.
  /// The lower inflection point (measured in terms of the unwarped
  ///  frequency) is at frequency l, determined as described below.
  /// The higher inflection point is at a frequency h, determined as
  ///   described below.
  /// If l <= f <= h, then F(f) = f/vtln_warp_factor.
  /// If the higher inflection point (measured in terms of the unwarped
  ///   frequency) is at h, then max(h, F(h)) == vtln_high_cutoff.
  ///   Since (by the last point) F(h) == h/vtln_warp_factor, then
  ///   max(h, h/vtln_warp_factor) == vtln_high_cutoff, so
  ///   h = vtln_high_cutoff / max(1, 1/vtln_warp_factor).
  ///     = vtln_high_cutoff * min(1, vtln_warp_factor).
  /// If the lower inflection point (measured in terms of the unwarped
  ///   frequency) is at l, then min(l, F(l)) == vtln_low_cutoff
  ///   This implies that l = vtln_low_cutoff / min(1, 1/vtln_warp_factor)
  ///                       = vtln_low_cutoff * max(1, vtln_warp_factor)

  if (freq < low_freq || freq > high_freq)
    return freq;  // in case this gets called
  // for out-of-range frequencies, just return the freq.

  if (vtln_low_cutoff <= low_freq) {
    throw std::invalid_argument("vtln_low_cutoff must be > low_freq");
  }
  if (vtln_high_cutoff >= high_freq) {
    throw std::invalid_argument("vtln_high_cutoff must be < high_freq");
  }

  float one = 1.0f;
  float l = vtln_low_cutoff * std::max(one, vtln_warp_factor);
  float h = vtln_high_cutoff * std::min(one, vtln_warp_factor);
  float scale = 1.0f / vtln_warp_factor;
  float Fl = scale * l;  // F(l);
  float Fh = scale * h;  // F(h);
  if (!(l > low_freq && h < high_freq)) {
    throw std::invalid_argument("bad VTLN warp range for the mel bins");
  }
  // slope of left part of the 3-piece linear function
  float scale_left = (Fl - low_freq) / (l - low_freq);
  // [slope of center part is just "scale"]

  // slope of right part of the 3-piece linear function
  float scale_right = (high_freq - Fh) / (high_freq - h);

  if (freq < l) {
    return low_freq + scale_left * (freq - low_freq);
  } else if (freq < h) {
    return scale * freq;
  } else {  // freq >= h
    return high_freq + scale_right * (freq - high_freq);
  }
}

float MelBanks::VtlnWarpMelFreq(
    float vtln_low_cutoff,  // upper+lower frequency cutoffs for VTLN.
    float vtln_high_cutoff,
    float low_freq,  // upper+lower frequency cutoffs in mel computation
    float high_freq, float vtln_warp_factor, float mel_freq) {
  return MelScale(VtlnWarpFreq(vtln_low_cutoff, vtln_high_cutoff, low_freq,
                               high_freq, vtln_warp_factor,
                               InverseMelScale(mel_freq)));
}

MelBanks::MelBanks(const MelBanksOptions &opts,
                   const FrameExtractionOptions &frame_opts,
                   float vtln_warp_factor)
    : num_fft_bins_(frame_opts.PaddedWindowSize()) {
  if (opts.is_librosa) {
    InitLibrosaMelBanks(opts, frame_opts, vtln_warp_factor);
  } else {
    InitKaldiMelBanks(opts, frame_opts, vtln_warp_factor);
  }
}

void MelBanks::InitKaldiMelBanks(const MelBanksOptions &opts,
                                 const FrameExtractionOptions &frame_opts,
                                 float vtln_warp_factor) {
  htk_mode_ = opts.htk_mode;
  int32_t num_bins = opts.num_bins;
  if (num_bins < 3) {
    throw std::invalid_argument("Must have at least 3 mel bins");
  }

  float sample_freq = frame_opts.samp_freq;
  int32_t window_length_padded = frame_opts.PaddedWindowSize();
  if (window_length_padded % 2 != 0) {
    throw std::invalid_argument("PaddedWindowSize() must be even");
  }

  int32_t num_fft_bins = window_length_padded / 2;
  float nyquist = 0.5f * sample_freq;

  float low_freq = opts.low_freq;
  float high_freq = 0.0f;
  if (opts.high_freq > 0.0f) {
    high_freq = opts.high_freq;
  } else {
    high_freq = nyquist + opts.high_freq;
  }

  if (low_freq < 0.0f || low_freq >= nyquist || high_freq <= 0.0f ||
      high_freq > nyquist || high_freq <= low_freq) {
    std::ostringstream os;
    os << "Bad values in options: low-freq " << low_freq << " and high-freq "
       << high_freq << " vs. nyquist " << nyquist;
    throw std::invalid_argument(os.str());
  }

  float fft_bin_width = sample_freq / window_length_padded;
  // fft-bin width [think of it as Nyquist-freq / half-window-length]

  float mel_low_freq = MelScale(low_freq);
  float mel_high_freq = MelScale(high_freq);

  debug_ = opts.debug_mel;

  // divide by num_bins+1 in next line because of end-effects where the bins
  // spread out to the sides.
  float mel_freq_delta = (mel_high_freq - mel_low_freq) / (num_bins + 1);

  float vtln_low = opts.vtln_low;
  float vtln_high = opts.vtln_high;
  if (vtln_high < 0.0f) {
    vtln_high += nyquist;
  }

  if (vtln_warp_factor != 1.0f &&
      (vtln_low < 0.0f || vtln_low <= low_freq || vtln_low >= high_freq ||
       vtln_high <= 0.0f || vtln_high >= high_freq || vtln_high <= vtln_low)) {
    std::ostringstream os;
    os << "Bad values in options: vtln-low " << vtln_low << " and vtln-high "
       << vtln_high << ", versus low-freq " << low_freq << " and high-freq "
       << high_freq;
    throw std::invalid_argument(os.str());
  }

  bins_.resize(num_bins);

  for (int32_t bin = 0; bin < num_bins; ++bin) {
    float left_mel = mel_low_freq + bin * mel_freq_delta,
          center_mel = mel_low_freq + (bin + 1) * mel_freq_delta,
          right_mel = mel_low_freq + (bin + 2) * mel_freq_delta;

    if (vtln_warp_factor != 1.0f) {
      left_mel = VtlnWarpMelFreq(vtln_low, vtln_high, low_freq, high_freq,
                                 vtln_warp_factor, left_mel);
      center_mel = VtlnWarpMelFreq(vtln_low, vtln_high, low_freq, high_freq,
                                   vtln_warp_factor, center_mel);
      right_mel = VtlnWarpMelFreq(vtln_low, vtln_high, low_freq, high_freq,
                                  vtln_warp_factor, right_mel);
    }

    // this_bin will be a vector of coefficients that is only
    // nonzero where this mel bin is active.
    std::vector<float> this_bin(num_fft_bins);

    int32_t first_index = -1;
    int32_t last_index = -1;
    for (int32_t i = 0; i < num_fft_bins; ++i) {
      float freq = (fft_bin_width * i);  // Center frequency of this fft
                                         // bin.
      float mel = MelScale(freq);
      if (mel > left_mel && mel < right_mel) {
        float weight = 0.0f;
        if (mel <= center_mel) {
          weight = (mel - left_mel) / (center_mel - left_mel);
        } else {
          weight = (right_mel - mel) / (right_mel - center_mel);
        }
        this_bin[i] = weight;
        if (first_index == -1) {
          first_index = i;
        }
        last_index = i;
      }
    }
    if (first_index == -1 || last_index < first_index) {
      // A mel bin may contain no FFT bin when its triangle is narrower than
      // the FFT bin spacing; this happens at low frequencies when num_bins
      // is large. Kaldi aborts in that case. Librosa and torchaudio silently
      // use an all-zero filter for such a bin, so we do the same to stay
      // compatible with models trained with them; only warn here.
      //
      // Bin 0 is not logged: when low_freq sits exactly on an FFT bin
      // boundary, its triangle legitimately has no interior FFT bin and
      // models trained with librosa/torchaudio already see a zero filter
      // there.
      if (bin != 0) {
        KNF_LOGE(
            "Mel bin %d (of %d) contains no FFT bin (low_freq=%f, "
            "high_freq=%f, num_bins=%d). Using an all-zero filter for it. "
            "Please check your feature configuration.",
            bin, num_bins, low_freq, high_freq, num_bins);
      }

      bins_[bin] = {0, static_cast<int32_t>(weights_.size()), 0};
      continue;
    }

    int32_t size = last_index + 1 - first_index;
    int32_t weight_start = static_cast<int32_t>(weights_.size());
    bins_[bin] = {first_index, weight_start, size};
    weights_.insert(weights_.end(), this_bin.begin() + first_index,
                    this_bin.begin() + first_index + size);

    // Replicate a bug in HTK, for testing purposes.
    if (opts.htk_mode && bin == 0 && mel_low_freq != 0.0f) {
      weights_[weight_start] = 0.0f;
    }
  }  // for (int32_t bin = 0; bin < num_bins; ++bin) {

  if (debug_) {
    std::ostringstream os;
    for (size_t i = 0; i < bins_.size(); i++) {
      os << "bin " << i << ", offset = " << bins_[i].offset << ", vec = ";
      const float *w = weights_.data() + bins_[i].weight_start;
      for (int32_t k = 0; k != bins_[i].size; ++k) os << w[k] << ", ";
      os << "\n";
    }
    KNF_LOGE("%s", os.str().c_str());
  }
}

void MelBanks::InitLibrosaMelBanks(const MelBanksOptions &opts,
                                   const FrameExtractionOptions &frame_opts,
                                   float vtln_warp_factor) {
  htk_mode_ = opts.htk_mode;
  int32_t num_bins = opts.num_bins;
  if (num_bins < 3) {
    throw std::invalid_argument("Must have at least 3 mel bins");
  }

  float sample_freq = frame_opts.samp_freq;
  int32_t window_length_padded = frame_opts.PaddedWindowSize();
  if (window_length_padded % 2 != 0) {
    throw std::invalid_argument("PaddedWindowSize() must be even");
  }

  int32_t num_fft_bins = window_length_padded / 2;
  float nyquist = 0.5f * sample_freq;

  float low_freq = opts.low_freq;
  float high_freq = 0.0f;
  if (opts.high_freq > 0.0f) {
    high_freq = opts.high_freq;
  } else {
    high_freq = nyquist + opts.high_freq;
  }

  if (low_freq < 0.0f || low_freq >= nyquist || high_freq <= 0.0f ||
      high_freq > nyquist || high_freq <= low_freq) {
    std::ostringstream os;
    os << "Bad values in options: low-freq " << low_freq << " and high-freq "
       << high_freq << " vs. nyquist " << nyquist;
    throw std::invalid_argument(os.str());
  }

  float fft_bin_width = sample_freq / window_length_padded;

  float mel_low_freq = 0.0f;
  float mel_high_freq = 0.0f;

  if (opts.use_slaney_mel_scale) {
    mel_low_freq = MelScaleSlaney(low_freq);
    mel_high_freq = MelScaleSlaney(high_freq);
  } else {
    mel_low_freq = MelScale(low_freq);
    mel_high_freq = MelScale(high_freq);
  }

  debug_ = opts.debug_mel;

  // divide by num_bins+1 in next line because of end-effects where the bins
  // spread out to the sides.
  float mel_freq_delta = (mel_high_freq - mel_low_freq) / (num_bins + 1);

  bool slaney_norm = false;
  if (!opts.norm.empty()) {
    if (opts.norm != "slaney") {
      throw std::invalid_argument("Unsupported norm: " + opts.norm);
    }
    slaney_norm = true;
  }

  bins_.resize(num_bins);
  for (int32_t bin = 0; bin < num_bins; ++bin) {
    float left_mel = mel_low_freq + bin * mel_freq_delta;
    float center_mel = mel_low_freq + (bin + 1) * mel_freq_delta;
    float right_mel = mel_low_freq + (bin + 2) * mel_freq_delta;

    float left_hz = 0.0f;
    float center_hz = 0.0f;
    float right_hz = 0.0f;

    if (opts.use_slaney_mel_scale) {
      left_hz = InverseMelScaleSlaney(left_mel);
      center_hz = InverseMelScaleSlaney(center_mel);
      right_hz = InverseMelScaleSlaney(right_mel);
    } else {
      left_hz = InverseMelScale(left_mel);
      center_hz = InverseMelScale(center_mel);
      right_hz = InverseMelScale(right_mel);
    }

    if (opts.floor_to_int_bin) {
      left_hz *= (window_length_padded + 1.0) / sample_freq;
      center_hz *= (window_length_padded + 1.0) / sample_freq;
      right_hz *= (window_length_padded + 1.0) / sample_freq;

      left_hz = static_cast<int32_t>(left_hz);
      center_hz = static_cast<int32_t>(center_hz);
      right_hz = static_cast<int32_t>(right_hz);
    }

    // this_bin will be a vector of coefficients that is only
    // nonzero where this mel bin is active.
    //
    // It is not an error to use num_fft_bins + 1 here. It is different
    // from Kaldi.
    std::vector<float> this_bin(num_fft_bins + 1);

    int32_t first_index = -1;
    int32_t last_index = -1;
    for (int32_t i = 0; i < num_fft_bins + 1; ++i) {
      float hz = 0.0f;  // Center frequency of this fft bin.

      if (opts.floor_to_int_bin) {
        hz = i;
      } else {
        hz = fft_bin_width * i;
      }

      if (hz > left_hz && hz < right_hz) {
        float weight = 0.0f;
        if (hz <= center_hz) {
          weight = (hz - left_hz) / (center_hz - left_hz);
        } else {
          weight = (right_hz - hz) / (right_hz - center_hz);
        }

        if (slaney_norm) {
          weight *= 2 / (right_hz - left_hz);
        }

        this_bin[i] = weight;
        if (first_index == -1) {
          first_index = i;
        }

        last_index = i;
      }
    }  // for (int32_t i = 0; i < num_fft_bins + 1; ++i)

    if (first_index == -1 || last_index < first_index) {
      // A mel bin may contain no FFT bin when its triangle is narrower than
      // the FFT bin spacing; this happens at low frequencies when num_bins
      // is large. Kaldi aborts in that case. Librosa and torchaudio silently
      // use an all-zero filter for such a bin, so we do the same to stay
      // compatible with models trained with them; only warn here.
      //
      // Bin 0 is not logged: when low_freq sits exactly on an FFT bin
      // boundary, its triangle legitimately has no interior FFT bin and
      // models trained with librosa/torchaudio already see a zero filter
      // there.
      if (bin != 0) {
        KNF_LOGE(
            "Mel bin %d (of %d) contains no FFT bin (low_freq=%f, "
            "high_freq=%f, num_bins=%d). Using an all-zero filter for it. "
            "Please check your feature configuration.",
            bin, num_bins, low_freq, high_freq, num_bins);
      }

      bins_[bin] = {0, static_cast<int32_t>(weights_.size()), 0};
      continue;
    }

    int32_t size = last_index + 1 - first_index;
    bins_[bin] = {first_index, static_cast<int32_t>(weights_.size()), size};
    weights_.insert(weights_.end(), this_bin.begin() + first_index,
                    this_bin.begin() + first_index + size);
  }  // for (int32_t bin = 0; bin < num_bins; ++bin)

  if (debug_) {
    std::ostringstream os;
    for (size_t i = 0; i < bins_.size(); i++) {
      os << "bin " << i << ", offset = " << bins_[i].offset << ", vec = ";
      const float *w = weights_.data() + bins_[i].weight_start;
      for (int32_t k = 0; k != bins_[i].size; ++k) os << w[k] << ", ";
      os << "\n";
    }
    KNF_LOGE("%s", os.str().c_str());
  }
}

MelBanks::MelBanks(const float *weights, int32_t num_rows, int32_t num_cols)
    : num_fft_bins_((num_cols - 1) * 2) {
  bins_.resize(num_rows);
  for (int32_t bin = 0; bin < num_rows; ++bin) {
    const float *this_bin = weights + bin * num_cols;

    int32_t first_index = -1;
    int32_t last_index = -1;

    for (int32_t i = 0; i < num_cols; ++i) {
      if (this_bin[i] == 0) {
        continue;
      }
      if (first_index == -1) first_index = i;
      last_index = i;
    }

    if (first_index == -1 || last_index < first_index) {
      throw std::invalid_argument("You have an incorrect weight matrix.");
    }

    int32_t size = last_index + 1 - first_index;
    bins_[bin] = {first_index, static_cast<int32_t>(weights_.size()), size};
    weights_.insert(weights_.end(), this_bin + first_index,
                    this_bin + first_index + size);
  }
}

namespace {

// Transpose N power spectra of length `num_ps_bins` into SoA layout
// `ps_soa[bin * N + frame]` so each mel bin dot product reads contiguous
// N-wide vectors without cross-pointer gathers.
template <int32_t N>
void TransposePowerSpectra(const float *const *power_spectra,
                           int32_t num_ps_bins, float *ps_soa) {
  for (int32_t b = 0; b != num_ps_bins; ++b) {
    float *dst = ps_soa + b * N;
    for (int32_t f = 0; f != N; ++f) {
      dst[f] = power_spectra[f][b];
    }
  }
}

template <int32_t N>
void ComputeMelSoABatchN(const float *w, int32_t size, const float *ps_soa_off,
                         float *energies) {
  float e[N] = {};
  const float *p = ps_soa_off;
  for (int32_t k = 0; k != size; ++k, p += N) {
    float wk = w[k];
    for (int32_t f = 0; f != N; ++f) {
      e[f] += wk * p[f];
    }
  }
  for (int32_t f = 0; f != N; ++f) {
    energies[f] = e[f];
  }
}

}  // namespace

// "power_spectrum" contains fft energies.
void MelBanks::Compute(const float *power_spectrum,
                       float *mel_energies_out) const {
  int32_t num_bins = static_cast<int32_t>(bins_.size());
  const float *wbase = weights_.data();

  for (int32_t i = 0; i < num_bins; i++) {
    int32_t offset = bins_[i].offset;
    int32_t size = bins_[i].size;
    const float *v = wbase + bins_[i].weight_start;
    float energy = 0;
    for (int32_t k = 0; k != size; ++k) {
      energy += v[k] * power_spectrum[k + offset];
    }

    // HTK-like flooring- for testing purposes (we prefer dither)
    if (htk_mode_ && energy < 1.0) {
      energy = 1.0;
    }

    mel_energies_out[i] = energy;

    // The following assert was added due to a problem with OpenBlas that
    // we had at one point (it was a bug in that library).  Just to detect
    // it early.
    if (energy != energy) {  // check that energy is not nan
      throw std::runtime_error("mel energy is nan");
    }
  }

  if (debug_) {
    std::ostringstream dbg;
    dbg << "MEL BANKS:\n";
    for (int32_t i = 0; i < num_bins; i++) dbg << " " << mel_energies_out[i];
    dbg << "\n";
    KNF_LOGE("%s", dbg.str().c_str());
  }
}

void MelBanks::ComputeBatch(const float *const *fft_energies,
                            float *const *mel_energies_out,
                            int32_t num_frames) const {
  int32_t num_bins = static_cast<int32_t>(bins_.size());
  const float *wbase = weights_.data();
  int32_t num_ps_bins = num_fft_bins_ / 2 + 1;

  // Stack buffer covers up to 1024-point FFTs (513 complex bins * 8 frames =
  // 16 KB); larger FFTs fall back to a heap scratch vector.
  constexpr int32_t kStackBins = 513;
  alignas(16) float stack_soa[kStackBins * 8];
  std::vector<float> heap_soa;

  auto run_chunk = [&](auto tag, int32_t frame) {
    constexpr int32_t N = decltype(tag)::value;
    float *ps_soa = stack_soa;
    if (num_ps_bins > kStackBins) {
      heap_soa.resize(static_cast<size_t>(num_ps_bins) * N);
      ps_soa = heap_soa.data();
    }
    const float *const *ps = fft_energies + frame;
    float *const *out = mel_energies_out + frame;
    TransposePowerSpectra<N>(ps, num_ps_bins, ps_soa);

    for (int32_t i = 0; i < num_bins; ++i) {
      float energies[N];
      ComputeMelSoABatchN<N>(wbase + bins_[i].weight_start, bins_[i].size,
                             ps_soa + bins_[i].offset * N, energies);
      for (int32_t f = 0; f != N; ++f) {
        float energy = energies[f];
        if (htk_mode_ && energy < 1.0f) {
          energy = 1.0f;
        }
        out[f][i] = energy;
        if (energy != energy) {
          throw std::runtime_error("mel energy is nan");
        }
      }
    }
    if (debug_) {
      for (int32_t f = 0; f != N; ++f) {
        std::ostringstream dbg;
        dbg << "MEL BANKS:\n";
        for (int32_t i = 0; i < num_bins; i++) dbg << " " << out[f][i];
        dbg << "\n";
        KNF_LOGE("%s", dbg.str().c_str());
      }
    }
  };

  int32_t frame = 0;
  while (frame < num_frames) {
    int32_t rem = num_frames - frame;
    if (rem >= 8) {
      run_chunk(std::integral_constant<int32_t, 8>{}, frame);
      frame += 8;
    } else if (rem >= 4) {
      run_chunk(std::integral_constant<int32_t, 4>{}, frame);
      frame += 4;
    } else {
      Compute(fft_energies[frame], mel_energies_out[frame]);
      ++frame;
    }
  }
}

std::vector<float> MelBanks::GetMatrix() const {
  int32_t num_rows = NumBins();
  int32_t num_cols = num_fft_bins_ / 2 + 1;

  std::vector<float> ans(num_rows * num_cols);
  const float *wbase = weights_.data();

  for (int32_t i = 0; i < num_rows; ++i) {
    float *p = ans.data() + i * num_cols;

    int32_t offset = bins_[i].offset;
    const float *w = wbase + bins_[i].weight_start;
    std::copy(w, w + bins_[i].size, p + offset);
  }

  return ans;
}

void ComputeLifterCoeffs(float Q, std::vector<float> *coeffs) {
  // Compute liftering coefficients (scaling on cepstral coeffs)
  // coeffs are numbered slightly differently from HTK: the zeroth
  // index is C0, which is not affected.
  for (int32_t i = 0; i != static_cast<int32_t>(coeffs->size()); ++i) {
    (*coeffs)[i] = 1.0 + 0.5 * Q * sin(M_PI * i / Q);
  }
}

}  // namespace knf
