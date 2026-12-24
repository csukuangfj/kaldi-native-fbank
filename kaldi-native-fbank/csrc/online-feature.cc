/**
 * Copyright    2013  Johns Hopkins University (author: Daniel Povey)
 *              2014  Yanqing Sun, Junjie Wang,
 *                    Daniel Povey, Korbinian Riedhammer
 * Copyright (c)  2022  Xiaomi Corporation (authors: Fangjun Kuang)
 *
 * This file is copied/modified from kaldi/src/feat/online-feature.cc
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

#include "kaldi-native-fbank/csrc/online-feature.h"

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "kaldi-native-fbank/csrc/feature-window.h"

namespace knf {

RecyclingVector::RecyclingVector(int32_t items_to_hold)
    : items_to_hold_(items_to_hold == 0 ? -1 : items_to_hold) {}

const float *RecyclingVector::At(int32_t index) const {
  if (index < first_available_index_) {
    std::ostringstream os;
    os << "Attempted to retrieve feature vector that was already removed by "
       << "the RecyclingVector (index = " << index
       << "; first_available_index = " << first_available_index_
       << "; size = " << Size() << ")";
    throw std::runtime_error(os.str());
  }
  // 'at' does size checking.
  return items_.at(index - first_available_index_).data();
}

void RecyclingVector::PushBack(std::vector<float> item) {
  // Note: -1 is a larger number when treated as unsigned
  if (items_.size() == static_cast<size_t>(items_to_hold_)) {
    items_.pop_front();
    ++first_available_index_;
  }
  items_.push_back(std::move(item));
}

int32_t RecyclingVector::Size() const {
  return first_available_index_ + static_cast<int32_t>(items_.size());
}

// discard the first n frames
void RecyclingVector::Pop(int32_t n) {
  for (int32_t i = 0; i < n && !items_.empty(); ++i) {
    items_.pop_front();
    ++first_available_index_;
  }
}

template <class C>
OnlineGenericBaseFeature<C>::OnlineGenericBaseFeature(
    const typename C::Options &opts)
    : computer_(opts), window_function_(computer_.GetFrameOptions()) {}

template <class C>
void OnlineGenericBaseFeature<C>::AcceptWaveform(float sampling_rate,
                                                 const float *waveform,
                                                 int32_t n) {
  if (n == 0) {
    return;  // Nothing to do.
  }

  if (input_finished_) {
    throw std::runtime_error(
        "AcceptWaveform called after InputFinished() was called.");
  }

  if (sampling_rate != computer_.GetFrameOptions().samp_freq) {
    throw std::invalid_argument("sampling_rate does not match the options");
  }

  waveform_remainder_.insert(waveform_remainder_.end(), waveform, waveform + n);

  ComputeFeatures();
}

template <class C>
void OnlineGenericBaseFeature<C>::InputFinished() {
  input_finished_ = true;
  ComputeFeatures();
}

namespace {

template <typename T, typename = void>
struct HasComputeBatch : std::false_type {};

template <typename T>
struct HasComputeBatch<T, std::void_t<decltype(std::declval<T &>().ComputeBatch(
                              std::declval<const float *>(), 1.0f,
                              std::declval<std::vector<float> *>(),
                              std::declval<float *const *>(), 0))>>
    : std::true_type {};

}  // namespace

template <class C>
void OnlineGenericBaseFeature<C>::ComputeFeatures() {
  const FrameExtractionOptions &frame_opts = computer_.GetFrameOptions();

  int64_t num_samples_total = waveform_offset_ + waveform_remainder_.size();

  int32_t num_frames_old = features_.Size();

  int32_t num_frames_new =
      NumFrames(num_samples_total, frame_opts, input_finished_);

  if (num_frames_new < num_frames_old) {
    throw std::runtime_error("the number of frames decreased");
  }

  // note: this online feature-extraction code does not support VTLN.
  float vtln_warp = 1.0;
  bool need_raw_log_energy = computer_.NeedRawLogEnergy();

  if constexpr (HasComputeBatch<C>::value) {
    if (num_frames_new - num_frames_old >= 4) {
      constexpr int32_t kMaxBatch = 8;
      std::vector<float> windows[kMaxBatch];
      float raw_log_energy[kMaxBatch] = {};
      int32_t dim = computer_.Dim();

      for (int32_t frame = num_frames_old; frame < num_frames_new;) {
        int32_t rem = num_frames_new - frame;
        int32_t n = rem >= 8 ? 8 : (rem >= 4 ? 4 : 1);

        if (n == 1) {
          std::fill(windows[0].begin(), windows[0].end(), 0);
          raw_log_energy[0] = 0.0f;
          ExtractWindow(waveform_offset_, waveform_remainder_, frame,
                        frame_opts, window_function_, &windows[0],
                        need_raw_log_energy ? &raw_log_energy[0] : nullptr);
          std::vector<float> this_feature(dim);
          computer_.Compute(raw_log_energy[0], vtln_warp, &windows[0],
                            this_feature.data());
          features_.PushBack(std::move(this_feature));
        } else {
          std::vector<float> batch_features[kMaxBatch];
          float *feature_ptrs[kMaxBatch];
          for (int32_t k = 0; k != n; ++k) {
            std::fill(windows[k].begin(), windows[k].end(), 0);
            raw_log_energy[k] = 0.0f;
            ExtractWindow(waveform_offset_, waveform_remainder_, frame + k,
                          frame_opts, window_function_, &windows[k],
                          need_raw_log_energy ? &raw_log_energy[k] : nullptr);
            batch_features[k].resize(dim);
            feature_ptrs[k] = batch_features[k].data();
          }
          computer_.ComputeBatch(raw_log_energy, vtln_warp, windows,
                                 feature_ptrs, n);
          for (int32_t k = 0; k != n; ++k) {
            features_.PushBack(std::move(batch_features[k]));
          }
        }
        frame += n;
      }
    } else {
      std::vector<float> window;
      for (int32_t frame = num_frames_old; frame < num_frames_new; ++frame) {
        std::fill(window.begin(), window.end(), 0);
        float raw_log_energy = 0.0;
        ExtractWindow(waveform_offset_, waveform_remainder_, frame, frame_opts,
                      window_function_, &window,
                      need_raw_log_energy ? &raw_log_energy : nullptr);

        std::vector<float> this_feature(computer_.Dim());

        computer_.Compute(raw_log_energy, vtln_warp, &window,
                          this_feature.data());
        features_.PushBack(std::move(this_feature));
      }
    }
  } else {
    std::vector<float> window;
    for (int32_t frame = num_frames_old; frame < num_frames_new; ++frame) {
      std::fill(window.begin(), window.end(), 0);
      float raw_log_energy = 0.0;
      ExtractWindow(waveform_offset_, waveform_remainder_, frame, frame_opts,
                    window_function_, &window,
                    need_raw_log_energy ? &raw_log_energy : nullptr);

      std::vector<float> this_feature(computer_.Dim());

      computer_.Compute(raw_log_energy, vtln_warp, &window,
                        this_feature.data());
      features_.PushBack(std::move(this_feature));
    }
  }

  // OK, we will now discard any portion of the signal that will not be
  // necessary to compute frames in the future.
  int64_t first_sample_of_next_frame =
      FirstSampleOfFrame(num_frames_new, frame_opts);

  int32_t samples_to_discard = first_sample_of_next_frame - waveform_offset_;

  if (samples_to_discard > 0) {
    // discard the leftmost part of the waveform that we no longer need.
    int32_t new_num_samples =
        static_cast<int32_t>(waveform_remainder_.size()) - samples_to_discard;

    if (new_num_samples <= 0) {
      // odd, but we'll try to handle it.
      waveform_offset_ += waveform_remainder_.size();
      waveform_remainder_.resize(0);
    } else {
      std::vector<float> new_remainder(new_num_samples);

      std::copy(waveform_remainder_.begin() + samples_to_discard,
                waveform_remainder_.end(), new_remainder.begin());
      waveform_offset_ += samples_to_discard;

      waveform_remainder_.swap(new_remainder);
    }
  }
}

template class OnlineGenericBaseFeature<RawAudioSamplesComputer>;
template class OnlineGenericBaseFeature<FbankComputer>;
template class OnlineGenericBaseFeature<MfccComputer>;
template class OnlineGenericBaseFeature<WhisperFeatureComputer>;

}  // namespace knf
