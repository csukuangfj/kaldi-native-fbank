// kaldi-native-fbank/csrc/kaldi-math.cc
//
// Copyright 2009-2011  Microsoft Corporation;  Yanmin Qian;
//                      Saarland University;  Jan Silovsky
// Copyright (c)  2024  Brno University of Technology (authors: Karel Vesely)
//
// This file is an excerpt from kaldi/src/base/kaldi-math.cc

#include "kaldi-native-fbank/csrc/kaldi-math.h"

// Like kaldi, include unistd.h: it defines _POSIX_THREAD_SAFE_FUNCTIONS, which
// Rand() checks below. Without it, Rand() ignores its RandomState argument and
// all threads share the state of rand().
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include <cmath>
#include <mutex>  // NOLINT

namespace knf {

int Rand(struct RandomState *state) {
#if !defined(_POSIX_THREAD_SAFE_FUNCTIONS)
  // On Windows and Cygwin, just call Rand().
  // rand() is used exactly as in kaldi's implementation (parity).
  return rand();  // NOLINT
#else
  if (state) {
    return rand_r(&(state->seed));
  } else {
    static std::mutex _RandMutex;
    std::scoped_lock<std::mutex> lock(_RandMutex);
    // rand() is used exactly as in kaldi's implementation (parity).
    return rand();  // NOLINT
  }
#endif
}

// We initialize the seed as Rand() + 27437 instead of just Rand(), because
// on some
// systems, e.g. at the very least Mac OSX Yosemite and later, it seems to be
// the case that rand_r when initialized with rand() will give you the exact
// same sequence of numbers that rand() will give if you keep calling rand()
// after that initial call.  This can cause problems with repeated sequences.
// For example if you initialize two RandomState structs one after the other
// without calling rand() in between, they would give you the same sequence
// offset by one (if we didn't have the "+ 27437" in the code).  27437 is just
// a randomly chosen prime number.
RandomState::RandomState() : seed(static_cast<unsigned>(Rand()) + 27437) {}

void Sqrt(float *in_out, int32_t n) {
  for (int32_t i = 0; i != n; ++i) {
    in_out[i] = std::sqrt(in_out[i]);
  }
}

}  // namespace knf
