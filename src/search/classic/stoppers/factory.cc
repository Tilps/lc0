/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2022 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include "search/classic/stoppers/factory.h"

#include <optional>

#include "factory.h"
#include "search/classic/stoppers/alphazero.h"
#include "search/classic/stoppers/legacy.h"
#include "search/classic/stoppers/simple.h"
#include "search/classic/stoppers/smooth.h"
#include "search/classic/stoppers/stoppers.h"
#include "utils/exception.h"

namespace lczero {
namespace classic {
namespace {

const OptionId kMoveOverheadId{
    {.long_flag = "move-overhead",
     .uci_option = "MoveOverheadMs",
     .help_text =
         "Amount of time, in milliseconds, that the engine subtracts from its "
         "total available time (to compensate for slow connection, "
         "interprocess communication, etc).",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTimeManagerId{
    {.long_flag = "time-manager",
     .uci_option = "TimeManager",
     .help_text =
         "Name and config of a time manager. Possible names are 'legacy' "
         "(default), 'smooth', 'alphazero', and simple. See "
         "https://lc0.org/timemgr for configuration details."}};
const OptionId kSlowMoverId{
    {.long_flag = "slowmover",
     .uci_option = "Slowmover",
     .help_text = "Budgeted time for a move is multiplied by this value, "
                  "causing the engine to spend more time (if value is greater "
                  "than 1) or less time (if the value is less than 1).",
     .visibility = OptionId::kSimpleOnly}};

// Temporary top-level UCI options for OpenBench tuning of AdaptiveTimeParams.
const OptionId kTMVisitRatioWeightId{
    {.long_flag = "tm-visit-ratio-weight",
     .uci_option = "TMVisitRatioWeight",
     .help_text = "Adaptive TM tuning: visit-ratio-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMQGapWeightId{
    {.long_flag = "tm-q-gap-weight",
     .uci_option = "TMQGapWeight",
     .help_text = "Adaptive TM tuning: q-gap-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMQOverturnWeightId{
    {.long_flag = "tm-q-overturn-weight",
     .uci_option = "TMQOverturnWeight",
     .help_text = "Adaptive TM tuning: q-overturn-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMSharpnessWeightId{
    {.long_flag = "tm-sharpness-weight",
     .uci_option = "TMSharpnessWeight",
     .help_text = "Adaptive TM tuning: sharpness-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMReuseWeightId{
    {.long_flag = "tm-reuse-weight",
     .uci_option = "TMReuseWeight",
     .help_text = "Adaptive TM tuning: reuse-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMLeaderFlipWeightId{
    {.long_flag = "tm-leader-flip-weight",
     .uci_option = "TMLeaderFlipWeight",
     .help_text = "Adaptive TM tuning: leader-flip-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMDepthDivergenceWeightId{
    {.long_flag = "tm-depth-divergence-weight",
     .uci_option = "TMDepthDivergenceWeight",
     .help_text = "Adaptive TM tuning: depth-divergence-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMQShiftWeightId{
    {.long_flag = "tm-q-shift-weight",
     .uci_option = "TMQShiftWeight",
     .help_text = "Adaptive TM tuning: q-shift-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMFastDriftWeightId{
    {.long_flag = "tm-fast-drift-weight",
     .uci_option = "TMFastDriftWeight",
     .help_text = "Adaptive TM tuning: fast-drift-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMPhaseWeightId{
    {.long_flag = "tm-phase-weight",
     .uci_option = "TMPhaseWeight",
     .help_text = "Adaptive TM tuning: phase-weight.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMPhaseCenterPlyId{
    {.long_flag = "tm-phase-center-ply",
     .uci_option = "TMPhaseCenterPly",
     .help_text = "Adaptive TM tuning: phase-center-ply.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMPhaseWidthPlyId{
    {.long_flag = "tm-phase-width-ply",
     .uci_option = "TMPhaseWidthPly",
     .help_text = "Adaptive TM tuning: phase-width-ply.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMPaceRateId{
    {.long_flag = "tm-pace-rate",
     .uci_option = "TMPaceRate",
     .help_text = "Adaptive TM tuning: pace-rate.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMInitLogPaceId{
    {.long_flag = "tm-init-log-pace",
     .uci_option = "TMInitLogPace",
     .help_text = "Adaptive TM tuning: init-log-pace.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMMinDiffMultId{
    {.long_flag = "tm-min-diff-mult",
     .uci_option = "TMMinDiffMult",
     .help_text = "Adaptive TM tuning: min-diff-mult.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMMaxDiffMultId{
    {.long_flag = "tm-max-diff-mult",
     .uci_option = "TMMaxDiffMult",
     .help_text = "Adaptive TM tuning: max-diff-mult.",
     .visibility = OptionId::kAlwaysVisible}};
const OptionId kTMSpToleranceFractionId{
    {.long_flag = "tm-sp-tolerance-fraction",
     .uci_option = "TMSpToleranceFraction",
     .help_text = "Adaptive TM tuning: sp-tolerance-fraction.",
     .visibility = OptionId::kAlwaysVisible}};

struct AdaptiveTuningOptionSpec {
  const OptionId* id;
  const char* legacy_key;
  float min_val;
  float max_val;
  float default_val;
};

const AdaptiveTuningOptionSpec kAdaptiveTuningOptions[] = {
    {&kTMVisitRatioWeightId, "visit-ratio-weight", 0.0f, 5.0f, 0.75f},
    {&kTMQGapWeightId, "q-gap-weight", 0.0f, 5.0f, 0.75f},
    {&kTMQOverturnWeightId, "q-overturn-weight", 0.0f, 5.0f, 0.60f},
    {&kTMSharpnessWeightId, "sharpness-weight", 0.0f, 5.0f, 0.65f},
    {&kTMReuseWeightId, "reuse-weight", 0.0f, 5.0f, 0.70f},
    {&kTMLeaderFlipWeightId, "leader-flip-weight", 0.0f, 5.0f, 0.20f},
    {&kTMDepthDivergenceWeightId, "depth-divergence-weight", 0.0f, 5.0f, 0.40f},
    {&kTMQShiftWeightId, "q-shift-weight", 0.0f, 5.0f, 0.30f},
    {&kTMFastDriftWeightId, "fast-drift-weight", 0.0f, 5.0f, 0.30f},
    {&kTMPhaseWeightId, "phase-weight", 0.0f, 5.0f, 0.30f},
    {&kTMPhaseCenterPlyId, "phase-center-ply", 10.0f, 120.0f, 56.0f},
    {&kTMPhaseWidthPlyId, "phase-width-ply", 5.0f, 80.0f, 22.0f},
    {&kTMPaceRateId, "pace-rate", 0.0f, 1.0f, 0.09f},
    {&kTMInitLogPaceId, "init-log-pace", -1.0f, 2.5f, 0.80f},
    {&kTMMinDiffMultId, "min-diff-mult", 0.05f, 1.0f, 0.25f},
    {&kTMMaxDiffMultId, "max-diff-mult", 1.0f, 10.0f, 3.20f},
    {&kTMSpToleranceFractionId, "sp-tolerance-fraction", 0.0f, 1.0f, 0.25f},
};
}  // namespace

void PopulateTimeManagementOptions(RunType for_what, OptionsParser* options) {
  PopulateCommonStopperOptions(for_what, options);
  options->Add<IntOption>(kMoveOverheadId, 0, 100000000) = 200;
  options->Add<StringOption>(kTimeManagerId) = "legacy";
  options->Add<FloatOption>(kSlowMoverId, 0.0f, 100.0f) = 1.0f;
  for (const auto& spec : kAdaptiveTuningOptions) {
    options->Add<FloatOption>(*spec.id, spec.min_val, spec.max_val) =
        spec.default_val;
  }
}

std::unique_ptr<TimeManager> MakeTimeManager(const OptionsDict& options) {
  const int64_t move_overhead = options.Get<int>(kMoveOverheadId);

  OptionsDict tm_options;
  tm_options.AddSubdictFromString(options.Get<std::string>(kTimeManagerId));
  if (!options.IsDefault<float>(kSlowMoverId)) {
    // Assume that default behavior of simple and normal mode is the same.
    if (!options.IsDefault<std::string>(kTimeManagerId)) {
      throw Exception("You can't set both time manager and slowmover value");
    }
    float slowmover = options.Get<float>(kSlowMoverId);
    tm_options.GetMutableSubdict("legacy")->Set("slowmover", slowmover);
  }
  const auto managers = tm_options.ListSubdicts();

  std::unique_ptr<TimeManager> time_manager;
  if (managers.size() != 1) {
    throw Exception("Exactly one time manager should be specified, " +
                    std::to_string(managers.size()) + " specified instead.");
  }

  if (managers[0] == "legacy") {
    OptionsDict* legacy_dict = tm_options.GetMutableSubdict("legacy");
    for (const auto& spec : kAdaptiveTuningOptions) {
      if (!options.IsDefault<float>(*spec.id)) {
        legacy_dict->Set<float>(spec.legacy_key, options.Get<float>(*spec.id));
      }
    }
    time_manager = MakeLegacyTimeManager(move_overhead, *legacy_dict);
  } else if (managers[0] == "alphazero") {
    time_manager = MakeAlphazeroTimeManager(move_overhead,
                                            tm_options.GetSubdict("alphazero"));
  } else if (managers[0] == "smooth") {
    time_manager =
        MakeSmoothTimeManager(move_overhead, tm_options.GetSubdict("smooth"));
  } else if (managers[0] == "simple") {
    time_manager =
        MakeSimpleTimeManager(move_overhead, tm_options.GetSubdict("simple"));
  }

  if (!time_manager) {
    throw Exception("Unknown time manager: [" + managers[0] + "]");
  }
  tm_options.CheckAllOptionsRead("");

  return MakeCommonTimeManager(std::move(time_manager), options, move_overhead);
}

}  // namespace classic
}  // namespace lczero
