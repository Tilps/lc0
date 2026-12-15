/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2020 The LCZero Authors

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

#include "search/classic/stoppers/legacy.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "search/classic/stoppers/stoppers.h"
#include "utils/mutex.h"

namespace lczero {
namespace classic {

float ComputeEstimatedMovesToGo(int ply, float midpoint, float steepness) {
  // An analysis of chess games shows that the distribution of game lengths
  // looks like a log-logistic distribution. The mean residual time function
  // calculates how many more moves are expected in the game given that we are
  // at the current ply. Given that this function can be expensive to compute,
  // we calculate the median residual time function instead. This is derived and
  // shown to be similar to the mean residual time in "Some Useful Properties of
  // Log-Logistic Random Variables for Health Care Simulations" (Clark &
  // El-Taha, 2015).
  // midpoint: The median length of games.
  // steepness: How quickly the function drops off from its maximum value,
  // around the midpoint.
  const float move = ply / 2.0f;
  return midpoint * std::pow(1 + 2 * std::pow(move / midpoint, steepness),
                             1 / steepness) -
         move;
}

namespace {

class LegacyStopper : public TimeLimitStopper {
 public:
  LegacyStopper(int64_t deadline_ms, int64_t* time_piggy_bank,
                double* ema_nps = nullptr)
      : TimeLimitStopper(deadline_ms),
        time_piggy_bank_(time_piggy_bank),
        ema_nps_(ema_nps) {}
  virtual void OnSearchDone(const IterationStats& stats) override {
    if (time_piggy_bank_) {
      *time_piggy_bank_ += GetTimeLimitMs() - stats.time_since_movestart;
    }
    if (ema_nps_ && stats.nodes_since_movestart >= 256 &&
        stats.time_since_movestart >= 40) {
      const double move_nps =
          1000.0 * stats.nodes_since_movestart / stats.time_since_movestart;
      *ema_nps_ = (*ema_nps_ <= 0.0) ? move_nps
                                     : (0.7 * (*ema_nps_) + 0.3 * move_nps);
    }
  }

 private:
  int64_t* const time_piggy_bank_;
  double* const ema_nps_;
};

// HyperPruning v3 (HPv3_IP_Minimal): Amortized Integral Pacing + SF19
// regret-weighted dynamic target horizon + proportional STC tolerance.
// 0 bytes per Node, root-edge-only stats.
class HpV3LegacyStopper : public SearchStopper {
 public:
  HpV3LegacyStopper(int64_t hard_cap_ms, double fair_move_ms,
                    double nom_target_base_ms, int ply, bool use_v35,
                    bool use_v4_phase, double* log_pace, double* ema_nps)
      : hard_cap_ms_(hard_cap_ms),
        fair_move_ms_(fair_move_ms),
        nom_target_base_ms_(nom_target_base_ms),
        eff_tol_ms_(std::min<int64_t>(
            200, std::max<int64_t>(10, static_cast<int64_t>(0.25 * fair_move_ms)))),
        ply_(ply),
        use_v35_(use_v35),
        use_v4_phase_(use_v4_phase),
        log_pace_(log_pace),
        ema_nps_(ema_nps) {}

  bool ShouldStop(const IterationStats& stats, StoppersHints* hints) override {
    if (stats.time_since_movestart >= hard_cap_ms_) {
      LOGFILE << "Stopping search: Reached HPv3 hard cap (" << hard_cap_ms_
              << "ms).";
      return true;
    }

    double target_ms = std::min<double>(hard_cap_ms_, nom_target_base_ms_);
    bool q_overturn = false;
    {
      Mutex::Lock lock(mutex_);
      const size_t B = stats.edge_n.size();
      if (B >= 2 && stats.edge_wl.size() == B && stats.edge_d.size() == B) {
        if (prev_n_.size() != B) {
          prev_n_.assign(B, 0);
          prev_wl_.assign(B, 0.0f);
          ema_h3_.assign(B, 0.0f);
          ema_init_.assign(B, 0);
          q_init_.assign(B, 0.0f);
          q_init_set_.assign(B, 0);
        }
        // Update batch-level exact harmonic EMA (order 3) from incremental mean.
        for (size_t i = 0; i < B; ++i) {
          const uint32_t n_cur = stats.edge_n[i];
          const float q_cur = stats.edge_wl[i];
          if (n_cur > 0) {
            if (!q_init_set_[i]) {
              q_init_[i] = q_cur;
              q_init_set_[i] = 1;
            }
            if (!ema_init_[i]) {
              ema_h3_[i] = q_cur;
              ema_init_[i] = 1;
            } else if (n_cur > prev_n_[i]) {
              const double dn = static_cast<double>(n_cur - prev_n_[i]);
              const double v_batch = std::clamp(
                  (static_cast<double>(n_cur) * q_cur -
                   static_cast<double>(prev_n_[i]) * prev_wl_[i]) /
                      dn,
                  -1.0, 1.0);
              const double alpha =
                  std::min(1.0, 3.0 * dn / (static_cast<double>(n_cur) + 2.0));
              ema_h3_[i] = static_cast<float>(
                  ema_h3_[i] + alpha * (v_batch - ema_h3_[i]));
            }
            prev_n_[i] = n_cur;
            prev_wl_[i] = q_cur;
          }
        }

        // Top-2 root edges by N, plus best other Q among edges with N >= 4.
        size_t idx0 = 0, idx1 = 1;
        if (stats.edge_n[1] > stats.edge_n[0]) std::swap(idx0, idx1);
        for (size_t i = 2; i < B; ++i) {
          if (stats.edge_n[i] > stats.edge_n[idx0]) {
            idx1 = idx0;
            idx0 = i;
          } else if (stats.edge_n[i] > stats.edge_n[idx1]) {
            idx1 = i;
          }
        }
        const uint32_t n1 = stats.edge_n[idx0];
        const uint32_t n2 = stats.edge_n[idx1];
        if (n1 > 0) {
          if (init_best_idx_ < 0 && stats.nodes_since_movestart >= 64) {
            init_best_idx_ = static_cast<int>(idx0);
          } else if (init_best_idx_ >= 0 &&
                     static_cast<int>(idx0) != init_best_idx_) {
            leader_flipped_ = true;
          }

          const float q1 = stats.edge_wl[idx0];
          const float d1 = stats.edge_d[idx0];
          float best_other_q = stats.edge_wl[idx1];
          for (size_t i = 0; i < B; ++i) {
            if (i != idx0 && stats.edge_n[i] >= 4 &&
                stats.edge_wl[i] > best_other_q) {
              best_other_q = stats.edge_wl[i];
            }
          }
          const float n_ratio =
              static_cast<float>(n2) / std::max(1.0f, static_cast<float>(n1));
          const float q_gap = q1 - best_other_q;
          const bool has_rt =
              use_v35_ && stats.edge_n_new.size() == B &&
              stats.edge_wl_mean.size() == B && stats.edge_wl_dw.size() == B &&
              stats.edge_ema_fast.size() == B;
          const bool both_new = has_rt && stats.edge_n_new[idx0] >= 16 &&
                                stats.edge_n_new[idx1] >= 16;
          const float em0 = both_new ? stats.edge_ema_fast[idx0] : ema_h3_[idx0];
          const float em1 = both_new ? stats.edge_ema_fast[idx1] : ema_h3_[idx1];
          q_overturn =
              (q_gap < -0.002f) ||
              (ema_init_[idx0] && ema_init_[idx1] &&
               em1 > em0 + 0.012f && n2 >= 16 && n_ratio > 0.15f);

          float log_m = 0.0f;
          log_m +=
              0.75f * std::clamp((n_ratio - 0.30f) * 1.4f, -0.55f, 0.75f);
          log_m +=
              0.75f * std::clamp((0.035f - q_gap) / 0.08f, -0.75f, 0.55f);
          if (leader_flipped_ && n_ratio > 0.20f) log_m += 0.20f;
          if (q_overturn) log_m += 0.60f;
          const float sh = (0.45f - d1) * 1.15f;
          const float dec = std::max(0.0f, std::fabs(q1) - 0.45f) * 1.4f;
          log_m += 0.65f * std::clamp(sh - dec, -0.75f, 0.45f);
          if (use_v4_phase_) {
            const float mid =
                std::exp(-std::pow((static_cast<float>(ply_) - 38.0f) / 26.0f,
                                   2.0f));
            log_m += 0.35f * (mid - 0.50f);
          } else {
            const float mid =
                std::exp(-std::pow((static_cast<float>(ply_) - 56.0f) / 22.0f,
                                   2.0f));
            log_m += 0.30f * (mid - 0.50f);
          }

          float diff_mult = 1.0f;
          if (use_v35_) {
            // HPv4_B_Full_Damped: Tree-reuse modulation + signal-hygiene Core2.
            const double init_n = static_cast<double>(std::max<int64_t>(
                0, stats.total_nodes - stats.nodes_since_movestart));
            const double est_nps =
                (ema_nps_ && *ema_nps_ > 0.0)
                    ? *ema_nps_
                    : ((stats.time_since_movestart > 0 &&
                        stats.nodes_since_movestart > 0)
                           ? 1000.0 * (stats.nodes_since_movestart + 300.0) /
                                 static_cast<double>(stats.time_since_movestart)
                           : 0.0);
            if (est_nps > 0.0) {
              const double fair_nodes =
                  std::max(1.0, (fair_move_ms_ / 1000.0) * est_nps);
              const float reuse_ratio =
                  static_cast<float>(init_n / (init_n + fair_nodes));
              log_m += 0.70f * std::clamp(0.50f - reuse_ratio, -0.60f, 0.60f);
            }
            if (has_rt) {
              // Signed Trap/Gem Depth-vs-Shallow Divergence.
              if (stats.edge_n_new[idx0] >= 48) {
                float dw_sig = std::max(
                    0.0f, stats.edge_wl_mean[idx0] - stats.edge_wl_dw[idx0]);
                if (stats.edge_n_new[idx1] >= 32) {
                  dw_sig += std::max(
                      0.0f, stats.edge_wl_dw[idx1] - stats.edge_wl_mean[idx1]);
                }
                log_m += 0.40f * std::clamp((dw_sig - 0.012f) / 0.045f, -0.25f, 0.90f);
                // Move-Session Q Shift + Move-Local Fast Leader Drift.
                const float qi = q_init_set_[idx0] ? q_init_[idx0] : q1;
                log_m += 0.30f * std::clamp(
                    (std::fabs(q1 - qi) - 0.015f) / 0.055f, -0.25f, 0.80f);
                log_m += 0.30f * std::clamp(
                    (std::fabs(stats.edge_ema_fast[idx0] - q1) - 0.010f) / 0.030f,
                    -0.25f, 0.80f);
              }
            }
            diff_mult = std::clamp(std::exp(log_m), 0.25f, 3.20f);
          } else {
            diff_mult = std::clamp(std::exp(log_m), 0.30f, 2.80f);
          }
          target_ms = std::min<double>(hard_cap_ms_,
                                       nom_target_base_ms_ * diff_mult);
        }
      }
    }

    const int64_t rem_ms = std::max<int64_t>(
        0, static_cast<int64_t>(target_ms) - stats.time_since_movestart);
    hints->UpdateEstimatedRemainingTimeMs(rem_ms);
    hints->UpdateSmartPruningToleranceMs(eff_tol_ms_);
    hints->UpdateSmartPruningMinNodes(256);
    if (q_overturn) {
      hints->UpdateSmartPruningFactorOverride(1.0f);
    }
    // Stabilize early STC NPS estimates using smoothed cross-move NPS prior.
    if (ema_nps_ && *ema_nps_ > 0.0 && stats.time_since_movestart < 120 &&
        stats.time_since_movestart > 0 && stats.nodes_since_movestart > 0) {
      const double w_live =
          std::clamp(stats.time_since_movestart / 120.0, 0.0, 1.0);
      const double live_nps =
          1000.0 * (stats.nodes_since_movestart + 300.0) /
          std::max<double>(1.0, stats.time_since_movestart);
      const double est_nps = w_live * live_nps + (1.0 - w_live) * (*ema_nps_);
      hints->UpdateEstimatedNps(static_cast<float>(std::max(1.0, est_nps)));
    }
    return false;
  }

  void OnSearchDone(const IterationStats& stats) override {
    if (log_pace_) {
      const double ratio = std::clamp(
          static_cast<double>(stats.time_since_movestart) /
              std::max(10.0, fair_move_ms_),
          0.10, 3.5);
      *log_pace_ = std::clamp(*log_pace_ + 0.09 * (1.0 - ratio), -0.40, 1.85);
    }
    if (ema_nps_ && stats.nodes_since_movestart >= 256 &&
        stats.time_since_movestart >= 40) {
      const double move_nps =
          1000.0 * stats.nodes_since_movestart / stats.time_since_movestart;
      *ema_nps_ = (*ema_nps_ <= 0.0) ? move_nps
                                     : (0.7 * (*ema_nps_) + 0.3 * move_nps);
    }
  }

 private:
  const int64_t hard_cap_ms_;
  const double fair_move_ms_;
  const double nom_target_base_ms_;
  const int64_t eff_tol_ms_;
  const int ply_;
  const bool use_v35_;
  const bool use_v4_phase_;
  double* const log_pace_;
  double* const ema_nps_;

  Mutex mutex_;
  std::vector<uint32_t> prev_n_ GUARDED_BY(mutex_);
  std::vector<float> prev_wl_ GUARDED_BY(mutex_);
  std::vector<float> ema_h3_ GUARDED_BY(mutex_);
  std::vector<uint8_t> ema_init_ GUARDED_BY(mutex_);
  std::vector<float> q_init_ GUARDED_BY(mutex_);
  std::vector<uint8_t> q_init_set_ GUARDED_BY(mutex_);
  int init_best_idx_ GUARDED_BY(mutex_) = -1;
  bool leader_flipped_ GUARDED_BY(mutex_) = false;
};

class LegacyTimeManager : public TimeManager {
 public:
  LegacyTimeManager(int64_t move_overhead, const OptionsDict& params)
      : move_overhead_(move_overhead),
        slowmover_(params.GetOrDefault<float>("slowmover", 1.0f)),
        time_curve_midpoint_(
            params.GetOrDefault<float>("midpoint-move", 51.5f)),
        time_curve_steepness_(params.GetOrDefault<float>("steepness", 7.0f)),
        spend_saved_time_(params.GetOrDefault<float>("immediate-use", 1.0f)),
        first_move_bonus_(params.GetOrDefault<float>("first-move-bonus", 1.8f)),
        book_ply_bonus_(params.GetOrDefault<float>("book-ply-bonus", 0.25f)),
        hpv3_(params.GetOrDefault<bool>("hpv3", true)),
        hpv35_(params.GetOrDefault<bool>("hpv35", true)),
        hpv4_phase_(params.GetOrDefault<bool>("hpv4-phase", false)) {}
  std::unique_ptr<SearchStopper> GetStopper(const GoParams& params,
                                            const Position& position,
                                            size_t /*total_memory*/,
                                            size_t /*avg_node_size*/,
                                            uint32_t /*nodes*/) override;

 private:
  const int64_t move_overhead_;
  const float slowmover_;
  const float time_curve_midpoint_;
  const float time_curve_steepness_;
  const float spend_saved_time_;
  // When starting a game from a book, add bonus time per ply of the book.
  const float first_move_bonus_;
  const float book_ply_bonus_;
  const bool hpv3_;
  const bool hpv35_;
  const bool hpv4_phase_;
  bool first_move_of_game_ = true;
  // No need to be atomic as only one thread will update it.
  int64_t time_spared_ms_ = 0;
  double log_pace_ = 0.80;
  double ema_nps_ = 0.0;
};

std::unique_ptr<SearchStopper> LegacyTimeManager::GetStopper(
    const GoParams& params, const Position& position, size_t /*total_memory*/,
    size_t /*avg_node_size*/, uint32_t /*nodes*/) {
  const bool is_black = position.IsBlackToMove();
  const std::optional<int64_t>& time = (is_black ? params.btime : params.wtime);
  // If no time limit is given, don't stop on this condition.
  if (params.infinite || params.ponder || !time) return nullptr;

  const std::optional<int64_t>& inc = is_black ? params.binc : params.winc;
  const int increment = inc ? std::max(int64_t(0), *inc) : 0;

  float movestogo = ComputeEstimatedMovesToGo(
      position.GetGamePly(), time_curve_midpoint_, time_curve_steepness_);

  // If the number of moves remaining until the time control are less than
  // the estimated number of moves left in the game, then use the number of
  // moves until the time control instead.
  if (params.movestogo &&
      *params.movestogo > 0 &&  // Ignore non-standard uci command.
      *params.movestogo < movestogo) {
    movestogo = *params.movestogo;
  }

  // Total time, including increments, until time control.
  auto total_moves_time =
      std::max(0.0f, *time + increment * (movestogo - 1) - move_overhead_);

  if (hpv3_) {
    const double fair_move =
        std::max<double>(10.0, total_moves_time / std::max(1.0f, movestogo));
    const int64_t max_safe_budget =
        std::max<int64_t>(15, *time - move_overhead_);
    if (first_move_of_game_) {
      first_move_of_game_ = false;
      const double first_move_time =
          fair_move * (1.0 + first_move_bonus_ +
                       book_ply_bonus_ * std::min(12, position.GetGamePly()));
      const int64_t deadline =
          std::min<int64_t>(static_cast<int64_t>(first_move_time),
                            max_safe_budget);
      LOGFILE << "HPv3 Move 1 budgeted time: " << deadline << "ms. Remaining "
              << *time << "ms(-" << move_overhead_ << "ms overhead)";
      return std::make_unique<LegacyStopper>(deadline, nullptr, &ema_nps_);
    }
    const double nom_target_base = std::exp(log_pace_) * fair_move * slowmover_;
    const double cap_mult = hpv35_ ? 3.20 : 2.80;
    const double single_move_cap =
        (params.movestogo && *params.movestogo > 0 && *params.movestogo <= 3)
            ? static_cast<double>(max_safe_budget)
            : (0.35 * max_safe_budget + increment);
    const double hard_cap_f = std::min<double>(
        max_safe_budget,
        std::min<double>(single_move_cap,
                         std::max(fair_move, nom_target_base * cap_mult)));
    const int64_t hard_cap = std::max<int64_t>(15, static_cast<int64_t>(hard_cap_f));
    LOGFILE << "HPv3" << (hpv35_ ? ".5" : "") << " fair_move=" << fair_move
            << "ms nom_target=" << nom_target_base << "ms hard_cap=" << hard_cap
            << "ms log_pace=" << log_pace_;
    return std::make_unique<HpV3LegacyStopper>(
        hard_cap, fair_move, nom_target_base, position.GetGamePly(), hpv35_,
        hpv4_phase_, &log_pace_, &ema_nps_);
  }

  // If there is time spared from previous searches, the `time_to_squander` part
  // of it will be used immediately, remove that from planning.
  int time_to_squander = 0;
  if (time_spared_ms_ > 0) {
    total_moves_time = std::max(0.0f, total_moves_time - time_spared_ms_);
    time_to_squander = time_spared_ms_ * spend_saved_time_;
    time_spared_ms_ -= time_to_squander;
  }

  // Evenly split total time between all moves.
  float this_move_time = total_moves_time / movestogo;

  // Add bonus time per ply of the opening book to compensate starting from an
  // uncommon position without a tree to reuse.
  // Limit the bonus to max. 12 plies, which also prevents spending too much
  // time on the first move in resumed games.
  if (first_move_of_game_) {
    this_move_time *= (1.0f + first_move_bonus_ +
                       book_ply_bonus_ * std::min(12, position.GetGamePly()));
    first_move_of_game_ = false;
  }

  // Only extend thinking time with slowmover if smart pruning can potentially
  // reduce it.
  constexpr int kSmartPruningToleranceMs = 200;
  if (slowmover_ < 1.0 ||
      this_move_time * slowmover_ > kSmartPruningToleranceMs) {
    // If time is planned to be overused because of slowmover, remove excess
    // of that time from spared time.
    time_spared_ms_ -= this_move_time * (slowmover_ - 1);
    this_move_time *= slowmover_;
  }

  LOGFILE << "Budgeted time for the move: " << this_move_time << "ms(+"
          << time_to_squander << "ms to squander). Remaining time " << *time
          << "ms(-" << move_overhead_ << "ms overhead)";
  // Use `time_to_squander` time immediately.
  this_move_time += time_to_squander;

  // Make sure we don't exceed current time limit with what we calculated.
  auto deadline =
      std::min(static_cast<int64_t>(this_move_time), *time - move_overhead_);
  return std::make_unique<LegacyStopper>(deadline, &time_spared_ms_);
}

}  // namespace

std::unique_ptr<TimeManager> MakeLegacyTimeManager(int64_t move_overhead,
                                                   const OptionsDict& params) {
  return std::make_unique<LegacyTimeManager>(move_overhead, params);
}
}  // namespace classic
}  // namespace lczero
