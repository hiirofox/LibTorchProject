#pragma once

#define _SILENCE_CXX17_NEGATORS_DEPRECATION_WARNING
#include "../../Eigen/Dense"

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

namespace eigen_cmaes {

class CMAES {
public:
    static constexpr std::size_t NumParams = 68;
    static constexpr std::size_t NumInstances = 1000;

    static constexpr std::size_t DefaultNumLastBestRetain = 30;
    static constexpr std::size_t DefaultNumScoreboards = 10;
    static constexpr float DefaultMinValue = -10.0F;
    static constexpr float DefaultMaxValue = 10.0F;
    static constexpr float DefaultSigmaDamping = 1.0F;

    using Param = std::array<float, NumParams>;
    using Population = std::array<Param, NumInstances>;
    using LossArray = std::array<float, NumInstances>;
    using ScoreboardEntry = std::tuple<float, Param>; // (loss, params)
    using Scoreboard = std::vector<ScoreboardEntry>;

    CMAES();
    explicit CMAES(std::uint32_t seed);

    // NumParams and NumInstances are compile-time fixed by std::array.
    // These setters validate that the caller uses the required dimensions.
    void SetNumParams(std::size_t num_params);
    void SetValueScale(float min_value, float max_value);
    void SetNumInstance(std::size_t num_instances);
    void SetNumLastBestRetain(std::size_t num_retain);
    void SetNumScoreboard(std::size_t num_scoreboards);
    // 1.0 preserves the standard behavior; values above 1.0 slow sigma changes.
    void SetSigmaDamping(float damping);

    // Optional reproducibility helper. Must be called before training starts.
    void SetSeed(std::uint32_t seed);

    // First call initializes CMA-ES and generates the first population.
    // Repeated calls before Next() return the same population.
    [[nodiscard]] const Population& GetTrainParams();

    // Supplies losses for the current population. Non-finite losses are treated
    // as +infinity and therefore cannot become selected elites.
    void InputTrainLoss(const LossArray& losses);

    // Updates mean, evolution paths, step size and covariance, then generates
    // the next population.
    void Next();

    // Sorted in ascending loss order and maintained across all iterations.
    [[nodiscard]] const Scoreboard& GetScoreboardsParam() const noexcept;

    [[nodiscard]] std::size_t GetIteration() const noexcept;
    [[nodiscard]] float GetSigma() const noexcept;

private:
    void EnsureConfigurationMutable() const;
    void Initialize();
    void GeneratePopulation();
    void RebuildStrategyParameters();
    void UpdateScoreboard();
    void UpdateEigendecomposition();

    [[nodiscard]] float ReflectToRange(float value) const noexcept;

    float min_value_ = DefaultMinValue;
    float max_value_ = DefaultMaxValue;
    float sigma_damping_scale_ = DefaultSigmaDamping;
    std::size_t num_last_best_retain_ = DefaultNumLastBestRetain;
    std::size_t num_scoreboards_ = DefaultNumScoreboards;

    bool initialized_ = false;
    bool population_ready_ = false;
    bool losses_ready_ = false;
    std::size_t iteration_ = 0;

    Population train_params_{};
    LossArray train_losses_{};
    Scoreboard retained_elites_{};
    Scoreboard scoreboards_{};

    Eigen::VectorXf mean_;
    Eigen::MatrixXf covariance_;
    Eigen::MatrixXf eigenvectors_;
    Eigen::VectorXf sqrt_eigenvalues_;
    Eigen::VectorXf path_sigma_;
    Eigen::VectorXf path_c_;
    Eigen::MatrixXf population_matrix_; // NumParams x NumInstances, reflected values
    Eigen::VectorXf weights_;

    float sigma_ = 0.0F;
    float mu_eff_ = 0.0F;
    float c_c_ = 0.0F;
    float c_sigma_ = 0.0F;
    float c_1_ = 0.0F;
    float c_mu_ = 0.0F;
    float damping_sigma_ = 0.0F;
    float expected_norm_ = 0.0F;

    std::mt19937 random_engine_;
    std::normal_distribution<float> normal_distribution_{0.0F, 1.0F};
};

} // namespace eigen_cmaes
