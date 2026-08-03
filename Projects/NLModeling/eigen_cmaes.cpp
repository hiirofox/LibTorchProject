#include "eigen_cmaes.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace eigen_cmaes {
namespace {

constexpr float kMinimumEigenvalue = 1.0e-20F;
constexpr float kMaximumConditionNumber = 1.0e12F;
constexpr float kMinimumSigmaScale = 1.0e-8F;
constexpr float kMaximumSigmaScale = 1.0e3F;

std::uint32_t MakeRandomSeed() {
    std::random_device device;
    std::seed_seq sequence{
        device(), device(), device(), device(),
        device(), device(), device(), device()
    };
    std::array<std::uint32_t, 1> seed{};
    sequence.generate(seed.begin(), seed.end());
    return seed[0];
}

} // namespace

CMAES::CMAES()
    : random_engine_(MakeRandomSeed()) {}

CMAES::CMAES(const std::uint32_t seed)
    : random_engine_(seed) {}

void CMAES::EnsureConfigurationMutable() const {
    if (initialized_) {
        throw std::logic_error(
            "CMAES configuration cannot be changed after training has started.");
    }
}

void CMAES::SetNumParams(const std::size_t num_params) {
    EnsureConfigurationMutable();
    if (num_params != NumParams) {
        throw std::invalid_argument(
            "SetNumParams must be 68 because the public interface uses fixed std::array sizes.");
    }
}

void CMAES::SetValueScale(const float min_value, const float max_value) {
    EnsureConfigurationMutable();
    if (!std::isfinite(min_value) || !std::isfinite(max_value) ||
        !(min_value < max_value)) {
        throw std::invalid_argument(
            "SetValueScale requires finite values with min_value < max_value.");
    }
    min_value_ = min_value;
    max_value_ = max_value;
}

void CMAES::SetNumInstance(const std::size_t num_instances) {
    EnsureConfigurationMutable();
    if (num_instances != NumInstances) {
        throw std::invalid_argument(
            "SetNumInstance must be 500 because the public interface uses fixed std::array sizes.");
    }
}

void CMAES::SetNumLastBestRetain(const std::size_t num_retain) {
    EnsureConfigurationMutable();
    if (num_retain == 0 || num_retain > NumInstances) {
        throw std::invalid_argument(
            "SetNumLastBestRetain must be in [1, NumInstances].");
    }
    num_last_best_retain_ = num_retain;
}

void CMAES::SetNumScoreboard(const std::size_t num_scoreboards) {
    EnsureConfigurationMutable();
    if (num_scoreboards == 0) {
        throw std::invalid_argument("SetNumScoreboard must be greater than zero.");
    }
    num_scoreboards_ = num_scoreboards;
}

void CMAES::SetSigmaDamping(const float damping) {
    EnsureConfigurationMutable();
    if (!std::isfinite(damping) || damping <= 0.0F) {
        throw std::invalid_argument(
            "SetSigmaDamping requires a finite value greater than zero.");
    }
    sigma_damping_scale_ = damping;
}

void CMAES::SetSeed(const std::uint32_t seed) {
    EnsureConfigurationMutable();
    random_engine_.seed(seed);
}

const CMAES::Population& CMAES::GetTrainParams() {
    if (!initialized_) {
        Initialize();
    }
    if (!population_ready_) {
        GeneratePopulation();
    }
    return train_params_;
}

void CMAES::InputTrainLoss(const LossArray& losses) {
    if (!initialized_ || !population_ready_) {
        throw std::logic_error(
            "InputTrainLoss requires a population obtained from GetTrainParams().");
    }
    if (losses_ready_) {
        throw std::logic_error(
            "Losses for the current population have already been supplied.");
    }

    const float infinity = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < NumInstances; ++i) {
        train_losses_[i] = std::isfinite(losses[i]) ? losses[i] : infinity;
    }

    losses_ready_ = true;
    UpdateScoreboard();
}

void CMAES::Next() {
    if (!initialized_ || !population_ready_) {
        throw std::logic_error(
            "Next requires a population obtained from GetTrainParams().");
    }
    if (!losses_ready_) {
        throw std::logic_error(
            "Next requires InputTrainLoss() for the current population.");
    }

    const std::size_t finite_loss_count = retained_elites_.size() +
        static_cast<std::size_t>(std::count_if(
        train_losses_.begin(), train_losses_.end(),
        [](const float loss) { return std::isfinite(loss); }));
    if (finite_loss_count < num_last_best_retain_) {
        throw std::runtime_error(
            "Not enough finite losses to select NumLastBestRetain elite samples.");
    }

    Scoreboard candidates = retained_elites_;
    candidates.reserve(retained_elites_.size() + NumInstances);
    for (std::size_t i = 0; i < NumInstances; ++i) {
        if (std::isfinite(train_losses_[i])) {
            candidates.emplace_back(train_losses_[i], train_params_[i]);
        }
    }

    std::partial_sort(
        candidates.begin(),
        candidates.begin() + static_cast<std::ptrdiff_t>(num_last_best_retain_),
        candidates.end(),
        [](const ScoreboardEntry& lhs, const ScoreboardEntry& rhs) {
            return std::get<0>(lhs) < std::get<0>(rhs);
        });
    candidates.resize(num_last_best_retain_);

    const Eigen::VectorXf old_mean = mean_;
    const Eigen::MatrixXf old_covariance = covariance_;
    const float old_sigma = sigma_;

    Eigen::MatrixXf selected_y(
        static_cast<Eigen::Index>(NumParams),
        static_cast<Eigen::Index>(num_last_best_retain_));

    for (std::size_t rank = 0; rank < num_last_best_retain_; ++rank) {
        const Param& selected_param = std::get<1>(candidates[rank]);
        for (std::size_t parameter = 0; parameter < NumParams; ++parameter) {
            selected_y(
                static_cast<Eigen::Index>(parameter),
                static_cast<Eigen::Index>(rank)) =
                (selected_param[parameter] -
                    old_mean[static_cast<Eigen::Index>(parameter)]) /
                old_sigma;
        }
    }

    retained_elites_ = candidates;

    const Eigen::VectorXf y_w = selected_y * weights_;
    mean_ = old_mean + old_sigma * y_w;
    for (Eigen::Index i = 0; i < mean_.size(); ++i) {
        mean_[i] = ReflectToRange(mean_[i]);
    }

    Eigen::VectorXf inverse_sqrt_y = eigenvectors_.transpose() * y_w;
    inverse_sqrt_y.array() /= sqrt_eigenvalues_.array();
    inverse_sqrt_y = eigenvectors_ * inverse_sqrt_y;

    path_sigma_ =
        (1.0F - c_sigma_) * path_sigma_ +
        std::sqrt(c_sigma_ * (2.0F - c_sigma_) * mu_eff_) * inverse_sqrt_y;

    const float path_normalizer = std::sqrt(
        std::max(
            1.0e-20F,
            1.0F - std::pow(
                1.0F - c_sigma_,
                2.0F * static_cast<float>(iteration_ + 1))));

    const float normalized_path_length =
        path_sigma_.norm() / (path_normalizer * expected_norm_);
    const float h_sigma_threshold =
        1.4F + 2.0F / (static_cast<float>(NumParams) + 1.0F);
    const float h_sigma = normalized_path_length < h_sigma_threshold ? 1.0F : 0.0F;

    path_c_ =
        (1.0F - c_c_) * path_c_ +
        h_sigma * std::sqrt(c_c_ * (2.0F - c_c_) * mu_eff_) * y_w;

    const Eigen::MatrixXf rank_mu =
        selected_y * weights_.asDiagonal() * selected_y.transpose();

    const float covariance_correction =
        (1.0F - h_sigma) * c_c_ * (2.0F - c_c_);

    covariance_ =
        (1.0F - c_1_ - c_mu_) * old_covariance +
        c_1_ * (path_c_ * path_c_.transpose() +
                covariance_correction * old_covariance) +
        c_mu_ * rank_mu;

    covariance_ =
        (0.5F * (covariance_ + covariance_.transpose())).eval();

    const float log_sigma_multiplier = std::clamp(
        (c_sigma_ / damping_sigma_) *
            (path_sigma_.norm() / expected_norm_ - 1.0F),
        -50.0F,
        50.0F);
    sigma_ = old_sigma * std::exp(log_sigma_multiplier);

    const float value_width = max_value_ - min_value_;
    if (!std::isfinite(sigma_) || sigma_ <= 0.0F) {
        sigma_ = value_width;
    }
    sigma_ = std::clamp(
        sigma_,
        value_width * kMinimumSigmaScale,
        value_width * kMaximumSigmaScale);

    UpdateEigendecomposition();

    ++iteration_;
    losses_ready_ = false;
    population_ready_ = false;
    GeneratePopulation();
}

const CMAES::Scoreboard& CMAES::GetScoreboardsParam() const noexcept {
    return scoreboards_;
}

std::size_t CMAES::GetIteration() const noexcept {
    return iteration_;
}

float CMAES::GetSigma() const noexcept {
    return sigma_;
}

void CMAES::Initialize() {
    if (initialized_) {
        return;
    }

    const Eigen::Index dimension = static_cast<Eigen::Index>(NumParams);
    const Eigen::Index population_size = static_cast<Eigen::Index>(NumInstances);

    mean_ = Eigen::VectorXf::Constant(
        dimension, (min_value_ + max_value_) * 0.5F);
    covariance_ = Eigen::MatrixXf::Identity(dimension, dimension);
    eigenvectors_ = Eigen::MatrixXf::Identity(dimension, dimension);
    sqrt_eigenvalues_ = Eigen::VectorXf::Ones(dimension);
    path_sigma_ = Eigen::VectorXf::Zero(dimension);
    path_c_ = Eigen::VectorXf::Zero(dimension);
    population_matrix_ = Eigen::MatrixXf::Zero(dimension, population_size);

    sigma_ = (max_value_ - min_value_) / 6.0F;
    RebuildStrategyParameters();

    scoreboards_.clear();
    scoreboards_.reserve(num_scoreboards_);
    retained_elites_.clear();
    retained_elites_.reserve(num_last_best_retain_);
    iteration_ = 0;
    losses_ready_ = false;
    population_ready_ = false;
    initialized_ = true;

    GeneratePopulation();
}

void CMAES::GeneratePopulation() {
    if (!initialized_) {
        throw std::logic_error("GeneratePopulation called before initialization.");
    }
    if (losses_ready_) {
        throw std::logic_error(
            "Cannot generate a new population before processing current losses with Next().");
    }

    Eigen::VectorXf z(static_cast<Eigen::Index>(NumParams));

    for (std::size_t sample_index = 0; sample_index < NumInstances; ++sample_index) {
        for (std::size_t parameter_index = 0; parameter_index < NumParams;
             ++parameter_index) {
            z[static_cast<Eigen::Index>(parameter_index)] =
                normal_distribution_(random_engine_);
        }

        Eigen::VectorXf scaled_z = z;
        scaled_z.array() *= sqrt_eigenvalues_.array();
        const Eigen::VectorXf y = eigenvectors_ * scaled_z;
        const Eigen::VectorXf candidate = mean_ + sigma_ * y;

        for (std::size_t parameter_index = 0; parameter_index < NumParams;
             ++parameter_index) {
            const float reflected = ReflectToRange(
                candidate[static_cast<Eigen::Index>(parameter_index)]);
            train_params_[sample_index][parameter_index] = reflected;
            population_matrix_(
                static_cast<Eigen::Index>(parameter_index),
                static_cast<Eigen::Index>(sample_index)) = reflected;
        }
    }

    population_ready_ = true;
}

void CMAES::RebuildStrategyParameters() {
    const float dimension = static_cast<float>(NumParams);
    const Eigen::Index elite_count =
        static_cast<Eigen::Index>(num_last_best_retain_);

    weights_.resize(elite_count);
    for (Eigen::Index i = 0; i < elite_count; ++i) {
        weights_[i] =
            std::log(static_cast<float>(num_last_best_retain_) + 0.5F) -
            std::log(static_cast<float>(i) + 1.0F);
    }
    weights_ /= weights_.sum();

    mu_eff_ = 1.0F / weights_.squaredNorm();
    c_c_ =
        (4.0F + mu_eff_ / dimension) /
        (dimension + 4.0F + 2.0F * mu_eff_ / dimension);
    c_sigma_ =
        (mu_eff_ + 2.0F) /
        (dimension + mu_eff_ + 5.0F);
    c_1_ =
        2.0F /
        (std::pow(dimension + 1.3F, 2.0F) + mu_eff_);
    c_mu_ = std::min(
        1.0F - c_1_,
        2.0F * (mu_eff_ - 2.0F + 1.0F / mu_eff_) /
            (std::pow(dimension + 2.0F, 2.0F) + mu_eff_));
    damping_sigma_ =
        1.0F +
        2.0F * std::max(
            0.0F,
            std::sqrt((mu_eff_ - 1.0F) / (dimension + 1.0F)) - 1.0F) +
        c_sigma_;
    damping_sigma_ *= sigma_damping_scale_;
    expected_norm_ =
        std::sqrt(dimension) *
        (1.0F - 1.0F / (4.0F * dimension) +
         1.0F / (21.0F * dimension * dimension));
}

void CMAES::UpdateScoreboard() {
    for (std::size_t i = 0; i < NumInstances; ++i) {
        const float loss = train_losses_[i];
        if (!std::isfinite(loss)) {
            continue;
        }

        if (scoreboards_.size() == num_scoreboards_ &&
            loss >= std::get<0>(scoreboards_.back())) {
            continue;
        }

        const auto insertion_point = std::lower_bound(
            scoreboards_.begin(), scoreboards_.end(), loss,
            [](const ScoreboardEntry& entry, const float candidate_loss) {
                return std::get<0>(entry) < candidate_loss;
            });

        scoreboards_.insert(
            insertion_point,
            ScoreboardEntry{loss, train_params_[i]});

        if (scoreboards_.size() > num_scoreboards_) {
            scoreboards_.pop_back();
        }
    }
}

void CMAES::UpdateEigendecomposition() {
    covariance_ =
        (0.5F * (covariance_ + covariance_.transpose())).eval();

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> solver;
    float jitter = std::max(
        1.0e-12F,
        covariance_.diagonal().cwiseAbs().maxCoeff() * 1.0e-8F);

    bool succeeded = false;
    for (int attempt = 0; attempt < 4; ++attempt) {
        solver.compute(covariance_);
        if (solver.info() == Eigen::Success &&
            solver.eigenvalues().allFinite() &&
            solver.eigenvectors().allFinite()) {
            succeeded = true;
            break;
        }
        covariance_.diagonal().array() += jitter;
        jitter *= 10.0F;
    }

    if (!succeeded) {
        throw std::runtime_error(
            "Eigen decomposition of the CMA-ES covariance matrix failed.");
    }

    Eigen::VectorXf eigenvalues = solver.eigenvalues();
    const float maximum_eigenvalue =
        std::max(kMinimumEigenvalue, eigenvalues.maxCoeff());
    const float eigenvalue_floor = std::max(
        kMinimumEigenvalue,
        maximum_eigenvalue / kMaximumConditionNumber);
    eigenvalues = eigenvalues.cwiseMax(eigenvalue_floor);

    eigenvectors_ = solver.eigenvectors();
    sqrt_eigenvalues_ = eigenvalues.array().sqrt().matrix();

    covariance_ =
        eigenvectors_ * eigenvalues.asDiagonal() * eigenvectors_.transpose();
    covariance_ =
        (0.5F * (covariance_ + covariance_.transpose())).eval();
}

float CMAES::ReflectToRange(const float value) const noexcept {
    if (!std::isfinite(value)) {
        return (min_value_ + max_value_) * 0.5F;
    }

    const double minimum = static_cast<double>(min_value_);
    const double maximum = static_cast<double>(max_value_);
    const double width = maximum - minimum;
    const double period = 2.0 * width;

    double shifted = std::fmod(static_cast<double>(value) - minimum, period);
    if (shifted < 0.0) {
        shifted += period;
    }

    double reflected = 0.0;
    if (shifted <= width) {
        reflected = minimum + shifted;
    } else {
        reflected = maximum - (shifted - width);
    }

    return std::clamp(
        static_cast<float>(reflected),
        min_value_,
        max_value_);
}

} // namespace eigen_cmaes
