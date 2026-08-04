#pragma once

#include <torch/torch.h>

#include "NLModel.h"
#include "wavfile.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace nice_nlm_ddsp
{
	constexpr int64_t kBootSize = 128;
	constexpr int64_t kWindowSize = 1024;
	constexpr int64_t kHopSize = kWindowSize / 2;
	constexpr int64_t kSpectrumBins = kWindowSize / 2;
	constexpr int64_t kParamsPerLayer =
		FilterStages * 2 + 1 + 5 + 3;
	constexpr int64_t kNumParams = NLMLayers * kParamsPerLayer;

	// Glue only: NLModel.h requires scalar construction/assignment, while every
	// signal value held here may actually have shape [Batch].  All DSP equations
	// remain exclusively in NLModel.h.
	class BatchTensor : public torch::Tensor
	{
	public:
		BatchTensor()
			: torch::Tensor(torch::tensor(0.0f))
		{
		}

		BatchTensor(float value)
			: torch::Tensor(torch::tensor(value))
		{
		}

		BatchTensor(double value)
			: BatchTensor(static_cast<float>(value))
		{
		}

		BatchTensor(int value)
			: BatchTensor(static_cast<float>(value))
		{
		}

		BatchTensor(torch::Tensor value)
			: torch::Tensor(std::move(value))
		{
		}

		BatchTensor& operator=(torch::Tensor value)
		{
			static_cast<torch::Tensor&>(*this) = std::move(value);
			return *this;
		}

		BatchTensor& operator=(float value)
		{
			*this = torch::tensor(value, options());
			return *this;
		}

		BatchTensor& operator=(double value)
		{
			return operator=(static_cast<float>(value));
		}

		BatchTensor& operator=(int value)
		{
			return operator=(static_cast<float>(value));
		}
	};

	using BatchNlmParams = NLModelParams<BatchTensor>;
	using BatchNlmProcessor = NLModelProcessor<BatchTensor>;

	struct TrainOptions
	{
		double learningRate = 0.01;
		int learningRateUpdateInterval = 10;
		double targetBestRate = 0.25;
		double learningRateChangeRate = 0.02;
		int basinRollbackPatience = 50;
		int graphWorkerCount = 1;
		std::string dataDirectory =
			"tests/";
	};

	// The optimizer owns one [Layers, ParamsPerLayer] leaf instead of 68 scalar
	// leaves.  Decode only adapts packed storage to NLModel.h's parameter shape.
	class PackedParameters
	{
	public:
		static torch::Tensor MakeInitialOptTensor()
		{
			auto result = torch::zeros(
				{ NLMLayers, kParamsPerLayer },
				torch::TensorOptions().dtype(torch::kFloat32));
			auto values = result.accessor<float, 2>();
			const float halfGain = std::atanh(0.5f);
			for (int layer = 0; layer < NLMLayers; ++layer)
			{
				values[layer][8] = halfGain;
				values[layer][10] = 1.0f;
				values[layer][12] = 1.0f;
				values[layer][15] = halfGain;
				values[layer][16] = halfGain;
			}
			return result;
		}

		static BatchNlmParams Decode(const torch::Tensor& opt)
		{
			if (opt.dim() != 2 ||
				opt.size(0) != NLMLayers ||
				opt.size(1) != kParamsPerLayer)
			{
				throw std::invalid_argument(
					"Packed NLM parameters must have shape [4, 17]");
			}

			const torch::Tensor bounded = torch::tanh(opt);
			BatchNlmParams result;
			for (int layer = 0; layer < NLMLayers; ++layer)
			{
				const torch::Tensor rawRow = opt.select(0, layer);
				const torch::Tensor boundedRow = bounded.select(0, layer);
				auto& p = result.params[layer];
				for (int stage = 0; stage < FilterStages; ++stage)
				{
					p.k[stage] = boundedRow.select(0, stage);
					p.gf[stage] = boundedRow.select(
						0,
						FilterStages + stage);
				}
				p.gfx = boundedRow.select(0, 8) * 2.0;
				p.a1 = rawRow.select(0, 9);
				p.a2 = rawRow.select(0, 10);
				p.a3 = rawRow.select(0, 11);
				p.b1 = rawRow.select(0, 12);
				p.b2 = rawRow.select(0, 13);
				p.gdry = boundedRow.select(0, 14) * 64.0;
				p.gnlin = boundedRow.select(0, 15) * 2.0;
				p.gnlout = boundedRow.select(0, 16) * 2.0;
			}
			return result;
		}

		static torch::Tensor FromPhysicalValues(
			const std::vector<float>& physical)
		{
			if (physical.size() != static_cast<std::size_t>(kNumParams))
				throw std::invalid_argument("Invalid NLM physical parameter count");

			std::vector<float> opt(physical.size());
			for (int layer = 0; layer < NLMLayers; ++layer)
			{
				const int base = layer * static_cast<int>(kParamsPerLayer);
				for (int stage = 0; stage < FilterStages; ++stage)
				{
					opt[base + stage] = SafeAtanh(physical[base + stage]);
					opt[base + FilterStages + stage] =
						SafeAtanh(physical[base + FilterStages + stage]);
				}
				opt[base + 8] = SafeAtanh(physical[base + 8] / 2.0f);
				for (int index = 9; index <= 13; ++index)
					opt[base + index] = physical[base + index];
				opt[base + 14] = SafeAtanh(physical[base + 14] / 64.0f);
				opt[base + 15] = SafeAtanh(physical[base + 15] / 2.0f);
				opt[base + 16] = SafeAtanh(physical[base + 16] / 2.0f);
			}

			return torch::from_blob(
				opt.data(),
				{ NLMLayers, kParamsPerLayer },
				torch::TensorOptions().dtype(torch::kFloat32)).clone();
		}

		static std::vector<float> ToPhysicalValues(
			const BatchNlmParams& params)
		{
			std::vector<torch::Tensor> scalars;
			scalars.reserve(static_cast<std::size_t>(kNumParams));
			for (const auto& p : params.params)
			{
				for (const auto& value : p.k)
					scalars.emplace_back(value);
				for (const auto& value : p.gf)
					scalars.emplace_back(value);
				scalars.emplace_back(p.gfx);
				scalars.emplace_back(p.a1);
				scalars.emplace_back(p.a2);
				scalars.emplace_back(p.a3);
				scalars.emplace_back(p.b1);
				scalars.emplace_back(p.b2);
				scalars.emplace_back(p.gdry);
				scalars.emplace_back(p.gnlin);
				scalars.emplace_back(p.gnlout);
			}

			const torch::Tensor flat = torch::stack(scalars)
				.detach()
				.to(torch::kCPU)
				.contiguous();
			const auto values = flat.accessor<float, 1>();
			std::vector<float> result(static_cast<std::size_t>(flat.numel()));
			for (int64_t index = 0; index < flat.numel(); ++index)
				result[static_cast<std::size_t>(index)] = values[index];
			return result;
		}

	private:
		static float SafeAtanh(float value)
		{
			return std::atanh(std::clamp(value, -0.999999f, 0.999999f));
		}
	};

	class AudioBlockDataset
	{
	public:
		void Load(const std::string& directory)
		{
			std::uint32_t inputRate = 0;
			std::uint32_t targetRate = 0;
			inputHost_ = ReadMonoWav(directory + "input.wav", inputRate);
			std::vector<float> targetHost =
				ReadMonoWav(directory + "target.wav", targetRate);

			if (inputRate != targetRate)
				throw std::runtime_error("Input and target sample rates differ");
			if (inputHost_.size() != targetHost.size())
				throw std::runtime_error("Input and target lengths differ");
			if (inputHost_.size() <
				static_cast<std::size_t>(kBootSize + kWindowSize))
			{
				throw std::runtime_error("Audio is shorter than one loss block");
			}

			sampleRate_ = static_cast<float>(inputRate);
			blockCount_ = 1 + static_cast<int>(
				(inputHost_.size() - kBootSize - kWindowSize) /
				kHopSize);

			const auto options =
				torch::TensorOptions().dtype(torch::kFloat32);
			input_ = torch::from_blob(
				inputHost_.data(),
				{ static_cast<int64_t>(inputHost_.size()) },
				options).clone();
			const torch::Tensor target = torch::from_blob(
				targetHost.data(),
				{ static_cast<int64_t>(targetHost.size()) },
				options).clone();

			const double pi = std::acos(-1.0);
			window_ = 0.5 - 0.5 * torch::cos(
				torch::arange(kWindowSize, options) *
				(2.0 * pi / static_cast<double>(kWindowSize)));
			fadeIn_ = 0.5 - 0.5 * torch::cos(
				torch::arange(kBootSize, options) *
				(pi / static_cast<double>(kBootSize - 1)));

			torch::NoGradGuard noGrad;
			const torch::Tensor targetFrames = target
				.narrow(0, kBootSize, target.size(0) - kBootSize)
				.unfold(0, kWindowSize, kHopSize)
				.narrow(0, 0, blockCount_);
			const torch::Tensor targetSpectrum =
				torch::fft::rfft(targetFrames * window_);
			targetPower_ = torch::abs(targetSpectrum)
				.square()
				.narrow(1, 0, kSpectrumBins)
				.contiguous();
			targetPower_.select(1, 0).zero_();
		}

		int GetBlockCount() const
		{
			return blockCount_;
		}

		const torch::Tensor& GetWindow() const
		{
			return window_;
		}

		const std::vector<float>& GetInputHost() const
		{
			return inputHost_;
		}

		float GetSampleRate() const
		{
			return sampleRate_;
		}

		// [Boot + Window, Batch].  Batch is represented by Tensor shape, not
		// by multiple Processor instances or multiple autograd graphs.
		torch::Tensor GatherInputBatch(
			const std::vector<int>& blockIndices) const
		{
			if (blockIndices.empty())
				throw std::invalid_argument("Loss batch cannot be empty");
			std::vector<torch::Tensor> blocks;
			blocks.reserve(blockIndices.size());
			for (const int blockIndex : blockIndices)
			{
				ValidateBlockIndex(blockIndex);
				const int64_t start =
					kBootSize + blockIndex * kHopSize;
				const torch::Tensor boot = input_.narrow(
					0,
					start - kBootSize,
					kBootSize) * fadeIn_;
				const torch::Tensor body = input_.narrow(
					0,
					start,
					kWindowSize);
				blocks.push_back(torch::cat({ boot, body }, 0));
			}
			return torch::stack(blocks, 1);
		}

		torch::Tensor GatherTargetPower(
			const std::vector<int>& blockIndices) const
		{
			std::vector<int64_t> indices;
			indices.reserve(blockIndices.size());
			for (const int blockIndex : blockIndices)
			{
				ValidateBlockIndex(blockIndex);
				indices.push_back(blockIndex);
			}
			const torch::Tensor indexTensor = torch::tensor(
				indices,
				torch::TensorOptions().dtype(torch::kInt64));
			return targetPower_.index_select(0, indexTensor);
		}

	private:
		static std::vector<float> ReadMonoWav(
			const std::string& path,
			std::uint32_t& sampleRate)
		{
			WavReader reader;
			if (!reader.OpenWAV(path))
				throw std::runtime_error("Could not open WAV: " + path);
			sampleRate = reader.GetSampleRate();
			const std::size_t sampleCount =
				static_cast<std::size_t>(reader.GetNumSamples());
			std::vector<float> left(sampleCount);
			std::vector<float> right(sampleCount);
			const int samplesRead = reader.ReadBlock(
				left.data(),
				right.data(),
				static_cast<int>(sampleCount));
			if (samplesRead != static_cast<int>(sampleCount))
				throw std::runtime_error("Incomplete WAV read: " + path);
			return left;
		}

		void ValidateBlockIndex(int blockIndex) const
		{
			if (blockIndex < 0 || blockIndex >= blockCount_)
				throw std::out_of_range("Loss block index is out of range");
		}

		std::vector<float> inputHost_;
		torch::Tensor input_;
		torch::Tensor targetPower_;
		torch::Tensor window_;
		torch::Tensor fadeIn_;
		int blockCount_ = 0;
		float sampleRate_ = 0.0f;
	};

	class BatchLossEngine
	{
	public:
		explicit BatchLossEngine(const AudioBlockDataset& dataset)
			: dataset_(dataset)
		{
		}

		torch::Tensor ComputeLoss(
			const BatchNlmParams& params,
			const std::vector<int>& blockIndices) const
		{
			const torch::Tensor input =
				dataset_.GatherInputBatch(blockIndices);
			BatchNlmProcessor processor;
			std::vector<torch::Tensor> output;
			output.reserve(static_cast<std::size_t>(kWindowSize));

			for (int64_t time = 0;
				time < kBootSize + kWindowSize;
				++time)
			{
				BatchTensor sample(input.select(0, time));
				const BatchTensor generated =
					processor.ProcessSample(sample, params);
				if (time >= kBootSize)
				{
					output.emplace_back(
						static_cast<const torch::Tensor&>(generated));
				}
			}

			const torch::Tensor generated =
				torch::stack(output, 1) *
				dataset_.GetWindow().unsqueeze(0);
			const torch::Tensor spectrum = torch::fft::rfft(generated);
			const torch::Tensor generatedPower = torch::abs(spectrum)
				.square()
				.narrow(1, 0, kSpectrumBins);
			const torch::Tensor difference =
				generatedPower - dataset_.GatherTargetPower(blockIndices);
			return difference.square().sum() /
				(static_cast<double>(blockIndices.size()) * kWindowSize);
		}

	private:
		const AudioBlockDataset& dataset_;
	};

	class NlmOptimizer
	{
	public:
		explicit NlmOptimizer(TrainOptions options = {})
			: options_(std::move(options))
		{
		}

		void Optimize(int numIterations, bool continueTraining)
		{
			if (numIterations <= 0 ||
				options_.learningRate <= 0.0 ||
				options_.learningRateUpdateInterval <= 0 ||
				options_.targetBestRate < 0.0 ||
				options_.targetBestRate > 1.0 ||
				options_.learningRateChangeRate <= 0.0 ||
				options_.learningRateChangeRate >= 1.0 ||
				options_.basinRollbackPatience <= 0 ||
				options_.graphWorkerCount <= 0)
			{
				throw std::invalid_argument("Invalid training configuration");
			}

			const unsigned int hardwareThreads =
				std::thread::hardware_concurrency();
			dataset_.Load(options_.dataDirectory);
			BatchLossEngine lossEngine(dataset_);
			std::vector<int> allBlockIndices(
				static_cast<std::size_t>(dataset_.GetBlockCount()));
			std::iota(
				allBlockIndices.begin(),
				allBlockIndices.end(),
				0);
			const int graphWorkerCount = std::min(
				options_.graphWorkerCount,
				dataset_.GetBlockCount());
			const int availableThreads = static_cast<int>(
				hardwareThreads == 0 ? 1 : hardwareThreads);
			const int intraOpThreads = std::max(
				1,
				availableThreads / graphWorkerCount);
			torch::set_num_threads(intraOpThreads);

			std::vector<std::vector<int>> lossBlockGroups(
				static_cast<std::size_t>(graphWorkerCount));
			for (std::size_t index = 0;
				index < allBlockIndices.size();
				++index)
			{
				lossBlockGroups[index % lossBlockGroups.size()]
					.push_back(allBlockIndices[index]);
			}

			float bestLoss = std::numeric_limits<float>::infinity();
			torch::Tensor optParams;
			if (continueTraining)
				std::tie(optParams, bestLoss) = LoadCheckpoint();
			else
				optParams = PackedParameters::MakeInitialOptTensor();
			optParams.set_requires_grad(true);
			torch::Tensor bestOptParams = optParams.detach().clone();

			std::vector<torch::Tensor> adamParams{ optParams };
			torch::optim::Adam optimizer(
				adamParams,
				torch::optim::AdamOptions(options_.learningRate));
			double currentLearningRate = options_.learningRate;
			int bestUpdatesInInterval = 0;
			int stepsSinceBest = 0;

			std::cout << std::fixed << std::setprecision(5);
			std::cout
				<< "full-batch tensor training: blocks="
				<< dataset_.GetBlockCount()
				<< ", graph workers=" << graphWorkerCount
				<< ", intra-op threads=" << torch::get_num_threads()
				<< ", lr=" << currentLearningRate
				<< ", lr interval="
				<< options_.learningRateUpdateInterval
				<< ", target best rate=" << options_.targetBestRate
				<< ", rollback patience="
				<< options_.basinRollbackPatience
				<< std::endl;

			for (int iteration = 1;
				iteration <= numIterations;
				++iteration)
			{
				optimizer.zero_grad();
				float lossValue = 0.0f;
				using GraphResult = std::pair<float, torch::Tensor>;
				std::vector<std::future<GraphResult>> graphJobs;
				graphJobs.reserve(lossBlockGroups.size());

				for (std::size_t groupIndex = 0;
					groupIndex < lossBlockGroups.size();
					++groupIndex)
				{
					graphJobs.emplace_back(std::async(
						std::launch::async,
						[&lossEngine,
						 &optParams,
						 &lossBlockGroups,
						 groupIndex,
						 totalBlockCount = allBlockIndices.size()]()
						{
							torch::AutoGradMode enableGrad(true);
							const auto& blockGroup =
								lossBlockGroups[groupIndex];
							torch::Tensor localOptParams =
								optParams.detach().clone();
							localOptParams.set_requires_grad(true);
							const BatchNlmParams physical =
								PackedParameters::Decode(localOptParams);
							const double groupWeight =
								static_cast<double>(blockGroup.size()) /
								static_cast<double>(totalBlockCount);
							const torch::Tensor weightedLoss =
								lossEngine.ComputeLoss(
									physical,
									blockGroup) * groupWeight;
							const float weightedLossValue =
								weightedLoss.item<float>();
							weightedLoss.backward();
							return GraphResult{
								weightedLossValue,
								localOptParams.grad().detach()
							};
						}));
				}

				torch::Tensor accumulatedGradient =
					torch::zeros_like(optParams);
				for (auto& graphJob : graphJobs)
				{
					GraphResult result = graphJob.get();
					lossValue += result.first;
					accumulatedGradient.add_(result.second);
				}
				optParams.mutable_grad() =
					std::move(accumulatedGradient);

				std::cout
					<< "iteration " << iteration
					<< ", full loss = " << lossValue
					<< std::endl;

				if (lossValue < bestLoss)
				{
					bestLoss = lossValue;
					++bestUpdatesInInterval;
					stepsSinceBest = 0;
					{
						torch::NoGradGuard noGrad;
						bestOptParams.copy_(optParams);
					}
					SaveCheckpoint(optParams, bestLoss);
				}
				else
				{
					++stepsSinceBest;
				}

				optimizer.step();

				if (iteration %
					options_.learningRateUpdateInterval == 0)
				{
					const double targetBestUpdates =
						options_.learningRateUpdateInterval *
						options_.targetBestRate;
					const double previousLearningRate =
						currentLearningRate;

					if (bestUpdatesInInterval < targetBestUpdates)
					{
						currentLearningRate *=
							1.0 - options_.learningRateChangeRate;
					}
					else if (bestUpdatesInInterval > targetBestUpdates)
					{
						currentLearningRate *=
							1.0 + options_.learningRateChangeRate;
					}

					for (auto& group : optimizer.param_groups())
					{
						auto& adamOptions =
							static_cast<torch::optim::AdamOptions&>(
								group.options());
						adamOptions.lr(currentLearningRate);
					}

					std::cout
						<< "lr update: best updates="
						<< bestUpdatesInInterval
						<< "/" << options_.learningRateUpdateInterval
						<< ", target=" << targetBestUpdates
						<< ", lr " << previousLearningRate
						<< " -> " << currentLearningRate
						<< std::endl;
					bestUpdatesInInterval = 0;
				}

				if (stepsSinceBest >= options_.basinRollbackPatience)
				{
					{
						torch::NoGradGuard noGrad;
						optParams.copy_(bestOptParams);
					}
					optimizer.state().clear();
					optimizer.zero_grad();
					stepsSinceBest = 0;
					bestUpdatesInInterval = 0;
					std::cout
						<< "rollback to best basin, best loss = "
						<< bestLoss
						<< ", lr = " << currentLearningRate
						<< std::endl;
				}
			}
		}

	private:
		std::tuple<torch::Tensor, float> LoadCheckpoint() const
		{
			const std::string path =
				options_.dataDirectory + "best_params.txt";
			std::ifstream file(path);
			if (!file.is_open())
				throw std::runtime_error("Could not open checkpoint: " + path);
			std::string format;
			float bestLoss = 0.0f;
			int numParams = 0;
			file >> format >> bestLoss >> numParams;
			if (format != "NLM_PARAMS_V1" || numParams != kNumParams)
				throw std::runtime_error("Invalid checkpoint: " + path);
			std::vector<float> physical(static_cast<std::size_t>(numParams));
			for (float& value : physical)
			{
				if (!(file >> value))
					throw std::runtime_error("Incomplete checkpoint: " + path);
			}
			std::cout
				<< "continued from " << path
				<< ", best full loss = " << bestLoss
				<< std::endl;
			return {
				PackedParameters::FromPhysicalValues(physical),
				bestLoss
			};
		}

		void SaveCheckpoint(
			const torch::Tensor& optParams,
			float loss) const
		{
			torch::NoGradGuard noGrad;
			const BatchNlmParams physical =
				PackedParameters::Decode(optParams);
			const std::vector<float> values =
				PackedParameters::ToPhysicalValues(physical);
			const std::string paramsPath =
				options_.dataDirectory + "best_params.txt";
			std::ofstream file(paramsPath, std::ios::trunc);
			if (!file.is_open())
				throw std::runtime_error(
					"Could not write checkpoint: " + paramsPath);
			file
				<< "NLM_PARAMS_V1\n"
				<< std::setprecision(
					std::numeric_limits<float>::max_digits10)
				<< loss << '\n'
				<< values.size() << '\n';
			for (const float value : values)
				file << value << '\n';
			file.close();

			const NLModelParams<float> realtime =
				ToRealtimeParams(values);
			NLModelProcessor<float> renderer;
			std::vector<float> output(dataset_.GetInputHost().size());
			for (std::size_t index = 0; index < output.size(); ++index)
			{
				output[index] = renderer.ProcessSample(
					dataset_.GetInputHost()[index],
					realtime);
			}
			const std::string wavPath =
				options_.dataDirectory + "best_output.wav";
			WavWriter writer;
			writer.CreateWAV(wavPath, dataset_.GetSampleRate());
			writer.WriteBlock(
				output.data(),
				output.data(),
				static_cast<int>(output.size()));
			writer.Close();
			std::cout
				<< "saved full-loss checkpoint, loss = "
				<< loss << std::endl;
		}

		static NLModelParams<float> ToRealtimeParams(
			const std::vector<float>& values)
		{
			NLModelParams<float> result;
			std::size_t index = 0;
			for (auto& p : result.params)
			{
				for (float& value : p.k)
					value = values[index++];
				for (float& value : p.gf)
					value = values[index++];
				p.gfx = values[index++];
				p.a1 = values[index++];
				p.a2 = values[index++];
				p.a3 = values[index++];
				p.b1 = values[index++];
				p.b2 = values[index++];
				p.gdry = values[index++];
				p.gnlin = values[index++];
				p.gnlout = values[index++];
			}
			return result;
		}

		TrainOptions options_;
		AudioBlockDataset dataset_;
	};
}
