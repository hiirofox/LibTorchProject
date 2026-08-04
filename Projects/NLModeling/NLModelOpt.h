#pragma once

#include "OptInterface.h"
#include "NLModel.h"
#include "wavfile.h"
#include "torch/torch.h"
#include "TensorFloat.h"
#include "eigen_cmaes.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace NLModeling
{
	inline const std::string root =
		"D:/Projects/c++/TestLibTorch/Projects/NLModeling/tests/";
	inline const std::string bestParamsFile = "best_params.txt";
	inline const std::string bestWavFile = "best_output.wav";


}

template<typename Sample>
class NLMDDspParamsT :public DDspParams<Sample>
{
private:
	NLModelParams<Sample> params;

	static float ToFloat(const Sample& value)
	{
		if constexpr (std::is_same_v<Sample, TensorFloat>)
			return value.Value();
		else
			return static_cast<float>(value);
	}
public:
	const NLModelParams<Sample>& GetParamsInstance() const
	{
		return params;
	}
	NLModelParams<float> GetFloatParamsInstance() const
	{
		NLModelParams<float> result;
		for (int i = 0; i < NLMLayers; ++i)
		{
			const auto& source = params.params[i];
			auto& target = result.params[i];
			for (int j = 0; j < FilterStages; ++j)
				target.k[j] = ToFloat(source.k[j]);
			for (int j = 0; j < FilterStages; ++j)
				target.gf[j] = ToFloat(source.gf[j]);
			target.gfx = ToFloat(source.gfx);
			target.a1 = ToFloat(source.a1);
			target.a2 = ToFloat(source.a2);
			target.a3 = ToFloat(source.a3);
			target.b1 = ToFloat(source.b1);
			target.b2 = ToFloat(source.b2);
			target.gdry = ToFloat(source.gdry);
			target.gnlin = ToFloat(source.gnlin);
			target.gnlout = ToFloat(source.gnlout);
		}
		return result;
	}
	void Init() override
	{
		params.Init();
	}
	void SetParamsMark(int mode)override {};
	void ParamsToOptSpace(std::vector<Sample>& optvec) override
	{
		optvec.resize(params.GetNumParams());
		int idx = 0.0;
		for (int i = 0; i < NLMLayers; ++i)
		{
			auto& p = params.params[i];
			for (int j = 0; j < FilterStages; ++j) optvec[idx++] = Math::atanh(p.k[j]);
			for (int j = 0; j < FilterStages; ++j) optvec[idx++] = Math::atanh(p.gf[j]);
			optvec[idx++] = Math::atanh(p.gfx / 2.0);
			optvec[idx++] = p.a1;
			optvec[idx++] = p.a2;
			optvec[idx++] = p.a3;
			optvec[idx++] = p.b1;
			optvec[idx++] = p.b2;
			optvec[idx++] = Math::atanh(p.gdry / 64.0);
			optvec[idx++] = Math::atanh(p.gnlin / 2.0);
			optvec[idx++] = Math::atanh(p.gnlout / 2.0);
		}
	}
	void OptSpaceToParams(std::vector<Sample>& optvec) override
	{
		int idx = 0.0;
		for (int i = 0; i < NLMLayers; ++i)
		{
			auto& p = params.params[i];
			for (int j = 0; j < FilterStages; ++j)  p.k[j] = Math::tanh(optvec[idx++]);
			for (int j = 0; j < FilterStages; ++j)  p.gf[j] = Math::tanh(optvec[idx++]);
			p.gfx = Math::tanh(optvec[idx++]) * 2.0;
			p.a1 = optvec[idx++];
			p.a2 = optvec[idx++];
			p.a3 = optvec[idx++];
			p.b1 = optvec[idx++];
			p.b2 = optvec[idx++];
			p.gdry = Math::tanh(optvec[idx++]) * 64.0;
			p.gnlin = Math::tanh(optvec[idx++]) * 2.0;
			p.gnlout = Math::tanh(optvec[idx++]) * 2.0;
		}
	}
	void GetParams(std::vector<Sample>& pvec) const override
	{
		pvec.resize(params.GetNumParams());
		int idx = 0.0;
		for (int i = 0; i < NLMLayers; ++i)
		{
			auto& p = params.params[i];
			for (int j = 0; j < FilterStages; ++j) pvec[idx++] = p.k[j];
			for (int j = 0; j < FilterStages; ++j) pvec[idx++] = p.gf[j];
			pvec[idx++] = p.gfx;
			pvec[idx++] = p.a1;
			pvec[idx++] = p.a2;
			pvec[idx++] = p.a3;
			pvec[idx++] = p.b1;
			pvec[idx++] = p.b2;
			pvec[idx++] = p.gdry;
			pvec[idx++] = p.gnlin;
			pvec[idx++] = p.gnlout;
		}
	}
	void SetParams(std::vector<Sample>& pvec) override
	{
		pvec.resize(params.GetNumParams());
		int idx = 0.0;
		for (int i = 0; i < NLMLayers; ++i)
		{
			auto& p = params.params[i];
			for (int j = 0; j < FilterStages; ++j)  p.k[j] = pvec[idx++];
			for (int j = 0; j < FilterStages; ++j)  p.gf[j] = pvec[idx++];
			p.gfx = pvec[idx++];
			p.a1 = pvec[idx++];
			p.a2 = pvec[idx++];
			p.a3 = pvec[idx++];
			p.b1 = pvec[idx++];
			p.b2 = pvec[idx++];
			p.gdry = pvec[idx++];
			p.gnlin = pvec[idx++];
			p.gnlout = pvec[idx++];
		}
	}
};

using NLMDDspParams = NLMDDspParamsT<TensorFloat>;

template<typename Sample>
class NLMDDspEngine :public DDspEngine<Sample>
{
private:
	std::vector<float> inputBuf;
	std::vector<float> targetBuf;
	std::vector<float> tmpl, tmpr;

	NLModelProcessor<Sample> proc;

	int numSamples = 0, start = 0;
	float sampleRate = 48000.0f;
public:
	void Init() override
	{
		std::string root = NLModeling::root;
		WavReader wr;
		wr.OpenWAV(root + "input.wav");
		sampleRate = static_cast<float>(wr.GetSampleRate());
		numSamples = wr.GetNumSamples();
		inputBuf.resize(numSamples, 0);
		targetBuf.resize(numSamples, 0);
		tmpl.resize(numSamples, 0);
		tmpr.resize(numSamples, 0);
		wr.ReadBlock(tmpl.data(), tmpr.data(), numSamples);
		for (int i = 0; i < numSamples; ++i)
		{
			inputBuf[i] = tmpl[i];//只要左声道
		}
		wr.Close();
		wr.OpenWAV(root + "target.wav");
		wr.ReadBlock(tmpl.data(), tmpr.data(), numSamples);
		for (int i = 0; i < numSamples; ++i)
		{
			targetBuf[i] = tmpl[i];//只要左声道
		}
		wr.Close();

		Reset();
	}
	void Reset() override
	{
		proc.Init();
	}
	void SetTrainingWindow(int samples, int start)
	{
		numSamples = std::min(numSamples, samples);
		this->start = start;
	}
	void RenderWav(
		const NLModelParams<float>& params,
		const std::string& path) const
	{
		NLModelProcessor<float> renderer;
		renderer.Init();

		std::vector<float> output(inputBuf.size());
		for (size_t i = 0; i < inputBuf.size(); ++i)
			output[i] = renderer.ProcessSample(inputBuf[i], params);

		WavWriter writer;
		writer.CreateWAV(path, sampleRate);
		writer.WriteBlock(
			output.data(),
			output.data(),
			static_cast<int>(output.size()));
		writer.Close();
	}
	void FFTInterface(Sample* re, Sample* im, int numSamples, int inv)
	{
		NLModelingUtils::FFT<Sample>(re, im, numSamples, inv);//本地实现，可换成torch的
	}

	Sample ComputeLoss(const DDspParams<Sample>& params) override
	{
		const NLMDDspParamsT<Sample>& p =
			static_cast<const NLMDDspParamsT<Sample>&>(params);
		const NLModelParams<Sample>& p2 = p.GetParamsInstance();

		Reset();

		Sample loss = 0.0;
		for (int i = 0; i < numSamples; ++i)
		{
			int idx = i + start;
			Sample in = inputBuf[idx];
			Sample tg = targetBuf[idx];
			Sample out = proc.ProcessSample(in, p2);
			Sample difference = tg - out;
			loss = loss + difference * difference;
		}
		return loss / numSamples * 100000.0;
	}
};

class NLMOptimizer
{
private:
	NLMDDspEngine<TensorFloat> ddsp;
	NLMDDspParams params;
	std::vector<TensorFloat> optvec;
	float bestLoss = std::numeric_limits<float>::infinity();
public:
	void ContinueTrain()
	{
		const std::string path =
			NLModeling::root + NLModeling::bestParamsFile;
		std::ifstream file(path);
		if (!file.is_open())
			throw std::runtime_error(
				"Could not open saved parameters: " + path);

		std::string format;
		int numParams = 0;
		file >> format >> bestLoss >> numParams;
		if (format != "NLM_PARAMS_V1" ||
			numParams != NLModelParams<TensorFloat>::GetNumParams())
		{
			throw std::runtime_error(
				"Invalid saved parameter file: " + path);
		}

		std::vector<TensorFloat> savedParams(numParams);
		for (auto& value : savedParams)
		{
			float scalar = 0.0f;
			if (!(file >> scalar))
				throw std::runtime_error(
					"Incomplete saved parameter file: " + path);
			value = scalar;
		}

		params.SetParams(savedParams);
		std::cout
			<< "continued from " << path
			<< ", best loss = " << bestLoss
			<< std::endl;
	}
	void SaveWavAndParams(NLMDDspParams& params, float loss)
	{
		const std::string paramsPath =
			NLModeling::root + NLModeling::bestParamsFile;
		std::vector<TensorFloat> physicalParams;
		params.GetParams(physicalParams);

		std::ofstream file(paramsPath, std::ios::trunc);
		if (!file.is_open())
			throw std::runtime_error(
				"Could not save parameters: " + paramsPath);

		file
			<< "NLM_PARAMS_V1\n"
			<< std::setprecision(
				std::numeric_limits<float>::max_digits10)
			<< loss << '\n'
			<< physicalParams.size() << '\n';
		for (const auto& value : physicalParams)
			file << value.Value() << '\n';
		file.close();

		const std::string wavPath =
			NLModeling::root + NLModeling::bestWavFile;
		ddsp.RenderWav(params.GetFloatParamsInstance(), wavPath);

		std::cout
			<< "saved best parameters and wav, loss = "
			<< loss << std::endl;
	}


	std::vector<torch::Tensor> adamParams;
	int numIterations = 0;
	void Optimize(int numIterations, bool continueTraining)
	{
		this->numIterations = numIterations;

		torch::set_num_threads(16);

		ddsp.Init();
		ddsp.SetTrainingWindow(1024, 1000);
		if (continueTraining)
		{
			ContinueTrain();
		}
		else
		{
			params.Init();
			bestLoss = std::numeric_limits<float>::infinity();
		}
		params.ParamsToOptSpace(optvec);

		adamParams.reserve(optvec.size());
		for (auto& value : optvec)
		{
			torch::Tensor leaf = value.detach().clone();
			leaf.set_requires_grad(true);
			value = leaf;
			adamParams.push_back(leaf);
		}

		torch::optim::Adam optimizer(
			adamParams,
			torch::optim::AdamOptions(0.005));

		for (int iteration = 0; iteration < numIterations; ++iteration)
		{
			optimizer.zero_grad();
			params.OptSpaceToParams(optvec);

			TensorFloat loss = ddsp.ComputeLoss(params);
			const float lossValue = loss.Value();
			std::cout
				<< "iteration " << iteration + 1
				<< ", loss = " << lossValue
				<< std::endl;

			if (lossValue < bestLoss)
			{
				bestLoss = lossValue;
				SaveWavAndParams(params, bestLoss);
			}

			loss.backward();
			optimizer.step();
		}
	}

};

class NLM_CMAES_Optimizer
{
private:
	static constexpr std::size_t NumThreads = 16;
	static constexpr std::size_t NumLossComputeInstance = 1000;
	static constexpr std::size_t NumBestInstances = 200;
	static constexpr std::size_t NumScoreboard = 10;
	static constexpr std::size_t NumModelParams =
		NLMLayers * (FilterStages * 2 + 1 + 5 + 3);
	//static constexpr int TrainingWindow = 1024;
	//static constexpr int TrainingStart = 1000;

	using CMAES = eigen_cmaes::CMAES;
	using Param = CMAES::Param;
	using Population = CMAES::Population;
	using LossArray = CMAES::LossArray;
	using Scoreboard = CMAES::Scoreboard;
	using ScoreboardEntry = CMAES::ScoreboardEntry;

	static_assert(CMAES::NumParams == NumModelParams);
	static_assert(CMAES::NumInstances == NumLossComputeInstance);

	CMAES cmaes;
	std::array<NLMDDspEngine<float>, NumThreads> ddspEngines;
	Scoreboard persistedScoreboard;

public:
	void SetSigmaDamping(float damping)
	{
		cmaes.SetSigmaDamping(damping);
	}

	void Optimize(int numIterations)
	{
		ddspEngines[0].Init();
		//ddspEngines[0].SetTrainingWindow(TrainingWindow, TrainingStart);
		for (std::size_t i = 1; i < NumThreads; ++i)
			ddspEngines[i] = ddspEngines[0];
		std::filesystem::create_directories(OutputDirectory());

		cmaes.SetNumParams(NumModelParams);
		cmaes.SetNumInstance(NumLossComputeInstance);
		cmaes.SetNumLastBestRetain(NumBestInstances);
		cmaes.SetNumScoreboard(NumScoreboard);
		cmaes.SetSigmaDamping(50.0);
		cmaes.SetValueScale(-1000.0f, 1000.0f);

		for (int iteration = 0; iteration < numIterations; ++iteration)
		{
			const Population& population = cmaes.GetTrainParams();
			LossArray losses{};
			EvaluatePopulation(population, losses);

			cmaes.InputTrainLoss(losses);
			PersistScoreboardChanges(cmaes.GetScoreboardsParam());

			const auto& scoreboard = cmaes.GetScoreboardsParam();
			std::cout
				<< "cma iteration " << iteration + 1
				<< ", best loss = " << std::get<0>(scoreboard.front())
				<< ", sigma = " << cmaes.GetSigma()
				<< std::endl;

			cmaes.Next();
		}
	}

private:
	void EvaluatePopulation(
		const Population& population,
		LossArray& losses)
	{
		std::atomic<std::size_t> nextInstance{ 0 };
		std::vector<std::thread> workers;
		workers.reserve(NumThreads);

		for (std::size_t threadIndex = 0;
			threadIndex < NumThreads;
			++threadIndex)
		{
			workers.emplace_back([&, threadIndex]()
				{
					NLMDDspParamsT<float> params;
					std::vector<float> optParams(NumModelParams);
					for (;;)
					{
						const std::size_t instance =
							nextInstance.fetch_add(1, std::memory_order_relaxed);
						if (instance >= NumLossComputeInstance)
							break;
						std::copy(
							population[instance].begin(),
							population[instance].end(),
							optParams.begin());
						params.OptSpaceToParams(optParams);
						losses[instance] =
							ddspEngines[threadIndex].ComputeLoss(params);
					}
				});
		}

		for (auto& worker : workers)
			worker.join();
	}

	static NLModelParams<float> DecodeParams(const Param& optParams)
	{
		NLMDDspParamsT<float> params;
		std::vector<float> values(optParams.begin(), optParams.end());
		params.OptSpaceToParams(values);
		return params.GetParamsInstance();
	}

	static std::array<float, NumModelParams> FlattenPhysicalParams(
		const NLModelParams<float>& params)
	{
		std::array<float, NumModelParams> values{};
		std::size_t index = 0;
		for (int layer = 0; layer < NLMLayers; ++layer)
		{
			const auto& p = params.params[layer];
			for (int stage = 0; stage < FilterStages; ++stage)
				values[index++] = p.k[stage];
			for (int stage = 0; stage < FilterStages; ++stage)
				values[index++] = p.gf[stage];
			values[index++] = p.gfx;
			values[index++] = p.a1;
			values[index++] = p.a2;
			values[index++] = p.a3;
			values[index++] = p.b1;
			values[index++] = p.b2;
			values[index++] = p.gdry;
			values[index++] = p.gnlin;
			values[index++] = p.gnlout;
		}
		return values;
	}

	void PersistScoreboardChanges(const Scoreboard& scoreboard)
	{
		for (std::size_t rank = 0; rank < scoreboard.size(); ++rank)
		{
			if (rank >= persistedScoreboard.size() ||
				persistedScoreboard[rank] != scoreboard[rank])
			{
				SaveRank(rank, scoreboard[rank]);
			}
		}
		persistedScoreboard = scoreboard;
	}

	void SaveRank(
		std::size_t rank,
		const ScoreboardEntry& entry) const
	{
		const float loss = std::get<0>(entry);
		const NLModelParams<float> params =
			DecodeParams(std::get<1>(entry));

		std::ostringstream name;
		name << "best" << std::setw(2) << std::setfill('0') << rank;
		const std::string basePath =
			OutputDirectory() + "/" + name.str();

		const auto physicalParams = FlattenPhysicalParams(params);
		std::ofstream file(basePath + ".txt", std::ios::trunc);
		file
			<< "NLM_CMAES_PARAMS_V1\n"
			<< std::setprecision(
				std::numeric_limits<float>::max_digits10)
			<< loss << '\n'
			<< physicalParams.size() << '\n';
		for (const float value : physicalParams)
			file << value << '\n';
		file.close();

		ddspEngines[0].RenderWav(params, basePath + ".wav");
	}

	static std::string OutputDirectory()
	{
		return NLModeling::root + "cmaout";
	}
};
