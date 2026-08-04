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
#include <exception>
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
	constexpr static int BootSize = 128;
	constexpr static int WindowSize = 1024;
	constexpr static int HopSize = WindowSize / 2;

	std::vector<float> inputBuf;
	std::vector<float> targetBuf;
	std::vector<float> tmpl, tmpr;
	std::array<float, WindowSize> window;

	int numSamples = 0;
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

		for (int i = 0; i < WindowSize; ++i)
		{
			window[i] = 0.5 - 0.5 * cos((double)i * 2.0 * M_PI / WindowSize);
		}

		Reset();
	}
	void Reset() override
	{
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
	void FFTInterface(std::vector<Sample>& re, std::vector<Sample>& im, int numSamples, int inv) const
	{
		NLModelingUtils::FFT<Sample>(re, im, numSamples, inv);//本地实现，可换成torch的
	}

	int GetRealLossBlockCount() const
	{
		return (numSamples - WindowSize - BootSize) / HopSize + 1;
	}
	int GetLossBlockCount() const override
	{
		return 15;
	}
	Sample ComputeBlockLoss(
		const DDspParams<Sample>& params,
		int blockIndex) const override
	{
		const NLMDDspParamsT<Sample>& p =
			static_cast<const NLMDDspParamsT<Sample>&>(params);
		const NLModelParams<Sample>& p2 = p.GetParamsInstance();

		int startIdx = (float)blockIndex / GetLossBlockCount() * GetRealLossBlockCount() * HopSize + BootSize;

		NLModelProcessor<Sample> proc{};//以HopSize来断图，实现并行化
		std::vector<Sample>yre, yim;
		std::vector<Sample>tre, tim;
		yre.resize(WindowSize);
		yim.resize(WindowSize);
		tre.resize(WindowSize);
		tim.resize(WindowSize);
		Sample blockLoss = 0;
		for (int j = 0; j < BootSize; ++j)
		{
			const float fadein = 0.5 - 0.5 * Math::cos(
				3.14159265358979323 * j / (BootSize - 1));
			int idx = startIdx - BootSize + j;
			Sample x = inputBuf[idx] * fadein;
			proc.ProcessSample(x, p2);
		}
		for (int j = 0; j < WindowSize; ++j)
		{
			Sample x = inputBuf[startIdx + j];
			Sample y = proc.ProcessSample(x, p2) * window[j];
			yre[j] = y;
			yim[j] = 0;
			tre[j] = targetBuf[startIdx + j] * window[j];
			tim[j] = 0;
		}
		FFTInterface(yre, yim, WindowSize, false);
		FFTInterface(tre, tim, WindowSize, false);
		for (int j = 0; j < WindowSize / 2; ++j)
		{
			Sample magy = yre[j] * yre[j] + yim[j] * yim[j];
			Sample magt = tre[j] * tre[j] + tim[j] * tim[j];
			if (j == 0)magt = 0.0;
			Sample d = magy - magt;
			blockLoss += d * d;
		}
		return blockLoss / WindowSize;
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

		// Block-level parallelism is the useful level for this scalar-tensor
		// workload.  Prevent each tiny ATen operation from creating another
		// nested team of worker threads.
		torch::set_num_threads(1);

		ddsp.Init();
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

		adamParams.clear();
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

		const int numLossBlocks = ddsp.GetLossBlockCount();
		if (numLossBlocks <= 0)
			throw std::runtime_error("No complete loss blocks are available");

		const unsigned int hardwareThreads =
			std::thread::hardware_concurrency();
		const int numWorkers = std::min(
			numLossBlocks,
			static_cast<int>(hardwareThreads == 0 ? 1 : hardwareThreads));

		std::cout
			<< "loss blocks = " << numLossBlocks
			<< ", worker threads = " << numWorkers
			<< std::endl;

		for (int iteration = 0; iteration < numIterations; ++iteration)
		{
			optimizer.zero_grad();

			std::atomic<int> nextBlock{ 0 };
			std::atomic<bool> cancelWorkers{ false };
			std::vector<float> blockLossValues(
				static_cast<std::size_t>(numLossBlocks),
				0.0f);
			std::vector<std::exception_ptr> workerErrors(
				static_cast<std::size_t>(numWorkers));
			std::vector<std::thread> workers;
			workers.reserve(static_cast<std::size_t>(numWorkers));

			for (int workerIndex = 0;
				workerIndex < numWorkers;
				++workerIndex)
			{
				workers.emplace_back([&, workerIndex]()
					{
						torch::AutoGradMode enableGrad(true);
						NLMDDspParams localParams;

						try
						{
							while (!cancelWorkers.load(
								std::memory_order_relaxed))
							{
								const int blockIndex = nextBlock.fetch_add(
									1,
									std::memory_order_relaxed);
								if (blockIndex >= numLossBlocks)
									break;

								// Each block gets its own differentiable parameter
								// transform graph.  Only the Adam leaf tensors in
								// optvec are shared between workers.
								localParams.OptSpaceToParams(optvec);
								TensorFloat blockLoss =
									ddsp.ComputeBlockLoss(
										localParams,
										blockIndex)
									/ static_cast<float>(numLossBlocks);

								blockLossValues[blockIndex] =
									blockLoss.Value();
								blockLoss.backward();
							}
						}
						catch (...)
						{
							workerErrors[workerIndex] =
								std::current_exception();
							cancelWorkers.store(
								true,
								std::memory_order_relaxed);
						}
					});
			}

			for (auto& worker : workers)
				worker.join();

			for (const auto& error : workerErrors)
			{
				if (error)
					std::rethrow_exception(error);
			}

			float lossValue = 0.0f;
			for (const float blockLossValue : blockLossValues)
				lossValue += blockLossValue;

			std::cout
				<< "iteration " << iteration + 1
				<< ", loss = " << lossValue
				<< std::endl;

			if (lossValue < bestLoss)
			{
				bestLoss = lossValue;
				{
					torch::NoGradGuard noGrad;
					params.OptSpaceToParams(optvec);
					SaveWavAndParams(params, bestLoss);
				}
			}

			optimizer.step();
		}
	}

};
