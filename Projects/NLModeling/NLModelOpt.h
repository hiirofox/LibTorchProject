#pragma once

#include "OptInterface.h"
#include "torch/torch.h"
#include "TensorFloat.h"

class NLMDDspParams :public DDspParams<TensorFloat>
{
private:
	using Sample = TensorFloat;
	NLModelParams<TensorFloat> params;
public:
	const NLModelParams<Sample>& GetParamsInstance() const
	{
		return params;
	}
	void Init() override
	{
		params.Init();
	}
	void SetParamsMark(int mode)override {};
	void ParamsToOptSpace(std::vector<Sample>& optvec) override
	{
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

class NLMDDspEngine :public DDspEngine<TensorFloat>
{
private:
	std::vector<float> inputBuf;
	std::vector<float> targetBuf;
	std::vector<float> tmpl, tmpr;
	NLModelProcessor<TensorFloat> proc;
	int numSamples = 0;
public:
	void Init() override
	{
		std::string root = "D:/Projects/c++/TestLibTorch/Projects/NLModeling/tests/";
		WavReader wr;
		wr.OpenWAV(root + "input.wav");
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
	TensorFloat ComputeLoss(const DDspParams<TensorFloat>& params) override
	{
		const NLMDDspParams& p = static_cast<const NLMDDspParams&>(params);
		const NLModelParams<TensorFloat>& p2 = p.GetParamsInstance();

		Reset();

		TensorFloat loss = 0.0;
		for (int i = 0; i < numSamples; ++i)
		{
			TensorFloat in = inputBuf[i];
			TensorFloat tg = targetBuf[i];
			TensorFloat out = proc.ProcessSample(in, p2);
			loss += torch::square(tg - out);
		}
		return loss;
	}
};

class NLMOptimizer
{
private:
	NLMDDspEngine ddsp;
public:

};