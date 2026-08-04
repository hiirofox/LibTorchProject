#pragma once

#include <vector>
#include <algorithm>

constexpr static int FilterStages = 4;
constexpr static int NLMLayers = 4;
namespace Math
{
	using namespace torch;
	using namespace std;
}

template <typename Sample>
struct NLModelCellParams
{
	//filter params
	Sample k[FilterStages];
	Sample gf[FilterStages];
	Sample gfx;
	//nonlinear params
	Sample a1, a2, a3, b1, b2;
	//gain params
	Sample gdry, gnlin, gnlout;

	static int GetNumParams()
	{
		const int numParams = FilterStages * 2 + 1 + 5 + 3;
		return numParams;
	}

	void Init()//Direct Output
	{
		for (auto& v : k)v = 0;
		for (auto& v : gf)v = 0;
		gfx = 1.0;
		a1 = 0.0, a2 = 1.0, a3 = 0.0;
		b1 = 1.0, b2 = 0.0;
		gnlin = 1.0;
		gnlout = 1.0;
		gdry = 0.0;
	}
};

template <typename Sample>
struct NLModelCellProcessor
{
	Sample z[FilterStages];
	void Init()
	{
		for (auto& v : z)v = 0.0;
	}

	template <int layer>
	inline std::tuple<Sample, Sample> ProcessLattice(Sample x, const NLModelCellParams<Sample>& p)
	{
		if constexpr (layer >= FilterStages) return { x,x * p.gfx };
		else
		{
			Sample z0 = z[layer];
			Sample a = z0 * p.k[layer] + x;
			auto [nextz, out] = ProcessLattice<layer + 1>(a, p);
			z[layer] = nextz;
			Sample y = a * -p.k[layer] + z0;
			return { y, out + y * p.gf[layer] };
		}
	}

	inline Sample Nonlinear(Sample x, const NLModelCellParams<Sample>& p)
	{
		Sample absx = Math::abs(x);
		Sample num = x * (x * (x + p.a1) + p.a2) + p.a3;
		Sample x2 = absx * absx;
		Sample den = p.b1 * x2 + p.b2 * x2 * absx + 1.0;
		return num / den;
	}

	inline Sample ProcessSample(Sample x, const NLModelCellParams<Sample>& p)
	{
		auto [nextz, out] = ProcessLattice<0>(x, p);
		Sample nlo = Nonlinear(out * p.gnlin, p);
		return x * p.gdry + nlo * p.gnlout;
	}
};

template<typename Sample>
struct NLModelParams
{
	std::array<NLModelCellParams<Sample>, NLMLayers> params;
	void Init()
	{
		for (auto& v : params)v.Init();
	}
	static int GetNumParams()
	{
		return NLModelCellParams<Sample>::GetNumParams() * NLMLayers;
	}
};

template<typename Sample>
struct NLModelProcessor
{
	std::array<NLModelCellProcessor<Sample>, NLMLayers> cellprocs;
	NLModelProcessor()
	{
		Init();
	}
	void Init()
	{
		for (auto& v : cellprocs) v.Init();
	}
	inline Sample ProcessSample(Sample x, const NLModelParams<Sample>& p)
	{
		for (int i = 0; i < NLMLayers; ++i)
			x = cellprocs[i].ProcessSample(x, p.params[i]);
		return x;
	}
};

namespace NLModelingUtils
{
	template <typename Sample>
	static void FFT(std::vector<Sample>& re, std::vector<Sample>& im, int numSamples, int inv)
	{
		for (int i = 1, j = 0; i < numSamples; ++i) {
			int bit = numSamples >> 1;
			while (j & bit) {
				j ^= bit;
				bit >>= 1;
			}
			j ^= bit;
			if (i < j) {
				Sample temp;
				temp = re[i];
				re[i] = re[j];
				re[j] = temp;
				temp = im[i];
				im[i] = im[j];
				im[j] = temp;
			}
		}
		for (int len = 2; len <= numSamples; len <<= 1) {
			Sample angle = (inv ? 2.0f : -2.0f)
				* (Sample)M_PI / (Sample)len;
			Sample wLenRe = Math::cos(angle);
			Sample wLenIm = Math::sin(angle);
			for (int i = 0; i < numSamples; i += len) {
				Sample wRe = 1.0f;
				Sample wIm = 0.0f;
				for (int j = 0; j < len / 2; ++j) {
					int even = i + j;
					int odd = i + j + len / 2;
					Sample oddRe = re[odd] * wRe - im[odd] * wIm;
					Sample oddIm = re[odd] * wIm + im[odd] * wRe;
					Sample evenRe = re[even];
					Sample evenIm = im[even];
					re[even] = evenRe + oddRe;
					im[even] = evenIm + oddIm;
					re[odd] = evenRe - oddRe;
					im[odd] = evenIm - oddIm;
					Sample nextWRe = wRe * wLenRe - wIm * wLenIm;
					Sample nextWIm = wRe * wLenIm + wIm * wLenRe;
					wRe = nextWRe;
					wIm = nextWIm;
				}
			}
		}
		if (inv) {
			for (int i = 0; i < numSamples; ++i) {
				re[i] /= (Sample)numSamples;
				im[i] /= (Sample)numSamples;
			}
		}
	}
}