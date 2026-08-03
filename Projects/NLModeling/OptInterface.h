#pragma once

#include <vector>

template <typename Sample>
class DDspParams
{
public:
	virtual void Init() = 0;
	virtual void SetParamsMark(int mode) {};//这样可以分批次优化参数
	virtual void ParamsToOptSpace(std::vector<Sample>& optvec) const = 0;
	virtual void OptSpaceToParams(std::vector<Sample>& optvec) = 0;
	virtual void GetParams(std::vector<Sample>& pvec) const = 0;
	virtual void SetParams(std::vector<Sample>& pvec) = 0;
};

template <typename Sample, typename ConstSample>
class DDspEngine
{
private:
public:
	virtual void Init() = 0;
	virtual Sample ComputeLoss(const DDspParams<Sample>& params) = 0;
};