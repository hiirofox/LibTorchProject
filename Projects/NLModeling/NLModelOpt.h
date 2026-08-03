#pragma once

#include "OptInterface.h"
#include "NLModelOpt.h"
#include "torch/torch.h"

class NLMOptEngine :public DDspEngine<torch::Tensor, float>
{

};
