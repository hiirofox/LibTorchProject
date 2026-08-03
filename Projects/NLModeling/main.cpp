#include <torch/torch.h>

#include "wavfile.h"
#include "NLModel.h"

int main()
{
	NLModelProcessor<float> nlmp;
	NLModelProcessor<torch::Tensor> nlmptensor;
}