#include <torch/torch.h>

#include "wavfile.h"
#include "NLModel.h"
#include "NLModelOpt.h"

int main()
{
	NLMOptimizer opt;
	opt.Optimize(10);
}
