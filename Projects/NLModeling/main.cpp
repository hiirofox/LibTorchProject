#include <torch/torch.h>

#include "wavfile.h"
#include "NLModel.h"
#include "NLModelOpt.h"

int RunAdam()
{
	std::cout
		<< "continue [0]\n"
		<< "restart train [1]\n";

	int choice = 1;
	std::cin >> choice;

	try
	{
		NLMOptimizer opt;
		opt.Optimize(10000, choice == 0);
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << std::endl;
		return 1;
	}
	return 0;
}

int RunCMAES()
{
	try
	{
		NLM_CMAES_Optimizer optimizer;
		optimizer.Optimize(10000);
	}
	catch (const std::exception& error)
	{
		std::cerr << error.what() << std::endl;
		return 1;
	}
	return 0;
}

int main()
{
	return RunAdam();
	//return RunCMAES();
}
