#include <torch/torch.h>

#include "NiceNlmDdspRefCode.h"

int RunAdam()
{
	std::cout
		<< "continue [0]\n"
		<< "restart train [1]\n";

	int choice = 1;
	std::cin >> choice;

	try
	{
		nice_nlm_ddsp::NlmOptimizer opt;
		opt.Optimize(10000, choice == 0);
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
}
