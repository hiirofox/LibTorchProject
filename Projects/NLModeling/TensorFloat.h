#pragma once

#include "torch/torch.h"

class TensorFloat : public torch::Tensor
{
public:
    TensorFloat()
        : torch::Tensor(torch::tensor(0.0f))
    {
    }

    TensorFloat(float value)
        : torch::Tensor(torch::tensor(value))
    {
    }

    TensorFloat(double value)
        : torch::Tensor(
            torch::tensor(static_cast<float>(value)))
    {
    }

    TensorFloat(int value)
        : torch::Tensor(
            torch::tensor(static_cast<float>(value)))
    {
    }

    // 不要 explicit，允许Torch运算结果自动转回来
    TensorFloat(torch::Tensor value)
        : torch::Tensor(std::move(value))
    {
    }

    TensorFloat& operator=(torch::Tensor value)
    {
        static_cast<torch::Tensor&>(*this) =
            std::move(value);

        return *this;
    }

    TensorFloat& operator=(float value)
    {
        if (defined())
        {
            *this = torch::full(
                {},
                value,
                options());
        }
        else
        {
            *this = torch::tensor(value);
        }

        return *this;
    }

    TensorFloat& operator=(double value)
    {
        return operator=(static_cast<float>(value));
    }

    TensorFloat& operator=(int value)
    {
        return operator=(static_cast<float>(value));
    }

    // 明确表示离开梯度图，只用于读取结果/调试
    float Value() const
    {
        return item<float>();
    }
};
