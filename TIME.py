import torch
import torch.nn as nn
import torch.nn.functional as F

class TaylorInspiredMixedEffectModel(nn.Module):
    def __init__(self, input_dim, embedding_dim, embedding_dim1, embedding_dim2, dropout_rate, output_dim, num_groups):
        super().__init__()
        self.linear_part = nn.Linear(input_dim, embedding_dim, bias=False)
        self.mlp_part = nn.Sequential(
            nn.Linear(input_dim, embedding_dim1),
            nn.GELU(),
            nn.Linear(embedding_dim1, embedding_dim),
        )
        self.random_effects = nn.Embedding(num_groups, embedding_dim)
        self.residual_bias = nn.Parameter(torch.randn(embedding_dim) * 0.01)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim2, output_dim),
        )
        self.weight1 = nn.Linear(input_dim, 1)
        self.weight2 = nn.Linear(input_dim, 1)

    def forward(self, x, group_id):
        # 提取线性与非线性部分
        linear_output = self.linear_part(x)
        nonlinear_output = self.mlp_part(x)
        random_effect = self.random_effects(group_id)

        # 动态计算权重
        x0 = torch.mean(x, dim=0, keepdim=True)  # 中心点
        delta_x = x - x0
        w_linear = torch.norm(delta_x, p=1, dim=1, keepdim=True)  # 一阶权重
        w_nonlinear = torch.norm(delta_x, p=2, dim=1, keepdim=True)  # 二阶权重
        # w_linear = self.weight1(x)
        # w_nonlinear = self.weight2(x)
        weights = F.softmax(torch.cat([w_linear, w_nonlinear], dim=1), dim=1)

        # 组合输出
        output = (
            weights[:, 0:1] * linear_output +
            weights[:, 1:2] * nonlinear_output +
            self.residual_bias +
            random_effect
        )

        # 分类层
        output = self.classifier(output)
        return output


class TaylorInspiredMixedEffectModel1(nn.Module):
    def __init__(self, input_dim, embedding_dim, embedding_dim1, embedding_dim2, dropout_rate, output_dim):
        super().__init__()
        self.linear_part = nn.Linear(input_dim, embedding_dim, bias=False)
        self.mlp_part = nn.Sequential(
            nn.Linear(input_dim, embedding_dim1),
            nn.GELU(),
            nn.Linear(embedding_dim1, embedding_dim),
        )
        self.random_effects = nn.Linear(2, embedding_dim)
        nn.init.xavier_uniform_(self.random_effects.weight)
        self.residual_bias = nn.Parameter(torch.randn(embedding_dim) * 0.01)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(embedding_dim2, output_dim),
        )
        self.weight1 = nn.Linear(input_dim, 1)
        self.weight2 = nn.Linear(input_dim, 1)

    def forward(self, x, group_id):
        # 提取线性与非线性部分
        linear_output = self.linear_part(x)
        nonlinear_output = self.mlp_part(x)
        random_effect = self.random_effects(group_id)

        # 动态计算权重
        x0 = torch.mean(x, dim=0, keepdim=True)  # 中心点
        delta_x = x - x0
        w_linear = torch.norm(delta_x, p=1, dim=1, keepdim=True)  # 一阶权重
        w_nonlinear = torch.norm(delta_x, p=2, dim=1, keepdim=True)  # 二阶权重
        # w_linear = self.weight1(x)
        # w_nonlinear = self.weight2(x)
        weights = F.softmax(torch.cat([w_linear, w_nonlinear], dim=1), dim=1)

        # 组合输出
        output = (
            weights[:, 0:1] * linear_output +
            weights[:, 1:2] * nonlinear_output +
            self.residual_bias +
            random_effect
        )

        # 分类层
        output = self.classifier(output)
        return output