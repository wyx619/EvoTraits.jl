# 单变量连续模型

[English](continuous.md) · [文档目录](README_zh.md) · [工作流](workflows_zh.md)

| 模型 | 拟合函数 | 假设 |
| --- | --- | --- |
| BM1 | `fit_bm1` | 单一布朗扩散速率 |
| BMM | `fit_bmm` | regime 特异扩散速率 |
| OU1 | `fit_ou1` | 单一 OU 最适值 |
| OUM | `fit_oum` | regime 特异最适值 |
| OUMV / OUMA / OUMVA | `fit_oumv` / `fit_ouma` / `fit_oumva` | 扩散 / 吸引 / 两者随 regime 变化 |
| EB / EBM | `fit_eb` / `fit_ebm` | 随时间变化的速率 / regime 特异 EB |

输入为与树对齐的性状向量；regime 模型还需分支映射。固定参数似然函数如 `ou1_LL`、`oum_LL`。

```julia
fit = fit_ou1(tree, y; rough = 1000, polish = 60)
fit.loglik, fit.aic, fit.converged
asr = estim_node(tree, y, fit)
```

OU1/OUM 默认根均值 `:regime`、根协方差 `:fixed`，也支持均值 `:stationary` 和协方差 `:random`。公开 OUMV/OUMA/OUMVA 接口使用 `:regime + :fixed`。根假设影响似然与重建；解释 regime 最适值前检查 `mean_diagnostics`。详见[重建](reconstruction_zh.md)和 [API 约定](api_zh.md)。

## OU 模型之间究竟改变了什么

单变量 OU 过程可写为：

```math
dY = \alpha_r (\theta_r - Y)\,dt + \sqrt{\sigma_r^2}\,dW
```

当前 regime `r` 由映射枝段决定。

| 模型 | 吸引速率 α | 扩散方差速率 σ² | 最适值 θ |
| --- | --- | --- | --- |
| OU1 | 全局共享 | 全局共享 | 一个 |
| OUM | 全局共享 | 全局共享 | 每个 regime 独立 |
| OUMV | 全局共享 | 每个 regime 独立 | 每个 regime 独立 |
| OUMA | 每个 regime 独立 | 全局共享 | 每个 regime 独立 |
| OUMVA | 每个 regime 独立 | 每个 regime 独立 | 每个 regime 独立 |

`sigma2` 是扩散方差速率，不是其平方根。`alpha` 的单位为时间倒数，半衰期为 `log(2)/alpha`。`theta` 与性状同单位，对数性状的 θ 可以为负。

## 拟合带映射的模型

```julia
oum = fit_oum(tree, y, sim;
    rough = 1000, polish = 100, rel_tol = 1e-6,
    root_mean_mode = :regime, root_cov_mode = :fixed)
oumva = fit_oumva(tree, y, sim;
    rough = 2000, polish = 500, upper_bound = 10.0, rel_tol = 1e-6)
oumva.theta_regimes
oumva.alpha_regimes
oumva.sigma2
oumva.regime_names
```

`tree`、`y`、`sim` 须按 [SIMMAP 指南](simmap_zh.md)保持一致。五种单变量 OU 拟合均支持 `n_starts`，用于在内置结构化候选之外追加随机起点。默认 `n_starts=0`，仅使用内置候选；设置 `random_seed` 可复现随机起点。

`rough` 控制每个起点的粗搜索函数评估上限，`polish` 默认控制 L-BFGS 精调迭代上限。默认预算（粗搜／精调）为 OU1 `300/60`、OUM `500/100`、OUMV 和 OUMA `600/100`、OUMVA `800/100`。

五种拟合都支持 `upper_bound`。传入一个大于模型下界的有限数值，可同时限制各 regime 的 `alpha` 和 `sigma2`，不限制 `theta` 或观测误差，也不影响固定参数似然。传入上界或启用 `error=:nuisance` 时，`polish` 按有界 L-BFGS 的目标函数评估次数计数，不含数值差分探测。默认 `nothing` 保留 OU1 的内置上界（分别为 `exp(5)` 和 `exp(7)`）；其余单变量 OU 模型默认没有固定上界。

## 根均值与根协方差是两件事

| 模型 | 根均值选项 | 根协方差选项 |
| --- | --- | --- |
| OU1 / OUM | `:regime`、`:stationary` | `:fixed`、`:random` |
| OUMV / OUMA / OUMVA | `:regime` | `:fixed` |

`:regime` 将根均值设为根 regime 的最适值；`:stationary` 使用归一化的 regime 设计权重。`:fixed` 不添加根过程方差，`:random` 添加平稳根方差。当前不提供独立估计 theta0 的模式，不应继续使用已移除的 `:free_theta0` 等旧名称。

固定参数似然、拟合与 ASR 应采用相同根设定。更换根假设可能同时改变似然与祖先重建值。

## 末端观测误差

BM1、BMM、EB、EBM 和五种单变量 OU 模型均默认 `error=:NA`，不添加观测误差。设置 `error=:nuisance` 后，各物种的观测误差相互独立，但共享一个待估计的标准差。额外方差只加在观测协方差矩阵的对角线上，不改变枝上的演化过程，也不随 regime 改变。

```julia
fit = fit_bm1(tree, y; error=:nuisance)
fit.nuisance, fit.nuisance_variance
replayed = bm1_LL(tree, y, fit.sigma2; nuisance=fit.nuisance)
asr = estim_node(tree, y, fit)
```

`fit.nuisance` 与性状单位相同，未启用时为 `nothing`；`fit.nuisance_variance` 是误差方差，未启用时为零。只要估计了误差，AIC 就多计一个参数，即使估计值恰好为零。相应的 `*_LL` 通过 `nuisance` 接收固定的误差标准差。重建使用带噪声的观测推断潜在 tip 性状。

[模型比较](workflows_zh.md)可在候选的 `kwargs` 中传入 `error=:nuisance`。用 BM 基线检验环境效应时应统一误差假设；[`fit_t_env`](environment_shifts_zh.md) 仍通过 `error=missing` 估计公共误差。末端枝较短时，观测误差可能与真实演化变化混淆。

## 如何读取结果

| 字段 | 含义 |
| --- | --- |
| `loglik`、`aic`、`nparams` | 似然、AIC、拟合参数数量 |
| `success`、`converged` | 结果有效性与优化收敛，应同时检查 |
| `iterations`、`f_calls` | 优化器计数，不能相互等同或直接代表耗时 |
| `theta_regimes` | 多 regime 结果的最适值 |
| `alpha`、`alpha_regimes` | 共享或各 regime 的吸引速率 |
| `sigma2` | 按模型返回共享速率或速率向量 |
| `mean_diagnostics` | 均值设计的秩与条件数 |
| `root_mean_mode`、`root_cov_mode` | 实际使用的根假设 |

单 regime 结果用 `theta` 保存最适值。`mean_diagnostics` 包含 `rank`、`ncoefficients`、`singular_values`、`identifiable`、`condition_number`。

当长枝的 `alpha * length` 很大时，过程会失去祖先状态记忆，相似重建值符合数学预期。结合最适值、枝长和可识别性诊断判断。

## BM 与 EB 的假设

BM1 为单一扩散速率；BMM 允许不同 regime 具有不同速率。EB 的扩散速率随根以来的时间指数变化；负时间系数表示演化过程中扩散减慢。EBM 进一步引入 regime 结构。

比较模型时必须保持观测一致。原始高度转为 ln(height) 会改变响应尺度和似然，不能把原始高度 AIC 与对数高度 AIC 当作仅更换模型来比较。参见[工作流](workflows_zh.md)、[拟合诊断](fitting_zh.md)及[映射 OU 示例](examples/03_continuous.jl)。
