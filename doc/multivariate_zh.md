# 多变量模型

[English](multivariate.md) · [文档目录](README_zh.md) · [SIMMAP](simmap_zh.md)

多变量矩阵每行对应一个树 tip，每列对应一个性状。可用模型包括 `fit_mvbm1`、`fit_mvbmm`、`fit_mveb`、`fit_mvou1`、`fit_mvoum`、`fit_mvoumv`、`fit_mvouma`、`fit_mvoumva` 和 `fit_mvoubm`。

```julia
# tree 和 sim 必须来自同一张 SIMMAP
X = align_traits_to_tree(tree, traits;
    taxon_col = :taxon, trait_cols = [:lnH, :lnVD])
fit = fit_mvoumva(tree, X, sim;
    trait_names = ["lnH", "lnVD"], A_decomp = :diagonal)
fit.loglik, fit.aic, fit.converged
```

OUM 家族使用分支 regime 映射。OUMV 允许扩散随 regime 变化，OUMA 允许吸引随 regime 变化，OUMVA 允许两者变化。OU1/OUM 根选项见[连续模型](continuous_zh.md)；多变量 OUMV/OUMA/OUMVA 使用 regime 根均值和固定根协方差。

`fit_mvoubm` 将 OU 响应性状的最适值建模为 BM 预测变量的函数；`kY` 指定前几列为响应。候选模型比较见[工作流](workflows_zh.md)。

## 输入维度与部分缺失

输入为 `ntips × p` 矩阵，每列一个性状。性状名称、参数矩阵和后续 ASR 必须采用相同列顺序。部分缺失用 `NaN`，每个保留 tip 和每个性状列至少有一个观测；无穷值不合法。

```julia
X = align_traits_to_tree(tree, traits;
    taxon_col = :taxon, trait_cols = [:lnH, :lnVD])
@assert size(X, 1) == tree.ntips
@assert size(X, 2) == 2
```

多变量 DataFrame 拟合包装器从第一列 taxon 后选择数值列。需要精确控制性状列时，先显式对齐，再传入矩阵。

## A、Σ 与 θ

OU 均值过程为 `dY = A * (theta_r - Y) dt + noise`。`A` 描述吸引及性状间均值耦合，`Sigma` 是扩散协方差速率。

```math
d\mathbf{Y} = A\,(\boldsymbol{\theta}_r - \mathbf{Y})\,dt + \Sigma^{1/2}\,d\mathbf{W}
```

| 模型 | A | Σ | θ |
| --- | --- | --- | --- |
| mvOU1 | 共享 | 共享 | 一个向量 |
| mvOUM | 共享 | 共享 | 各 regime 独立 |
| mvOUMV | 共享 | 各 regime 独立 | 各 regime 独立 |
| mvOUMA | 各 regime 独立 | 共享 | 各 regime 独立 |
| mvOUMVA | 各 regime 独立 | 各 regime 独立 | 各 regime 独立 |

OU 结果的 `A` 和 `Sigma` 为三维分块数组：共享参数只有一块，独立参数每个 regime 一块。`theta` 的**行为 regime、列为性状**。BM 结果使用小写 `sigma`。

```julia
fit.A[:, :, 1]
fit.Sigma[:, :, 1]
fit.theta
fit.trait_names
fit.regime_names
```

## 吸引矩阵参数化

| `A_decomp` | 含义 |
| --- | --- |
| `:cholesky` | 对称正定吸引矩阵（默认） |
| `:diagonal` | 正值对角吸引速率 |
| `:upper` / `:lower` | 上／下三角吸引矩阵，对角线为正，另一侧严格为零 |
| `:schur` | 两性状 Schur 参数化，允许非对称吸引矩阵 |
| `:decomposable_positive` | 正实特征谱的可分解一般矩阵 |

对角 `A` 移除了均值耦合；三角 `A` 则允许单向耦合。第 `i` 行第 `j` 列对应性状 `j` 对性状 `i` 漂移的影响。以两个性状为例，`:upper` 允许第 2 个性状影响第 1 个，`:lower` 则相反。每个三角矩阵有 `p*(p+1)/2` 个自由参数，不限制 `Sigma` 的非对角项。更改性状单位会改变矩阵元素，解释结果时须交代尺度。

### SIMMAP 上的 Schur 拟合

对于两个性状，`:schur` 允许 `A` 的两个非对角元素不同，并要求特征值的实部为正。与默认参数化比较时，使用相同的数据、树、SIMMAP 和根设置：

```julia
symmetric = fit_mvoum(tree, X, sim)
schur = fit_mvoum(tree, X, sim; A_decomp = :schur)
aic_table(:symmetric => symmetric, :schur => schur)
```

`mvOUM`、`mvOUMV`、`mvOUMA` 和 `mvOUMVA` 在使用 `A_decomp = :schur` 时自动缓存枝段转移矩阵。只要相应的 `A` 不变，长度完全相同的枝段就可以复用转移矩阵；若 `A` 随 regime 变化，则按 regime 分别缓存。只改变 `Sigma` 时，转移矩阵和均值设计可以复用，但仍需重新计算扩散协方差。缓存不改变候选起点、优化预算或收敛判定。

## 优化预算

直接调用多变量 OU 拟合函数时，使用 `rough` 和 `polish`，替代原来的 `max_iterations` 和 `polish_iterations`。两阶段模式下，两者分别限制每个起点的 SBPLX 粗搜目标函数评估次数和 L-BFGS 精调迭代步数。

| 模型 | 默认 `rough` | 默认 `polish` |
| --- | --- | --- |
| mvOU1 | 400 | 100 |
| mvOUM | 300 | 100 |
| mvOUMV / mvOUMA | 500 | 100 |
| mvOUMVA | 700 | 100 |
| mvOUBM | 300 | 300 |

使用单阶段优化器时（如 mvOU1 默认的 `:L_BFGS`），`rough` 是该优化器的预算，`polish` 不生效。普通 OU 模型在两阶段模式下可用 `n_starts` 添加随机起点，用 `random_seed` 复现。BM、EB 和时间转换模型仍使用 `max_iterations`。

```julia
fit = fit_mvoumva(tree, X, sim; A_decomp=:upper, rough=2000, polish=500)
```

OU1/OUM 的根组合见[单变量指南](continuous_zh.md)。OUMV/OUMA/OUMVA 提供 `:regime + :fixed`。进行受控比较时须保持根设置、参数化与性状尺度一致。

这些 OU 模型的零长度枝两端共享同一个潜在性状向量，不添加过程噪声。可使用不同性状的互补观测。若经零长度枝连通的节点重复观测同一性状，或观测经零长度枝直接约束固定根，联合密度奇异，程序会抛出 `ArgumentError`。

## OU 响应与 BM 预测性状：mvOUBM

`fit_mvoubm` 将前 `kY` 列作为 OU 响应 Y，其余列作为 BM 预测性状 X。响应最适值通过 `B` 依赖于预测性状，并含 regime 截距。因此列顺序是模型定义的一部分。

```julia
# 第一列为响应，第二列为 BM 预测性状。
coupled = fit_mvoubm(tree, X, sim;
    kY = 1, A_decomp = :diagonal, rough = 300, polish = 300,
    trait_names = ["response", "predictor"])
coupled.B
coupled.vX0
coupled.theta
```

该函数有专门的根处理与参数化，不继承普通 OU 的 `root_mean_mode` / `root_cov_mode` 控制。其吸引矩阵选项包括 `:decomposable_real` 和 `:upper` / `:lower`；也兼容原来的 `:upper_triangular` / `:lower_triangular` 写法。

参见[可执行多变量示例](examples/04_multivariate.jl)与[拟合诊断](fitting_zh.md)。
