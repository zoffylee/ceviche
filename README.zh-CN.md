# ceviche

[English](README.md) | **简体中文**

支持 Automatic Differentiation（自动微分）的电磁仿真工具。本仓库提供论文 [Forward-Mode Differentiation of Maxwell's Equations](https://arxiv.org/abs/1908.10507) 的代码。

![ceviche](img/horizontal-color.png)

## ceviche 是什么？

`ceviche` 提供两种求解 Maxwell’s equations（麦克斯韦方程组）的电磁仿真方法。

- finite-difference frequency-domain（FDFD，频域有限差分法）

- finite-difference time-domain（FDTD，时域有限差分法）

两种求解器都使用 PyTorch 张量，支持前向和反向自动微分。FDFD 在 CPU 上默认使用 PARDISO 求解双精度系统，使用 SciPy 求解单精度系统，在 CUDA 上默认使用 Torch GMRES。单频 FDFD 还提供两种分块直接求解方法。FDTD 的全部计算都由 Torch 在所选设备上完成。

你可以编写代码求解电磁问题，再利用自动微分计算结果对输入参数的导数。

由此可以进行 gradient-based optimization（基于梯度的优化）和 sensitivity analysis（灵敏度分析），也可以把电磁求解器接入机器学习模型，省去手工推导导数的工作。

## 示例

[原版 NumPy/Autograd 教程](https://github.com/fancompute/workshop-invdesign)包含以下 Notebook 示例。在当前版本中使用这些示例时，需要用 Torch 运算改写目标函数。

1. [使用 ceviche 运行 FDFD 仿真](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/01_First_simulation.ipynb)
2. [mode converter（模式转换器）的逆向设计](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/02_Invdes_intro.ipynb)
3. [加入制造约束与器件参数化](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/03_Invdes_parameterization.ipynb)
4. [wavelength-division multiplexer（波分复用器）的逆向设计及进阶主题](https://nbviewer.jupyter.org/github/fancompute/workshop-invdesign/blob/master/04_Invdes_wdm_scheduling.ipynb)

`examples/*` 目录中也提供了示例。

## 安装

本地开发使用 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。在仓库根目录运行以下命令。

```sh
uv sync --locked
uv run python -c "import ceviche; print(ceviche.__version__)"
uv build
```

项目在 `pyproject.toml` 中声明依赖，在 `uv.lock` 中锁定版本，使用 `uv_build` 后端构建软件包。PyPI 和 Python 下载使用 `pyproject.toml` 中配置的 CERNET 镜像。

项目从 PyTorch 官方索引安装 PyTorch 2.14.1 的 CUDA 12.6 构建版本。在已测试的 Windows/Tesla P100 系统（驱动版本 539.41）上，eager loading（立即加载）会导致 CUDA 初始化失败。请在启动 Python 前启用 CUDA lazy loading（延迟加载）。

```powershell
$env:CUDA_MODULE_LOADING = "LAZY"
uv run python -c "import torch; print(torch.ones(1, device='cuda'))"
```

开发检查使用项目已锁定版本的 Ruff 和 ty。

```sh
uv run ruff format .
uv run ruff check .
uv run ty check
```

## 仿真与梯度

初始网格和源可以是 NumPy 数组或张量。场和 Jacobian（雅可比矩阵）均以 Torch 张量返回。可微目标函数应使用 Torch 运算。NumPy 输入默认为双精度，张量保留其数据类型和设备。创建设计张量时，可显式指定 `dtype=torch.float64`。

```python
import math

import torch

from ceviche import fdfd_ez

# Use "cuda" for the P100, after setting CUDA_MODULE_LOADING as shown above.
device = "cpu"
eps = torch.full((16, 12), 2.0, dtype=torch.float64, device=device, requires_grad=True)
source = torch.zeros_like(eps)
source[7, 5] = 1.0
simulation = fdfd_ez(2 * math.pi * 200e12, 80e-9, eps, [3, 3])
hx, hy, ez = simulation.solve(source)
loss = ez.abs().square().mean()
loss.backward()
print(eps.grad.norm().item())
```

`fdfd_hz` 返回 `(Ex, Ey, Hz)`。组装矩阵和恢复电场时，均使用 Yee 网格每条边上相邻两处相对介电常数的算术平均值。如果边上的平均值为零或非有限值，组装时会抛出 `ValueError`。有限非零的平均值直接用于计算，包括复数值。

当 Hz 和材料值采样于网格中心时，Ex 取 y 与 y+1 两点的材料平均，Ey 取 x 与 x+1 两点的材料平均，与 Hz 前向差分的位置一致。对于非均匀结构，请重新计算曾使用旧版后向平均的端口模式与参考场。

对于只有一个网格点的轴，若 Bloch phase（布洛赫相位）为 `φ`，则前向差分为 `(exp(iφ) - 1) / dL`，后向差分为 `(1 - exp(-iφ)) / dL`。在周期边界条件下（`φ = 0`），两者均为零。

`fdfd_mf_ez` 的源和场形状均为 `(2*Nsb+1, Nx, Ny)`，调制数组的形状为 `(harmonics, Nx, Ny)`。PML（perfectly matched layer，完全匹配层）宽度和 Bloch 相位均通过构造函数指定。每个仿真实例的网格形状固定，给 `eps_r` 重新赋值时会保留设计变量的计算图。

`SolverOptions(method="gmres", rtol=1e-10, maxiter=2000, restart=80)` 用于配置迭代求解。CPU 上默认对 `float64`/`complex128` 使用 PARDISO，对 `float32`/`complex64` 使用 SciPy；CUDA 上默认使用 GMRES。多数仿真可直接使用默认设置。CPU 上的 PARDISO 通过 `py-mkl-pardiso` 调用，支持实数和复数非对称线性系统。该封装只执行双精度计算，单精度输入在其内部会提升为双精度。可用 `method="scipy"` 显式选择 SciPy 参考后端，或用 `method="pardiso"` 指定 CPU 双精度求解。各求解路径均保留输入张量的数据类型，支持隐式梯度和 Jacobian-vector product（JVP，雅可比向量积）。CPU 和 CUDA 都可使用以下三种迭代方法。

- `gmres` 是一般 CUDA FDFD 系统的默认方法，使用 Jacobi preconditioning（雅可比预条件）。
- `bicgstab` 适用于一般线性系统，内存开销较低，但对某些矩阵和右端项的组合可能发生数值中断。其隐式反向和前向导数方程使用 GMRES，以更可靠地处理稀疏右端项或以基向量为右端项的情形。
- `cg` 仅适用于 Hermitian positive-definite（厄米正定）矩阵。一般 FDFD 系统并不满足这一条件。

CPU 上的 CG 和 BiCGSTAB 使用 SciPy。CUDA 迭代在 GPU 上通过 Torch 执行，并使用 Jacobi 预条件。也可通过 `solve_linear(A, b, iterative_method="bicgstab")` 调用。每次求解都会检查真实残差，检查失败时抛出错误。`maxiter` 限制迭代次数，`restart` 控制 GMRES 的基向量个数。稀疏 FDFD 求解支持一阶反向梯度和 JVP，不支持二阶导数或通过 `vmap` 批量求解。单精度计算可能需要放宽容差。

### 分块直接求解

单频 `fdfd_hz` 和 `fdfd_ez` 的标准五点差分算子可用 `solve_many` 一次求解多个输入端口。三个返回场分量的形状都与激励批次相同，均为 `(激励数, Nx, Ny)`。

```python
from ceviche import SolverOptions, fdfd_hz

options = SolverOptions(method="streamed", rtol=1e-9)
sim = fdfd_hz(omega, dL, eps_r, npml, device="cuda", solver_options=options)
ex, ey, hz = sim.solve_many(sources)
```

- `tiled` 保留局部消元系数供回代使用，每个方向至少需要 5 个网格。
- `streamed` 按 16 个分区重算局部系数，求解期间将上层分隔线的回代数据写入系统临时目录，每个方向至少需要 20 个网格。可用 `memory_fraction` 临时限制当前进程在指定 CUDA 设备上的显存分配比例。并发调用时建议保留默认值 `None`。

两种方法共用各输入端口的消元过程，保留 PML 和 Bloch 相位，逐个检查激励的残差。介电常数使用 `float64` 或 `complex128`。CPU 负责 CSR 组装、索引和残差检查，所选 Torch 设备负责稠密分块求解和场重建，使用 CUDA 时会在主机与显卡之间传输数据。这两种方法省去全网格 COO 差分矩阵及 `Dxf`、`Dxb`、`Dyf`、`Dyb` 属性，支持单激励 `solve` 和一阶隐式求导，均需显式选择。其他单频后端的 `solve_many` 按激励依次求解。

在同一网格上重复求解时，可在分块求解选项中设置 `cache_assembly=True`，每次设计更新时给 `sim.eps_r` 赋值。缓存逐点比较材料快照，仅更新变化的 Ez 对角元或受影响的 Hz 行，包括周期边界相邻行。用 `sim.grid_stats["rows_updated"]` 查看最近一次更新的行数。缓存占用额外内存，并发求解请使用独立实例。

`method="resident"` 在首次求解时从主机上传分块索引，后续五点系数、激励、消元、回代和残差检查均留在所选设备上，自动复用组装缓存。标量检查仍可触发同步。该模式按整层分配分块，显存不足时请选 `streamed`。精度、最小网格和导数支持与 `tiled` 一致。

`method="resident", share_factors=True` 让正向和伴随共用 LU 因子和边界映射。伴随求解使用共轭转置三角回代。算子改变后重新分解，可叠加 `reuse_fixed=True` 实现局部更新。

`method="resident", reuse_fixed=True` 保留各分块的 LU 因子、边界映射和舒尔补。每次比较算子快照，受影响的分块及其父级重新分解。仅改变激励时可复用全部分解。默认正向与伴随缓存独立。`sim.grid_stats` 中的 `blocks_factored` 和 `blocks_reused` 分别记录本次重新分解和复用的分块数。该选项增加常驻内存，适合局部修改。

### 增广部分分解与端口投影

在 `method="resident"` 下，`sim.project(sources, probes, direct=D)` 按输出行、输入列返回 `C A⁻¹ B − D`。省略 `direct` 时 D 为零。激励和观测行均为 `(数量, Nx, Ny)` 的非空张量，D 的形状与返回值相同。B 包含 `1j * omega` 激励系数。观测行直接乘以 Hz 或 Ez，所需的复共轭、模式权重和归一化均由调用方写入 C。选取观测行和激励列即可计算子矩阵。

[APF 方法](https://arxiv.org/abs/2205.07887) 在消元时一并更新观测行，前向跳过全场回代，检查局部右端项残差和结果有限性。检查全场残差可用 `solve_many`。默认一阶反向梯度和 JVP 通过隐式求解器重算场。改变激励或观测行时仍可使用 `reuse_fixed=True`。

启用 `share_factors=True` 后，向 `project` 传入 `gradient="local", design_mask=mask` 可仅回代覆盖材料设计区及差分邻点的子树。布尔掩膜与材料同形，冻结区域外的材料导数，对所有模式及 JVP 生效，不改变正向解。激励或观测可训练时以及计算 JVP 时使用全场隐式路径。反向后查阅 `grid_stats["gradient"]` 确认实际路径。

`gradient="augmented", group_size=32` 在共享分解上实现[分组增广求导](https://doi.org/10.1021/acsphotonics.3c00911)。以独立的左右权重支持非对称差分，每组最多包含 `group_size` 个秩一项。对 `[C; V] A⁻¹ [B, U]` 的两个交叉块直接收缩上游梯度。大面积设计区可能需要大量分组，可用 `design_mask` 指定稀疏支撑。

`gradient="rectangular"` 在同一遍消元中仅乘算和保存 `C A⁻¹ U` 与 `V A⁻¹ B`，跳过重复的正向响应与组宽平方大小的自响应块。`grid_stats` 提供分组数 `groups`、总秩 `augmentation_rank` 和自响应元素数 `self_entries`。乘法量减少不保证耗时下降。

`gradient="schur"` 保存消元后的激励和观测块，沿分隔线逐层反向传播分解形式的梯度，每层只提取原始五点模板所需的系数导数。`gradient="schur_replay"` 在反向时用上游梯度压缩观测，再重算一次各层的右端项。两种模式均需 `share_factors=True`。仅求材料梯度时无须形成全局场数组，但仍需保留数值分解并访问全部分块。掩膜仅限制返回的材料导数。

只需要前向结果的 NumPy 程序可以直接调用 `ceviche.tiled` 中的 `assemble_strips`、`tiled_solve` 和 `streamed_solve`。后两者接收按 x 主序排列、每行保留周期五点模板的规范 CSR 矩阵、形状为 `(Nx * Ny, 激励数)` 的右端项以及 `(Nx, Ny)`。矩阵与右端项均采用 `complex128`。使用这些底层函数时，调用方负责检查残差。

通过 `jacobian(fun, mode="reverse" | "forward" | "numerical")` 求得的矩阵以展平后的输出分量为行、输入分量为列。复数坐标的实部和虚部交错排列，每个复数元素占用两个实数坐标。对于标量损失，优先使用 `torch.autograd.grad` 或 `loss.backward()` 直接求梯度，无需构造完整的 Jacobian。

`fdtd(eps, dL, [px, py, pz])` 支持正实数介电常数和实数电流源。`forward(Jz=source)` 推进一个时间步，并返回包含场分量的字典。`run({"Jz": sources}, checkpoint_steps=32)` 接收形状为 `(steps, Nx, Ny, Nz)` 的源时间序列，返回最终场。Checkpointing（检查点重计算）在反向求导时按段重新计算完整状态，以减少需要保存的中间量。计算前向 JVP 时使用 `checkpoint_steps=0`。`run` 默认重置仿真，设置 `reset=False` 可从当前状态继续。调用 `initialize_fields()` 或给 `eps_r` 赋值会开始新的仿真轨迹。反向传播前应保持源张量的内容不变。在同一轨迹上多次调用反向传播时，遵循 PyTorch 的计算图生命周期规则。

长时间序列的一阶反向求导可以启用可逆反传。先在需要求导的介电常数或源张量上设置 `requires_grad=True`。

```python
sim = fdtd(eps, dL, [px, py, pz])
fields = sim.run({"Jz": sources}, reversible=True)
fields["Ez"].square().sum().backward()
```

前向计算保留最终状态及各步 PML 区域的 H 和 D。反传时逆序重建内部场，逐步对包含 PML 的原始更新式求导。重建需要额外计算。设总步数为 T、网格数为 N、受 PML 影响的网格数为 B，场历史占用 O(N + T B) 空间。稠密源序列及其所需梯度仍占用 O(T N) 空间。采用单精度或很长的序列时，建议先在较短的序列上用常规反传核对误差。

可逆模式要求 `reset=True` 且 `checkpoint_steps=0`。前向 JVP 或高阶求导请使用默认展开模式。

`adam_optimize` 使用 Torch 原生 Adam 优化器。设为 `jac=None` 时，从目标函数自动求梯度；传入可调用对象时，由该对象提供梯度；设为 `jac=True` 时，目标函数需返回 `(loss, gradient)`。指定上下界后，每次更新都将参数投影到允许范围内。回调函数在更新前接收 `(iteration, loss_history, detached_parameters)`。

`modes.get_modes` 和 `modes.insert_mode` 都通过 SciPy 在 CPU 上执行不可微的预处理，即使其余仿真在 CUDA 上运行也是如此。输入的介电常数必须已与计算图分离（detached），返回张量位于输入设备上。

`get_modes(eps_cross, omega, dL, npml)` 默认返回 `(eps_eff, profiles)`。`profiles` 的每一列是一个单位范数的模式，其本征值为 `eps_eff = (beta / k0)**2`，其中 `k0 = omega / C_0`。在 effective-index model（EIM，有效折射率模型）中，可直接将此本征值用作相对介电常数。

```python
from ceviche.modes import get_modes

eps_eff, profiles = get_modes(eps_cross, omega, dL, npml=0)
eps_region = eps_eff[0]
```

需要有效折射率 `n_eff = beta / k0` 时，传入 `return_neff=True`。`insert_mode` 返回已写入所选模式场分布的源网格。

`viz.real`、`viz.abs` 和 `utils.imarr` 会将张量从计算图中分离，并传至 CPU 以便绘图。与其他外部工具交换数据时，使用 `tensor.to_numpy` 显式转换。

## 示例与测试

`examples/` 中的脚本和四个 Notebook 均使用 Torch API。Density filter（密度滤波器）位于 `ceviche.filters`，无需安装 scikit-image 或 Angler。运行 Notebook 时，以 `examples/` 为工作目录，以便读取随示例提供的数据。要交互式运行 Python 示例，可先在项目环境中执行 `uv pip install ipykernel`，再用装有 Jupyter 扩展的 VS Code 打开 `.py` 文件，选择项目内核，从上到下点击每个 `# %%` 单元的 **Run Cell**。也可以直接用 Python 运行脚本。快速试跑时，可在参数单元中减少优化迭代次数或缩短仿真时长。

```sh
uv run ruff format --check .
uv run ruff check .
uv run ty check
uv run python -m compileall -q ceviche tests examples
uv run python -m unittest discover -s tests -v
uv build
```

测试覆盖复数稀疏运算的导数、实数和复数材料及源的梯度、PML/Bloch 边界条件、多频耦合、具有解析解的离散平面波、FDTD checkpointing、优化器、滤波器、模式和 FFT（快速傅里叶变换）。CUDA 可用时会运行相应的对比测试。在已测试的 Windows/P100 系统上，请先按上文说明设置环境变量。迁移期间使用的临时检查脚本和参考数据未纳入仓库。

### 电磁基准测试

CPU 基准测试采用 1.55 µm 真空波长。每条断言都指出所检查的场、求解器或物理量。

| 基准 | 参考值与验收判据 |
| --- | --- |
| 均匀介质中的 FDTD 平面脉冲 | 两个探针测得的传播时延与 `n Δx / c` 的偏差在 2% 以内，两个探针处波形的 L2 范数相差不超过 1%。 |
| 正入射 PML | FDFD 在面电流源两侧分别拟合入射波与反射波。反射功率和外边界场强度均须低于各自入射值的百万分之一。FDTD 脉冲的剩余能量须低于周期边界对照值的百万分之一。 |
| 直平板波导 | 芯层宽 0.48 µm、折射率为 2，包层为空气，以偶对称 TE（横电）模的色散关系为参考。通过投影 FDFD 场提取纵向传播常数。在 80、40、20 nm 三种网格上，每次步长减半后的误差至多为前一次的 35%，最细网格的相对误差须低于 0.3%。[平板波导色散关系](https://utw10817.utweb.utexas.edu/2012/AmirSPIEPW2011.pdf) |
| 功率平衡与吸收 | 入射通量应等于出射通量与介质损耗积分之和，相对容差为 `1e-8`。折射率分别为 1.5 和 1.5 − 0.04i 时，功率透射率与 Beer–Lambert 定律预测值的绝对偏差均须在 0.005 以内。 |
| FDFD 精度与后端 | 在 64 × 48 周期网格上，使用三个具有解析解的离散 Fourier 模式为所有求解器构造同一参考场。相对 L2 误差上限为：单精度 SciPy `2e-5`，双精度 SciPy 和 PARDISO `1e-10`，单精度 GMRES `4e-5`。可选 CUDA GMRES 基准还会验证双精度，其误差上限为 `1e-9`。 |

单独运行 CPU 基准测试可使用以下命令。

```sh
uv run python -m unittest discover -s tests -p test_em_benchmarks.py -k TestCPUPhysics -v
```

在 P100 上，通过 PowerShell 运行可选的 CUDA 基准测试。

```powershell
$env:CUDA_MODULE_LOADING = "LAZY"
$env:CEVICHE_TEST_CUDA = "1"
uv run python -m unittest discover -s tests -p test_em_benchmarks.py -k TestCUDAPhysics -v
```

## 致谢

如果在研究或工作中使用了本项目，请引用以下论文。

    @article{hughes2019forward,
      title={Forward-Mode Differentiation of Maxwell’s Equations},
      author={Hughes, Tyler W and Williamson, Ian AD and Minkov, Momchil and Fan, Shanhui},
      journal={ACS Photonics},
      volume={6},
      number={11},
      pages={3010--3016},
      year={2019},
      publisher={ACS Publications}
    }

项目标志由 [@nagilmer](http://nadinegilmer.com/) 设计。
