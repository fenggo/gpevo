![GPEvo](docs/assets/lockup-wave-light.svg)
**GPEvo** 是 USPEX-GP（基于 USPEX-9.4.4）分子晶体结构预测路径的纯 Python 实现，内置高斯过程（GP）引导的主动学习。

| 项目 | 说明 |
|---|---|
| 上游项目 | [USPEX](https://uspex-team.org)（引入GP版 `uspex-gp`） |
| 本仓库 | <https://github.com/fenggo/gpevo> |
| 许可 | MIT，见 [LICENSE](LICENSE) |

## 目录

- [功能概览](#功能概览)
- [安装](#安装)
- [快速开始](#快速开始)
- [运行与输出](#运行与输出)
  - [输出文件一览](#输出文件一览)
  - [`Individuals.traj`](#individualsla_traj)
  - [`origin`](#origin)
- [INPUT.txt 扩展选项](#inputtxt-扩展选项)
  - [GP 主动学习](#gp-主动学习)
  - [swarm 算子（可选）](#swarm-算子可选)
  - [强化学习算子/参数优化（可选）](#强化学习算子参数优化可选)
- [分析与绘图工具](#分析与绘图工具)
- [目录结构](#目录结构)
- [设计文档](#设计文档)
- [与 MATLAB 版的关系](#与-matlab-版的关系)

---

## 功能概览

- **分子晶体进化搜索（310）**：heredity / random / softmutation / permutation / latmutation / rotmutation 全部遗传算子 + 精英保留，与 MATLAB 版同一套流程；另含一个可选的 **swarm 算子**（分子感知刚体移动，见 [swarm 算子](#swarm-算子可选)）。
- **GP 主动学习**：每个结构经 `uspexkit.gp()` 预测密度/能量与不确定度；训练集**自动生长**——第一代结束时用参考方法给最优的若干个结构打标签建立数据库，之后每代按 EI（或不确定度/随机）选 top-K 打标签追加进训练集、失效模型缓存后重训、重预测，再回写适应度。
- **对称性与随机结构生成**：230 个空间群的 Wyckoff 展开，`random_cell_mol` 的 Cython 移植（`pip install .` 时自动编译）。也可在 INPUT 里设 `generator : pyxtal` 改用 PyXtal 生成随机结构（可选依赖，`pip install gpevo[pyxtal]`），见下文。
- **分子合法性检查**：`newMolCheck` 的原子对距离扫描也有 Cython 内核（`molcheck_cy.pyx`），8 分子体系约 85× 加速；扩展未编译时自动回退到纯 numpy 实现。
- **集群提交**：本地子进程与远程调度器两条路径，MPI 环境变量自动处理。
- **GP 训练集自举**：不需要预先准备 `feature_mlp.csv` / `feature.csv` / `structures.traj`，空目录（甚至不存在的目录）会在第一代结束时自动建起来。
- **GP 状态图（可选）**：在 `INPUT.txt` 写 `1 : gpplot` 后，每代评估完成会在 `results*/` 生成四面板图（`gp_gen*.png`）。默认关闭；无论开关如何，`gp_status_history.csv` 和终端 GP status 报告照常输出。
- **结果对比工具**：`compare_runs.py` 多运行目录的密度/能量分布对比，`plot_dft.py` DFT 结果绘图。

## 安装

依赖：Python ≥ 3.9，以及 numpy / scipy / networkx / spglib；编译 Cython 扩展需要一个 C 编译器（GCC 即可）。

```bash
git clone https://github.com/fenggo/gpevo.git
cd gpevo
pip install .                          # 有网络（构建隔离自动拉取 setuptools/cython）
pip install . --no-build-isolation     # 离线，用本机已有的 setuptools + Cython
```

安装后得到：

| 项目 | 名称 |
|---|---|
| 发行包（distribution） | `GPEvo` |
| 导入包 | `gpevo` |
| 命令 | `gpevo` |

```bash
python -c "import gpevo; print(gpevo.__file__)"   # 验证安装位置
```

**免安装运行**：在仓库根目录放好 `INPUT.txt` 后直接 `python gpevo.py`（会把仓库根加入 `sys.path`）。

## 快速开始

`example/` 下有一份 310 路径的样例输入（`INPUT.txt`、`MOL_1`、`MOL_2`、`POSCAR` 等），可以直接复制出来当工作目录的模板：

```bash
mkdir -p run && cp example/INPUT.txt example/MOL_* run/
cd run
gpevo                       # 等价于 python -m gpevo
```

## 运行与输出

1. 准备工作目录，放入 `INPUT.txt` 和分子模板 `MOL_1`、`MOL_2`……（310 分子晶体路径的全部输入）。
2. 在该目录执行：

```bash
gpevo                # 或 python -m gpevo
```

### 输出文件一览

| 文件/目录 | 内容 |
|---|---|
| `OUTPUT.txt` | 运行日志，含逐代 `ID Origin Composition Enthalpy Volume KPOINTS SYMMETRY` 表；GP 开启时追加 `Enthalpy(GP) UC Density(GP) UC` 四列 |
| `results1/Parameters.txt` | 启动时 `INPUT.txt` 的字节级副本（对应 MATLAB `Start.m:66` 的 `cp`）；只在新建 `results<N>` 时写一次，重启不覆盖，用来复盘该次计算最初的设置 |
| `results1/`（`results2/`…） | `gatheredPOSCARS`、`Individuals`、`Individuals.traj`、`origin`、`gp_status_history.csv`、`gp_gen*.png`（仅 `1 : gpplot` 时）、`density_predict.log` |
| `CalcFold1/`… | 每个结构的弛豫/GP 计算目录，`gp.csv` 记录每次 GP 预测 |
| `results*/<ID>/` | 某个结构走参考方法（SIESTA）打标签的工作目录；上一轮中断留下的空目录会在下次选点时自动清理 |
| `ei.log` | 每代 EI 选中的晶体 ID |

### `Individuals.traj`

`gatheredPOSCARS` 的 ASE 可读版本：每个结构算完即追加一帧，帧序与 `Individuals` 表一致（`numParallelCalcs=1` 时严格一致），第 *i* 帧就是 `Individuals` 中 ID 为 *i+1* 的那个结构。帧的 `atoms.info` 带有 `Number / generation / howCome / symg / enthalpy / density`（有 GP 预测时还有 `energy_pred / uncertainty_eng / density_gp / uncertainty`），焓同时挂为单点能量，可直接分析：

```python
from ase.io import read
frames = read("results1/Individuals.traj", index=":")
print(frames[0].info)                          # 与 Individuals 行对应的元数据
print(frames[0].get_potential_energy())        # 焓 (eV)
```

### `origin`

记录每个结构由哪个算子产生、父本是谁（`WriteOUTPUT.m` 的 `resFolder/origin`），是 `makeFigures.m` 给结构按算子着色的数据源：

```
 ID    Origin    Enthalpy   Parent-E   Parent-ID
   1   Random      -0.829    -0.829  [         0]
   2   Seeds       -1.956    [          ]
 223 keptBest      -1.988    -1.988  [       151]
```

`Enthalpy`/`Parent-E` 都是**每原子**焓（`Enthalpies(end)/sum(numIons)`）；无父本的结构（random）`Parent-ID` 为 `0` 并重复自身焓，种子结构父本信息为空，故 `Parent-E` 留空。格式与 MATLAB 版逐字节一致（含空父本时的空白列）。

## INPUT.txt 扩展选项

以下三组都是**可选扩展**，不写即以默认行为运行。推荐统一用 `value : keyword`（USPEX 的规范写法），`keyword : value` 也认；注释用 `%`、`!` 或 `#` 都可以。

### GP 主动学习

```
1         : gp            % 开关：1=启用，弛豫后追加一步 GP 评估
24        : ncpu          % GP 训练并行核数；不写则取 % numProcessors 最后一项，再缺省 8
data11_22 : data          % 训练数据目录（已有则直接用于 gp() 训练，没有则由本运行自己建）
1.8       : den           % 密度门：gp() 的 --den，同时是 CalcFitness EI 门的密度下限
0.04      : u             % 不确定度阈值（±1.96σ），超过才送 DFT
1         : f             % gp()/pred() 的特征向量类型：1=10 维（默认），2=10 维按分子平均，3=7 维
                         % （`feature` 为别名）；仅 optType 1/11/12 且 1 : gp 时生效，optType 13 固定为 1
2         : k             % 每代 EI top-K 个数
ei        : mode          % ei | random | uncertainty
2         : nboot         % 训练集为空时首批打标签的结构数（默认 2，需 ≥2）
1         : cache         % 1（默认）= pred 复用 GP 步已算出的 10 维特征；0 = 每个晶体重算
1         : explore       % 1（默认）= 完整 EI；0 = 去掉 σ·φ(Z) 项，只按提升量排序
1         : gpstart       % 从第几代开始用 GP 预测排序（默认 1）；之前仍计算 GP 预测，但用 MLP 力场值排序
gpytorch  : gpbackend     % GP 训练后端：gpytorch（默认）| sklearn（MATLAB 对拍用）
200       : gpiter        % 每次重启的 L-BFGS 最大迭代数（仅 gpytorch）
0.1       : gplr          % L-BFGS 学习率（仅 gpytorch）
0.6       : w12           % optType 12 + gp：相对能量项 (GP能量 - eref12)/factor 的权重
-28081    : eref12        % optType 12 能量基线（默认取 <data>/feature.csv 里 etot 的中位数）
```

`gpbackend` / `gpiter` / `gplr` 控制训练后端：现在**默认 GPyTorch**（`pip install gpevo[gpytorch]`）；设 `gpbackend : sklearn` 可切回 MATLAB 字符级对拍用的那一套，或在未安装 GPyTorch 时使用。GPyTorch 是**另一套模型**（LinearKernel / RBFKernel 参数化、在精确边际似然上做 L-BFGS、GaussianLikelihood 噪声），其 OUTPUT.txt 数值与 sklearn/MATLAB 对拍运行不逐字节可比，学习曲线会打印 `LOO RMSE: n/a`。scheduler 命令行已自包含（`python -m gpevo.uspexkit.cli gp ...`），不再依赖外部安装的 uspexkit。

#### `explore : 0` —— 关掉 EI 的探索项

EI = (μ − f_best)·Φ(Z) + **σ·φ(Z)**。后一项是唯一"奖励未知"的项：一个 GP 从没见过的晶体自带很宽的后验，σ·φ(Z) 可以盖过提升项，于是**预测值明明比 incumbent 还差的低质量晶体**反而排到前面，白白花掉一次昂贵的参考计算。关掉之后只剩纯粹的利用项——提升幅度 × 提升概率：

```
1.9 是观测到的 incumbent（feature.csv 里 DFT 密度的最大值）
  晶体 A: μ=1.82, σ=0.50  →  EI = −0.035 + 0.197 = 0.162   ← 竟然赢了
  晶体 B: μ=1.95, σ=0.05  →  EI =  0.042 + 0.012 = 0.054
explore : 0 后
  晶体 A: −0.035   ← 归位
  晶体 B:  0.042   ← 赢
```

代价是失去探索：训练库很久没有新区域时，σ 大的晶体不再被优先采样，模型可能收敛到一个局部区域。想保留探索就保持 `1`，或改用 `mode : uncertainty`（那本来就是纯 σ 排序，是另一回事）。`mode` 标签会打印成 `EI (no exploration)` 以示区别。

#### `gpstart : N` —— 推迟 GP 排序与主动学习

在 `1 : gp` 下，fitness 通常用 GP 预测排序（optType 1 用 `energy_gp`、optType 11 用 `density_gp`、optType 12 两者都用），EI→DFT→重训闭环每代都跑。`gpstart : N`（默认 `1`，即原有行为）让第 N 代之前继续用**力场/MLP 焓值与几何密度**排序。**但从第 1 代起每个结构仍照常计算 GP 预测**：GP 评估步照跑，数值照常写进 `gp.csv`、`density_predict.log` 和 `OUTPUT.txt` 的 `Enthalpy(GP)` / `Density(GP)` / `UC` 列，只是第 N 代前不参与排序。第 N 代前休眠的只是**主动学习闭环**：不做 EI 选点、不打 DFT 标签、不重训模型——训练库从第 N 代起才开始增长。

这道门由 `CalcFitness_310`（fitness）与 `gp_active_learning` 共用，两者不会不一致；GP 预测步本身只受 `1 : gp` 控制。它只作用于 optType 1/11/12；optType 13 的 fitness **就是** GP 残差（没有 MLP 对应物），不受影响；闭环启用后的 EI 选点逻辑也不变。

#### 重启时会重读 INPUT.txt

`Start()` 的重启分支是从 `Current_ORG.pkl` 恢复 ORG 的，以前只重解析了指纹块，所以**停机期间改的 INPUT.txt 一律不生效**（GP 的 `den`/`u`/`k`/`explore` 尤其容易被忽略）。现在重启会重新跑一遍选项解析器（`createORG_System` / `_AbinitCode` / `_Symmetry` / `_EA` / `_Molecule` / `_Fingerprint`，它们都是纯函数，只改 ORG 属性），改完的项会打印出来：

```
  INPUT.txt (re-read on restart) gpDen: 1.8 -> 1.75
  INPUT.txt (re-read on restart) gpU: 0.03 -> 0.06
```

两类属性**不会**被 INPUT.txt 覆盖，仍以 checkpoint 为准：

- **开局就定死的结构量**：`dimension` / `molecule` / `varcomp` / `optType` / `populationSize` / `numGenerations` / `numIons` / `resFolder` —— 中途改了会和 checkpoint 里已恢复的种群矛盾；
- **循环自己写回的演进量**：`latVolume`（每代由种群体积重新平均）、`firstGeneSplit*`、以及 `update_STUFF` 每代重建的 `tournament` / `fracTrans` / `howMany*` 等。

INPUT.txt 写坏了也不会让正在跑的计算挂掉：解析异常时打印一行 `Warning: INPUT.txt could not be re-read on restart`，然后把 checkpoint 原样放回去继续跑。

`cache : 1` 省掉的是每代每个晶体 1 次 ReaxFF 重优化 + 4 次 GULP（特征计算）。前提是 GP 步读的 `gulp.cif` 与 `Individuals.traj` 帧是**同一个弛豫后的结构**（`WriteIndividualsTraj` 写的就是 `s.COORDINATES`），所以复用不会换结构，只是不再重新走一遍极小化。日志会打出实际复用个数：

```
  pred: reusing the GP-step feature for 132/134 crystal(s), skipping their ReaxFF re-optimisation
```

> 若 `gp` 一行因写法问题没被读入（例如关键字被注释污染），开关会**静默**保持 0——整条 GP 链都不发生。启动时会打印告警列出有问题的行。

EI 用哪个量做采集函数，由 `optType` 决定：

| optType | 采集量 μ | σ |
|---|---|---|
| `1`（焓极小） | GP 预测能量 `energy_gp` 取负（极小化） | `uncertainty_eng` |
| `-1`（焓极大） | 同上取正（极大化） | `uncertainty_eng` |
| `12`（密度 + 相对能量） | 组合适应度 `w12*(energy_gp-eref12)/factor − density_gp` 取负（极小化） | `sqrt(σ_density² + (w12*σ_energy/factor)²)` |
| 其它（默认 11 等） | GP 预测密度 `density_gp`（极大化） | `uncertainty` |

`den`（密度门）不受此影响，始终作用在预测密度上；`u`（±1.96σ）则作用在对应采集量的 σ 上，因此 optType 1 时它的单位是能量（eV），optType 12 时是组合适应度传播后的不确定度。整代没有一个结构带可用的能量预测时（老 gp.csv 或 gp() 失败），会打印一行提示并退回密度。

开启 `1 : gp` 时，optType 1 的 **fitness** 本身也用 GP 预测焓（`CalcFitness_310` 的 `use_gp_energy`），而不是弛豫留在 `Enthalpies` 里的力场焓；optType 11 有对应的 `use_gp_density`。`Enthalpies` 保持原值，仍用于失败结构判定。

optType 12 需要特别注意：GP 的"能量"是 `feature.csv` 里的 **DFT 总能量**（ct22 约 −28081 eV），不是力场焓（约 −1132 eV），所以启用 `1 : gp` 后旧的硬编码 `0.1` 系数失去意义。现在适应度为 `w12*(energy_gp - eref12)/factor − density_gp`：`w12`（默认 0.6）与 `eref12`（默认训练集 `etot` 的中位数）均可从 INPUT 配置，EI 采集用同一套权重，主动学习改善的正是 fitness 排序的量。`uspexkit.pred()` 重训后，optType 12 的 fitness 会用新预测值重算。`1 : gp` 关闭时保持原来的力场公式。改 `w12`/`eref12` 会改变 fitness 量级，使旧 run 的 checkpoint 不可比——请开新 run。

流程：

1. **自举（第一代末）**：训练库不足 2 行时，按适应度取前 `nboot` 个结构，`uspexkit.calc()` 用参考方法（SIESTA）算它们的能量/密度，自动建起 `<homePath>/<data>/{feature_mlp.csv, feature.csv, structures.traj}`。这一代 GP 步整体跳过（无任何结构失败）。
2. **逐代生长（第二代起）**：`CalcFitness` 里按 `mode` 规则（EI / 不确定度 / 随机）取 top-`k`，再过 `u`（±1.96σ）与 `den` 两道门，选中的结构同样送参考方法打标签 → 追加进训练库。
3. **重训**：确实有新行入库才清理模型缓存——这些 pickle（`gpr_density.pkl` / `gpr_energy.pkl` / `rfr.pkl`，散落在 `CalcFold*`、`results*`、`data/` 三处）只按内核版本做戳，不清就不会因为数据变多而重训。随后 `uspexkit.pred()` 重预测并把新值回写适应度。

数据真的在长吗？看日志里这两行：

```
  GP training set has only 0 labelled row(s) in /home/feng/tnt/data_exp: seeding it with the best structures of generation 1
  GP training set: 0 -> 2 rows; dropped 3 cached model(s)
```

每代结束还会打一行学习曲线，**这一行是判断"学习到底有没有在发生"的依据**（被门挡住、一个标签都没打时是 `+0`）：

```
  GP learning curve (gen 3): rows 216 -> 220 (+4)  LOO RMSE density=0.0312 g/cm^3  energy=0.4123 eV
```

`LOO RMSE` 用帽子矩阵恒等式从已拟合模型的 Cholesky 因子直接算（Rasmussen & Williams 5.12，无需重拟合），超参是全程数据上拟合的那套，所以偏乐观一点；库超过 2000 行、找不到 uspexkit 缓存的模型、或后端为 `gpytorch` 时显示 `n/a`（帽子矩阵恒等式依赖 sklearn 的 Cholesky 因子 / `alpha_`）。

没长出来时也会说明卡在哪一道门（`No crystals above…` / `density threshold gate` / `calc failed` / `training set is still N row(s)`）。常见原因是参考方法跑不起来：标签靠 `siesta`（`mpirun`）+ `<homePath>/Specific/*.psf`，缺任一项启动时会提前告警。写 `1 : gpplot` 后每代画图 `results*/gp_gen*.png`（种群分布 / 探索地图 / 预测 vs 采用值 / 外推检查四面板），默认关闭。

> GP 内核来自 [uspexkit](https://gitee.com/fenggo/uspexkit)（源码在 `~/uspexkit`），已 vendored 到 `gpevo/uspexkit/` 并以进程内 API 方式调用；改内核只需编辑仓库内这份 `core.py`。现在默认后端是 GPyTorch；设 `gpbackend : sklearn` 可切回 MATLAB 字符级对拍用的那一套。GPyTorch 的核参数化与优化器都不同，数值不可直接比较，学习曲线打印 `LOO RMSE: n/a`。scheduler 命令行已自包含（`python -m gpevo.uspexkit.cli gp ...`），不需要外部安装 uspexkit。

### swarm 算子（可选）

分子感知的刚体移动，默认关闭（不写就完全不改变现有算子配比）：

```
0.1   : fracSwarm    % 每代额外产生的 swarm 结构数 = round(populationSize × 该值)
0.5   : swarmStep    % 分子向最优结构对应分子移动的位移比例上限（0~1）
30    : swarmAngle   % 取向朝最优结构 slerp 插值的转动角度上限（度，0 = 不转）
0     : swarmInertia % PSO 惯性权重 w（0 = 无动量）
0     : swarmCognitive % PSO 认知项系数 c1（0 = 不用个体历史最优）
```

它把每个**分子整体**当作一个刚体，向当代最优结构中对应分子的位置移动一个随机比例的位移，取向则用 Kabsch + 四元数 slerp 朝对应分子插值（单次转动不超过 `swarmAngle`，不再是随机转动）——`MOLCOORS` 只做刚体变换，分子内几何**逐位不变**，因此不像原子级软模位移那样会把分子撕开。位移会先把最优结构的质心按其晶胞对齐到子代参考系再做最小镜像折叠，晶胞本身不变（交给后续弛豫）。每个结构还携带一份可 pickle 的速度 / 个体历史最优（pbest）状态，随 `Current_POP.pkl` 重启不丢，由 `swarmInertia` / `swarmCognitive` 两个系数控制动量与认知项（默认 0 = 只保留朝当代最优的社会项）。算法细节、与 PSO 的差别、以及对多组分共晶的适用性评估见 [`docs/swarm_operator.md`](docs/swarm_operator.md)；两个系数的推荐取值与稳定性推导见 [`docs/swarm_pso_coefficients.md`](docs/swarm_pso_coefficients.md)。

两点说明：

- 这是 PSO **思想**（向最优个体靠拢 + 随机步长）在分子晶体上的实现，**不是** uspex-gp 那个 PSO 模块的移植：后者是逐原子随机放置 + 原子软模位移，不支持分子。
- swarm 结构是**额外**加在 `populationSize` 之上的（与精英保留追加的结构同理），不会挤占现有算子的配额；未设 `fracSwarm` 时计数为 0，行为与之前完全一致。

### AntiSeeds 反种子（可选）

把**已经过度采样**的结构指纹区域设为排斥源：与反种子指纹越像的结构，适应度被抬得越高（越不容易被选中做父代），从而把搜索面推开。对应 `uspex-gp` 的 `pickAntiSeeds.m` + `AntiSeedsCorrection.m`，在 `CalcFitness_310` 之后、`FitnessRankingCorrection` 之前生效。

**用法**：把不希望再采到的结构（若干个 POSCAR 顺次拼接）放进 `<homePath>/AntiSeeds/POSCARS`，启动时（新跑和重启都会）读入并算出各自指纹作为排斥源。

```
0.5   : antiSeedsMax         % 惩罚强度系数；0（默认）表示整个 AntiSeed 关闭
0.02  : antiSeedsSigma       % 惩罚宽度系数
3     : antiSeedsActivation  % |值|：>0 从该代起把全种群都加为反种子，<0 只加最优结构
```

惩罚公式（`AntiSeedsCorrection.m:57`）：每个种群成员的适应度加上

```
Δ = Max · exp( −cos_dist² / (2·Sigma²) )
```

其中 `cos_dist` 是该结构与反种子指纹的余弦距离：完全一样（距离 0）吃到满额 `Max`，差异越大衰减越快。

- `Max` 每代自适应：**当前值 = `antiSeedsMax` ×（最优 `bestFrac` 部分适应度的均值 − 最小值）**，即随适应度展宽而涨；`generation > antiSeedsActivation + 1` 后还有一半衰减保底，不会掉得比 `0.5×上一代` 更快。
- `Sigma` 每代自适应：**当前值 = `antiSeedsSigma` × 最优区结构两两指纹的平均余弦距离**，第 1 代用它统一标定所有预置反种子。
- 到达 `antiSeedsActivation` 后开始自学习：`>0` 追加全部种群指纹，`<0` 只追加当代最优那一个——这样搜索会自动避开已经挤在一起的区域。
- 状态存在 `<homePath>/Current_ANTISEEDS.pkl`（与 `Current_ORG/POP.pkl` 同族），重启时优先加载而不是重读 POSCARS；`gpevo clean` 会把它清掉。

**调参提示**：`antiSeedsSigma` 直接决定排斥范围，`Sigma ≈ antiSeedsSigma × 最优区平均指纹距离`。实测一组 TNT 类结构（到反种子的余弦距离依次 0.00 / 0.33 / 0.46）在 `antiSeedsMax=2` 下抬高量：

| `antiSeedsSigma` | 完全一样 | 比较像(0.33) | 很不一样(0.46) |
|---|---|---|---|
| 0.001（默认） | 1.000 | 0.000 | 0.000 |
| 0.02 | 1.000 | 0.000 | 0.000 |
| **0.5** | 1.011 | 0.143 | 0.036 |
| 1.0 | 1.327 | 0.903 | 0.729 |

默认的 `0.001`（以及 0.02 这种小值）实际是"**只排开几乎重复的结构**"，想让 replusion 有梯度、把比较像的结构一起推开，建议取 **0.3~1.0**（约 0.5 时区分度最好）；再大就变成全局都罚了。`antiSeedsMax` 控制抬高多少，`0`（默认）整个功能关闭。

> 与 MATLAB 的一处已知差异：参考实现给反种子算指纹时**不做分子内过滤**，而 gpevo 里分子体系（`molecule=1`，即 310 场景）的种群指纹会过滤掉分子内原子对。为保持一致，`pickAntiSeeds` 目前也按参考实现走（不过滤）；若发现距离被系统性抬高、惩罚偏弱，可在这条路径上补 `intra_map`。

### 强化学习算子/参数优化（可选）

`RL_strategy ≥ 1` 开启一个分层 contextual bandit：外层学 6 个算子的配额，内层对 Rotation / LatMutate / softmutate 三个算子的**连续变异幅度**做 Thompson 采样。状态存 `rl_agent_state.pkl`，可跨任务导出的先验放在 `RLPriors/`。

```
2      : RL_strategy    % 0=关；>=1 开启 bandit
0.9    : RL_forget      % 遗忘因子 λ（历史统计衰减）
1.0    : RL_w1          % 奖励权重：入选精英集
0.5    : RL_w2          % 奖励权重：焓相对增益
0.6    : RL_armCap      % 单个算子占比上限
1.0    : RL_kappa       % 内层探索系数，越大幅度探索越激进
1      : RL_autoExport  % 导出跨任务先验
angle  : RL_inner       % 内层只动旋转角，其余三个保持 INPUT 的值（默认 all）
```

内层学的四个连续参数，也都有 INPUT 入口（`RL_strategy=0` 时**直接固定为你设的值**；开启 RL 时作为**学习起点**）：

```
45     : rotationAngleMax   % 旋转变异角度上限，**单位度**（内部转弧度）
0.3    : translationMax     % 旋转后的刚体平移上限
0.15   : mutationRate       % LatMutation 应变 σ（正态分布，对齐 lattice_Mutation）
1.5    : softStepScale      % softmutate 步长缩放
```

RL 开启时的搜索范围固定为：角度 15°–90°、平移 0.1–0.8、应变 0.05–0.30、步长缩放 0.5–2.0（超出的设置值会被夹到区间端点）。

### 只让 RL 学一个参数（`RL_inner`）

默认（`RL_inner` 缺省或 `all`）内层每代对**四个**幅度一起做 Thompson 采样，想做单参数消融就要把它们分开——`RL_inner` 逐个点名，没点到的保持 INPUT 里的固定值：

```
angle        : RL_inner   % 只学 rotationAngleMax（平移/应变/步长固定）
translation  : RL_inner   % 只学 translationMax
mutation     : RL_inner   % 只学 mutationRate
softstep     : RL_inner   % 只学 softStepScale
rotate       : RL_inner   % arm 4 的两个一起学（角度 + 平移）
angle,softstep : RL_inner % 多个用逗号/空格分隔（不要写成 "angle, softstep"）
none         : RL_inner   % 内层完全不学，四个都用 INPUT 的固定值
```

识别不分大小写（也认 `all` / `on` / `1`、`none` / `off` / `0`、以及 `latmut` / `softmut`），拼错的名字会告警并退回 `all`。

于是「只测旋转角」的写法就是：`1 : RL_strategy` + `angle : RL_inner` + 把另外三个写成你要的固定值。注意两点：

- 外层 6 臂 bandit 仍在学算子配额（想把它也定住，只能 `0 : RL_strategy` 走固定值扫描）；
- 对照实验要换独立目录或先删 `rl_agent_state.pkl`（存在时 INPUT 的初值不再生效），并把 `RLPriors/operator_prior.pkl` 与 `~/.config/uspex-gp/RLPriors/operator_prior.pkl` 挪开，否则先验会覆盖起点。

角度的实际取值是 `±rotationAngleMax/3`（`Rotation_310.py:40`），设 90° 实际是 ±30°；每代采到的 `u`（角度 = `15° + u×75°`）记在 `rl_agent_state.pkl` 的 `history` 里。

## 分析与绘图工具

```bash
# 多次运行的密度/能量分布对比（输出 compare_runs.png）
python compare_runs.py --dirs tnt/results2 uspex-gp/results1 --labels gpevo octave

# DFT 结果绘图 / 空间群覆盖度统计 / EI 日志
python plot_dft.py
python sg_coverage.py
python ei_select.py
```

## 命令行

```bash
gpevo               # 跑搜索（等价于 gpevo run，与旧行为一致）
gpevo clean         # 清理运行目录
gpevo clean -n      # 只列出会删什么，不动文件
gpevo clean -a      # 连 results*/ 一起删
gpevo clean -p DIR  # 清理别的目录（不是当前目录）
gpevo clean -f      # 目录里没有 INPUT.txt / CalcFold 也照样清
gpevo ei-report     # 逐代密度演化 + EI 收敛性（见下）
gpevo ei-report -p DIR --out PREFIX --trials 300
gpevo gpt --n 5     # 留出 5 个晶体，输出 GP 与 DFT 密度/能量对比（见下）
gpevo gpt -p DIR --n 5
gpevo calcdata --c mace  # 用 MACE 弛豫重算训练数据库（见下）
```

### `gpevo gpt`

一个 **GP 测试**命令：与 `ei-report`（只读已落盘日志）不同，`gpt` 会**重新训练**模型，给出诚实的样本外评分。数据目录取自 INPUT.txt 的 `data` 选项（默认 `data`）。它从 `<data>/structures.traj` 中随机抽取 `--n` 个晶体，把这些行剔除后重新拟合 `StandardScaler` 和两个高斯过程，再对留出的晶体做预测。重训沿用 INPUT.txt 的 `gpbackend` / `gpiter` / `gplr`——与 `gp_ml.parse_gp_params` 传给 `gp()`、`pred()` 的参数一致——因此评分针对的是主程序晶体搜索实际使用的那个模型；所用后端会打印在报告表头。若设置了 `gpytorch` 却未安装，`gpt` 会直接报错，而不是悄悄用 sklearn 出一份好看的结果。

**不跑任何 DFT / GULP / MLP 计算**：DFT 密度和能量直接读 `feature.csv`，抽样晶体的 10 维特征就是 `feature_mlp.csv` 的第 `i` 行（对应 `structures_mlp.traj` 里 MLP 弛豫几何的特征）。要求 trajectory 与两个 CSV 的第 `i` 行对应同一个晶体；目前只校验行数和列数。

终端表格逐行给出每个抽样晶体的 DFT 密度/能量、GP 预测的密度/能量及其后验标准差 `sd`（95% 半宽 ≈ `1.96 × sd`），表尾是留出集上的密度/能量 RMSE 与 MAE。重训在临时工作目录中进行，不会在运行目录留下 `gpr_*.pkl` 或 `gpcsp.log`。此外还会在当前目录画出两张对比散点图（DFT vs GP 预测，带 GP 的 1.96×sd 误差棒、线性拟合与 MAE/RMSE/R²）：`test_gp_energy.svg`（能量平移到 E − E_min）和 `test_gp_density.svg`。通过 Python API 调用时可传 `plot=False` 跳过画图。

### `gpevo rft`

`gpt` 的随机森林版本：留出样本、特征、训练/查询划分和标准化**完全一致**，只是把两个高斯过程换成两个 `RandomForestRegressor`（300 棵树，`random_state=37`），用于在同一份数据上直接对比 RF 与 GP。终端表格格式相同（列为 `rf_*`），并输出与 `gpt` 同样样式的 `test_rf_energy.svg` / `test_rf_density.svg`。

随机森林没有后验方差，因此 `sd` 列是**各棵决策树预测值的标准差**（集成离散度），只是不确定性的近似，不是校准过的后验 sigma，不要与 GP 的 sd 直接比较数值。可选参数：`--n`、`--n-estimators`、`--n-jobs`（默认 `-1`，用满所有核）。也可以从 Python 调用 `rft(path, n, seed, plot, n_estimators, n_jobs, prefix)`。

### `gpevo calcdata`

从一个 trajectory（`--t`，默认 `structures.traj`）**全量重算训练数据库**：逐帧用
`--c` 选定的势弛豫几何、重算 10 维 ReaxFF 特征，并在当前目录重写
`feature_mlp.csv`、`feature.csv`、`structures_mlp.traj`。输入帧的 DFT 能量/密度
作为 `feature.csv` 里的标签保留。

`--c mace` 改用 MACE 势做几何优化，替代 GULP ReaxFF（`--c nn`，默认）或
LAMMPS MTP（`--c mtp`）：

```bash
gpevo calcdata -t structures.traj --c mace \
    --mace-eps 0.05 --mace-max-step 500
```

MACE 弛豫用 ASE `ExpCellFilter`（原子 + 晶格联合优化）配 BFGS/LBFGS/FIRE，
复用与主程序 `abinitioCode 5` 进程内弛豫同一个 calculator。模型查找顺序：
`--mace-model`、`./Specific/mace_pot.model`、`../Specific/mace_pot.model`、
仓库自带的 `Specific/mace_pot.model`。`--mace-device` 默认有 cuda 用 cuda，
否则 cpu。

**提特征时不再做几何结构优化**：`--code irff`（默认）直接在进程内调用
`irff.irff.IRFF.feature_vector()` 做单点 ReaxFF 能量分解，不调用 `opt()`、
不改几何，也不启动 GULP/LAMMPS 或生成 `reaxff_nn_ch*.lib`。势文件与 `--c irff`
弛豫共用 `--irff-libfile`（默认 `Specific/ffield.json`）；总能量只取 13 个分量
求和、**不加 zpe**，三个氢键特征按 GULP `generate_hbond_lib(hbond_energy=-10)`
的口径（目标 C-H-X 的 `Dehb` 设为 -10 kcal/mol，其余氢键项为 0）复现。
`--code gulp` / `--code lammps` 作为备选保留：GULP 是单点 `gradient` 计算
（`get_feature()`），需要工作目录下的 `reaxff_nn.lib`（三个
`reaxff_nn_{cho,chn,chc}.lib` 氢键库启动时强制重新生成）；LAMMPS 的输入在
打印能量分量前会跑一次 `minimize`，不会保持 MACE 的几何，且需要 `ffield`。

MACE 相关参数：`--mace-optimizer`、`--mace-eps`（力收敛阈值 `fmax`）、
`--mace-max-step`（优化步数）、`--mace-max-move`（单步最大原子位移，FIRE 不用）。
`--step` 设置 `--c nn` / `--c mtp` 的弛豫步数（以及 `--code lammps` 时 LAMMPS
提特征的 `minimize` 步数），MACE 弛豫用 `--mace-max-step`；`--n` 是 `--code gulp`
/ `lammps` 提特征时的 MPI 核数（irff 特征不需要 MPI）；`--f` 选特征模式
（1 = 原始总能量，2 = 能量项按分子数平均）。

`--c irff` 则用 I-ReaxFF 原生 ASE calculator（`irff.irff.IRFF`）弛豫：ReaxFF-nn
解析力/应力，不需要 GULP 可执行文件、不提交外部作业：

```bash
gpevo calcdata -t structures.traj --c irff \
    --irff-eps 0.05 --irff-max-step 500
```

它和 MACE 一样用 `ExpCellFilter` + BFGS/LBFGS/FIRE。势文件查找顺序：
`--irff-libfile`、`./Specific/ffield.json`、`../Specific/ffield.json`、
仓库自带的 `Specific/ffield.json`。`--irff-nn 0` 改用普通 ReaxFF；
`--irff-optimizer` / `--irff-eps` / `--irff-max-step` / `--irff-max-move` 与
MACE 参数含义相同。特征和弛豫都通过 `irff` 完成（默认 `--code irff`）；
需要 `irff` 包（`pip install irff`），缺它时 `--c irff` 以及所有默认特征
路径都会失败，可用 `--code gulp` 回退到 GULP 特征。

#### 主程序里的进程内弛豫（`abinitioCode 1` / `5`）

设 `abinitioCode 1` 后，每个弛豫步都用同一个 `irff` ASE calculator 在进程内
跑 ReaxFF-nn：

```
% abinitioCode
1
% ENDabinit
```

可选 INPUT 参数（省略则取默认值）：

| 参数 | 默认 | 含义 |
|---|---|---|
| `irffLibfile` | `Specific/ffield.json` | 势文件；相对路径按 `<home>/Specific/` 解析并复制到 CalcFold，绝对路径优先 |
| `irffNN` | `1` | `1` = ReaxFF-nn，`0` = 普通 ReaxFF |
| `irffOptimizer` | `bfgs` | `bfgs` / `lbfgs` / `fire` |
| `irffEps` | `0.05` | 力收敛阈值 `fmax`（eV/Å） |
| `irffMaxStep` | `500` | 最大优化步数 |
| `irffMaxMove` | `0.1` | 单步最大原子位移（FIRE 不用） |

弛豫写出和 code 5（MACE）一样的 GULP 风格 `optimized.structure` + `output`，
现有 `Read_GULP` 路径和 GP 步无需改动。进程内弛豫后（以及所有弛豫后端），
10 维 ReaxFF 特征默认在弛豫几何上做 **irff 单点**计算（不加 zpe，氢键探针
口径同上）；INPUT `gpFeatureCode` 选后端：`5`/`irff`（默认）= irff，
`3` = GULP，`4` = LAMMPS，`irffLibfile` / `irffNN` 同时传给特征计算。注意：

- 用 `whichCluster 0`（非并行）。code 1/5 不发外部作业命令，但进程内跳过的
  逻辑只在这个平台上完整。
- `OUTPUT.txt` 里 code 1 显示为 `ReaxFF-nn`。标签仅用于展示（保持 14 字符
  宽以对齐 K-resolution 列），不影响分派。
- `IRFF` 弛豫能量含原子参考 `zpe` 偏移，绝对能量与 GULP ReaxFF 不同；特征
  里的总能量已显式扣除 `zpe`。跨 code 1/3/5 的弛豫能量比较会有常量偏移。
- irff 的 ReaxFF-nn 块覆盖 C/H/O/N；其它元素会静默降级成普通 ReaxFF（会打警告）。

### PyXtal 随机生成器（`generator : pyxtal`）

随机结构默认由 USPEX 的 `random_cell_mol` 路径生成（`generator : uspex`）。在 INPUT 中设置：

```
generator : pyxtal
```

后，gpevo 改用 PyXtal 的 `molecular_crystal` 构建每个随机分子晶体：选空间群、生成完整晶胞和分子，再用与 USPEX 路径相同的 `distanceCheck` / `newMolCheck` 校验。PyXtal 是**可选**依赖（`pip install gpevo[pyxtal]` 或 `pip install pyxtal`）；没装它时默认 USPEX 路径不受影响。

保留 USPEX 的失败语义：PyXtal 生成不了某个空间群的结构（`valid == False` 或异常）时，该群从候选池摘除（`ORG.nsym[sg] = 0`）——但 sg 1（P1）永不摘除，避免候选池清空。几何检查失败（原子过近或分子重叠）只重试、不摘 group；连续 5 次几何失败后重选 group；总尝试 200 次后放弃，和 USPEX 路径一致。

可复现性：PyXtal 0.6.7 会保存 `seed` 参数但不会用它重置 RNG，生成过程继承进程级 NumPy 随机流。要复现 PyXtal 运行请在 INPUT 里设 `fixRndSeed`（启动时给全局 RNG 播种）。

### `gpevo ei-report`

读一个运行目录里**已经落盘**的东西（不重算任何 GP/ReaxFF）——`results1/Individuals`（每代每个结构的密度）、`results1/OUTPUT.txt`（每代 SUMMARY 表尾的 `Enthalpy(GP) UC Density(GP) UC Residual`，即 GP 均值 μ 与不确定度）、`results1/density.log`（DFT 参考）、`ei.log`（每代 EI 送 DFT 的 id）、`log`（`GP learning curve` 行）——画三张图并打一份逐代报告：

- **evolution**：全部结构散点 + 每代最优曲线 + best-so-far 阶梯，EI 选中的晶体画绿圈、DFT 验证值画红菱形；
- **convergence**：EI 选择趋势图，横轴是**代次**、纵轴是**密度**——每个被 EI 选中的晶体按所在代次画一个紫方块，即 EI 真正排序用的 **GP 预测均值 μ**，`±1.96σ` 误差棒画在**这个 GP 预测值**上（σ 是 GP 后验的标准差，不属于 MLP 弛豫密度）；同一晶体 GP 预测与 DFT 真值之间用灰色虚线连起来便于比对，蓝色**圆点 + 直线**是该代次为止的最佳密度（`Individuals` 里的密度），红菱形是该晶体的 DFT 真值；
- **learning**：每代平均 GP σ、打标签数与 LOO RMSE（有记录才画）。

误差棒的 σ 来自 `OUTPUT.txt` 每代 SUMMARY 表的 `UC` 列（它已是 `1.96σ`，`ei-report` 折回原始 σ 后再乘回去）。SUMMARY 表**逐代都写**，所以新跑的运行每个 EI 选中的晶体都有 μ 和误差棒；只有某代确实缺 GP 行时才打印 `σ for n/m EI-selected crystals` 提示。早期版本读的是 `density_predict.log`，但它每代被重写、且存的是加入新标签之后的事后重预测，覆盖不全；现在统一从 `OUTPUT.txt` 读。指向没有 GP 表的旧运行目录（例如纯 MATLAB 产物）时，报告就没有 GP 预测值。

真实运行上它直接回答"EI 到底有没有用"：某个 TNT·CL-20 运行（14 代、690 结构、26 个标签）上，EI 第 1 个标签就到 1.918、第 4 个到 1.94，随机基线要到第 ~8 个标签才追平，最终 1.9470 对随机的 90 分位 1.9460。

`gpevo clean` 删的是新一轮不该继承的东西：`AntiSeeds/`、`CalcFold*`（全部，不只是 `CalcFold1`）、`results*/<ID>/`（打标签留下的单结构目录）、`*.pkl` / `*.mat` / `*.backup`，以及 `still_running`、`USPEX_IS_DONE`、`octave-workspace`、`Warnings`、`ei.log` 这些状态文件（`ei.log` 是追加写的，留着会把两轮运行选中的晶体混在一个文件里，`gpevo ei-report` 也会一起画进去）。它还会删掉根目录里最后结构的暂存文件 `POSCAR` 和 `POSCAR_order`：每个算完的结构都已追加到 `results<N>/gatheredPOSCARS[_order]`，根目录副本是冗余的（MATLAB 的 `Start.m` 在跑完时就会删它们）。`Seeds/POSCAR`、`POSCAR_SUBSTRATE` 和 `results<N>/` 里的汇总文件都不动。

永远不删：`Specific/`、`Seeds/`、`INPUT.txt`、`MOL_*`、`results*/`（除 `-a`）、GP 训练数据目录 `<data>/`。目录里既没有 `INPUT.txt` 也没有 `CalcFold*` 时会拒绝执行，确认无误再加 `-f`。

## 目录结构

```
gpevo/                        # Python 包
  FunctionFolder/
    USPEX/                    # 核心进化算法（310 路径）
    AbinitCode/               # GULP / SIESTA 接口与 I/O
    Submission/               # 作业提交（本地子进程 / 集群调度器）
    spacegroup/               # 对称性分析 + random_cell_mol（Cython 移植）
    sys/  Tool/               # 系统工具函数
  cli.py                      # 控制台入口（gpevo run / gpevo clean）
  tools/                      # 子命令实现（clean.py）
  runtime.py  inputparser.py  log_utils.py  matrix.py  importers.py
gpevo.py                      # 免安装入口（仓库根目录运行）
compare_runs.py  plot_dft.py  # 结果绘图工具
sg_coverage.py                # 空间群覆盖度统计
ei_select.py                  # EI 日志
example/  Specific/  train/  ebind/  docs/   # 示例、力场与文档
```

## 特征工程结论（有对照实验支撑）

想知道"把结构指纹并入 GP 的 10 维特征能不能提精度"，答案是否定的，完整过程与脚本见
[`docs/feature_ablation.md`](docs/feature_ablation.md)：

- 216 个真实 DFT 样本、5 折 CV、用生产核（ARD）实测：基线 R² 0.650（密度）/ 0.602（能量），**并入指纹后没有提升，甚至略降**。
- **打乱指纹的对照给出同样（甚至更好）的分数** → 说明没有增量信号：10 维里的密度代理已与 DFT 密度 r=0.707，与指纹信息冗余。
- 过程中还记录了一个陷阱：多维 GP **必须用 ARD 长度尺度**，各向同性核会塌成"预测均值"（R²≈0），曾据此得出过相反的错误结论。

复现：`python docs/feature_ablation.py --data ~/tnt22/data22`

## 设计文档

`docs/` 下有若干设计与原理说明：

| 文件 | 内容 |
|---|---|
| `ea_flowchart.md` / `ea_mechanism.png` / `draw_ea.py` | 进化算法流程图与绘制脚本 |
| `uq_active_learning.md` / `uq_active_learning_flowchart.md` | GP 主动学习（UQ）流程 |
| `fingerprint_method.md` | 指纹方法说明 |
| `rl_bandit_design.md` | 强化学习 bandit 设计（原理推导 / 路线图） |
| `rl_bandit_tutorial.md` | 强化学习模块使用教程（原理 + INPUT.txt 配置 / 单参数消融 / 解读） |
| `molecule_damage_check.md` | 分子损坏检测的三道检查、1.780 Å 分子间 N–N 键漏检的原因与改进建议 |
| `strain_matrix.md` | `Parents.strainMatrix` 的来历（晶格应变）、为何零读者、gpevo 不存它的影响面 |
| `rotation_operator.md` | 旋转算子的两类旋转（刚体 vs 基团扭转）、默认角度（90° / ±90°·±60°·±30°）、`fracRotMut` 默认 0.1、呼吸晶格 10–20% |
| `swarm_pso_coefficients.md` | `swarmInertia` / `swarmCognitive` 的取值推导：稳定三角形、收缩因子、量级核算与推荐值 |
| `swarm_operator.md` | swarm 算子的算法原理（逐分子向当代最优插值 + 取向四元数 slerp + pbest/惯性）、与教科书 PSO / MATLAB PSO 的对照、对分子晶体的适用性、晶胞对齐 / MtypeLIST 断言 / 取向 slerp / pbest 惯性状态 的修复及剩余改进方向 |

## 与 MATLAB 版的关系

MATLAB / OCTAVE 源码树不在本仓库内，Python 路径也不需要它们：不需要 `USPEXPATH` 环境变量，不需要配置 MATLAB path，入口只有 `gpevo` / `python -m gpevo` / `python gpevo.py` 三种。

## License

MIT，见 [LICENSE](LICENSE)。

## 链接

- 仓库：<https://github.com/fenggo/gpevo>
- 作者：FengGo
