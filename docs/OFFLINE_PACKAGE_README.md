# GPEvo 离线包使用说明

## 产物（2026-12-08 重新打包）

| 包 | 大小 | 内容 |
|---|---|---|
| `gpevo-offline-py312.tar.gz` | 289 MB | Python 3.12.16 + numpy/scipy/scikit-learn/ase/pymatgen/spglib/networkx/threadpoolctl/irff + GPEvo 0.1.0（含 4 个已编译 Cython 扩展），**不含 torch/gpytorch** |
| `gpevo-tools-linux.tar.gz` | 15 MB | GULP 6.0.0 + SIESTA 4.1-b4 二进制 + 4 个 OpenMPI 动态库 + mpirun 运行时 + env.sh |

主包内代码为仓库当前 HEAD（`7dd0860`，含 packing 工具、sample 子命令、kept-best GP 刷新等全部改动）。

## 部署（目标机离线，无需联网）

```bash
# 0) 放在自家目录即可，无需 root 权限；两个包解压到不同目录（bin/ 会重名）
mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
cd ~/apps/gpevo && ./bin/python bin/conda-unpack    # 关键：修正 shebang / 动态库路径

# 1) GULP + SIESTA 工具包
tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools

# 2) 用 env.sh 同时加载两个环境（第二个参数把 gpevo 的 bin 加进 PATH）
source ~/apps/gpevo-tools/env.sh ~/apps/gpevo
gpevo --help
gulp --version
siesta --version
```

注意：
- 任何有写权限的目录都可以（如 `~/apps`、`$HOME/local`、`/tmp/xxx`）；`/opt` 只是
  示例，取代它无需 root。`conda-unpack` 会把 shebang / 库路径改成解压后的实际位置，
  所以不依赖固定的安装路径。
- 两个包**必须解压到不同目录**：工具包自带 `bin/`，与主包 `bin/` 重名。
- `conda-unpack` 必须用主包内 `./bin/python` 执行，不能用系统 python。
- GULP/SIESTA 二进制硬编码了 `RUNPATH=/home/feng/mathlib/openmpi/lib`，`env.sh` 通过 `LD_LIBRARY_PATH` 覆盖它，无需 patchelf / 重编译 / 目标机装 OpenMPI。
- `env.sh` 第二个参数是可选的 gpevo 环境路径。

## 必须用 sklearn 后端

该包**没有 torch/gpytorch**，而 GPEvo 代码默认后端是 gpytorch。因此每个运行目录的
`INPUT.txt` 必须显式加：

```
gpbackend : sklearn
```

否则会以 "gpytorch not installed" 报错退出（这是刻意设计，不会静默回退）。
`gpevo gpt` 同样读取 INPUT.txt 的 `gpbackend`。

## 验证记录（构建机，2026-12-08）

- 主包重新解压到 `/tmp/verify-main`（任意路径，非 `/opt`）+ `conda-unpack`：
  `gpevo` 从新位置导入，packing 工具与 `sample` 子命令在，`torch` 不存在。
- 工具包解压到 `/tmp/verify-tools`，在 `env -i` 干净环境中 `source env.sh`：
  `which gulp/siesta` 指向包内，`ldd` 解析 MPI 库到包内（无 `/home/feng/mathlib` 残留），
  `gulp` 打印 6.0.0 banner、`siesta --version` 打印 v4.1-b4，`mpirun -n 2 gulp` 成功。
- 主包内 `gpevo gpt`（sklearn，ct22 数据）：rho RMSE 0.0435、E RMSE 0.5007（n=3）。

## 已知限制

- SIESTA 所需的 `.psf` 赝势不在包内。每个运行目录的 `Specific/` 需自行放入对应元素的
  `.psf`（如 C/H/N/O）——必须用你实际计算用的那套赝势，不能用源码树 `Tests/Pseudos/` 里的示例。
- 约束：x86_64 Linux、glibc ≥ 2.17（构建机 2.38）、系统有 `libgfortran.so.5` / `libmvec.so.1` / `libgcc_s.so.1`。
- 不含 GPU 支持（无 torch）。仓库后续改动不会自动进入该包，需重新打包。
