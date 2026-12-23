# GPEvo 离线包使用说明

## 产物（2026-12-18 重新打包）

| 包 | 大小 | 内容 |
|---|---|---|
| `gpevo-offline-py312.tar.gz` | 289 MB | Python 3.12.16 + numpy/scipy/scikit-learn/ase/pymatgen/spglib/networkx/threadpoolctl/irff + GPEvo 0.1.0（含已编译 Cython 扩展），**不含 torch/gpytorch** |
| `gpevo-tools-linux.tar.gz` | 20 MB | GULP 6.0.0 + SIESTA 4.1-b4 + 全部 OpenMPI 库/MCA 插件/`share/openmpi`、`share/pmix` + 随包 glibc 2.38 加载器/libc/libm/libmvec/libgfortran/libgcc_s + env.sh |
| `gpevo-offline-all-py312.tar.gz` | 290 MB | 上面两个包放在**同一个 tar 的两个子目录** `gpevo/` + `gpevo-tools/`，只传一个文件 |

主包代码为仓库 12-18 状态（HEAD `6548d0f`，含 `cli.py` / `pyproject.toml` 描述文案更新），含 gpstart、numpy 版 StandardScaler、MACE 弛豫（可选功能）、OUTPUT.txt 分离 Composition/Enthalpy 等改动。

**关键布局原则**：主环境和工具包**必须保持两个目录**。工具包 `lib/` 里有随包的 glibc 2.38 `libc.so.6`，而 conda 的 `bin/python` 带 `RPATH=$ORIGIN/../lib`；若把两者合并进同一目录，`conda-unpack` 在 source env.sh 之前就会报 `GLIBC_2.35 not found`。三合一 tar 因此采用「一个 tar、两个子目录」而非合并目录。

## 部署（目标机离线，无需联网）

二选一：

**A) 三合一包（只传一个文件，内部仍分两个目录）**

```bash
mkdir -p /private/gpevo-offline
tar xzf gpevo-offline-all-py312.tar.gz -C /private/gpevo-offline
cd /private/gpevo-offline/gpevo && ./bin/python bin/conda-unpack   # 关键，只跑一次
source /private/gpevo-offline/gpevo-tools/env.sh /private/gpevo-offline/gpevo
gpevo --help
echo | gulp | grep 'Version ='
siesta --version
```

.bashrc 里那行改成：

[ -f /private/gpevo-offline/gpevo-tools/env.sh ] && \
  . /private/gpevo-offline/gpevo-tools/env.sh /private/gpevo-offline/gpevo


**B) 两个分包**

```bash
mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
cd ~/apps/gpevo && ./bin/python bin/conda-unpack
tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools
source ~/apps/gpevo-tools/env.sh ~/apps/gpevo
```

目标机部署：
```bash
rm -rf /private/gpevo-offline && mkdir -p /private/gpevo-offline
tar xzf gpevo-offline-all-py312.tar.gz -C /private/gpevo-offline
cd /private/gpevo-offline/gpevo && ./bin/python bin/conda-unpack
source /private/gpevo-offline/gpevo-tools/env.sh /private/gpevo-offline/gpevo
```
测试
```bash
echo "OPAL=[$OPAL_PREFIX]"       # 应为 /private/gpevo-offline/gpevo-tools
gpevo --help | head -1
echo | gulp | grep 'Version ='
siesta --version
mpirun -n 2 hostname
```

.bashrc 里那行改成：
[ -f /private/gpevo-offline/gpevo-tools/env.sh ] && \
  . /private/gpevo-offline/gpevo-tools/env.sh /private/gpevo-offline/gpevo

注意：
- `env.sh` 的**第二个参数必须传**（指向主环境目录），它把 `gpevo` 的 `bin/` 加进 PATH；`bin/gpevo` 的 shebang 是 `#!/usr/bin/env python`，不传就敲不了 `gpevo`。
- `conda-unpack` 必须用主环境自己的 `./bin/python` 执行，不能用系统 python。
- 任何有写权限的目录都可以；`conda-unpack` 会改写 shebang / 库路径，不依赖固定安装路径。
- 旧 shell 若 source 过旧版 env.sh，可能残留 `LD_LIBRARY_PATH` / `OPAL_PREFIX`；新版 env.sh 会剔除本包 lib 路径并强制 `OPAL_PREFIX` 为工具包根目录。也可先 `unset LD_LIBRARY_PATH OPAL_PREFIX`。

## 旧 glibc / 容器环境怎么跑起来的

- 工具 ELF 构建于 glibc 2.38（`GLIBC_2.34/2.38` 符号），目标机 2.28–2.32 直接跑会报 `GLIBC_... not found`。`bin/gulp`、`siesta`、`orterun`、`orted` 是**包装脚本**，真实 ELF 存为 `*.bin`，由随包的 2.38 加载器以 `ld-linux --library-path <tools>/lib <name>.bin` 启动，不依赖目标机 libc。
- 包装脚本用 `#!/bin/sh`（dash），避免 bash 链接 libtinfo 导致的 `libtinfo.so.6: no version information available` 告警。
- 目标机系统的 libmvec/libgfortran/libgcc_s 太老会报 `GLIBC_2.35 not found`；已把构建机版本打进包里。
- OpenMPI 的 MCA 插件（`lib/openmpi`、`lib/pmix`）和 help 文件（`share/openmpi`、`share/pmix`）已打包，`OPAL_PREFIX` 指向工具包根目录，避免 `opal_shmem_base_select failed` / `no-plugins` / `help-opal-runtime.txt: No such file`。
- 容器常以 root 运行，env.sh 和包装脚本导出 `OMPI_ALLOW_RUN_AS_ROOT=1`、`OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`，避免 `ompi_rte_init failed`。
- `env.sh` 不设 `LD_LIBRARY_PATH`（否则随包新 libc 会被旧系统加载器加载，连 `/usr/bin/env` 都挂）；工具靠 `--library-path`，conda Python 靠 RPATH，都不需要它。
- 不要对包装脚本做 `LD_PRELOAD` 系统 libc。

## 只带主包够不够？

主包**不含任何外部计算程序**：没有 gulp / siesta / mpirun，也没有赝势。gpevo 通过 shell 直接调用它们，全靠 PATH（`gpevo/uspexkit/core.py:209`、`utils.py:235`、`createORG_AbinitCode.py` 的 `_check_reference_run` 会在缺 siesta/mpirun 或缺 `.psf` 时逐代告警：训练集不会增长）。默认 `abinitioCode = [1]`（`createORGDefault.py:57`）走 SIESTA，需要 siesta + mpirun + `.psf`。

- **服务器已有自己的 GULP/SIESTA/MPI 且在 PATH 上**：只带主包即可，用服务器原生计算器更合适。确认每个运行目录 `Specific/` 里有实际计算用的 `.psf`。
- **服务器是干净的**：只有主包只能做 Python 层面的事（`gpevo gpt` 分析已有数据、packing、sample、clean 等）；产代后必须带工具包并自行补 `.psf`。

## 必须用 sklearn 后端

包里**没有 torch/gpytorch**，而代码默认后端仍是 gpytorch（`createORGDefault.py:76`）。每个运行目录的 `INPUT.txt` 必须显式加：

```
gpbackend : sklearn
```

否则以 "gpytorch not installed" 报错退出（刻意设计，不静默回退）。`gpevo gpt` 同样读取它。

## 验证记录（构建机，2026-12-18）

- 主包解压 + `conda-unpack`：gpevo/packing/gpt 在，无 torch，`mace_opt`、`gpstart` 在新代码中。
- 工具包在 `env -i` 干净环境 `source env.sh <gpevo>`：`gulp` 6.0.0 banner、`siesta --version` v4.1-b4、`mpirun -n 2 hostname`、`echo | mpirun -n 2 gulp` 均正常。
- 三合一包（`gpevo/` + `gpevo-tools/` 两子目录）：故意用 `LD_LIBRARY_PATH=<tools>/lib:/usr/lib`、`OPAL_PREFIX=<tools>` 模拟被旧 env.sh 污染的 shell；`conda-unpack` 成功，`source env.sh` 后 `LD` 只剩 `/usr/lib`、`OPAL_PREFIX=<tools>`，`/usr/bin/env`、`gpevo --help`、gulp、siesta、mpirun 全正常。
- `gpevo gpt -p <ct22 副本> --n 3`（sklearn）：rho RMSE 0.0435、E RMSE 0.5007（训练 238 条），与旧包一致。

## 已知限制

- SIESTA 的 `.psf` 赝势不在包内；每个运行目录 `Specific/` 需自行放入实际计算用的那套（如 C/H/N/O），不能用源码树 `Tests/Pseudos/` 里的示例。
- MACE 弛豫是可选功能，惰性导入，需另行安装 torch/mace；包内不含，也不含 `Specific/mace_pot.model`。
- 约束：x86_64 Linux、内核 ≥ 3.2。glibc/Fortran/MPI 全部随包，目标机 2.28–2.32 可跑；主包 conda/PyPI 部分按老 (sysroot 2.17) ABI 发布。
- 不含 GPU 支持（无 torch）。仓库后续改动不会自动进入包，需重新打包。
## 切到普通用户运行
id feng 2>/dev/null || useradd -m -s /bin/bash gpevo     # 没有就建一个
su - gpevo                                               # 或 su - feng
cd ~
source /private/gpevo-offline/gpevo-tools/env.sh /private/gpevo-offline/gpevo
echo | gulp | grep 'Version ='

