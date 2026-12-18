# GPEvo 离线包使用说明

## 产物（2026-12-18 重新打包）

| 包 | 大小 | 内容 |
|---|---|---|
| `gpevo-offline-py312.tar.gz` | 289 MB | Python 3.12.16 + numpy/scipy/scikit-learn/ase/pymatgen/spglib/networkx/threadpoolctl/irff + GPEvo 0.1.0（含已编译 Cython 扩展），**不含 torch/gpytorch** |
| `gpevo-tools-linux.tar.gz` | 20 MB | GULP 6.0.0 + SIESTA 4.1-b4 二进制 + 全部 OpenMPI 动态库 + MCA 插件 + `share/openmpi`、`share/pmix` + **随包 glibc 2.38 加载器/libc/libm/libmvec/libgfortran/libgcc_s**，全部放在独立子前缀 `gpevo-mpi/` 下 + env.sh |
| `gpevo-offline-all-py312.tar.gz` | 289 MB | 上面两个包**合并为单一目录**（零文件冲突，由构建脚本解包后重新打包），只需解压一次 |

主包内代码为仓库 12-18 状态（HEAD `dce5d42`，含 `cli.py` / `pyproject.toml` 的帮助与包描述文案更新），含 gpstart、numpy 版 StandardScaler、MACE 弛豫（可选功能）、OUTPUT.txt 分离 Composition/Enthalpy 等 12 月 12–15 日的改动。

### glibc 兼容性（重要）

工具二进制构建于 glibc 2.38，直接跑在 glibc 2.28–2.32 的服务器上会报
`GLIBC_2.34/2.38 not found`。本包已解决：`bin/gulp`、`bin/siesta`、`bin/orterun`、`bin/orted`
是**包装脚本**，真实 ELF 存为 `*.bin`，由随包的 2.38 加载器以
`ld-linux --library-path <tools>/lib <name>.bin` 启动，因此不依赖目标机的旧 libc。
`LD_LIBRARY_PATH` 改不动版本符号，不能靠它修复；也不要对这些包装脚本做 `LD_PRELOAD` 系统 libc。
包装脚本用 `#!/bin/sh`（dash）而非 bash：bash 会链接 libtinfo，若 `LD_LIBRARY_PATH` 里有主环境
`lib/` 那份无版本号的 `libtinfo.so.6`，每次启动都会打印
`/bin/bash: .../libtinfo.so.6: no version information available`；dash 不链接 libtinfo，可避免该告警。

**所有随包库都放在独立子前缀 `gpevo-mpi/lib/`，不在根目录 `lib/`。** 原因有两个：
- 若把 2.38 `libc.so.6` 放进 `LD_LIBRARY_PATH`，之后每个程序（连 `/usr/bin/env`）都会用旧系统加载器加载它，报 `/usr/bin/env: ... version 'GLIBC_2.35' not found`。
- conda 的 `bin/python` 带 `RPATH=$ORIGIN/../lib`，若合并后的根 `lib/` 里有那份新 libc，`./bin/python bin/conda-unpack` 在 source env.sh **之前**就会报同样的错。

包装脚本用 `--library-path <root>/gpevo-mpi/lib` 解析 libc/MPI，`OPAL_PREFIX` 指向 `<root>/gpevo-mpi`；
`env.sh` 只改 PATH、不设 `LD_LIBRARY_PATH`，还会自动剔除旧版 env.sh 残留的 lib 路径。即使当前 shell
已被污染，也能直接跑 `conda-unpack`。（极端情况下可先 `unset LD_LIBRARY_PATH`。）

另外两个在旧 glibc 上踩过的坑，已一并解决：
- `siesta.bin: /lib/.../libmvec.so.1: version 'GLIBC_2.35' not found` —— 目标机系统自带的
  libmvec/libgfortran/libgcc_s 版本太老，现已把构建机那几份一起打进包里，由 `--library-path` 优先加载。
- `opal_init:startup:internal-failure` / `no-plugins` / `help-opal-runtime.txt: No such file` ——
  OpenMPI 找不到自己的 MCA 插件和 help 文件。现已打包 `share/openmpi`、`share/pmix` 和
  `gpevo-mpi/lib/openmpi/*.so`、`gpevo-mpi/lib/pmix/*.so`，并由 `OPAL_PREFIX` 指向 `gpevo-mpi/`；
  该子前缀下还放了 `bin/orted` 等符号链接，供 MPI 单进程启动时找 daemon。

## 只带主包够不够？

主包**不含任何外部计算程序**：没有 gulp / siesta / mpirun，也没有赝势。gpevo 通过 shell 直接调用这些命令，全靠 PATH（`gpevo/uspexkit/core.py:209`、`utils.py:235`、`createORG_AbinitCode.py` 的 `_check_reference_run` 会在缺 siesta/mpirun 或缺 `.psf` 时逐代告警：labelled structures cannot be produced，训练集不会增长）。默认 `abinitioCode = [1]`（`createORGDefault.py:57`）走 SIESTA，需要 siesta + mpirun + `.psf`。

- **离线服务器已有自己的 GULP/SIESTA + MPI，且在 PATH 上**：只带主包即可，用服务器原生计算器反而更合适。确认每个运行目录的 `Specific/` 里放了实际计算用的那套 `.psf`。
- **服务器是干净的**：只有主包只能做 Python 层面的事（`gpevo gpt` 分析已有数据、packing、sample、clean 等）；一旦产代就会卡在参考计算上。此时需带工具包（20 MB）并自行补 `.psf`；不想传两个包就直接用三合一包（289 MB）。

## 部署（目标机离线，无需联网）

二选一：

**A) 三合一包（最省事，一个目录）**

```bash
mkdir -p ~/apps/gpevo
tar xzf gpevo-offline-all-py312.tar.gz -C ~/apps/gpevo
cd ~/apps/gpevo && ./bin/python bin/conda-unpack    # 关键：修正 shebang / 动态库路径
source ~/apps/gpevo/env.sh                          # 第二参数可省略（已是同一目录）
gpevo --help
echo | gulp | grep 'Version ='
siesta --version
```

**B) 两个分包（推荐：可跳过工具包，且避免 libtinfo 告警）**

```bash
mkdir -p ~/apps/gpevo ~/apps/gpevo-tools
tar xzf gpevo-offline-py312.tar.gz -C ~/apps/gpevo
cd ~/apps/gpevo && ./bin/python bin/conda-unpack
tar xzf gpevo-tools-linux.tar.gz -C ~/apps/gpevo-tools
source ~/apps/gpevo-tools/env.sh ~/apps/gpevo       # 第二参数把 gpevo 的 bin 加进 PATH
```

注意：
- 任何有写权限的目录都可以（如 `~/apps`、`$HOME/local`、`/tmp/xxx`）；`/opt` 只是示例，取代它无需 root。`conda-unpack` 会把 shebang / 库路径改成解压后的实际位置，所以不依赖固定的安装路径。
- `bin/` 虽同名但**零文件冲突**，所以两个分包其实也能解压到同一目录；三合一包就是这么做的。随包库都在 `gpevo-mpi/` 子目录，根目录 `lib/` 里没有新 libc，`env.sh` 也不设 `LD_LIBRARY_PATH`，因此不会影响 Python 或其它程序。
- `conda-unpack` 必须用主包内 `./bin/python` 执行，不能用系统 python。
- `bin/gpevo` 的 shebang 是 `#!/usr/bin/env python`；必须 source `env.sh` 把主环境 `bin/` 加进 PATH 才能直接敲 `gpevo`。不 source 时改用 `./bin/python -m gpevo.cli ...`。
- 工具 ELF 硬编码了 `RUNPATH=/home/feng/mathlib/openmpi/lib`；包装脚本用 `--library-path` 指向包内 `gpevo-mpi/lib/`，无需 patchelf / 重编译 / 目标机装 OpenMPI。
- `env.sh` 第二参数用于指定 gpevo 主环境路径：**两个分包时必须传**，三合一包里已是同一目录、可省略。

## 必须用 sklearn 后端

该包**没有 torch/gpytorch**，而 GPEvo 代码默认后端仍是 gpytorch（`createORGDefault.py:76`）。因此每个运行目录的 `INPUT.txt` 必须显式加：

```
gpbackend : sklearn
```

否则会以 "gpytorch not installed" 报错退出（刻意设计，不静默回退）。`gpevo gpt` 同样读取 INPUT.txt 的 `gpbackend`。

## 验证记录（构建机，2026-12-18，对新打的包实测）

- 主包重新解压到 `/tmp/verify-main`（任意路径）+ `conda-unpack`：
  `gpevo` 从新位置导入、packing 工具与 `gpt` 子命令在、`torch` 不存在；`mace_opt`、`gpstart` 均在新代码中。
- `gpevo` 子命令的 shebang 是 `#!/usr/bin/env python`：直接执行需 PATH 含主包 `bin/`（即 source env.sh 时带第二参数），否则用 `./bin/python -m gpevo.cli`；两种调用均验证可用。
- 工具包解压到 `/tmp/verify-tools2`，在 `env -i` 干净环境中 `source env.sh`：
  `which gulp/siesta/mpirun` 指向包内；`gulp` 打印 6.0.0 banner、`siesta --version` 打印 v4.1-b4；
  `LD_DEBUG=libs` 确认被包装的 ELF 从包内加载 `ld-linux` 与 `libc.so.6`（而非系统那个）；
  `mpirun -n 2 /bin/hostname` 与 `echo | mpirun -n 2 gulp` 均成功（orterun/orted 包装链可用）。
- 包装脚本为 `#!/bin/sh`；用 `LD_LIBRARY_PATH=$HOME/gpevo-offline/lib` 实测：普通 bash 会复现
  `libtinfo.so.6: no version information available`，而包装后的 gulp 无此告警且功能正常。
- 三合一包 `gpevo-offline-all-py312.tar.gz`：故意用 `LD_LIBRARY_PATH=<root>/lib:/usr/lib`
  启动 bash 模拟被旧 env.sh 污染的 shell。`./bin/python bin/conda-unpack` 先成功（Python 解析到
  系统 libc，不受 `gpevo-mpi/lib` 影响）；`source env.sh` 后 LD 只剩 `/usr/lib`，
  `OPAL_PREFIX=<root>/gpevo-mpi`；`/usr/bin/env`、`gpevo --help`、`echo | gulp`、
  `siesta --version`、`mpirun -n 2 hostname`、`echo | mpirun -n 2 gulp` 全部正常，
  无 `opal_*`/`no-plugins`/`ess_singleton` 报错。无 torch，`cli.py`/`METADATA` 描述均为新版。
- 主包内 `gpevo gpt -p <ct22 副本> --n 3`（sklearn，INPUT.txt 加 `gpbackend : sklearn`）：
  rho RMSE 0.0435、E RMSE 0.5007 g/cm³ / eV，与 12-08 旧包一致（训练 238 条）。

## 已知限制

- SIESTA 所需的 `.psf` 赝势不在包内。每个运行目录的 `Specific/` 需自行放入对应元素的
  `.psf`（如 C/H/N/O）——必须用你实际计算用的那套赝势，不能用源码树 `Tests/Pseudos/` 里的示例。
- MACE 弛豫是可选功能，惰性导入，需要目标机另行安装 torch/mace；离线包内不含，也不含 `Specific/mace_pot.model`。
- 约束：x86_64 Linux、内核 ≥ 3.2。**glibc / Fortran / MPI 全部随包**：工具 ELF 要求 2.38/2.34，
  包装脚本用随包的 2.38 加载器 + libc/libm/libmvec/libgfortran/libgcc_s 启动，目标机 2.28–2.32
  也能跑；OpenMPI 的 MCA 插件与 help 文件也已打包，靠 `OPAL_PREFIX` 定位。不要对包装脚本做
  `LD_PRELOAD` 系统 libc。主包的 conda/PyPI 部分按老 (sysroot 2.17) ABI 发布，不受 glibc 限制。
- 不含 GPU 支持（无 torch）。仓库后续改动不会自动进入该包，需重新打包。
