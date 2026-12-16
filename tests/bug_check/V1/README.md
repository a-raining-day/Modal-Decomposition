# V1 缺陷验证实验（`tests/bug_check/V1`）

本目录是**对 `src/Modal_Decomposition` 源码树的独立验证**，不修改任何项目代码。
实验结论汇总在仓库根目录的 [`bug/V1/bug.md`](../../../bug/V1/bug.md)。

## 快速运行

```shell
# 1) 完整缺陷验证套件：预期 5 passed, 32 xfailed
python -m pytest tests/bug_check/V1 -q

# 2) 想看每个 xfail 的真实失败原因（确认失败原因确实是缺陷，而不是脚本笔误）
python -m pytest tests/bug_check/V1 -q --runxfail -rf

# 3) 原有测试基线（对照用，不修改项目）
python -m pytest tests/base tests/utils tests/methods -q
```

`conftest.py` 会把 `<repo>/src` 插到 `sys.path` 最前，因此所有实验都跑在
**源码树 0.5.1** 上，而不是 venv 里已安装的 0.5.0 wheel；`test_baseline_kernel_module_is_src`
会断言这一点。

## 套件约定

`test_v1_bugs.py` 里每个用例断言的是**文档承诺的正确行为**，并带
`@pytest.mark.xfail(strict=True)`：

* 现在失败 → 说明缺陷存在（`xfail`）；
* 将来修复后 → 变成 `XPASS`，`strict=True` 会让它**报错**，提醒把标记删掉；
* 每个 `reason` 里带缺陷编号，与 `bug/V1/bug.md` 一一对应。

文件末尾的 `test_baseline_*` 是正向用例（返回契约、重构恒等式、输入不可变、
门面等价、源码路径），用于证明“其余契约完好”。

## 探针脚本索引（证据来源）

| 脚本 | 用途 | 对应缺陷 |
|------|------|----------|
| `probe_api.py` | 公共 API / 全局 setter 行为 | BUG-07, BUG-17 |
| `probe_signatures.py` | 15 个方法的 `decompose` / `f_*` 签名、门面等价、T 位置参数 | BUG-02 |
| `probe_check.py` | `Check_Time_and_Signal` 输入层（dtype / T / 非法输入 / 拷贝语义） | BUG-05, BUG-15 |
| `probe_dtypes.py` | 15 方法 × float64/float32/int64/bool 输入矩阵 | BUG-06 |
| `probe_recon2.py` | 15 方法重构恒等式与 dtype 保持 | 基线 |
| `probe_memmap.py` | `output_memmap=True` 契约与 memmap 清理 | BUG-08 |
| `probe_emd_faster.py` / `probe_emd_faster2.py` | `faster=True/False` 分离质量对比（含 PyEMD 对照） | BUG-01 |
| `probe_emd_end_diag.py` | 给 `end()` 打点统计拒绝原因 | BUG-01 |
| `probe_emd_end_control.py` | 用 PyEMD 判据替换 `end()` 的对照实验 | BUG-01 |
| `probe_emd_end_matrix.py` / `probe_emd_end_matrix2.py` | 逐条判据消融，定位到“缺少 energy-ratio 判据” | BUG-01 |
| `probe_ceemdan_trace.py` | CEEMDAN 逐阶输出与残差频谱 | BUG-04 |
| `probe_ceemdan_noise.py` | CEEMDAN/ICEEMDAN 随 `noise_amp` 的质量扫描 | BUG-04 |
| `probe_ceemdan_pyemd_eps.py` | 与 PyEMD CEEMDAN（同 epsilon）对照 | BUG-04 |
| `probe_seed_api.py` | 局部/全局种子优先级、`set_seed` 类型 | BUG-11, BUG-16 |
| `probe_slepian_memory.py` | Slepian 后端选择 / `sym=False` 阶数 / 缓存 / memmap 清理 | BUG-08, BUG-09, BUG-10 |
| `probe_options.py` | EWT/SSA/VMD 分支选项矩阵 | BUG-14 |
| `probe_options2.py` | LMD/FMD/MEMD/EFD/CEEFD 选项矩阵 | 基线 |
| `probe_mirror_poly.py` | `mirror` 各模式结构不变量、`fast_poly` | BUG-13 |
| `probe_poly_blcse.py` | `fast_poly` 良态对照 + BLCSE 最小复现信号 | BUG-13 |
| `probe_envelope.py` | `envelope` 四种策略与参数校验 | BUG-12 |
| `probe_edge_signals.py` | 15 方法 × 短信号/常量/零/冲激/斜坡/阶跃/极大幅值矩阵 | 基线 |
| `probe_workers.py` | 并行 worker 函数（不经过管道，绕开沙箱限制） | 基线 |
| `probe_parallel.py` | `parallel=True` 端到端（**本机沙箱不可用**，见下） | 不列入缺陷 |
| `probe_utils_numeric.py` | Hilbert / Slepian 数值对照 scipy | 基线 |
| `probe_monotony_peaks.py` | `monotonic` / `find_peaks` 与 numpy/scipy 参考实现模糊测试 | 基线 |
| `probe_emd_vs_pyemd.py` / `probe_ensemble_quality.py` | EMD/EEMD/CEEMDAN 与 PyEMD 的质量对照 | BUG-01/04 背景 |
| `probe_prefix.py` | `num_imf=-1` 与 `num_imf=k` 的前缀一致性 | 基线 |
| `probe_io_dtypes.py` | float16 / complex / `.npy` 路径输入 | 基线 |
| `probe_reconstruct.py` | 早期 `reconstruct()` 缺失复现（全方法 `AttributeError`） | BUG-03 |
| `probe_emd_ssa_internal.py` | EMD `mirror_mod` / `faster` / `pre_decompose_noise` + SSA 重建原语 | 基线 |
| `probe_alias.py` | 结果数组是否被后续调用/再次 `decompose` 改写 | 基线 |

### 仅用于定位、**不是证据**的中间脚本

* `probe_repro.py`、`probe_repro2.py`、`probe_state.py`、`probe_seed_equiv.py`：
  排查“门面/类是否等价、结果是否被后续调用改写”时的中间脚本。
  其中 `probe_seed_equiv.py` 的早期输出曾被误读（打印的是 `a vs b` / `a vs c`，
  不是 `b vs c`）；最终结论是**门面与类等价、结果不会被改写**（见
  `probe_alias.py` 与 `test_baseline_facade_matches_class`），这些脚本不作为缺陷证据。

## 未覆盖 / 环境限制

* **`parallel=True` 分支无法在本机执行**：DSH 沙箱禁止命名管道，裸
  `multiprocessing.Pipe()` 即报 `PermissionError: [WinError 5]`（与本库无关）。
  已用 `probe_workers.py` 在进程内直接调用 worker 函数验证其数值逻辑，端到端的
  父进程汇总代码未执行。
* **超大数组 / memmap 分流策略（>2 GiB）**未做端到端验证（受磁盘与内存预算限制）。
* 可选后端 `pyfftw` / `cupy` 未纳入（研究范围外；`vmdpy` / `ewtpy` 已在 venv 中）。
* 2 个原测试跳过、1 个 xfail 属项目原有状态，未计入本次缺陷。

## 基线结果（2026-11-30）

```text
$ python -m pytest tests/base tests/utils tests/methods -q
1310 passed, 2 skipped, 1 xfailed, 1296 warnings in 37.31s

$ python -m pytest tests/bug_check/V1 -q
5 passed, 32 xfailed in 2.14s
```
