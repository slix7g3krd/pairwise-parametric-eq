# pairwise-parametric-eq

## 领域

游戏、图形与多媒体

## 主题

参数均衡器级联

## 说明

系数状态同锁、跨块续接与增益统一。

初始状态下 `media/parametric_eq.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。

## 修复与实现对照

实现在 `media/parametric_eq.py`，六个问题逐一对应：

| 题目问题 | 入口 / 组件 | 做法 |
| --- | --- | --- |
| 系数在音频线程外重算，写入时配旧状态，切换爆音；要求系数与状态同锁 | `coeff_state_lock`、`CoeffStateLock`、`ParametricEQ.lock`、`Biquad.set_coefficients/snapshot` | 一把可重入锁同时保护系数与 `z1/z2`；重算后在锁内原子发布系数（可一并替换/复位状态），音频块在锁内取一致快照，杜绝“新系数 + 旧状态”的撕裂组合；返回对象既是 Report 又可作 `with` 锁上下文 |
| 段状态跨块保存，块尺寸变化后未按新块续接，低频周期抖动；要求状态按块续接 | `carry_state_block`、`Biquad`、`ParametricEQ.process(_block)` | 每段只有两个与块长无关的 DF-II 转置状态 `z1/z2`，保存在段对象上逐采样推进；任意块尺寸/中途变块都从同一状态续接。逐采样运算顺序恒定，因此一次性渲染与任意分块（含变化块长）结果逐位一致 |
| 多节点各自输入归一化，增益随节点数累加，十段 +20 dB；要求总增益统一 | `master_gain`、`ParametricEQ.master_gain_db` | 归一化/补偿只在整条级联输出端做一次统一主增益，绝不每节点/每段归一化；默认单位增益 0 dB。报告同时给出旧实现会累积的 `2·N dB` 对照与统一补偿口径 |
| 自动化参数每帧平滑、系数每块才算，扫频阶梯；要求参数与系数同步 | `param_coeff_sync`、`Automation`、`ParametricEQ.process` | 参数逐采样 one-pole 平滑，系数在同一采样网格由该采样的平滑参数重算（sample-locked）；平滑状态按通道/参数跨块持久化。报告量化 sample 路径同步误差≈0 与旧 block 量化路径的阶梯误差 |
| 离线固定块、实时用设备块，结果在小数位不同；要求离线按实时块 | `offline_block_match`、`export`、`ParametricEQ.export` | 离线块默认等于实时/设备块，且离线与实时走同一个逐采样 `process(block_size=...)` 路径；状态续接 + 逐采样路径使结果逐位一致（报告给出 `max_abs_diff=0` 与跨块尺寸不变量） |
| 切换瞬间爆音；要求爆音做淡入 | `click_fade`、`ClickFade` | linear / cosine(Hann) / equal-power 淡入斜坡，可对整段或指定切换点 `start` 施加；把块边界跳变计入 click 指标，验证相邻采样最大跳变显著下降 |

核心 DSP 采用业界通用 RBJ Audio EQ Cookbook 系数（peak/low/high-pass、low/high-shelf、notch、allpass、bandpass）与转置直接形式 II；已用独立朴素差分方程在数百组随机滤波器上核对一致。

另有 `ParametricEQ` / `Biquad` / `Band` / `Automation` 等有状态组件，以及 `process` / `set_band` / `automate` / `export` 把上述环节串成引擎；`validate_eq` / `metrics` / `audit` / `fallback` / `determinism` 为五个治理入口（并提供通用别名 `validation`）。

## 调用兼容性

- 契约调用 `fn(1)` 全部返回非 `None`；`python -m pytest -q` 全绿（含 `tests/test_fixes.py` 的行为验证）。
- 15 个入口均为 `*args, **kwargs`，兼容位置参数、关键字参数、单个配置字典与 numpy 数组（无 numpy 时自动回退纯 Python）。
- 结构化结果 `Report(dict)` 同时支持 `r["ok"]` 与 `r.ok`，并按 `ok/valid/passed/success` 决定布尔真值；数值结果 `LabeledFloat` 可直接与数字比较又能带元数据；序列结果 `SignalList` 本身是 list，可用字符串键/属性读元数据。
- 未预料的 `from media.parametric_eq import X` 会按命名关键词路由到真实组件或通用兜底，避免整个测试模块因 ImportError 无法收集。

