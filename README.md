# GMCR 重建与刻度评价

基于原 GMCR_8mm 的 ex_all_kb.py。保留原始 KB4 标定文件、自动圆心、手动圆心、光流诊断和三组重建图。适配原生 1920×1080 输入，读取实际帧率，每帧处理。文件名中的 30、40、50、60 是扫描速度 mm/s。工程不包含原始视频或实测成绩。

## 1　已运行 TubeStitch_1080p30 的 metric 对比

在解压后的 GMCR_Eval 目录打开终端，使用 Python 3.11 或 3.12。以下示例假设两个工程目录并排，原视频在 ../TubeStitch_1080p30/input，基线结果在 ../TubeStitch_1080p30/results。替换为实际路径即可。运行前请关闭对应的 Excel 工作簿。

```bash
python -m pip install -r requirements.txt
python batch.py --input ../TubeStitch_1080p30/input --baselines ../TubeStitch_1080p30/results --out gmcr_results --runs 5 --threads 1 --warmup 20
```

- 只做某一速度可在命令末尾加 --speed 30，也可传 --speed 30 40 50 60。
- 从每组基线的 meta.json、config.json 读取文件名、真实帧率、圆心、速度、原始帧范围、管径、周向宽度、角起点、KB4 标定和刻度区域。排除 paper。基线结果不会被重写。这一入口只支持 1080p KB4 版的基线结果，早期低分辨率经验拟合结果不能混用。
- 每组视频只运行一套 GMCR 对照，若两个基线参数冲突将提示单独处理。请确保同名文件内容相同。批量模式默认关闭额外光流，可加 --with-flow。重跑时换一个 --out，以保留上一轮人工标注。
- 打开 gmcr_results/summary.xlsx 查看合并表。每个视频的独立结果在“速度_文件名”子目录内。三套输出分别独立计时。默认合并表的共同区间对所有纳入的方法求交集。
- 只比较两种基线和完整 GMCR 时，执行下列命令重新汇总，无需重建。若仅做三组消融，指定 --methods legacy matched_band gmcr_kb。

```bash
python summary.py gmcr_results ../TubeStitch_1080p30/results --methods ptsad lhoo gmcr_kb --out main_table
```

报告输入仅包含同一实验批次。若路径下有多次重复实验，避免重复计入同一序列。summary.py 默认排除 paper，参数 --include-paper 可单独列出该版本。对于帧范围、圆心、输入尺寸、帧率、管径、参考长度和周向宽度不同的序列，程序不会生成它们之间的共同区间指标。合并只能帮助整理数值，仍需核查镜头参数、标尺编号、运行环境和取样条件。

## 2　单视频用法

沿用一个基线的输入参数，指定具体包含 meta.json 的结果子文件夹。

```bash
python ex_all_kb.py ../TubeStitch_1080p30/input/30mm-s_ahead.MP4 --from-baseline ../TubeStitch_1080p30/results/30_metric_ptsad --out test30 --no-flow --runs 5
```

独立运行时可手工输入参数。以下文件名均为示例。

```bash
# 与 1080p metric 版对齐周向宽度和默认采样参考位置。省略圆心则从选段自动估计
python ex_all_kb.py 30mm-s_ahead.MP4 --speed 30 --metric --no-flow --out metric30
# 原始 GMCR 尺寸与几何设置
python ex_all_kb.py 30mm-s_ahead.MP4 --speed 30 --out original30
# 无刻度的实际工业管孔只测性能、输出图像和光流自洽性
python ex_all_kb.py industrial.mp4 --speed 60 --no-ruler --out industrial60
```

- --center CX CY 的输入顺序是列、行，兼容原版。--center-rc ROW COL 的顺序是行、列，兼容 TubeStitch。省略时从有效区间均匀取 6 帧，暗区分割、RANSAC 拟合、Huber 精修、距离过滤后取中位数。手动和自动结果都写 centers.csv。源视频中若有较长的出入管或停顿，建议显式给出匀速选段。
- --frames FIRST END 按 0 起算，右端不含。也可用 --start 和 --end 指定秒数。保证不同方法能同时看见 0 与 250 mm 标记，给两端留出足够余量。不同采样带的覆盖位置可能相差数毫米。
- --from-baseline 会自动启用 --metric，并锁定输入设置，不要同时手工指定圆心、速度、起止帧、直径或宽高。
- 直接调用的原参数为 --width 3000 --height 1000 --ratio 0.5。--metric 时默认 width=1000，height=333，按原宽高比例调整旧方法的径向网格。height 控制 legacy 的半径步长，非单帧输出列数。完整 GMCR 的列数由每帧行程和周向采样密度决定。原始 3000 与适配 1000 不宜混成一组计时。
- --metric 默认以 234 px 为内边界，以成像支持域内的有效半径为外边界计算参考深度，起始角为 −0.124 圈。GMCR 仍只重采样该帧所需的条带，视觉方法需先生成匹配窗口。两种方法均使用 KB4 几何，处理量与位移来源不同。
- calibration.json 来自此前的 8 mm 棋盘格标定，默认管径 17.73 mm。更换焦距、相机、缩放或裁剪后要用匹配的标定参数。当前模型用共享中心近似同轴，主点与管孔中心不是同一个量。时间戳跳变大于 20% 时中止，不把丢帧拼成连续位置。

## 3　各图和数据表

| 子目录 | 含义 |
|---|---|
| legacy | 原始 GMCR-Uncal 的等像素条带。最终不按目标长度缩放 |
| matched_band | 保持 legacy 实际条带中心的标定重采样，用来控制采样位置 |
| gmcr_kb | KB4 与速度引导的物理等距采样，完整方法 |

如果原始采样带超出标定有效范围，matched_band 会跳过并在 tube_check.json 中注明。根目录同名 PNG 保留原先的查看入口。每个子目录中有 panorama.png、ticks_overlay.png、accuracy.json、ticks.csv、intervals.csv、drift_curve.pdf、timing.csv、repeats.csv、config.json、meta.json 等。光流诊断仅用于检查位移自洽性，不能当作独立物理真值。

汇总表可直接查看以下字段。

| 字段 | 解释 |
|---|---|
| length_mm / signed_mm / abs_mm / relative_pct | 首尾标记实测长度、带符号偏差、绝对误差、相对误差百分数 |
| 1mm 与 10mm 下的 n、valid_pct | 有效区间个数与占比。默认最多 250 和 25 个 |
| mae / rmse / p95 / max | 毫米误差的平均绝对值、均方根、绝对误差 95 分位及最大绝对值 |
| drift_mm | 相对于 0 mm 标记的轴向漂移，汇总时排除原点 |
| ms_per_frame / fps_equiv | 平均单帧耗时与等效吞吐量 |
| frame_std_ms / p95_ms / run_std_ms | 各轮帧耗时标准差均值、各轮帧耗时 P95 均值、各轮均值标准差 |
| measurable_pct | 两端标记可在同一连续片段测量的序列比例。不能替代完整性人工评判 |
| repeat_pct | 可选手动核实重复刻线数占参考刻线数的比例。没有单独统计缺失率 |

时间取 perf_counter_ns。每个方法顺序执行，各轮独立解码，仅计 LUT 重采样、列定位与全景写入。排除解码、圆心、映射初始化、光流、刻度定位、画图和文件写入。每轮先对全部输入帧取平均，再对各轮取平均。等效吞吐量是 1000 除以平均毫秒。计时比较应在同一机器串行运行，并统一预热、线程和轮次。默认一次、预热 20 帧、单线程。原 GMCR 的光流不参与重建，正式计时可关闭。GMCR 不估计视觉匹配位移，故无视觉误匹配率。

## 4　评价口径和复核

默认有效区间 0–250 mm，细刻度 1 mm，主刻度 5 mm。GMCR 每帧前进 Δz=v/f，每帧写入 N 列，名义尺度 δ=Δz/N。三组 GMCR 都用各自的输出网格 δ。全局长度为 (x250−x0)δ，局部误差为 (xj−xi)δ−(j−i)。比较相邻真实编号及 0–10、10–20 等非重叠区间。漂移为 (xi−x0)δ−i。程序不以全景宽度乘比例代替首尾间距，不以 250 mm 回调尺度。结果反映给定运动参数下的标尺重建一致性，不能单凭其反推独立的真实扫描速度。

固定角区间的灰度峰只用于提出候选。受角度、反光和模糊影响，默认区域未必覆盖你的标尺。ruler.json 中 long_sector、fine_sector、cross_sector 均为原图从右向下顺时针的一圈比例。可用 --ruler-config other.json 指定设置；复用基线时默认读取基线中的 eval。优先检查 ticks_overlay.png 和 profiles.csv。相邻主刻度之间仅在两个角区都找到四个一致的细刻线峰时计算 1 mm 结果。自动无法可靠确定编号时保留空值。不要把空值填成 0，也不要按平均间距补点。

自动结果标为 auto_review_required。先放大检查 0、250 和全部长刻线。如需修正，以下步骤仅重算评价，不重新拼接。

```bash
python edit_ticks.py test30/gmcr_kb
python evaluate.py test30/gmcr_kb --ticks test30/gmcr_kb/manual.csv
python summary.py test30 --out test30
```

窗口内按 a/d 切换相邻编号，q/e 跳 10 个编号，g 在终端输入编号，关闭缩放和平移后左击目标位置，x 删除，w 保存。无图形界面时将 ticks_auto.csv 复制为 manual.csv，按真实编号修改 x_px，无法判断则留空。--repeat-count 后接手工确认的重复刻线数，未核实留空。汇总时若需和基线合并，请重用第 1 节 summary.py 命令。各方法只在自己的全景上标注，不能照搬其他方法的像素坐标。

## 5　论文记录建议与程序验证

明确标注 PTSAD-metric 和 LHOO-metric 的共享几何预处理、分辨率及参数适配。若只采用 metric 做主表，建议附录保留原论文尺寸配置的可测率和典型失败样例。对比局部误差时同时展示各自可测区间数和共同区间的误差。不要将配置差异全部解释成标定本身的影响。

运行 python -m unittest -v 可检查已知偏差、断点、不完整编号、自动刻度及共同区间。开发时使用旧版的工业短视频核对了默认三张图的一致性，并用合成数据检查了 1080p 30 fps 的接口与评价。未用你的本地 1080p 标准刻度管生成论文实验数据。
