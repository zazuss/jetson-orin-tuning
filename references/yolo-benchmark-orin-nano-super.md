# YOLO 帧率参考（Orin Nano Super，67 TOPS INT8 sparse）

> 数据来自 2026-08-01 国内引擎搜索汇总。估算值（基于 67 TOPS 与社区实测推导），非本机实测。
> 本机实测最快：ultralytics 导出 TensorRT engine，跑一遍 benchmark。

## 估算帧率（640 输入，TensorRT）

| 模型 | FP16 | INT8 |
|------|------|------|
| YOLOv8n | ~60-80 FPS | ~90-110 FPS |
| YOLOv8s | ~30-40 FPS | ~50-60 FPS |
| YOLOv8m | ~15-20 FPS | ~25-35 FPS |

## 社区实测锚点（网上找到的，标注来源）

- **CSDN 专栏实测**：Orin 上 v8n FP16 = 20ms ≈ 50 FPS；INT8 校准好 mAP 只掉 0.5%，速度再涨
- **华为云论坛**：Orin Nano 8GB 跑 YOLOv8-SAHI INT8 = 44-46ms ≈ 22 FPS（SAHI 是切片推理重型方案，普通模型快得多）
- **Orin NX 对照**：v8s FP16 = 30 FPS（NX 100 TOPS，比 Nano Super 强 2.5 倍）
- **旧 Nano 4GB 对照**：无 TRT 跑 v8n = 20+ FPS

## 影响因素（按权重）

1. 输入分辨率：640 → 320 快 3-4 倍（小目标丢失）
2. TensorRT engine vs PyTorch：TRT 快 2-3 倍
3. DeepStream 流水线（采集+推理+显示重叠）
4. MAXN_SUPER 已开满血（67 TOPS）

## "官方宣传 240 FPS" 的真相（用户 2026-08-01 问过，已查到具体出处）

用户记得的 "Orin 能到 240 FPS" 数字——**出处是 AGX Orin 32GB 的实测，不是 Nano Super**（Seeed wiki: YOLOv8-DeepStream-TRT-Jetson，英伟达硬件伙伴实测）：

| 设备 | 精度 | YOLOv8s 640 帧率 |
|------|------|-----------------|
| AGX Orin 32GB | FP32 | 139 FPS（7.2ms）|
| AGX Orin 32GB | INT8 | **313 FPS**（3.2ms）|
| AGX Orin 32GB | FP32 + DeepStream 显示 | 350 FPS（60Hz 显示器封顶假象）|

**结论：** 宣传 200-350 FPS 区间全是 **AGX Orin（275 TOPS）** 的 DeepStream 优化结果。Nano Super（67 TOPS）算力只有它 1/4，帧率也约 1/3-1/4——单模型 90-110 FPS 是 Nano Super 正常水平，与宣传不矛盾。

**回答口径：** 240 FPS 是 AGX Orin 开着 INT8 + DeepStream 跑的；Nano Super 跑不到，但 90-110 FPS 做比赛视觉绰绰有余。若用户再提 240：直接说"那是 AGX Orin 的实测，Nano Super 是 67 TOPS 只有它 1/4 算力"。

## LLM vs YOLO 瓶颈对比（用户 2026-08-01 问过）

| | YOLO | LLM |
|---|---|---|
| 单次计算量 | YOLOv8n 一帧 ~8.7 GFLOPs | 7B 模型一个 token ~14 TFLOPs（1600 倍）|
| 瓶颈 | 算力（TOPS）| **内存带宽** |
| 原因 | 卷积一次性算完一帧 | 自回归每 token 重读全部权重 |
| 关键指标 | 67 TOPS 能用多少 | 102 GB/s ÷ 权重大小 = 理论 tok/s |

用本机验证：YOLOv8n INT8 ~90-110 FPS（算力够）；Qwen 2B Q4（~1.1GB）→ 理论极限 102÷1.1 ≈ 92 tok/s，实测 28（带宽+解码效率）；7B Q4（~4GB）→ 理论极限 **25 tok/s**，这就是 Orin 跑 7B 慢的原因。

**一句话：** YOLO 是"一次算很多"吃算力（Nano Super 强项）；LLM 是"反复读权重"吃带宽（102 GB/s 是硬伤）。Jetson 是视觉板子，跑大模型靠量化+小模型硬撑。

## 比赛建议

- 视觉任务选 **YOLOv8n + INT8 + 640 输入** → 稳 60+ FPS，留算力给后处理/跟踪
- 本地导出 TRT engine 实测最准（`yolo export format=engine`）
- 注意：网上数字多为普通 Nano（20 TOPS dense）或 Nano Super 混用，67 TOPS 版会更好
