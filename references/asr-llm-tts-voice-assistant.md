# ASR + LLM + TTS 语音助手链路（Jetson + reSpeaker Flex XVF3800）

2026-08-21 实测部署。完整离线语音交互：麦克风 → ASR → LLM → TTS → 喇叭。
成品脚本：`/home/orin/yolo_env/voice_assistant.py`（按回车录音 → 识别 → 回答 → 中文女声播放）。

## 架构与选型（对应 Seeed 官方教程 5.6-ASR-LLM-TTS-Pipeline）

```
reSpeaker Flex (耳朵, USB UAC 2.0 即插即用)
  ↓ plughw:2,0 @16kHz
[ASR] FunASR paraformer-zh (阿里魔搭, 中文识别强)
  ↓ 文字
[LLM] Ollama Qwen3.5-2B (本地)
  ↓ 文字
[TTS] Coqui tts_models/zh-CN/baker/tacotron2-DDC-GST (中文女声)
  ↓ wav
aplay 播放 (reSpeaker/板载声卡)
```

Seeed 官方两个方案：① FunASR + Ollama + Coqui（Orin Nano 8GB 可行，本机选这个）；
② NVIDIA Riva + Llama2 7B（要 AGX 32GB，别碰）。
官方 Quick Start 是给 Reachy Mini 机器人写的，只需核心管线，跳过硬件 daemon。

## reSpeaker Flex XVF3800 关键事实

- **USB UAC 2.0 标准声卡，即插即用，无需驱动**（XMOS 语音处理器板载 AEC/AGC/DoA/波束成形/VAD/5m 远场拾音）
- 录音设备名必须用 **`plughw:2,0` 前缀**（自动采样率/格式转换），直接用 `hw:2,0` 会因参数不匹配失败；card 号以 `arecord -l` 为准
- 采样率 **16000**（语音识别标准），声道数：Flex 是 **2ch 立体声**（旧 4-Mic v2.0 才是 4ch，别照抄旧避坑文）
- 双 USB 连接：USB-C 和 PH2.0 锁扣都支持 UAC 2.0 + DFU 固件升级
- 无 reSpeaker 时链路可测：用 Coqui 合成一段已知音频 → FunASR 识别（闭环测试）

## FunASR 安装（pip resolver AssertionError 绕行）

`pip install funasr modelscope` 会撞 pip 解析器 bug（`AssertionError: len(weights) == expected_node_count`）：
**先 `pip install funasr --no-deps`，再逐个补依赖**：
torch_complex, modelscope, transformers, umap-learn, omegaconf, kaldiio,
sentencepiece, rapidfuzz, librosa, oss2, jieba, torchaudio==2.6.0（匹配本机 torch 2.6.0 CPU 版）

模型加载（首次下载 ~1GB，ModelScope 国内源快）：
```python
from funasr import AutoModel
model = AutoModel(model='paraformer-zh', model_revision='v2.0.4', disable_update=True)
res = model.generate(input='x.wav', batch_size_s=60)
text = res[0]['text']
```

## Coqui TTS 两个必踩坑（torch 2.6 + 中文）

1. **torch 2.6+ 默认 `weights_only=True` 拒加载 TTS 旧模型**（RAdam/defaultdict/dict 逐个报 Unsupported global）。
   逐个 `add_safe_globals` 是打地鼠——**直接设环境变量全局关闭**：
   `os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"`（模型来自 Coqui 官方，可信源）
2. **中文 `split_sentences=True` 会 bug**：报 `ValueError: You need to define either text ... or reference_wav`，
   实际是中文标点分句后 text 变空。**必须 `tts(text=..., split_sentences=False)`**。
3. `tts_to_file()` 会莫名失败；用 `tts()` 拿 wav 数组 + `soundfile.write(out, wav, samplerate=22050)` 自己写文件更稳。

## 内存/GPU 现实约束

- 8GB Orin 上 FunASR(~1GB 模型) + Ollama + Coqui **不能同时全 GPU**；FunASR/Coqui 用 `gpu=False` 跑 CPU 就够（合成 ~9s/句可接受）
- Ollama 若 CMA 被 Open WebUI 容器占用 → `cudaMalloc failed: OOM`（NvMap error 12）→ 临时 `OLLAMA_NUM_GPU=0` CPU 模式绕过；**CPU 模式只是临时逃避**，正确做法是先停 Open WebUI 再回 GPU（见 ollama-edge 的 open-webui-jetson.md）
- 视觉服务（18082）与 Open WebUI/Ollama 也抢 CMA：看图前先 `docker stop open-webui && systemctl stop ollama`

## 验证方法

- LLM+TTS 链路（不录音）：`python3 voice_assistant.py --text "你好"`（Qwen 答 → 中文女声 → aplay）
- ASR 闭环：Coqui 合成"今天天气怎么样" → FunASR 识别 → 应识别出主体（**合成音会有幻觉尾词**如"哦呀的样样样"——TTS 音质问题，真人 reSpeaker 输入不会这样，别误判为 ASR 故障）
- 全链路：`python3 voice_assistant.py` 按回车说话（需 reSpeaker 插入）
