# Vision API 请求流程 — 2B 视觉服务 (llama-server 18082)

实测 2026-08-12：主模型不支持视觉时，用本机 Qwen3.5-2B vision（qwen3.5-2b-vision-64k.Q4_K_M.gguf，端口 18082）直接 API 看图的完整流程。

## 流程（三步）

1. **先查已有服务，别急着启动**
   ```bash
   ss -tlnp 2>/dev/null | grep 18082
   curl -s -m 5 http://127.0.0.1:18082/v1/models
   ```
   服务可能已在运行（自启/残留进程）。`llama-server` **不在 PATH**（`which llama-server` 为空），必须用全路径：
   `/home/orin/llama.cpp/build/bin/llama-server`。启动第二个实例会报 `llama-server: 未找到命令`。

2. **等就绪再发请求** — 模型加载中返回：
   `{"error":{"message":"Loading model","type":"unavailable_error","code":503}}`
   ```bash
   for i in $(seq 1 60); do
     s=$(curl -s -m 3 http://127.0.0.1:18082/v1/models | head -c 60)
     if echo "$s" | grep -qv "Loading model"; then echo READY; break; fi
     sleep 2
   done
   ```
   大图/异常请求会让 worker 崩溃并触发重新加载——崩溃后同样会回到 503，要再等一次。

3. **图片先缩小再发（关键坑）**
   - 手机原图（1279×1706，base64 ~170KB）→ `Remote end closed connection without response`（服务端直接断开）
   - 缩小到 ≤768 宽（base64 ~33KB）→ 正常返回
   ```bash
   ffmpeg -y -i img.jpg -vf "scale=768:-1" img_small.jpg
   ```
   - **2026-08-15 实测补充：缩小后仍可能把服务打进 503 "Loading model" 卡死态**——960×1282 原图先断连，缩到 512×684 再发依然 503，curl /health 一直 loading，等多久都不恢复。**此时直接重启 systemd 服务，别干等**：
     ```bash
     sudo systemctl restart hermes-qwen-vision.service
     # 然后轮询 /health 到 {"status":"ok"}（约 1-2 分钟）
     ```
   - 经验法则：**能先缩多小就缩多小（512 宽以内最稳）**；服务卡死后重启比重快。注意 **unit 名会变**（历史名 `hermes-qwen-vision` 已不存在，`systemctl status` 会答 `Unit ... could not be found`），重启前先 `systemctl list-units --all | grep -i vision` 确认实体名。

## 图像 token 才是上下文杀手（不只是「大图断连」）

图像按 patch 展开成 image token，**原图分辨率直接吃 ctx**，所以「发得出去」和「答得出来」是两件事：

| 原图 | image token | `-c 4096` 下结果 |
|---|---|---|
| 2480×3508（A4 扫描） | **4057** | 顶满 ctx → `finish_reason=length`、`content` 空 |
| 706×1000（长边缩到 1000） | **707** | 正常出答案 |

- 发图前一律 `img.thumbnail((1000,1000))`（PIL，长边 ≤1000）。**缩图是最大的一档提速**，比调 `max_tokens` 有用得多——`max_tokens` 从 200 加到 1500 也救不回被 ctx 挤掉的空间。
- 请求耗时的典型拆分（2B / 707 token 输入、关 thinking）：图像解码 **~740 ms** + prefill **~1.6 s** + 生成 **~1.8 s**，合计 3–4 s。**慢在图理解，不在出字**——把图缩小比换模型见效快。

## 本地代理会劫持 127.0.0.1 请求

python `urllib` 会读 `http_proxy`/`https_proxy`，把 `127.0.0.1:18082` 也塞给代理，报 `ConnectionRefusedError: [Errno 111] Connection refused`；而同一个端口 `curl` 正常（curl 对 localhost 走 no_proxy）。**不是服务挂了。**

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export no_proxy="127.0.0.1,localhost"
```

判据：`curl -s http://127.0.0.1:18082/health` 返回 ok 但 python 报 refused → 就是代理，别去查服务、别重启。

## 请求模板（python，直接调 API）

```python
import base64, json, urllib.request
with open('img_small.jpg', 'rb') as f:
    b64 = base64.b64encode(f.read()).decode()
data = {
    'model': 'qwen3.5-2b-vision-64k.Q4_K_M.gguf',
    'messages': [{'role': 'user', 'content': [
        {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
        {'type': 'text', 'text': '描述图片内容，读出上面的文字'}
    ]}],
    'max_tokens': 800
}
req = urllib.request.Request('http://127.0.0.1:18082/v1/chat/completions',
    json.dumps(data).encode(), {'Content-Type': 'application/json'})
resp = json.loads(urllib.request.urlopen(req, timeout=240).read())
print(resp['choices'][0]['message']['content'])
```

注意：`vision_analyze` 工具与该模型不兼容（Qwen3.5 chat template 只接受 `text` 类型，报 `unknown variant 'image_url'`）——必须走上面的直接 API。

## 2B 模型的能力边界

- ✅ 场景描述、大号文字（展品说明牌级别）
- ❌ 小字铭文 OCR（银器/古物上的铸字）——返回空内容
- 补救：裁剪放大目标区域再试：
  ```bash
  ffmpeg -y -i img.jpg -vf "crop=W:H:X:Y,scale=1000:-1" img_crop.png
  ```
  若放大后仍读不出（实测小铭文失败），**别反复重试**——直接凭上下文/领域知识回答用户，说明模型读不清。
- 首次视觉请求 ~30-45s（mmproj 加载），后续 ~即时。
