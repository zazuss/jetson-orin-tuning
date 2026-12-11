#!/usr/bin/env python3
"""按内容类型扫投机解码接受率：中文闲聊 / 英文问答 / 代码 / 数学"""
import json, time, os, urllib.request

PORT = os.environ.get("PORT", "18099")
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"

CASES = [
    ("中文闲聊", "随便聊聊你今天的状态，说说你觉得对话时最需要注意什么。"),
    ("英文问答", "Explain in detail how speculative decoding works and why it speeds up inference."),
    ("代码生成", "Write a complete Python implementation of a binary heap with push, pop, and heapify. Include docstrings."),
    ("数学推理", "Solve step by step: A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed for the whole trip? Show all work."),
    ("JSON输出", "Generate a JSON array of 10 fictitious employee records with fields id, name, department, salary, and email."),
]

def run(prompt, max_tok=256):
    body = json.dumps({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tok,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    wall = time.time() - t0
    u = d.get("usage", {})
    pt = u.get("prompt_tokens", 0)
    ct = u.get("completion_tokens", 0)
    tim = d.get("timings", {}) or {}
    dec = tim.get("predicted_per_second")
    pre = tim.get("prompt_per_second")
    if not dec:
        dec = ct / wall if wall > 0 else 0
    draft_n = tim.get("draft_n")
    draft_acc = tim.get("draft_n_accepted")
    acc_rate = (draft_acc / draft_n) if (draft_n and draft_acc is not None) else None
    return pt, ct, wall, dec, pre, draft_n, draft_acc, acc_rate

print(f"端口 {PORT}｜max_tokens=256｜temperature=0\n")
print(f"{'类型':<8} {'prompt':>6} {'out':>5} {'decode':>8} {'prefill':>8} {'草稿':>6} {'接受':>6} {'接受率':>7}")
print("-" * 72)
rows = []
for name, p in CASES:
    try:
        pt, ct, wall, dec, pre, dn, da, ar = run(p)
        ar_s = f"{ar:.1%}" if ar is not None else "-"
        dn_s = str(dn) if dn is not None else "-"
        da_s = str(da) if da is not None else "-"
        print(f"{name:<8} {pt:>6} {ct:>5} {dec:>7.2f} {pre or 0:>7.1f} {dn_s:>6} {da_s:>6} {ar_s:>7}")
        rows.append((name, dec, ar))
    except Exception as e:
        print(f"{name:<8} 失败: {e}")

if rows:
    print("-" * 72)
    vals = [r[1] for r in rows]
    print(f"平均 decode: {sum(vals)/len(vals):.2f} t/s  最高: {max(vals):.2f}  最低: {min(vals):.2f}")
