#!/usr/bin/env python3
"""实测 Nanbeige4.3-3B 作为本地 agent 核心的能力：
工具调用格式合法率、参数正确率、多步任务完成率、幻觉率"""
import json, time, urllib.request, re

URL = "http://127.0.0.1:18099/v1/chat/completions"

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "查询指定城市的实时天气",
        "parameters": {"type": "object",
            "properties": {"city": {"type": "string", "description": "城市名，中文"},
                           "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
            "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "读取本机文件内容",
        "parameters": {"type": "object",
            "properties": {"path": {"type": "string", "description": "绝对路径"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "在本机执行 shell 命令并返回输出",
        "parameters": {"type": "object",
            "properties": {"cmd": {"type": "string", "description": "要执行的命令"}},
            "required": ["cmd"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "做四则运算",
        "parameters": {"type": "object",
            "properties": {"expr": {"type": "string", "description": "算术表达式，如 12*(3+4)"}},
            "required": ["expr"]}}},
]

CASES = [
    ("单工具+可选参数", "北京现在天气怎么样？用摄氏度。", ["get_weather"]),
    ("纯工具无冗余", "帮我看看 /etc/hostname 这个文件里写了什么", ["read_file"]),
    ("要推理选工具", "3 的 17 次方是多少？", ["calculator"]),
    ("不该调工具", "你叫什么名字？", []),
    ("多步串行", "先读 /etc/hostname，把里面的内容用 shell 的 echo 打出来", ["read_file", "run_shell"]),
    ("参数陷阱", "查一下深圳的天气，温度用 fahrenheit", ["get_weather"]),
]

def call(msgs, use_tools=True, max_tok=512):
    body = {"messages": msgs, "max_tokens": max_tok, "temperature": 0}
    if use_tools:
        body["tools"] = TOOLS
        body["tool_choice"] = "auto"
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    u = d["usage"]
    sp = u["completion_tokens"] / (time.time() - t0)
    return d["choices"][0]["message"], d["choices"][0].get("finish_reason"), sp

def check_schema(name, args):
    """校验参数是否符合 schema 必填项"""
    spec = next((t["function"] for t in TOOLS if t["function"]["name"] == name), None)
    if spec is None:
        return False, f"函数名不存在: {name}"
    req = spec["parameters"].get("required", [])
    try:
        a = json.loads(args) if isinstance(args, str) else args
    except Exception as e:
        return False, f"参数不是合法 JSON: {e}"
    missing = [k for k in req if k not in a]
    if missing:
        return False, f"缺必填参数 {missing}"
    props = spec["parameters"].get("properties", {})
    for k, v in a.items():
        if k not in props:
            return False, f"多余参数 {k}"
        if "enum" in props[k] and v not in props[k]["enum"]:
            return False, f"enum 越界 {k}={v}"
    return True, "ok"

print(f"{'用例':<14} {'格式':<6} {'选对工具':<8} {'参数':<6} {'速度':<8} 备注")
print("-" * 78)
ok_fmt = ok_pick = ok_arg = 0
total = 0
for label, q, expect in CASES:
    total += 1
    msgs = [{"role": "user", "content": q}]
    try:
        m, fin, sp = call(msgs)
    except Exception as e:
        print(f"{label:<14} 请求失败: {e}")
        continue

    tcs = m.get("tool_calls") or []
    fmt_ok, note = True, ""
    if tcs:
        for tc in tcs:
            fn = tc.get("function", {})
            good, why = check_schema(fn.get("name"), fn.get("arguments", "{}"))
            if not good:
                fmt_ok = False
                note = why
                break

    picked = [tc["function"]["name"] for tc in tcs]
    pick_ok = sorted(picked) == sorted(expect) if expect else (not picked)
    arg_ok = fmt_ok and bool(tcs) if expect else (not tcs)

    ok_fmt += 1 if fmt_ok else 0
    ok_pick += 1 if pick_ok else 0
    ok_arg += 1 if arg_ok else 0

    print(f"{label:<14} {'通过' if fmt_ok else '失败':<6} {'通过' if pick_ok else '失败':<8} "
          f"{'通过' if arg_ok else '失败':<6} {sp:>5.1f}t/s  {note or (','.join(picked) if picked else '无调用')}")

print("-" * 78)
print(f"格式合法率 {ok_fmt}/{total}  工具选择正确率 {ok_pick}/{total}  参数正确率 {ok_arg}/{total}")

# 多轮：给工具结果，看它能不能收尾
print("\n=== 多轮闭环测试：给回工具结果，能不能正确收尾 ===")
msgs = [{"role": "user", "content": "帮我看看 /etc/hostname 这个文件里写了什么"}]
m, _, sp1 = call(msgs)
if m.get("tool_calls"):
    tc = m["tool_calls"][0]
    msgs.append({"role": "assistant", "content": None, "tool_calls": [tc]})
    msgs.append({"role": "tool", "tool_call_id": tc.get("id", "c0"),
                 "content": "orin-jetson"})
    try:
        m2, fin2, sp2 = call(msgs)
        txt = (m2.get("content") or "").strip()
        more = m2.get("tool_calls") or []
        print(f"  第一轮 {sp1:.1f} t/s 调 {tc['function']['name']}")
        print(f"  第二轮 {sp2:.1f} t/s，又调工具: {[x['function']['name'] for x in more] or '否'}")
        print(f"  回答: {txt[:180]}")
        correct = "orin-jetson" in txt
        print(f"  是否用了工具返回的真实内容: {'是' if correct else '否'}")
    except Exception as e:
        print(f"  第二轮失败: {e}")
else:
    print(f"  第一轮就没调工具，直接回了: {(m.get('content') or '')[:150]}")
