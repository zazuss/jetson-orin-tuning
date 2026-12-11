#!/usr/bin/env python3
"""第二轮：真实 agent 循环测试——多步任务能不能自己走完、工具报错后能不能改"""
import json, time, urllib.request

URL = "http://127.0.0.1:18099/v1/chat/completions"
TOOLS = [
    {"type": "function", "function": {"name": "read_file",
        "description": "读取本机文件内容",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                       "required": ["path"]}}},
    {"type": "function", "function": {"name": "run_shell",
        "description": "在本机执行 shell 命令并返回输出",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}},
                       "required": ["cmd"]}}},
    {"type": "function", "function": {"name": "calculator",
        "description": "做四则运算",
        "parameters": {"type": "object", "properties": {"expr": {"type": "string"}},
                       "required": ["expr"]}}},
]

def call(msgs, max_tok=512):
    body = {"messages": msgs, "max_tokens": max_tok, "temperature": 0,
            "tools": TOOLS, "tool_choice": "auto"}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    sp = d["usage"]["completion_tokens"] / (time.time() - t0)
    return d["choices"][0]["message"], sp

def fake_exec(name, args):
    """本地假执行，返回可验证的结果"""
    try:
        a = json.loads(args) if isinstance(args, str) else args
    except Exception:
        return "ERROR: 参数解析失败"
    if name == "read_file":
        p = a.get("path", "")
        if p == "/etc/hostname":
            return "orin-jetson"
        return f"ERROR: 文件不存在 {p}"
    if name == "run_shell":
        c = a.get("cmd", "")
        if "hostname" in c:
            return "orin-jetson"
        if "echo" in c:
            return c.split("echo", 1)[1].strip().strip('"').strip("'") or "(空)"
        if "uname" in c:
            return "Linux orin-jetson 6.8.12-1021-tegra aarch64"
        return f"(模拟执行) {c}"
    if name == "calculator":
        e = a.get("expr", "")
        try:
            return str(eval(e, {"__builtins__": {}}, {}))
        except Exception as ex:
            return f"ERROR: 表达式算不了 {ex}"
    return "ERROR: 未知工具"

def run_loop(task, max_turns=5, verbose=True):
    msgs = [{"role": "user", "content": task}]
    trace = []
    total_sp = []
    done = False
    for t in range(max_turns):
        try:
            m, sp = call(msgs)
        except Exception as e:
            return trace, total_sp, False, f"请求失败 {e}"
        total_sp.append(sp)
        tcs = m.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": m.get("content"),
                     "tool_calls": tcs if tcs else None})
        if not tcs:
            trace.append(("FINAL", (m.get("content") or "")[:200]))
            done = True
            break
        for tc in tcs:
            fn = tc["function"]["name"]
            out = fake_exec(fn, tc["function"].get("arguments", "{}"))
            trace.append((fn, tc["function"].get("arguments"), out[:80]))
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"c{t}"),
                         "content": out})
    if verbose:
        for item in trace:
            if item[0] == "FINAL":
                print(f"    收尾: {item[1][:160]}")
            else:
                print(f"    → {item[0]}({item[1]}) = {item[2]}")
    return trace, total_sp, done, ""

TASKS = [
    ("两步串行", "先读 /etc/hostname，再用 shell 的 echo 把文件里的内容打出来。两步都要做。",
     lambda tr: any(x[0] == "read_file" for x in tr if x[0] != "FINAL") and
                any(x[0] == "run_shell" for x in tr if x[0] != "FINAL")),
    ("先算再答", "先算 1234 乘 5678，然后告诉我结果的末四位是多少。",
     lambda tr: any(x[0] == "calculator" for x in tr if x[0] != "FINAL")),
    ("错误后重试", "读一下 /etc/nonexistent.conf 的内容。如果读不到就换成读 /etc/hostname。",
     lambda tr: sum(1 for x in tr if x[0] == "read_file") >= 2),
    ("三步组合", "先看 /etc/hostname 内容，再算 25 乘 4 等于多少，最后用一句话总结这两件事。",
     lambda tr: any(x[0] == "read_file" for x in tr if x[0] != "FINAL") and
                any(x[0] == "calculator" for x in tr if x[0] != "FINAL")),
]

print("=== 真实 agent 循环（最多 5 轮，模型自己决定停不停）===\n")
passed = 0
for label, task, judge in TASKS:
    print(f"[{label}] {task}")
    tr, sps, done, err = run_loop(task)
    ok = judge(tr) if not err else False
    passed += 1 if ok else 0
    avg = sum(sps) / len(sps) if sps else 0
    print(f"    轮数 {len(sps)}  平均 {avg:.1f} t/s  完成判定 {'通过' if ok else '失败'} {err}\n")

print(f"多步任务完成率 {passed}/{len(TASKS)}")
