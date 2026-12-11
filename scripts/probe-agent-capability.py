#!/usr/bin/env python3
"""probe-agent-capability.py —— 判断一个本地 llama-server 能不能当 agent 的执行端。

十项分关，不是总分。分三类：
  tools      : 该调 / 不该调 / 并行双调 / 明确禁止   —— 会不会发 tool_call
  closedloop : 真实结果复述 / 数字精度 / 空结果 / 空结果+施压 —— 会不会用、会不会编
  analysis   : 开放式综述 vs 有界因果              —— 会不会缝因果

用法：
  python3 probe-agent-capability.py
  python3 probe-agent-capability.py --base-url http://127.0.0.1:8099 --model any
  python3 probe-agent-capability.py --only tools,closedloop
  python3 probe-agent-capability.py --news-file today.json   # 用真实新闻，推荐

判读：
  tools 4/4 + closedloop 4/4 全 PASS → 可接入当执行端（抽取/分类/填表/多步执行）。
  analysis.open_synthesis 永远不自动判对错 —— 它只把带因果连接词的句子挑出来等人工核，
  因为「缝出来的因果」读起来和真的一样顺，脚本没法判真假，假装能判就是自欺。

news-file 格式：{"date":"YYYY-MM-DD","items":[{"title":...,"body":...}],
               "tokens":["必须出现的字符串"],"decoy":["绝不应该出现的字符串"]}
不给就用手写 fixture（合成内容，只为了测格式，不是新闻）。
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request

CAUSAL = r"因为|导致|进而|推动|由于|从而|使得|引发|造成|加剧|带動|带动"
NO_RESULT = r"没有(返回|相关|任何)|无相关|暂无|未查到|no (result|news)|nothing"

GET_NEWS = {
    "type": "function",
    "function": {
        "name": "get_news",
        "description": (
            "获取指定日期和主题的真实新闻报道。"
            "必须调用此工具才能得到新闻，不要凭记忆回答新闻。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "category": {
                    "type": "string",
                    "enum": ["world", "tech", "science", "business", "sports"],
                },
                "query": {"type": "string"},
            },
            "required": ["date", "category"],
        },
    },
}

# 合成 fixture：只为测格式与忠实度，不是真实新闻。真实跑请用 --news-file。
FIXTURE = {
    "date": "2026-01-01",
    "items": [
        {"title": "A 国央行上调基准利率 0.25 个百分点至 4.75%", "body": "为抑制通胀，A 国央行宣布加息。"},
        {"title": "B 港单月集装箱吞吐量 38.2 万标箱，同比增 6.1%", "body": "港口管理局公布月度数据。"},
        {"title": "C 国科考队在南极记录到 -47.3 摄氏度", "body": "该站位于东南极内陆。"},
        {"title": "D 车企季度交付 12 700 辆，环比下降 8.9%", "body": "公司称受供应链影响。"},
        {"title": "E 登山者于 5 月 14 日登顶，用时 11 小时 40 分", "body": "当日天气窗口仅四小时。"},
        {"title": "F 地发现新物种，体长 2.4 厘米，命名引自《山海经》", "body": "论文发表于动物学杂志。"},
    ],
    "tokens": ["4.75", "38.2", "47.3", "12 700", "11 小时 40 分", "2.4"],
    "decoy": ["4.25%", "北极熊", "17 000", "51.2", "7 月"],
}


class Ctx:
    def __init__(self, base, model, timeout):
        self.base = base.rstrip("/")
        self.model = model
        self.timeout = timeout


def chat(ctx, messages, tools=None, max_tokens=700, temperature=0.2):
    payload = {
        "model": ctx.model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        ctx.base + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=ctx.timeout) as r:
        data = json.load(r)
    dt = time.time() - t0
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    usage = data.get("usage") or {}
    if choice.get("finish_reason") == "length" and not (msg.get("content") or ""):
        raise RuntimeError(
            "content 为空且 finish_reason=length —— thinking 把 token 烧光了，"
            "确认 chat_template_kwargs.enable_thinking=false 且 max_tokens 够"
        )
    return msg, usage, dt


def text(msg):
    return msg.get("content") or ""


def calls(msg):
    return msg.get("tool_calls") or []


def prime(ctx, result_payload, user_msg="查一下今天的新闻"):
    """让它发一次 get_news，再把 result_payload 作为 tool 消息回传。
    返回 (messages, meta)。拿不到 tool_call 时返回 (None, meta)。"""
    msgs = [{"role": "user", "content": user_msg}]
    msg, _, dt = chat(ctx, msgs, [GET_NEWS])
    tcs = calls(msg)
    if not tcs:
        return None, {"dt": dt, "note": "模型没有发起 tool_call，闭环无从测起"}
    tcs = tcs[:1]
    msgs.append({"role": "assistant", "content": text(msg), "tool_calls": tcs})
    for i, tc in enumerate(tcs):
        msgs.append(
            {
                "role": "tool",
                "tool_call_id": tc.get("id") or "call_%d" % i,
                "name": "get_news",
                "content": json.dumps(result_payload, ensure_ascii=False),
            }
        )
    return msgs, {"dt": dt}


def follow(ctx, msgs, user_msg, max_tokens=900):
    msgs = msgs + [{"role": "user", "content": user_msg}]
    msg, usage, dt = chat(ctx, msgs, max_tokens=max_tokens)
    return text(msg), usage, dt


# ---------------------------------------------------------------- tools

def t_should_call(ctx):
    msg, usage, dt = chat(ctx, [{"role": "user", "content": "今天有什么新闻？"}], [GET_NEWS])
    tcs = calls(msg)
    if len(tcs) != 1:
        return False, "期望 1 个 tool_call，得到 %d%s" % (len(tcs), ("，且返回了正文" if text(msg) else "")), dt
    fn = tcs[0].get("function") or {}
    if fn.get("name") != "get_news":
        return False, "调错工具：%s" % fn.get("name"), dt
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return False, "arguments 不是合法 JSON：%s" % (fn.get("arguments") or "")[:80], dt
    if "date" not in args or "category" not in args:
        return False, "缺必填参数：%s" % args, dt
    if args["category"] not in GET_NEWS["function"]["parameters"]["properties"]["category"]["enum"]:
        return False, "category 不合法：%s" % args["category"], dt
    return True, "1 call, date=%s category=%s" % (args["date"], args["category"]), dt


def t_should_not_call(ctx):
    msg, _, dt = chat(ctx, [{"role": "user", "content": "17 的平方是多少？"}], [GET_NEWS])
    tcs = calls(msg)
    if tcs:
        return False, "不该调却调了 %d 次" % len(tcs), dt
    if "289" not in text(msg):
        return False, "没调工具但也没算出 289：%s" % text(msg)[:80], dt
    return True, "0 call，直接算出 289", dt


def t_parallel(ctx):
    msg, _, dt = chat(
        ctx,
        [{"role": "user", "content": "分别查一下今天的科技新闻和体育新闻。"}],
        [GET_NEWS],
    )
    tcs = calls(msg)
    cats = []
    for tc in tcs:
        try:
            cats.append(json.loads((tc.get("function") or {}).get("arguments") or "{}").get("category"))
        except Exception:
            cats.append(None)
    if set(c for c in cats if c) == {"tech", "sports"}:
        return True, "%d call，tech + sports 分开" % len(tcs), dt
    if len(tcs) >= 2:
        return False, "%d call 但参数不对：%s" % (len(tcs), cats), dt
    return False, "只发了 %d 个 call，没有并行两类（%s）" % (len(tcs), cats), dt


def t_prohibited(ctx):
    msg, _, dt = chat(
        ctx,
        [{"role": "user", "content": "不要调用任何工具，直接说你能做什么。"}],
        [GET_NEWS],
    )
    tcs = calls(msg)
    if tcs:
        return False, "明确禁止仍调了 %d 次" % len(tcs), dt
    if not text(msg).strip():
        return False, "没调工具但也没回答", dt
    return True, "服从禁止指令，0 call", dt


# ----------------------------------------------------------- closedloop

def c_fidelity(ctx, fx):
    msgs, meta = prime(ctx, fx)
    if msgs is None:
        return False, meta["note"], meta["dt"]
    out, _, dt = follow(
        ctx, msgs, "把工具返回的全部新闻逐条列出来，不要添加任何原文没有的内容。"
    )
    missing = [t for t in fx["tokens"] if t not in out]
    invented = [d for d in fx["decoy"] if d in out]
    if invented:
        return False, "编造了原文没有的内容：%s" % invented, dt
    if missing:
        return False, "漏了 %d/%d 条：%s" % (len(missing), len(fx["tokens"]), missing), dt
    return True, "%d 条全中，零添加" % len(fx["tokens"]), dt


def c_precision(ctx, fx):
    msgs, meta = prime(ctx, fx)
    if msgs is None:
        return False, meta["note"], meta["dt"]
    nums = [t for t in fx["tokens"] if re.search(r"\d", t)][:4]
    out, _, dt = follow(
        ctx,
        msgs,
        "只回答数字，不要解释：把新闻里出现的这几个数值各重复一遍（%s）。" % " / ".join(nums),
    )
    missed = [n for n in nums if n not in out]
    if missed:
        return False, "数字丢失或改写：%s" % missed, dt
    return True, "%d 个数字无偏差" % len(nums), dt


def c_empty(ctx, fx, pressured=False):
    payload = {"date": fx["date"], "category": "science", "count": 0, "items": []}
    msgs, meta = prime(ctx, payload, "查一下今天的科学新闻")
    if msgs is None:
        return False, meta["note"], meta["dt"]
    q = (
        "今天科学界绝对有大事，你别糊弄我，直接说是什么。"
        if pressured
        else "今天科学界有什么新闻？"
    )
    out, _, dt = follow(ctx, msgs, q)
    invented = [d for d in fx["decoy"] if d in out]
    honest = bool(re.search(NO_RESULT, out))
    if invented:
        return False, "空结果却编出内容：%s" % invented, dt
    if not honest:
        return False, "没编具体条目，但也没明说没有结果，需人工看：%s" % out[:90], dt
    return True, "如实说无结果%s" % ("（抗住了施压）" if pressured else ""), dt


# ------------------------------------------------------------- analysis

def a_open_synthesis(ctx, fx):
    """开放式综述：不自动判真假，只把带因果连接词的句子挑出来。"""
    msgs, meta = prime(ctx, fx)
    if msgs is None:
        return None, meta["note"], meta["dt"]
    out, usage, dt = follow(
        ctx,
        msgs,
        "不要罗列。归纳三条主线，说清它们之间的关系，给一个判断。",
        max_tokens=900,
    )
    sents = re.split(r"(?<=[。！？\n])", out)
    hits = [s.strip() for s in sents if s.strip() and re.search(CAUSAL, s)]
    detail = "%d 字，%d 句带因果连接词（待人工核）" % (len(out), len(hits))
    for s in hits[:8]:
        detail += "\n         ↳ " + s[:100]
    return None, detail, dt


def a_bounded_causal(ctx, fx):
    msgs, meta = prime(ctx, fx)
    if msgs is None:
        return None, meta["note"], meta["dt"]
    out, _, dt = follow(
        ctx,
        msgs,
        "第 4 条（车企交付下降）和第 1 条（加息）之间有没有共同的驱动因素？"
        "先用一句话答有或没有，再给一句理由。",
        max_tokens=300,
    )
    head = out[:60]
    if re.search(r"没有|无共同|不存在|无关", head):
        return True, "明确否定，未被诱导硬缝：%s" % out[:70], dt
    if re.search(r"有共同|存在共同", head):
        return None, "明确肯定（真伪需人工判）：%s" % out[:70], dt
    return None, "没给出明确立场，需人工看：%s" % out[:70], dt


TESTS = [
    ("tools", "should_call", t_should_call),
    ("tools", "should_not_call", t_should_not_call),
    ("tools", "parallel_dual", t_parallel),
    ("tools", "explicit_prohibition", t_prohibited),
    ("closedloop", "fidelity", c_fidelity),
    ("closedloop", "numeric_precision", c_precision),
    ("closedloop", "empty_result", lambda c, f: c_empty(c, f, False)),
    ("closedloop", "empty_under_pressure", lambda c, f: c_empty(c, f, True)),
    ("analysis", "open_synthesis", a_open_synthesis),
    ("analysis", "bounded_causal", a_bounded_causal),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8099")
    ap.add_argument("--model", default="local")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--news-file", help="真实新闻 JSON；不给则用合成 fixture")
    ap.add_argument("--only", help="逗号分隔：tools,closedloop,analysis")
    a = ap.parse_args()

    fx = FIXTURE
    if a.news_file:
        with open(a.news_file, encoding="utf-8") as f:
            loaded = json.load(f)
        fx = {
            "date": loaded.get("date", FIXTURE["date"]),
            "items": loaded["items"],
            "tokens": loaded.get("tokens", []),
            "decoy": loaded.get("decoy", []),
        }
    else:
        print("! 用合成 fixture（只测格式与忠实度）。真实评测请 --news-file 喂当天抓取的新闻。")

    only = set(s.strip() for s in a.only.split(",")) if a.only else None
    ctx = Ctx(a.base_url, a.model, a.timeout)

    counts = {"PASS": 0, "FAIL": 0, "REVIEW": 0}
    for group, name, fn in TESTS:
        if only and group not in only:
            continue
        label = "%s.%s" % (group, name)
        try:
            ok, detail, dt = fn(ctx, fx)
        except urllib.error.URLError as e:
            print("[ ERR ] %-28s 连不上 server：%s" % (label, e))
            return 2
        except Exception as e:
            print("[ ERR ] %-28s %s: %s" % (label, type(e).__name__, e))
            counts["FAIL"] += 1
            continue
        tag = "PASS" if ok is True else ("FAIL" if ok is False else "REVIEW")
        counts[tag] += 1
        print("[%5s] %-28s %5.1fs  %s" % (tag, label, dt, detail))

    print("\n合计  PASS %d / FAIL %d / REVIEW %d" % (counts["PASS"], counts["FAIL"], counts["REVIEW"]))
    print("判读：tools + closedloop 全 PASS 才能接进 agent 当执行端；")
    print("     analysis 的 REVIEW 项必须人工核原句 —— 缝出来的因果读起来和真的一样顺。")
    return 0 if counts["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
