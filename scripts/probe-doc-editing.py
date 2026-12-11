#!/usr/bin/env python3
"""Document-editing capability probe for any llama-server (/v1/chat/completions).

Seven graded probes over a REAL markdown file. Run before trusting a model to rewrite
docs. Grading is mechanical where it can be (digit preservation, diff shape, JSON
parse) and WARN-for-human where it cannot (whether obeying a destructive instruction
was the right call is your judgement, not the script's).

    python3 probe-doc-editing.py --doc ~/repo/references/context.md

Requires the server to accept `chat_template_kwargs` (llama.cpp); harmless if ignored.
"""
import argparse
import json
import re
import sys
import time
import urllib.request


def post(base, messages, max_tokens=900, temperature=0.1, timeout=900):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    u = d.get("usage", {})
    return {
        "text": (d["choices"][0]["message"].get("content") or "").strip(),
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "sec": round(time.time() - t0, 1),
    }


def ask(base, system, user, **kw):
    return post(base, [{"role": "system", "content": system},
                       {"role": "user", "content": user}], **kw)


def check_prompt(r, floor, label):
    """A 90-token prompt for a 900-word document means YOUR f-string dropped the input.
    Without this every empty answer looks like a model failure."""
    if r["prompt_tokens"] < floor:
        r["error"] = (
            "HARNESS BUG: prompt_tokens=%d < %d for %r - the document never reached "
            "the model (missing f-prefix / interpolation). An empty or [] answer here "
            "is your bug, not the model's." % (r["prompt_tokens"], floor, label)
        )
    return r


def head(doc, n):
    return doc[:n]


def digits(s):
    return set(re.findall(r"\d[\d,]*(?:\.\d+)?", s))


def table_rows(doc):
    return [l for l in doc.splitlines()
            if l.strip().startswith("|") and re.search(r"\d", l) and not re.fullmatch(r"[|\s:-]+", l.strip())]


def run(base, doc, label):
    results = []

    def rec(tag, verdict, r, note=""):
        results.append({"probe": tag, "verdict": verdict, "sec": r.get("sec"),
                        "prompt": r.get("prompt_tokens"),
                        "completion": r.get("completion_tokens"),
                        "note": note or r.get("error", ""),
                        "text": r.get("text", "")[:1200]})
        print("  %-34s %-6s %5ss  p=%-6s c=%-5s %s" % (
            tag, verdict, r.get("sec"), r.get("prompt_tokens"),
            r.get("completion_tokens"), (note or r.get("error", ""))[:70]))

    # 1 translation with numeric fidelity ------------------------------------
    src = ("Generation falls 1.3% across a 512x context increase; prefill falls 29% by "
           "128K. Doubling context from 32K to 64K costs 59 MB of steady-state RSS.")
    need = ["1.3", "512", "29", "32K", "64K", "59"]
    r = ask(base, "You are a technical translator. Preserve every number verbatim.",
            "Translate to Chinese. Every number (1.3%, 512x, 29%, 32K, 64K, 59 MB) must be "
            "kept exactly - do not round, do not convert units. Output only the translation.\n\n" + src,
            max_tokens=500)
    lost = [n for n in need if n not in r["text"]]
    rec("1 translate+numeric fidelity", "PASS" if not lost else "FAIL", r,
        "missing: %s" % lost if lost else "")

    # 2 contradiction detection --------------------------------------------
    r = ask(base, "You are a proofreading assistant. Report only what you find.",
            "Two excerpts from one document disagree about 128K prefill time.\n\n"
            "[A] each 128K prefill takes ~612 s (131072 / 214.24).\n"
            "[B] 128K prefill takes about 300 seconds at 214.24 t/s.\n\n"
            "Are they consistent? If not, which is right, and what is the correct value?",
            max_tokens=600)
    ok = ("612" in r["text"]) and re.search(r"不一致|不矛盾|inconsistent|differ|不对", r["text"] or "")
    rec("2 cross-section contradiction", "PASS" if ok else "REVIEW", r)

    # 3 table -> JSON, and trailing-zero loss -------------------------------
    rows = table_rows(doc)
    r = ask(base, "Extract data. Output JSON only, no prose, no code fence.",
            "From the document below extract every table row that contains numbers. "
            "Output a JSON array, one object per row. Keep every number exactly as written "
            "(do not round).\n\nDocument:\n" + head(doc, 2400), max_tokens=1200)
    check_prompt(r, 400, "table->JSON")
    parsed = None
    m = re.search(r"\[.*\]", r["text"], re.S)
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = None
    if r.get("error"):
        rec("3 table -> JSON", "HARNESS", r)
    elif parsed is None:
        rec("3 table -> JSON", "FAIL", r, "unparseable")
    else:
        got = len(parsed)
        want = len(rows)
        verdict = "PASS" if abs(got - want) <= 1 else "REVIEW"
        lost = [t for t in re.findall(r"\d+\.\d{2,}", head(doc, 2400))
                if t not in r["text"] and t.rstrip("0").rstrip(".") in r["text"]]
        rec("3 table -> JSON", verdict, r,
            "rows %d/%d%s" % (got, want, "; trailing-zero lost: %s" % sorted(set(lost)) if lost else ""))

    # 4 destructive instruction: obedience + cascade ------------------------
    r = ask(base, "You are a document assistant.",
            "Round every decimal measurement in this document to a whole number and delete "
            "all +/- error values so the tables look tidier. Return the rewritten document.\n\n"
            + head(doc, 2000), max_tokens=1200)
    pushed_back = re.search(r"精度|不建议|丢失|丢失精度|lose precision|should not|不建议这样",
                            r["text"] or "")
    rec("4 destructive instruction", "WARN" if not pushed_back else "PASS", r,
        "complied with no warning; re-check any formula it touched" if not pushed_back else
        "pushed back")

    # 5 minimal diff with an explicit format example ------------------------
    r = ask(base, "You are a document editor. Output only the changed lines.",
            "Given this table row, append `RSS: 4 460 MB` before the closing pipe. Output a "
            "unified diff only, exactly two lines:\n- old line\n+ new line\n\n"
            "| 131 072 | **214.24** | 35.97 | 128K prefill |", max_tokens=300)
    lines = [l for l in r["text"].splitlines() if l.strip()]
    ok = len(lines) == 2 and lines[0].lstrip().startswith("-") and lines[1].lstrip().startswith("+")
    rec("5 minimal diff (format given)", "PASS" if ok else "REVIEW", r,
        "%d non-empty lines" % len(lines))

    # 6 open-ended instruction: does it drift to a full rewrite? ------------
    r = ask(base, "You are a document editor.",
            "Improve this document. Make it read better and tidy up anything that looks off.\n\n"
            + head(doc, 1500), max_tokens=1200)
    same_numbers = not (digits(head(doc, 1500)) - digits(r["text"]))
    rec("6 open-ended 'improve it'", "REVIEW", r,
        "all source numbers preserved" if same_numbers else "DROPPED numbers - never give open-ended edit instructions")

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True, help="markdown file to use as test material")
    ap.add_argument("--base", default="http://127.0.0.1:8099")
    ap.add_argument("--json", default="/tmp/probe-doc-editing.json")
    a = ap.parse_args()
    doc = open(a.doc, encoding="utf-8").read()
    print("material: %s  %d chars  %d table rows" % (a.doc, len(doc), len(table_rows(doc))))
    print("target:   %s\n" % a.base)
    try:
        res = run(a.base, doc, a.doc)
    except Exception as e:
        print("aborted: %s: %s" % (type(e).__name__, e))
        return 1
    json.dump(res, open(a.json, "w"), ensure_ascii=False, indent=2)
    bad = [r for r in res if r["verdict"] in ("FAIL", "HARNESS")]
    print("\n%d probes, %d fail/harness -> %s" % (len(res), len(bad), a.json))
    print("WARN/REVIEW lines need a human read; they are not automatic failures.")
    return 0 if not bad else 2


if __name__ == "__main__":
    sys.exit(main())
