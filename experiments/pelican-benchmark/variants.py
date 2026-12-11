#!/usr/bin/env python3
"""pelican on a bicycle：三个 prompt 变体对照，看 3B 模型的空间推理能到哪"""
import json, urllib.request, time, re, os

URL = "http://127.0.0.1:18099/v1/chat/completions"
OUT = "/home/orin/.hermes/cache/scratch/pelican"

VARIANTS = {
    "v1_baseline": "Generate an SVG of a pelican riding a bicycle. Output only the SVG code, no explanation.",

    "v2_checklist": """Generate an SVG of a pelican riding a bicycle. Output only SVG code, no explanation.

It MUST contain all of these, with correct spatial relationships:
1. A bicycle seat (saddle) at the top of the seat tube
2. The pelican's body SITS ON the saddle, touching it
3. Handlebar at the front, near the top of the head tube
4. The pelican's wings reach forward and grip the handlebar
5. The pelican's legs bend at a knee and the feet rest on the pedals
6. Both wheels connected by a complete frame: top tube, down tube, seat tube
7. A chain connecting the pedals to the rear wheel

Draw the pelican side-on, facing right.""",

    "v3_coordinates": """Generate an SVG of a pelican riding a bicycle, 800x600 viewBox. Output only SVG code.

Use this layout plan exactly (x grows right, y grows down):
- Rear wheel center (250, 440), radius 70
- Front wheel center (560, 440), radius 70
- Bottom bracket / pedal crank at (400, 440)
- Saddle at (330, 300), drawn as a small horizontal ellipse
- Handlebar at (540, 290)
- Pelican body: ellipse centered (370, 270) rx 80 ry 55, resting ON the saddle
- Neck rises from (420, 240) up-right to head at (480, 180)
- Beak extends right from head, from (495, 185) to (570, 200)
- Wing (path) from body going forward-down to grip handlebar at (540, 290)
- Leg 1: hip (370, 325) -> knee (395, 380) -> foot on pedal (400, 440)
- Leg 2: hip (350, 325) -> knee (360, 385) -> foot on pedal (385, 448)
- Frame: seat tube saddle(330,300)->BB(400,440); down tube head(540,320)->BB(400,440);
  top tube saddle(330,300)->head(540,320); chainstay BB->rear wheel; fork head->front wheel
- Chain: line from BB(400,440) to rear hub(250,440)

Draw clean flat vector shapes with a few colors. No text labels.""",

    "v4_stepwise": """I need an SVG of a pelican riding a bicycle. Think about the geometry first, then output the SVG.

Output format: first a short section <plan> listing the coordinates you will use for: rear wheel, front wheel, pedals, saddle, handlebars, pelican body, head, beak, wings, both legs (hip/knee/foot), and each frame tube. Then output the complete SVG inside <svg_out>...</svg_out>.

Rules: the pelican body must sit ON the saddle, wings must reach the handlebars, legs must bend at knees with feet on pedals.""",
}

def gen(name, prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 4096, "temperature": 0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=600))
    w = time.time() - t0
    u = d["usage"]; t = d.get("timings", {})
    txt = d["choices"][0]["message"].get("content") or ""
    dn, da = t.get("draft_n"), t.get("draft_n_accepted")
    acc = f"{da/dn:.1%}" if dn else "-"
    # 提取 svg（兼容 ```svg 包裹和 <svg_out> 包裹）
    m = re.search(r"<svg.*?</svg>", txt, re.S)
    svg = m.group(0) if m else None
    if svg:
        open(f"{OUT}/{name}.svg", "w").write(svg)
    open(f"{OUT}/{name}_raw.txt", "w").write(txt)
    print(f"{name:14} {u['completion_tokens']:>5} tok {w:>6.1f}s {u['completion_tokens']/w:>6.2f} t/s "
          f"接受率 {acc:>6}  finish={d['choices'][0].get('finish_reason'):>6}  "
          f"SVG {'✓ '+str(len(svg))+' 字符' if svg else '✗ 未提取到'}")
    return svg

print("=== 生成 ===")
results = {}
for name, p in VARIANTS.items():
    try:
        results[name] = gen(name, p)
    except Exception as e:
        print(f"{name:14} 失败: {e}")
        results[name] = None

print("\n=== 关键要素自动核查（纯文本启发式，最终看渲染）===")
KEYWORDS = {
    "saddle/seat": ["saddle", "seat"],
    "handlebar": ["handlebar", "handle_bar"],
    "pedal": ["pedal"],
    "chain": ["chain"],
    "knee/leg": ["knee", "leg", "thigh"],
}
for name, svg in results.items():
    if not svg:
        print(f"  {name}: 无 SVG")
        continue
    low = svg.lower()
    hits = []
    for label, kws in KEYWORDS.items():
        found = any(k in low for k in kws)
        hits.append(f"{label}{'✓' if found else '✗'}")
    print(f"  {name:14} " + "  ".join(hits))
