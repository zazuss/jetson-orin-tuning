#!/usr/bin/env python3
"""单流解码探针：一次输出 tok/s + GPU/EMC/CPU 占用 + 整板功耗。

用法:
    python3 decode_probe.py <model.gguf> [--n 400] [--prompt "..."] [--bin DIR]

判据（配合 references/decode-throughput-limits.md）:
    GPU>=90% 且 EMC<60%  -> 反量化/计算受限，调 llama.cpp 参数无用
    GPU<70%  且 EMC>=85% -> 带宽受限，降权重体积才有收益
    两者都低             -> 串行/kernel 启动开销，该批量化

要点:
  - 必须带载采样，空载 tegrastats 读数会骗人。
  - 双模型/大模型加载可能撞 cgroup 限额，已用 systemd-run 包一层。
  - tegrastats 需要 sudo；本机 sudo 免密。
"""
import argparse
import os
import re
import statistics
import subprocess
import sys

DEFAULT_BIN = "/home/orin/.hermes/tools/llamacpp-cuda-11370-linux-arm64"
DEFAULT_PROMPT = "用中文写一段关于机器人技术的长文，至少八百字。"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--bin", default=os.environ.get("LLAMACPP_DIR", DEFAULT_BIN))
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()

    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = a.bin
    cmd = [
        "systemd-run", "--user", "--scope", "--quiet",
        "-p", "MemoryHigh=6G", "-p", "MemoryMax=7G",
        "env", f"LD_LIBRARY_PATH={a.bin}", f"{a.bin}/llama-cli",
        "-m", a.model, "-ngl", "99", "-fa", "1",
        "-p", a.prompt, "-n", str(a.n),
        "--temp", "0", "-st", "--seed", "42", "-c", str(a.ctx),
    ]

    teg = subprocess.Popen(
        ["sudo", "-n", "tegrastats", "--interval", "300"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env)
    teg.terminate()
    lines = teg.stdout.read().splitlines()
    out = (p.stdout + p.stderr).replace("\r", "\n")

    m = re.search(r"Generation: ([0-9.]+) t/s", out)
    print(f"model      : {os.path.basename(a.model)}  ({os.path.getsize(a.model)/1048576:.0f} MB)")
    print(f"Generation : {m.group(1) + ' t/s' if m else 'NOT FOUND (看 stderr / 是否 OOM)'}")

    gpu, emc, pw, cpu = [], [], [], []
    for L in lines:
        for pat, acc, is_mean in (
            (r"GR3D_FREQ (\d+)%", gpu, False),
            (r"EMC_FREQ (\d+)%", emc, False),
            (r"VDD_IN (\d+)mW", pw, False),
            (r"CPU \[([^\]]*)\]", cpu, True),
        ):
            mm = re.search(pat, L)
            if not mm:
                continue
            if is_mean:
                acc.append(statistics.mean(int(x.split("%")[0]) for x in mm.group(1).split(",")))
            else:
                acc.append(int(mm.group(1)))

    def show(name, vals, unit="%"):
        if vals:
            print(f"{name:<11}: 中位 {statistics.median(vals):.0f}{unit}  均值 {statistics.mean(vals):.1f}{unit}  峰 {max(vals)}{unit}")

    show("GPU GR3D", gpu)
    show("EMC", emc)
    show("CPU", cpu)
    if pw:
        print(f"整板功耗   : 均值 {statistics.mean(pw)/1000:.2f}W  峰 {max(pw)/1000:.2f}W")

    if gpu and emc:
        g, e = statistics.median(gpu), statistics.median(emc)
        if g >= 90 and e < 60:
            print("判定       : 反量化/计算受限 -> 调参无用，换简单块量化(Q4_0)或更小模型")
        elif g < 70 and e >= 85:
            print("判定       : 带宽受限 -> 降权重体积才有收益")
        else:
            print("判定       : 串行/kernel 启动开销为主 -> 考虑并发批处理")
    return 0


if __name__ == "__main__":
    sys.exit(main())
