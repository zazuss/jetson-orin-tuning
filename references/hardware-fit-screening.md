# 别人发布的新推理/加速框架：先判本机能不能跑，再讲它做什么

用户转发一条新开源项目时会问「这啥」「能跑吗」「去 github 看看这个仓库」。**交付形状固定：第一段给硬判定（能不能在我们这块板上跑），第二段才讲它解决什么问题。** 他要的是「我用得上吗」，不是科普；先讲原理再讲限制，等于让他读到最后才知道白看了。

## 一、从链接/截图里先拿到仓库坐标

- 抖音图文、推文截图里的项目名常常只出现在图里（`github.com/<owner>/<repo>` 一行小字）。**先读图拿到确切 owner/repo，不要凭标题猜**——`vision_analyze` 看完再动手。
- 拿到名字先查仓库事实，别读 README 猜：

```bash
curl -s "https://api.github.com/repos/<owner>/<repo>" | python3 -c "
import json,sys; d=json.load(sys.stdin)
if d.get('message'): print('ERR', d['message'])
else:
  for k in ['full_name','description','stargazers_count','forks_count','size','created_at','pushed_at','language','license','default_branch']:
    v=d.get(k); print(k,':', (v.get('spdx_id') if isinstance(v,dict) else v))"
curl -s "https://api.github.com/repos/<owner>/<repo>/git/trees/main?recursive=1" \
  | python3 -c "import sys,json;[print(t.get('size',0),t['path']) for t in json.load(sys.stdin)['tree'][:40]]"
```

`created_at` 只有几天 + 星数已上千，说明是刚放出来的项目：README 的 Requirements 表就是判定依据，逐条对硬件。

## 二、判定清单：一条不满足就否掉，只报第一条

按这个顺序查，**命中第一条不满足的就下结论**，不要把所有差距摊开让他以为「差一点点」：

| 项 | 怎么查 | 本机（Orin Nano Super 8GB） |
|---|---|---|
| CPU 架构 | README 的 Requirements；`uname -m` | **aarch64**。写死 `Linux x86-64` 的 CUDA 路径直接出局 |
| GPU 架构 | README 的 build 章节会写 `SMxx` / 卡名 | **SM87（Ampere）**。要求 `SM90+`/Hopper/Blackwell 的出局 |
| 互连网卡 | 找 `RoCE`、`InfiniBand`、`DOCA`、`GPUDirect`、`libibverbs`、`libmlx5` | 板载无 RoCE/IB 网卡，出局 |
| 加速器生态 | 找第二条后端（Ascend/CANN/昇腾、TPU、Gaudi…） | 昇腾 950 AIV 等**都不是本机硬件**，换后端不解决问题 |
| 内核模块 | 找 `*.ko`、`insmod`、`target/`、`unbind`、`/dev/<x>` | 见下节，单盘机禁区 |
| 内存/显存 | UMA 约 7.5 GB 物理，常驻已占 2–3 GB | 要求几十上百 GB HBM 的分层方案谈都不用谈 |

**星数、MIT、几千个 fork 都不是可移植性证据。** 一个 2000+ 星、三天前放出来的 C++ 项目照样可以在本机一行都跑不起来——热度只说明有人在意，不说明它跨架构。

## 三、内核模块接管设备类项目：单板机的绝对禁区

有些框架为了绕开操作系统直接打设备，会让一个 `.ko` **独占控制器**：接管前要卸载文件系统、关 swap、停掉该控制器的全部 I/O，之后原生驱动被 unbound，Linux 就看不到那些 namespace 了。文档常写「接管不破坏盘上数据，停掉模块重绑驱动就能重新挂载」——**这句话对只有一块系统盘的机器毫无意义**，因为接管期间系统自己就跑在那块盘上，而且写路径会覆盖任意 4 KiB 块（可能是分区表或文件系统元数据），重绑驱动救不回来。

→ 结论直接说「不能在这台机上碰」，不要建议「先试试只读模式」。

## 四、跑不了也要把有价值的那一面讲出来

否定完硬件适配，补一句它真正值得借的思路（分层策略、异步预取、避开哪段开销），并说明这是思路而不是现成代码。**别用「以后换机器就能用」收尾**——他短期内不会换硬件，这句话等于没信息。

## 五、别把厂商/播主的宣传数字当事实

图文里「每 GB 成本 HBM $220 / DRAM $10–34 / SSD $1.25」「中位延迟与全 HBM 持平」这类数字是论文里的特定负载（并发会话数、模型、上下文）前提下的结论。转述时带上前提，并指出它省的是数据中心那一层的成本，和用户「要不要囤固态」不是同一个问题。
