# 4卡6000D：单流601、16路2724，保留1M

[简体中文](#zh) · [English](#en) · [方案总导航](https://github.com/aeternums/deepseek-v41-flash-rtx6000d) · [独立BRRR配方](https://github.com/aeternums/deepseek-v41-flash-rtx6000d-brrr)

<a id="zh"></a>

## 简体中文

本教程记录 **2026-12-02 已采用的 Flare＋CSF191 配置**。四张 RTX 6000D、TP4，固定代码负载单流解码中位 **601 token/s**，4／8／16 路共同解码窗口合计 **1269／1962／2724 token/s**。单请求上下文上限 **1,048,576 token**，16 个活动请求槽位，运行时实际共享 KV 池 **9,437,184 token**。

这些是采用配置的合成负载验收成绩，不是线上真实流量平均值，也不是所有文本都达到601。独立持续文本客户端测到单流370、8路1025、16路1560 token/s。**冷长预填充曾使GPU3达到86℃，持续满载散热尚未通过；不能将短时成绩直接外推为24小时产量。** 上游把Hyperflare定位为研究原型，本教程中的“已采用”描述本机部署状态，不表示通用生产成熟度。

### 目录

1. [结果与测量口径](#zh-results)
2. [技术背景与KV容量](#zh-stack)
3. [硬件、依赖与固定版本](#zh-versions)
4. [下载、准备和导出](#zh-build)
5. [启动、保护与接口](#zh-serve)
6. [复测和验收](#zh-test)
7. [限制、故障排查与复刻边界](#zh-limits)
8. [参考来源](#sources)

<a id="zh-results"></a>

### 1. 结果与测量口径

以下代码成绩来自相同核心、相同alpha1.0服务配置，每个并发档五轮。约2.15K token代码提示、temperature=1、top_p=1、关闭思考、输出最多2048 token，允许自然EOS。先进行不命中旧前缀的单token预填充探针，再用相同提示测解码。

| 指标 | 1路 | 4路 | 8路 | 16路 |
| --- | ---: | ---: | ---: | ---: |
| 代码解码，token/s | **601** | **1269** | **1962** | **2724** |
| 代码有效预填充，token/s | 14527 | 15330 | 15506 | 15481 |
| 代码预填充探针TTFT p50，ms | 148 | 535 | 1047 | 2084 |
| 草稿接受率 | 71.6% | 82.6% | 78.2% | 81.6% |

单流是所有轮次流内速率的中位数。并发解码是**所有流已经开始、尚无流结束的共同窗口**内输出token数除以窗口时长，跨轮累计；不是2724 token/s每个用户。预填充是去掉实际缓存命中后的总输入token除以每批最慢首token时间，含客户端、排队、模板和首token开销，并非纯GPU内核速度。TTFT这一行来自1-token探针。接受率按服务端计数差分 `accepted_drafts / verification_drafts`，不是CUDA Graph命中率。

较长的新提示用另一个最大输出1-token的客户端测试：

| 提示与并发 | 实际总输入token | 有效预填充，token/s |
| --- | ---: | ---: |
| 单路约8K | 8156 | 26270 |
| 单路约65K | 64851 | 29353 |
| 单路约131K | 130552 | 28692 |
| 4路各约8K | 32614 | 25875 |
| 8路各约8K | 65220 | 27000 |

各请求缓存命中0–1 token，速率用新输入总量除以整批客户端墙钟时间。8K／65K／131K提示与2.15K代码不是同一负载，不能把不同长度的最高数字拼成同一档成绩。

持续文本使用上游 `local-inference-lab/llm-inference-bench` 原始客户端，固定commit `13ffdf582ef271645a8b75fa7902ecf15f600c24`（v0.9.2），ctx0、每档30秒、最大8192、temperature1、默认忽略EOS：**C1 369.56，C8 1025.16，C16 1559.85 token/s**。使用连续OpenAI usage；客户端与服务端计数分别为11086／30748／46768，逐档一致。这是另一种输入和持续计时方式；同一提示单轮30秒，含随机波动，不能代替多轮真实流量评估。默认思考模板与其他框架没有完成全部逐项语义对齐，不据此宣称框架间绝对提升。

长短混合与功能结果：

| 工况 | 本配置结果 |
| --- | --- |
| 冷近1M输入＋8个新短请求 | 长TTFT53.53秒；短请求端到端合计707.29 token/s、TTFT p95 1.348秒 |
| 两条预热近1M同时生成，期间发8短＋4图 | 共同输出窗口23.58秒；短端到端688.27 token/s、TTFT p95 1.422秒；请求均在共同窗口内完成 |
| 两条独立历史逐轮追加到近1M，再发8个冷短提示＋4图 | 命中原历史1,035,076／1,035,072 token；新输入1,036,918／1,036,914，各输出8192；共同窗口36.07秒；短645.00 token/s、TTFT p95 1.383秒，检索正确 |
| 近1M冷请求＋每秒一个短请求，共180个 | 180/180完成；短TTFT p95 0.865秒、完成p95 4.751秒；长TTFT173.24秒 |
| GSM8K全量1319条，实际T1，关闭思考 | 1279/1319（96.97%），0截断；单数据集单轮，不证明全面质量等价 |
| 协议与多模态 | 中文历史约束、工具调用往返、思考流分离、图像及流式usage通过 |

“8短＋4图”是在两条长流共同输出窗口内先发8短、再发4图，不是14路始终同时生成。增量测试的8短各只命中1个token；长前缀命中和短请求冷缓存分别核对。仅验证两条近1M独立历史，未证明8条或16条近1M能同时驻留。

所有表格对应的合成结果、逐轮时序、预填充和共享池容量保存在 `evidence/`。时序导出把重复usage对象缩为“到达时间、累计输出token”对，保留重建窗口所需信息。`python3 scripts/check-results.py` 可离线重算，不访问模型。

<a id="zh-stack"></a>

### 2. 技术背景与KV容量

执行链为：**原版DeepSeek checkpoint → Ignition／hyperflare-recipes在Python侧准备 → PyTorch＋FlashInfer/b12x编译、捕获CUDA Graph并导出签名核心 → Flare CLI／Helios原生Rust运行时服务**。模型运算由准备好的GPU图执行；Rust承担请求处理、调度、缓存与图重放。在线服务不通过vLLM，也不是把BRRR的Python launcher翻译成Rust。

- **TP4与SM120算子**：四卡PCIe通信及专用attention、MoE和线性算子；模型核心针对GB202／SM120、四卡和16槽准备。
- **CSF191**：FlashInfer PR191的紧凑scale读取路径。CSF压缩的是MXFP4专家权重的scale表示，保留该表示的解包语义；不是将整个模型改成NVFP4，也不是把KV改成4bit。局部逐位一致性检查与整模质量结果是两类证据。
- **DSpark**：最多7步草稿，自适应验证；服务端alpha1.0、每轮验证预算128。核心启用词表并行采样，算子搜索为off，4K预填充分块，图预算64。草稿头NVFP4、Markov头FP8，MLA计算BF16；不能据此把所有权重／KV统称为某一种精度。
- **Engram与前缀缓存**：约188.8GiB Engram表驻留主机RAM；64G主机前缀缓存。GPU预算按82G/卡限制；模型、图、工作区和剩余缓存统一参与容量分配。
- **KV扩大**：本机当前共享池约31.5GiB合计、每卡约7.875GiB。此前另一BRRR基线约2.125GiB/卡，实际token容量2,166,379。新池9,437,184约为其4.36倍，主要与可分配预算、固定开销和缓存布局有关。尚未逐项拆账，不能把4.36倍全归因于KV压缩或Rust语言。单独替换Rust运行时、沿用同核心时，未显示同等幅度收益。

当前核心使用recipes基础commit `18c9055e…` 和FlashInfer PR191补丁；**没有启用row-shard、16K预填充、额外PDL／DSMEM实验开关，也未把准备目录中的recipes PR93移植计作该核心的生效修改**。

<a id="zh-versions"></a>

### 3. 硬件、依赖与固定版本

| 项目 | 实测或固定值 |
| --- | --- |
| GPU | 4×RTX 6000D，SM120／GB202；CUDA可用约83.14GiB/卡；无NVLink，PCIe 5.0 ×16 |
| 带宽与拓扑 | 448-bit，CUDA属性名义1397.872GB/s；目标四卡同NUMA0 |
| CPU／RAM | AMD EPYC 9335，约755GiB可见RAM；CPU0–31、NUMA0；服务内存及memory+swap各350GiB |
| 系统 | Linux x86-64，驱动615.78.08，内核6.8.0-151；Docker、Compose v2、NVIDIA Container Toolkit |
| checkpoint | deepseek-ai/DeepSeek-V4.1-Flash-1017，revision `1bae0e1088993b9b82de08f59de5be5a34e42170`，48shard约510GB |
| recipes | `18c9055ed5d9871373c366d8c2b8e9f3070d5f3c`，原始uv.lock随仓库固定 |
| Ignition／Heliopause准备依赖 | NVIDIA/hyperflare-inference `d3d0e783555c023ba742d53ce7c77833df55d0d0`，由uv.lock解析 |
| FlashInfer/b12x | base `86c9f67a2d75cf0f7af9707526bc8311829dcc01`＋随仓库PR191精确补丁；PR head `ec6e08c979c8b90b0ea3eb345ed568702adfbefb` |
| 准备工具 | Python3.12、uv0.13.10、Rust1.100.1、PyTorch2.14.1+cu132；其他Python／CUDA依赖见固定lock |
| 准备容器底镜像 | ghcr.io/local-inference-lab/vllm@sha256:376745af9ebffe0ecb3a9b7ee3d2040027834e58e3248898e52487255f33125a |
| 已采用服务镜像 | ghcr.io/local-inference-lab/flare@sha256:1815a176f05365b6495812662ed2a6c18e7befa5a90fa0cf5995b6e5b835f6aa |
| 已采用本机image ID | sha256:bca5b246a3a01beb52af60f5be099fbcc386d9db6dc9f0155e6feecd26c48785 |

准备镜像包含编译工具，服务镜像只负责加载核心。镜像名称含vLLM不表示Flare在线通过vLLM执行。CUDA toolkit和wheel的版本不要求名称相同；这里固定实际依赖，不以版本号推断性能。

保守预留**至少1.3TB可用NVMe**供约510GB原始权重、转换核心／伴随权重、镜像和编译缓存，实际以文件系统剩余容量为准；本仓库不上传权重或核心。RAM应接近记录条件，不能将350GiB容器上限当作整机最低配置，操作系统、编译和其他服务仍需内存。其他型号、显存容量或PCIe拓扑须重新规划与验收。

<a id="zh-build"></a>

### 4. 下载、准备和导出

本独立仓库可单独clone，不需要clone BRRR。以下Linux命令从固定目录运行；这使温控systemd单元路径明确。普通用户需有Docker权限；创建/opt目录及安装系统单元时需要sudo。先停用占用相同四卡的其他服务，确认资源归属。

```bash
sudo install -d -m 0755 -o "$(id -u)" -g "$(id -g)" /opt/ds41-flare
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare.git /opt/ds41-flare
cd /opt/ds41-flare
export MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir "$MODEL_DIR"
find "$MODEL_DIR" -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l
# 应为48；保留同revision的tokenizer、config、chat template及其他资产。
nvidia-smi
nvidia-smi topo -m
numactl --hardware
df -h . "$MODEL_DIR"
python3 scripts/guard.py --self-test
python3 scripts/check-results.py
./scripts/prepare.sh  # CPU侧准备依赖；没有暴露GPU
```

Hugging Face CLI需事先安装；受限网络可使用能保持同仓库、同revision的镜像传输，仍核对文件完整性。不要混用同名不同revision的权重。`scripts/prepare.sh` 固定Docker底镜像、recipes commit及uv.lock，应用PR191补丁；安装依赖后核对实际b12x导入路径与补丁契约。

安装保护后再导出。若服务器上已有温控或GPU容器约束，应先确认它们覆盖**本教程的两个实际容器名** `ds41-flare-export`、`ds41-flare`。本教程提供的单元只覆盖GPU0–3；不要直接将其用于不同编号的共享机器。

```bash
sudo install -m 0644 ds41-flare-guard.service /etc/systemd/system/ds41-flare-guard.service
# 仅在自己的专用主机安装。已运行GPU容器的共享主机须先评估systemd/NVIDIA cgroup影响。
sudo systemctl daemon-reload
sudo systemctl enable --now ds41-flare-guard.service
systemctl is-active ds41-flare-guard.service
./scripts/export.sh
```

导出用GPU0–3、CPU0–31、NUMA0、320GiB内存，进入前要求每卡显存占用低于512MiB、温度低于70℃。首次从checkpoint完整转换、编译和捕获，不使用 `--reuse-weights` 或 `--no-weights`。已采用核心当时复用了此前**通过签名和布局校验**的相同权重；首次复刻没有这个缓存，耗时／磁盘峰值会不同。脚本固定native allocator并关闭expandable segments，避免改变已固定指针的图构建环境。

成功后打印 `Exported cache entry: ...`，`scripts/make-env.py` 从该路径生成本机`.env`，并从自动生成的公开publisher profile计算签名指纹。版本目录带时间戳，因此不会与本机生产的 `gb202-tp4-202612012113` 同名。不要硬编码他人的core路径、签名指纹或私钥。导出失败保留容器、日志、缓存，不自动删除或重试；解决原因后再明确处理旧导出容器。

<a id="zh-serve"></a>

### 5. 启动、保护与接口

```bash
./scripts/start.sh
python3 scripts/smoke.py
docker compose logs --tail 80 deepseek
curl -fsS http://127.0.0.1:18020/v1/models
curl -fsS 'http://127.0.0.1:18020/metrics?format=json'
```

启动脚本在容器启动前设置NUMA内存节点0；不会对正在运行的GPU容器执行`docker update`。`compose.yaml`记录所有关键服务参数：1M由核心准备能力给出，16槽、82G/卡、RAM Engram、64G主机前缀、DSpark7、自适应alpha1、budget128、balanced调度。固定模型名为 `DeepSeek-V4.1-Flash-1017`，OpenAI接口为 `http://127.0.0.1:18020/v1`。Compose只绑定回环地址；跨机使用应另设鉴权的反向代理，本教程不发布原主机的内网配置或凭据。

首次运行的两项dangerous approval标志只接受**本机导出产生的精确公开密钥指纹**和 `local-development` 命名空间。签名验证仍执行，不能据此信任未知来源核心。私钥只保存在`work/`，不挂载进服务容器；运行时只挂公开profile和已导出核心。

保护策略为85℃立即停止、83℃连续3次（采样间隔约4秒）停止、主机可用内存低于64GiB停止、连续3次遥测失败停止。触发后保存 `work/thermal-stop.json`，导出和启动脚本拒绝继续。需核对事故、散热和冷却情况后人工处理该标记，不能定时删除或绕过。`restart: unless-stopped`尊重显式`docker stop`，保护停机不会自动热重启。保护不能替代散热整改。

```bash
# 显式停用当前配方，不自动启动BRRR。
docker compose stop deepseek
# 查看保护状态与日志。
systemctl status ds41-flare-guard.service
journalctl -u ds41-flare-guard.service -n 50 --no-pager
```

<a id="zh-test"></a>

### 6. 复测和验收

本仓库包装脚本已经过语法、离线结果重算和纯CPU自检；**本次整理没有重停生产，也没有从空缓存再跑一次全量GPU构建**。已采用核心的功能／性能结果已留档。新机器须执行以下验收，不能把离线检查当作新构建通过。

```bash
# CPU结果核对，不发请求。
python3 scripts/check-results.py
# 小请求接口核对；会访问服务。
python3 scripts/smoke.py
python3 bench/api-compat.py http://127.0.0.1:18020 api-compat.json

python3.12 -m venv .venv
.venv/bin/pip install -r bench/requirements.txt
.venv/bin/python bench/benchmark.py --self-test
export BENCH_NAMESPACE=first-independent-run  # 每次完整复跑换一个值，避免旧前缀命中
mkdir -p runs
MODEL_DIR="$MODEL_DIR" .venv/bin/python bench/benchmark.py \
  runs/code-first 16 http://127.0.0.1:18020

# 冷提示长度／并发预填充矩阵：随机新前缀，最多生成1token。
mkdir -p runs/prefill-first
(cd runs/prefill-first && python3 ../../bench/prefill.py http://127.0.0.1:18020)

# 双独立历史预热、逐轮追加、共同生成期8冷短＋4图。
# 仅在已确认散热可承受的专用窗口运行，不要与其他压测并行。
mkdir -p runs/incremental-first
(cd runs/incremental-first && BASE_URL=http://127.0.0.1:18020 python3 ../../bench/capacity-pressure.py 2)

# GSM8K使用固定文件哈希，T1，关闭思考。
python3 bench/gsm8k.py --base http://127.0.0.1:18020 \
  --model DeepSeek-V4.1-Flash-1017 --n 1319 --concurrency 16 --max-tokens 2048 \
  --reasoning-effort '' --out runs/gsm8k.json --label flare-alpha1
```

代码脚本需模型tokenizer的本地目录，避免依赖Flare未提供的vLLM `/tokenize` 接口。完整时序与计数保存在指定输出目录，新目录必须不存在；重复运行须换namespace。单流／多流、冷／热前缀、预填充／解码分开报告。脚本会等待目标四卡冷却，但不负责修复散热。

社区持续客户端单独clone到本仓库的忽略目录，在当前服务上按下列口径复测；不上传成绩：

```bash
mkdir -p work
git clone https://github.com/local-inference-lab/llm-inference-bench.git work/community-client
git -C work/community-client checkout --detach 13ffdf582ef271645a8b75fa7902ecf15f600c24
.venv/bin/pip install httpx==0.28.1 rich psutil
LLM_BENCH_NO_UPDATE_CHECK=1 .venv/bin/python work/community-client/llm_decode_bench.py \
  --host 127.0.0.1 --port 18020 --concurrency 1,8,16 --contexts 0 \
  --duration 30 --max-tokens 8192 --temperature 1 --skip-prefill \
  --no-hw-monitor --display-mode plain --no-resume --output runs/community.json
```

验收至少包括：模型名、1M上限、16槽、实际KV页数；中文历史、工具往返、思考／最终内容分离、单图多图与usage；代码C1／4／8／16；两条独立近1M输出窗口真实重叠；短提示没有误用旧缓存；散热守护覆盖实际容器。完整测试失败应保留原始结果，不以HTTP200或池分配成功替代正确生成。

<a id="zh-limits"></a>

### 7. 限制、排障与复刻边界

- **采样**：该核心固定temperature1、top_p1；其他值会按上游契约钳制。请求写temperature0不等于实际greedy。此仓库的便携测试显式请求T1；部分留档fixture原先请求0，实际仍为1。需要自由采样的应用须另行准备／验证，不能直接宣称透明替换。
- **容量**：944万是运行时共享KV池，不是单请求上下文上限，也不是16×1M。状态、快照、缓存和调度还占其他空间；只有实际验证的两条近1M可作容量证据。
- **温控**：曾有86℃事件。旧测试守护只监控了部分容器名，未停止临时候选；部署后核对了生产容器覆盖。本仓库另提供覆盖本配方命名的保护。持续冷长满载可能触发停机，不能宣传24小时满载稳定。
- **构建**：原准备容器还叠加了BRRR镜像层；便携包装从相同固定底镜像加独立锁定的Flare准备环境构建，不要求clone BRRR。本包装没有再完成首次全量GPU导出。首次完整导出与已采用核心的签名权重复用有不同资源峰值；保留日志、检查可用显存／RAM／磁盘。不要根据通用OOM提示就切换allocator，或删掉签名／精度校验。镜像、GPU、核心能力必须匹配。
- **权限**：容器需pinned host memory和CUDA访问，原配置使用root及seccomp=unconfined；这里保持已测权限条件，没有声称已完成最小权限加固。接口仅回环绑定。
- **宿主参数**：成绩来自已有615.78.08驱动、`iommu=pt`和既有PCIe P2P／ACS配置；本教程不修改驱动、IOMMU、ACS、功耗或风扇。尚未隔离量化每项宿主参数的收益，不能要求任意机器照抄ACS或声称关闭隔离必然更快。
- **硬件目标**：6000D名义带宽1397.872GB/s，相对社区Max-Q参考1792GB/s约78%；703粗折算约548 token/s，只作参考，不是硬件性能上限或复现等价证明。

<a id="sources"></a>

### 8. 参考来源 / Sources

- [DeepSeek原版checkpoint与固定revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/1bae0e1088993b9b82de08f59de5be5a34e42170)
- [NVIDIA Hyperflare：准备与原生服务架构](https://github.com/NVIDIA/hyperflare-inference/tree/0a8c20f4443229d2292853f9477886911e5f00c6)；[固定准备依赖](https://github.com/NVIDIA/hyperflare-inference/tree/d3d0e783555c023ba742d53ce7c77833df55d0d0)
- [官方recipes固定源码](https://github.com/local-inference-lab/hyperflare-recipes/tree/18c9055ed5d9871373c366d8c2b8e9f3070d5f3c)
- [FlashInfer/b12x基础提交](https://github.com/local-inference-lab/flashinfer/tree/86c9f67a2d75cf0f7af9707526bc8311829dcc01)；[CSF PR191](https://github.com/local-inference-lab/flashinfer/pull/191)
- [BRRR代码基准来源](https://github.com/fraserprice/DeepSeek-4.1-Flash-1017-BRRR/tree/2aff97254f4b9005e181b91386c120505e091c18)
- [社区持续客户端固定源码](https://github.com/local-inference-lab/llm-inference-bench/tree/13ffdf582ef271645a8b75fa7902ecf15f600c24)
- [OpenAI GSM8K](https://github.com/openai/grade-school-math)；完整测试集SHA256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`
- [NVIDIA RTX PRO 6000 Max-Q参考规格](https://www.nvidia.com/en-au/products/workstations/professional-desktop-gpus/rtx-pro-6000-max-q/)

代码、补丁与上游许可归属见 `THIRD_PARTY_NOTICES.md` 和 `licenses/`。本文说明集中在本README；脚本、配置和合成结果分别位于 `scripts/`、`bench/`、`compose.yaml` 和 `evidence/`。不提供模型权重、签名私钥、医院／业务数据或原主机凭据。

---

<a id="en"></a>

## English

This standalone recipe documents the **Flare + CSF191 configuration adopted on December 2, 2026**, using four RTX 6000D GPUs with TP4. The coding fixture achieved a **601 token/s single-stream median** and **1269 / 1962 / 2724 token/s aggregate decode** at concurrency 4 / 8 / 16. It retains a **1,048,576-token per-request context limit, 16 active slots, and 9,437,184 tokens of shared runtime KV capacity**.

These are synthetic qualification measurements for the adopted configuration, not average live traffic. A separate sustained-text fixture measured 370 / 1025 / 1560 token/s at C1 / C8 / C16. **Cold long-context prefill reached 86°C on GPU3. Continuous full-load cooling has not passed qualification.** Short-run throughput must not be multiplied into a guaranteed daily output. Upstream describes Hyperflare as a research prototype; local adoption does not establish general production maturity.

### Contents

1. [Measurements](#en-results)
2. [Architecture and memory](#en-stack)
3. [Pinned environment](#en-versions)
4. [Download and prepare](#en-build)
5. [Serve and protect](#en-serve)
6. [Reproduce and validate](#en-test)
7. [Limits](#en-limits)

<a id="en-results"></a>

### 1. Measurements

The code fixture uses about 2.15K input tokens, temperature 1, top-p 1, thinking disabled, at most 2048 output tokens with natural EOS, and five rounds per concurrency level. A fresh-prefix, one-output-token prefill probe precedes a cached decode pass with the same prompt.

| Metric | C1 | C4 | C8 | C16 |
| --- | ---: | ---: | ---: | ---: |
| Code decode, token/s | **601** | **1269** | **1962** | **2724** |
| Effective code prefill, token/s | 14527 | 15330 | 15506 | 15481 |
| One-token probe TTFT p50, ms | 148 | 535 | 1047 | 2084 |
| Draft acceptance | 71.6% | 82.6% | 78.2% | 81.6% |

C1 reports the median stream rate. Multi-stream decode counts output only in the common interval after every stream starts and before any finishes, accumulated across rounds. The aggregate 2724 is not each user's rate. Effective prefill divides fresh input tokens by the slowest first-token latency in each batch, accumulated across rounds; it includes client and server overhead. Acceptance is `accepted_drafts / verification_drafts`, not CUDA Graph coverage.

Longer nearly uncached prompts, with one generated token, measured:

| Fixture | Actual aggregate prompt tokens | Effective prefill, token/s |
| --- | ---: | ---: |
| C1, approximately 8K | 8156 | 26270 |
| C1, approximately 65K | 64851 | 29353 |
| C1, approximately 131K | 130552 | 28692 |
| C4, approximately 8K each | 32614 | 25875 |
| C8, approximately 8K each | 65220 | 27000 |

Each request reused 0–1 tokens. These rates use aggregate fresh tokens divided by batch client wall time. They are different fixtures from the short code probe.

The unmodified `local-inference-lab/llm-inference-bench` client, commit `13ffdf582ef271645a8b75fa7902ecf15f600c24` (v0.9.2), measured **369.56 / 1025.16 / 1559.85 token/s** at C1 / C8 / C16: ctx0, 30 seconds per cell, 8192 output cap, temperature 1, EOS ignored by default. Continuous OpenAI usage matched server totals exactly: 11086 / 30748 / 46768. This is one stochastic sustained-text run, not the code fixture. Default reasoning/template behavior has not been fully paired across frameworks, so it does not establish an absolute cross-framework gain.

| Mixed workload | Result |
| --- | --- |
| Cold near-1M input plus eight new short requests | Long TTFT 53.53s; short end-to-end aggregate 707.29 token/s, TTFT p95 1.348s |
| Two warmed near-1M histories generating together, eight shorts then four images inside the common interval | 23.58s common output window; shorts 688.27 token/s, TTFT p95 1.422s |
| Two independent near-1M histories, append a turn, then eight cold shorts and four images | Reused 1,035,076 / 1,035,072 tokens; new prompts 1,036,918 / 1,036,914; 8192 output tokens each; 36.07s common interval; correct retrieval; shorts 645.00 token/s, TTFT p95 1.383s |
| One cold near-1M request with one short arrival each second, 180 arrivals | 180/180 completed; short TTFT p95 0.865s, completion p95 4.751s; long TTFT 173.24s |
| Full GSM8K, actual temperature 1, thinking off | 1279/1319 (96.97%), no output truncation; one dataset/run does not prove general quality equivalence |
| Protocol and vision | Chinese history constraint, tool round trip, reasoning/final stream separation, images, and streaming usage passed |

The eight shorts and four images complete sequentially within the two long streams' common window; this is not 14 streams decoding throughout. The incremental fixture's short prompts reused one token each. Only two independent near-1M histories were validated, not eight or sixteen. Numeric evidence is in `evidence/`; timing files retain arrival-time/cumulative-token pairs. `scripts/check-results.py` reconstructs the measured code windows offline.

<a id="en-stack"></a>

### 2. Architecture and memory

The pipeline is **official checkpoint → Python preparation with Ignition / hyperflare-recipes → PyTorch and FlashInfer/b12x compilation and CUDA Graph capture → signed core → native Flare / Helios Rust serving**. GPU graphs execute the model; Rust handles requests, scheduling, cache storage, and replay. Serving does not use vLLM. This is not BRRR's Python launcher rewritten in Rust.

The core targets SM120/GB202 TP4 with 16 slots, 4K prefill chunks, seven DSpark draft tokens, packed adaptive verification, verification capacity 128, graph budget 64, and vocabulary-parallel sampling. Runtime alpha is 1.0 with the balanced scheduler. The draft head uses NVFP4, the Markov head FP8, and MLA computation BF16; these settings do not describe all model weights or all KV storage.

CSF PR191 provides compact reading of MXFP4 expert weight scales. It is not whole-model NVFP4 quantization or four-bit KV compression. The recipe uses approximately 188.8GiB of host RAM for Engram tables and 64G of host prefix cache, with an 82G per-GPU runtime budget.

The actual shared KV pool is about 31.5GiB total, around 7.875GiB per GPU. A previous BRRR baseline had about 2.125GiB per GPU and 2,166,379 shared tokens. The new token capacity is about 4.36 times that baseline, reflecting budget, fixed allocations, and cache layout. Those contributions have not been fully itemized. Do not attribute the whole gain to KV compression or the Rust language. Replacing only the runtime while keeping the same core did not yield a comparable increase.

This core uses the unchanged recipes base plus the FlashInfer PR191 patch. It does not enable experimental row-sharded execution, 16K prefill, extra PDL/DSMEM switches, or the separately prepared recipes PR93 port.

<a id="en-versions"></a>

### 3. Pinned environment

- Four RTX 6000D GPUs, SM120/GB202, approximately 83.14GiB CUDA-visible memory each, PCIe 5.0 ×16 and no NVLink; 448-bit memory, nominal 1397.872GB/s bandwidth.
- AMD EPYC 9335, approximately 755GiB visible RAM; GPUs on NUMA0, CPUs0–31. Serving container RAM and RAM-plus-swap limits are both 350GiB.
- Linux x86-64, driver615.78.08, kernel6.8.0-151, Docker, Compose v2 and NVIDIA Container Toolkit.
- Official checkpoint revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, 48 shards, about510GB.
- Recipes `18c9055ed5d9871373c366d8c2b8e9f3070d5f3c`, including its unchanged `uv.lock`.
- Preparation Ignition / Heliopause dependency `d3d0e783555c023ba742d53ce7c77833df55d0d0` from NVIDIA/hyperflare-inference.
- FlashInfer/b12x base `86c9f67a2d75cf0f7af9707526bc8311829dcc01`, with the exact included PR191 patch. PR head `ec6e08c979c8b90b0ea3eb345ed568702adfbefb`.
- Python3.12, uv0.13.10, Rust1.100.1, PyTorch2.14.1+cu132; remaining dependencies are locked.
- Builder base: `ghcr.io/local-inference-lab/vllm@sha256:376745af9ebffe0ecb3a9b7ee3d2040027834e58e3248898e52487255f33125a`.
- Serving image: `ghcr.io/local-inference-lab/flare@sha256:1815a176f05365b6495812662ed2a6c18e7befa5a90fa0cf5995b6e5b835f6aa`. Measured local image ID: `sha256:bca5b246a3a01beb52af60f5be099fbcc386d9db6dc9f0155e6feecd26c48785`.

Allow at least **1.3TB free NVMe** for source weights, converted weights/cores, images, and compile caches; check actual free capacity. The 350GiB container limit is not a whole-host minimum: Engram, caches, compilers, the OS, and other services need headroom. Models and exported cores are downloaded/built locally and are not distributed here. Other GPUs or topologies require new planning and validation.

<a id="en-build"></a>

### 4. Download and prepare

Clone this repository independently; BRRR is not required. The supplied systemd unit assumes `/opt/ds41-flare`. Select a dedicated host or stop the other owner of GPU0–3 before GPU work. Have the Hugging Face CLI, Docker access, Python3 and Git installed.

```bash
sudo install -d -m 0755 -o "$(id -u)" -g "$(id -g)" /opt/ds41-flare
git clone https://github.com/aeternums/deepseek-v41-flash-rtx6000d-flare.git /opt/ds41-flare
cd /opt/ds41-flare
export MODEL_DIR=/models/DeepSeek-V4.1-Flash-1017
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 --local-dir "$MODEL_DIR"
find "$MODEL_DIR" -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l
# Expect 48, plus all tokenizer, template and configuration assets.
nvidia-smi
nvidia-smi topo -m
numactl --hardware
df -h . "$MODEL_DIR"
python3 scripts/guard.py --self-test
python3 scripts/check-results.py
./scripts/prepare.sh

sudo install -m 0644 ds41-flare-guard.service /etc/systemd/system/ds41-flare-guard.service
# Dedicated-host installation: assess systemd/NVIDIA cgroup interactions first on shared hosts.
sudo systemctl daemon-reload
sudo systemctl enable --now ds41-flare-guard.service
./scripts/export.sh
```

Dependency preparation exposes no GPU. Export selects GPU0–3, CPUs0–31 and NUMA0, with320GiB host RAM, and requires each GPU below512MiB used and70°C. It performs a complete first export without `--reuse-weights` or `--no-weights`. The adopted core reused compatible, signature- and layout-checked cached weights; a first export has different time and resource peaks. The native allocator has expandable segments disabled to preserve the prepared pointer environment.

After successful export, `.env` is generated from the printed cache entry and the local public publisher profile. The timestamped core directory and local key fingerprint will differ from the original deployment. Keep those local values. Never copy another host's private signing key or hard-code its fingerprint. A failed export preserves its container and logs for diagnosis and does not retry or delete them automatically.

<a id="en-serve"></a>

### 5. Serve and protect

```bash
./scripts/start.sh
python3 scripts/smoke.py
docker compose logs --tail 80 deepseek
curl -fsS http://127.0.0.1:18020/v1/models
curl -fsS 'http://127.0.0.1:18020/metrics?format=json'
```

The start wrapper sets NUMA memory affinity before starting a stopped container; it does not update a running GPU container. Compose fixes16 slots,82G per GPU, RAM Engram,64G host prefix cache, DSpark7, adaptive alpha1, budget128, and balanced scheduling. The core supplies the1M limit. The external model ID remains `DeepSeek-V4.1-Flash-1017`; the API is `http://127.0.0.1:18020/v1`. It binds to loopback. Add an authenticated reverse proxy for remote users rather than exposing an unauthenticated endpoint.

The two dangerous-approval arguments accept only the exact locally generated public-key fingerprint and `local-development` namespace. Signature checks remain enabled. The private key stays under `work/` and is not mounted into serving; only the public profile and core are mounted.

The supplied guard covers the actual containers `ds41-flare-export` and `ds41-flare`, on GPU0–3 only. It stops them at85°C immediately,83°C for three observations approximately4s apart, less than64GiB host available RAM, or three telemetry failures. It writes `work/thermal-stop.json`; startup/export refuse to continue while this exists. Investigate and cool the host before manually resolving the incident. Do not automatically delete the marker. An explicit guard stop is respected by Docker's `unless-stopped` policy. The guard does not fix cooling.

Stop with `docker compose stop deepseek`. Inspect protection with `systemctl status ds41-flare-guard.service` and `journalctl -u ds41-flare-guard.service -n 50 --no-pager`. There is no automatic switch to BRRR.

<a id="en-test"></a>

### 6. Reproduce and validate

The portable packaging was checked for syntax, CPU policy logic and offline result reconstruction. **This publication did not interrupt production for another empty-cache GPU rebuild.** Original core qualification results are included; a new machine must run its own acceptance tests.

```bash
python3 scripts/check-results.py   # Offline; no API requests.
python3 scripts/smoke.py
python3 bench/api-compat.py http://127.0.0.1:18020 api-compat.json
python3.12 -m venv .venv
.venv/bin/pip install -r bench/requirements.txt
.venv/bin/python bench/benchmark.py --self-test
export BENCH_NAMESPACE=first-independent-run
mkdir -p runs
MODEL_DIR="$MODEL_DIR" .venv/bin/python bench/benchmark.py \
  runs/code-first 16 http://127.0.0.1:18020
mkdir -p runs/prefill-first
(cd runs/prefill-first && python3 ../../bench/prefill.py http://127.0.0.1:18020)

# Dedicated, thermally qualified window only; do not run stress fixtures in parallel.
mkdir -p runs/incremental-first
(cd runs/incremental-first && BASE_URL=http://127.0.0.1:18020 python3 ../../bench/capacity-pressure.py 2)
python3 bench/gsm8k.py --base http://127.0.0.1:18020 \
  --model DeepSeek-V4.1-Flash-1017 --n 1319 --concurrency 16 --max-tokens 2048 \
  --reasoning-effort '' --out runs/gsm8k.json --label flare-alpha1
```

Code calibration uses the checkpoint tokenizer locally; it does not require vLLM's `/tokenize` endpoint. Use a new namespace and a non-existing output directory for each full run. Record cold versus hot prefix reuse, input length, concurrency, temperature, and estimator separately. The included fixture waits for the target GPUs to cool but does not resolve inadequate cooling.

For the sustained community fixture, clone `https://github.com/local-inference-lab/llm-inference-bench.git` into `work/community-client`, checkout commit `13ffdf582ef271645a8b75fa7902ecf15f600c24`, then install the client dependencies and run:

```bash
.venv/bin/pip install httpx==0.28.1 rich psutil
LLM_BENCH_NO_UPDATE_CHECK=1 .venv/bin/python work/community-client/llm_decode_bench.py \
  --host 127.0.0.1 --port 18020 --concurrency 1,8,16 --contexts 0 \
  --duration 30 --max-tokens 8192 --temperature 1 --skip-prefill \
  --no-hw-monitor --display-mode plain --no-resume --output runs/community.json
```

Do not upload results automatically. Verify the model ID,1M context,16 slots, actual KV page capacity, tool and reasoning protocol, vision, code C1/4/8/16, real overlap of the two independent long output windows, cold short prompts, and protection coverage. HTTP200 or successful pool allocation is not a substitute for correct generation.

<a id="en-limits"></a>

### 7. Limits

- This core fixes temperature1 and top-p1 and clamps unsupported values. A request carrying temperature0 is not greedy. Portable fixtures explicitly request T1; some stored fixtures originally requested0 but executed at1. Free sampling needs a different core and new qualification.
- Shared9.44M KV capacity is not a9.44M per-request context or16 independent1M sessions. Only two independent near-1M histories have been measured; state, snapshots, and scheduling have additional costs.
- Cold long prefill reached86°C. The original temporary test container was outside an old guard's stop list. Deployment coverage was corrected; this recipe includes a guard for its own names. Continuous cold-prefill load can still stop the service. No24-hour full-load stability claim is made.
- The original builder had an additional BRRR image layer. The portable builder starts from its pinned base with the separately locked Flare preparation environment, without depending on a BRRR clone. First full conversion has not been rerun using this publication wrapper. A new build must pass the supplied acceptance tests.
- The measured setup uses root containers, pinned memory and `seccomp=unconfined`. Least-privilege hardening was not qualified; the API binds to loopback.
- Existing host settings included `iommu=pt` and PCIe P2P/ACS adjustments. The recipe does not modify drivers, IOMMU, ACS, clocks, power or fans. Their independent contributions were not isolated. Do not copy isolation changes blindly onto another host.
- The6000D's nominal1397.872GB/s bandwidth is about78% of the1792GB/s Max-Q reference. Scaling703 by that ratio gives roughly548 token/s as a rough code-fixture reference, not a performance ceiling or proof of equivalent reproduction.

See the shared [primary sources](#sources) above, and `THIRD_PARTY_NOTICES.md` for attribution. This README holds the complete explanation; code/configuration and synthetic evidence remain separate. No weights, compiled cores, private keys, business data or host credentials are published.
