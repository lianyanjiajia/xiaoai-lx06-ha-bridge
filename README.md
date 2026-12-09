# 小爱音箱 Pro（LX06）× Home Assistant 本地语音助手与 Music Assistant 无线音箱改造方案

将小米小爱音箱 Pro（代号 `LX06`）在**保留原厂硬件能力与 A/B 双分区安全回滚**的前提下，改造为：

1. **Home Assistant 本地高精度语音卫星（纯 HA 模式）**：彻底隔离小米云端响应，利用 HAOS 端内置的 **6 麦 GCC-PHAT DOA 波束成形 + 8 通道硬件回声消除（SpeexDSP AEC）+ 本地 KWS 唤醒 + Silero VAD + 本地 SenseVoice-Small (INT8) 语音识别**，无缝接入 Home Assistant Assist 管道与大模型对话；
2. **Music Assistant 无线高品质播放器**：在音箱本机部署极简轻量级 ARMv7 `squeezelite` 守护进程，通过 ALSA `dmixer` 软混音共存，语音交互时自动压低音乐音量（Ducking）、播报结束后恢复，并具备 OOM 缓冲保护与 3 秒自动拉起看门狗。

---

## 系统架构

```mermaid
flowchart LR
    subgraph LX06["小爱音箱 Pro (LX06, 115MB RAM, 1.94.13 补丁固件)"]
        MIC["6 PDM 麦克风 (ch0-5)<br/>+ TDMOUT_B 回采 (ch6-7)"] -->|"arecord -D noop -c 8<br/>640 samples / 40ms"| CLIENT["open-xiaoai/client<br/>WebSocket Client"]
        SQ["squeezelite (-b 512:512 -C 5)<br/>+ watch_squeezelite.sh 守护"] -->|"ALSA default -> dmixer"| SPK["扬声器输出"]
        UBUS["ubus player_play_url / aplay ding.wav"] -->|"ALSA notify -> dmixer"| SPK
    end

    subgraph HAOS["Home Assistant OS (HA Green / ARM64)"]
        BRIDGE["Open-XiaoAI Bridge Add-on (:4399)"]
        MA["Music Assistant Server (:3483 Slimproto)"]
        ASSIST["HA Assist Pipeline<br/>(intent -> LLM / 本地意图 -> TTS)"]

        CLIENT <-->|"8ch PCM / Shell 控制"| BRIDGE
        BRIDGE -->|"1. KwsEnhancer (25x AGC) + 按需 Speex<br/>2. KWS (你好基米 4变调变体 0延迟)<br/>3. 唤醒亮灯 (led L:1) + 6麦 DOA"| VAD["Silero VAD + 100Hz HPF<br/>+ 活跃帧统一归一化 (<=50x)"]
        VAD -->|"整句 float32"| ASR["本地 SenseVoice-Small INT8<br/>(~0.87s / 2s 音频)"]
        ASR -->|"start_stage: intent"| ASSIST
        ASSIST -->|"tts_url"| BRIDGE
        BRIDGE -->|"Ducking / 恢复音量"| MA
        MA <-->|"音频流"| SQ
    end
```

---

## 核心特性与实测指标

| 维度 | 方案设计与实测表现 |
| :--- | :--- |
| **硬件兼容** | 保留 `idootop/open-xiaoai` 补丁版官方 `1.94.13` 固件在 A/B 双分区（`boot0`/`boot1`），保留蓝牙、红外、LED、按键与 ALSA `dmixer` 混音 |
| **本地唤醒与灯光反馈 (KWS + LED)** | `sherpa-onnx-kws-zipformer-wenetspeech-3.3M`（含 `n ǐ/n í` 三声变调与快读 4 变体，`#0.30/#0.34` 紧阈值）+ 专用 `KwsEnhancer`（100Hz 高通 + 25× 动态增益 + 非放歌绕过 Speex）+ 唤醒瞬间调用 `/bin/show_led 1` 亮起原厂环形灯，播报结束后 `/bin/shut_led 1` 熄灭；默认 `wake_verify: false` **0 延迟即时唤醒**（也可按需开启二次确认） |
| **6 麦定向 + 回声消除** | 待机全向 6 麦均值降噪；唤醒瞬间通过 300–3500Hz **GCC-PHAT** 从唤醒快照计算并锁定声源方向延迟，消除逐帧跳变失真；使用通道 `6..7`（`TDMOUT_B`）做硬件参考实现线性 `SpeexAEC` |
| **短句识别优化** | 针对 LX06 原始语音电平极低（`-60 dBFS`）问题，在静音端点检测（Silero VAD + 验证期 `pre_roll` 衔接）完成后做**整句活跃帧统一 RMS 归一化**（最大增益 50× + `tanh` 软限幅），「关灯/开灯/暂停」首字清晰不吞字 |
| **本地高精度 ASR** | `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8`（`language="zh"`, `use_itn=True`），在 4 核 Cortex-A55（HA Green）上 2 秒音频推理约 **0.87 秒** |
| **CPU 与内存开销** | 帧长 `period_size=640 / buffer_size=3200` + `OMP_NUM_THREADS=1`，容器待机 CPU 从 ~190% 降至 **~66%**（4 核总计 ~16.5%），内存稳态 **~559 MiB** |
| **防 OOM 掉线** | 音箱端 `squeezelite` 采用 `-b 512:512 -C 5` 与 `oom_score_adj=-200`，RSS 从 14 MB 降至 **~8.3 MB**，并由 `watch_squeezelite.sh` 3 秒自愈拉起 |

---

## 仓库目录结构

```text
xiaoai-lx06-ha-bridge/
├── README.md                              # 完整项目说明、部署步骤与排错记录（本文档）
├── PROMPT.md                              # 给 AI 编程助手的从零复刻与继续迭代提示词
├── addon/
│   └── open_xiaoai_bridge/                # Home Assistant 本地加载项 (Add-on)
│       ├── Dockerfile                     # 预装 libspeexdsp1、sherpa-onnx、KWS/SenseVoice/SileroVAD 模型
│       ├── config.yaml                    # 插件元数据与配置项模板（已脱敏）
│       └── server.py                      # 6麦DOA + SpeexAEC + KWS + SileroVAD + SenseVoice + HA Assist 桥接服务
└── speaker/
    └── data/                              # 小爱音箱 LX06 /data 目录脚本（已脱敏）
        ├── init.sh                        # 开机自启脚本（后台拉起 squeezelite 守护与 open-xiaoai client）
        └── audio/
            ├── start_squeezelite.sh       # 轻量低内存 Squeezelite 启动脚本
            ├── watch_squeezelite.sh       # 进程保活循环脚本
            └── ding.wav                   # 140ms 唤醒提示音
```

> **安全提示**：仓库中的所有 Token、API Key、真实内网 IP、密码均已清空或替换为占位示例值。

---

## 部署指南

### 1. HAOS 端：`Open-XiaoAI Bridge` 本地加载项

1. 将本仓库 `addon/open_xiaoai_bridge/` 目录复制到 HAOS 的本地插件目录：
   - HAOS 宿主机路径：`/mnt/data/supervisor/apps/local/open_xiaoai_bridge/`（或通过 Samba 共享的 `/addons/open_xiaoai_bridge/`）
2. 在 HAOS 网页端 **设置 → 加载项 → 商店右上角菜单 → 检查更新/重新加载**，找到 **Open-XiaoAI Bridge** 并点击安装/重建。
3. 在加载项 **配置** 页面填写（切勿硬编码进仓库）：
   - `ha_url`: `http://127.0.0.1:8123`（`host_network: true` 下直连本机）
   - `ha_public_url`: 你的 HA 局域网访问地址，例如 `http://192.168.1.100:8123`（留空则自动探测本机局域网 IP，用于让小爱音箱拉取 TTS 音频）
   - `ha_token`: 在 Home Assistant 个人头像页面生成的长期访问令牌
   - `pipeline_name`: HA Assist 语音助手流水线名称（如 `哈基米` / `Assist`）
   - `local_stt`: `true`（启用内置 SenseVoice INT8；如需回退云端 STT 可改为 `false`）
   - `wake_verify`: `false`（默认 0 延迟即时唤醒；若环境极度嘈杂可设为 `true` 开启 SenseVoice 1.4s 唤醒词二次确认）
4. 启动插件，观察日志确认出现：
   - `Loaded local SenseVoice ASR: /models/sensevoice/model.int8.onnx`
   - `HA WS connected, cached pipeline ...`
   - `6-Mic Beamforming + 8ch AEC active`

### 2. 小爱音箱 LX06 端

前提：音箱已刷入 `open-xiaoai` 补丁固件（如 `LX06_1.94.13_patched.squashfs`），具备 SSH 权限且 `/data/open-xiaoai/client` 可用，`/data/audio/bin/squeezelite` 及依赖 `.so` 已放置就绪。

1. 编辑 `speaker/data/init.sh` 中的 `SERVER_ADDRESS`（或在音箱 `/data/open-xiaoai/server.txt` 中写入 `ws://<你的HA主机IP>:4399`）。
2. 将 `speaker/data/` 下脚本通过 `scp -O`（Dropbear 不支持 SFTP）部署到音箱 `/data/`：
   - `/data/init.sh`
   - `/data/audio/start_squeezelite.sh`
   - `/data/audio/watch_squeezelite.sh`
   - `/data/audio/ding.wav`
3. 确保全部脚本为 Unix `LF` 换行并赋予执行权限（`chmod +x`），使用 `/sbin/start-stop-daemon -S -b -x /data/audio/watch_squeezelite.sh` 启动或重启音箱生效（注：LX06 BusyBox 无 `nohup` 命令）。
4. **Music Assistant 配置**：在 Music Assistant 中启用 **Squeezelite (Slimproto)** 提供商，`Xiaoai-LX06` 将自动上线。

### 3. Home Assistant Assist 与 Google Generative AI 配置注意点

- 建议使用 **Google Generative AI**（Conversation + TTS）搭配本插件自带的 **本地 SenseVoice STT**（即使 HA 流水线里设置了云端 STT，插件 `local_stt: true` 时会自动走本地识字后通过 `start_stage: "intent"` 提交文本，跳过云端 STT 等待）。
- **重要避坑**：在 **Google AI Conversation → 配置 → 控制 Home Assistant（Control Home Assistant）** 中，**只勾选 `Assist`**，**不要勾选 `Home Assistant`**（系统配置管理 API），否则实体管理 Schema 中 `disabled_by`/`hidden_by` 枚举含 `None` 会导致 Google GenAI SDK 报错 `intent-failed`。

---

## 核心踩坑与排错实录

1. **为什么不用全量定制 ROM（`xiaoai-patch`），而保留补丁版原厂固件？**
   - 在该台 LX06 上测试自编译与上游 `xiaoai-patch` 镜像均在配网阶段卡黄灯无法连接 Wi-Fi；保留 `open-xiaoai` 1.94.13 在 A/B 双分区（`mtdblock4`/`mtdblock5`）加外挂 `/data/audio` 二进制，既零变砖风险又完整保留红外/蓝牙/ALSA `dmix` 混音。
2. **为什么不直接在音箱本机跑 `sherpa-onnx`？**
   - LX06 仅有 **115 MB RAM** 且无 Swap，本机加载唤醒/识别模型会直接触发内核 OOM `Killed`。把推理全部放在 HAOS 端、音箱仅做轻量采样转发与 `squeezelite` 播放最为稳定。
3. **为什么放弃“借用小米原厂 6 麦 `pnshelper` 识别结果”？**
   - 触发原厂 `ubus call pnshelper event_notify` 虽然能跑原厂算法，但会同步向小米云端发请求并触发原厂小爱抢答执行，违背脱离小米云端的目标；最终改为**纯 HA 模式 + HAOS 端自研 6 麦 DOA 波束成形**。
4. **为什么之前「关灯/开灯」短句识别率极低？**
   - **原始电平过低**：实测 LX06 硬件 6 麦本底干净（`-74 dBFS`），但无前级增益，正常距离人声仅 `RMS ≈ 0.0008~0.0014`（`-60 dBFS`）；原在线 AGC 爬升慢、上限仅 `12×`，短句首字几乎是耳语。
   - **提示音顺序阻塞**：原 `ubus` 阻塞约 `170ms` 后才播放 `ding.wav`，提示音被录进指令开头并把增益砸死到最低。
   - **小缓冲丢帧与高 CPU**：`period_size=160`（30ms 缓冲）让音箱 `arecord` 占用 ~74% CPU 产生丢帧，HAOS 端高频 JSON 解包与 ONNX 多线程自旋占满 ~195% CPU。
   - **云端多模态 STT 幻觉**：Gemini STT 对极轻中文短词易脑补错字并增加 1.5~2.5 秒延迟。
   - **解决**：`640/3200` 帧长 + `OMP_NUM_THREADS=1` + 先异步 `aplay` 后 `ubus` + Silero VAD `0.35s` 前卷 + 活跃帧统一归一化（`50×`）+ 本地 `SenseVoice INT8` 一次性全部解决。
5. **为什么 `google_generative_ai_conversation` 突然对所有指令报 `intent-failed`？**
   - `ha core logs` 报错 `ValidationError for FunctionDeclaration: parameters.properties.disabled_by.enum.1 Input should be a valid string [input_value=None]`。原因是给对话代理勾选了 `homeassistant` 管理工具集；只保留 `assist` 即可立刻恢复。
6. **为什么音箱播着播着会在 Music Assistant 掉线？**
   - `dmesg` 显示 `squeezelite` 默认 `-b 2048:3445` 占用约 14 MB 内存被 OOM Killer 强杀。通过 `-b 512:512 -C 5`、负 `oom_score_adj` 及 `watch_squeezelite.sh` 守护彻底解决。

---

## 后续同步与安全规范

- 每次在 HAOS 或 LX06 上验证通过新改动后，应将**脱敏后的代码与文档**同步更新至本仓库（`git commit && git push`）。
- 严禁提交任何 `ha_token`、API Key、`options.json`、`askpass.*`、YTMusic Cookie、SSH 密码、设备 MAC 地址或真实内网 IP。
