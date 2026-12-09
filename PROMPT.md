# 给 AI 的提示词文档（复刻与迭代）

本文档提供两份可直接复制给任意 AI 编程助手使用的提示词：
1. **[Part 1：从零复刻提示词](#part-1从零复刻提示词one-shot-prompt)** — 用于从零完整复刻本项目（HAOS 加载项 + LX06 音箱端脚本 + 音频管线 + 文档）。
2. **[Part 2：继续迭代提示词](#part-2继续迭代提示词continuation-prompt)** — 用于在现有架构与硬件约束下继续排查或开发新功能，并同步更新到 GitHub 仓库。

---

## Part 1：从零复刻提示词（One-Shot Prompt）

````markdown
请为我构建一个用于**小米小爱音箱 Pro（LX06）**对接 **Home Assistant Assist** 与 **Music Assistant** 的完整工程方案，实现**纯本地低延迟唤醒 + 高精度本地中文短句识别 + 无线高稳定性音乐播放**，完全脱离小米云端响应并严格脱敏（严禁写入任何真实 Token / API Key / 真实内网 IP / 密码）。

### 1. 目标目录结构
- `README.md`：中文使用手册、架构图（Mermaid）、部署教程与踩坑总结
- `PROMPT.md`：给 AI 的复刻与后续迭代提示词
- `.gitignore` / `.gitattributes`（强制 shell/py/yaml/md/Dockerfile 使用 `LF` 换行，`.wav` 标记为二进制）
- `addon/open_xiaoai_bridge/`
  - `Dockerfile`
  - `config.yaml`
  - `server.py`
- `speaker/data/`
  - `init.sh`
  - `audio/start_squeezelite.sh`
  - `audio/watch_squeezelite.sh`
  - `audio/ding.wav`（短促提示音）

### 2. HAOS 端加载项 (`addon/open_xiaoai_bridge/`) 详细规范
1. **`Dockerfile`**：
   - 基于 `python:3.11-slim`，设置环境变量 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` 防止 ONNX/OpenBLAS 在 ARM Cortex-A55 上自旋抢占 CPU。
   - 安装系统依赖：`curl bzip2 ca-certificates libspeexdsp1`。
   - 安装 Python 依赖：`websockets aiohttp sherpa-onnx numpy`。
   - 预下载以下 3 个模型到 `/models`：
     - 唤醒模型：`sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01.tar.bz2` 解压至 `/models`
     - 本地 ASR：`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2` 解压至 `/models/sensevoice`
     - 神经 VAD：`silero_vad.onnx` 存放至 `/models/silero_vad.onnx`
2. **`config.yaml`**：
   - `version: "1.1.0"`，`host_network: true`，架构支持 `aarch64` / `amd64` / `armv7`。
   - 配置项包含 `ha_url`（默认 `"http://127.0.0.1:8123"`）、`ha_public_url`（示例 `"http://192.168.1.100:8123"`，留空时自动探测宿主机局域网 IP）、`ha_token`（默认空字符串 `""`，type `password`）、`pipeline_name`、`local_stt: true`（type `bool`）、`wake_verify: false`（type `bool`）。
3. **`server.py`（WebSocket 服务监听 `0.0.0.0:4399`）**：
   - **协议适配 (`open-xiaoai/client`)**：
     - 连接建立后发送 `start_recording` 指令：`{"pcm": "noop", "channels": 8, "bits_per_sample": 16, "sample_rate": 16000, "period_size": 640, "buffer_size": 3200}`（640 采样 = 40ms 周期，降低 4 倍解包开销并避免音箱 ALSA 丢帧）。
     - 音箱发来的二进制 WebSocket 帧实际为 UTF-8 JSON 包装（`json.loads(msg.decode("utf-8"))["bytes"]`），需解包后 reshape 为 `(-1, 8)` `int16`：`0..5` 为 6 个 PDM 麦克风，`6..7` 为 `TDMOUT_B` 硬件回放参考声道。
   - **唤醒词锁定 6 麦 DOA (`Beamformer6Mic`)**：
     - 维护 0.6 秒（`9600` samples）6 通道环形缓冲；待机时保持全向 6 麦均值（`lags = [0]*6`）。
     - 唤醒触发且参考音量 `ref_rms <= 0.004` 时，对环形缓冲做去均值与一阶预加重高通（`x[1:] - 0.95*x[:-1]`），在 **300–3500 Hz** 频段执行 **GCC-PHAT** 计算各麦相对第 0 麦在 `[-4, +4]` 采样范围内的峰值延迟（要求主峰比次峰高至少 `1.15x`），并将延迟锁定至整条指令录音结束，杜绝 10ms 跳变失真。
   - **回声消除 (`SpeexAEC`)**：
     - 通过 `ctypes` 调用 `libspeexdsp.so.1`（`frame_size=160`, `filter_length=2048`）。
     - 唤醒流使用线性 AEC + Speex `preprocess`；STT 流仅在参考通道活跃后 **0.35s 滞回窗口** 内使用纯线性 AEC 输出（否则直接走高保真波束音频，避免过度降噪吞字）。
   - **唤醒检测、KWS 专用前端与二次确认 (`KwsEnhancer` + `KeywordSpotter` + SenseVoice Verify)**：
     - 静音期 KWS 旁路 `speex_preprocess_run`（仅在参考通道活跃后 0.35s 滞回窗内走 AEC），经专用 `KwsEnhancer`（100Hz 滑动平均高通 + 平滑动态 AGC，目标 RMS `0.06`、上限 `25x` + `tanh` 软限幅）送到模型；能量门限 `recent_raw_rms > 0.0006` 仍基于未放大电平判断。
     - `KeywordSpotter` 显式设置 `num_threads=1`，`/models/keywords.txt` 写入 4 条普通话三声变调与快读变体（`n ǐ/n í h ǎo j ī/j í m ǐ`，主变体 `:1.5 #0.30`，辅变体 `:1.2 #0.34`，整体 `keywords_threshold=0.32`）。
     - 默认 `wake_verify=false` 实现 0 延迟即时唤醒；若开启 `wake_verify=true`，可在待机维护 `1.4s`（`22400` samples）环形缓冲与 `0.6s` DOA 快照做异步 SenseVoice 二次确认（验证期间继续将新音频写入 `0.8s` `pre_roll` 防抢话丢首字）。
   - **唤醒灯光、提示音调度与 Ducking**：
     - 唤醒时并发降低 HA 中正在播放的 `Xiaoai` `media_player` 音量至 `<= 0.05`（结束时在 `finally` 恢复）；
     - `run_shell` 命令并发执行**点亮原厂唤醒灯环 `/bin/show_led 1`、先后台播 `aplay -D notify /data/audio/ding.wav`，再后台 `ubus call mediaplayer player_play_operation '{"action":"pause"}'`**；跳过录音或 TTS 播报结束 `finally` 时以 `wake_seq` 防并发误灭，调用 `/bin/shut_led 1` 熄灯。
   - **Silero VAD + 0.35s 前卷 + 整句统一 RMS 归一化**：
     - 由于 LX06 远场说话原始电平仅 `-60 dBFS`，需通过零漂移 ~100Hz 滑动平均高通（`window=161`）后，用 `np.tanh(hp_f32 * 25.0)` 预放大再送入 `SileroVAD`（`threshold=0.35`, `min_silence_duration=0.45`, `min_speech_duration=0.15`, `window_size=512`），且仅在 `ref_rms < 0.004` 时送入 VAD 防止提示音误触发；同时辅以能量兜底 `hp_rms > 0.0025 and ref_rms < 0.003`。
     - 检测到说话前用 `0.35s`（`5600` samples）`pre_roll` 缓存防吞首字；说完静默 `0.35s`（结合 VAD hang-over 总计约 0.8s）或无声超时 `4.0s` / 最长 `8.0s` 截断。
     - 对整句有效人声按 20ms（`320` samples）分帧，取最响前 30% 帧计算 `active_rms`，整句统一乘以 `gain = min(50.0, max(2.0, 0.12 / active_rms))` 并做 `tanh(x * gain * 1.1) / 1.1` 软限幅。
   - **本地 ASR 与 HA Assist 通信 (`HAAssistClient`)**：
     - 启用 `local_stt` 时，加载 `OfflineRecognizer.from_sense_voice(model=..., tokens=..., num_threads=2, sample_rate=16000, language="zh", use_itn=True)`，首尾各补 `0.15s` 零后在 `asyncio.to_thread` 中推理。
     - 持久化连接 HA WebSocket，缓存目标 `pipeline_id`；过滤纯标点/空结果后发送 `assist_pipeline/run`（`start_stage="intent", end_stage="tts", input={"text": text}`，断线自动重连重试 1 次）。关闭 `local_stt` 时回退 `start_stage="stt"` 音频流模式。
     - 将 `tts_output.url` 中的 `http://127.0.0.1:8123` 替换为 `HA_PUBLIC_URL` 后通过 `ubus call mediaplayer player_play_url` 在音箱上播报，并估算时长等待后恢复音乐音量。

### 3. 音箱端脚本 (`speaker/data/`) 详细规范
- **`audio/start_squeezelite.sh`**：设置 `LD_LIBRARY_PATH=/data/audio/lib`，写入 `-200` 至 `/proc/$$/oom_score_adj`，使用 `exec /data/audio/bin/squeezelite -n 'Xiaoai-LX06' -o default -b 512:512 -C 5`（禁止 `-z` daemonize，缩减缓冲并空闲 5 秒关闭 ALSA 设备）。
- **`audio/watch_squeezelite.sh`**：无限循环调用 `start_squeezelite.sh`（间隔 3 秒），防止 LX06 115MB 内存触发 OOM 后掉线不恢复。
- **`init.sh`**：开机等待 5 秒后清理旧守护并后台拉起 `/data/audio/watch_squeezelite.sh`，随后守护循环运行 `/data/open-xiaoai/client`（地址优先读取 `/data/open-xiaoai/server.txt`，默认写脱敏示例地址 `ws://192.168.1.100:4399`）。
````

---

## Part 2：继续迭代提示词（Continuation Prompt）

````markdown
你正在基于已有 GitHub 仓库 `xiaoai-lx06-ha-bridge` 继续优化或扩展功能。操作前请务必遵守以下架构与硬件约束。

### 现有架构与不可破坏约束
1. **小爱音箱 Pro（LX06）硬件与系统边界**：
   - 总内存仅 **115 MB**、无 Swap、`/data` 剩余空间有限：严禁在音箱本机运行 `sherpa-onnx` 或重型 Python/音频推理进程（会触发 OOM Killed）。
   - 保留 `idootop/open-xiaoai` 补丁固件 `1.94.13`（A/B 双分区），保留原厂 ALSA `dmixer` 软混音（播放必须走 `-o default` 或 `-D notify`，**禁止直接独占 `hw:0,0`**）。
   - **纯 HA 模式**：严禁向原厂 `pnshelper` / `mipns-xiaomi` 触发语音上报，避免唤醒时触发小米云端抢答。
   - SSH 使用 Dropbear（仅支持旧版 `ssh-rsa` 且无 SFTP Server，上传文件必须用 `scp -O`）；BusyBox **没有 `nohup`**，SSH 后台拉起常驻脚本必须用 `/sbin/start-stop-daemon -S -b -x ...`；文本文件必须保持 Unix `LF` 换行。
   - 音箱采集使用 `-D noop -c 8 -r 16000`：`ch0..5` 为 PDM 麦克风（远场人声原始电平约 `-60 dBFS`），`ch6..7` 为 `TDMOUT_B` 播放回采参考；`squeezelite` 必须保留小缓冲与空闲释放参数 `-b 512:512 -C 5` 及 `watch_squeezelite.sh` 守护。

2. **HAOS 加载项（`addon/open_xiaoai_bridge/`）约束**：
   - HAOS 宿主机本地加载项实际路径位于 `/mnt/data/supervisor/apps/local/open_xiaoai_bridge/`，重建命令为 `ha apps rebuild local_open_xiaoai_bridge`。
   - 修改 `config.yaml` 的 `version` 或 `options` schema 时，需留意 HA Supervisor 缓存刷新，并在 `server.py` 中对新增配置项提供安全默认值兜底。
   - 必须保留 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 以及 `KeywordSpotter(num_threads=1)`、`period_size=640 / buffer_size=3200`，避免回到高 CPU 占用或音箱 `arecord` 丢帧状态。
   - 如 HA 侧发生 `google_generative_ai_conversation` 工具参数校验错误（如 `disabled_by`/`hidden_by` `enum` 含 `None` 导致 `intent-failed`），检查 Google AI Conversation 是否误勾选了除 `Assist` 以外的系统管理 API（如 `homeassistant`）。

3. **敏感信息保护与 GitHub 同步规范（强制）**：
   - 在任何已验证生效的修改完成后，必须将脱敏后的代码与文档更新同步回 GitHub 仓库 `lianyanjiajia/xiaoai-lx06-ha-bridge`（`README.md` / `PROMPT.md` 同步反映最新状态）。
   - 提交与推送前**必须做全量脱敏检查**：严禁上传 `ha_token`、Gemini API Key、YTMusic Cookie、`options.json`、`askpass.*`、SSH 密码、真实内网 IP、设备 MAC 地址、个人域名或真实流水线 ID；配置文件中的敏感字段保持为空或使用 `192.168.1.100` 等通用占位符。

### 本次迭代需求
<在此填写你的新需求，例如：增加语音打断（Barge-in）停止 TTS 播报 / 支持更多自定义唤醒词 / 调整 VAD 静默超时与增益曲线 等>

### 交付与验证要求
- 在 HAOS / LX06 上验证日志、容器资源占用与真实功能正常后再提交 Git；
- 推送 GitHub 前检查 `git diff` 与关键字扫描确认零敏感信息泄露，并简要汇报改动与验证结果。
````
