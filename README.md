# 🎙️ ASMR Sub Studio

跨平台本地 Web UI，将 **自动分轨（无损 FFmpeg）→ 日文高精度转录 → AI 语境字幕翻译（DeepSeek / 本地 Sakura-14B）→ 播放器同名 `.vtt` 输出** 整合为一条龙工作流。

使用 [`uv`](https://docs.astral.sh/uv/) 管理依赖与虚拟环境，**零 Node.js 构建依赖**，开箱即用。

---

## ✨ 核心特性

- **现代本地 Web UI（跨平台）**：FastAPI + 原生暗色单页前端，内置本地文件/文件夹浏览器与 SSE 实时日志流，Windows / macOS / Linux 体验一致。
- **自动分轨与合并（FFmpeg 无损流复制）**：
  - 自动探测 `.m4a / .mp4 / .mkv` 内置章节元数据；
  - 兼容网页复制的 Markdown 链接、换行/同行 `HH:MM:SS` / `MM:SS` 章节列表；
  - 按元数据原始标题命名单轨，支持按 RJ 号自动建文件夹，也支持将分轨译文字幕一键合并回完整整轨。
- **可插拔转录后端**：
  - **Windows（推荐）**：直接调用 [Faster-Whisper-TransWithAI-ChickenRice](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice) 预编译版 `infer.exe`（支持 CUDA 11.8/12.2/12.8、RTX 50 系列、AMD ROCm 与音声优化 ONNX VAD）；
  - **macOS Apple Silicon（推荐）**：原生支持 **`mlx-whisper`** Metal GPU 加速（`uv sync --extra mac`），内置 `whisper-large-v3-turbo` / `whisper-large-v3-mlx` / `kotoba-whisper-v2.1` 预设；
  - **跨平台纯 Python**：可选 `faster-whisper` 后端（`uv sync --extra faster-whisper`），支持 Windows / Linux / macOS。
- **高质量 AI 字幕翻译**：
  - **DeepSeek API（默认 `deepseek-flash`）**：默认关闭思考模式（提速 5×+、零截断），支持**全轨全文上下文 + 自动前缀缓存**（缓存命中率可达 70%–90%+），自动将同目录章节元数据注入上下文推断角色官名，无需手写人名表；
  - **本地离线 Sakura-14B**：自动托管 `llama-server` 启停并释放显存（支持 Windows CUDA 与 macOS Metal），严格遵循 SakuraLLM v2.0 无 system prompt + 多轮前文规范；
  - **实时 Token 与缓存统计**、断点续翻、错行自动重试与二分拆批；
  - 默认输出与音频完全同名的 **`.vtt`**（如 `01_track.m4a` + `01_track.vtt`），自动适配常见音频播放器挂载，亦支持 SRT / LRC / TXT 与双语导出。
- **隐私与密钥安全**：
  - 默认仅绑定 `127.0.0.1`；
  - 密钥与本机路径仅存于 `.gitignore` 忽略的 `data/settings.json` 或 `.env`，API 返回前端时强制打码脱敏。

---

## 🚀 快速开始

### 1. 安装 `uv`

```bash
# Windows (PowerShell)
pip install uv
# 或 macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装依赖并启动 Web UI

```bash
git clone https://github.com/leorxx11/asmr-sub-studio.git
cd asmr-sub-studio

# 安装核心依赖（零 Node.js 依赖）
uv sync

# 启动本地 Web 服务（默认自动打开 http://127.0.0.1:7860）
uv run asmr-sub-studio
```

> **可选依赖组**：
> - macOS Apple Silicon Metal GPU 转录（推荐）：`uv sync --extra mac`
> - 纯 Python 跨平台 `faster-whisper` 转录后端：`uv sync --extra faster-whisper`

### 3. 首次配置（在 Web UI「04 环境与密钥设置」中完成）

1. **FFmpeg / FFprobe**：若已在系统 `PATH` 中（如 macOS 执行 `brew install ffmpeg`）会自动识别，也可手动指定便携版路径。
2. **转录模型（按平台选配）**：
   - **Windows 推荐**：下载 [Faster-Whisper-TransWithAI-ChickenRice](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice/releases) 对应 CUDA 版本与 [`TransWithAI/whisper-ja-1.5B-ct2`](https://huggingface.co/TransWithAI/whisper-ja-1.5B-ct2)，在设置页填入 `infer.exe` 与模型目录；
   - **macOS (Apple Silicon) 推荐**：安装 `uv sync --extra mac`，选择 `mlx-whisper` 后端（自动走 Metal GPU 并拉取 HuggingFace MLX 权重，无需任何 `.exe`）；
   - **跨平台 / Intel Mac**：安装 `uv sync --extra faster-whisper` 并选择 `faster_whisper` 后端。
3. **字幕翻译（任选或双配）**：
   - **DeepSeek API**：填入 API Key（或在 `.env` 设置 `DEEPSEEK_API_KEY`）；
   - **本地 SakuraLLM**：配置 `llama-server`（Windows 可从 [llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases) 下载 CUDA 版；macOS 执行 `brew install llama.cpp`）与 [SakuraLLM GGUF 模型](https://huggingface.co/SakuraLLM)。

---

## 🖥️ 跨平台支持说明（Windows / macOS）

| 模块 | Windows | macOS (Apple Silicon) |
| :--- | :--- | :--- |
| Web UI & 后端 | ✅ 原生支持 | ✅ 原生支持 |
| 自动分轨（FFmpeg） | ✅ 支持 | ✅ `brew install ffmpeg` |
| DeepSeek / OpenAI API 翻译 | ✅ 支持 | ✅ 支持 |
| 本地 Sakura-14B (`llama.cpp`) | ✅ CUDA GPU | ✅ Metal GPU（统一内存） |
| 日文转录 | ✅ ChickenRice `infer.exe` (CUDA/ROCm) / `faster-whisper` | ✅ `mlx-whisper` (Metal GPU 原生加速) / `faster-whisper` (CPU Accelerate) |

---

## 🧪 开发与测试

```bash
uv sync --group dev
uv run pytest
uv run ruff check src tests
```

---

## 🔒 隐私与开源发布检查

- 所有用户配置与 API Key 均保存在 `data/settings.json` 或 `.env` 中，已由 `.gitignore` 严格忽略；
- 提交代码前请确认 `git status` 中不含 `.env`、`data/`、`*.gguf`、`*.bin`、音频或字幕文件。

---

## 🙏 致谢

- [TransWithAI/Faster-Whisper-TransWithAI-ChickenRice](https://github.com/TransWithAI/Faster-Whisper-TransWithAI-ChickenRice)
- [efwkjn/whisper-ja-1.5B](https://huggingface.co/efwkjn/whisper-ja-1.5B) & [TransWithAI/whisper-ja-1.5B-ct2](https://huggingface.co/TransWithAI/whisper-ja-1.5B-ct2)
- [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [SakuraLLM](https://huggingface.co/SakuraLLM) & [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)
- [FFmpeg](https://ffmpeg.org/)

## 📄 License

[MIT](LICENSE)
