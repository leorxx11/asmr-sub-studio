const $ = (id) => document.getElementById(id);

const state = {
  settings: {},
  env: {},
  defaultPrompts: {},
  chapters: [],
  mediaDurationMs: null,
  mediaTags: {},
  activeTaskId: null,
  activeEventSource: null,
  lastOutputDir: "",
  lastOutputs: [],
  fsTargetInput: null,
  fsMode: "file", // file | dir | append-file | append-dir
  fsCurrent: "",
  fsParent: "",
  fsHome: "",
};

function toast(msg, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

async function api(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

// =========================================================================
// Navigation
// =========================================================================
document.querySelectorAll(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    btn.classList.add("active");
    $(`view-${btn.dataset.view}`).classList.add("active");
  });
});

function switchView(name) {
  const btn = document.querySelector(`.nav-item[data-view="${name}"]`);
  if (btn) btn.click();
}

// =========================================================================
// Load & Apply Settings / Environment
// =========================================================================
async function loadSettings() {
  try {
    const data = await api("/api/settings");
    state.settings = data.settings;
    state.env = data.env;
    state.defaultPrompts = data.default_prompts || {};
    renderSettings();
    renderEnv();
  } catch (err) {
    toast(`加载设置失败: ${err.message}`, "err");
  }
}

function renderEnv() {
  const e = state.env;
  $("app-env-badge").textContent = `${e.os || ""} · Python ${e.python || ""}`;

  const items = [
    ["FFmpeg", e.ffmpeg?.ok, e.ffmpeg?.path || "未检测到（Mac 可 brew install ffmpeg）"],
    ["FFprobe", e.ffprobe?.ok, e.ffprobe?.path || "未检测到"],
    ["ChickenRice CLI", e.chickenrice_infer?.ok, e.chickenrice_infer?.path || "未配置 infer.exe"],
    ["whisper-ja 模型", e.whisper_ja_model?.ok, e.whisper_ja_model?.path || "未配置模型目录"],
    ["faster-whisper", e.faster_whisper_py?.ok, "uv sync --extra faster-whisper"],
    ["mlx-whisper (Mac)", e.mlx_whisper?.ok, "macOS Apple Silicon 预留接口"],
    ["llama-server", e.llama_server?.ok, e.llama_server?.path || "本地 Sakura 推理后端"],
    ["Sakura GGUF", e.sakura_gguf?.ok, e.sakura_gguf?.path || "未配置本地模型"],
    ["API 密钥", e.api_key_configured, state.settings.api_key_masked || "未配置"],
  ];

  const miniKeys = [
    ["FFmpeg", e.ffmpeg?.ok],
    ["转录", e.chickenrice_infer?.ok || e.faster_whisper_py?.ok],
    ["API", e.api_key_configured],
    ["Sakura", e.llama_server?.ok && e.sakura_gguf?.ok],
  ];
  $("sidebar-env-dots").innerHTML = miniKeys
    .map(([k, ok]) => `<span class="pill ${ok ? "ok" : "warn"}">${ok ? "●" : "○"} ${k}</span>`)
    .join("");

  $("env-status-grid").innerHTML = items
    .map(
      ([name, ok, desc]) => `
      <div class="status-card">
        <div class="status-card-head">
          <span>${name}</span>
          <span class="pill ${ok ? "ok" : "warn"}">${ok ? "就绪" : "未就绪"}</span>
        </div>
        <div class="status-card-path">${escapeHtml(desc || "")}</div>
      </div>`
    )
    .join("");
}

function renderSettings() {
  const s = state.settings;
  $("set-infer-exe").value = s.infer_exe || "";
  $("set-whisper-ja").value = s.whisper_ja_model_dir || "";
  $("set-ffmpeg").value = s.ffmpeg_path || "";
  $("set-ffprobe").value = s.ffprobe_path || "";
  $("set-llama-server").value = s.llama_server_path || "";
  $("set-sakura-gguf").value = s.sakura_gguf_path || "";
  $("set-library-dir").value = s.default_library_dir || "";

  const keyLabel = s.api_key_configured ? `已配置 (${s.api_key_masked})` : "未配置";
  for (const id of ["tl-key-status", "set-key-badge"]) {
    const el = $(id);
    el.textContent = keyLabel;
    el.className = `badge ${s.api_key_configured ? "ok" : ""}`;
  }

  // Transcribe defaults
  $("tr-backend").value = s.transcribe_backend || "chickenrice_cli";
  $("tr-model-preset").value = s.transcribe_model_preset || "whisper_ja";
  $("tr-mode").value = s.transcribe_mode || "gpu_standard";
  $("tr-task").value = s.transcribe_task || "transcribe";
  $("tr-custom-model").value = s.transcribe_custom_model || "";
  $("tr-overwrite").checked = Boolean(s.transcribe_overwrite);
  toggleCustomModelField();

  // Translate defaults
  $("tl-engine").value = s.translate_engine || "deepseek";
  $("tl-base-url").value = s.translate_base_url || "https://api.deepseek.com/v1";
  $("tl-model").value = s.translate_model || "deepseek-flash";
  $("tl-gguf").value = s.sakura_gguf_path || "";
  $("tl-output-style").value = s.translate_output_style || "zh_only";
  $("tl-suffix").value = s.translate_suffix || "";
  $("tl-batch").value = s.translate_batch_size ?? 15;
  $("tl-ctx").value = s.translate_context_size ?? 6;
  $("tl-full-ctx").checked = s.translate_full_track_context !== false;
  $("tl-thinking").checked = Boolean(s.translate_enable_thinking);
  $("tl-cleanup-srt").checked = s.translate_cleanup_src_srt !== false;
  $("tl-resume").checked = s.translate_resume !== false;
  $("tl-style-preset").value = s.translate_style_preset || "asmr_acg";
  $("tl-custom-prompt").value =
    s.translate_custom_prompt || state.defaultPrompts[s.translate_style_preset || "asmr_acg"] || "";
  $("tl-glossary").value = s.translate_glossary || "";

  const fmts = new Set(s.translate_formats || ["vtt"]);
  document.querySelectorAll(".tl-fmt").forEach((cb) => (cb.checked = fmts.has(cb.value)));

  refreshTranslateEngineUI();
}

async function saveAllSettings(extra = {}) {
  const payload = {
    settings: {
      infer_exe: $("set-infer-exe").value.trim(),
      whisper_ja_model_dir: $("set-whisper-ja").value.trim(),
      ffmpeg_path: $("set-ffmpeg").value.trim(),
      ffprobe_path: $("set-ffprobe").value.trim(),
      llama_server_path: $("set-llama-server").value.trim(),
      sakura_gguf_path: $("set-sakura-gguf").value.trim() || $("tl-gguf").value.trim(),
      default_library_dir: $("set-library-dir").value.trim(),
      transcribe_backend: $("tr-backend").value,
      transcribe_model_preset: $("tr-model-preset").value,
      transcribe_custom_model: $("tr-custom-model").value.trim(),
      transcribe_mode: $("tr-mode").value,
      transcribe_task: $("tr-task").value,
      transcribe_overwrite: $("tr-overwrite").checked,
      translate_engine: $("tl-engine").value,
      translate_base_url: $("tl-base-url").value.trim(),
      translate_model: $("tl-model").value.trim(),
      translate_style_preset: $("tl-style-preset").value,
      translate_custom_prompt: $("tl-custom-prompt").value.trim(),
      translate_glossary: $("tl-glossary").value.trim(),
      translate_enable_thinking: $("tl-thinking").checked,
      translate_full_track_context: $("tl-full-ctx").checked,
      translate_batch_size: Number($("tl-batch").value || 15),
      translate_context_size: Number($("tl-ctx").value || 6),
      translate_output_style: $("tl-output-style").value,
      translate_suffix: $("tl-suffix").value.trim(),
      translate_formats: [...document.querySelectorAll(".tl-fmt:checked")].map((x) => x.value),
      translate_cleanup_src_srt: $("tl-cleanup-srt").checked,
      translate_resume: $("tl-resume").checked,
    },
    ...extra,
  };
  const newKey = extra.new_api_key ?? ($("set-api-key").value.trim() || null);
  if (newKey) payload.new_api_key = newKey;

  const data = await api("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
  state.settings = data.settings;
  state.env = data.env;
  $("set-api-key").value = "";
  $("tl-api-key").value = "";
  renderSettings();
  renderEnv();
}

$("btn-save-settings").addEventListener("click", async () => {
  try {
    await saveAllSettings();
    toast("设置已保存到本地 data/settings.json", "ok");
  } catch (err) {
    toast(err.message, "err");
  }
});

$("btn-clear-api-key").addEventListener("click", async () => {
  try {
    await saveAllSettings({ clear_api_key: true, new_api_key: null });
    toast("已清除本地保存的 API 密钥", "ok");
  } catch (err) {
    toast(err.message, "err");
  }
});

$("btn-save-key-inline").addEventListener("click", async () => {
  const k = $("tl-api-key").value.trim();
  if (!k) return toast("请先输入 API Key", "err");
  try {
    await saveAllSettings({ new_api_key: k });
    toast("API Key 已安全保存到本地", "ok");
  } catch (err) {
    toast(err.message, "err");
  }
});

// =========================================================================
// Chapter Split & One-Click Pipeline
// =========================================================================
function renderChapters(chapters) {
  state.chapters = chapters || [];
  const tb = $("chapter-tbody");
  if (!state.chapters.length) {
    tb.innerHTML = '<tr><td colspan="5" class="empty-cell">暂无章节</td></tr>';
    return;
  }
  tb.innerHTML = state.chapters
    .map(
      (c) => `
      <tr>
        <td>${String(c.index).padStart(2, "0")}</td>
        <td>${escapeHtml(c.start_str)}</td>
        <td>${escapeHtml(c.end_str)}</td>
        <td>${escapeHtml(c.duration_str)}</td>
        <td>${escapeHtml(c.title)}</td>
      </tr>`
    )
    .join("");
}

async function probeMedia() {
  const path = $("split-source").value.trim();
  if (!path) return toast("请先选择或输入源文件路径", "err");
  try {
    const data = await api("/api/chapters/probe", { method: "POST", body: JSON.stringify({ path }) });
    state.mediaDurationMs = data.duration_ms;
    state.mediaTags = data.tags || {};
    $("split-media-info").textContent = data.duration_str
      ? `总时长 ${data.duration_str} · 检测到 ${data.chapters.length} 个内置章节 · 建议输出：${data.suggested_output_dir}`
      : `文件：${data.name}`;
    if (!$("split-outdir").value.trim() && data.suggested_output_dir) {
      $("split-outdir").placeholder = data.suggested_output_dir;
    }
    if (data.chapters.length) {
      $("chapter-text").value = data.chapters.map((c) => `${c.start_str} ${c.title}`).join("\n");
      renderChapters(data.chapters);
      toast(`已自动读取 ${data.chapters.length} 个内置章节`, "ok");
    } else {
      toast("该文件未包含内置章节，可直接粘贴网页章节文本解析");
    }
  } catch (err) {
    toast(err.message, "err");
  }
}

$("btn-probe-media").addEventListener("click", probeMedia);

$("btn-parse-chapters").addEventListener("click", async () => {
  const text = $("chapter-text").value.trim();
  if (!text) return toast("请先粘贴章节时间表", "err");
  try {
    const data = await api("/api/chapters/parse", {
      method: "POST",
      body: JSON.stringify({ text, total_duration_ms: state.mediaDurationMs }),
    });
    renderChapters(data.chapters);
    toast(`成功解析 ${data.chapters.length} 个章节`, "ok");
  } catch (err) {
    toast(err.message, "err");
  }
});

$("btn-clear-chapters").addEventListener("click", () => {
  $("chapter-text").value = "";
  renderChapters([]);
});

$("btn-split-media").addEventListener("click", async () => {
  const src = $("split-source").value.trim();
  if (!src) return toast("请先选择源文件", "err");
  if (!state.chapters.length) return toast("请先读取或解析章节列表", "err");
  try {
    const res = await api("/api/chapters/split-media", {
      method: "POST",
      body: JSON.stringify({
        source_path: src,
        output_dir: $("split-outdir").value.trim(),
        chapters: state.chapters,
        media_tags: state.mediaTags,
      }),
    });
    attachTask(res.task_id);
  } catch (err) {
    toast(err.message, "err");
  }
});

$("btn-split-sub").addEventListener("click", async () => {
  const src = $("split-source").value.trim();
  if (!src) return toast("请先选择整轨字幕文件", "err");
  if (!state.chapters.length) return toast("请先解析章节列表", "err");
  try {
    const res = await api("/api/chapters/split-subtitle", {
      method: "POST",
      body: JSON.stringify({
        source_path: src,
        output_dir: $("split-outdir").value.trim(),
        chapters: state.chapters,
        reset_timestamps: $("split-reset-ts").checked,
      }),
    });
    state.lastOutputDir = res.output_dir;
    toast(`已拆分 ${res.files.length} 个单轨字幕到 ${res.output_dir}`, "ok");
    $("btn-handoff-translate").classList.remove("hidden");
  } catch (err) {
    toast(err.message, "err");
  }
});

$("btn-run-pipeline").addEventListener("click", async () => {
  const src = $("split-source").value.trim();
  if (!src) return toast("请先选择源音视频文件", "err");
  if (!state.chapters.length) return toast("请先读取或解析章节列表", "err");
  try {
    const res = await api("/api/pipeline/start", {
      method: "POST",
      body: JSON.stringify({
        source_path: src,
        output_dir: $("split-outdir").value.trim(),
        chapters: state.chapters,
        media_tags: state.mediaTags,
        transcribe_backend: $("tr-backend").value,
        transcribe_mode: $("tr-mode").value,
        translate_engine: $("tl-engine").value,
        translate_base_url: $("tl-base-url").value.trim(),
        translate_model: $("tl-model").value.trim(),
        new_api_key: $("tl-api-key").value.trim() || null,
        custom_system_prompt: $("tl-custom-prompt").value.trim(),
        glossary: $("tl-glossary").value.trim(),
        enable_thinking: $("tl-thinking").checked,
        full_track_context: $("tl-full-ctx").checked,
        batch_size: Number($("tl-batch").value || 15),
        context_size: Number($("tl-ctx").value || 6),
        output_style: $("tl-output-style").value,
        formats: [...document.querySelectorAll(".tl-fmt:checked")].map((x) => x.value),
      }),
    });
    attachTask(res.task_id);
  } catch (err) {
    toast(err.message, "err");
  }
});

// Merge Modal
$("btn-merge-open").addEventListener("click", () => {
  if (state.lastOutputDir && !$("merge-manifest-path").value.trim()) {
    $("merge-manifest-path").value = state.lastOutputDir;
  }
  $("merge-modal").classList.remove("hidden");
});
$("merge-close").addEventListener("click", () => $("merge-modal").classList.add("hidden"));
$("btn-merge-submit").addEventListener("click", async () => {
  const p = $("merge-manifest-path").value.trim();
  if (!p) return toast("请先选择分轨目录或 chapters.json", "err");
  try {
    const res = await api("/api/chapters/merge", {
      method: "POST",
      body: JSON.stringify({
        chapters_json_path: p,
        suffix: $("merge-suffix").value.trim(),
        write_vtt: true,
      }),
    });
    $("merge-modal").classList.add("hidden");
    toast(`合并完成：${res.outputs[0]}`, "ok");
  } catch (err) {
    toast(err.message, "err");
  }
});

// =========================================================================
// Transcribe Tab
// =========================================================================
function toggleCustomModelField() {
  $("tr-custom-model-wrap").classList.toggle("hidden", $("tr-model-preset").value !== "custom");
}
$("tr-model-preset").addEventListener("change", () => {
  toggleCustomModelField();
  const p = $("tr-model-preset").value;
  if (p === "whisper_ja") $("tr-task").value = "transcribe";
  if (p === "chickenrice") $("tr-task").value = "translate";
});

$("btn-add-tr-file").addEventListener("click", () => openFsModal("tr-inputs", "append-file"));
$("btn-add-tr-dir").addEventListener("click", () => openFsModal("tr-inputs", "append-dir"));
$("btn-clear-tr-inputs").addEventListener("click", () => ($("tr-inputs").value = ""));

$("btn-start-transcribe").addEventListener("click", async () => {
  const inputs = $("tr-inputs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  if (!inputs.length) return toast("请至少添加一个文件或文件夹", "err");
  const fmts = [...document.querySelectorAll(".tr-fmt:checked")].map((x) => x.value);
  if (!fmts.length) return toast("请至少勾选一种输出格式", "err");
  try {
    const res = await api("/api/transcribe/start", {
      method: "POST",
      body: JSON.stringify({
        inputs,
        backend: $("tr-backend").value,
        model_preset: $("tr-model-preset").value,
        custom_model_path: $("tr-custom-model").value.trim(),
        task: $("tr-task").value,
        mode: $("tr-mode").value,
        sub_formats: fmts,
        output_dir: $("tr-outdir").value.trim(),
        overwrite: $("tr-overwrite").checked,
      }),
    });
    attachTask(res.task_id);
  } catch (err) {
    toast(err.message, "err");
  }
});

// =========================================================================
// Translate Tab
// =========================================================================
function refreshTranslateEngineUI() {
  const eng = $("tl-engine").value;
  const isSakura = eng === "sakura_local";
  document.querySelectorAll(".tl-api-only").forEach((el) => el.classList.toggle("hidden", isSakura));
  document.querySelectorAll(".tl-sakura-only").forEach((el) => el.classList.toggle("hidden", !isSakura));
}

$("tl-engine").addEventListener("change", () => {
  const eng = $("tl-engine").value;
  if (eng === "deepseek") {
    $("tl-base-url").value = "https://api.deepseek.com/v1";
    $("tl-model").value = "deepseek-flash";
    $("tl-batch").value = 15;
    $("tl-ctx").value = 6;
  } else if (eng === "sakura_local") {
    $("tl-batch").value = 10;
    $("tl-ctx").value = 6;
  }
  refreshTranslateEngineUI();
});

$("tl-style-preset").addEventListener("change", () => {
  const key = $("tl-style-preset").value;
  if (state.defaultPrompts[key]) {
    $("tl-custom-prompt").value = state.defaultPrompts[key];
  }
});

$("btn-add-tl-file").addEventListener("click", () => openFsModal("tl-inputs", "append-file"));
$("btn-add-tl-dir").addEventListener("click", () => openFsModal("tl-inputs", "append-dir"));
$("btn-clear-tl-inputs").addEventListener("click", () => ($("tl-inputs").value = ""));

async function runConnectionTest() {
  const eng = $("tl-engine").value;
  toast("正在测试接口连通性...", "info");
  try {
    const res = await api("/api/translate/test", {
      method: "POST",
      body: JSON.stringify({
        engine: eng,
        base_url: $("tl-base-url").value.trim(),
        model: $("tl-model").value.trim(),
        new_api_key: $("tl-api-key").value.trim() || null,
        enable_thinking: $("tl-thinking").checked,
        gguf_path: $("tl-gguf").value.trim(),
      }),
    });
    const tok = res.usage?.total_tokens ? ` (${res.usage.total_tokens} tokens)` : "";
    toast(`连通成功！试翻：「${res.reply}」${tok}`, "ok");
  } catch (err) {
    toast(err.message, "err");
  }
}

$("btn-test-translate").addEventListener("click", runConnectionTest);
$("btn-test-sakura").addEventListener("click", runConnectionTest);

$("btn-stop-llama").addEventListener("click", async () => {
  await api("/api/translate/stop-llama", { method: "POST" });
  toast("已关闭本地 llama-server 并释放显存", "ok");
});

$("btn-start-translate").addEventListener("click", async () => {
  const inputs = $("tl-inputs").value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
  if (!inputs.length) return toast("请至少添加一个字幕文件或文件夹", "err");
  const fmts = [...document.querySelectorAll(".tl-fmt:checked")].map((x) => x.value);
  if (!fmts.length) return toast("请至少勾选一种输出格式", "err");
  const eng = $("tl-engine").value;
  try {
    const res = await api("/api/translate/start", {
      method: "POST",
      body: JSON.stringify({
        inputs,
        engine: eng,
        base_url: $("tl-base-url").value.trim(),
        model: $("tl-model").value.trim(),
        new_api_key: $("tl-api-key").value.trim() || null,
        prompt_mode: eng === "sakura_local" ? "sakura_v2" : "general_json",
        custom_system_prompt: $("tl-custom-prompt").value.trim(),
        glossary: $("tl-glossary").value.trim(),
        enable_thinking: $("tl-thinking").checked,
        full_track_context: $("tl-full-ctx").checked,
        batch_size: Number($("tl-batch").value || 15),
        context_size: Number($("tl-ctx").value || 6),
        output_style: $("tl-output-style").value,
        suffix: $("tl-suffix").value.trim(),
        output_dir: $("tl-outdir").value.trim(),
        formats: fmts,
        cleanup_src_srt: $("tl-cleanup-srt").checked,
        resume: $("tl-resume").checked,
        gguf_path: $("tl-gguf").value.trim(),
      }),
    });
    attachTask(res.task_id);
  } catch (err) {
    toast(err.message, "err");
  }
});

// =========================================================================
// Live Task Console & SSE
// =========================================================================
function appendConsoleLog(entry) {
  const box = $("task-log-box");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 36;
  const div = document.createElement("div");
  div.className = `log-line ${entry.level || "log"}`;
  div.innerHTML = `<span class="log-ts">[${escapeHtml(entry.ts || "")}]</span>${escapeHtml(entry.message || "")}`;
  box.appendChild(div);
  if (atBottom) box.scrollTop = box.scrollHeight;
}

function renderUsageStats(stats) {
  const strip = $("token-strip");
  if (!stats || !stats.api_calls) {
    strip.classList.add("hidden");
    return;
  }
  const hitPct = stats.prompt_tokens > 0 ? ((stats.cache_hit_tokens * 100) / stats.prompt_tokens).toFixed(1) : "0.0";
  strip.classList.remove("hidden");
  strip.innerHTML = `
    <span>请求: <b>${stats.api_calls}</b> 次</span>
    <span>输入: <b>${stats.prompt_tokens.toLocaleString()}</b></span>
    <span>缓存命中: <b>${stats.cache_hit_tokens.toLocaleString()} (${hitPct}%)</b></span>
    <span>输出: <b>${stats.completion_tokens.toLocaleString()}</b> (思考 ${stats.reasoning_tokens.toLocaleString()})</span>
    <span>总计: <b>${stats.total_tokens.toLocaleString()}</b> tokens</span>
  `;
}

function renderTaskSnapshot(snap) {
  $("task-title").textContent = snap.title;
  $("task-dot").className = `pulse-dot ${snap.status}`;
  $("task-progress-fill").style.width = `${snap.percent || 0}%`;

  const metaParts = [];
  if (snap.total > 0) metaParts.push(`${snap.done}/${snap.total} (${snap.percent}%)`);
  if (snap.status === "running" && snap.eta_s > 0) metaParts.push(`预计剩 ${Math.round(snap.eta_s)}s`);
  metaParts.push(`耗时 ${snap.elapsed_s}s`);
  $("task-meta").textContent = metaParts.join(" · ");

  const running = snap.status === "running";
  $("btn-cancel-task").classList.toggle("hidden", !running);
  renderUsageStats(snap.usage_stats);

  if (snap.status === "completed") {
    state.lastOutputDir = snap.output_dir || state.lastOutputDir;
    state.lastOutputs = snap.outputs || [];
    $("btn-handoff-transcribe").classList.toggle("hidden", snap.kind !== "split");
    $("btn-handoff-translate").classList.toggle("hidden", snap.kind !== "transcribe");
  }
}

function attachTask(taskId) {
  if (state.activeEventSource) {
    state.activeEventSource.close();
    state.activeEventSource = null;
  }
  state.activeTaskId = taskId;
  $("task-log-box").innerHTML = "";
  $("btn-handoff-transcribe").classList.add("hidden");
  $("btn-handoff-translate").classList.add("hidden");

  const es = new EventSource(`/api/tasks/${taskId}/events`);
  state.activeEventSource = es;

  es.addEventListener("snapshot", (ev) => {
    const snap = JSON.parse(ev.data);
    renderTaskSnapshot(snap);
    (snap.logs || []).forEach(appendConsoleLog);
  });

  es.addEventListener("log", (ev) => {
    appendConsoleLog(JSON.parse(ev.data));
  });

  es.addEventListener("progress", (ev) => {
    const p = JSON.parse(ev.data);
    $("task-progress-fill").style.width = `${p.percent || 0}%`;
    const meta = [`${p.done}/${p.total} (${p.percent}%)`];
    if (p.eta_s > 0) meta.push(`预计剩 ${Math.round(p.eta_s)}s`);
    $("task-meta").textContent = meta.join(" · ");
    if (p.usage_stats) renderUsageStats(p.usage_stats);
  });

  es.addEventListener("done", (ev) => {
    const snap = JSON.parse(ev.data);
    renderTaskSnapshot(snap);
    es.close();
    state.activeEventSource = null;
    if (snap.status === "completed") toast(`完成：${snap.title}`, "ok");
    else if (snap.status === "failed") toast(`失败：${snap.error}`, "err");
  });
}

$("btn-cancel-task").addEventListener("click", async () => {
  if (!state.activeTaskId) return;
  await api(`/api/tasks/${state.activeTaskId}/cancel`, { method: "POST" });
  toast("已发送停止信号", "info");
});

$("btn-clear-console").addEventListener("click", () => {
  $("task-log-box").innerHTML = "";
});

$("btn-handoff-transcribe").addEventListener("click", () => {
  if (!state.lastOutputDir) return;
  $("tr-inputs").value = state.lastOutputDir;
  switchView("transcribe");
  toast("已将分轨目录载入转录页", "ok");
});

$("btn-handoff-translate").addEventListener("click", () => {
  if (state.lastOutputDir) $("tl-inputs").value = state.lastOutputDir;
  else if (state.lastOutputs.length) $("tl-inputs").value = state.lastOutputs.join("\n");
  switchView("translate");
  toast("已载入字幕翻译页", "ok");
});

// =========================================================================
// Local Filesystem Browser Modal
// =========================================================================
document.querySelectorAll("[data-browse]").forEach((btn) => {
  btn.addEventListener("click", () => openFsModal(btn.dataset.browse, btn.dataset.browseMode || "file"));
});

async function openFsModal(targetInputId, mode) {
  state.fsTargetInput = targetInputId;
  state.fsMode = mode;
  const isDirOnly = mode === "dir" || mode === "append-dir";
  $("fs-modal-title").textContent = isDirOnly ? "选择本地文件夹" : "选择本地文件";
  $("fs-select-current").classList.toggle("hidden", !isDirOnly);
  $("fs-modal").classList.remove("hidden");

  const existing = $(targetInputId).value.split(/\r?\n/)[0]?.trim() || "";
  await loadFsDir(existing);
}

async function loadFsDir(path) {
  try {
    let data;
    try {
      data = await api(`/api/fs/list?path=${encodeURIComponent(path || "")}`);
    } catch {
      data = await api("/api/fs/list?path=");
    }
    state.fsCurrent = data.current;
    state.fsParent = data.parent;
    state.fsHome = data.home;
    $("fs-current-path").value = data.current;

    const list = $("fs-list");
    list.innerHTML = "";
    data.entries.forEach((ent) => {
      const row = document.createElement("div");
      row.className = "fs-item";
      const icon = ent.is_dir ? "📁" : "📄";
      const sizeTxt = ent.is_dir ? "" : formatBytes(ent.size);
      row.innerHTML = `<span>${icon} ${escapeHtml(ent.name)}</span><span class="fs-size">${sizeTxt}</span>`;
      row.addEventListener("click", () => {
        if (ent.is_dir) {
          loadFsDir(ent.path);
        } else if (state.fsMode === "file" || state.fsMode === "append-file") {
          applyFsSelection(ent.path);
        }
      });
      list.appendChild(row);
    });
  } catch (err) {
    toast(err.message, "err");
  }
}

function applyFsSelection(selectedPath) {
  const target = $(state.fsTargetInput);
  if (state.fsMode.startsWith("append-")) {
    const lines = target.value.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    if (!lines.includes(selectedPath)) lines.push(selectedPath);
    target.value = lines.join("\n");
  } else {
    target.value = selectedPath;
    if (state.fsTargetInput === "split-source") {
      probeMedia();
    }
  }
  $("fs-modal").classList.add("hidden");
}

$("fs-up").addEventListener("click", () => loadFsDir(state.fsParent));
$("fs-home").addEventListener("click", () => loadFsDir(state.fsHome));
$("fs-close").addEventListener("click", () => $("fs-modal").classList.add("hidden"));
$("fs-select-current").addEventListener("click", () => {
  if (state.fsCurrent) applyFsSelection(state.fsCurrent);
});
$("fs-current-path").addEventListener("keydown", (e) => {
  if (e.key === "Enter") loadFsDir($("fs-current-path").value.trim());
});

function formatBytes(b) {
  if (!b) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  let v = b;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(i ? 1 : 0)} ${units[i]}`;
}

function escapeHtml(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

loadSettings();
