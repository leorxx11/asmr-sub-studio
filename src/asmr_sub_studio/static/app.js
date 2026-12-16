/**
 * ASMR Sub Studio — Vue 3 Root Application (Linear Minimalist Cool UI)
 */
import {
  computed,
  createApp,
  nextTick,
  onBeforeUnmount,
  onMounted,
  reactive,
  ref,
  watch,
} from "./vendor/vue.esm-browser.prod.js";
import { api } from "./js/api.js";
import {
  CommandPaletteModal,
  FileQueue,
  FsBrowserModal,
  LIcon,
  SubtitlePreviewModal,
} from "./js/components.js";
import {
  debounce,
  formatHms,
  hasIllegalFilenameChars,
  isSubFile,
  parseHmsToMs,
  splitPathParts,
  stripQuotes,
  timelineColor,
} from "./js/utils.js";

const app = createApp({
  components: {
    LIcon,
    FileQueue,
    FsBrowserModal,
    SubtitlePreviewModal,
    CommandPaletteModal,
  },
  setup() {
    // =========================================================================
    // Shell State: Navigation, Theme, Modals, Toasts
    // =========================================================================
    const activeView = ref("pipeline");
    const mobileNavOpen = ref(false);
    const theme = ref(localStorage.getItem("asmr-studio-theme") || "dark");
    const cmdOpen = ref(false);
    const dockExpanded = ref(false);
    const MIN_DOCK_HEIGHT = 220;
    const DEFAULT_DOCK_HEIGHT = 340;
    const DOCK_HEIGHT_KEY = "asmr-studio-dock-height-v2";

    function clampDockHeight(h) {
      const maxH = Math.max(MIN_DOCK_HEIGHT + 40, window.innerHeight - 56);
      return Math.round(Math.min(maxH, Math.max(MIN_DOCK_HEIGHT, h)));
    }

    function loadSavedDockHeight() {
      const raw = Number(localStorage.getItem(DOCK_HEIGHT_KEY));
      return Number.isFinite(raw) && raw >= MIN_DOCK_HEIGHT
        ? clampDockHeight(raw)
        : DEFAULT_DOCK_HEIGHT;
    }

    const dockHeight = ref(loadSavedDockHeight());
    const dockResizing = ref(false);
    const dockLogEl = ref(null);
    const dockLeftLogEl = ref(null);
    const dockRightLogEl = ref(null);
    const taskLogEl = ref(null);
    const taskLeftLogEl = ref(null);
    const taskRightLogEl = ref(null);

    // Stage-selectable & Split-Pane Log Controls (shared cleanly between Dock and Tasks View)
    const dockLogChannel = ref("all"); // all | split | transcribe | translate
    const dockSplitMode = ref(false);
    const dockSplitUserToggled = ref(false);
    const dockLeftChannel = ref("transcribe");
    const dockRightChannel = ref("translate");

    const taskLogChannel = ref("all");
    const taskSplitMode = ref(false);
    const taskLeftChannel = ref("transcribe");
    const taskRightChannel = ref("translate");

    const toasts = ref([]);
    const saveState = ref("idle"); // idle | saving | saved
    let hydrated = false;

    const isDockMaximized = computed(
      () => dockExpanded.value && dockHeight.value >= Math.round(window.innerHeight * 0.62)
    );

    function startDockResize(e) {
      if (e.button !== undefined && e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      const startY = e.clientY;
      const wasCollapsed = !dockExpanded.value;
      const startH = dockExpanded.value ? dockHeight.value : 42;
      dockResizing.value = true;
      document.body.style.cursor = "ns-resize";
      document.body.style.userSelect = "none";

      const onMove = (ev) => {
        const rawH = startH + (startY - ev.clientY);
        if (wasCollapsed && !dockExpanded.value) {
          if (rawH > 72) {
            dockExpanded.value = true;
            dockHeight.value = clampDockHeight(rawH);
          }
          return;
        }
        if (dockExpanded.value) {
          dockHeight.value = clampDockHeight(rawH);
        }
      };

      const onUp = () => {
        window.removeEventListener("pointermove", onMove);
        window.removeEventListener("pointerup", onUp);
        window.removeEventListener("pointercancel", onUp);
        dockResizing.value = false;
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
        if (dockExpanded.value) {
          localStorage.setItem(DOCK_HEIGHT_KEY, String(dockHeight.value));
        }
      };

      window.addEventListener("pointermove", onMove);
      window.addEventListener("pointerup", onUp);
      window.addEventListener("pointercancel", onUp);
    }

    function resetDockHeight() {
      dockExpanded.value = true;
      dockHeight.value = clampDockHeight(DEFAULT_DOCK_HEIGHT);
      localStorage.setItem(DOCK_HEIGHT_KEY, String(dockHeight.value));
    }

    function toggleDockMaximize() {
      if (!dockExpanded.value) {
        dockExpanded.value = true;
        dockHeight.value = clampDockHeight(Math.round(window.innerHeight * 0.72));
      } else if (isDockMaximized.value) {
        dockHeight.value = clampDockHeight(DEFAULT_DOCK_HEIGHT);
      } else {
        dockHeight.value = clampDockHeight(Math.round(window.innerHeight * 0.72));
      }
      localStorage.setItem(DOCK_HEIGHT_KEY, String(dockHeight.value));
    }

    function onWindowResize() {
      dockHeight.value = clampDockHeight(dockHeight.value);
    }

    function applyTheme(t) {
      theme.value = t;
      document.documentElement.dataset.theme = t;
      localStorage.setItem("asmr-studio-theme", t);
    }

    function toggleTheme() {
      applyTheme(theme.value === "dark" ? "light" : "dark");
    }

    function toast(message, type = "info", duration = 3400) {
      const id = Date.now() + Math.random();
      toasts.value.push({ id, message, type });
      setTimeout(() => {
        toasts.value = toasts.value.filter((t) => t.id !== id);
      }, duration);
    }

    function switchView(view) {
      activeView.value = view;
      mobileNavOpen.value = false;
    }

    // =========================================================================
    // Settings & Environment State
    // =========================================================================
    const settings = ref({});
    const env = ref({});
    const defaultPrompts = ref({});

    const pathForm = reactive({
      infer_exe: "",
      whisper_ja_model_dir: "",
      ffmpeg_path: "",
      ffprobe_path: "",
      llama_server_path: "",
      sakura_gguf_path: "",
      default_library_dir: "",
      new_api_key: "",
    });

    const trForm = reactive({
      backend: "chickenrice_cli",
      model_preset: "whisper_ja",
      custom_model: "",
      mode: "gpu_standard",
      task: "transcribe",
      formats: ["srt"],
      overwrite: false,
    });

    const tlForm = reactive({
      engine: "deepseek",
      base_url: "https://api.deepseek.com/v1",
      model: "deepseek-flash",
      gguf_path: "",
      output_style: "zh_only",
      suffix: "",
      batch_size: 15,
      context_size: 6,
      formats: ["vtt"],
      full_track_context: true,
      enable_thinking: false,
      cleanup_src_srt: true,
      resume: true,
      style_preset: "asmr_acg",
      custom_prompt: "",
      glossary: "",
    });

    const isMac = computed(() =>
      Boolean(env.value.is_macos ?? (env.value.os || "").toLowerCase() === "darwin")
    );
    const isWin = computed(() =>
      Boolean(env.value.is_windows ?? (env.value.os || "").toLowerCase() === "windows")
    );

    const coreReadiness = computed(() => {
      const e = env.value;
      const ffmpegOk = Boolean(e.ffmpeg?.ok && e.ffprobe?.ok);
      const transcribeOk = Boolean(
        (isWin.value && e.chickenrice_infer?.ok) ||
          e.faster_whisper_py?.ok ||
          (isMac.value && e.mlx_whisper?.ok)
      );
      const translateOk = Boolean(
        e.api_key_configured || (e.llama_server?.ok && e.sakura_gguf?.ok)
      );
      const count = [ffmpegOk, transcribeOk, translateOk].filter(Boolean).length;
      return {
        ffmpegOk,
        transcribeOk,
        translateOk,
        count,
        total: 3,
        allReady: count === 3,
      };
    });

    function hydrateFromSettings(s) {
      hydrated = false;
      settings.value = s || {};
      pathForm.infer_exe = s.infer_exe || "";
      pathForm.whisper_ja_model_dir = s.whisper_ja_model_dir || "";
      pathForm.ffmpeg_path = s.ffmpeg_path || "";
      pathForm.ffprobe_path = s.ffprobe_path || "";
      pathForm.llama_server_path = s.llama_server_path || "";
      pathForm.sakura_gguf_path = s.sakura_gguf_path || "";
      pathForm.default_library_dir = s.default_library_dir || "";

      const fallbackBackend = isWin.value
        ? "chickenrice_cli"
        : isMac.value && env.value.mlx_whisper?.ok
        ? "mlx_whisper"
        : "faster_whisper";
      let resolvedBackend = s.transcribe_backend || fallbackBackend;
      if (!isWin.value && resolvedBackend === "chickenrice_cli") {
        resolvedBackend = fallbackBackend;
      }
      trForm.backend = resolvedBackend;
      trForm.model_preset = s.transcribe_model_preset || "whisper_ja";
      trForm.custom_model = s.transcribe_custom_model || "";
      trForm.mode = s.transcribe_mode || "gpu_standard";
      trForm.task = s.transcribe_task || "transcribe";
      trForm.formats = Array.isArray(s.transcribe_formats) && s.transcribe_formats.length
        ? [...s.transcribe_formats]
        : ["srt"];
      trForm.overwrite = Boolean(s.transcribe_overwrite);

      tlForm.engine = s.translate_engine || "deepseek";
      tlForm.base_url = s.translate_base_url || "https://api.deepseek.com/v1";
      tlForm.model = s.translate_model || "deepseek-flash";
      tlForm.gguf_path = s.sakura_gguf_path || "";
      tlForm.output_style = s.translate_output_style || "zh_only";
      tlForm.suffix = s.translate_suffix || "";
      tlForm.batch_size = s.translate_batch_size ?? 15;
      tlForm.context_size = s.translate_context_size ?? 6;
      tlForm.formats = Array.isArray(s.translate_formats) && s.translate_formats.length
        ? [...s.translate_formats]
        : ["vtt"];
      tlForm.full_track_context = s.translate_full_track_context !== false;
      tlForm.enable_thinking = Boolean(s.translate_enable_thinking);
      tlForm.cleanup_src_srt = s.translate_cleanup_src_srt !== false;
      tlForm.resume = s.translate_resume !== false;
      tlForm.style_preset = s.translate_style_preset || "asmr_acg";
      tlForm.custom_prompt =
        s.translate_custom_prompt ||
        defaultPrompts.value[tlForm.style_preset] ||
        "";
      tlForm.glossary = s.translate_glossary || "";

      nextTick(() => {
        hydrated = true;
      });
    }

    async function loadSettings() {
      try {
        const data = await api.getSettings();
        defaultPrompts.value = data.default_prompts || {};
        env.value = data.env || {};
        hydrateFromSettings(data.settings || {});
      } catch (err) {
        toast(`加载设置失败: ${err.message}`, "err");
      }
    }

    function buildSettingsPayload(extra = {}) {
      const payload = {
        settings: {
          infer_exe: pathForm.infer_exe.trim(),
          whisper_ja_model_dir: pathForm.whisper_ja_model_dir.trim(),
          ffmpeg_path: pathForm.ffmpeg_path.trim(),
          ffprobe_path: pathForm.ffprobe_path.trim(),
          llama_server_path: pathForm.llama_server_path.trim(),
          sakura_gguf_path: pathForm.sakura_gguf_path.trim() || tlForm.gguf_path.trim(),
          default_library_dir: pathForm.default_library_dir.trim(),
          transcribe_backend: trForm.backend,
          transcribe_model_preset: trForm.model_preset,
          transcribe_custom_model: trForm.custom_model.trim(),
          transcribe_mode: trForm.mode,
          transcribe_task: trForm.task,
          transcribe_formats: [...trForm.formats],
          transcribe_overwrite: trForm.overwrite,
          translate_engine: tlForm.engine,
          translate_base_url: tlForm.base_url.trim(),
          translate_model: tlForm.model.trim(),
          translate_style_preset: tlForm.style_preset,
          translate_custom_prompt: tlForm.custom_prompt.trim(),
          translate_glossary: tlForm.glossary.trim(),
          translate_enable_thinking: tlForm.enable_thinking,
          translate_full_track_context: tlForm.full_track_context,
          translate_batch_size: Number(tlForm.batch_size || 15),
          translate_context_size: Number(tlForm.context_size || 6),
          translate_output_style: tlForm.output_style,
          translate_suffix: tlForm.suffix.trim(),
          translate_formats: [...tlForm.formats],
          translate_cleanup_src_srt: tlForm.cleanup_src_srt,
          translate_resume: tlForm.resume,
        },
        ...extra,
      };
      const newKey = extra.new_api_key !== undefined
        ? extra.new_api_key
        : (pathForm.new_api_key.trim() || null);
      if (newKey) payload.new_api_key = newKey;
      return payload;
    }

    async function persistSettings({ silent = false, extra = {} } = {}) {
      saveState.value = "saving";
      try {
        const data = await api.saveSettings(buildSettingsPayload(extra));
        settings.value = data.settings;
        env.value = data.env;
        pathForm.new_api_key = "";
        tlApiKeyInput.value = "";
        if (extra.clear_api_key || extra.new_api_key) {
          pathForm.sakura_gguf_path = data.settings.sakura_gguf_path || "";
        }
        saveState.value = "saved";
        if (!silent) toast("设置已保存到本地 data/settings.json", "ok");
        setTimeout(() => {
          if (saveState.value === "saved") saveState.value = "idle";
        }, 2000);
      } catch (err) {
        saveState.value = "idle";
        toast(err.message, "err");
      }
    }

    const debouncedAutoSave = debounce(() => {
      if (hydrated) persistSettings({ silent: true });
    }, 650);

    watch([trForm, tlForm], () => {
      if (hydrated) debouncedAutoSave();
    }, { deep: true });

    async function clearApiKey() {
      await persistSettings({
        silent: true,
        extra: { clear_api_key: true, new_api_key: null },
      });
      toast("已清除本地保存的 API 密钥", "ok");
    }

    // =========================================================================
    // View 1: Pipeline & Chapter Split (Single & Batch Queue)
    // =========================================================================
    const pipelineMode = ref("single"); // single | batch
    const splitSource = ref("");
    const splitOutDir = ref("");
    const suggestedOutDir = ref("");
    const probing = ref(false);
    const mediaDurationMs = ref(null);
    const mediaDurationStr = ref("");
    const mediaTags = ref({});
    const chapterInputMode = ref("table"); // table | paste
    const chapterText = ref("");
    const chapters = ref([]);
    const hoveredChapterIdx = ref(null);

    // Batch Queue State
    const batchItems = ref([]);
    const batchProbing = ref(false);
    const batchSubmitting = ref(false);
    const batchShowPaste = ref(false);
    const batchPasteText = ref("");

    const readyBatchItems = computed(() =>
      batchItems.value.filter((it) => it.enabled && it.chapters.length > 0)
    );
    const missingChapterBatchCount = computed(
      () => batchItems.value.filter((it) => it.enabled && !it.chapters.length).length
    );
    const batchTotalTracks = computed(() =>
      readyBatchItems.value.reduce((acc, it) => acc + it.chapters.length, 0)
    );

    async function addBatchPaths(rawPaths) {
      const cleaned = (rawPaths || []).map(stripQuotes).filter(Boolean);
      if (!cleaned.length) return;
      batchProbing.value = true;
      try {
        const res = await api.probeBatch(cleaned);
        const existing = new Set(batchItems.value.map((x) => x.path));
        let added = 0;
        let readyCount = 0;
        (res.items || []).forEach((it) => {
          if (existing.has(it.path)) return;
          existing.add(it.path);
          const chs = normalizeChapters(it.chapters || []);
          if (chs.length) readyCount++;
          batchItems.value.push({
            path: it.path,
            name: it.name,
            duration_ms: it.duration_ms,
            duration_str: it.duration_str || "",
            chapters: chs,
            tags: it.tags || {},
            output_dir: "",
            suggested_output_dir: it.suggested_output_dir || "",
            error: it.error || "",
            enabled: true,
            expanded: false,
            pasteText: chs.map((c) => `${c.start_str} ${c.title}`).join("\n"),
          });
          added++;
        });
        if (added > 0) {
          toast(`已加入 ${added} 部作品（${readyCount} 部自动识别到内置章节）`, "ok");
        } else {
          toast("所选文件已在批量列表中", "info");
        }
      } catch (err) {
        toast(err.message, "err");
      } finally {
        batchProbing.value = false;
      }
    }

    function applyBatchPaste() {
      const lines = batchPasteText.value
        .split(/\r?\n/)
        .map(stripQuotes)
        .filter(Boolean);
      batchShowPaste.value = false;
      batchPasteText.value = "";
      if (lines.length) addBatchPaths(lines);
    }

    function useSingleTrackChapter(item) {
      const { name } = splitPathParts(item.path);
      const dot = name.lastIndexOf(".");
      const stem = dot > 0 ? name.slice(0, dot) : name;
      item.chapters = normalizeChapters([
        {
          index: 1,
          start_ms: 0,
          end_ms: item.duration_ms || null,
          title: stem || "Track 01",
        },
      ]);
      item.pasteText = `00:00:00 ${stem || "Track 01"}`;
      item.enabled = true;
    }

    function useSingleTrackForAllMissing() {
      let n = 0;
      batchItems.value.forEach((it) => {
        if (!it.chapters.length) {
          useSingleTrackChapter(it);
          n++;
        }
      });
      if (n > 0) toast(`已将 ${n} 部无内置章节的作品设为整轨直跑`, "ok");
    }

    async function parseBatchItemChapters(item) {
      const txt = (item.pasteText || "").trim();
      if (!txt) return toast("请先粘贴该作品的章节时间表", "err");
      try {
        const res = await api.parseChapters(txt, item.duration_ms);
        item.chapters = normalizeChapters(res.chapters || []);
        toast(`${item.name} 已解析 ${item.chapters.length} 个章节`, "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    }

    function removeBatchItem(idx) {
      batchItems.value.splice(idx, 1);
    }

    function clearBatchItems() {
      batchItems.value = [];
    }

    async function runBatch(mode = "pipeline") {
      const targets = readyBatchItems.value;
      if (!targets.length) {
        return toast("没有可提交的就绪作品（请先添加文件并确保包含章节或设为单轨）", "err");
      }
      if (mode === "pipeline" && !tlForm.formats.length) {
        return toast("请至少在翻译设置中勾选一种输出格式", "err");
      }
      batchSubmitting.value = true;
      try {
        const res = await api.startBatchPipeline({
          mode,
          items: targets.map((it) => ({
            source_path: it.path,
            output_dir: stripQuotes(it.output_dir),
            chapters: it.chapters.map((c, idx) => ({
              index: idx + 1,
              start_ms: c.start_ms,
              end_ms: c.end_ms,
              title: c.title.trim() || `Track ${idx + 1}`,
            })),
            media_tags: it.tags || {},
          })),
          transcribe_backend: trForm.backend,
          transcribe_model_preset: trForm.model_preset,
          transcribe_custom_model: trForm.custom_model.trim(),
          transcribe_mode: trForm.mode,
          translate_engine: tlForm.engine,
          translate_base_url: tlForm.base_url.trim(),
          translate_model: tlForm.model.trim(),
          new_api_key: tlApiKeyInput.value.trim() || null,
          custom_system_prompt: tlForm.custom_prompt.trim(),
          glossary: tlForm.glossary.trim(),
          enable_thinking: tlForm.enable_thinking,
          full_track_context: tlForm.full_track_context,
          batch_size: Number(tlForm.batch_size || 15),
          context_size: Number(tlForm.context_size || 6),
          output_style: tlForm.output_style,
          formats: [...tlForm.formats],
        });
        toast(
          mode === "split"
            ? `已提交 ${res.count} 部作品批量分轨`
            : tlForm.engine === "sakura_local"
            ? `已提交 ${res.count} 部作品（分阶段批跑：分轨 → 集中转录 → Sakura 翻译）`
            : `已提交 ${res.count} 部作品（全部分轨 → 转录与云端 API 异步并行翻译）`,
          "ok"
        );
        // Remove submitted items from the draft batch list
        const submittedSet = new Set(targets.map((t) => t.path));
        batchItems.value = batchItems.value.filter((it) => !submittedSet.has(it.path));
        dockExpanded.value = true;
        await syncQueueAndAttach(res.task_ids?.[0]);
      } catch (err) {
        toast(err.message, "err");
      } finally {
        batchSubmitting.value = false;
      }
    }

    const enabledChapters = computed(() =>
      chapters.value.filter((c) => c.enabled !== false)
    );

    const allChaptersSelected = computed(
      () => chapters.value.length > 0 && enabledChapters.value.length === chapters.value.length
    );

    const timelineSegments = computed(() => {
      if (!chapters.value.length) return [];
      const fallbackTotal = chapters.value.length * 60000;
      const inferredTotal =
        mediaDurationMs.value ||
        chapters.value[chapters.value.length - 1]?.end_ms ||
        (chapters.value[chapters.value.length - 1]?.start_ms || 0) + 60000 ||
        fallbackTotal;

      return chapters.value.map((ch, idx) => {
        const nextStart =
          ch.end_ms ??
          chapters.value[idx + 1]?.start_ms ??
          inferredTotal;
        const dur = Math.max(1000, nextStart - (ch.start_ms || 0));
        return {
          idx,
          chapter: ch,
          dur,
          color: timelineColor(idx),
        };
      });
    });

    const timelineTotalDur = computed(() =>
      timelineSegments.value.reduce((acc, seg) => acc + seg.dur, 0) || 1
    );

    function toggleAllChapters(checked) {
      chapters.value.forEach((c) => {
        c.enabled = checked;
      });
    }

    function normalizeChapters(list) {
      return (list || []).map((c, idx) => ({
        index: idx + 1,
        start_ms: c.start_ms ?? 0,
        end_ms: c.end_ms ?? null,
        start_str: c.start_str || formatHms(c.start_ms ?? 0),
        end_str: c.end_str || formatHms(c.end_ms),
        duration_str:
          c.duration_str ||
          (c.end_ms != null ? formatHms(Math.max(0, c.end_ms - (c.start_ms ?? 0))) : "—"),
        title: c.title || `Track ${idx + 1}`,
        enabled: c.enabled !== false,
      }));
    }

    function onChapterStartEdit(ch, idx) {
      const ms = parseHmsToMs(ch.start_str);
      if (ms === null) {
        ch.start_str = formatHms(ch.start_ms);
        return;
      }
      ch.start_ms = ms;
      ch.start_str = formatHms(ms);
      // Sync previous chapter's end_ms to this start_ms
      if (idx > 0) {
        const prev = chapters.value[idx - 1];
        prev.end_ms = ms;
        prev.end_str = formatHms(ms);
        prev.duration_str = formatHms(Math.max(0, ms - prev.start_ms));
      }
      ch.duration_str =
        ch.end_ms != null ? formatHms(Math.max(0, ch.end_ms - ch.start_ms)) : "—";
    }

    function addEmptyChapter() {
      const last = chapters.value[chapters.value.length - 1];
      const startMs = last ? (last.end_ms ?? last.start_ms + 60000) : 0;
      chapters.value.push({
        index: chapters.value.length + 1,
        start_ms: startMs,
        end_ms: mediaDurationMs.value && mediaDurationMs.value > startMs ? mediaDurationMs.value : null,
        start_str: formatHms(startMs),
        end_str: formatHms(mediaDurationMs.value && mediaDurationMs.value > startMs ? mediaDurationMs.value : null),
        duration_str:
          mediaDurationMs.value && mediaDurationMs.value > startMs
            ? formatHms(mediaDurationMs.value - startMs)
            : "—",
        title: `Track ${chapters.value.length + 1}`,
        enabled: true,
      });
    }

    function removeChapter(idx) {
      chapters.value.splice(idx, 1);
      chapters.value.forEach((c, i) => {
        c.index = i + 1;
      });
    }

    async function probeMedia() {
      const p = stripQuotes(splitSource.value);
      if (!p) return toast("请先选择或输入源音视频路径", "err");
      splitSource.value = p;
      probing.value = true;
      try {
        const data = await api.probeMedia(p);
        mediaDurationMs.value = data.duration_ms;
        mediaDurationStr.value = data.duration_str || "";
        mediaTags.value = data.tags || {};
        suggestedOutDir.value = data.suggested_output_dir || "";
        if (data.chapters?.length) {
          chapters.value = normalizeChapters(data.chapters);
          chapterText.value = data.chapters
            .map((c) => `${c.start_str} ${c.title}`)
            .join("\n");
          chapterInputMode.value = "table";
          toast(`已自动读取 ${data.chapters.length} 个内置章节`, "ok");
        } else {
          chapterInputMode.value = "paste";
          toast("该文件不含内置章节，可直接粘贴网页时间表自动解析", "info");
        }
      } catch (err) {
        toast(err.message, "err");
      } finally {
        probing.value = false;
      }
    }

    async function parseChaptersTextNow(silent = false) {
      const txt = chapterText.value.trim();
      if (!txt) {
        if (!silent) toast("请先粘贴章节时间表", "err");
        return;
      }
      try {
        const data = await api.parseChapters(txt, mediaDurationMs.value);
        chapters.value = normalizeChapters(data.chapters);
        if (!silent) {
          toast(`已解析 ${data.chapters.length} 个章节`, "ok");
          if (data.chapters.length) chapterInputMode.value = "table";
        }
      } catch (err) {
        if (!silent) toast(err.message, "err");
      }
    }

    const debouncedParseChapters = debounce(() => {
      if (chapterText.value.trim()) parseChaptersTextNow(true);
    }, 450);

    function onChapterTextInput() {
      debouncedParseChapters();
    }

    function clearChapters() {
      chapterText.value = "";
      chapters.value = [];
    }

    function buildActiveChaptersPayload() {
      return enabledChapters.value.map((c, idx) => ({
        index: idx + 1,
        start_ms: c.start_ms,
        end_ms: c.end_ms,
        title: c.title.trim() || `Track ${idx + 1}`,
      }));
    }

    async function runSplitMedia() {
      const src = stripQuotes(splitSource.value);
      if (!src) return toast("请先选择源音视频文件", "err");
      const chPayload = buildActiveChaptersPayload();
      if (!chPayload.length) return toast("请至少保留一个有效章节", "err");
      try {
        const res = await api.splitMedia({
          source_path: src,
          output_dir: stripQuotes(splitOutDir.value),
          chapters: chPayload,
          media_tags: mediaTags.value,
        });
        await onTaskSubmitted(res.task_id);
      } catch (err) {
        toast(err.message, "err");
      }
    }

    async function runPipeline() {
      const src = stripQuotes(splitSource.value);
      if (!src) return toast("请先选择源音视频文件", "err");
      const chPayload = buildActiveChaptersPayload();
      if (!chPayload.length) return toast("请至少保留一个有效章节", "err");
      if (!tlForm.formats.length) return toast("请至少在翻译设置中勾选一种输出格式", "err");
      try {
        const res = await api.startPipeline({
          source_path: src,
          output_dir: stripQuotes(splitOutDir.value),
          chapters: chPayload,
          media_tags: mediaTags.value,
          transcribe_backend: trForm.backend,
          transcribe_model_preset: trForm.model_preset,
          transcribe_custom_model: trForm.custom_model.trim(),
          transcribe_mode: trForm.mode,
          translate_engine: tlForm.engine,
          translate_base_url: tlForm.base_url.trim(),
          translate_model: tlForm.model.trim(),
          new_api_key: tlApiKeyInput.value.trim() || null,
          custom_system_prompt: tlForm.custom_prompt.trim(),
          glossary: tlForm.glossary.trim(),
          enable_thinking: tlForm.enable_thinking,
          full_track_context: tlForm.full_track_context,
          batch_size: Number(tlForm.batch_size || 15),
          context_size: Number(tlForm.context_size || 6),
          output_style: tlForm.output_style,
          formats: [...tlForm.formats],
        });
        await onTaskSubmitted(res.task_id);
      } catch (err) {
        toast(err.message, "err");
      }
    }

    // Pipeline transparent summary labels
    const transcribeSummary = computed(() => {
      const backendMap = {
        chickenrice_cli: "ChickenRice",
        faster_whisper: "faster-whisper",
        mlx_whisper: "mlx-whisper",
      };
      const presetMap =
        trForm.backend === "mlx_whisper"
          ? {
              whisper_ja: "whisper-v3-turbo",
              mlx_large_v3: "whisper-large-v3",
              mlx_kotoba: "kotoba-v2.1",
              custom: "自定义 MLX 模型",
            }
          : {
              whisper_ja: "whisper-ja",
              chickenrice: "海南鸡 v2",
              custom: "自定义模型",
            };
      const modeMap = {
        gpu_standard: "GPU 标准",
        gpu_batch: "GPU 批处理",
        gpu_low_vram: "GPU 低显存",
        cpu: "CPU",
      };
      const modeLabel =
        trForm.backend === "mlx_whisper"
          ? "Metal GPU"
          : isMac.value && trForm.backend === "faster_whisper"
          ? "CPU (Accelerate)"
          : modeMap[trForm.mode] || trForm.mode;
      return {
        title: `${backendMap[trForm.backend] || trForm.backend} · ${presetMap[trForm.model_preset] || trForm.model_preset}`,
        meta: `${modeLabel} · ${trForm.task === "transcribe" ? "日文转写" : "端到端直译"}`,
        ok:
          trForm.backend === "chickenrice_cli"
            ? Boolean(env.value.chickenrice_infer?.ok)
            : trForm.backend === "faster_whisper"
            ? Boolean(env.value.faster_whisper_py?.ok)
            : Boolean(env.value.mlx_whisper?.ok),
      };
    });

    const translateSummary = computed(() => {
      const styleMap = {
        zh_only: "仅中文",
        bilingual_zh_top: "双语(中上)",
        bilingual_ja_top: "双语(日上)",
      };
      const fmts = tlForm.formats.map((f) => `.${f}`).join(" ");
      if (tlForm.engine === "sakura_local") {
        return {
          title: "本地 Sakura-14B",
          meta: `${styleMap[tlForm.output_style]} · ${fmts || ".vtt"}`,
          ok: Boolean(env.value.llama_server?.ok && env.value.sakura_gguf?.ok),
        };
      }
      return {
        title: `${tlForm.engine === "deepseek" ? "DeepSeek" : "自定义 API"} · ${tlForm.model || "未填模型"}`,
        meta: `${styleMap[tlForm.output_style]} · ${fmts || ".vtt"}${tlForm.full_track_context ? " · 缓存" : ""}`,
        ok: tlForm.engine === "deepseek" ? Boolean(env.value.api_key_configured || tlApiKeyInput.value.trim()) : Boolean(tlForm.base_url.trim()),
      };
    });

    // =========================================================================
    // View 2: Transcribe
    // =========================================================================
    const trInputs = ref([]);
    const trOutDir = ref("");

    function selectTranscribeBackend(backend) {
      trForm.backend = backend;
      if (backend === "mlx_whisper") {
        if (!["whisper_ja", "mlx_large_v3", "mlx_kotoba", "custom"].includes(trForm.model_preset)) {
          trForm.model_preset = "whisper_ja";
        }
        trForm.task = "transcribe";
      } else if (backend === "faster_whisper") {
        if (!["whisper_ja", "custom"].includes(trForm.model_preset)) {
          trForm.model_preset = "whisper_ja";
        }
        trForm.task = "transcribe";
      } else {
        if (!["whisper_ja", "chickenrice", "custom"].includes(trForm.model_preset)) {
          trForm.model_preset = "whisper_ja";
        }
      }
    }

    function onModelPresetChange() {
      if (trForm.model_preset === "whisper_ja") trForm.task = "transcribe";
      if (trForm.model_preset === "chickenrice") trForm.task = "translate";
    }

    function toggleFormat(arr, fmt) {
      const idx = arr.indexOf(fmt);
      if (idx >= 0) {
        if (arr.length > 1) arr.splice(idx, 1);
      } else {
        arr.push(fmt);
      }
    }

    async function startTranscribe() {
      if (!trInputs.value.length) return toast("请至少添加一个音视频文件或文件夹", "err");
      if (!trForm.formats.length) return toast("请至少选择一种输出格式", "err");
      try {
        const res = await api.startTranscribe({
          inputs: [...trInputs.value],
          backend: trForm.backend,
          model_preset: trForm.model_preset,
          custom_model_path: trForm.custom_model.trim(),
          task: trForm.task,
          mode: trForm.mode,
          sub_formats: [...trForm.formats],
          output_dir: stripQuotes(trOutDir.value),
          overwrite: trForm.overwrite,
        });
        await onTaskSubmitted(res.task_id);
      } catch (err) {
        toast(err.message, "err");
      }
    }

    // =========================================================================
    // View 3: Translate
    // =========================================================================
    const tlInputs = ref([]);
    const tlOutDir = ref("");
    const tlApiKeyInput = ref("");
    const tlAdvancedOpen = ref(false);
    const testingConn = ref(false);
    const testResult = ref(null);

    function selectTranslateEngine(eng) {
      tlForm.engine = eng;
      testResult.value = null;
      if (eng === "deepseek") {
        tlForm.base_url = "https://api.deepseek.com/v1";
        tlForm.model = "deepseek-flash";
        tlForm.batch_size = 15;
        tlForm.context_size = 6;
      } else if (eng === "sakura_local") {
        tlForm.batch_size = 10;
        tlForm.context_size = 6;
      }
    }

    function onStylePresetChange() {
      if (defaultPrompts.value[tlForm.style_preset]) {
        tlForm.custom_prompt = defaultPrompts.value[tlForm.style_preset];
      }
    }

    const tlAdvancedSummary = computed(() => {
      const presetName =
        tlForm.style_preset === "asmr_acg"
          ? "ASMR汉化风"
          : tlForm.style_preset === "standard"
          ? "标准口语"
          : "自定义提示词";
      const parts = [`${tlForm.batch_size}句/批`, `上文${tlForm.context_size}句`, presetName];
      if (tlForm.engine !== "sakura_local") {
        parts.push(tlForm.enable_thinking ? "思考开" : "思考关");
      }
      if (tlForm.suffix) parts.push(`后缀 ${tlForm.suffix}`);
      return parts.join(" · ");
    });

    async function saveInlineKey() {
      const k = tlApiKeyInput.value.trim();
      if (!k) return toast("请先输入 API Key", "err");
      await persistSettings({ silent: true, extra: { new_api_key: k } });
      toast("API Key 已脱敏保存到本地", "ok");
    }

    async function runConnectionTest() {
      testingConn.value = true;
      testResult.value = null;
      try {
        const res = await api.testTranslate({
          engine: tlForm.engine,
          base_url: tlForm.base_url.trim(),
          model: tlForm.model.trim(),
          new_api_key: tlApiKeyInput.value.trim() || null,
          enable_thinking: tlForm.enable_thinking,
          gguf_path: tlForm.gguf_path.trim(),
        });
        testResult.value = {
          ok: true,
          reply: res.reply,
          tokens: res.usage?.total_tokens || 0,
        };
        toast(`连通成功：「${res.reply}」`, "ok");
      } catch (err) {
        testResult.value = { ok: false, error: err.message };
        toast(err.message, "err");
      } finally {
        testingConn.value = false;
      }
    }

    async function stopLlama() {
      try {
        await api.stopLlama();
        toast("已关闭本地 llama-server 并释放显存", "ok");
      } catch (err) {
        toast(err.message, "err");
      }
    }

    async function startTranslate() {
      if (!tlInputs.value.length) return toast("请至少添加一个字幕文件或分轨文件夹", "err");
      if (!tlForm.formats.length) return toast("请至少勾选一种输出格式", "err");
      try {
        const res = await api.startTranslate({
          inputs: [...tlInputs.value],
          engine: tlForm.engine,
          base_url: tlForm.base_url.trim(),
          model: tlForm.model.trim(),
          new_api_key: tlApiKeyInput.value.trim() || null,
          prompt_mode: tlForm.engine === "sakura_local" ? "sakura_v2" : "general_json",
          custom_system_prompt: tlForm.custom_prompt.trim(),
          glossary: tlForm.glossary.trim(),
          enable_thinking: tlForm.enable_thinking,
          full_track_context: tlForm.full_track_context,
          batch_size: Number(tlForm.batch_size || 15),
          context_size: Number(tlForm.context_size || 6),
          output_style: tlForm.output_style,
          suffix: tlForm.suffix.trim(),
          output_dir: stripQuotes(tlOutDir.value),
          formats: [...tlForm.formats],
          cleanup_src_srt: tlForm.cleanup_src_srt,
          resume: tlForm.resume,
          gguf_path: tlForm.gguf_path.trim(),
        });
        await onTaskSubmitted(res.task_id);
      } catch (err) {
        toast(err.message, "err");
      }
    }

    // =========================================================================
    // View 4: Subtitle Tools (Merge & Split Subtitle)
    // =========================================================================
    const mergeManifestPath = ref("");
    const mergeSuffix = ref("");
    const mergeFormats = ref(["vtt"]);
    const mergeOutputs = ref([]);
    const merging = ref(false);

    const subSplitSource = ref("");
    const subSplitOutDir = ref("");
    const subSplitResetTs = ref(true);
    const subSplitOutputs = ref([]);
    const subSplitDir = ref("");
    const splittingSub = ref(false);

    async function runMergeSubtitles() {
      const p = stripQuotes(mergeManifestPath.value);
      if (!p) return toast("请选择含 chapters.json 的分轨文件夹", "err");
      if (!mergeFormats.value.length) return toast("请至少勾选一种输出格式", "err");
      merging.value = true;
      try {
        const res = await api.mergeSubtitles({
          chapters_json_path: p,
          suffix: mergeSuffix.value.trim(),
          write_vtt: mergeFormats.value.includes("vtt"),
          write_srt: mergeFormats.value.includes("srt"),
          write_lrc: mergeFormats.value.includes("lrc"),
          write_txt: mergeFormats.value.includes("txt"),
        });
        mergeOutputs.value = res.outputs || [];
        toast(`合并完成，共生成 ${mergeOutputs.value.length} 个整轨字幕`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        merging.value = false;
      }
    }

    async function runSplitSubtitle() {
      const src = stripQuotes(subSplitSource.value);
      if (!src) return toast("请选择待拆分的整轨字幕文件", "err");
      const chPayload = buildActiveChaptersPayload();
      if (!chPayload.length) return toast("当前没有章节列表，请先在「一条龙 / 分轨」或下方加载章节", "err");
      splittingSub.value = true;
      try {
        const res = await api.splitSubtitle({
          source_path: src,
          output_dir: stripQuotes(subSplitOutDir.value),
          chapters: chPayload,
          reset_timestamps: subSplitResetTs.value,
        });
        subSplitOutputs.value = res.files || [];
        subSplitDir.value = res.output_dir || "";
        toast(`已拆分为 ${subSplitOutputs.value.length} 个分轨字幕`, "ok");
      } catch (err) {
        toast(err.message, "err");
      } finally {
        splittingSub.value = false;
      }
    }

    // =========================================================================
    // Tasks, Live SSE Stream & Dock
    // =========================================================================
    const tasks = ref([]);
    const activeTaskId = ref(null);
    const selectedTaskId = ref(null);
    const logFilter = ref("all"); // all | important | err
    let activeES = null;

    const activeTask = computed(() =>
      tasks.value.find((t) => t.task_id === activeTaskId.value) || tasks.value[0] || null
    );

    const selectedTask = computed(() =>
      tasks.value.find((t) => t.task_id === selectedTaskId.value) || activeTask.value || null
    );

    const runningTaskCount = computed(
      () => tasks.value.filter((t) => t.status === "running").length
    );

    const queuedTaskCount = computed(
      () => tasks.value.filter((t) => t.status === "queued").length
    );

    function upsertTask(snap) {
      const idx = tasks.value.findIndex((t) => t.task_id === snap.task_id);
      if (idx >= 0) {
        tasks.value[idx] = { ...tasks.value[idx], ...snap };
      } else {
        tasks.value.unshift({ logs: [], outputs: [], usage_stats: {}, ...snap });
      }
    }

    async function loadTaskHistory({ preserveActive = true } = {}) {
      try {
        const data = await api.listTasks();
        tasks.value = data.tasks || [];
        if (tasks.value.length) {
          if (!selectedTaskId.value) selectedTaskId.value = tasks.value[0].task_id;
          const running = tasks.value.find((t) => t.status === "running");
          const queued = tasks.value.find((t) => t.status === "queued");
          if (running && (!preserveActive || !activeES || activeTaskId.value !== running.task_id)) {
            attachTask(running.task_id);
          } else if (!running && queued && !activeES) {
            attachTask(queued.task_id);
          } else if (!activeTaskId.value) {
            activeTaskId.value = tasks.value[0].task_id;
          }
        }
      } catch {
        // Ignore on initial boot
      }
    }

    async function syncQueueAndAttach(fallbackTaskId = null) {
      const data = await api.listTasks().catch(() => ({ tasks: [] }));
      if (data.tasks) tasks.value = data.tasks;
      const running = tasks.value.find((t) => t.status === "running");
      const queued = tasks.value.find((t) => t.status === "queued");
      const targetId = running?.task_id || queued?.task_id || fallbackTaskId;
      if (targetId && (!activeES || activeTaskId.value !== targetId)) {
        attachTask(targetId);
      }
    }

    async function onTaskSubmitted(taskId) {
      const alreadyRunning = runningTaskCount.value > 0 && activeES !== null;
      await syncQueueAndAttach(taskId);
      if (alreadyRunning && activeTaskId.value !== taskId) {
        toast(`已加入任务队列（当前共 ${queuedTaskCount.value} 个排队）`, "info");
      }
    }

    async function cancelQueuedTasks() {
      try {
        const res = await api.cancelQueuedTasks();
        if (res.cancelled_count > 0) {
          toast(`已清空 ${res.cancelled_count} 个排队中的任务`, "info");
          await loadTaskHistory({ preserveActive: true });
        }
      } catch (err) {
        toast(err.message, "err");
      }
    }

    function scrollElIfAtBottom(el, force = false) {
      if (!el) return;
      if (force) {
        el.scrollTop = el.scrollHeight;
        return;
      }
      const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 64;
      if (atBottom) el.scrollTop = el.scrollHeight;
    }

    function scrollDockLogs(force = false) {
      nextTick(() => {
        scrollElIfAtBottom(dockLogEl.value, force);
        scrollElIfAtBottom(dockLeftLogEl.value, force);
        scrollElIfAtBottom(dockRightLogEl.value, force);
        if (force) {
          requestAnimationFrame(() => {
            scrollElIfAtBottom(dockLogEl.value, true);
            scrollElIfAtBottom(dockLeftLogEl.value, true);
            scrollElIfAtBottom(dockRightLogEl.value, true);
          });
        }
      });
    }

    function scrollTaskLogs(force = false) {
      nextTick(() => {
        scrollElIfAtBottom(taskLogEl.value, force);
        scrollElIfAtBottom(taskLeftLogEl.value, force);
        scrollElIfAtBottom(taskRightLogEl.value, force);
        if (force) {
          requestAnimationFrame(() => {
            scrollElIfAtBottom(taskLogEl.value, true);
            scrollElIfAtBottom(taskLeftLogEl.value, true);
            scrollElIfAtBottom(taskRightLogEl.value, true);
          });
        }
      });
    }

    watch(dockExpanded, (open) => {
      if (open) scrollDockLogs(true);
    });

    watch([dockSplitMode, dockLogChannel, dockLeftChannel, dockRightChannel], () => {
      if (dockExpanded.value) scrollDockLogs(true);
    });

    watch([selectedTaskId, taskSplitMode, taskLogChannel, taskLeftChannel, taskRightChannel, logFilter], () => {
      if (activeView.value === "tasks") scrollTaskLogs(true);
    });

    watch(activeView, (v) => {
      if (v === "tasks") scrollTaskLogs(true);
    });

    function classifyLogChannel(entry) {
      if (entry?.channel) return entry.channel;
      const m = String(entry?.message || "");
      if (
        m.startsWith("[译]") ||
        m.includes("步骤 3/3") ||
        m.includes("AI 翻译") ||
        m.includes("Sakura") ||
        m.includes("开始翻译") ||
        m.includes("开始异步翻译") ||
        m.includes("译文写出") ||
        m.includes("llama-server") ||
        m.includes("全轨缓存") ||
        m.includes("单批直译") ||
        m.includes("滑动窗口上下文") ||
        m.includes("翻译失败")
      ) {
        return "translate";
      }
      if (
        m.includes("步骤 1/3") ||
        m.includes("无损分轨") ||
        m.includes("无损拆分") ||
        m.includes("分轨：") ||
        (/\d{2}:\d{2}:\d{2}\s*→\s*\d{2}:\d{2}:\d{2}/.test(m) && m.includes("MB)"))
      ) {
        return "split";
      }
      if (
        m.includes("步骤 2/3") ||
        m.includes("步骤 2 & 3") ||
        m.includes("ChickenRice") ||
        m.includes("Whisper") ||
        m.includes("MLX") ||
        m.includes("faster-whisper") ||
        m.includes("VAD") ||
        m.includes("开始转录") ||
        m.includes("转录完成") ||
        m.includes("语音块") ||
        m.includes("识别进度") ||
        m.includes("分块")
      ) {
        return "transcribe";
      }
      return "system";
    }

    function formatLogMessage(entry, channel = "all") {
      const m = String(entry?.message || "");
      if (channel === "translate" && m.startsWith("[译] ")) {
        return m.slice(4);
      }
      return m;
    }

    function channelLogs(task, channel = "all", levelMode = "all") {
      const all = task?.logs || [];
      return all.filter((entry) => {
        if (levelMode === "important" && entry.level === "log") return false;
        if (levelMode === "err" && entry.level !== "warn" && entry.level !== "err") return false;
        if (channel === "all") return true;
        const ch = classifyLogChannel(entry);
        if (ch === channel) return true;
        // Surface fatal errors in any active stage pane so errors are never hidden
        if (ch === "system" && entry.level === "err") return true;
        return false;
      });
    }

    function stageLogCount(task, channel) {
      if (!task?.logs?.length) return 0;
      return task.logs.reduce((acc, e) => acc + (classifyLogChannel(e) === channel ? 1 : 0), 0);
    }

    function selectDockStage(stage) {
      dockSplitMode.value = false;
      dockSplitUserToggled.value = true;
      dockLogChannel.value = dockLogChannel.value === stage ? "all" : stage;
      scrollDockLogs(true);
    }

    function toggleDockSplit() {
      dockSplitMode.value = !dockSplitMode.value;
      dockSplitUserToggled.value = true;
      if (dockSplitMode.value) {
        dockExpanded.value = true;
      }
      scrollDockLogs(true);
    }

    function selectTaskStage(stage) {
      taskSplitMode.value = false;
      taskLogChannel.value = taskLogChannel.value === stage ? "all" : stage;
    }

    function toggleTaskSplit() {
      taskSplitMode.value = !taskSplitMode.value;
    }

    function maybeAutoEnableSplit(snap) {
      if (!snap || snap.kind !== "pipeline") return;
      const isParallel =
        snap.stage === "transcribe_and_translate" ||
        (stageLogCount(snap, "transcribe") > 0 && stageLogCount(snap, "translate") > 0);
      if (isParallel && !dockSplitUserToggled.value && !dockSplitMode.value) {
        dockSplitMode.value = true;
        dockLeftChannel.value = "transcribe";
        dockRightChannel.value = "translate";
      }
      if (isParallel && !taskSplitMode.value && taskLogChannel.value === "all") {
        taskSplitMode.value = true;
      }
    }

    function attachTask(taskId) {
      if (activeES) {
        activeES.close();
        activeES = null;
      }
      activeTaskId.value = taskId;
      selectedTaskId.value = taskId;
      dockExpanded.value = true;

      const es = new EventSource(`/api/tasks/${taskId}/events`);
      activeES = es;

      es.addEventListener("snapshot", (ev) => {
        const snap = JSON.parse(ev.data);
        upsertTask(snap);
        maybeAutoEnableSplit(snap);
        scrollDockLogs(true);
        if (activeView.value === "tasks") scrollTaskLogs(true);
      });

      es.addEventListener("log", (ev) => {
        const entry = JSON.parse(ev.data);
        const rec = tasks.value.find((t) => t.task_id === taskId);
        if (rec) {
          if (!Array.isArray(rec.logs)) rec.logs = [];
          rec.logs.push(entry);
          if (rec.logs.length > 600) rec.logs.splice(0, rec.logs.length - 400);
          if (!dockSplitUserToggled.value && !dockSplitMode.value && rec.kind === "pipeline") {
            if (classifyLogChannel(entry) === "translate" && rec.status === "running") {
              maybeAutoEnableSplit(rec);
            }
          }
        }
        scrollDockLogs(false);
        if (activeView.value === "tasks") scrollTaskLogs(false);
      });

      es.addEventListener("progress", (ev) => {
        const p = JSON.parse(ev.data);
        const rec = tasks.value.find((t) => t.task_id === taskId);
        if (rec) {
          rec.done = p.done ?? rec.done;
          rec.total = p.total ?? rec.total;
          rec.percent = p.percent ?? rec.percent;
          rec.eta_s = p.eta_s ?? rec.eta_s;
          if (p.elapsed_s !== undefined) rec.elapsed_s = p.elapsed_s;
          if (p.detail !== undefined) rec.detail = p.detail;
          if (p.stage) rec.stage = p.stage;
          if (p.stage_index) rec.stage_index = p.stage_index;
          if (p.stage_total) rec.stage_total = p.stage_total;
          if (p.usage_stats) rec.usage_stats = p.usage_stats;
          if (p.stage === "transcribe_and_translate") {
            maybeAutoEnableSplit(rec);
          }
        }
      });

      es.addEventListener("done", async (ev) => {
        const snap = JSON.parse(ev.data);
        upsertTask(snap);
        es.close();
        activeES = null;
        if (snap.status === "completed") {
          toast(`任务完成：${snap.title}`, "ok");
          if (snap.output_dir && !mergeManifestPath.value) {
            mergeManifestPath.value = snap.output_dir;
          }
        } else if (snap.status === "failed") {
          toast(`任务失败：${snap.error}`, "err", 5200);
        } else if (snap.status === "cancelled") {
          toast("任务已停止", "info");
        }
        // Automatically follow the next queued/running task in FIFO batch!
        setTimeout(() => syncQueueAndAttach(), 250);
      });
    }

    async function cancelActiveTask(taskId) {
      const tid = taskId || activeTask.value?.task_id;
      if (!tid) return;
      try {
        await api.cancelTask(tid);
        toast("已发送停止/取消信号", "info");
        await loadTaskHistory({ preserveActive: true });
      } catch (err) {
        toast(err.message, "err");
      }
    }

    function filteredLogs(task) {
      const all = task?.logs || [];
      if (logFilter.value === "important") {
        return all.filter((l) => l.level !== "log");
      }
      if (logFilter.value === "err") {
        return all.filter((l) => l.level === "warn" || l.level === "err");
      }
      return all;
    }

    function cacheHitPct(stats) {
      if (!stats || !stats.prompt_tokens) return "0.0";
      return ((stats.cache_hit_tokens * 100) / stats.prompt_tokens).toFixed(1);
    }

    function handoffToTranscribe(dirOrOutputs) {
      const target = typeof dirOrOutputs === "string" ? dirOrOutputs : dirOrOutputs?.output_dir;
      if (!target) return;
      if (!trInputs.value.includes(target)) trInputs.value.push(target);
      switchView("transcribe");
      toast("已将目录加入转录队列", "ok");
    }

    function handoffToTranslate(dirOrOutputs) {
      const list = Array.isArray(dirOrOutputs)
        ? dirOrOutputs
        : dirOrOutputs?.output_dir
        ? [dirOrOutputs.output_dir]
        : dirOrOutputs?.outputs || [];
      list.forEach((p) => {
        if (p && !tlInputs.value.includes(p)) tlInputs.value.push(p);
      });
      switchView("translate");
      toast("已载入翻译队列", "ok");
    }

    function handoffToMerge(dir) {
      if (dir) mergeManifestPath.value = dir;
      switchView("tools");
    }

    async function openInFs(pathStr) {
      if (!pathStr) return;
      try {
        await api.openInFs(pathStr);
      } catch (err) {
        toast(err.message, "err");
      }
    }

    // =========================================================================
    // Modals: Filesystem Browser & Subtitle Preview
    // =========================================================================
    const fsModal = reactive({
      open: false,
      mode: "file",
      initialPath: "",
      defaultFilter: "all",
      onSelect: null,
    });

    function openFs({ mode = "file", initialPath = "", defaultFilter = "all", onSelect }) {
      fsModal.mode = mode;
      fsModal.initialPath = initialPath || settings.value.default_library_dir || "";
      fsModal.defaultFilter = defaultFilter;
      fsModal.onSelect = onSelect;
      fsModal.open = true;
    }

    function handleFsSelect(paths) {
      if (typeof fsModal.onSelect === "function") {
        fsModal.onSelect(paths);
      }
    }

    const previewModal = reactive({
      open: false,
      filePath: "",
    });

    function openPreview(filePath) {
      previewModal.filePath = filePath;
      previewModal.open = true;
    }

    function focusSettingField(fieldId) {
      switchView("settings");
      nextTick(() => {
        const el = document.getElementById(fieldId);
        if (el) {
          el.scrollIntoView({ behavior: "smooth", block: "center" });
          el.focus();
        }
      });
    }

    // =========================================================================
    // Command Palette Actions & Global Keyboard Shortcuts
    // =========================================================================
    const commands = computed(() => [
      { id: "v-pipeline", label: "前往：工作台", icon: "Layers", hint: "1", keywords: "split pipeline chapter workspace 工作台 分轨", action: () => switchView("pipeline") },
      { id: "v-transcribe", label: "前往：音视频转录", icon: "AudioLines", hint: "2", keywords: "transcribe whisper chickenrice 转录", action: () => switchView("transcribe") },
      { id: "v-translate", label: "前往：AI 字幕翻译", icon: "Languages", hint: "3", keywords: "translate deepseek sakura 翻译", action: () => switchView("translate") },
      { id: "v-tools", label: "前往：字幕拆合工具", icon: "Scissors", hint: "4", keywords: "merge split subtitle 合并 拆字幕", action: () => switchView("tools") },
      { id: "v-tasks", label: "前往：任务历史与产物", icon: "Activity", hint: "5", keywords: "tasks logs outputs 任务 产物", action: () => switchView("tasks") },
      { id: "v-settings", label: "前往：环境体检与设置", icon: "SlidersHorizontal", hint: "6", keywords: "settings env api key ffmpeg 设置", action: () => switchView("settings") },
      { id: "a-dock", label: dockExpanded.value ? "收起底部任务控制台" : "展开底部任务控制台", icon: "Terminal", keywords: "console dock log 控制台 日志", action: () => (dockExpanded.value = !dockExpanded.value) },
      { id: "a-theme", label: theme.value === "dark" ? "切换至浅色模式 (Light)" : "切换至深色模式 (Dark)", icon: theme.value === "dark" ? "Sun" : "Moon", keywords: "theme dark light 主题 深色 浅色", action: toggleTheme },
      { id: "a-test", label: "测试当前翻译引擎连通性", icon: "PlugZap", keywords: "test api deepseek sakura 测试", action: () => { switchView("translate"); runConnectionTest(); } },
      { id: "a-llama", label: "停止本地 llama-server 释放显存", icon: "Cpu", keywords: "stop llama vram sakura 显存", action: stopLlama },
    ]);

    function onGlobalKeydown(e) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        cmdOpen.value = !cmdOpen.value;
      } else if (e.key === "Escape") {
        if (cmdOpen.value) cmdOpen.value = false;
        else if (previewModal.open) previewModal.open = false;
        else if (fsModal.open) fsModal.open = false;
        else if (mobileNavOpen.value) mobileNavOpen.value = false;
      }
    }

    onMounted(() => {
      applyTheme(theme.value);
      loadSettings();
      loadTaskHistory();
      window.addEventListener("keydown", onGlobalKeydown);
      window.addEventListener("resize", onWindowResize);
    });

    onBeforeUnmount(() => {
      window.removeEventListener("keydown", onGlobalKeydown);
      window.removeEventListener("resize", onWindowResize);
      if (activeES) activeES.close();
    });

    return {
      // Shell
      activeView,
      mobileNavOpen,
      theme,
      cmdOpen,
      dockExpanded,
      dockHeight,
      dockResizing,
      isDockMaximized,
      startDockResize,
      resetDockHeight,
      toggleDockMaximize,
      dockLogEl,
      dockLeftLogEl,
      dockRightLogEl,
      taskLogEl,
      taskLeftLogEl,
      taskRightLogEl,
      dockLogChannel,
      dockSplitMode,
      dockLeftChannel,
      dockRightChannel,
      taskLogChannel,
      taskSplitMode,
      taskLeftChannel,
      taskRightChannel,
      channelLogs,
      stageLogCount,
      formatLogMessage,
      selectDockStage,
      toggleDockSplit,
      selectTaskStage,
      toggleTaskSplit,
      toasts,
      saveState,
      toggleTheme,
      switchView,
      toast,
      commands,

      // Settings & Env
      settings,
      env,
      pathForm,
      trForm,
      tlForm,
      isMac,
      isWin,
      coreReadiness,
      persistSettings,
      clearApiKey,
      focusSettingField,

      // View 1: Pipeline & Split
      pipelineMode,
      splitSource,
      splitOutDir,
      suggestedOutDir,
      probing,
      mediaDurationMs,
      mediaDurationStr,
      mediaTags,
      chapterInputMode,
      chapterText,
      chapters,
      enabledChapters,
      allChaptersSelected,
      hoveredChapterIdx,
      timelineSegments,
      timelineTotalDur,
      toggleAllChapters,
      onChapterStartEdit,
      addEmptyChapter,
      removeChapter,
      probeMedia,
      parseChaptersTextNow,
      onChapterTextInput,
      clearChapters,
      runSplitMedia,
      runPipeline,
      transcribeSummary,
      translateSummary,
      batchItems,
      batchProbing,
      batchSubmitting,
      batchShowPaste,
      batchPasteText,
      readyBatchItems,
      missingChapterBatchCount,
      batchTotalTracks,
      addBatchPaths,
      applyBatchPaste,
      useSingleTrackChapter,
      useSingleTrackForAllMissing,
      parseBatchItemChapters,
      removeBatchItem,
      clearBatchItems,
      runBatch,

      // View 2: Transcribe
      trInputs,
      trOutDir,
      selectTranscribeBackend,
      onModelPresetChange,
      toggleFormat,
      startTranscribe,

      // View 3: Translate
      tlInputs,
      tlOutDir,
      tlApiKeyInput,
      tlAdvancedOpen,
      testingConn,
      testResult,
      tlAdvancedSummary,
      selectTranslateEngine,
      onStylePresetChange,
      saveInlineKey,
      runConnectionTest,
      stopLlama,
      startTranslate,

      // View 4: Subtitle Tools
      mergeManifestPath,
      mergeSuffix,
      mergeFormats,
      mergeOutputs,
      merging,
      subSplitSource,
      subSplitOutDir,
      subSplitResetTs,
      subSplitOutputs,
      subSplitDir,
      splittingSub,
      runMergeSubtitles,
      runSplitSubtitle,

      // View 5: Tasks & Dock
      tasks,
      activeTask,
      selectedTask,
      selectedTaskId,
      runningTaskCount,
      queuedTaskCount,
      logFilter,
      filteredLogs,
      cacheHitPct,
      cancelActiveTask,
      cancelQueuedTasks,
      handoffToTranscribe,
      handoffToTranslate,
      handoffToMerge,
      openInFs,

      // Modals
      fsModal,
      openFs,
      handleFsSelect,
      previewModal,
      openPreview,

      // Helpers
      hasIllegalFilenameChars,
      splitPathParts,
      isSubFile,
    };
  },
});

app.mount("#app");
