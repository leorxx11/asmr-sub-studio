/**
 * Reusable Vue 3 components for ASMR Sub Studio (Linear Minimalist Cool UI).
 */
import { computed, h, nextTick, onMounted, ref, watch } from "../vendor/vue.esm-browser.prod.js";
import { api } from "./api.js";
import {
  MEDIA_EXTS,
  SUB_EXTS,
  buildBreadcrumbs,
  formatBytes,
  getExt,
  isMediaFile,
  isSubFile,
  splitPathParts,
  stripQuotes,
} from "./utils.js";

/* =========================================================================
   1. Crisp Lucide SVG Icon Component (Zero DOM mutation, Vue native VNode)
   ========================================================================= */
export const LIcon = {
  name: "LIcon",
  props: {
    name: { type: String, required: true },
    size: { type: [Number, String], default: 15 },
    strokeWidth: { type: [Number, String], default: 1.75 },
  },
  setup(props) {
    return () => {
      const nodes = window.lucide?.icons?.[props.name] || [];
      return h(
        "svg",
        {
          xmlns: "http://www.w3.org/2000/svg",
          width: props.size,
          height: props.size,
          viewBox: "0 0 24 24",
          fill: "none",
          stroke: "currentColor",
          "stroke-width": props.strokeWidth,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
          class: "lucide-icon",
          "aria-hidden": "true",
        },
        nodes.map(([tag, attrs]) => h(tag, attrs))
      );
    };
  },
};

/* =========================================================================
   2. File Queue Card Component (Replaces raw multi-line path <textarea>)
   ========================================================================= */
export const FileQueue = {
  name: "FileQueue",
  components: { LIcon },
  props: {
    items: { type: Array, required: true },
    kind: { type: String, default: "media" }, // media | subtitle
    title: { type: String, default: "待处理队列" },
    emptyTitle: { type: String, default: "尚未添加文件或文件夹" },
    emptyDesc: { type: String, default: "点击上方按钮浏览本地路径，或直接粘贴多个文件路径" },
  },
  emits: ["add-file", "add-dir", "update:items", "preview"],
  setup(props, { emit }) {
    const showPaste = ref(false);
    const pasteText = ref("");

    function itemIcon(pathStr) {
      if (isMediaFile(pathStr)) return "FileAudio";
      if (isSubFile(pathStr)) return "FileText";
      const ext = getExt(pathStr);
      if (!ext) return "Folder";
      return "File";
    }

    function removeAt(idx) {
      const next = props.items.filter((_, i) => i !== idx);
      emit("update:items", next);
    }

    function clearAll() {
      emit("update:items", []);
    }

    function applyPaste() {
      const lines = pasteText.value
        .split(/\r?\n/)
        .map(stripQuotes)
        .filter(Boolean);
      if (!lines.length) {
        showPaste.value = false;
        return;
      }
      const next = [...props.items];
      lines.forEach((ln) => {
        if (!next.includes(ln)) next.push(ln);
      });
      emit("update:items", next);
      pasteText.value = "";
      showPaste.value = false;
    }

    return {
      showPaste,
      pasteText,
      itemIcon,
      removeAt,
      clearAll,
      applyPaste,
      splitPathParts,
      isSubFile,
    };
  },
  template: `
    <div class="panel">
      <div class="panel-header">
        <div class="panel-title-group">
          <h3 class="panel-title">{{ title }}</h3>
          <span class="badge mono" v-if="items.length">{{ items.length }} 项</span>
        </div>
        <div class="btn-group">
          <button class="btn btn-secondary btn-sm" @click="$emit('add-file')">
            <LIcon name="FilePlus2" :size="13" /> 添加文件
          </button>
          <button class="btn btn-secondary btn-sm" @click="$emit('add-dir')">
            <LIcon name="FolderPlus" :size="13" /> 添加文件夹
          </button>
          <button class="btn btn-ghost btn-sm" @click="showPaste = !showPaste">
            <LIcon name="ClipboardPaste" :size="13" /> 粘贴路径
          </button>
          <button class="btn btn-ghost btn-sm" v-if="items.length" @click="clearAll">
            <LIcon name="Trash2" :size="13" /> 清空
          </button>
        </div>
      </div>

      <div v-if="items.length" class="queue-list">
        <div v-for="(p, idx) in items" :key="p" class="queue-item">
          <div class="queue-icon">
            <LIcon :name="itemIcon(p)" :size="14" />
          </div>
          <div class="queue-info">
            <div class="queue-name truncate">{{ splitPathParts(p).name }}</div>
            <div class="queue-path truncate">{{ splitPathParts(p).dir || p }}</div>
          </div>
          <button
            v-if="kind === 'subtitle' && isSubFile(p)"
            class="icon-btn"
            title="预览字幕"
            @click="$emit('preview', p)"
          >
            <LIcon name="Eye" :size="13" />
          </button>
          <button class="icon-btn danger" title="移除" @click="removeAt(idx)">
            <LIcon name="X" :size="13" />
          </button>
        </div>
      </div>

      <div v-else class="queue-empty">
        <LIcon :name="kind === 'subtitle' ? 'Subtitles' : 'AudioLines'" :size="22" style="color: var(--text-tertiary);" />
        <div class="empty-state-title">{{ emptyTitle }}</div>
        <div class="empty-state-desc">{{ emptyDesc }}</div>
        <div class="btn-group" style="margin-top: 4px;">
          <button class="btn btn-secondary btn-sm" @click="$emit('add-file')">选择本地文件</button>
          <button class="btn btn-ghost btn-sm" @click="$emit('add-dir')">选择分轨目录</button>
        </div>
      </div>

      <div v-if="showPaste" class="paste-box">
        <textarea
          v-model="pasteText"
          class="textarea"
          rows="3"
          placeholder="每行粘贴一个本地文件或文件夹路径（自动去除首尾引号）..."
          @keydown.ctrl.enter="applyPaste"
        ></textarea>
        <div class="btn-group" style="justify-content: flex-end;">
          <button class="btn btn-ghost btn-sm" @click="showPaste = false">取消</button>
          <button class="btn btn-primary btn-sm" @click="applyPaste">添加到队列</button>
        </div>
      </div>
    </div>
  `,
};

/* =========================================================================
   3. Upgraded Local Filesystem Browser Modal (Shortcuts + Breadcrumbs + Multi-select)
   ========================================================================= */
export const FsBrowserModal = {
  name: "FsBrowserModal",
  components: { LIcon },
  props: {
    open: { type: Boolean, default: false },
    mode: { type: String, default: "file" }, // file | dir | multi-file | multi-dir
    initialPath: { type: String, default: "" },
    defaultFilter: { type: String, default: "all" }, // all | media | sub
  },
  emits: ["close", "select"],
  setup(props, { emit }) {
    const loading = ref(false);
    const current = ref("");
    const parent = ref("");
    const shortcuts = ref([]);
    const entries = ref([]);
    const search = ref("");
    const filter = ref("all");
    const pathInput = ref("");
    const editingPath = ref(false);
    const selectedPaths = ref([]);
    const errorMsg = ref("");

    const isDirMode = computed(() => props.mode === "dir" || props.mode === "multi-dir");
    const isMultiMode = computed(() => props.mode === "multi-file" || props.mode === "multi-dir");
    const breadcrumbs = computed(() => buildBreadcrumbs(current.value));

    const modalTitle = computed(() => {
      if (props.mode === "dir") return "选择本地文件夹";
      if (props.mode === "multi-dir") return "选择文件夹（可多选或选中当前目录）";
      if (props.mode === "multi-file") return "选择本地文件（支持多选）";
      return "选择本地文件";
    });

    const filteredEntries = computed(() => {
      const q = search.value.trim().toLowerCase();
      return entries.value.filter((ent) => {
        if (q && !ent.name.toLowerCase().includes(q)) return false;
        if (ent.is_dir) return true;
        if (filter.value === "media") return MEDIA_EXTS.has(ent.ext || getExt(ent.name));
        if (filter.value === "sub") return SUB_EXTS.has(ent.ext || getExt(ent.name));
        return true;
      });
    });

    async function loadDir(targetPath = "") {
      loading.value = true;
      errorMsg.value = "";
      selectedPaths.value = [];
      try {
        let data;
        try {
          data = await api.listFs(targetPath);
        } catch {
          data = await api.listFs("");
        }
        current.value = data.current || "";
        parent.value = data.parent || "";
        shortcuts.value = data.shortcuts || [];
        entries.value = data.entries || [];
        pathInput.value = current.value;
        search.value = "";
      } catch (err) {
        errorMsg.value = err.message;
      } finally {
        loading.value = false;
      }
    }

    watch(
      () => props.open,
      (isOpen) => {
        if (isOpen) {
          filter.value = props.defaultFilter || "all";
          editingPath.value = false;
          loadDir(props.initialPath || "");
        }
      }
    );

    function entryIcon(ent) {
      if (ent.is_dir) return "Folder";
      const ext = ent.ext || getExt(ent.name);
      if (MEDIA_EXTS.has(ext)) return "FileAudio";
      if (SUB_EXTS.has(ext)) return "FileText";
      return "File";
    }

    function isSelected(pathStr) {
      return selectedPaths.value.includes(pathStr);
    }

    function toggleSelect(pathStr) {
      const idx = selectedPaths.value.indexOf(pathStr);
      if (idx >= 0) selectedPaths.value.splice(idx, 1);
      else selectedPaths.value.push(pathStr);
    }

    function onEntryClick(ent) {
      if (ent.is_dir) {
        loadDir(ent.path);
        return;
      }
      if (isDirMode.value) return;
      if (isMultiMode.value) {
        toggleSelect(ent.path);
      } else {
        emit("select", [ent.path]);
        emit("close");
      }
    }

    function confirmSelection() {
      if (selectedPaths.value.length) {
        emit("select", [...selectedPaths.value]);
        emit("close");
      } else if (isDirMode.value && current.value) {
        emit("select", [current.value]);
        emit("close");
      }
    }

    function goTypedPath() {
      editingPath.value = false;
      loadDir(stripQuotes(pathInput.value));
    }

    return {
      loading,
      current,
      parent,
      shortcuts,
      filteredEntries,
      search,
      filter,
      pathInput,
      editingPath,
      selectedPaths,
      errorMsg,
      isDirMode,
      isMultiMode,
      breadcrumbs,
      modalTitle,
      loadDir,
      entryIcon,
      isSelected,
      toggleSelect,
      onEntryClick,
      confirmSelection,
      goTypedPath,
      formatBytes,
    };
  },
  template: `
    <div v-if="open" class="modal-overlay" @click.self="$emit('close')">
      <div class="modal-card">
        <div class="modal-head">
          <h3 class="modal-title">
            <LIcon :name="isDirMode ? 'FolderOpen' : 'FileSearch'" :size="15" />
            {{ modalTitle }}
          </h3>
          <button class="icon-btn" @click="$emit('close')" title="关闭 (Esc)">
            <LIcon name="X" :size="15" />
          </button>
        </div>

        <div class="fs-shell">
          <!-- Left Shortcuts Rail -->
          <aside class="fs-sidebar">
            <div class="nav-section-label" style="padding-left: 8px;">快捷位置</div>
            <button
              v-for="sc in shortcuts"
              :key="sc.path"
              class="fs-shortcut"
              :class="{ active: current === sc.path }"
              @click="loadDir(sc.path)"
            >
              <LIcon :name="sc.icon || 'Folder'" :size="13" />
              <span class="truncate">{{ sc.label }}</span>
            </button>
          </aside>

          <!-- Main Directory Browser -->
          <div class="fs-main">
            <div class="fs-toolbar">
              <button class="btn btn-secondary btn-sm" @click="loadDir(parent)" :disabled="!current && !parent">
                <LIcon name="ArrowUp" :size="13" /> 上级
              </button>

              <div class="segmented">
                <button class="segmented-item" :class="{ active: filter === 'all' }" @click="filter = 'all'">全部</button>
                <button class="segmented-item" :class="{ active: filter === 'media' }" @click="filter = 'media'">音视频</button>
                <button class="segmented-item" :class="{ active: filter === 'sub' }" @click="filter = 'sub'">字幕</button>
              </div>

              <div style="flex: 1; min-width: 140px; position: relative;">
                <input
                  v-model="search"
                  class="input"
                  style="height: 27px; font-size: 12px;"
                  placeholder="筛选文件名..."
                />
              </div>
            </div>

            <!-- Interactive Breadcrumbs / Editable Path -->
            <div class="fs-breadcrumbs">
              <template v-if="!editingPath">
                <button class="icon-btn" style="width: 22px; height: 22px;" title="手动输入路径" @click="editingPath = true">
                  <LIcon name="Pencil" :size="11" />
                </button>
                <button class="fs-crumb" @click="loadDir('')">此电脑</button>
                <template v-for="(bc, idx) in breadcrumbs" :key="bc.path">
                  <span style="color: var(--text-tertiary);">/</span>
                  <button class="fs-crumb" @click="loadDir(bc.path)">{{ bc.label }}</button>
                </template>
              </template>
              <div v-else class="input-row" style="width: 100%;">
                <input
                  v-model="pathInput"
                  class="input mono"
                  style="height: 24px; font-size: 11.5px;"
                  placeholder="输入本地目录路径按回车跳转..."
                  @keydown.enter="goTypedPath"
                  @keydown.esc.stop="editingPath = false"
                />
                <button class="btn btn-primary btn-sm" style="height: 24px;" @click="goTypedPath">前往</button>
                <button class="btn btn-ghost btn-sm" style="height: 24px;" @click="editingPath = false">取消</button>
              </div>
            </div>

            <!-- File Entries List -->
            <div class="fs-entries">
              <div v-if="loading" class="empty-state">
                <LIcon name="Loader2" :size="18" class="spin" />
                <div class="empty-state-desc">正在读取目录...</div>
              </div>
              <div v-else-if="errorMsg" class="empty-state">
                <LIcon name="AlertCircle" :size="18" style="color: var(--err);" />
                <div class="empty-state-desc">{{ errorMsg }}</div>
              </div>
              <div v-else-if="!filteredEntries.length" class="empty-state">
                <LIcon name="FolderOpen" :size="20" />
                <div class="empty-state-desc">当前目录下无匹配项</div>
              </div>
              <div
                v-for="ent in filteredEntries"
                :key="ent.path"
                class="fs-entry"
                :class="{ selected: isSelected(ent.path) }"
                @click="onEntryClick(ent)"
              >
                <input
                  v-if="(isMultiMode && !ent.is_dir && !isDirMode) || (mode === 'multi-dir' && ent.is_dir)"
                  type="checkbox"
                  :checked="isSelected(ent.path)"
                  @click.stop="toggleSelect(ent.path)"
                />
                <LIcon
                  :name="entryIcon(ent)"
                  :size="14"
                  :style="{ color: ent.is_dir ? 'var(--accent-text)' : 'var(--text-secondary)' }"
                />
                <span class="fs-entry-name">{{ ent.name }}</span>
                <span class="fs-entry-size">{{ ent.is_dir ? '目录' : formatBytes(ent.size) }}</span>
              </div>
            </div>
          </div>
        </div>

        <div class="modal-foot">
          <div class="field-hint truncate" style="max-width: 55%;">
            <template v-if="selectedPaths.length">已选中 {{ selectedPaths.length }} 项</template>
            <template v-else-if="current">{{ current }}</template>
            <template v-else>请选择磁盘或快捷位置</template>
          </div>
          <div class="btn-group">
            <button class="btn btn-ghost btn-sm" @click="$emit('close')">取消</button>
            <button
              v-if="isDirMode"
              class="btn btn-primary btn-sm"
              :disabled="!current && !selectedPaths.length"
              @click="confirmSelection"
            >
              <LIcon name="Check" :size="13" />
              {{ selectedPaths.length ? '确认选中 (' + selectedPaths.length + ')' : '选中当前目录' }}
            </button>
            <button
              v-else-if="isMultiMode"
              class="btn btn-primary btn-sm"
              :disabled="!selectedPaths.length"
              @click="confirmSelection"
            >
              <LIcon name="Check" :size="13" /> 添加已选 ({{ selectedPaths.length }})
            </button>
          </div>
        </div>
      </div>
    </div>
  `,
};

/* =========================================================================
   4. Subtitle & Companion Audio Preview Modal
   ========================================================================= */
export const SubtitlePreviewModal = {
  name: "SubtitlePreviewModal",
  components: { LIcon },
  props: {
    open: { type: Boolean, default: false },
    filePath: { type: String, default: "" },
  },
  emits: ["close", "open-folder"],
  setup(props) {
    const loading = ref(false);
    const error = ref("");
    const data = ref(null);
    const query = ref("");
    const audioEl = ref(null);
    const currentMs = ref(0);

    const filteredCues = computed(() => {
      if (!data.value?.cues) return [];
      const q = query.value.trim().toLowerCase();
      if (!q) return data.value.cues;
      return data.value.cues.filter(
        (c) => c.text.toLowerCase().includes(q) || c.start_str.includes(q)
      );
    });

    const activeCueIdx = computed(() => {
      if (!data.value?.cues?.length) return -1;
      const t = currentMs.value;
      const found = data.value.cues.find((c) => t >= c.start_ms && t <= c.end_ms);
      return found ? found.index : -1;
    });

    const audioSrc = computed(() => {
      if (!data.value?.companion_audio) return "";
      return `/api/preview/media?path=${encodeURIComponent(data.value.companion_audio)}`;
    });

    async function load() {
      if (!props.filePath) return;
      loading.value = true;
      error.value = "";
      data.value = null;
      query.value = "";
      currentMs.value = 0;
      try {
        data.value = await api.previewSubtitle(props.filePath);
      } catch (err) {
        error.value = err.message;
      } finally {
        loading.value = false;
      }
    }

    watch(
      () => [props.open, props.filePath],
      ([isOpen]) => {
        if (isOpen) load();
      }
    );

    function onTimeUpdate() {
      if (!audioEl.value) return;
      currentMs.value = Math.floor(audioEl.value.currentTime * 1000);
    }

    function seekTo(cue) {
      if (!audioEl.value || !data.value?.companion_audio) return;
      audioEl.value.currentTime = Math.max(0, cue.start_ms / 1000);
      audioEl.value.play().catch(() => {});
    }

    return {
      loading,
      error,
      data,
      query,
      audioEl,
      filteredCues,
      activeCueIdx,
      audioSrc,
      onTimeUpdate,
      seekTo,
      splitPathParts,
    };
  },
  template: `
    <div v-if="open" class="modal-overlay" @click.self="$emit('close')">
      <div class="modal-card modal-preview">
        <div class="modal-head">
          <div style="min-width: 0;">
            <h3 class="modal-title truncate">
              <LIcon name="Subtitles" :size="15" />
              {{ data ? data.name : '字幕预览' }}
              <span v-if="data" class="badge mono">{{ data.cue_count }} 句</span>
            </h3>
          </div>
          <div class="btn-group">
            <input
              v-model="query"
              class="input"
              style="width: 190px; height: 27px; font-size: 12px;"
              placeholder="搜索台词关键字..."
            />
            <button v-if="filePath" class="btn btn-secondary btn-sm" @click="$emit('open-folder', filePath)">
              <LIcon name="FolderOpen" :size="13" /> 定位文件
            </button>
            <button class="icon-btn" @click="$emit('close')">
              <LIcon name="X" :size="15" />
            </button>
          </div>
        </div>

        <div v-if="audioSrc" class="preview-player-bar">
          <LIcon name="Headphones" :size="15" style="color: var(--accent-text);" />
          <span class="field-hint truncate" style="max-width: 220px;">
            {{ splitPathParts(data.companion_audio).name }}
          </span>
          <audio ref="audioEl" :src="audioSrc" controls @timeupdate="onTimeUpdate"></audio>
        </div>

        <div v-if="loading" class="empty-state" style="flex: 1;">
          <LIcon name="Loader2" :size="20" class="spin" />
          <div class="empty-state-desc">正在解析字幕内容...</div>
        </div>
        <div v-else-if="error" class="empty-state" style="flex: 1;">
          <LIcon name="AlertCircle" :size="20" style="color: var(--err);" />
          <div class="empty-state-desc">{{ error }}</div>
        </div>
        <div v-else class="preview-cues">
          <div
            v-for="cue in filteredCues"
            :key="cue.index"
            class="cue-row"
            :class="{ active: cue.index === activeCueIdx }"
            @click="seekTo(cue)"
          >
            <div class="cue-time">
              <span v-if="cue.start_str">{{ cue.start_str.slice(0, 8) }}</span>
              <span v-else>#{{ cue.index }}</span>
            </div>
            <div class="cue-text">{{ cue.text }}</div>
          </div>
          <div v-if="!filteredCues.length" class="empty-state">
            <div class="empty-state-desc">没有匹配的字幕句</div>
          </div>
        </div>
      </div>
    </div>
  `,
};

/* =========================================================================
   5. Linear Command Palette Modal (Ctrl+K / Cmd+K)
   ========================================================================= */
export const CommandPaletteModal = {
  name: "CommandPaletteModal",
  components: { LIcon },
  props: {
    open: { type: Boolean, default: false },
    commands: { type: Array, required: true },
  },
  emits: ["close"],
  setup(props, { emit }) {
    const query = ref("");
    const selectedIdx = ref(0);
    const inputRef = ref(null);

    const filtered = computed(() => {
      const q = query.value.trim().toLowerCase();
      if (!q) return props.commands;
      return props.commands.filter(
        (c) =>
          c.label.toLowerCase().includes(q) ||
          (c.keywords || "").toLowerCase().includes(q)
      );
    });

    watch(
      () => props.open,
      async (isOpen) => {
        if (isOpen) {
          query.value = "";
          selectedIdx.value = 0;
          await nextTick();
          inputRef.value?.focus();
        }
      }
    );

    watch(query, () => {
      selectedIdx.value = 0;
    });

    function run(cmd) {
      if (!cmd) return;
      emit("close");
      cmd.action();
    }

    function onKey(e) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        selectedIdx.value = (selectedIdx.value + 1) % Math.max(1, filtered.value.length);
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        selectedIdx.value =
          (selectedIdx.value - 1 + Math.max(1, filtered.value.length)) %
          Math.max(1, filtered.value.length);
      } else if (e.key === "Enter") {
        e.preventDefault();
        run(filtered.value[selectedIdx.value]);
      }
    }

    onMounted(() => {});

    return { query, selectedIdx, inputRef, filtered, run, onKey };
  },
  template: `
    <div v-if="open" class="modal-overlay" @click.self="$emit('close')">
      <div class="modal-card modal-cmd">
        <div class="cmd-input-wrap">
          <LIcon name="Search" :size="15" style="color: var(--text-tertiary);" />
          <input
            ref="inputRef"
            v-model="query"
            class="cmd-input"
            placeholder="输入命令或切换视图..."
            @keydown="onKey"
            @keydown.esc="$emit('close')"
          />
          <span class="kbd">ESC</span>
        </div>
        <div class="cmd-list">
          <button
            v-for="(cmd, idx) in filtered"
            :key="cmd.id"
            class="cmd-item"
            :class="{ selected: idx === selectedIdx }"
            @mouseenter="selectedIdx = idx"
            @click="run(cmd)"
          >
            <span class="cmd-item-left">
              <LIcon :name="cmd.icon" :size="14" />
              <span>{{ cmd.label }}</span>
            </span>
            <span v-if="cmd.hint" class="kbd">{{ cmd.hint }}</span>
          </button>
          <div v-if="!filtered.length" class="empty-state" style="padding: 20px;">
            <div class="empty-state-desc">没有匹配的命令</div>
          </div>
        </div>
      </div>
    </div>
  `,
};
