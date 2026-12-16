/**
 * Lightweight fetch wrapper & typed API helpers for ASMR Sub Studio.
 */

export async function request(url, opts = {}) {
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

export const api = {
  getSettings: () => request("/api/settings"),
  saveSettings: (payload) =>
    request("/api/settings", { method: "PUT", body: JSON.stringify(payload) }),

  listFs: (path = "") => request(`/api/fs/list?path=${encodeURIComponent(path || "")}`),
  openInFs: (path) =>
    request("/api/fs/open", { method: "POST", body: JSON.stringify({ path }) }),

  probeMedia: (path) =>
    request("/api/chapters/probe", { method: "POST", body: JSON.stringify({ path }) }),
  probeBatch: (paths) =>
    request("/api/chapters/probe-batch", { method: "POST", body: JSON.stringify({ paths }) }),
  parseChapters: (text, totalDurationMs = null) =>
    request("/api/chapters/parse", {
      method: "POST",
      body: JSON.stringify({ text, total_duration_ms: totalDurationMs }),
    }),
  splitMedia: (payload) =>
    request("/api/chapters/split-media", { method: "POST", body: JSON.stringify(payload) }),
  splitSubtitle: (payload) =>
    request("/api/chapters/split-subtitle", { method: "POST", body: JSON.stringify(payload) }),
  mergeSubtitles: (payload) =>
    request("/api/chapters/merge", { method: "POST", body: JSON.stringify(payload) }),

  startTranscribe: (payload) =>
    request("/api/transcribe/start", { method: "POST", body: JSON.stringify(payload) }),

  testTranslate: (payload) =>
    request("/api/translate/test", { method: "POST", body: JSON.stringify(payload) }),
  startTranslate: (payload) =>
    request("/api/translate/start", { method: "POST", body: JSON.stringify(payload) }),
  stopLlama: () => request("/api/translate/stop-llama", { method: "POST" }),

  startPipeline: (payload) =>
    request("/api/pipeline/start", { method: "POST", body: JSON.stringify(payload) }),
  startBatchPipeline: (payload) =>
    request("/api/pipeline/batch", { method: "POST", body: JSON.stringify(payload) }),

  listTasks: () => request("/api/tasks"),
  cancelTask: (taskId) => request(`/api/tasks/${taskId}/cancel`, { method: "POST" }),
  cancelQueuedTasks: () => request("/api/tasks/cancel-queued", { method: "POST" }),

  previewSubtitle: (path) =>
    request(`/api/preview/subtitle?path=${encodeURIComponent(path)}`),
};
