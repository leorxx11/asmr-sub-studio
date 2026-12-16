/**
 * Formatting, path, media & timeline utilities.
 */

export const MEDIA_EXTS = new Set([
  ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".opus",
  ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv",
]);

export const SUB_EXTS = new Set([".srt", ".vtt", ".lrc", ".txt"]);

const ILLEGAL_FILENAME_RE = /[<>:"/\\|?*]/;

// Cool restrained Linear-inspired harmonic palette for chapter timeline segments
const TIMELINE_PALETTE = [
  "#5e6ad2",
  "#4c8bf5",
  "#38bdf8",
  "#818cf8",
  "#6366f1",
  "#2dd4bf",
  "#7c6ee6",
  "#60a5fa",
];

export function timelineColor(index) {
  return TIMELINE_PALETTE[index % TIMELINE_PALETTE.length];
}

export function formatBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx ? 1 : 0)} ${units[idx]}`;
}

export function formatHms(ms) {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "至结尾";
  const safe = Math.max(0, Math.floor(ms));
  const totalSec = Math.floor(safe / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function parseHmsToMs(str) {
  const clean = String(str || "").trim();
  if (!clean || clean === "至结尾") return null;
  const parts = clean.split(":").map((p) => Number(p));
  if (parts.some((n) => Number.isNaN(n))) return null;
  if (parts.length === 3) {
    return Math.round(((parts[0] * 3600) + (parts[1] * 60) + parts[2]) * 1000);
  }
  if (parts.length === 2) {
    return Math.round(((parts[0] * 60) + parts[1]) * 1000);
  }
  return null;
}

export function hasIllegalFilenameChars(name) {
  return ILLEGAL_FILENAME_RE.test(String(name || ""));
}

export function splitPathParts(p) {
  const clean = String(p || "").replace(/[\\/]+$/, "");
  if (!clean) return { name: "", dir: "" };
  const sep = clean.includes("\\") ? "\\" : "/";
  const idx = clean.lastIndexOf(sep);
  if (idx < 0) return { name: clean, dir: "" };
  return {
    name: clean.slice(idx + 1) || clean,
    dir: clean.slice(0, idx) || sep,
  };
}

export function getExt(pathStr) {
  const { name } = splitPathParts(pathStr);
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot).toLowerCase() : "";
}

export function isMediaFile(pathStr) {
  return MEDIA_EXTS.has(getExt(pathStr));
}

export function isSubFile(pathStr) {
  return SUB_EXTS.has(getExt(pathStr));
}

export function stripQuotes(s) {
  return String(s || "").trim().replace(/^["']+|["']+$/g, "");
}

export function debounce(fn, wait = 350) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), wait);
  };
}

export function buildBreadcrumbs(pathStr) {
  if (!pathStr) return [];
  const isWin = pathStr.includes("\\") || /^[A-Za-z]:/.test(pathStr);
  if (isWin) {
    const parts = pathStr.split("\\").filter(Boolean);
    const out = [];
    let acc = "";
    parts.forEach((part, idx) => {
      acc = idx === 0 ? `${part}\\` : `${acc}${acc.endsWith("\\") ? "" : "\\"}${part}`;
      out.push({ label: idx === 0 ? `${part}\\` : part, path: acc });
    });
    return out;
  }
  const parts = pathStr.split("/").filter(Boolean);
  const out = [{ label: "/", path: "/" }];
  let acc = "";
  parts.forEach((part) => {
    acc += `/${part}`;
    out.push({ label: part, path: acc });
  });
  return out;
}
