export type ThemeMode = "light" | "dark";

export const THEME_STORAGE_KEY = "manga-translator-theme";

const DEFAULT_THEME_MODE: ThemeMode = "dark";

const listeners = new Set<() => void>();
let isStorageListenerAttached = false;

function readStoredThemeMode(value: string | null): ThemeMode | null {
  return value === "light" || value === "dark" ? value : null;
}

function getThemeModeFromDom(): ThemeMode {
  if (typeof document === "undefined") return DEFAULT_THEME_MODE;
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

function applyThemeMode(theme: ThemeMode) {
  if (typeof document === "undefined") return;

  document.documentElement.classList.toggle("dark", theme === "dark");
}

function getStoredThemeMode(): ThemeMode | null {
  if (typeof window === "undefined") return null;

  try {
    return readStoredThemeMode(window.localStorage.getItem(THEME_STORAGE_KEY));
  } catch {
    return null;
  }
}

function persistThemeMode(theme: ThemeMode) {
  if (typeof window === "undefined") return;

  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  } catch {}
}

function handleStorage(event: StorageEvent) {
  if (event.key !== THEME_STORAGE_KEY) return;

  const theme = readStoredThemeMode(event.newValue) ?? DEFAULT_THEME_MODE;
  applyThemeMode(theme);
  emitThemeMode();
}

function attachStorageListener() {
  if (typeof window === "undefined" || isStorageListenerAttached) return;

  window.addEventListener("storage", handleStorage);
  isStorageListenerAttached = true;
}

function detachStorageListener() {
  if (typeof window === "undefined" || !isStorageListenerAttached || listeners.size > 0) return;

  window.removeEventListener("storage", handleStorage);
  isStorageListenerAttached = false;
}

function emitThemeMode() {
  for (const listener of listeners) listener();
}

export function getThemeMode() {
  if (typeof window === "undefined") return DEFAULT_THEME_MODE;

  return getStoredThemeMode() ?? getThemeModeFromDom();
}

export function getThemeModeServerSnapshot() {
  return DEFAULT_THEME_MODE;
}

export function setThemeMode(theme: ThemeMode) {
  if (typeof window === "undefined") return;

  persistThemeMode(theme);
  applyThemeMode(theme);
  emitThemeMode();
}

export function subscribeThemeMode(listener: () => void) {
  listeners.add(listener);
  attachStorageListener();

  if (typeof window === "undefined") {
    return () => {
      listeners.delete(listener);
    };
  }

  return () => {
    listeners.delete(listener);
    detachStorageListener();
  };
}

export const themeInitScript = `try { var key = ${JSON.stringify(THEME_STORAGE_KEY)}; var value = window.localStorage.getItem(key); var theme = value === "light" || value === "dark" ? value : "dark"; document.documentElement.classList.toggle("dark", theme === "dark"); } catch { document.documentElement.classList.add("dark"); }`;
