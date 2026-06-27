export type ThemeMode = "light" | "dark";

export const THEME_STORAGE_KEY = "manga-translator-theme";

const DEFAULT_THEME_MODE: ThemeMode = "dark";

const listeners = new Set<() => void>();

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

function emitThemeMode() {
  for (const listener of listeners) listener();
}

export function getThemeMode() {
  if (typeof window === "undefined") return DEFAULT_THEME_MODE;

  return readStoredThemeMode(window.localStorage.getItem(THEME_STORAGE_KEY)) ?? getThemeModeFromDom();
}

export function getThemeModeServerSnapshot() {
  return DEFAULT_THEME_MODE;
}

export function setThemeMode(theme: ThemeMode) {
  if (typeof window === "undefined") return;

  window.localStorage.setItem(THEME_STORAGE_KEY, theme);
  applyThemeMode(theme);
  emitThemeMode();
}

export function subscribeThemeMode(listener: () => void) {
  listeners.add(listener);

  if (typeof window === "undefined") {
    return () => {
      listeners.delete(listener);
    };
  }

  const handleStorage = (event: StorageEvent) => {
    if (event.key !== THEME_STORAGE_KEY) return;

    const theme = readStoredThemeMode(event.newValue) ?? DEFAULT_THEME_MODE;
    applyThemeMode(theme);
    emitThemeMode();
  };

  window.addEventListener("storage", handleStorage);

  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", handleStorage);
  };
}

export const themeInitScript = `try { var key = ${JSON.stringify(THEME_STORAGE_KEY)}; var value = window.localStorage.getItem(key); if (value === "light" || value === "dark") { document.documentElement.classList.toggle("dark", value === "dark"); } } catch {}`;
