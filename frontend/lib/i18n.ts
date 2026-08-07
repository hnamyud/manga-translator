import english from "@/locales/en.json";
import vietnamese from "@/locales/vi.json";

export type UiLanguage = "vi" | "en";
export type TranslationKey = keyof typeof vietnamese;
export type TranslationParams = Record<string, string | number | boolean>;

const dictionaries: Record<UiLanguage, Record<TranslationKey, string>> = {
  vi: vietnamese,
  en: english,
};

export function isUiLanguage(value: unknown): value is UiLanguage {
  return value === "vi" || value === "en";
}

export function translate(
  locale: UiLanguage,
  key: TranslationKey,
  params: TranslationParams = {},
): string {
  const template = dictionaries[locale][key] ?? dictionaries.vi[key] ?? key;
  return template.replace(/\{([\w.-]+)\}/g, (placeholder, name: string) =>
    Object.hasOwn(params, name) ? String(params[name]) : placeholder,
  );
}

export function languageLabel(locale: UiLanguage, language: string): string {
  const key = `language.${language}` as TranslationKey;
  return key in dictionaries.vi ? translate(locale, key) : language.toUpperCase();
}

export function sourceLanguageLabel(locale: UiLanguage, language: string): string {
  const key = `sourceLanguage.${language}` as TranslationKey;
  return key in dictionaries.vi ? translate(locale, key) : language.toUpperCase();
}
