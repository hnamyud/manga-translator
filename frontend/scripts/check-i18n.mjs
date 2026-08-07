import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const vi = JSON.parse(readFileSync(new URL("../locales/vi.json", import.meta.url), "utf8"));
const en = JSON.parse(readFileSync(new URL("../locales/en.json", import.meta.url), "utf8"));
const settingsView = readFileSync(new URL("../components/settings-view.tsx", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const placeholders = (value) => [...value.matchAll(/\{([\w.-]+)\}/g)].map((match) => match[1]).sort();

assert.deepEqual(Object.keys(en).sort(), Object.keys(vi).sort(), "Locale dictionaries must have identical keys.");
for (const [key, vietnamese] of Object.entries(vi)) {
  assert.equal(typeof vietnamese, "string", `${key} must be a string.`);
  assert.ok(vietnamese.trim(), `${key} must not be empty.`);
  assert.equal(typeof en[key], "string", `${key} must be a string in English.`);
  assert.ok(en[key].trim(), `${key} must not be empty in English.`);
  assert.deepEqual(placeholders(en[key]), placeholders(vietnamese), `${key} has mismatched placeholders.`);
}

assert.ok(settingsView.includes("ui_language") && settingsView.includes("setLocale"), "Settings must preview the UI language.");
assert.ok(settingsView.includes("committedLocale"), "Leaving unsaved settings must restore the committed locale.");
assert.ok(page.includes("isUiLanguage(loaded.ui_language)"), "Saved UI language must hydrate at startup.");

console.log("i18n dictionaries: ok");
