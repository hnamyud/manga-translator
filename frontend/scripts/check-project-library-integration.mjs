import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (name) => readFileSync(new URL(name, import.meta.url), "utf8");
const page = read("../app/page.tsx");
const shell = read("../components/app-shell.tsx");
const library = read("../components/project-library.tsx");
const api = read("../lib/api-client.ts");

assert.ok(page.includes('useState<View>("projects")'), "Library must be the initial view after refresh.");
assert.ok(page.includes("await openProject(path)"), "Opening must go through the project API.");
assert.ok(page.includes("setFolderPath(project.folder_path)"), "Workspace must use the canonical source path.");
assert.ok(page.includes("job.resetResultsForTarget(targetLanguage)"), "Project switching must invalidate old hydration.");
assert.ok(page.includes("if (job.running || openingProject) return;"), "Running jobs must block project switching.");
assert.ok(shell.includes("hasProject") && shell.includes("jobRunning"), "Navigation must gate pipeline tabs and Library.");
assert.ok(library.includes("source_available") && library.includes("pickMangaFolder"), "Library must display offline projects and allow folder picking.");
assert.ok(api.includes('"/api/projects"') && api.includes('"/api/projects/open"'), "Project API must be wired.");
console.log("project library integration: ok");
