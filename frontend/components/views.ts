export type View = "projects" | "workspace" | "ocr" | "inpaint" | "translate" | "settings";

export const NAV_ITEMS: ReadonlyArray<{
  view: View;
  labelKey: "nav.projects" | "nav.workspace" | "nav.ocr" | "nav.inpaint" | "nav.translate" | "nav.settings";
  icon: string;
  group: "pipeline" | "system";
}> = [
  { view: "projects", labelKey: "nav.projects", icon: "FolderOpen", group: "system" },
  { view: "workspace", labelKey: "nav.workspace", icon: "FolderOpen", group: "pipeline" },
  { view: "ocr", labelKey: "nav.ocr", icon: "ScanText", group: "pipeline" },
  { view: "inpaint", labelKey: "nav.inpaint", icon: "Wand2", group: "pipeline" },
  { view: "translate", labelKey: "nav.translate", icon: "Languages", group: "pipeline" },
  { view: "settings", labelKey: "nav.settings", icon: "Settings", group: "system" },
] as const;
