export type View = "workspace" | "ocr" | "inpaint" | "translate" | "settings";

export const NAV_ITEMS: ReadonlyArray<{
  view: View;
  label: string;
  icon: string;
  group: "pipeline" | "system";
}> = [
  { view: "workspace", label: "Tệp tin", icon: "FolderOpen", group: "pipeline" },
  { view: "ocr", label: "OCR", icon: "ScanText", group: "pipeline" },
  { view: "inpaint", label: "Inpaint", icon: "Wand2", group: "pipeline" },
  { view: "translate", label: "Dịch thuật", icon: "Languages", group: "pipeline" },
  { view: "settings", label: "Cài đặt", icon: "Settings", group: "system" },
] as const;

export const MAIN_NAV_ITEMS = NAV_ITEMS.filter((i) => i.view !== "settings");
export const SETTINGS_NAV_ITEM = NAV_ITEMS.find((i) => i.view === "settings")!;