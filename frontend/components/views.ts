export type View = "workspace" | "ocr" | "inpaint" | "translate" | "settings";

export const NAV_ITEMS: ReadonlyArray<{ view: View; label: string; icon: string }> = [
  { view: "workspace", label: "Tệp tin", icon: "FolderOpen" },
  { view: "ocr", label: "Quy trình OCR", icon: "ScanText" },
  { view: "inpaint", label: "Trình chỉnh sửa Inpaint", icon: "Paintbrush" },
  { view: "translate", label: "Dịch thuật", icon: "Languages" },
  { view: "settings", label: "Cài đặt", icon: "Settings" },
] as const;

export const MAIN_NAV_ITEMS = NAV_ITEMS.filter((i) => i.view !== "settings");
export const SETTINGS_NAV_ITEM = NAV_ITEMS.find((i) => i.view === "settings")!;