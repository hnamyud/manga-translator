export type View = "workspace" | "ocr" | "inpaint" | "translate" | "settings";

export const NAV_ITEMS: ReadonlyArray<{ view: View; label: string; icon: string }> = [
  { view: "workspace", label: "Tệp tin", icon: "FolderOpen" },
  { view: "ocr", label: "Quy trình OCR", icon: "ScanText" },
  { view: "inpaint", label: "Trình chỉnh sửa Inpaint", icon: "Paintbrush" },
  { view: "translate", label: "Dịch thuật", icon: "Languages" },
  { view: "settings", label: "Cài đặt", icon: "Settings" },
] as const;