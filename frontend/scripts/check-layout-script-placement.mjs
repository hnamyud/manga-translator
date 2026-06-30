import { readFileSync } from "node:fs";

const layout = readFileSync(new URL("../app/layout.tsx", import.meta.url), "utf8");

const htmlStart = layout.indexOf("<html");
const bodyStart = layout.indexOf("<body", htmlStart);
const scriptStart = layout.indexOf("<Script", htmlStart);

if (htmlStart === -1 || bodyStart === -1) {
  throw new Error("Root layout must render <html> and <body>.");
}

if (scriptStart !== -1 && scriptStart < bodyStart) {
  throw new Error("Root layout must not render <Script> as a direct <html> child before <body>.");
}
