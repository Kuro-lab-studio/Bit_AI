import { readFile } from "node:fs/promises";
import vm from "node:vm";

const html = await readFile(new URL("../index.html", import.meta.url), "utf8");
const scripts = [...html.matchAll(/<script\\b[^>]*>([\\s\\S]*?)<\\/script>/gi)];

if (scripts.length === 0) {
  throw new Error("No inline script was found in the main chat page.");
}

for (const [, source] of scripts) {
  new vm.Script(source, { filename: "index.html:inline-script" });
}

console.log(`Checked ${scripts.length} inline script(s) in index.html.`);
