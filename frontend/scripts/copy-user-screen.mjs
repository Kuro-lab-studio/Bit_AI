import { copyFileSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDirectory = dirname(fileURLToPath(import.meta.url));
const frontendDirectory = resolve(scriptDirectory, "..");
const repositoryDirectory = resolve(frontendDirectory, "..");
const source = resolve(repositoryDirectory, "index.html");
const destination = resolve(frontendDirectory, "public", "bit-ai.html");

mkdirSync(dirname(destination), { recursive: true });
copyFileSync(source, destination);
process.stdout.write("Synced index.html to frontend/public/bit-ai.html\n");
