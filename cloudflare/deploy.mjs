import { createHash } from "node:crypto";
import { readdir, readFile } from "node:fs/promises";
import { extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("..", import.meta.url)));
const WORKER_DIR = join(ROOT, "cloudflare");
const ASSETS_DIR = join(ROOT, "dist");
const WORKER_NAME = "kuro-ai-chat-api";
const DATABASE_ID = "7aa35e2d-7470-44b9-86cc-d62b504d5de2";
const COMPATIBILITY_DATE = "2026-12-26";
const API_BASE = "https://api.cloudflare.com/client/v4";

const accountId = process.env.CLOUDFLARE_ACCOUNT_ID;
const apiToken = process.env.CLOUDFLARE_API_TOKEN;

if (!accountId || !/^[a-f0-9]{32}$/i.test(accountId)) {
  throw new Error("CLOUDFLARE_ACCOUNT_ID is missing or invalid.");
}
if (!apiToken) {
  throw new Error("CLOUDFLARE_API_TOKEN is missing.");
}

function formatApiError(payload, response) {
  const details = Array.isArray(payload?.errors)
    ? payload.errors.map((item) => item.message || JSON.stringify(item)).join("; ")
    : "";
  return details || payload?.message || response.statusText || "Unknown Cloudflare API error";
}

async function apiRequest(path, { method = "GET", body, token = apiToken, headers = {} } = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      ...headers,
    },
    ...(body === undefined ? {} : { body }),
  });

  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch {
    throw new Error(`Cloudflare API returned non-JSON data for ${method} ${path} (HTTP ${response.status}).`);
  }

  if (!response.ok || payload.success === false) {
    throw new Error(`Cloudflare API ${method} ${path} failed (HTTP ${response.status}): ${formatApiError(payload, response)}`);
  }
  return payload;
}

function contentTypeFor(filePath) {
  const extension = extname(filePath).toLowerCase();
  const types = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
  };
  return types[extension] || "application/octet-stream";
}

async function listFiles(directory) {
  const result = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const fullPath = join(directory, entry.name);
    if (entry.isDirectory()) {
      result.push(...await listFiles(fullPath));
    } else if (entry.isFile()) {
      result.push(fullPath);
    } else {
      throw new Error(`Unsupported asset entry: ${fullPath}`);
    }
  }
  return result;
}

async function createAssetManifest() {
  const paths = await listFiles(ASSETS_DIR);
  if (paths.length === 0) {
    throw new Error("The dist directory contains no static assets.");
  }

  const manifest = {};
  const filesByHash = new Map();

  for (const filePath of paths) {
    const bytes = await readFile(filePath);
    const relativePath = relative(ASSETS_DIR, filePath).split("\\").join("/");
    const extension = extname(relativePath).replace(/^\./, "");
    const base64 = bytes.toString("base64");
    // Cloudflare accepts this 32-character SHA-256 digest for the manifest.
    const hash = createHash("sha256")
      .update(base64 + extension)
      .digest("hex")
      .slice(0, 32);

    manifest[`/${relativePath}`] = { hash, size: bytes.length };
    filesByHash.set(hash, {
      base64,
      fileName: relativePath.split("/").at(-1),
      mimeType: contentTypeFor(filePath),
    });
  }

  return { manifest, filesByHash };
}

async function uploadAssets(manifest, filesByHash) {
  const sessionPath = `/accounts/${accountId}/workers/scripts/${WORKER_NAME}/assets-upload-session`;
  const session = await apiRequest(sessionPath, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ manifest }),
  });

  const uploadJwt = session.result?.jwt;
  const buckets = session.result?.buckets;
  if (!uploadJwt || !Array.isArray(buckets)) {
    throw new Error("Cloudflare did not return a valid static asset upload session.");
  }

  // When every asset is already present, the session JWT is also the completion JWT.
  if (buckets.length === 0) {
    console.log("Static assets are unchanged; reusing the existing asset bundle.");
    return uploadJwt;
  }

  let completionJwt;
  for (let index = 0; index < buckets.length; index += 1) {
    const form = new FormData();
    for (const hash of buckets[index]) {
      const file = filesByHash.get(hash);
      if (!file) {
        throw new Error(`Cloudflare requested an unknown asset hash: ${hash}`);
      }
      // The API expects base64-encoded bytes; the part MIME type controls the served Content-Type.
      form.append(hash, new Blob([file.base64], { type: file.mimeType }), file.fileName);
    }

    const uploaded = await apiRequest(
      `/accounts/${accountId}/workers/assets/upload?base64=true`,
      { method: "POST", token: uploadJwt, body: form },
    );

    if (uploaded.result?.jwt) {
      completionJwt = uploaded.result.jwt;
    }
    console.log(`Uploaded static asset batch ${index + 1}/${buckets.length}.`);
  }

  if (!completionJwt) {
    throw new Error("Cloudflare did not return the asset completion token.");
  }
  return completionJwt;
}

async function uploadWorkerVersion(assetJwt) {
  const workerBytes = await readFile(join(WORKER_DIR, "worker.js"));
  const routingBytes = await readFile(join(WORKER_DIR, "mode-routing.mjs"));

  const metadata = {
    main_module: "worker.js",
    compatibility_date: COMPATIBILITY_DATE,
    compatibility_flags: [],
    usage_model: "standard",
    assets: {
      jwt: assetJwt,
      config: {
        html_handling: "auto-trailing-slash",
        run_worker_first: true,
      },
    },
    bindings: [
      { name: "AI", type: "ai" },
      { name: "DB", type: "d1", database_id: DATABASE_ID },
      { name: "ASSETS", type: "assets" },
    ],
    // Keep existing secret bindings (including GROQ_API_KEY) without exposing their values.
    keep_bindings: ["secret_text"],
    annotations: {
      "workers/message": `GitHub Actions deploy ${(process.env.GITHUB_SHA || "manual").slice(0, 12)}`,
      "workers/tag": (process.env.GITHUB_SHA || "manual").slice(0, 40),
    },
  };

  const form = new FormData();
  form.append("metadata", new Blob([JSON.stringify(metadata)], { type: "application/json" }));
  form.append("files", new Blob([workerBytes], { type: "application/javascript+module" }), "worker.js");
  form.append("files", new Blob([routingBytes], { type: "application/javascript+module" }), "mode-routing.mjs");

  const path = `/accounts/${accountId}/workers/scripts/${WORKER_NAME}/versions`;
  const uploaded = await apiRequest(path, { method: "POST", body: form });
  const versionId = uploaded.result?.id;
  if (!versionId) {
    throw new Error("Cloudflare did not return the new Worker version ID.");
  }
  console.log(`Created Worker version ${versionId}.`);
  return versionId;
}

async function deployVersion(versionId) {
  const path = `/accounts/${accountId}/workers/scripts/${WORKER_NAME}/deployments`;
  const deployment = await apiRequest(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      strategy: "percentage",
      versions: [{ version_id: versionId, percentage: 100 }],
      annotations: {
        "workers/message": `Automated GitHub deployment ${(process.env.GITHUB_SHA || "manual").slice(0, 12)}`,
      },
    }),
  });

  if (!deployment.result?.id) {
    throw new Error("Cloudflare did not confirm the Worker deployment.");
  }
  console.log(`Deployment ${deployment.result.id} now serves 100% of traffic.`);
}

async function verifyProduction() {
  const response = await fetch("https://bitkun.cc.cd/health", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Production health check failed with HTTP ${response.status}.`);
  }
  const health = await response.json();
  if (health?.ok !== true || health?.service !== WORKER_NAME) {
    throw new Error("Production health check returned an unexpected response.");
  }
  console.log("Production health check passed: https://bitkun.cc.cd/health");
}

async function main() {
  console.log(`Preparing deployment for ${WORKER_NAME}.`);
  const { manifest, filesByHash } = await createAssetManifest();
  console.log(`Prepared ${Object.keys(manifest).length} static asset(s).`);

  const assetJwt = await uploadAssets(manifest, filesByHash);
  const versionId = await uploadWorkerVersion(assetJwt);
  await deployVersion(versionId);
  await verifyProduction();
  console.log("Cloudflare deployment completed successfully.");
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});
