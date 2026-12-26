const MODEL = "@cf/zai-org/glm-4.7-flash";
const ALLOWED_ORIGINS = new Set([
  "https://bitkun.cc.cd",
  "http://localhost:3000",
]);

// Best-effort, isolate-local request throttling. No message content or user profile is stored.
const requestWindows = new Map();
const REQUEST_LIMIT = 20;
const WINDOW_MS = 60_000;

const home = `<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#101827">
  <title>Bit Ai</title>
  <style>
    body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0b1120;color:#f4f7fb;font-family:system-ui,sans-serif;padding:24px}
    main{max-width:620px;padding:36px;border:1px solid #314761;border-radius:20px;background:#101827}
    h1{font-size:42px;margin:0 0 14px}p{line-height:1.8;color:#b8c6db}
    a{color:#9cc3ff}
  </style>
</head>
<body>
  <main>
    <h1>Bit Ai</h1>
    <p>チャットAPIは稼働しています。会話履歴は画面を閉じると消える一時セッション方式です。</p>
    <p><a href="/health">API health</a></p>
  </main>
</body>
</html>`;

function headersFor(request) {
  const origin = request.headers.get("Origin");
  const headers = new Headers({
    "Content-Type": "application/json; charset=utf-8",
    "Cache-Control": "no-store, max-age=0",
    "Pragma": "no-cache",
    "X-Content-Type-Options": "nosniff",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Max-Age": "86400",
    "Vary": "Origin",
  });
  if (origin && ALLOWED_ORIGINS.has(origin)) {
    headers.set("Access-Control-Allow-Origin", origin);
  } else {
    headers.set("Access-Control-Allow-Origin", "https://bitkun.cc.cd");
  }
  return headers;
}

function json(request, data, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: headersFor(request),
  });
}

function isAllowedOrigin(request) {
  const origin = request.headers.get("Origin");
  return !origin || ALLOWED_ORIGINS.has(origin);
}

function isRateLimited(request) {
  const key = request.headers.get("CF-Connecting-IP") || "unknown";
  const now = Date.now();
  const current = requestWindows.get(key);

  if (!current || now - current.startedAt >= WINDOW_MS) {
    requestWindows.set(key, { startedAt: now, count: 1 });
  } else if (current.count >= REQUEST_LIMIT) {
    return true;
  } else {
    current.count += 1;
  }

  if (requestWindows.size > 2_000) {
    for (const [ip, bucket] of requestWindows) {
      if (now - bucket.startedAt >= WINDOW_MS) requestWindows.delete(ip);
    }
  }
  return false;
}

function validateChatBody(body) {
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return { error: "リクエスト形式が正しくありません。" };
  }

  const message = body.message;
  const history = body.history ?? [];
  if (typeof message !== "string" || !message.trim() || message.length > 4_000) {
    return { error: "メッセージは1〜4,000文字で入力してください。" };
  }
  if (!Array.isArray(history) || history.length > 20) {
    return { error: "会話履歴は20件以内にしてください。" };
  }

  let totalCharacters = message.length;
  for (const item of history) {
    if (
      !item ||
      typeof item !== "object" ||
      !["user", "assistant"].includes(item.role) ||
      typeof item.content !== "string" ||
      !item.content.trim() ||
      item.content.length > 4_000
    ) {
      return { error: "会話履歴の形式が正しくありません。" };
    }
    totalCharacters += item.content.length;
  }
  if (totalCharacters > 12_000) {
    return { error: "会話全体は12,000文字以内にしてください。" };
  }

  return { message: message.trim(), history };
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (!isAllowedOrigin(request)) {
      return json(request, { detail: "この接続元からのアクセスは許可されていません。" }, 403);
    }

    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: headersFor(request) });
    }

    if (url.pathname === "/" && request.method === "GET") {
      return new Response(home, {
        headers: {
          "Content-Type": "text/html; charset=utf-8",
          "Cache-Control": "no-store, max-age=0",
          "X-Content-Type-Options": "nosniff",
        },
      });
    }

    if (url.pathname === "/health" && request.method === "GET") {
      return json(request, {
        ok: true,
        service: "kuro-ai-chat-api",
        provider: "cloudflare",
        history: "ephemeral",
      });
    }

    if (url.pathname !== "/v1/chat" || request.method !== "POST") {
      return json(request, { detail: "Not found" }, 404);
    }

    const contentLength = Number(request.headers.get("Content-Length") || 0);
    if (contentLength > 65_536) {
      return json(request, { detail: "リクエストが大きすぎます。" }, 413);
    }

    if (isRateLimited(request)) {
      return json(request, { detail: "リクエストが多すぎます。少し待ってから再試行してください。" }, 429);
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return json(request, { detail: "JSON形式のリクエストを送信してください。" }, 400);
    }

    const validated = validateChatBody(body);
    if (validated.error) {
      return json(request, { detail: validated.error }, 400);
    }

    const messages = [
      {
        role: "system",
        content: "あなたはBit aiです。日本語を中心に、正確で分かりやすく、丁寧に回答してください。分からないことは推測で断定せず、分からないと伝えてください。",
      },
      ...validated.history,
      { role: "user", content: validated.message },
    ];

    try {
      const result = await env.AI.run(MODEL, {
        messages,
        max_completion_tokens: 1_024,
        temperature: 0.7,
        stream: false,
        store: false,
        chat_template_kwargs: {
          enable_thinking: false,
          clear_thinking: true,
        },
      });

      const reply =
        result?.choices?.[0]?.message?.content ??
        result?.response ??
        null;
      if (typeof reply !== "string" || !reply.trim()) {
        return json(request, { detail: "AIから空の応答が返されました。" }, 502);
      }

      return json(request, {
        reply: reply.trim(),
        provider: "cloudflare",
        model: MODEL,
      });
    } catch {
      // Do not log request bodies, conversation text, or personal information.
      return json(request, { detail: "AIサービスに接続できませんでした。もう一度お試しください。" }, 502);
    }
  },
};
