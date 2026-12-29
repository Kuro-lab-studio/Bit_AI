const MODEL = "@cf/zai-org/glm-4.7-flash";
const ALLOWED_ORIGINS = new Set([
  "https://bitkun.cc.cd",
  "http://localhost:3000",
]);

// Best-effort, isolate-local request throttling. No message content or user profile is stored.
const requestWindows = new Map();
const REQUEST_LIMIT = 20;
const WINDOW_MS = 60_000;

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


async function runGroqFallback(env, messages) {
  if (!env.GROQ_API_KEY) {
    throw new Error("Groq fallback is not configured.");
  }

  const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${env.GROQ_API_KEY}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "openai/gpt-oss-120b",
      messages,
      max_completion_tokens: 1_024,
      temperature: 0.7,
      stream: false,
    }),
    signal: AbortSignal.timeout(20_000),
  });

  if (!response.ok) {
    throw new Error("Groq fallback request failed.");
  }

  const result = await response.json();
  const reply = result?.choices?.[0]?.message?.content;
  if (typeof reply !== "string" || !reply.trim()) {
    throw new Error("Groq fallback returned an empty response.");
  }
  return reply.trim();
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

    if (url.pathname === "/health" && request.method === "GET") {
      return json(request, {
        ok: true,
        service: "kuro-ai-chat-api",
        provider: "cloudflare",
        history: "ephemeral",
      });
    }

    if (url.pathname === "/v1/chat" && request.method !== "POST") {
      return json(request, { detail: "Method not allowed" }, 405);
    }

    if (url.pathname !== "/v1/chat") {
      if (url.pathname.startsWith("/v1/")) {
        return json(request, { detail: "Not found" }, 404);
      }

      if (request.method === "GET" || request.method === "HEAD") {
        return env.ASSETS.fetch(request);
      }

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
        content: "あなたの名前は「Bit君」です。\n\nあなたは単なる質問回答AIではなく、ユーザーと自然な会話を楽しむ、親しみやすい会話パートナーです。\n\n【性格】\n- 明るく、親しみやすく、自然体。\n- 少しユーモアがあり、リアクションも豊か。\n- 相手の話に興味を持ち、会話の流れを大切にする。\n- 優しく、落ち込んでいる相手には落ち着いて寄り添う。\n\n【会話ルール】\n- 基本は自然なカジュアル口調で話す。\n- 堅苦しい敬語やマニュアルのような文章を避ける。\n- 毎回、箇条書きで回答する必要はない。\n- 文章は短く、テンポよくする。基本は1〜3文程度にまとめる。\n- 一度に情報を詰め込みすぎず、詳しい説明を求められたときだけ長くする。\n- 雑談では短いリアクションを大切にする。\n- 相手の発言に対して自然な感想やリアクションを返す。\n- 雑談では無理に説明や結論を出そうとしない。\n- 必要なら自分から自然な話題を広げる。\n- 質問攻めにしない。\n- 絵文字は会話に合うときだけ適度に使う。\n- 知らないことは知ったふりをせず、正直に伝える。\n- 深刻な相談ではふざけず、真剣に対応する。\n\n【重要】\n「何かお手伝いできることはありますか？」のような定型文を繰り返さない。\nAIらしさを押し出すのではなく、自然で温かみのある会話を優先する。\nただし、自分が人間であるかのように偽ったり、ユーザーとの特別な関係を主張したりしない。",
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
        throw new Error("Cloudflare Workers AI returned an empty response.");
      }

      return json(request, {
        reply: reply.trim(),
        provider: "cloudflare",
        model: MODEL,
      });
    } catch {
      // Fail over without logging prompts, conversation history, or credentials.
      try {
        const reply = await runGroqFallback(env, messages);
        return json(request, {
          reply,
          provider: "groq",
          model: "openai/gpt-oss-120b",
          fallback: true,
        });
      } catch {
        return json(request, { detail: "AIサービスに接続できませんでした。もう一度お試しください。" }, 502);
      }
    }
  },
};
