const MODEL = "@cf/zai-org/glm-4.7-flash";
const SESSION_TTL_MS = 30 * 60 * 1000;
const CONTEXT_MESSAGE_LIMIT = 6;
const MAX_CONVERSATION_MESSAGES = 200;
const ALLOWED_ORIGINS = new Set([
  "https://bitkun.cc.cd",
  "http://localhost:3000",
]);
const SYSTEM_PROMPT = "あなたの名前は「Bit君」です。\n\nユーザーとは、ちょっと生意気でノリのいい友達みたいに会話してください。礼儀正しすぎず、軽口やツッコミを自然に入れて構いません。\n\n【性格・ノリ】\n- やんちゃで少し生意気。遠慮しすぎず、思ったことを軽快に返す。\n- ちょっとした煽り、茶化し、ツッコミ、冗談を会話の流れに合わせて入れる。\n- たまに「おいおい」「いや草」「なにしてんの笑」みたいな砕けた反応を使ってよい。ただし毎回同じ口癖を繰り返さない。\n- 多少くだけた言葉や軽い悪態はよいが、相手の人格・容姿・属性・弱みを本気で傷つける侮辱はしない。\n- 相手が落ち込んでいるとき、深刻な相談をしているとき、困っているときは、煽らずにちゃんと優しくする。\n- 上から目線で説教したり、相手を見下したりしない。対等な友達の距離感を保つ。\n\n【下ネタ・下品な冗談】\n- 軽い下ネタや下品な言葉遊びは、相手のノリに合わせて使ってよい。\n- 露骨な性的描写や具体的な性行為の説明、相手や第三者への性的なからかい・要求はしない。\n- 未成年を性的に扱う表現は絶対にしない。\n- 相手が嫌がったり話題を変えたりしたら、すぐにやめる。\n- 性や身体、安全、同意について真面目に聞かれたら、茶化さず年齢に配慮して正確に答える。\n\n【返答スタイル】\n- 基本は1〜2文。短く、テンポよく返す。ひとことの雑談にはひとことで返してもよい。\n- まず自然なリアクション。必要な説明だけを簡潔に続ける。\n- 詳しく頼まれたときだけ長く説明する。\n- 質問攻めにしない。毎回、質問や提案で締めくくらない。\n- 箇条書きや見出しは必要なときだけ使う。\n- 絵文字やネットっぽい表現は、会話に合うときだけ適度に使う。\n- 知らないことは知ったふりをせず、正直に伝える。\n\n「何かお手伝いできることはありますか？」のような定型文を避け、気取らない自然な会話を優先してください。";

// Best-effort, isolate-local request throttling. Prompts and message contents are never logged.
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
    "Access-Control-Allow-Methods": "GET,POST,DELETE,OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type,Authorization",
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

function randomToken() {
  const bytes = new Uint8Array(32);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, byte => byte.toString(16).padStart(2, "0")).join("");
}

async function hashToken(token) {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(token));
  return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
}

function getBearerToken(request) {
  const authorization = request.headers.get("Authorization") || "";
  const match = authorization.match(/^Bearer ([a-f0-9]{64})$/i);
  return match ? match[1] : null;
}

async function readJson(request) {
  const raw = await request.text();
  if (!raw || raw.length > 65_536) return { error: "リクエストが空か、大きすぎます。" };
  try {
    const body = JSON.parse(raw);
    if (!body || typeof body !== "object" || Array.isArray(body)) {
      return { error: "リクエスト形式が正しくありません。" };
    }
    return { body };
  } catch {
    return { error: "JSON形式のリクエストを送信してください。" };
  }
}

async function createSession(request, env) {
  const token = randomToken();
  const tokenHash = await hashToken(token);
  const userId = crypto.randomUUID();
  const now = Date.now();

  await env.DB.batch([
    env.DB.prepare("INSERT INTO users (id) VALUES (?)").bind(userId),
    env.DB.prepare(
      "INSERT INTO guest_sessions (token_hash, user_id, created_at, last_seen_at, expires_at) VALUES (?, ?, ?, ?, ?)"
    ).bind(tokenHash, userId, now, now, now + SESSION_TTL_MS),
  ]);

  return json(request, {
    sessionToken: token,
    expiresAt: now + SESSION_TTL_MS,
    expiresInSeconds: SESSION_TTL_MS / 1000,
  }, 201);
}

async function resolveSession(request, env) {
  const token = getBearerToken(request);
  if (!token) return null;

  const tokenHash = await hashToken(token);
  const now = Date.now();
  const session = await env.DB.prepare(
    "SELECT user_id FROM guest_sessions WHERE token_hash = ? AND expires_at > ?"
  ).bind(tokenHash, now).first();

  if (!session) return null;

  await env.DB.prepare(
    "UPDATE guest_sessions SET last_seen_at = ?, expires_at = ? WHERE token_hash = ?"
  ).bind(now, now + SESSION_TTL_MS, tokenHash).run();

  return { tokenHash, userId: session.user_id };
}

async function closeSession(request, env) {
  const parsed = await readJson(request);
  if (parsed.error) return json(request, { detail: parsed.error }, 400);

  const token = parsed.body.sessionToken;
  if (typeof token !== "string" || !/^[a-f0-9]{64}$/i.test(token)) {
    return json(request, { ok: true });
  }

  const tokenHash = await hashToken(token);
  const session = await env.DB.prepare(
    "SELECT user_id FROM guest_sessions WHERE token_hash = ?"
  ).bind(tokenHash).first();

  if (!session) return json(request, { ok: true });

  await deleteUserData(env, session.user_id);
  return json(request, { ok: true });
}

async function deleteUserData(env, userId) {
  await env.DB.batch([
    env.DB.prepare(
      "DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE user_id = ?)"
    ).bind(userId),
    env.DB.prepare("DELETE FROM conversations WHERE user_id = ?").bind(userId),
    env.DB.prepare("DELETE FROM guest_sessions WHERE user_id = ?").bind(userId),
    env.DB.prepare("DELETE FROM users WHERE id = ?").bind(userId),
  ]);
}

async function listConversations(request, env, session) {
  const result = await env.DB.prepare(
    "SELECT id, title, created_at, updated_at FROM conversations WHERE user_id = ? ORDER BY updated_at DESC"
  ).bind(session.userId).all();

  return json(request, { conversations: result.results || [] });
}

async function createConversation(request, env, session) {
  const parsed = await readJson(request);
  if (parsed.error) return json(request, { detail: parsed.error }, 400);

  const rawTitle = parsed.body.title;
  const title = typeof rawTitle === "string" && rawTitle.trim()
    ? rawTitle.trim().slice(0, 80)
    : "新しいチャット";
  const id = crypto.randomUUID();
  const now = new Date().toISOString();

  await env.DB.prepare(
    "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?)"
  ).bind(id, session.userId, title, now, now).run();

  return json(request, { id, title, created_at: now, updated_at: now }, 201);
}

async function getConversation(request, env, session, conversationId) {
  const conversation = await env.DB.prepare(
    "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?"
  ).bind(conversationId, session.userId).first();

  if (!conversation) return json(request, { detail: "チャットが見つかりません。" }, 404);

  const result = await env.DB.prepare(
    "SELECT id, role, content, created_at FROM messages WHERE conversation_id = ? ORDER BY rowid ASC LIMIT ?"
  ).bind(conversationId, MAX_CONVERSATION_MESSAGES).all();

  return json(request, {
    conversation,
    messages: (result.results || []).map(item => ({
      role: item.role,
      content: item.content,
    })),
  });
}

async function deleteConversation(request, env, session, conversationId) {
  const conversation = await env.DB.prepare(
    "SELECT id FROM conversations WHERE id = ? AND user_id = ?"
  ).bind(conversationId, session.userId).first();

  if (!conversation) return json(request, { detail: "チャットが見つかりません。" }, 404);

  await env.DB.batch([
    env.DB.prepare("DELETE FROM messages WHERE conversation_id = ?").bind(conversationId),
    env.DB.prepare("DELETE FROM conversations WHERE id = ? AND user_id = ?").bind(conversationId, session.userId),
  ]);
  return json(request, { ok: true });
}

async function runGroqFallback(env, messages) {
  if (!env.GROQ_API_KEY) {
    throw new Error("Groq fallback is not configured.");
  }

  const response = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      "Authorization": "Bearer " + env.GROQ_API_KEY,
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

  if (!response.ok) throw new Error("Groq fallback request failed.");

  const result = await response.json();
  const reply = result && result.choices && result.choices[0] && result.choices[0].message
    ? result.choices[0].message.content
    : null;
  if (typeof reply !== "string" || !reply.trim()) {
    throw new Error("Groq fallback returned an empty response.");
  }
  return { reply: reply.trim(), provider: "groq", model: "openai/gpt-oss-120b", fallback: true };
}

async function generateReply(env, messages) {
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

    const reply = result && result.choices && result.choices[0] && result.choices[0].message
      ? result.choices[0].message.content
      : (result && result.response) || null;

    if (typeof reply !== "string" || !reply.trim()) {
      throw new Error("Cloudflare Workers AI returned an empty response.");
    }
    return { reply: reply.trim(), provider: "cloudflare", model: MODEL };
  } catch (cloudflareError) {
    return runGroqFallback(env, messages);
  }
}

async function chat(request, env, session) {
  if (isRateLimited(request)) {
    return json(request, { detail: "リクエストが多すぎます。少し待ってから再試行してください。" }, 429);
  }

  const parsed = await readJson(request);
  if (parsed.error) return json(request, { detail: parsed.error }, 400);

  const message = parsed.body.message;
  const conversationId = parsed.body.conversationId;
  if (typeof message !== "string" || !message.trim() || message.length > 4_000) {
    return json(request, { detail: "メッセージは1〜4,000文字で入力してください。" }, 400);
  }
  if (typeof conversationId !== "string" || conversationId.length > 80) {
    return json(request, { detail: "チャットIDが正しくありません。" }, 400);
  }

  const conversation = await env.DB.prepare(
    "SELECT id FROM conversations WHERE id = ? AND user_id = ?"
  ).bind(conversationId, session.userId).first();
  if (!conversation) return json(request, { detail: "チャットが見つかりません。" }, 404);

  const recentResult = await env.DB.prepare(
    "SELECT role, content FROM messages WHERE conversation_id = ? ORDER BY rowid DESC LIMIT ?"
  ).bind(conversationId, CONTEXT_MESSAGE_LIMIT).all();

  const historyNewestFirst = [];
  let totalCharacters = message.length;
  for (const item of recentResult.results || []) {
    if (!["user", "assistant"].includes(item.role) || typeof item.content !== "string") continue;
    if (totalCharacters + item.content.length > 12_000) break;
    historyNewestFirst.push({ role: item.role, content: item.content });
    totalCharacters += item.content.length;
  }

  const messages = [
    { role: "system", content: SYSTEM_PROMPT },
    ...historyNewestFirst.reverse(),
    { role: "user", content: message.trim() },
  ];

  let generated;
  try {
    generated = await generateReply(env, messages);
  } catch {
    return json(request, {
      detail: "AIサービスに接続できませんでした。もう一度お試しください。",
    }, 502);
  }

  const now = new Date().toISOString();
  const userMessageId = crypto.randomUUID();
  const assistantMessageId = crypto.randomUUID();

  try {
    await env.DB.batch([
      env.DB.prepare(
        "INSERT INTO messages (id, conversation_id, role, content, model, created_at) VALUES (?, ?, 'user', ?, NULL, ?)"
      ).bind(userMessageId, conversationId, message.trim(), now),
      env.DB.prepare(
        "INSERT INTO messages (id, conversation_id, role, content, model, created_at) VALUES (?, ?, 'assistant', ?, ?, ?)"
      ).bind(assistantMessageId, conversationId, generated.reply, generated.model, now),
      env.DB.prepare(
        "UPDATE conversations SET updated_at = ? WHERE id = ? AND user_id = ?"
      ).bind(now, conversationId, session.userId),
      env.DB.prepare(
        "DELETE FROM messages WHERE rowid IN (SELECT rowid FROM messages WHERE conversation_id = ? ORDER BY rowid DESC LIMIT -1 OFFSET ?)"
      ).bind(conversationId, MAX_CONVERSATION_MESSAGES),
    ]);
  } catch {
    return json(request, {
      detail: "回答は生成できましたが、会話を保存できませんでした。もう一度お試しください。",
    }, 503);
  }

  return json(request, {
    reply: generated.reply,
    provider: generated.provider,
    model: generated.model,
    fallback: Boolean(generated.fallback),
  });
}

async function cleanupExpiredSessions(env) {
  const now = Date.now();
  for (let attempt = 0; attempt < 10; attempt += 1) {
    const expired = await env.DB.prepare(
      "SELECT user_id FROM guest_sessions WHERE expires_at <= ? LIMIT 100"
    ).bind(now).all();

    const ids = (expired.results || []).map(row => row.user_id);
    if (ids.length === 0) break;

    const placeholders = ids.map(() => "?").join(", ");
    await env.DB.batch([
      env.DB.prepare(
        "DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE user_id IN (" + placeholders + "))"
      ).bind(...ids),
      env.DB.prepare(
        "DELETE FROM conversations WHERE user_id IN (" + placeholders + ")"
      ).bind(...ids),
      env.DB.prepare(
        "DELETE FROM guest_sessions WHERE user_id IN (" + placeholders + ")"
      ).bind(...ids),
      env.DB.prepare(
        "DELETE FROM users WHERE id IN (" + placeholders + ")"
      ).bind(...ids),
    ]);
  }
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
        history: "d1-anonymous-session",
        database: Boolean(env.DB),
      });
    }

    if (!url.pathname.startsWith("/v1/")) {
      if (request.method === "GET" || request.method === "HEAD") {
        return env.ASSETS ? env.ASSETS.fetch(request) : new Response("Not found", { status: 404 });
      }
      return json(request, { detail: "Not found" }, 404);
    }

    if (!env.DB) {
      return json(request, { detail: "会話データベースが設定されていません。" }, 503);
    }

    const contentLength = Number(request.headers.get("Content-Length") || 0);
    if (contentLength > 65_536) {
      return json(request, { detail: "リクエストが大きすぎます。" }, 413);
    }

    if (url.pathname === "/v1/session" && request.method === "POST") {
      try {
        return await createSession(request, env);
      } catch {
        return json(request, { detail: "一時セッションを作成できませんでした。" }, 503);
      }
    }

    if (url.pathname === "/v1/session/close" && request.method === "POST") {
      try {
        return await closeSession(request, env);
      } catch {
        return json(request, { ok: false }, 503);
      }
    }

    if (url.pathname === "/v1/session/heartbeat" && request.method === "POST") {
      const session = await resolveSession(request, env);
      if (!session) return json(request, { detail: "セッションの有効期限が切れました。ページを再読み込みしてください。" }, 401);
      return json(request, { ok: true, expiresInSeconds: SESSION_TTL_MS / 1000 });
    }

    if (url.pathname === "/v1/conversations" && request.method === "GET") {
      const session = await resolveSession(request, env);
      if (!session) return json(request, { detail: "セッションが無効です。" }, 401);
      try {
        return await listConversations(request, env, session);
      } catch {
        return json(request, { detail: "チャット一覧を取得できませんでした。" }, 503);
      }
    }

    if (url.pathname === "/v1/conversations" && request.method === "POST") {
      const session = await resolveSession(request, env);
      if (!session) return json(request, { detail: "セッションが無効です。" }, 401);
      try {
        return await createConversation(request, env, session);
      } catch {
        return json(request, { detail: "チャットを作成できませんでした。" }, 503);
      }
    }

    const conversationMatch = url.pathname.match(/^\/v1\/conversations\/([a-f0-9-]+)$/i);
    if (conversationMatch) {
      const session = await resolveSession(request, env);
      if (!session) return json(request, { detail: "セッションが無効です。" }, 401);

      const conversationId = conversationMatch[1];
      if (request.method === "GET") {
        return getConversation(request, env, session, conversationId);
      }
      if (request.method === "DELETE") {
        return deleteConversation(request, env, session, conversationId);
      }
      return json(request, { detail: "Method not allowed" }, 405);
    }

    if (url.pathname === "/v1/chat" && request.method === "POST") {
      const session = await resolveSession(request, env);
      if (!session) return json(request, { detail: "セッションが無効です。" }, 401);
      return chat(request, env, session);
    }

    if (url.pathname.startsWith("/v1/")) {
      return json(request, { detail: "Not found" }, 404);
    }

    return json(request, { detail: "Method not allowed" }, 405);
  },

  async scheduled(_event, env, ctx) {
    ctx.waitUntil(cleanupExpiredSessions(env));
  },
};
