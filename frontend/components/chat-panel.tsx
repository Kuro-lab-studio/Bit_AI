"use client";

import { useState, type FormEvent } from "react";

type Message = {
  id: number;
  role: "assistant" | "user";
  text: string;
};

type ChatResponse = {
  reply: string;
  provider: string;
  model: string;
};

const apiBaseUrl = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1"
).replace(/\/+$/, "");

const initialMessages: Message[] = [
  {
    id: 0,
    role: "assistant",
    text: "こんにちは。Bit AI へようこそ。メッセージを送信してお試しください。",
  },
];

export function ChatPanel() {
  const [messages, setMessages] = useState(initialMessages);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || isSending) return;

    const userMessage: Message = {
      id: Date.now(),
      role: "user",
      text,
    };
    const history = messages
      .filter((message) => message.id !== 0)
      .slice(-20)
      .map(({ role, text: content }) => ({ role, content }));

    setMessages((current) => [...current, userMessage]);
    setDraft("");
    setErrorMessage("");
    setIsSending(true);

    try {
      const response = await fetch(`${apiBaseUrl}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
      });
      const payload = (await response.json()) as
        | ChatResponse
        | { detail?: string };

      if (!response.ok) {
        const detail =
          "detail" in payload && typeof payload.detail === "string"
            ? payload.detail
            : "AIサーバーからエラーが返されました。";
        throw new Error(detail);
      }
      if (!("reply" in payload) || typeof payload.reply !== "string") {
        throw new Error("AIサーバーから正しい応答を受け取れませんでした。");
      }

      setMessages((current) => [
        ...current,
        {
          id: Date.now() + 1,
          role: "assistant",
          text: payload.reply,
        },
      ]);
    } catch (error) {
      setErrorMessage(
        error instanceof Error
          ? error.message
          : "AIサーバーに接続できませんでした。",
      );
    } finally {
      setIsSending(false);
    }
  }

  return (
    <main className="chat-shell">
      <header className="chat-header">
        <div className="brand-mark" aria-hidden="true">
          B
        </div>
        <div>
          <h1>Bit AI</h1>
          <p>独自AI 開発プレビュー</p>
        </div>
        <span className="demo-badge">AI接続</span>
      </header>

      <section className="chat-card" aria-label="チャット">
        <div
          className="message-list"
          aria-live="polite"
          aria-label="メッセージ"
        >
          {messages.map((message) => (
            <article
              className={`message message-${message.role}`}
              key={message.id}
            >
              <span className="message-author">
                {message.role === "assistant" ? "Bit AI" : "あなた"}
              </span>
              <p>{message.text}</p>
            </article>
          ))}
          {isSending && <p role="status">回答を生成しています...</p>}
          {errorMessage && <p role="alert">{errorMessage}</p>}
        </div>

        <form className="composer" onSubmit={handleSubmit}>
          <label className="visually-hidden" htmlFor="chat-input">
            メッセージを入力
          </label>
          <textarea
            id="chat-input"
            name="message"
            placeholder="メッセージを入力..."
            rows={1}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                event.currentTarget.form?.requestSubmit();
              }
            }}
          />
          <button
            type="submit"
            disabled={!draft.trim() || isSending}
            aria-label="送信"
          >
            {isSending ? "送信中..." : "送信"}
          </button>
        </form>
        <p className="disclaimer">
          回答はバックエンドで設定されたAIプロバイダーが生成します。APIキーはブラウザーに公開されません。
        </p>
      </section>
    </main>
  );
}
