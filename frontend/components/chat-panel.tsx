"use client";

import { useState, type FormEvent } from "react";

type Message = {
  id: number;
  role: "assistant" | "user";
  text: string;
};

const initialMessages: Message[] = [
  {
    id: 0,
    role: "assistant",
    text: "こんにちは。Bit AI の開発プレビューです。メッセージを送信してお試しください。",
  },
];

export function ChatPanel() {
  const [messages, setMessages] = useState(initialMessages);
  const [draft, setDraft] = useState("");

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = draft.trim();
    if (!text) return;

    const userMessage: Message = {
      id: Date.now(),
      role: "user",
      text,
    };
    const assistantMessage: Message = {
      id: userMessage.id + 1,
      role: "assistant",
      text: `「${text}」を受け取りました。現在は画面確認用のダミー応答です。`,
    };
    setMessages((current) => [...current, userMessage, assistantMessage]);
    setDraft("");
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
        <span className="demo-badge">デモ</span>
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
          <button type="submit" disabled={!draft.trim()} aria-label="送信">
            送信
          </button>
        </form>
        <p className="disclaimer">
          デモ応答です。外部AIサービスには接続していません。
        </p>
      </section>
    </main>
  );
}
