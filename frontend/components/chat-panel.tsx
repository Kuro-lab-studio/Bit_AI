"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";

type Message = {
  role: "assistant" | "user";
  text: string;
};

type Chat = {
  id: number;
  title: string;
  messages: Message[];
};

type ChatResponse = {
  reply: string;
  provider: string;
  model: string;
};

const apiBaseUrl = (
  process.env.NEXT_PUBLIC_API_URL || "https://bitkun.cc.cd/v1"
).replace(/\/+$/, "");

export function ChatPanel() {
  const [chats, setChats] = useState<Chat[]>([]);
  const [currentChatId, setCurrentChatId] = useState<number | null>(null);
  const [draft, setDraft] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [errorMessage, setErrorMessage] = useState("");
  const [sideOpen, setSideOpen] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    // Remove chat history saved by older versions of the app.
    try {
      window.localStorage.removeItem("bitai-chats");
    } catch {
      // Storage may be unavailable; chat history is never persisted here.
    }
  }, []);

  useEffect(() => {
    function clearTemporarySession() {
      abortRef.current?.abort();
      abortRef.current = null;
      setChats([]);
      setCurrentChatId(null);
      setDraft("");
      setErrorMessage("");
      setIsSending(false);
    }

    window.addEventListener("pagehide", clearTemporarySession);
    return () => window.removeEventListener("pagehide", clearTemporarySession);
  }, []);

  const currentChat = chats.find((chat) => chat.id === currentChatId) || null;
  const messages = currentChat?.messages || [];

  function saveChat(chatId: number, nextMessages: Message[]) {
    setChats((current) =>
      current.map((chat) =>
        chat.id === chatId ? { ...chat, messages: nextMessages } : chat,
      ),
    );
  }

  function newChat() {
    abortRef.current?.abort();
    setCurrentChatId(null);
    setErrorMessage("");
    setSideOpen(false);
    setTimeout(() => textareaRef.current?.focus(), 0);
  }

  function deleteChat(chatId: number) {
    if (chatId === currentChatId) {
      abortRef.current?.abort();
      setCurrentChatId(null);
    }
    setChats((current) => current.filter((chat) => chat.id !== chatId));
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || isSending) return;

    let chat = currentChat;
    if (!chat) {
      chat = {
        id: Date.now(),
        title: text.slice(0, 24),
        messages: [],
      };
      setChats((current) => [chat as Chat, ...current]);
      setCurrentChatId(chat.id);
    }

    const chatId = chat.id;
    const nextMessages = [...chat.messages, { role: "user" as const, text }];
    saveChat(chatId, nextMessages);
    setDraft("");
    setErrorMessage("");
    setIsSending(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const history = nextMessages.slice(-20).slice(0, -1).map((message) => ({
        role: message.role,
        content: message.text,
      }));
      const response = await fetch(`${apiBaseUrl}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, history }),
        signal: controller.signal,
      });
      const payload = (await response.json()) as
        | ChatResponse
        | { detail?: string };

      if (!response.ok) {
        throw new Error(
          "detail" in payload && typeof payload.detail === "string"
            ? payload.detail
            : "AIサーバーからエラーが返されました。",
        );
      }
      if (!("reply" in payload) || typeof payload.reply !== "string") {
        throw new Error("AIサーバーから正しい応答を受け取れませんでした。");
      }

      saveChat(chatId, [
        ...nextMessages,
        { role: "assistant", text: payload.reply },
      ]);
    } catch (error) {
      if (controller.signal.aborted) {
        setErrorMessage("回答の生成を停止しました。");
      } else {
        setErrorMessage(
          error instanceof Error
            ? error.message
            : "AIサーバーに接続できませんでした。",
        );
      }
    } finally {
      abortRef.current = null;
      setIsSending(false);
    }
  }

  function stopReply() {
    abortRef.current?.abort();
  }

  return (
    <div className="app-shell" onClick={() => sideOpen && setSideOpen(false)}>
      <aside
        className={`history-sidebar ${sideOpen ? "open" : ""}`}
        onClick={(event) => event.stopPropagation()}
      >
        <button className="new-chat" type="button" onClick={newChat}>
          ＋ 新しいチャット
        </button>
        <small>履歴</small>
        <div className="chat-list">
          {chats.map((chat) => (
            <div
              className={`chat-item ${chat.id === currentChatId ? "on" : ""}`}
              key={chat.id}
            >
              <button
                type="button"
                onClick={() => {
                  setCurrentChatId(chat.id);
                  setErrorMessage("");
                  setSideOpen(false);
                }}
              >
                {chat.title}
              </button>
              <button
                type="button"
                className="delete-chat"
                aria-label="削除"
                onClick={() => deleteChat(chat.id)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
      </aside>

      <div className="main-pane">
        <div className="playground" aria-hidden="true">
          <span className="blocks" />
          <span className="cloud" />
          <span className="trunk" />
          <span className="leaves" />
          <span className="deck" />
          <span className="crate" />
          <span className="mascot">🐼</span>
          <span className="friend friend-cat">🐱</span>
          <span className="friend friend-rabbit">🐰</span>
        </div>

        <header className="chat-header">
          <h1>Bit Ai</h1>
          <button
            id="menu"
            type="button"
            aria-label="履歴を開く"
            onClick={(event) => {
              event.stopPropagation();
              setSideOpen((open) => !open);
            }}
          >
            履歴
          </button>
        </header>

        <main id="main" className={messages.length ? "chatting" : "empty"}>
          {messages.length === 0 && (
            <div className="welcome">
              <span className="welcome-mascot" aria-hidden="true">🐼</span>
              <h2>今日は何をしましょうか？</h2>
            </div>
          )}
          <div className="message-log" aria-live="polite" aria-label="メッセージ">
            {messages.map((message, index) => (
              <div
                className={`message ${message.role}`}
                key={`${message.role}-${index}`}
              >
                {message.text}
              </div>
            ))}
            {isSending && (
              <div className="message assistant waiting" role="status">
                考えています…
              </div>
            )}
            {errorMessage && (
              <p className="chat-error" role="alert">{errorMessage}</p>
            )}
          </div>

          <form
            className="composer"
            onSubmit={isSending ? (event) => event.preventDefault() : handleSubmit}
          >
            <textarea
              ref={textareaRef}
              id="chat-input"
              name="message"
              rows={1}
              placeholder="質問を入力"
              aria-label="メッセージを入力"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              onKeyDown={(event) => {
                if (
                  event.key === "Enter" &&
                  !event.shiftKey &&
                  !event.nativeEvent.isComposing
                ) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
            />
            {isSending ? (
              <button type="button" id="send" aria-label="停止" onClick={stopReply}>
                停止
              </button>
            ) : (
              <button
                type="submit"
                id="send"
                aria-label="送信"
                disabled={!draft.trim()}
              >
                ↑
              </button>
            )}
          </form>
        </main>

        <footer>会話履歴はこの画面を開いている間だけ保持され、画面を閉じると消えます。AIの回答は間違うことがあります。</footer>
      </div>
    </div>
  );
}
