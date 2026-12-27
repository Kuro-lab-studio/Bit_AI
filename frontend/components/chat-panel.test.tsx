import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ChatPanel } from "./chat-panel";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ChatPanel", () => {
  it("sends a message to the backend and displays the AI response", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        reply: "バックエンドからの回答です。",
        provider: "groq",
        model: "test-model",
      }),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ChatPanel />);
    fireEvent.change(screen.getByLabelText("メッセージを入力"), {
      target: { value: "こんにちは" },
    });
    fireEvent.click(screen.getByRole("button", { name: "送信" }));

    expect(
      await screen.findByText("バックエンドからの回答です。"),
    ).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/\/api\/v1\/chat$/),
      expect.objectContaining({
        method: "POST",
        headers: { "Content-Type": "application/json" },
      }),
    );
    const requestOptions = fetchMock.mock.calls[0][1];
    expect(JSON.parse(requestOptions.body)).toEqual({
      message: "こんにちは",
      history: [],
    });
  });

  it("shows a server error instead of a fabricated AI response", async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: false,
      json: async () => ({ detail: "AI provider is not configured." }),
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<ChatPanel />);
    fireEvent.change(screen.getByLabelText("メッセージを入力"), {
      target: { value: "こんにちは" },
    });
    fireEvent.click(screen.getByRole("button", { name: "送信" }));

    expect(
      await screen.findByRole("alert"),
    ).toHaveTextContent("AI provider is not configured.");
  });
  it("keeps chat history only in memory and clears it when the page is closed", async () => {
    window.localStorage.clear();
    window.localStorage.setItem(
      "bitai-chats",
      JSON.stringify([{ id: 1, title: "旧履歴", messages: [{ role: "user", text: "旧データ" }] }]),
    );
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({
          reply: "一時的な回答です。",
          provider: "cloudflare",
          model: "@cf/zai-org/glm-4.7-flash",
        }),
      }),
    );

    render(<ChatPanel />);
    fireEvent.change(screen.getByLabelText("メッセージを入力"), {
      target: { value: "この会話は一時データです" },
    });
    fireEvent.click(screen.getByRole("button", { name: "送信" }));

    expect(await screen.findByText("一時的な回答です。")).toBeInTheDocument();
    expect(window.localStorage.getItem("bitai-chats")).toBeNull();

    fireEvent(window, new Event("pagehide"));
    expect(screen.queryByText("この会話は一時データです")).not.toBeInTheDocument();
    expect(screen.queryByText("一時的な回答です。")).not.toBeInTheDocument();
  });
});
