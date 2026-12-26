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
});
