import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ChatPanel } from "./chat-panel";

describe("ChatPanel", () => {
  it("displays a local dummy response after submitting a message", () => {
    render(<ChatPanel />);

    fireEvent.change(screen.getByLabelText("メッセージを入力"), {
      target: { value: "こんにちは" },
    });
    fireEvent.click(screen.getByRole("button", { name: "送信" }));

    expect(screen.getByText("こんにちは")).toBeInTheDocument();
    expect(
      screen.getByText(
        "「こんにちは」を受け取りました。現在は画面確認用のダミー応答です。",
      ),
    ).toBeInTheDocument();
    expect(screen.getByLabelText("メッセージを入力")).toHaveValue("");
  });
});
