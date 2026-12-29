import type { CSSProperties } from "react";

const frameStyle: CSSProperties = {
  display: "block",
  width: "100%",
  height: "100dvh",
  border: 0,
};

export default function HomePage() {
  return (
    <iframe
      title="Bit Ai 利用者向けチャット画面"
      src="/bit-ai.html"
      style={frameStyle}
    />
  );
}
