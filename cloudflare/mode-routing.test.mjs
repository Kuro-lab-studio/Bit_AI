import test from "node:test";
import assert from "node:assert/strict";
import { heuristicAutoModes, parseAutoModes } from "./mode-routing.mjs";

const allowed = [
  "normal", "fast", "deep", "research", "writing", "summary", "analysis", "planning",
  "learning", "coding", "creative", "business", "math", "translation", "data",
  "presentation", "consultation", "perspectives", "critical", "strategy", "simulation",
  "deep_dive", "brainstorm",
];

test("parses a JSON mode list, including a fenced model response", () => {
  assert.deepEqual(
    parseAutoModes('分類結果です。\n```json\n{"modes":["coding","analysis"]}\n```', allowed),
    ["coding", "analysis"],
  );
});

test("rejects unknown modes and auto returned by the classifier", () => {
  assert.equal(parseAutoModes('{"modes":["not-a-mode"]}', allowed), null);
  assert.equal(parseAutoModes('{"modes":["auto"]}', allowed), null);
});

test("rejects empty, oversized, duplicate, and malformed classifier outputs", () => {
  assert.equal(parseAutoModes('{"modes":[]}', allowed), null);
  assert.equal(parseAutoModes('{"modes":["coding","analysis","deep"]}', allowed), null);
  assert.equal(parseAutoModes('{"modes":["coding","coding"]}', allowed), null);
  assert.equal(parseAutoModes("not json", allowed), null);
});

test("heuristic routing chooses coding for a programming request", () => {
  assert.deepEqual(heuristicAutoModes("JavaScriptのコードのバグをデバッグして", allowed), ["coding"]);
});

test("heuristic routing chooses math for a calculation request", () => {
  assert.deepEqual(heuristicAutoModes("方程式 2x + 3 = 9 を解いて", allowed), ["math"]);
});

test("heuristic routing chooses writing for a drafting request", () => {
  assert.deepEqual(heuristicAutoModes("先生に送るメールの文面を書いて", allowed), ["writing"]);
});

test("heuristic routing returns a balanced default for casual requests", () => {
  assert.deepEqual(heuristicAutoModes("こんにちは", allowed), ["normal"]);
});
