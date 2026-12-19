"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

class Node {
  constructor(tag, text = "") {
    this.tag = tag;
    this.children = [];
    this.text = text;
    this.listeners = {};
  }
  set textContent(value) { this.text = String(value); this.children = []; }
  get textContent() { return this.text + this.children.map((child) => child.textContent).join(""); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.text = ""; this.children = nodes; }
  addEventListener(event, handler) { this.listeners[event] = handler; }
  setAttribute(name, value) { this[name] = value; }
  scrollIntoView() { this.scrolled = true; }
  focus() { this.focused = true; }
}

function setup() {
  const elements = new Map();
  const document = {
    createElement: (tag) => new Node(tag),
    createTextNode: (text) => new Node("#text", text),
    getElementById: (id) => {
      if (!elements.has(id)) elements.set(id, new Node("div"));
      return elements.get(id);
    },
  };
  const context = vm.createContext({
    document,
    localStorage: { getItem: () => null },
    fetch: () => new Promise(() => {}),
    Headers,
  });
  const script = fs.readFileSync(path.join(__dirname, "../nexa/static/app.js"), "utf8");
  vm.runInContext(script, context);
  return { context, history: document.getElementById("chat-history") };
}

test("renders validated citations as numbered links and search activity without IDs", () => {
  const { context, history } = setup();
  const turns = [{
    role: "assistant",
    text: "First [chunk:alpha], again [chunk:alpha], then [chunk:beta].",
    activity: {
      grounded: true,
      citations: [
        { chunk_id: "alpha", title: "<source>", text: "<script>unsafe</script>" },
        { chunk_id: "beta", title: "Second", text: "Evidence" },
      ],
      tool_executions: [
        { tool: "search_knowledge", result_count: 2, result_ids: ["alpha", "beta"] },
        { tool: "search_saved_memory", result_count: 0, result_ids: [] },
      ],
    },
  }];
  context.renderTurns(turns);
  const bubble = history.children[0];
  const message = bubble.children[0];
  assert.equal(message.textContent, "First [1], again [1], then [2].");
  assert.equal(bubble.children[2].textContent, "Searched knowledge · 2 result(s)");
  assert.equal(bubble.children[3].textContent, "Searched saved memory · 0 result(s)");
  assert.equal(bubble.children[4].textContent, "[1] <source><script>unsafe</script>");
  assert.equal(bubble.children[4].children[1].children.length, 0);
  assert.equal(bubble.children[5].textContent, "[2] SecondEvidence");
  assert.doesNotMatch(bubble.textContent, /alpha|beta|chunk:/);
  const link = message.children.find((child) => child.tag === "button");
  assert.equal(link["aria-label"], "View source 1");
  link.listeners.click();
  assert.equal(bubble.children[4].scrolled, true);
  assert.equal(bubble.children[4].focused, true);
});

test("marks missing citations unavailable and leaves user messages untouched", () => {
  const { context, history } = setup();
  context.renderTurns([
    { role: "user", text: "What about [chunk:example]?" },
    {
      role: "assistant",
      text: "Gone [chunk:deleted], available [chunk:kept], gone again [chunk:deleted].",
      activity: {
        grounded: true,
        citations: [{ chunk_id: "kept", title: "Kept", text: "Passage" }],
        deleted_citation_count: 1,
        errors: ["A visible error."],
      },
    },
  ]);
  assert.equal(history.children[0].textContent, "What about [chunk:example]?");
  const bubble = history.children[1];
  assert.equal(
    bubble.children[0].textContent,
    "Gone [1: source unavailable], available [2], gone again [1: source unavailable].",
  );
  assert.equal(bubble.children[2].textContent, "[2] KeptPassage");
  assert.match(bubble.textContent, /1 cited passage\(s\) are no longer available/);
  assert.match(bubble.textContent, /A visible error/);
  assert.doesNotMatch(bubble.children[0].textContent, /chunk:|deleted|kept/);
});

test("labels hybrid answers and shows the actual search queries", () => {
  const { context, history } = setup();
  context.renderTurns([{
    role: "assistant",
    text: "Hybrid response",
    activity: {
      answer_mode: "hybrid",
      grounded: false,
      tool_executions: [{
        tool: "search_knowledge",
        result_count: 1,
        arguments: { query: "پرسش", translated_query: "question" },
      }],
    },
  }]);
  assert.match(history.textContent, /Hybrid answer: may include uncited model knowledge/);
  assert.match(history.textContent, /query: پرسش/);
  assert.match(history.textContent, /translated query: question/);
});
