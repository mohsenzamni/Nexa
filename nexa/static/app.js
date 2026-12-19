"use strict";

const state = {
  spaces: [],
  spaceId: localStorage.getItem("nexa-space") || "",
  conversationId: localStorage.getItem("nexa-conversation") || "",
  config: { provider: "fake", model: "gpt-4o-mini", requires_consent: false },
};

const byId = (id) => document.getElementById(id);
const workspace = byId("workspace");
const notice = byId("notice");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

async function api(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (options.body !== undefined) headers.set("Content-Type", "application/json");
  const response = await fetch(path, { ...options, headers });
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    throw new Error("The local application returned an invalid response.");
  }
  if (!response.ok) throw new Error(payload.error || `Request failed (${response.status}).`);
  return payload;
}

function report(message, isError = false) {
  notice.textContent = message;
  notice.className = isError ? "notice error" : "notice";
}

async function initialize() {
  try {
    state.config = await api("/api/config");
    byId("provider-status").textContent =
      `Provider: ${state.config.provider} · ${state.config.model}`;
    byId("consent-row").hidden = !state.config.requires_consent;
    byId("provider-disclosure").textContent = state.config.requires_consent
      ? "The configured external provider receives the question for translation, then the question, recent turns and applicable summary, plus any passages or saved memory returned by tools."
      : "Fake provider is deterministic and offline; it cannot translate queries or synthesize general knowledge.";
    await loadSpaces();
  } catch (error) {
    report(error.message, true);
  }
}

async function loadSpaces(preferredId = state.spaceId, clearConversation = false) {
  const payload = await api("/api/spaces");
  state.spaces = payload.spaces;
  const select = byId("space-select");
  select.replaceChildren();
  for (const space of state.spaces) {
    const option = element("option", space.name);
    option.value = space.id;
    select.append(option);
  }
  if (!state.spaces.length) {
    state.spaceId = "";
    state.conversationId = "";
    localStorage.removeItem("nexa-space");
    localStorage.removeItem("nexa-conversation");
    workspace.hidden = true;
    report("Create a knowledge space to get started.");
    return;
  }
  state.spaceId = state.spaces.some((space) => space.id === preferredId)
    ? preferredId
    : state.spaces[0].id;
  select.value = state.spaceId;
  localStorage.setItem("nexa-space", state.spaceId);
  workspace.hidden = false;
  await loadSpace({ clearConversation });
}

async function loadSpace({ clearConversation = true } = {}) {
  if (clearConversation) {
    state.conversationId = "";
    localStorage.removeItem("nexa-conversation");
  }
  byId("chat-panel").hidden = true;
  byId("source-detail").replaceChildren();
  await Promise.all([loadSources(), loadConversations(), loadMemories()]);
}

async function loadSources() {
  const payload = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/sources`);
  const list = byId("sources-list");
  list.replaceChildren();
  if (!payload.sources.length) {
    list.append(element("p", "No resources in this space yet.", "muted"));
    return;
  }
  for (const source of payload.sources) {
    const row = element("article", undefined, "list-row");
    const info = element("div");
    info.append(element("strong", source.title));
    info.append(element("small", `${source.source_type} · ${source.location || "local text"}`));
    const actions = element("div", undefined, "row-actions");
    const inspect = element("button", "Inspect", "secondary");
    inspect.type = "button";
    inspect.addEventListener("click", () => inspectSource(source.id));
    const remove = element("button", "Delete", "danger");
    remove.type = "button";
    remove.addEventListener("click", () => deleteSource(source.id, source.title));
    actions.append(inspect, remove);
    row.append(info, actions);
    list.append(row);
  }
}

async function inspectSource(sourceId) {
  try {
    const payload = await api(`/api/sources/${encodeURIComponent(sourceId)}`);
    const detail = byId("source-detail");
    detail.replaceChildren();
    detail.append(element("h3", `Extracted passages · ${payload.source.title}`));
    detail.append(element("p", `SHA-256 ${payload.source.content_hash || "unavailable"}`, "muted"));
    for (const passage of payload.passages) {
      const card = element("article", undefined, "passage");
      card.append(element("small", `Passage ${passage.position + 1}`));
      card.append(element("p", passage.text));
      detail.append(card);
    }
    detail.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    report(error.message, true);
  }
}

async function deleteSource(sourceId, title) {
  if (!confirm(`Delete "${title}" and its searchable passages?`)) return;
  try {
    await api(`/api/sources/${encodeURIComponent(sourceId)}`, { method: "DELETE" });
    byId("source-detail").replaceChildren();
    await loadSources();
    report("Resource and its search passages were deleted.");
  } catch (error) {
    report(error.message, true);
  }
}

async function loadConversations() {
  const payload = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/conversations`);
  const list = byId("conversations-list");
  list.replaceChildren();
  for (const conversation of payload.conversations) {
    const row = element("div", undefined, "list-row");
    const open = element("button", conversation.title || "Untitled conversation", "link-button");
    open.type = "button";
    open.addEventListener("click", () => openConversation(conversation.id));
    const remove = element("button", "Delete", "danger");
    remove.type = "button";
    remove.addEventListener("click", () => deleteConversation(conversation.id));
    row.append(open, remove);
    list.append(row);
  }
  if (!payload.conversations.length) {
    list.append(element("p", "No conversations in this space.", "muted"));
  }
  if (state.conversationId && payload.conversations.some((item) => item.id === state.conversationId)) {
    await openConversation(state.conversationId, false);
  }
}

async function openConversation(conversationId, persist = true) {
  try {
    const payload = await api(`/api/conversations/${encodeURIComponent(conversationId)}`);
    state.conversationId = conversationId;
    if (persist) localStorage.setItem("nexa-conversation", conversationId);
    byId("conversation-title").textContent = payload.conversation.title || "Conversation";
    byId("chat-panel").hidden = false;
    renderTurns(payload.turns);
  } catch (error) {
    report(error.message, true);
  }
}

function renderTurns(turns) {
  const history = byId("chat-history");
  history.replaceChildren();
  for (const turn of turns) {
    const bubble = element("article", undefined, `message ${turn.role}`);
    const citations = turn.role === "assistant" ? turn.activity?.citations || [] : [];
    const citationsById = new Map(citations.map((citation) => [citation.chunk_id, citation]));
    const citationNumbers = new Map();
    const citationCards = new Map();
    const message = element("p");
    if (turn.role === "assistant") {
      let offset = 0;
      for (const match of turn.text.matchAll(/\[chunk:([^\]]+)\]/g)) {
        message.append(document.createTextNode(turn.text.slice(offset, match.index)));
        const id = match[1];
        if (!citationNumbers.has(id)) citationNumbers.set(id, citationNumbers.size + 1);
        const number = citationNumbers.get(id);
        if (citationsById.has(id)) {
          const link = element("button", `[${number}]`, "citation-link");
          link.type = "button";
          link.setAttribute("aria-label", `View source ${number}`);
          link.addEventListener("click", () => {
            const card = citationCards.get(id);
            card.scrollIntoView({ behavior: "smooth", block: "nearest" });
            card.focus({ preventScroll: true });
          });
          message.append(link);
        } else {
          message.append(element("span", `[${number}: source unavailable]`, "muted"));
        }
        offset = match.index + match[0].length;
      }
      message.append(document.createTextNode(turn.text.slice(offset)));
    } else {
      message.textContent = turn.text;
    }
    bubble.append(message);
    if (turn.role === "assistant" && turn.activity) {
      const status = turn.activity.answer_mode === "hybrid"
        ? "Hybrid answer: may include uncited model knowledge"
        : turn.activity.grounded ? "Citations refer to retrieved passages" : "Not grounded in source passages";
      bubble.append(element("small", status, "status-label"));
      for (const tool of turn.activity.tool_executions || []) {
        const label = {
          search_knowledge: "Searched knowledge",
          search_saved_memory: "Searched saved memory",
        }[tool.tool] || "Search completed";
        const detail = element(
          "p",
          `${label} · ${tool.result_count} result(s)`,
          "tool-record",
        );
        bubble.append(detail);
        for (const [kind, query] of Object.entries(tool.arguments || {})) {
          if (["query", "original_query", "translated_query"].includes(kind)) {
            bubble.append(element("p", `${kind.replaceAll("_", " ")}: ${query}`, "tool-record"));
          }
        }
      }
      for (const citation of citations) {
        if (!citationNumbers.has(citation.chunk_id)) continue;
        const number = citationNumbers.get(citation.chunk_id);
        const cited = element("blockquote", undefined, "citation");
        cited.tabIndex = -1;
        cited.append(element("strong", `[${number}] ${citation.title}`));
        cited.append(element("p", citation.text));
        citationCards.set(citation.chunk_id, cited);
        bubble.append(cited);
      }
      if (turn.activity.deleted_citation_count) {
        bubble.append(element(
          "small",
          `${turn.activity.deleted_citation_count} cited passage(s) are no longer available because their source was deleted.`,
          "muted",
        ));
      }
      if (turn.activity.errors?.length) {
        for (const error of turn.activity.errors) bubble.append(element("p", error, "inline-error"));
      }
    }
    history.append(bubble);
  }
  history.scrollTop = history.scrollHeight;
}

async function deleteConversation(conversationId) {
  if (!confirm("Delete this conversation, its turns, summaries, and linked memory?")) return;
  try {
    await api(`/api/conversations/${encodeURIComponent(conversationId)}`, { method: "DELETE" });
    if (state.conversationId === conversationId) {
      state.conversationId = "";
      localStorage.removeItem("nexa-conversation");
      byId("chat-panel").hidden = true;
    }
    await loadConversations();
    await loadMemories();
    report("Conversation deleted.");
  } catch (error) {
    report(error.message, true);
  }
}

async function loadMemories() {
  const payload = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/memories`);
  const list = byId("memories-list");
  list.replaceChildren();
  if (!payload.memories.length) {
    list.append(element("p", "No saved memories in this space.", "muted"));
    return;
  }
  for (const memory of payload.memories) {
    const row = element("article", undefined, "list-row");
    row.append(element("p", memory.text));
    const remove = element("button", "Delete", "danger");
    remove.type = "button";
    remove.addEventListener("click", () => deleteMemory(memory.id));
    row.append(remove);
    list.append(row);
  }
}

async function deleteMemory(memoryId) {
  if (!confirm("Delete this saved memory?")) return;
  try {
    await api(`/api/memories/${encodeURIComponent(memoryId)}`, {
      method: "DELETE",
      headers: { "X-Nexa-Space": state.spaceId },
    });
    await loadMemories();
    report("Saved memory deleted.");
  } catch (error) {
    report(error.message, true);
  }
}

byId("space-select").addEventListener("change", async (event) => {
  state.spaceId = event.target.value;
  localStorage.setItem("nexa-space", state.spaceId);
  await loadSpace();
});

byId("create-space-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const result = await api("/api/spaces", {
      method: "POST",
      body: JSON.stringify({ name: byId("new-space-name").value }),
    });
    byId("new-space-name").value = "";
    await loadSpaces(result.space.id, true);
    report("Knowledge space created.");
  } catch (error) {
    report(error.message, true);
  }
});

byId("rename-space").addEventListener("click", async () => {
  const current = state.spaces.find((space) => space.id === state.spaceId);
  if (!current) return;
  const name = prompt("New knowledge space name:", current.name);
  if (name === null) return;
  try {
    await api(`/api/spaces/${encodeURIComponent(state.spaceId)}`, {
      method: "PATCH",
      body: JSON.stringify({ name }),
    });
    await loadSpaces(state.spaceId);
    report("Knowledge space renamed.");
  } catch (error) {
    report(error.message, true);
  }
});

byId("delete-space").addEventListener("click", async () => {
  const current = state.spaces.find((space) => space.id === state.spaceId);
  if (!current || !confirm(`Delete "${current.name}" and all its resources, conversations, and memories?`)) return;
  try {
    await api(`/api/spaces/${encodeURIComponent(state.spaceId)}`, { method: "DELETE" });
    await loadSpaces("", true);
    report("Knowledge space and its contents deleted.");
  } catch (error) {
    report(error.message, true);
  }
});

byId("text-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const result = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/sources`, {
      method: "POST",
      body: JSON.stringify({
        kind: "text",
        title: byId("text-title").value,
        text: byId("text-content").value,
      }),
    });
    byId("text-form").reset();
    await loadSources();
    report(`Resource indexed: ${result.ingestion.chunk_count} passage(s).`);
  } catch (error) {
    report(error.message, true);
  }
});

byId("file-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = byId("resource-file").files[0];
  if (!file) return;
  if (file.size > 25 * 1024 * 1024) return report("File exceeds the 25 MB limit.", true);
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    for (let offset = 0; offset < bytes.length; offset += 0x8000) {
      binary += String.fromCharCode(...bytes.subarray(offset, offset + 0x8000));
    }
    const result = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/sources`, {
      method: "POST",
      body: JSON.stringify({
        kind: "file",
        filename: file.name,
        content_base64: btoa(binary),
      }),
    });
    byId("file-form").reset();
    await loadSources();
    report(`Resource indexed: ${result.ingestion.chunk_count} passage(s).`);
  } catch (error) {
    report(error.message, true);
  }
});

byId("url-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    const result = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/sources`, {
      method: "POST",
      body: JSON.stringify({ kind: "url", url: byId("resource-url").value }),
    });
    byId("url-form").reset();
    await loadSources();
    report(`Page indexed: ${result.ingestion.chunk_count} passage(s).`);
  } catch (error) {
    report(error.message, true);
  }
});

byId("new-conversation").addEventListener("click", async () => {
  try {
    const result = await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/conversations`, {
      method: "POST",
      body: JSON.stringify({ title: "New conversation" }),
    });
    await loadConversations();
    await openConversation(result.conversation.id);
    report("Conversation created.");
  } catch (error) {
    report(error.message, true);
  }
});

byId("chat-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!state.conversationId) return report("Create or open a conversation first.", true);
  const button = byId("chat-form").querySelector("button[type=submit]");
  button.disabled = true;
  try {
    const result = await api(`/api/conversations/${encodeURIComponent(state.conversationId)}/messages`, {
      method: "POST",
      body: JSON.stringify({
        question: byId("question").value,
        provider_consent: byId("provider-consent").checked,
        answer_mode: byId("answer-mode").value,
      }),
    });
    byId("question").value = "";
    byId("provider-consent").checked = false;
    await openConversation(state.conversationId, false);
    report(result.answer_mode === "hybrid"
      ? "Hybrid answer returned; general model knowledge may be uncited."
      : result.grounded ? "Answer returned with retrieved citations." : "Answer returned; it is not grounded in source passages.");
  } catch (error) {
    report(error.message, true);
  } finally {
    button.disabled = false;
  }
});

byId("memory-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    await api(`/api/spaces/${encodeURIComponent(state.spaceId)}/memories`, {
      method: "POST",
      body: JSON.stringify({ text: byId("memory-text").value }),
    });
    byId("memory-form").reset();
    await loadMemories();
    report("Memory saved explicitly in this space.");
  } catch (error) {
    report(error.message, true);
  }
});

initialize();
