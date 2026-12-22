"use strict";

// Browser console for the Copilot. Everything the API returns is shown with textContent,
// never as HTML, because answers and findings can contain text from devices and models.

const KEY_STORAGE = "smart-retail-api-key";
const CONVERSATION_STORAGE = "smart-retail-conversation";
const INBOX_REFRESH_MS = 60000;

const $ = (id) => document.getElementById(id);

function apiKey() {
  return sessionStorage.getItem(KEY_STORAGE) || "";
}

function element(tag, options = {}, children = []) {
  const node = document.createElement(tag);
  if (options.className) node.className = options.className;
  if (options.text !== undefined) node.textContent = options.text;
  if (options.type) node.type = options.type;
  for (const child of children) {
    if (child) node.append(child);
  }
  return node;
}

async function api(method, path, body) {
  const headers = { "content-type": "application/json" };
  const key = apiKey();
  if (key) headers["X-API-Key"] = key;
  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : response.statusText;
    throw new Error(`${response.status}: ${detail}`);
  }
  return payload;
}

function scrollToEnd() {
  const list = $("messages");
  list.scrollTop = list.scrollHeight;
}

function addMessage(kind, children) {
  const item = element("li", { className: kind }, children);
  $("messages").append(item);
  scrollToEnd();
  return item;
}

function decisionButtons(approvalId, onDone) {
  const approve = element("button", { text: "Approve", type: "button" });
  const reject = element("button", { text: "Reject", type: "button", className: "danger" });
  const state = element("span", { className: "muted" });
  const decide = async (approved) => {
    approve.disabled = true;
    reject.disabled = true;
    state.textContent = "Saving…";
    try {
      const result = await api("POST", `/approvals/${encodeURIComponent(approvalId)}/decision`, {
        approved,
      });
      state.textContent = result.error ? `${result.status}: ${result.error}` : result.status;
      if (onDone) onDone();
    } catch (error) {
      state.textContent = error.message;
      approve.disabled = false;
      reject.disabled = false;
    }
  };
  approve.addEventListener("click", () => decide(true));
  reject.addEventListener("click", () => decide(false));
  if (!apiKey()) {
    approve.disabled = true;
    reject.disabled = true;
    state.textContent = "An approver's API key is needed to decide.";
  }
  return element("div", { className: "actions" }, [approve, reject, state]);
}

function renderReply(reply) {
  const parts = [
    element("div", {}, [
      element("span", { className: `chip ${reply.status}`, text: reply.status.replaceAll("_", " ") }),
      reply.mode === "knowledge_only"
        ? element("span", { className: "chip", text: "procedures only" })
        : null,
    ]),
    element("div", { text: reply.message }),
  ];
  for (const update of reply.approval_updates || []) {
    parts.push(element("div", { className: "muted", text: update }));
  }
  for (const pending of reply.pending_approvals || []) {
    parts.push(
      element("div", { className: "card" }, [
        element("div", { text: pending.summary }),
        element("div", {
          className: "muted",
          text: `Waiting for: ${pending.approver_roles.join(", ")}`,
        }),
        decisionButtons(pending.approval_id, loadInbox),
      ]),
    );
  }
  const citations = reply.answer ? reply.answer.citations : [];
  const sources = [
    ...new Set(
      citations
        .filter((item) => item.kind === "knowledge")
        .map((item) => `${item.title} / ${item.section}`),
    ),
  ];
  if (sources.length) {
    parts.push(element("div", { className: "sources", text: `Sources: ${sources.join("; ")}` }));
  }
  if (reply.notice) parts.push(element("div", { className: "muted", text: reply.notice }));
  addMessage("assistant", parts);
}

async function sendMessage(event) {
  event.preventDefault();
  const input = $("chat-input");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  addMessage("user", [element("div", { text: message })]);
  const pending = addMessage("assistant", [element("div", { className: "muted", text: "Working…" })]);
  $("send").disabled = true;
  try {
    const body = { message };
    const conversation = sessionStorage.getItem(CONVERSATION_STORAGE);
    if (conversation) body.conversation_id = conversation;
    let reply;
    try {
      reply = await api("POST", "/copilot/chat", body);
    } catch (error) {
      // An expired or unknown conversation: start a new one and send again.
      if (!conversation || !error.message.startsWith("404")) throw error;
      sessionStorage.removeItem(CONVERSATION_STORAGE);
      delete body.conversation_id;
      reply = await api("POST", "/copilot/chat", body);
    }
    sessionStorage.setItem(CONVERSATION_STORAGE, reply.conversation_id);
    pending.remove();
    renderReply(reply);
    if (reply.pending_approvals && reply.pending_approvals.length) loadInbox();
  } catch (error) {
    pending.remove();
    addMessage("error", [element("div", { text: error.message })]);
  } finally {
    $("send").disabled = false;
    input.focus();
  }
}

function renderInboxItem(item) {
  const card = element("li", { className: "card" }, [
    element("div", {}, [
      element("span", { className: `chip ${item.priority}`, text: item.priority }),
      element("span", { className: "chip", text: item.kind }),
      item.store_id ? element("span", { className: "chip", text: item.store_id }) : null,
    ]),
    element("h3", { text: item.title }),
    element("div", { className: "muted", text: item.detail }),
  ]);
  if (item.kind === "approval") {
    card.append(decisionButtons(item.item_id, loadInbox));
    return card;
  }
  const options = element("ul");
  for (const option of item.options) {
    const recommended = option.key === item.recommended;
    options.append(
      element("li", {
        className: recommended ? "recommended" : "",
        text: `${recommended ? "Recommended: " : ""}${option.label} (${option.tradeoff})`,
      }),
    );
  }
  card.append(options);
  if (item.reason) {
    card.append(element("div", { className: "muted", text: `Why: ${item.reason} (${item.reference})` }));
  }
  return card;
}

async function loadInbox() {
  const list = $("inbox-items");
  const state = $("inbox-state");
  if (!apiKey()) {
    list.replaceChildren();
    state.textContent = "Enter an API key to see patrol findings and approvals.";
    return;
  }
  state.textContent = "Checking…";
  try {
    const inbox = await api("GET", "/copilot/inbox");
    const counts = Object.entries(inbox.counts)
      .map(([priority, count]) => `${count} ${priority}`)
      .join(" · ");
    const checked = new Date(inbox.checked_at).toLocaleTimeString();
    state.textContent = inbox.items.length
      ? `${counts}, checked ${checked}`
      : `Nothing needs you right now (checked ${checked}).`;
    list.replaceChildren(...inbox.items.map(renderInboxItem));
  } catch (error) {
    state.textContent = error.message;
  }
}

function showKeyState() {
  $("key-state").textContent = apiKey() ? "Key set for this tab" : "No key: procedures only";
}

function init() {
  $("api-key").value = apiKey();
  showKeyState();
  $("key-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const key = $("api-key").value.trim();
    if (key) sessionStorage.setItem(KEY_STORAGE, key);
    else sessionStorage.removeItem(KEY_STORAGE);
    sessionStorage.removeItem(CONVERSATION_STORAGE);
    showKeyState();
    loadInbox();
  });
  $("chat-form").addEventListener("submit", sendMessage);
  $("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("new-conversation").addEventListener("click", () => {
    sessionStorage.removeItem(CONVERSATION_STORAGE);
    $("messages").replaceChildren();
  });
  $("refresh-inbox").addEventListener("click", loadInbox);
  loadInbox();
  setInterval(loadInbox, INBOX_REFRESH_MS);
}

init();
