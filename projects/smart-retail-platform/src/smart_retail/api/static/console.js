"use strict";

// Browser console for the Copilot. Everything the API returns is shown with textContent,
// never as HTML, because answers and findings can contain text from devices and models.

const KEY_STORAGE = "smart-retail-api-key";
const CONVERSATION_STORAGE = "smart-retail-conversation";
const INBOX_REFRESH_MS = 60000;

let chatRequest = null; // AbortController of the chat turn in flight
let inboxLoad = 0; // number of the newest inbox request; older answers are ignored
let shownInbox = "[]"; // the items on screen, to skip redraws that change nothing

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

function apiError(message, status) {
  return Object.assign(new Error(message), { status });
}

async function api(method, path, body, signal) {
  const headers = { "content-type": "application/json" };
  const key = apiKey();
  if (/[^\x00-\xff]/.test(key)) {
    throw apiError("This API key has characters a key cannot contain. Check it and try again.", 401);
  }
  if (key) headers["X-API-Key"] = key;
  const response = await fetch(path, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  }).catch(() => {
    throw apiError("Could not reach the server. Check the connection and try again.");
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(payload.detail)
      ? payload.detail.map((problem) => problem.msg).join("; ")
      : payload.detail || response.statusText;
    throw apiError(`${response.status}: ${detail}`, response.status);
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

function decisionOutcome(approval) {
  if (approval.status === "executed") return "Approved and applied";
  if (approval.status === "failed") return `Approved but not applied (${approval.error})`;
  return approval.status === "rejected" ? "Rejected" : approval.status;
}

function decisionButtons(approvalId, summary, onDone) {
  const approve = element("button", { text: "Approve", type: "button" });
  const reject = element("button", { text: "Reject", type: "button", className: "danger" });
  for (const button of [approve, reject]) {
    button.setAttribute("aria-label", `${button.textContent}: ${summary}`);
    button.dataset.decision = `${button.textContent} ${approvalId}`;
  }
  const state = element("span", { className: "muted" });
  state.setAttribute("role", "status");
  const decide = async (approved) => {
    const key = apiKey();
    approve.disabled = true;
    reject.disabled = true;
    state.textContent = "Saving…";
    let outcome;
    try {
      outcome = decisionOutcome(
        await api("POST", `/approvals/${encodeURIComponent(approvalId)}/decision`, { approved }),
      );
    } catch (error) {
      if (error.status !== 409) {
        state.textContent = error.message;
        approve.disabled = false;
        reject.disabled = false;
        if (document.activeElement === document.body) (approved ? approve : reject).focus();
        return;
      }
      outcome = `Already decided (${error.message})`;
    }
    state.textContent = outcome;
    if (apiKey() === key) onDone(outcome);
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
        decisionButtons(pending.approval_id, pending.summary, () => loadInbox()),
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

function setInput(text) {
  $("chat-input").value = text;
  showLimit();
}

function showLimit() {
  const input = $("chat-input");
  $("chat-limit").textContent =
    input.value.length >= input.maxLength
      ? `A message can have ${input.maxLength} characters; anything after that was cut.`
      : "";
}

function startOver() {
  if (chatRequest) chatRequest.abort();
  chatRequest = null;
  sessionStorage.removeItem(CONVERSATION_STORAGE);
  $("messages").replaceChildren();
  $("send").disabled = false;
}

function addNote(text) {
  addMessage("note", [element("div", { className: "muted", text })]);
}

async function sendMessage(event) {
  event.preventDefault();
  const input = $("chat-input");
  const message = input.value.trim();
  if (!message || chatRequest) return;
  const request = new AbortController();
  chatRequest = request;
  setInput("");
  addMessage("user", [element("div", { text: message })]);
  const pending = addMessage("assistant", [element("div", { className: "muted", text: "Working…" })]);
  $("send").disabled = true;
  try {
    const body = { message };
    const conversation = sessionStorage.getItem(CONVERSATION_STORAGE);
    if (conversation) body.conversation_id = conversation;
    let reply;
    let expired = false;
    try {
      reply = await api("POST", "/copilot/chat", body, request.signal);
    } catch (error) {
      // An expired or unknown conversation: start a new one and send again.
      if (!conversation || error.status !== 404 || chatRequest !== request) throw error;
      sessionStorage.removeItem(CONVERSATION_STORAGE);
      delete body.conversation_id;
      expired = true;
      reply = await api("POST", "/copilot/chat", body, request.signal);
    }
    if (chatRequest !== request) return;
    sessionStorage.setItem(CONVERSATION_STORAGE, reply.conversation_id);
    pending.remove();
    if (expired) {
      addNote("The earlier conversation has expired. This answer starts a new one without it.");
    }
    renderReply(reply);
    if (reply.pending_approvals && reply.pending_approvals.length) loadInbox();
  } catch (error) {
    if (chatRequest !== request) return;
    pending.remove();
    addMessage("error", [element("div", { text: error.message })]);
    if (!input.value) setInput(message);
  } finally {
    // After startOver() the page belongs to a newer conversation; leave it alone.
    if (chatRequest === request) {
      chatRequest = null;
      $("send").disabled = false;
      if ([document.body, $("send")].includes(document.activeElement)) input.focus();
    }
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
    card.append(
      decisionButtons(item.item_id, item.title, (outcome) => {
        const notice = $("inbox-notice");
        notice.textContent = `${outcome}: ${item.title}`;
        // The card is about to go away; keep keyboard focus in the inbox.
        if (document.activeElement === document.body) notice.focus({ preventScroll: true });
        loadInbox();
      }),
    );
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

function showInboxItems(items) {
  const next = JSON.stringify(items);
  if (next === shownInbox) return;
  shownInbox = next;
  const list = $("inbox-items");
  const focused = list.contains(document.activeElement) && document.activeElement.dataset.decision;
  list.replaceChildren(...items.map(renderInboxItem));
  if (focused) {
    const same = [...list.querySelectorAll("button")].find((b) => b.dataset.decision === focused);
    (same || $("inbox-notice")).focus({ preventScroll: true });
  }
}

async function loadInbox({ background = false } = {}) {
  const load = ++inboxLoad;
  const state = $("inbox-state");
  // Screen readers should not hear the check time every minute.
  state.setAttribute("aria-live", background ? "off" : "polite");
  if (!apiKey()) {
    showInboxItems([]);
    state.textContent = "Enter an API key to see patrol findings and approvals.";
    return;
  }
  if (!background) state.textContent = "Checking…";
  try {
    const inbox = await api("GET", "/copilot/inbox");
    if (load !== inboxLoad) return;
    const counts = Object.entries(inbox.counts)
      .map(([priority, count]) => `${count} ${priority}`)
      .join(" · ");
    const checked = new Date(inbox.checked_at).toLocaleTimeString();
    state.textContent = inbox.items.length
      ? `${counts}, checked ${checked}`
      : `Nothing needs you right now (checked ${checked}).`;
    showInboxItems(inbox.items);
  } catch (error) {
    if (load !== inboxLoad) return;
    if (error.status === 401) showInboxItems([]);
    const stale = shownInbox === "[]" ? "" : " Showing the last list loaded.";
    state.textContent = error.message + stale;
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
    if (key !== apiKey()) {
      if (key) sessionStorage.setItem(KEY_STORAGE, key);
      else sessionStorage.removeItem(KEY_STORAGE);
      // Another identity must not see, or appear to continue, what the last one saw.
      startOver();
      showInboxItems([]);
      $("inbox-notice").textContent = "";
      showKeyState();
    }
    loadInbox();
  });
  $("chat-form").addEventListener("submit", sendMessage);
  $("chat-input").addEventListener("keydown", (event) => {
    // Safari ends an IME composition before this event; keyCode 229 still marks it.
    const composing = event.isComposing || event.keyCode === 229;
    if (event.key === "Enter" && !event.shiftKey && !composing) {
      event.preventDefault();
      $("chat-form").requestSubmit();
    }
  });
  $("chat-input").addEventListener("input", showLimit);
  $("new-conversation").addEventListener("click", startOver);
  $("refresh-inbox").addEventListener("click", () => loadInbox());
  if (sessionStorage.getItem(CONVERSATION_STORAGE)) {
    addNote(
      "Your earlier conversation continues here, but its messages are not shown. " +
        "Choose New conversation to start fresh.",
    );
  }
  loadInbox();
  setInterval(() => loadInbox({ background: true }), INBOX_REFRESH_MS);
}

init();
