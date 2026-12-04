const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const state = {
  session: localStorage.getItem("knowledge-session") || crypto.randomUUID(),
  accessKey: sessionStorage.getItem("knowledge-access-key") || "",
  authRequired: false,
  documents: [],
  documentCursor: null,
  documentPrevious: [],
  documentNext: null,
  documentRequest: 0,
  documentTimer: null,
  documentProcessing: false,
  runs: [],
  selectedRun: null,
  selectedCases: [],
  casePage: 0,
  models: [],
  defaultModelId: "",
  chatModelId: localStorage.getItem("knowledge-chat-model") || "",
  modelSelectionInitialized: false,
  editingModelId: "",
  embeddingConfigured: false,
  embeddingModels: [],
  editingEmbeddingId: "",
  embeddingSwitch: { status: "idle" },
  embeddingPollTimer: null,
  rerankInitialized: false,
  chatController: null,
  historyLoading: false,
  sessions: [],
  sessionsRequest: 0,
  pollTimer: null,
};
localStorage.setItem("knowledge-session", state.session);

let toastTimer;
function notify(message, error = false) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.toggle("error", error);
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, error ? 7000 : 3500);
}

function authDialog() {
  const dialog = $("#auth-dialog");
  if (!dialog.open) dialog.showModal();
  $("#access-key").focus();
}

async function apiResponse(path, options = {}) {
  const headers = new Headers(options.headers || {});
  if (state.accessKey) headers.set("X-Access-Key", state.accessKey);
  if (options.body && !(options.body instanceof FormData) && typeof options.body !== "string") {
    headers.set("Content-Type", "application/json");
    options.body = JSON.stringify(options.body);
  }
  const response = await fetch(path, { ...options, headers });
  if (response.status === 401) {
    state.accessKey = "";
    sessionStorage.removeItem("knowledge-access-key");
    authDialog();
    throw new Error("访问密钥无效或尚未填写");
  }
  if (!response.ok) {
    let detail = `请求失败（${response.status}）`;
    try {
      const payload = await response.json();
      if (typeof payload.detail === "string") detail = payload.detail;
    } catch { /* 响应不是 JSON 时保留状态码。 */ }
    throw new Error(detail);
  }
  return response;
}

async function api(path, options = {}) {
  return (await apiResponse(path, options)).json();
}

function icon(name) {
  return `<svg class="icon" aria-hidden="true"><use href="#icon-${name}"></use></svg>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
}

function formatDate(value) {
  return new Intl.DateTimeFormat("zh-CN", { year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit" }).format(new Date(value));
}

function switchView(view) {
  const titles = { chat: "智能问答", documents: "知识库", evaluation: "检索评估", models: "模型管理" };
  $$(".view").forEach((element) => element.classList.toggle("active", element.id === `view-${view}`));
  $$(".nav-item").forEach((button) => {
    const selected = button.dataset.view === view;
    button.classList.toggle("active", selected);
    if (selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  $("#breadcrumb-current").textContent = titles[view];
  if (view === "documents") refreshDocuments().catch(showError);
  if (view === "evaluation") refreshEvaluation().catch(showError);
  if (view === "models") Promise.all([refreshModels(), refreshEmbeddingModels()]).catch(showError);
}

function showError(error) { notify(error.message || "操作失败，请稍后重试", true); }

async function refreshOverview() {
  const info = await api("/api/overview");
  const mode = info.mode === "enterprise" ? "企业模式" : "轻量模式";
  $("#sidebar-mode").textContent = mode;
  $("#mode-tag").textContent = mode;
  $("#stat-mode").textContent = info.mode === "enterprise" ? "Elasticsearch" : "本地文件";
  $("#stat-documents").textContent = info.documents.toLocaleString("zh-CN");
  $("#stat-chunks").textContent = info.chunks.toLocaleString("zh-CN");
  $("#nav-document-count").textContent = info.documents.toLocaleString("zh-CN");
  state.embeddingConfigured = info.models.embedding_configured;
  updateModelStatus();
  if (!state.rerankInitialized) {
    $("#eval-rerank").checked = info.models.rerank_enabled;
    state.rerankInitialized = true;
  }
}

function renderSources(sources) {
  const container = $("#source-list");
  container.replaceChildren();
  $("#source-count").textContent = sources.length;
  if (!sources.length) {
    container.innerHTML = `<div class="source-empty">${icon("file")}<span>暂无引用资料</span></div>`;
    return;
  }
  sources.forEach((source, index) => {
    const card = document.createElement("article");
    card.className = "source-card";
    const ranks = [];
    if (source.keyword_rank) ranks.push(`关键词 #${source.keyword_rank}`);
    if (source.vector_rank) ranks.push(`语义 #${source.vector_rank}`);
    card.innerHTML = `<div class="source-head"><span class="source-index">${index + 1}</span><div class="source-name"></div></div><p class="source-excerpt"></p>`;
    const name = card.querySelector(".source-name");
    name.textContent = source.filename;
    const meta = document.createElement("span");
    meta.className = "source-page";
    const position = source.filename.toLowerCase().endsWith(".xlsx") ? `工作表 ${source.page}`
      : `第 ${source.page}${source.page_end ? `–${source.page_end}` : ""} 页`;
    meta.textContent = `${position}${ranks.length ? " · " + ranks.join(" / ") : ""}`;
    name.append(meta);
    card.querySelector(".source-excerpt").textContent = source.text;
    container.append(card);
  });
}

function scrollChat() {
  const scroll = $("#conversation-scroll");
  requestAnimationFrame(() => { scroll.scrollTop = scroll.scrollHeight; });
}

function addMessage(role, text, sources = [], loading = false, model = null) {
  $("#chat-empty").hidden = true;
  const element = document.createElement("article");
  element.className = `message ${role}`;
  element.innerHTML = `<div class="message-avatar"></div><div class="message-body"><div class="message-label"></div><div class="message-text"></div></div>`;
  element.querySelector(".message-avatar").textContent = role === "user" ? "我" : "知";
  element.querySelector(".message-label").textContent = role === "user" ? "你" : model ? `知识助手 · ${model.name}` : "知识助手";
  const content = element.querySelector(".message-text");
  if (role === "assistant" && !loading) renderAnswer(content, text, sources);
  else content.textContent = text;
  if (loading) content.classList.add("message-loading");
  $("#messages").append(element);
  if (role === "assistant" && sources.length) addSourcesAction(element, sources);
  scrollChat();
  return element;
}

function addSourcesAction(element, sources) {
  const action = document.createElement("button");
  action.type = "button";
  action.className = "message-action";
  action.innerHTML = `${icon("file")}查看 ${sources.length} 条依据`;
  action.addEventListener("click", () => {
    renderSources(sources);
    if (window.innerWidth <= 650) $("#sources-panel").scrollIntoView({ behavior: "smooth", block: "start" });
  });
  element.querySelector(".message-body").append(action);
}

const answerTags = ["p", "br", "hr", "strong", "em", "del", "blockquote", "ul", "ol", "li", "h1", "h2",
  "h3", "h4", "h5", "h6", "pre", "code", "table", "thead", "tbody", "tr", "th", "td", "a"];

function renderAnswer(content, text, sources) {
  const fragment = window.DOMPurify.sanitize(window.marked.parse(text), {
    ALLOWED_TAGS: answerTags, ALLOWED_ATTR: ["href", "title", "start"],
    ALLOW_DATA_ATTR: false, ALLOW_ARIA_ATTR: false, RETURN_DOM_FRAGMENT: true,
  });
  const walker = document.createTreeWalker(fragment, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement?.closest("pre, code, a")) nodes.push(walker.currentNode);
  }
  for (const node of nodes) {
    const value = node.textContent;
    const replacement = document.createDocumentFragment();
    let end = 0;
    for (const match of value.matchAll(/\[(\d{1,9})\]/g)) {
      const citation = Number(match[1]);
      if (citation < 1 || citation > sources.length) continue;
      replacement.append(value.slice(end, match.index));
      const button = document.createElement("button");
      button.type = "button";
      button.className = "citation-button";
      button.textContent = match[0];
      button.setAttribute("aria-label", `定位资料 ${citation}`);
      button.addEventListener("click", () => {
        renderSources(sources);
        const card = $("#source-list").children[citation - 1];
        card.classList.add("source-highlight");
        card.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      replacement.append(button);
      end = match.index + match[0].length;
    }
    if (end) {
      replacement.append(value.slice(end));
      node.replaceWith(replacement);
    }
  }
  content.classList.add("markdown-answer");
  content.replaceChildren(fragment);
}

function chatLocked() { return Boolean(state.chatController || state.historyLoading); }

function updateChatControls() {
  $("#send-button").disabled = chatLocked();
  $("#new-chat").disabled = chatLocked();
  $("#stop-chat").hidden = !state.chatController;
  $("#stop-chat").disabled = Boolean(state.chatController?.signal.aborted);
  $$("#session-list button").forEach((button) => { button.disabled = chatLocked(); });
}

function renderSessions() {
  const list = $("#session-list");
  list.replaceChildren();
  if (!state.sessions.length) list.textContent = "暂无历史会话";
  for (const session of state.sessions) {
    const row = document.createElement("div");
    row.className = "session-row";
    const open = document.createElement("button");
    open.type = "button";
    open.className = "session-open";
    if (state.session === session.id) open.setAttribute("aria-current", "true");
    const title = document.createElement("span");
    title.textContent = session.title;
    title.title = session.title;
    const metadata = document.createElement("small");
    metadata.textContent = `${formatDate(session.updated_at)} · ${session.turn_count} 轮`;
    open.append(title, metadata);
    open.addEventListener("click", () => changeSession(session.id).catch(showError));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "icon-button delete session-delete";
    remove.setAttribute("aria-label", `删除会话：${session.title}`);
    remove.innerHTML = icon("trash");
    remove.addEventListener("click", () => deleteSession(session.id).catch(showError));
    row.append(open, remove);
    list.append(row);
  }
  updateChatControls();
}

async function refreshSessions() {
  const generation = ++state.sessionsRequest;
  const response = await api("/api/sessions");
  if (generation !== state.sessionsRequest) return;
  state.sessions = response.items;
  renderSessions();
}

function clearChat() {
  $("#messages").replaceChildren();
  $("#chat-empty").hidden = false;
  $("#question-input").value = "";
  $("#chat-stage").textContent = "";
  renderSources([]);
}

function rememberSession(id) {
  state.session = id;
  localStorage.setItem("knowledge-session", id);
  renderSessions();
}

async function loadHistory(id = state.session) {
  state.historyLoading = true;
  updateChatControls();
  try {
    const response = await api(`/api/sessions/${encodeURIComponent(id)}`);
    rememberSession(id);
    clearChat();
    for (const turn of response.turns) {
      addMessage("user", turn.question);
      addMessage("assistant", turn.answer, turn.sources, false, turn.model);
    }
    renderSources(response.turns.at(-1)?.sources || []);
  } finally {
    state.historyLoading = false;
    updateChatControls();
  }
}

async function changeSession(id) {
  if (chatLocked() || id === state.session) return;
  await loadHistory(id);
}

function newSession() {
  rememberSession(crypto.randomUUID());
  clearChat();
  $("#question-input").focus();
}

async function deleteSession(id) {
  if (chatLocked() || !confirm("确定删除这段会话及全部历史记录吗？")) return;
  state.historyLoading = true;
  updateChatControls();
  try {
    await api(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (state.session === id) newSession();
    await refreshSessions();
  } finally {
    state.historyLoading = false;
    updateChatControls();
  }
}

async function* readChatEvents(stream) {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      let separator;
      while ((separator = /\r?\n\r?\n/.exec(buffer))) {
        const message = buffer.slice(0, separator.index);
        buffer = buffer.slice(separator.index + separator[0].length);
        const lines = message.split(/\r?\n/);
        const event = lines.find((line) => line.startsWith("event:"))?.slice(6).trim();
        const data = lines.filter((line) => line.startsWith("data:")).map((line) => line.slice(5).trimStart());
        if (event && data.length) yield [event, JSON.parse(data.join("\n"))];
      }
      if (done) return;
    }
  } finally {
    try { await reader.cancel(); } catch { /* 请求已中止时流已关闭。 */ }
    reader.releaseLock();
  }
}

async function sendQuestion(question) {
  question = question.trim();
  if (chatLocked() || !question) return;
  if (!state.chatModelId) { notify("请先选择对话模型", true); return; }
  const controller = new AbortController();
  state.chatController = controller;
  updateChatControls();
  $("#question-input").value = "";
  addMessage("user", question);
  const pending = addMessage("assistant", "正在准备回答…", [], true);
  const content = pending.querySelector(".message-text");
  const status = $("#chat-stage");
  status.textContent = "正在准备回答…";
  renderSources([]);
  const phases = { rewriting: "正在理解追问…", retrieving: "正在检索资料…", reranking: "正在重排资料…", generating: "正在生成回答…" };
  let answer = "";
  let sources = [];
  let frame = null;
  let completed = false;
  let requestId = "";
  try {
    const response = await apiResponse("/api/chat/stream", { method: "POST", signal: controller.signal,
      body: { session_id: state.session, question, model_id: state.chatModelId } });
    requestId = response.headers.get("X-Request-ID");
    for await (const [event, data] of readChatEvents(response.body)) {
      if (event === "stage") {
        status.textContent = phases[data.stage];
        if (!answer) content.textContent = phases[data.stage];
      } else if (event === "sources") {
        sources = data.sources;
        renderSources(sources);
      } else if (event === "delta") {
        content.classList.remove("message-loading");
        answer += data.content;
        if (frame === null) frame = requestAnimationFrame(() => {
          frame = null;
          renderAnswer(content, answer, sources);
          scrollChat();
        });
      } else if (event === "done") {
        completed = true;
        sources = data.sources;
        answer = data.answer;
        const timing = data.timings_ms;
        status.textContent = timing.ttft_ms === null ? `用时 ${(timing.total_ms / 1000).toFixed(1)} 秒`
          : `生成首字 ${(timing.ttft_ms / 1000).toFixed(1)} 秒 · 全程 ${(timing.total_ms / 1000).toFixed(1)} 秒`;
        if (data.model) pending.querySelector(".message-label").textContent = `知识助手 · ${data.model.name}`;
        break;
      } else if (event === "error") {
        throw new Error(data.detail);
      }
    }
    if (!completed) throw new Error("回答连接提前结束，请重新发送问题");
    refreshSessions().catch(showError);
  } catch (error) {
    const stopped = controller.signal.aborted;
    const detail = error instanceof TypeError ? "回答连接中断，请重试" : error.message;
    status.textContent = stopped ? "已停止生成" : requestId ? `${detail}（请求 ID：${requestId}）` : detail;
    pending.querySelector(".message-label").textContent = `知识助手 · ${stopped ? "已停止" : "未完成"}`;
    if (!stopped) content.classList.add("message-error");
    if (!answer) content.textContent = status.textContent;
    if (!stopped && !$("#question-input").value) $("#question-input").value = question;
  } finally {
    if (frame !== null) cancelAnimationFrame(frame);
    content.classList.remove("message-loading");
    if (answer) renderAnswer(content, answer, sources);
    if (sources.length) addSourcesAction(pending, sources);
    state.chatController = null;
    updateChatControls();
    scrollChat();
  }
}

function updateModelStatus() {
  const selected = state.models.find((item) => item.id === state.chatModelId);
  const configured = Boolean(selected?.has_api_key && state.embeddingConfigured);
  $("#sidebar-service").textContent = configured ? "模型接口已配置" : "模型接口待配置";
  $("#sidebar-dot").classList.toggle("offline", !configured);
}

function chooseChatModel(id) {
  state.chatModelId = id;
  if (id) localStorage.setItem("knowledge-chat-model", id);
  else localStorage.removeItem("knowledge-chat-model");
  $("#chat-model-select").value = id;
  updateModelStatus();
}

async function refreshModels() {
  const result = await api("/api/models");
  state.models = result.items;
  state.defaultModelId = result.default_id;
  if (!state.modelSelectionInitialized) {
    state.chatModelId = state.chatModelId || state.defaultModelId;
    state.modelSelectionInitialized = true;
  }
  if (state.chatModelId && !state.models.some((item) => item.id === state.chatModelId)) {
    state.chatModelId = "";
    localStorage.removeItem("knowledge-chat-model");
    notify("之前选择的模型已删除，请重新选择", true);
  }
  const select = $("#chat-model-select");
  select.replaceChildren();
  const placeholder = document.createElement("option");
  placeholder.value = "";
  placeholder.textContent = "请选择模型";
  placeholder.disabled = true;
  select.append(placeholder);
  for (const profile of state.models) {
    const option = document.createElement("option");
    option.value = profile.id;
    option.textContent = `${profile.name}${profile.has_api_key ? "" : " · 待配置"}`;
    select.append(option);
  }
  chooseChatModel(state.chatModelId);
  renderModelCards();
}

function renderModelCards() {
  const list = $("#model-list");
  list.replaceChildren();
  $("#model-count").textContent = `${state.models.length} 个`;
  for (const profile of state.models) {
    const card = document.createElement("article");
    card.className = "model-card";
    const badge = profile.is_default ? `<span class="model-badge">默认</span>` : "";
    const keyState = profile.has_api_key ? "密钥已配置" : "密钥待配置";
    card.innerHTML = `<div class="model-card-head"><span class="model-avatar">${icon("model")}</span><div class="model-card-title"><strong>${escapeHtml(profile.name)}</strong><small>${profile.id === state.chatModelId ? "当前对话模型" : "OpenAI 兼容接口"}</small></div>${badge}</div><div class="model-meta"><div class="model-meta-row"><span>模型 ID</span><strong>${escapeHtml(profile.model)}</strong></div><div class="model-meta-row"><span>接口地址</span><strong>${escapeHtml(profile.base_url)}</strong></div><div class="model-key-state${profile.has_api_key ? "" : " unconfigured"}">${keyState}</div></div><div class="model-actions"><button type="button" class="button primary model-use">在问答中使用</button><button type="button" class="button secondary model-test">测试连接</button><button type="button" class="button secondary model-edit">编辑</button><button type="button" class="button secondary model-default">设为默认</button><button type="button" class="button secondary model-delete">删除</button></div>`;
    const test = card.querySelector(".model-test");
    test.disabled = !profile.has_api_key;
    card.querySelector(".model-default").disabled = profile.is_default;
    card.querySelector(".model-delete").disabled = profile.is_default;
    card.querySelector(".model-use").addEventListener("click", () => {
      chooseChatModel(profile.id);
      switchView("chat");
      notify(`已选择 ${profile.name}`);
    });
    test.addEventListener("click", () => testModel(profile, test).catch(showError));
    card.querySelector(".model-edit").addEventListener("click", () => openModelForm(profile));
    card.querySelector(".model-default").addEventListener("click", () => setDefaultModel(profile).catch(showError));
    card.querySelector(".model-delete").addEventListener("click", () => deleteModel(profile).catch(showError));
    list.append(card);
  }
}

function openModelForm(profile = null) {
  state.editingModelId = profile?.id || "";
  $("#model-form").reset();
  $("#model-form-title").textContent = profile ? "编辑模型" : "添加模型";
  $("#model-preset-label").hidden = Boolean(profile);
  $("#model-name").value = profile?.name || "";
  $("#model-base-url").value = profile?.base_url || "";
  $("#model-id").value = profile?.model || "";
  if (profile) $("#model-max-output-tokens").value = profile.max_output_tokens;
  $("#model-extra-body").value = JSON.stringify(profile?.extra_body || {}, null, 2);
  $("#model-api-key").disabled = false;
  $("#model-api-key").placeholder = profile?.has_api_key ? "留空表示保留原密钥" : "填写服务提供的 API 密钥";
  $("#model-key-help").textContent = profile?.has_api_key
    ? "留空保留原密钥；更换接口地址时请重新填写或选择清除。"
    : "使用无鉴权的本地服务时，可填写任意占位值。";
  $("#model-clear-key-label").hidden = !profile?.has_api_key;
  $("#model-form-error").hidden = true;
  $("#model-dialog").showModal();
  $("#model-name").focus();
}

function applyModelPreset() {
  const presets = {
    qwen: { name: "Qwen3", base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1", model: "qwen3-32b", extra_body: { enable_thinking: false } },
    deepseek: { name: "DeepSeek", base_url: "https://api.deepseek.com", model: "deepseek-chat", extra_body: {} },
  };
  const preset = presets[$("#model-preset").value];
  if (!preset) return;
  $("#model-name").value = preset.name;
  $("#model-base-url").value = preset.base_url;
  $("#model-id").value = preset.model;
  $("#model-extra-body").value = JSON.stringify(preset.extra_body, null, 2);
}

async function saveModel() {
  const error = $("#model-form-error");
  const button = $("#save-model");
  error.hidden = true;
  let extraBody;
  try {
    extraBody = JSON.parse($("#model-extra-body").value || "{}");
    if (!extraBody || Array.isArray(extraBody) || typeof extraBody !== "object") throw new Error();
  } catch {
    error.textContent = "额外请求参数必须是有效的 JSON 对象。";
    error.hidden = false;
    return;
  }
  const body = {
    name: $("#model-name").value.trim(), base_url: $("#model-base-url").value.trim(),
    model: $("#model-id").value.trim(), api_key: $("#model-api-key").value.trim() || null,
    clear_api_key: $("#model-clear-key").checked, extra_body: extraBody,
    max_output_tokens: Number($("#model-max-output-tokens").value),
  };
  button.disabled = true;
  try {
    const id = state.editingModelId;
    await api(id ? `/api/models/${encodeURIComponent(id)}` : "/api/models", { method: id ? "PUT" : "POST", body });
    $("#model-dialog").close();
    await Promise.all([refreshModels(), refreshOverview()]);
    notify(id ? "模型配置已更新" : "模型已添加");
  } catch (failure) {
    error.textContent = failure.message;
    error.hidden = false;
  } finally {
    button.disabled = false;
  }
}

async function testModel(profile, button) {
  button.disabled = true;
  button.textContent = "测试中…";
  try {
    await api(`/api/models/${encodeURIComponent(profile.id)}/test`, { method: "POST" });
    notify(`${profile.name} 连接成功`);
  } finally {
    button.disabled = false;
    button.textContent = "测试连接";
  }
}

async function setDefaultModel(profile) {
  await api(`/api/models/${encodeURIComponent(profile.id)}/default`, { method: "PUT" });
  await Promise.all([refreshModels(), refreshOverview()]);
  notify(`已将 ${profile.name} 设为默认模型`);
}

async function deleteModel(profile) {
  if (!confirm(`确定删除模型“${profile.name}”及其保存的密钥吗？`)) return;
  await api(`/api/models/${encodeURIComponent(profile.id)}`, { method: "DELETE" });
  await refreshModels();
  notify("模型已删除");
}

function embeddingSwitching() {
  return ["queued", "running"].includes(state.embeddingSwitch.status);
}

async function refreshEmbeddingModels() {
  const result = await api("/api/embedding-models");
  state.embeddingModels = result.items;
  state.embeddingSwitch = result.switch;
  renderEmbeddingModels();
  renderEmbeddingProgress();
  clearTimeout(state.embeddingPollTimer);
  if (embeddingSwitching()) state.embeddingPollTimer = setTimeout(() => pollEmbeddingSwitch().catch(showError), 1200);
}

function renderEmbeddingModels() {
  const list = $("#embedding-model-list");
  list.replaceChildren();
  $("#add-embedding-model").disabled = embeddingSwitching();
  $("#reindex-documents").disabled = embeddingSwitching();
  for (const profile of state.embeddingModels) {
    const card = document.createElement("article");
    card.className = "model-card";
    const local = profile.backend === "local";
    const location = local ? profile.model_path : profile.base_url;
    const keyState = local ? "本地运行，无需 API 密钥" : profile.has_api_key ? "密钥已配置" : "密钥待配置";
    card.innerHTML = `<div class="model-card-head"><span class="model-avatar">${icon("model")}</span><div class="model-card-title"><strong>${escapeHtml(profile.name)}</strong><small>${local ? "本地向量模型" : "OpenAI 兼容向量接口"}</small></div>${profile.is_active ? '<span class="model-badge">使用中</span>' : ""}</div><div class="model-meta"><div class="model-meta-row"><span>模型 ID</span><strong>${escapeHtml(profile.model)}</strong></div><div class="model-meta-row"><span>${local ? "模型目录" : "接口地址"}</span><strong>${escapeHtml(location)}</strong></div><div class="model-meta-row"><span>向量维度</span><strong>${escapeHtml(profile.dimensions)}</strong></div><div class="model-key-state${!local && !profile.has_api_key ? " unconfigured" : ""}">${keyState}</div></div><div class="model-actions"><button type="button" class="button primary embedding-use">切换使用</button><button type="button" class="button secondary embedding-test">测试模型</button><button type="button" class="button secondary embedding-edit">编辑</button><button type="button" class="button secondary embedding-delete">删除</button></div>`;
    card.querySelector(".embedding-use").disabled = profile.is_active || embeddingSwitching();
    card.querySelector(".embedding-test").disabled = embeddingSwitching() || (!local && !profile.has_api_key);
    card.querySelector(".embedding-edit").disabled = profile.is_active || embeddingSwitching();
    card.querySelector(".embedding-delete").disabled = profile.is_active || embeddingSwitching();
    card.querySelector(".embedding-use").addEventListener("click", () => activateEmbedding(profile).catch(showError));
    card.querySelector(".embedding-test").addEventListener("click", (event) => testEmbedding(profile, event.currentTarget).catch(showError));
    card.querySelector(".embedding-edit").addEventListener("click", () => openEmbeddingForm(profile));
    card.querySelector(".embedding-delete").addEventListener("click", () => deleteEmbedding(profile).catch(showError));
    list.append(card);
  }
}

function renderEmbeddingProgress() {
  const progress = state.embeddingSwitch;
  $("#embedding-progress").hidden = progress.status === "idle";
  const labels = { queued: "等待重建", running: "正在重建向量索引", completed: "向量索引重建完成", failed: "向量索引重建失败", cancelled: "向量索引重建已取消" };
  $("#embedding-progress-label").textContent = labels[progress.status] || progress.status;
  $("#embedding-progress-count").textContent = `${progress.completed || 0} / ${progress.total || 0} 份`;
  $("#embedding-progress-bar").style.width = `${progress.total ? progress.completed / progress.total * 100 : progress.status === "completed" ? 100 : 0}%`;
  $("#embedding-progress-detail").textContent = progress.error || (embeddingSwitching() ? "重建期间可继续检索，文档增删将在完成后继续。" : "");
}

async function pollEmbeddingSwitch() {
  state.embeddingSwitch = await api("/api/embedding-models/switch/status");
  renderEmbeddingProgress();
  if (embeddingSwitching()) {
    state.embeddingPollTimer = setTimeout(() => pollEmbeddingSwitch().catch(showError), 1200);
  } else {
    state.embeddingPollTimer = null;
    await Promise.all([refreshEmbeddingModels(), refreshOverview()]);
    if (state.embeddingSwitch.status === "completed") notify("向量索引重建完成");
    if (state.embeddingSwitch.error) notify(state.embeddingSwitch.error, true);
  }
}

function updateEmbeddingFields() {
  const local = $("#embedding-backend").value === "local";
  $$(".embedding-local-field").forEach((label) => { label.hidden = !local; });
  $$(".embedding-api-field").forEach((label) => { label.hidden = local; });
  $("#embedding-path").required = local;
  $("#embedding-base-url").required = !local;
  const editing = state.embeddingModels.find((item) => item.id === state.editingEmbeddingId);
  $("#embedding-clear-key-label").hidden = !editing?.has_api_key;
}

function openEmbeddingForm(profile = null) {
  state.editingEmbeddingId = profile?.id || "";
  $("#embedding-form").reset();
  $("#embedding-form-title").textContent = profile ? "编辑向量模型" : "添加向量模型";
  $("#embedding-name").value = profile?.name || "";
  $("#embedding-backend").value = profile?.backend || "local";
  $("#embedding-id").value = profile?.model || "";
  $("#embedding-dimensions").value = profile?.dimensions || 1024;
  $("#embedding-path").value = profile?.model_path || "";
  $("#embedding-device").value = profile?.device || "auto";
  $("#embedding-pooling").value = profile?.pooling || "cls";
  $("#embedding-max-length").value = profile?.max_length || 1024;
  $("#embedding-base-url").value = profile?.base_url || "";
  $("#embedding-batch-size").value = profile?.batch_size || 4;
  $("#embedding-instruction").value = profile?.query_instruction || "";
  $("#embedding-api-key").disabled = false;
  $("#embedding-api-key").placeholder = profile?.has_api_key ? "留空表示保留原密钥" : "填写向量服务密钥";
  $("#embedding-key-help").textContent = profile?.has_api_key ? "更换接口地址时请重新填写或清除密钥。" : "无鉴权的本地兼容接口可使用任意占位值。";
  $("#embedding-form-error").hidden = true;
  updateEmbeddingFields();
  $("#embedding-dialog").showModal();
  $("#embedding-name").focus();
}

async function saveEmbedding() {
  const id = state.editingEmbeddingId;
  const body = {
    name: $("#embedding-name").value.trim(), backend: $("#embedding-backend").value,
    model: $("#embedding-id").value.trim(), dimensions: Number($("#embedding-dimensions").value),
    model_path: $("#embedding-path").value.trim(), device: $("#embedding-device").value,
    pooling: $("#embedding-pooling").value, max_length: Number($("#embedding-max-length").value),
    base_url: $("#embedding-base-url").value.trim(), api_key: $("#embedding-api-key").value.trim() || null,
    clear_api_key: $("#embedding-clear-key").checked, batch_size: Number($("#embedding-batch-size").value),
    query_instruction: $("#embedding-instruction").value.trim(),
  };
  const button = $("#save-embedding");
  button.disabled = true;
  try {
    await api(id ? `/api/embedding-models/${encodeURIComponent(id)}` : "/api/embedding-models", { method: id ? "PUT" : "POST", body });
    $("#embedding-dialog").close();
    await refreshEmbeddingModels();
    notify(id ? "向量模型已更新" : "向量模型已添加");
  } catch (error) {
    $("#embedding-form-error").textContent = error.message;
    $("#embedding-form-error").hidden = false;
  } finally {
    button.disabled = false;
  }
}

async function testEmbedding(profile, button) {
  button.disabled = true;
  button.textContent = "测试中…";
  try {
    const result = await api(`/api/embedding-models/${encodeURIComponent(profile.id)}/test`, { method: "POST" });
    notify(`${profile.name} 测试成功，向量维度 ${result.dimensions}`);
  } finally {
    button.disabled = false;
    button.textContent = "测试模型";
  }
}

async function activateEmbedding(profile) {
  if (!confirm(`切换到“${profile.name}”需要重新建立全部文档的向量索引。重建期间可以继续检索，文档增删将等待完成。确定继续吗？`)) return;
  await api(`/api/embedding-models/${encodeURIComponent(profile.id)}/activate`, { method: "POST" });
  await refreshEmbeddingModels();
}

async function deleteEmbedding(profile) {
  if (!confirm(`确定删除向量模型“${profile.name}”及其保存的密钥吗？`)) return;
  await api(`/api/embedding-models/${encodeURIComponent(profile.id)}`, { method: "DELETE" });
  await refreshEmbeddingModels();
  notify("向量模型已删除");
}

async function refreshDocuments(reset = false) {
  if (reset) {
    state.documentCursor = null;
    state.documentPrevious = [];
  }
  const requestId = ++state.documentRequest;
  const parameters = new URLSearchParams({ query: $("#document-filter").value.trim(), limit: "50" });
  if (state.documentCursor) parameters.set("cursor", state.documentCursor);
  const result = await api(`/api/documents?${parameters}`);
  if (requestId !== state.documentRequest) return;
  state.documents = [...(state.documentCursor ? [] : result.ingestion), ...result.items];
  clearTimeout(state.documentTimer);
  if (result.processing) {
    state.documentTimer = setTimeout(() => {
      if ($("#view-documents").classList.contains("active")) refreshDocuments().catch(showError);
    }, 1500);
  }
  if (state.documentProcessing && !result.processing) refreshOverview().catch(showError);
  state.documentProcessing = result.processing;
  state.documentNext = result.next_cursor;
  renderDocuments();
  await refreshOverview();
}

function renderDocuments() {
  const query = $("#document-filter").value.trim().toLowerCase();
  const documents = state.documents;
  const body = $("#document-rows");
  body.replaceChildren();
  for (const document of documents) {
    const row = window.document.createElement("tr");
    const ready = document.status === "ready";
    const processing = document.status === "processing";
    const label = { ready: "就绪", processing: "处理中", failed: "入库失败" }[document.status];
    const detail = ready ? `${document.pages} 页 / ${document.chunk_count} 片段` : document.error ?? "正在排队或建立索引";
    const scanned = document.skipped_scanned_pages.length ? `跳过扫描页：${document.skipped_scanned_pages.join("、")}` : "";
    row.innerHTML = `<td><div class="document-name"><span class="file-icon">${icon("file")}</span><div>${escapeHtml(document.filename)}<div class="file-meta">${escapeHtml(document.id)}</div></div></div></td><td>${label}<div class="file-meta">${escapeHtml(detail)}${scanned ? `<br>${escapeHtml(scanned)}` : ""}</div></td><td>${escapeHtml(formatDate(document.created_at))}</td><td class="right"></td>`;
    const actions = row.lastElementChild;
    if (ready) {
      actions.innerHTML = `<button class="icon-button download" title="下载原文" aria-label="下载原文">${icon("download")}</button><button class="button secondary replace" type="button">覆盖</button>`;
      actions.querySelector(".download").addEventListener("click", () => downloadDocument(document).catch(showError));
      actions.querySelector(".replace").addEventListener("click", () => {
        if (!confirm(`选择新文件以覆盖“${document.filename}”。新版本就绪前仍可检索旧版本。`)) return;
        const picker = window.document.createElement("input");
        picker.type = "file";
        picker.accept = $("#document-file").accept;
        picker.addEventListener("change", () => uploadFiles([...picker.files], document.id).catch(showError));
        picker.click();
      });
    }
    if (!processing) {
      actions.insertAdjacentHTML("beforeend", `<button class="icon-button delete" title="删除记录" aria-label="删除记录">${icon("trash")}</button>`);
      actions.querySelector(".delete").addEventListener("click", () => deleteDocument(document).catch(showError));
    }
    body.append(row);
  }
  $("#documents-empty").hidden = documents.length > 0;
  $("#documents-empty strong").textContent = query ? "没有匹配的文档" : "暂无文档";
  $("#documents-empty p").textContent = query ? "试试其他文档名称或编号。" : "上传文档或载入演示资料后开始提问。";
  $("#documents-footer").textContent = `当前页 ${documents.length} 份文档`;
  $("#documents-previous").disabled = !state.documentPrevious.length;
  $("#documents-next").disabled = !state.documentNext;
}

async function downloadDocument(document) {
  const headers = state.accessKey ? { "X-Access-Key": state.accessKey } : {};
  const response = await fetch(`/api/documents/${encodeURIComponent(document.id)}/file`, { headers });
  if (!response.ok) throw new Error("下载失败，请检查文档是否存在");
  const url = URL.createObjectURL(await response.blob());
  const link = window.document.createElement("a");
  link.href = url;
  link.download = document.filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function deleteDocument(document) {
  if (!confirm(`确定删除“${document.filename}”及其检索索引吗？`)) return;
  await api(`/api/documents/${encodeURIComponent(document.id)}`, { method: "DELETE" });
  notify("文档已删除");
  await refreshDocuments();
}

async function uploadFiles(files, replaceId = null) {
  const button = $("#upload-button");
  button.disabled = true;
  let succeeded = 0;
  const errors = [];
  try {
    for (const file of files) {
      button.textContent = `正在上传 ${succeeded + errors.length + 1} / ${files.length}`;
      const data = new FormData();
      data.append("file", file);
      try {
        const query = replaceId ? `?replace_id=${encodeURIComponent(replaceId)}` : "";
        await api(`/api/documents${query}`, { method: "POST", body: data });
        succeeded += 1;
      } catch (error) { errors.push(`${file.name}：${error.message}`); }
    }
    await Promise.all([refreshDocuments(true), refreshOverview()]);
    const messages = [`已受理 ${succeeded} 份文档，后台正在入库`];
    if (errors.length) messages.push(errors.join("；"));
    notify(messages.join("；"), errors.length > 0);
  } finally {
    button.disabled = false;
    button.innerHTML = `${icon("upload")}上传文档`;
    $("#document-file").value = "";
  }
}

async function loadDemo(button) {
  const label = button.textContent;
  const dataset = button.dataset.sample;
  const title = dataset === "hard" ? "挑战资料" : "演示资料";
  if (!confirm(`将载入虚构${title}，并使用当前向量模型。继续吗？`)) return;
  const samples = $$("[data-sample]");
  samples.forEach((sample) => { sample.disabled = true; });
  button.textContent = "正在载入…";
  try {
    const result = await api(`/api/demo/load?dataset=${encodeURIComponent(dataset)}`, { method: "POST" });
    await refreshDocuments(true);
    notify(`已载入 ${result.added} 份，已存在 ${result.skipped} 份`);
  } finally {
    samples.forEach((sample) => { sample.disabled = false; });
    button.textContent = label;
  }
}

async function importGolden(file) {
  if (!confirm("导入将替换当前业务评估集，确定继续吗？")) return;
  const data = new FormData();
  data.append("file", file);
  const result = await api("/api/evaluations/datasets/business", { method: "POST", body: data });
  $("#eval-dataset").value = "business";
  await refreshEvaluation();
  notify(`已导入 ${result.count} 条业务问题`);
  $("#golden-file").value = "";
}

function updateDatasetNotice() {
  const notices = {
    demo: "模拟问题和示例文档仅用于演示，不代表真实业务效果。",
    hard: "请先在知识库载入挑战资料。包含近似合同版本、条款编号及口语改写，内容均为虚构。",
    business: "请确认问题及相关文档标注来自真实业务资料。",
  };
  $("#dataset-notice span:last-child").textContent = notices[$("#eval-dataset").value];
}

async function refreshEvaluation() {
  const [datasets, runs] = await Promise.all([api("/api/evaluations/datasets"), api("/api/evaluations/runs")]);
  for (const item of datasets.items) {
    const option = $(`#eval-dataset option[value="${item.id}"]`);
    if (option) option.textContent = `${item.name} · ${item.count} 题`;
  }
  state.runs = runs.items;
  renderRuns();
  updateComparison();
  const running = state.runs.find((run) => ["queued", "running"].includes(run.status));
  if (running && !state.pollTimer) pollRun(running.id);
  if (!state.selectedRun) {
    const latest = state.runs.find((run) => run.status === "completed");
    if (latest) await selectRun(latest.id);
  }
}

function percent(value) { return `${(value * 100).toFixed(1)}%`; }

function renderRuns() {
  const list = $("#run-list");
  list.replaceChildren();
  $("#run-count").textContent = `${state.runs.length} 次`;
  if (!state.runs.length) {
    list.innerHTML = `<div class="run-empty">还没有评估记录</div>`;
    return;
  }
  const names = { hybrid: "混合检索", keyword: "关键词检索", vector: "向量检索" };
  const statuses = { queued: "准备中", running: "运行中", failed: "失败", cancelled: "已取消" };
  for (const run of state.runs) {
    const button = document.createElement("button");
    button.className = `run-row${state.selectedRun === run.id ? " selected" : ""}`;
    const dataset = { demo: "模拟数据", hard: "挑战评估集", business: "业务数据" }[run.dataset];
    const title = `${names[run.strategy]}${run.rerank ? " + 重排序" : ""}`;
    button.innerHTML = `<span class="run-icon">${icon("chart")}</span><span class="run-name">${escapeHtml(title)}<small>${dataset} · Top ${run.top_k} · ${escapeHtml(formatDate(run.created_at))}</small></span><span class="${run.metrics ? "run-result" : "run-status"}">${run.metrics ? percent(run.metrics.recall) : escapeHtml(statuses[run.status] || run.status)}</span>`;
    button.addEventListener("click", () => selectRun(run.id).catch(showError));
    list.append(button);
  }
}

async function selectRun(id) {
  const run = await api(`/api/evaluations/runs/${id}`);
  state.selectedRun = id;
  if (run.metrics) {
    $("#metric-hit").textContent = percent(run.metrics.hit_rate);
    $("#metric-recall").textContent = percent(run.metrics.recall);
    $("#metric-mrr").textContent = run.metrics.mrr.toFixed(3);
    $("#metric-ndcg").textContent = decimalMetric(run.metrics.ndcg);
    $("#metric-avg-latency").textContent = latencyMetric(run.metrics.avg_latency_ms);
    $("#metric-latency").textContent = `${Math.round(run.metrics.p95_latency_ms)} ms`;
    state.selectedCases = run.results || [];
    state.casePage = 0;
    $("#case-card").hidden = false;
    renderCases();
  } else {
    ["#metric-hit", "#metric-recall", "#metric-mrr", "#metric-ndcg", "#metric-avg-latency", "#metric-latency"].forEach((selector) => { $(selector).textContent = "—"; });
    if (run.error) notify(run.error, true);
    state.selectedCases = [];
    $("#case-card").hidden = true;
  }
  renderRuns();
  updateComparison();
}

function renderCases() {
  const rows = $("#case-rows");
  const items = state.selectedCases.filter((item) => $("#case-filter").value === "all" || item.recall < 1);
  const pageSize = 20;
  const pages = Math.max(1, Math.ceil(items.length / pageSize));
  state.casePage = Math.min(state.casePage, pages - 1);
  const start = state.casePage * pageSize;
  rows.replaceChildren();
  for (const item of items.slice(start, start + pageSize)) {
    const row = document.createElement("tr");
    const relevant = item.relevant_document_ids.map(escapeHtml).join("、");
    const retrieved = item.retrieved_document_ids.map(escapeHtml).join("、") || "无结果";
    row.innerHTML = `<td class="case-question">${escapeHtml(item.question)}<span class="case-id">${escapeHtml(item.id)}</span></td><td class="case-ids">标注：${relevant}<details><summary>查看检索结果</summary>${retrieved}</details></td><td class="case-recall${item.recall < 1 ? " missed" : ""}">${percent(item.recall)}</td><td>${Math.round(item.latency_ms)} ms</td>`;
    rows.append(row);
  }
  if (!items.length) {
    const row = document.createElement("tr");
    row.innerHTML = `<td colspan="4">当前筛选条件下没有问题。</td>`;
    rows.append(row);
  }
  $("#case-count").textContent = items.length ? `第 ${start + 1}–${Math.min(start + pageSize, items.length)} 条，共 ${items.length} 条` : "共 0 条";
  $("#case-previous").disabled = state.casePage === 0;
  $("#case-next").disabled = state.casePage >= pages - 1;
}

function decimalMetric(value) { return Number.isFinite(value) ? value.toFixed(3) : "—"; }
function latencyMetric(value) { return Number.isFinite(value) ? `${Math.round(value)} ms` : "—"; }

function updateComparison() {
  const completed = state.runs.filter((run) => run.status === "completed" && run.metrics);
  const matches = new Map();
  const anchor = completed.find((run) => run.id === state.selectedRun) || completed[0];
  const hint = $("#comparison-result");
  const rows = $("#comparison-rows");
  rows.replaceChildren();
  if (anchor) {
    for (const run of completed) {
      if (run.dataset_hash !== anchor.dataset_hash || run.top_k !== anchor.top_k) continue;
      const key = `${run.strategy}:${run.rerank}`;
      if (!matches.has(key) || run.id === anchor.id) matches.set(key, run);
    }
  }
  $("#comparison-table").hidden = matches.size < 2;
  hint.textContent = matches.size < 2 ? "用同一评估集与 Top K 运行至少两种策略后显示对比。"
    : `相同评估集 · Top ${anchor.top_k} · ${matches.size} 种策略`;
  for (const run of matches.values()) {
    const row = document.createElement("tr");
    const strategy = { hybrid: "混合", keyword: "关键词", vector: "向量" }[run.strategy];
    const metrics = run.metrics;
    for (const value of [`${strategy}${run.rerank ? " + 重排" : ""}`, percent(metrics.hit_rate), percent(metrics.recall),
      decimalMetric(metrics.mrr), decimalMetric(metrics.ndcg), latencyMetric(metrics.avg_latency_ms), latencyMetric(metrics.p95_latency_ms)]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    rows.append(row);
  }
}

async function startEvaluation() {
  const button = $("#run-evaluation");
  button.disabled = true;
  try {
    const run = await api("/api/evaluations/runs", { method: "POST", body: {
      dataset: $("#eval-dataset").value, strategy: $("#eval-strategy").value,
      rerank: $("#eval-rerank").checked, top_k: Number($("#eval-top-k").value),
    } });
    await pollRun(run.id);
  } catch (error) {
    button.disabled = false;
    throw error;
  }
}

async function pollRun(id) {
  clearTimeout(state.pollTimer);
  state.pollTimer = null;
  const progress = $("#evaluation-progress");
  progress.hidden = false;
  $("#run-evaluation").disabled = true;
  try {
    const run = await api(`/api/evaluations/runs/${id}`);
    $("#progress-label").textContent = run.status === "completed" ? "评估完成" : run.status === "failed" ? "评估失败" : run.status === "cancelled" ? "评估已取消" : "正在评估";
    $("#progress-count").textContent = `${run.completed} / ${run.total}`;
    $("#progress-bar").style.width = `${run.total ? run.completed / run.total * 100 : 0}%`;
    if (["queued", "running"].includes(run.status)) {
      state.pollTimer = setTimeout(() => pollRun(id).catch(showError), 1200);
    } else {
      $("#run-evaluation").disabled = false;
      if (run.error) notify(run.error, true);
      await refreshEvaluation();
      await selectRun(id);
    }
  } catch (error) {
    $("#run-evaluation").disabled = false;
    throw error;
  }
}

function bindEvents() {
  $$(".nav-item").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.view)));
  $("#chat-model-select").addEventListener("change", (event) => chooseChatModel(event.target.value));
  $("#add-model").addEventListener("click", () => openModelForm());
  $("#model-preset").addEventListener("change", applyModelPreset);
  $("#model-clear-key").addEventListener("change", (event) => {
    $("#model-api-key").disabled = event.target.checked;
    if (event.target.checked) $("#model-api-key").value = "";
  });
  $("#close-model-dialog").addEventListener("click", () => $("#model-dialog").close());
  $("#cancel-model").addEventListener("click", () => $("#model-dialog").close());
  $("#model-form").addEventListener("submit", (event) => { event.preventDefault(); saveModel(); });
  $("#reindex-documents").addEventListener("click", async () => {
    if (!confirm("用当前模型和分块配置从原件重建整个索引？重建期间可以继续检索。")) return;
    try {
      await api("/api/documents/reindex", { method: "POST" });
      await refreshEmbeddingModels();
    } catch (error) { showError(error); }
  });
  $("#add-embedding-model").addEventListener("click", () => openEmbeddingForm());
  $("#embedding-backend").addEventListener("change", updateEmbeddingFields);
  $("#embedding-clear-key").addEventListener("change", (event) => {
    $("#embedding-api-key").disabled = event.target.checked;
    if (event.target.checked) $("#embedding-api-key").value = "";
  });
  $("#close-embedding-dialog").addEventListener("click", () => $("#embedding-dialog").close());
  $("#cancel-embedding").addEventListener("click", () => $("#embedding-dialog").close());
  $("#embedding-form").addEventListener("submit", (event) => { event.preventDefault(); saveEmbedding(); });
  $("#chat-form").addEventListener("submit", (event) => { event.preventDefault(); sendQuestion($("#question-input").value); });
  $("#question-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("#chat-form").requestSubmit(); }
  });
  $$(".suggestion").forEach((button) => button.addEventListener("click", () => { $("#question-input").value = button.dataset.question; $("#question-input").focus(); }));
  $("#new-chat").addEventListener("click", newSession);
  $("#stop-chat").addEventListener("click", () => {
    state.chatController?.abort();
    updateChatControls();
  });
  $("#upload-button").addEventListener("click", () => $("#document-file").click());
  $("#document-file").addEventListener("change", (event) => uploadFiles([...event.target.files]).catch(showError));
  let filterTimer;
  $("#document-filter").addEventListener("input", () => {
    clearTimeout(filterTimer);
    filterTimer = setTimeout(() => refreshDocuments(true).catch(showError), 250);
  });
  $("#documents-next").addEventListener("click", () => {
    if (!state.documentNext) return;
    state.documentPrevious.push(state.documentCursor);
    state.documentCursor = state.documentNext;
    refreshDocuments().catch(showError);
  });
  $("#documents-previous").addEventListener("click", () => {
    if (!state.documentPrevious.length) return;
    state.documentCursor = state.documentPrevious.pop();
    refreshDocuments().catch(showError);
  });
  $$("[data-sample]").forEach((button) => button.addEventListener("click", () => loadDemo(button).catch(showError)));
  $("#import-golden").addEventListener("click", () => $("#golden-file").click());
  $("#golden-file").addEventListener("change", (event) => { if (event.target.files[0]) importGolden(event.target.files[0]).catch(showError); });
  $("#eval-dataset").addEventListener("change", updateDatasetNotice);
  $("#run-evaluation").addEventListener("click", () => startEvaluation().catch(showError));
  $("#case-filter").addEventListener("change", () => { state.casePage = 0; renderCases(); });
  $("#case-previous").addEventListener("click", () => { state.casePage -= 1; renderCases(); });
  $("#case-next").addEventListener("click", () => { state.casePage += 1; renderCases(); });
  $("#change-key").addEventListener("click", authDialog);
  $("#auth-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    state.accessKey = $("#access-key").value;
    sessionStorage.setItem("knowledge-access-key", state.accessKey);
    try {
      await api("/api/overview");
      $("#auth-error").hidden = true;
      $("#auth-dialog").close();
      await initializeWorkspace();
    } catch (error) {
      $("#auth-error").textContent = error.message;
      $("#auth-error").hidden = false;
    }
  });
}

async function initializeWorkspace() {
  await Promise.all([refreshOverview(), loadHistory(), refreshSessions(), refreshModels(), refreshEmbeddingModels()]);
  $("#change-key").hidden = !state.authRequired;
}

async function initialize() {
  bindEvents();
  try {
    const health = await api("/api/health");
    state.authRequired = health.auth_required;
    if (state.authRequired && !state.accessKey) { authDialog(); return; }
    await initializeWorkspace();
  } catch (error) {
    $("#sidebar-mode").textContent = "连接异常";
    $("#sidebar-service").textContent = "请检查服务状态";
    $("#sidebar-dot").classList.add("offline");
    showError(error);
  }
}

initialize();
