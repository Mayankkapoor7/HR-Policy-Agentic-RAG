const chatStream = document.getElementById('chat');
const welcomeHero = document.getElementById('welcomeHero');
const chatForm = document.getElementById('chatForm');
const questionInput = document.getElementById('question');
const sendBtn = document.getElementById('sendBtn');
const traceList = document.getElementById('trace');
const sourceUsedEl = document.getElementById('sourceUsed');
const latencyMetricEl = document.getElementById('latencyMetric');
const inspectorCitationsEl = document.getElementById('inspectorCitations');
const workspaceEl = document.getElementById('workspace');
const toggleInspectorBtn = document.getElementById('toggleInspector');
const clearChatBtn = document.getElementById('clearChatBtn');
const themeToggleBtn = document.getElementById('themeToggle');
const healthChip = document.getElementById('healthChip');
const healthText = document.getElementById('healthText');

const SOURCE_META = {
  private_kb: { label: 'Internal Policy KB', badgeClass: 'badge-kb' },
  web_search: { label: 'External Web Search', badgeClass: 'badge-web' },
  direct: { label: 'Direct Response', badgeClass: 'badge-direct' },
  insufficient_evidence: { label: 'Insufficient Evidence', badgeClass: 'badge-insufficient' },
};

function escapeHtml(value = '') {
  return String(value).replace(/[&<>'"]/g, (ch) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' }[ch]
  ));
}

function renderRichText(raw = '') {
  const escaped = escapeHtml(raw);
  const withInline = escaped
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>');

  const blocks = withInline.split(/\n{2,}/);
  return blocks.map((block) => {
    const lines = block.split('\n');
    const isUnordered = lines.every((line) => /^\s*[-*]\s+/.test(line));
    const isOrdered = lines.every((line) => /^\s*\d+\.\s+/.test(line));
    if (isUnordered) {
      const items = lines.map((line) => `<li>${line.replace(/^\s*[-*]\s+/, '')}</li>`).join('');
      return `<ul>${items}</ul>`;
    }
    if (isOrdered) {
      const items = lines.map((line) => `<li>${line.replace(/^\s*\d+\.\s+/, '')}</li>`).join('');
      return `<ol>${items}</ol>`;
    }
    return `<p>${lines.join('<br>')}</p>`;
  }).join('');
}

function getSourceInfo(sourceKey) {
  return SOURCE_META[sourceKey] || { label: sourceKey || 'Unknown', badgeClass: 'badge-direct' };
}

function appendMessage(role, text, options = {}) {
  const { source = '', citations = [], latencySec = null, cached = false } = options;
  const row = document.createElement('div');
  row.className = `msg-row ${role}`;

  const avatar = document.createElement('div');
  avatar.className = 'msg-avatar';
  avatar.textContent = role === 'user' ? 'YOU' : 'PP';

  const card = document.createElement('div');
  card.className = 'msg-card';

  const body = document.createElement('div');
  body.className = 'msg-body';
  body.innerHTML = renderRichText(text);
  card.appendChild(body);

  if (role === 'assistant') {
    if (citations.length) {
      const citesWrap = document.createElement('div');
      citesWrap.className = 'msg-citations';
      citations.forEach((cite) => {
        const el = document.createElement(cite.url ? 'a' : 'span');
        el.className = 'cite-pill';
        el.textContent = cite.title || cite.url || 'Reference';
        if (cite.url) {
          el.href = cite.url;
          el.target = '_blank';
          el.rel = 'noopener noreferrer';
        }
        citesWrap.appendChild(el);
      });
      card.appendChild(citesWrap);
    }

    const meta = document.createElement('div');
    meta.className = 'msg-meta';

    const badges = document.createElement('div');
    badges.className = 'meta-badges';
    if (source) {
      const info = getSourceInfo(source);
      const badge = document.createElement('span');
      badge.className = `source-badge ${info.badgeClass}`;
      badge.textContent = info.label;
      badges.appendChild(badge);
    }
    if (latencySec !== null) {
      const lat = document.createElement('span');
      lat.className = 'latency-pill';
      lat.textContent = `${latencySec.toFixed(2)}s`;
      badges.appendChild(lat);
    }
    if (cached) {
      const cacheBadge = document.createElement('span');
      cacheBadge.className = 'cache-pill';
      cacheBadge.textContent = 'Redis Cached';
      badges.appendChild(cacheBadge);
    }

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'copy-btn';
    copyBtn.textContent = 'Copy';
    copyBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(text);
        copyBtn.textContent = 'Copied';
        setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1400);
      } catch {
        copyBtn.textContent = 'Unavailable';
      }
    });

    meta.appendChild(badges);
    meta.appendChild(copyBtn);
    card.appendChild(meta);
  }

  row.appendChild(avatar);
  row.appendChild(card);
  chatStream.appendChild(row);
  chatStream.scrollTop = chatStream.scrollHeight;
}

function renderInspector(trace = [], citations = [], sourceKey = 'Idle', latencySec = null, cached = false) {
  const info = getSourceInfo(sourceKey);
  sourceUsedEl.textContent = sourceKey === 'Idle' || sourceKey === 'Running...' || sourceKey === 'Error'
    ? sourceKey
    : info.label;
  latencyMetricEl.textContent = latencySec !== null
    ? `${latencySec.toFixed(2)}s${cached ? ' (Cached)' : ''}`
    : '—';

  if (trace.length) {
    traceList.innerHTML = trace
      .map((step, i) => `<li class="timeline-step"><span class="step-index">${i + 1}</span><span>${escapeHtml(step)}</span></li>`)
      .join('');
  } else {
    traceList.innerHTML = '<li class="timeline-empty">Submit a question to inspect routing and retrieval steps.</li>';
  }

  if (citations.length) {
    inspectorCitationsEl.innerHTML = citations.map((c) => {
      const kind = c.type === 'web' ? 'Web Source' : 'Internal KB';
      const label = escapeHtml(c.title || c.url || 'Source');
      if (c.url) {
        return `<a class="citation-card" href="${escapeHtml(c.url)}" target="_blank" rel="noopener noreferrer"><span class="citation-kind">${kind}</span>${label}</a>`;
      }
      return `<div class="citation-card"><span class="citation-kind">${kind}</span>${label}</div>`;
    }).join('');
  } else {
    inspectorCitationsEl.innerHTML = '<div class="timeline-empty">No citations for this turn.</div>';
  }
}

async function askAgent(promptText) {
  if (welcomeHero) {
    welcomeHero.style.display = 'none';
  }
  appendMessage('user', promptText);
  questionInput.value = '';
  questionInput.style.height = 'auto';
  renderInspector(['Routing & evaluating knowledge sources...'], [], 'Running...', null);

  sendBtn.disabled = true;
  sendBtn.textContent = 'Thinking...';
  const started = performance.now();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: promptText }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Request failed');

    const elapsed = (performance.now() - started) / 1000;
    appendMessage('assistant', data.answer || '', {
      source: data.source_used,
      citations: data.citations || [],
      latencySec: elapsed,
      cached: Boolean(data.cached),
    });
    renderInspector(
      data.trace || [],
      data.citations || [],
      data.source_used,
      elapsed,
      Boolean(data.cached),
    );
  } catch (err) {
    appendMessage('assistant', `Error: ${err.message}`, { source: 'insufficient_evidence' });
    renderInspector(['Execution failed before completion.'], [], 'Error', null);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = 'Send';
  }
}

async function checkServiceHealth() {
  try {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error('Unhealthy');
    const data = await res.json();
    healthChip.classList.add('online');
    const cacheBackend = data?.cache?.backend;
    healthText.textContent = cacheBackend === 'redis'
      ? 'Service Online · Redis'
      : (cacheBackend === 'redis-local-fallback' ? 'Service Online · Cache Ready' : 'Service Online');
  } catch {
    healthChip.classList.add('offline');
    healthText.textContent = 'Service Offline';
  }
}

chatForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = questionInput.value.trim();
  if (q) askAgent(q);
});

questionInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    const q = questionInput.value.trim();
    if (q) askAgent(q);
  }
});

questionInput.addEventListener('input', () => {
  questionInput.style.height = 'auto';
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 140)}px`;
});

document.querySelectorAll('.prompt-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    const prompt = btn.dataset.prompt || btn.textContent.trim();
    if (prompt) askAgent(prompt);
  });
});

toggleInspectorBtn.addEventListener('click', () => {
  const collapsed = workspaceEl.classList.toggle('inspector-collapsed');
  toggleInspectorBtn.setAttribute('aria-expanded', String(!collapsed));
});

clearChatBtn.addEventListener('click', () => {
  chatStream.querySelectorAll('.msg-row').forEach((row) => row.remove());
  if (welcomeHero) welcomeHero.style.display = 'block';
  renderInspector([], [], 'Idle', null);
});

// Upload Modal
const uploadModal = document.getElementById('uploadModal');
const openUploadBtn = document.getElementById('openUpload');
const closeUploadBtn = document.getElementById('closeUpload');
const fileInput = document.getElementById('fileInput');
const fileNameLabel = document.getElementById('fileNameLabel');
const uploadBtn = document.getElementById('uploadBtn');
const uploadStatus = document.getElementById('uploadStatus');

openUploadBtn.addEventListener('click', () => uploadModal.classList.remove('hidden'));
closeUploadBtn.addEventListener('click', () => uploadModal.classList.add('hidden'));
uploadModal.addEventListener('click', (e) => {
  if (e.target === uploadModal) uploadModal.classList.add('hidden');
});

fileInput.addEventListener('change', () => {
  const file = fileInput.files[0];
  fileNameLabel.textContent = file ? `${file.name} (${Math.ceil(file.size / 1024)} KB)` : 'Choose a document to chunk and embed';
});

uploadBtn.addEventListener('click', async () => {
  const file = fileInput.files[0];
  const key = document.getElementById('adminKey').value;
  if (!file) {
    uploadStatus.textContent = 'Select a file before uploading.';
    return;
  }
  uploadBtn.disabled = true;
  uploadStatus.textContent = 'Chunking and indexing document...';
  const fd = new FormData();
  fd.append('file', file);
  try {
    const res = await fetch('/api/ingest', {
      method: 'POST',
      headers: { 'X-Admin-Key': key },
      body: fd,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Upload failed');
    uploadStatus.textContent = `Indexed "${data.file}" (${data.chunks} chunks).`;
  } catch (err) {
    uploadStatus.textContent = `Error: ${err.message}`;
  } finally {
    uploadBtn.disabled = false;
  }
});

function applyTheme(theme) {
  if (theme === 'dark') {
    document.documentElement.setAttribute('data-theme', 'dark');
    if (themeToggleBtn) themeToggleBtn.textContent = 'Light';
  } else {
    document.documentElement.removeAttribute('data-theme');
    if (themeToggleBtn) themeToggleBtn.textContent = 'Dark';
  }
  localStorage.setItem('pp_theme', theme);
}

if (themeToggleBtn) {
  const savedTheme = localStorage.getItem('pp_theme') || 'light';
  applyTheme(savedTheme);
  themeToggleBtn.addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    applyTheme(next);
  });
}

checkServiceHealth();
