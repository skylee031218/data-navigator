/* =====================================================================
 * llm.js — LM Studio(로컬 오픈소스 LLM) 연결
 * ---------------------------------------------------------------------
 * LM Studio는 내 컴퓨터에서 LLM을 실행하고, OpenAI와 같은 형식의 API를
 * http://localhost:1234/v1 주소로 열어준다.
 *   GET  /v1/models            → 사용 가능한 모델 목록
 *   POST /v1/chat/completions  → 대화 (tools를 함께 보내면 '도구 호출' 가능)
 *
 * 도구 호출(tool calling) 흐름
 *   ① 사용자 질문 + 도구 설명서(tools)를 LLM에 보낸다
 *   ② LLM이 "linear_regression을 x=흘수_m, y=배수량_t로 실행해줘"라고 답한다 (tool_calls)
 *   ③ 브라우저가 실제 계산을 하고 결과 수치를 role:'tool' 메시지로 돌려준다
 *   ④ LLM이 결과를 읽고 사람 말로 해석한다
 * ===================================================================== */
(function (DN) {
  'use strict';

  class LLMError extends Error {
    constructor(message, kind = 'server') { super(message); this.kind = kind; }
  }

  const L = {
    config: { baseUrl: 'http://localhost:1234/v1', model: '', temperature: 0.3, stream: true, offline: false },
    connected: false,
    models: [],       // [{ id, loaded }]
    LLMError,
  };

  const root = () => L.config.baseUrl.replace(/\/+$/, '');
  
  function connectionError() {
    const page = location.protocol === 'https:' ? ' 웹사이트(https)에서 열었다면 브라우저가 묻는 "로컬 네트워크 접근"을 허용해 주세요.' : '';
    return new LLMError(`LM Studio 서버(${root()})에 연결할 수 없습니다. LM Studio에서 서버와 CORS를 켰는지 확인하세요 (Bionic: 설정 → Local Model API, 예전 버전: Developer 탭). 1234·1235 포트는 자동으로 찾아봤습니다.${page}`, 'connection');
  }

  async function fetchJSON(url, ms) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), ms);
    try {
      const r = await fetch(url, { signal: ctrl.signal });
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return await r.json();
    } finally { clearTimeout(timer); }
  }

  /** 한 주소에서 모델 목록 가져오기 (메모리에 '로드된' 모델을 앞으로) */
  async function listAt(base) {
    const r = base.replace(/\/+$/, ''), api = r.replace(/\/v1$/, '');
    let list = null;
    try {
      // LM Studio 전용 API: 로드 여부(state)까지 알려준다
      const j = await fetchJSON(api + '/api/v0/models', 3000);
      list = (j.data || []).filter((m) => m.type !== 'embeddings').map((m) => ({ id: m.id, loaded: m.state === 'loaded' }));
    } catch (e) { /* 일반 OpenAI 호환 목록으로 대체 */ }
    if (!list) {
      const j = await fetchJSON(r + '/models', 3000);
      list = (j.data || []).map((m) => ({ id: m.id, loaded: false })).filter((m) => !/embed/i.test(m.id));
    }
    return list;
  }

  /**
   * 모델 목록 가져오기. 적어 둔 주소가 안 되면 LM Studio가 자주 쓰는
   * 1234, 1235 포트를 차례로 찾아본다 (과제 3 llm-chat.html 과 같은 방식).
   */
  L.listModels = async () => {
    const tried = [L.config.baseUrl, 'http://localhost:1234/v1', 'http://localhost:1235/v1', 'http://127.0.0.1:1234/v1', 'http://127.0.0.1:1235/v1']
      .map((u) => u.replace(/\/+$/, '')).filter((u, i, a) => u && a.indexOf(u) === i);
    for (const base of tried) {
      try {
        const list = await listAt(base);
        list.sort((a, b) => b.loaded - a.loaded);
        L.models = list;
        L.connected = true;
        L.config.baseUrl = base;
        if (!L.config.model || !list.some((m) => m.id === L.config.model)) L.config.model = (list.find((m) => m.loaded) || list[0] || {}).id || '';
        return list;
      } catch (e) { /* 다음 주소 시도 */ }
    }
    L.connected = false;
    throw connectionError();
  };

  /** <think>…</think> (추론 모델의 생각 과정)과 실제 답변 분리 */
  L.splitThink = (text) => {
    let reasoning = '', answer = text;
    const open = text.indexOf('<think>');
    const close = text.indexOf('</think>');
    if (open !== -1) {
      if (close !== -1) { reasoning = text.slice(open + 7, close); answer = text.slice(0, open) + text.slice(close + 8); }
      else { reasoning = text.slice(open + 7); answer = text.slice(0, open); }
    } else if (close !== -1) {
      reasoning = text.slice(0, close); answer = text.slice(close + 8);
    }
    return { reasoning: reasoning.trim(), answer: answer.replace(/^\s+/, '') };
  };

  /** 인자 JSON 문자열 → 객체 (작은 모델이 만든 약간 깨진 JSON도 최대한 복구) */
  function parseArgs(raw) {
    if (!raw) return {};
    if (typeof raw === 'object') return raw;
    try { return JSON.parse(raw); } catch (e) { /* 아래에서 복구 시도 */ }
    const m = String(raw).match(/\{[\s\S]*\}/);
    if (m) { try { return JSON.parse(m[0]); } catch (e) { /* 계속 */ } }
    try { return JSON.parse(String(raw).replace(/'/g, '"').replace(/,\s*([}\]])/g, '$1')); } catch (e) { return {}; }
  }

  /**
   * 모델이 도구 호출을 정식 형식(tool_calls) 대신 글자로 써버린 경우 찾아내기
   *   <tool_call>{"name": "...", "arguments": {...}}</tool_call>  또는  ```json {...}```
   */
  function textToolCalls(content, known) {
    const calls = [];
    let rest = content;
    const take = (obj, whole) => {
      if (!obj || typeof obj !== 'object') return false;
      const name = obj.name || obj.tool || obj.function?.name || obj.function;
      if (typeof name !== 'string' || !known.includes(name)) return false;
      const args = obj.arguments ?? obj.args ?? obj.parameters ?? obj.function?.arguments ?? {};
      calls.push({ id: 'call_txt_' + calls.length, name, args: parseArgs(args), rawArgs: typeof args === 'string' ? args : JSON.stringify(args) });
      rest = rest.replace(whole, '');
      return true;
    };
    for (const m of content.matchAll(/<tool_call>([\s\S]*?)<\/tool_call>/g)) take(parseArgs(m[1]), m[0]);
    if (!calls.length) for (const m of content.matchAll(/```(?:json)?\s*(\{[\s\S]*?\})\s*```/g)) take(parseArgs(m[1]), m[0]);
    if (!calls.length) {
      const t = content.trim();
      if (t.startsWith('{') && t.endsWith('}')) take(parseArgs(t), t);
    }
    return { calls, rest: rest.trim() };
  }

  /**
   * 대화 요청. stream=true면 글자가 생기는 대로 onText로 알려준다.
   * 반환: { content, reasoning, toolCalls: [{ id, name, args, rawArgs }] }
   */
  L.chat = async (messages, { tools, onText, onReasoning, signal } = {}) => {
    const body = { messages, temperature: Number(L.config.temperature), stream: !!L.config.stream };
    if (L.config.model) body.model = L.config.model;
    if (tools && tools.length) { body.tools = tools; body.tool_choice = 'auto'; }

    let res;
    try {
      res = await fetch(root() + '/chat/completions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal });
    } catch (e) {
      if (e.name === 'AbortError') throw e;
      L.connected = false;
      throw connectionError();
    }
    if (!res.ok) {
      let msg = await res.text();
      try { const j = JSON.parse(msg); msg = j.error?.message || j.error || msg; } catch (e) { /* 그대로 */ }
      if (/no models? loaded|model.*not.*(found|loaded)/i.test(msg)) msg += ' → LM Studio에서 모델을 먼저 로드(Load)하거나 연결 설정에서 모델을 다시 고르세요.';
      if (/context|n_ctx|too long|exceed/i.test(msg)) msg += ' → 대화가 길어졌습니다. "대화 지우기"를 누르거나 LM Studio에서 Context Length를 늘려 주세요.';
      throw new LLMError(`LM Studio 오류 (HTTP ${res.status}): ${String(msg).slice(0, 300)}`);
    }

    let content = '', reasoning = '', calls = [];
    if (!body.stream) {
      const j = await res.json();
      const m = j.choices?.[0]?.message || {};
      content = m.content || '';
      reasoning = m.reasoning_content || m.reasoning || '';
      calls = m.tool_calls || [];
    } else {
      // 서버가 보내는 Server-Sent Events(data: {...}) 줄을 하나씩 읽는다
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf('\n')) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          let j;
          try { j = JSON.parse(data); } catch (e) { continue; }
          if (j.error) throw new LLMError('LM Studio 오류: ' + (j.error.message || j.error));
          const d = j.choices?.[0]?.delta || {};
          if (d.content) { content += d.content; onText && onText(content); }
          const r = d.reasoning_content || d.reasoning;
          if (r) { reasoning += r; onReasoning && onReasoning(reasoning); }
          if (Array.isArray(d.tool_calls)) {
            for (const tc of d.tool_calls) {
              const i = tc.index ?? (tc.id ? calls.length : Math.max(0, calls.length - 1));
              calls[i] = calls[i] || { id: '', type: 'function', function: { name: '', arguments: '' } };
              if (tc.id) calls[i].id = tc.id;
              if (tc.function?.name) calls[i].function.name = calls[i].function.name.endsWith(tc.function.name) ? calls[i].function.name : calls[i].function.name + tc.function.name;
              if (tc.function?.arguments) calls[i].function.arguments += typeof tc.function.arguments === 'string' ? tc.function.arguments : JSON.stringify(tc.function.arguments);
            }
          }
        }
      }
    }

    // 정리: 생각 과정 분리, 도구 호출 정규화
    const split = L.splitThink(content);
    if (split.reasoning) reasoning = (reasoning ? reasoning + '\n' : '') + split.reasoning;
    content = split.answer;
    let toolCalls = (calls || []).filter((c) => c && c.function && c.function.name).map((c, i) => ({
      id: c.id || `call_${Date.now().toString(36)}_${i}`,
      name: c.function.name.trim(),
      rawArgs: typeof c.function.arguments === 'string' ? (c.function.arguments || '{}') : JSON.stringify(c.function.arguments || {}),
      args: parseArgs(c.function.arguments),
    }));
    if (!toolCalls.length && tools && tools.length && content) {
      const found = textToolCalls(content, tools.map((t) => t.function.name));
      if (found.calls.length) { toolCalls = found.calls; content = found.rest; }
    }
    return { content: content.trim(), reasoning: reasoning.trim(), toolCalls };
  };

  DN.llm = L;
})(window.DN = window.DN || {});
