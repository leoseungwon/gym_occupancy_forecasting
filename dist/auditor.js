(() => {
  'use strict';
  const el = id => document.getElementById(id);

  const PRESETS = [
    {
      id: 'ceiling',
      label: '고혼잡 포화 검증',
      question: '평일 오후 5시에 100명부터 275명까지 두 모델을 비교해 주세요. 전날·지난주를 각각 100명으로 고정한 조건과 현재 인원에 맞춘 조건을 비교해 주세요.',
      glitch: false
    },
    {
      id: 'saturday',
      label: '토요일 비선형성',
      question: '화요일 17시와 토요일 17시에 현재 인원이 60명일 때와 100명일 때를 비교하고, 계절을 고정해 SHAP 차이를 보여 주세요. (전날·지난주는 100명 고정)',
      glitch: false
    },
    {
      id: 'sensor',
      label: '센서 급락 민감도',
      question: '2026-06-30 16:20에 10분 전 센서가 0명이었다면 양옆 관측으로 보간했을 때와 얼마나 다른가요?',
      glitch: true
    },
    {
      id: 'domain_replan',
      label: '안전장치 차단 · 재계획',
      question: '버클리 현지 2026년 6월 23일 오후 4시, 최근 두 시간 내내 100명이던 평일에 10분 전 한 칸만 250명이었다면 모델은 순간 튐에 얼마나 민감할까요? 차단되면 허용 범위로 고쳐 다시 확인해 주세요.',
      glitch: false
    }
  ];

  const DEFAULT_QUESTION = '2026년 6월 30일 16시 20분 예측 이유 알려줘';

  let execMode = 'llm';
  let activeId = '';
  let initialized = false;
  let sweepIdx = -1;
  let cmpIdx = -1;

  function node(tag, text, cls) {
    const n = document.createElement(tag);
    if (text != null) n.textContent = text;
    if (cls) n.className = cls;
    return n;
  }

  function markPreset(id) {
    activeId = id;
    [...el('audit-presets').children].forEach(b => {
      b.setAttribute('aria-pressed', String(b.dataset.id === id));
    });
  }

  function setExecMode(mode) {
    execMode = mode;
    el('exec-local').setAttribute('aria-pressed', String(mode === 'local'));
    el('exec-llm').setAttribute('aria-pressed', String(mode === 'llm'));
  }

  const SLICE_NAMES = {
    high_occupancy_220: '고혼잡 (220명 이상)',
    zero_actual: '실측 0명 구간',
    ex_ante_afternoon: '평일 오후 (15~17시)',
    afternoon_surge: '평일 오후 급증 (+30~40명)',
    rapid_increase: '1시간 급증 (+30명 이상)',
    rapid_decrease: '1시간 급감 (-30명 이상)',
    worst_5_errors: '최대 오차 상위 5건',
    weekday_vs_saturday_evening: '평일 vs 토요일 저녁'
  };

  function weekdayKr(dateStr) {
    if (!dateStr) return '';
    const d = new Date(`${dateStr}T12:00:00Z`);
    if (Number.isNaN(d.getTime())) return '';
    return ['일', '월', '화', '수', '목', '금', '토'][d.getUTCDay()];
  }

  function scenarioShort(s) {
    if (!s) return '';
    const parts = [];
    const wd = weekdayKr(s.date);
    if (wd && s.time) parts.push(`${wd} ${s.time}`);
    else if (s.time) parts.push(s.time);
    if (s.current_count != null) parts.push(`${s.current_count}명`);
    return parts.join(' · ');
  }

  function compareTabLabels(compares) {
    const base = compares.map((s, idx) => {
      const cur = s.arguments?.scenario_a?.current_count;
      return cur != null ? `기준 ${cur}명` : `사례 ${idx + 1}`;
    });
    if (new Set(base).size === base.length) return base;
    const detailed = compares.map((s, idx) => {
      const a = s.arguments?.scenario_a;
      const b = s.arguments?.scenario_b;
      const wdA = weekdayKr(a?.date), wdB = weekdayKr(b?.date);
      const curA = a?.current_count, curB = b?.current_count;
      if (wdA && wdB && wdA === wdB && curA != null && curB != null && curA !== curB) {
        return `${wdA}요일 (${curA}→${curB}명)`;
      }
      if (wdA && wdB && wdA !== wdB) {
        return `${wdA} vs ${wdB}${a?.time ? ' ' + a.time : ''}`;
      }
      if (a?.time && b?.time && a.time !== b.time) {
        return `${a.time} vs ${b.time}`;
      }
      return scenarioShort(a) || `사례 ${idx + 1}`;
    });
    if (new Set(detailed).size === detailed.length) return detailed;
    return detailed.map((label, idx) => `${idx + 1}. ${label}`);
  }

  function renderShapBars(container, heading, items) {
    if (!items?.length) return;
    const wrap = node('div', '', 'shap-list');
    wrap.append(node('p', heading, 'shap-head'));
    const maxAbs = Math.max(...items.map(c => Math.abs(c.value)), 0.01);
    for (const c of items) {
      const item = node('div', '', 'shap-item');
      const axis = node('div', '', 'shap-bar-wrap');
      const left = node('div', '', 'shap-left'), right = node('div', '', 'shap-right');
      const bar = node('i', '');
      bar.style.width = `${(100 * Math.abs(c.value) / maxAbs).toFixed(1)}%`;
      if (c.value < 0) left.append(bar); else right.append(bar);
      axis.append(left, right);
      item.append(
        node('span', c.label, 'shap-name'),
        axis,
        node('span', `${c.value >= 0 ? '+' : ''}${c.value.toFixed(2)}`, `shap-num ${c.value < 0 ? 'neg' : 'pos'}`)
      );
      wrap.append(item);
    }
    container.append(wrap);
  }

  function renderSweep(container, step, sliceStep) {
    const pts = step.verified_result.points;
    const legend = node('div', '', 'sweep-legend');
    const s1 = node('span', ''); s1.append(node('i', ''), 'CatBoost L1');
    const s2 = node('span', ''); s2.append(node('i', '', 'lin'), '선형회귀');
    legend.append(s1, s2);
    container.append(legend);

    const maxV = Math.max(...pts.flatMap(p => [p.catboost, p.linear ?? p.catboost]), 1);
    const list = node('div', '', 'sweep-rows');
    for (const p of pts) {
      const lin = p.linear ?? p.catboost;
      const row = node('div', '', p.current >= 220 ? 'sweep-row sat' : 'sweep-row');
      const bars = node('div', '', 'sweep-bars');
      const t1 = node('div', '', 'sweep-track'), f1 = node('div', '', 'sweep-fill');
      f1.style.width = `${(100 * p.catboost / maxV).toFixed(1)}%`; t1.append(f1);
      const t2 = node('div', '', 'sweep-track'), f2 = node('div', '', 'sweep-fill lin');
      f2.style.width = `${(100 * lin / maxV).toFixed(1)}%`; t2.append(f2);
      bars.append(t1, t2);

      const vals = node('div', '', 'sweep-vals');
      vals.append(node('strong', `CatBoost ${p.catboost.toFixed(1)}명`), node('span', `선형 ${lin.toFixed(1)}명`));
      row.append(node('span', `${p.current}명`, 'sweep-in'), bars, vals);
      list.append(row);
    }
    container.append(list);

    if (sliceStep?.verified_result && sliceStep.arguments?.slice_name === 'high_occupancy_220') {
      const s = sliceStep.verified_result;
      container.append(node('p', `실제 테스트 220명 이상 ${s.n}건 중 ${s.underpredicted}건 모두 과소 예측 (평균 오차 ${s.catboost_mae.toFixed(1)}명)`, 'callout-red'));
    }
  }

  function renderCompare(container, step) {
    const v = step.verified_result;
    const descA = scenarioShort(step.arguments?.scenario_a);
    const descB = scenarioShort(step.arguments?.scenario_b);
    const pair = node('div', '', 'ab-pair');
    const a = node('div', '', 'ab-box');
    a.append(node('span', descA ? `조건 A · ${descA}` : '조건 A'), node('strong', `${v.a.catboost.toFixed(1)}명`), node('small', `선형회귀 ${v.a.linear.toFixed(1)}명`));
    const b = node('div', '', 'ab-box');
    b.append(node('span', descB ? `조건 B · ${descB}` : '조건 B'), node('strong', `${v.b.catboost.toFixed(1)}명`), node('small', `선형회귀 ${v.b.linear.toFixed(1)}명`));
    pair.append(a, b);
    container.append(
      pair,
      node('div', `예측 차이 (B − A) · CatBoost ${v.delta_catboost >= 0 ? '+' : ''}${v.delta_catboost.toFixed(2)}명 / 선형회귀 ${v.delta_linear >= 0 ? '+' : ''}${v.delta_linear.toFixed(2)}명`, 'delta-strip')
    );

    renderShapBars(container, '주요 SHAP 기여도 변화 (B − A)', v.shap_changes || []);
  }

  function renderReplay(container, step) {
    const v = step.verified_result;
    const pair = node('div', '', 'ab-pair');
    const left = node('div', '', 'ab-box');
    left.append(
      node('span', 'CatBoost L1 예측'),
      node('strong', `${v.catboost.toFixed(1)}명`),
      node('small', `기준 관측 ${v.current_count != null ? v.current_count.toFixed(0) + '명 · ' : ''}SHAP 기저값 ${v.base_value.toFixed(1)}명`)
    );
    const right = node('div', '', 'ab-box');
    if (v.actual_count != null) {
      right.append(
        node('span', '1시간 뒤 실제'),
        node('strong', `${v.actual_count.toFixed(0)}명`),
        node('small', `모델 오차 ${v.model_error.toFixed(2)}명 · 유지 오차 ${v.persistence_error.toFixed(2)}명`)
      );
    } else {
      right.append(
        node('span', '선형회귀 예측'),
        node('strong', `${v.linear.toFixed(1)}명`),
        node('small', '블라인드 감사 · 실측 비공개')
      );
    }
    pair.append(left, right);
    container.append(pair);

    const items = [...(v.top_positive || []), ...(v.top_negative || [])]
      .sort((x, y) => Math.abs(y.value) - Math.abs(x.value))
      .slice(0, 6);
    renderShapBars(container, '주요 SHAP 변수 기여도 (기저값 대비)', items);
  }

  function renderSlice(container, step) {
    const v = step.verified_result;
    const sliceKey = step.arguments?.slice_name;
    const rows = v.weekday && v.saturday
      ? [['평일 저녁', v.weekday], ['토요일 저녁', v.saturday]]
      : [[SLICE_NAMES[sliceKey] || '선택 구간', v]];

    const legend = node('div', '', 'sweep-legend');
    const s1 = node('span', ''); s1.append(node('i', ''), 'CatBoost L1 MAE');
    const s2 = node('span', ''); s2.append(node('i', '', 'lin'), '현재 인원 유지 MAE');
    legend.append(s1, s2);
    container.append(legend);

    const maxV = Math.max(...rows.flatMap(([, g]) => [g.catboost_mae, g.persistence_mae]), 1);
    const list = node('div', '', 'sweep-rows');
    for (const [label, g] of rows) {
      const row = node('div', '', g.catboost_mae > g.persistence_mae ? 'sweep-row sat' : 'sweep-row');
      const bars = node('div', '', 'sweep-bars');
      const t1 = node('div', '', 'sweep-track'), f1 = node('div', '', 'sweep-fill');
      f1.style.width = `${(100 * g.catboost_mae / maxV).toFixed(1)}%`; t1.append(f1);
      const t2 = node('div', '', 'sweep-track'), f2 = node('div', '', 'sweep-fill lin');
      f2.style.width = `${(100 * g.persistence_mae / maxV).toFixed(1)}%`; t2.append(f2);
      bars.append(t1, t2);

      const vals = node('div', '', 'sweep-vals');
      vals.append(node('strong', `CatBoost ${g.catboost_mae.toFixed(1)}명`), node('span', `유지 ${g.persistence_mae.toFixed(1)}명`));
      row.append(node('span', label, 'sweep-in'), bars, vals);
      list.append(row);
    }
    container.append(list);

    const summary = rows.map(([label, g]) =>
      `${label} ${g.n.toLocaleString('ko-KR')}건 · 과소 예측 ${g.underpredicted.toLocaleString('ko-KR')}건`
    ).join(' / ');
    const isWarning = rows.some(([, g]) => g.n > 0 && g.underpredicted === g.n);
    container.append(node('p', summary, isWarning ? 'callout-red' : 'delta-strip'));
  }

  function renderSteps(container, steps) {
    const list = node('div', '', 'step-list');
    for (const s of steps) {
      const blocked = s.guardrail_status === 'BLOCKED';
      const row = node('div', '', `step-row ${blocked ? 'blocked' : 'pass'}`);
      row.append(node('span', blocked ? '차단' : '통과', `tag-badge ${blocked ? 'blocked' : 'pass'}`));
      const body = node('div', '', 'step-body');
      body.append(node('p', `${s.step_no}단계 · ${s.guardrail_message}`));
      if (blocked && s.violation?.suggestion) {
        body.append(node('small', `안내: ${s.violation.suggestion}`));
      }
      row.append(body);
      list.append(row);
    }
    container.append(list);
  }

  function renderVisual(data) {
    const visual = el('audit-visual');
    visual.replaceChildren();
    const steps = data.steps || [];
    if (!steps.length) return;

    const sweeps = steps.filter(s => s.verified_result?.points?.length);
    const compares = steps.filter(s => s.verified_result?.delta_catboost != null);
    const replays = steps.filter(s => s.verified_result?.base_value != null && s.verified_result?.delta_catboost == null);
    const slices = steps.filter(s => s.verified_result && (s.verified_result.catboost_mae != null || (s.verified_result.weekday && s.verified_result.saturday)));
    const hasBlocked = steps.some(s => s.guardrail_status === 'BLOCKED');

    if (hasBlocked) renderSteps(visual, steps);

    if (sweeps.length) {
      if (sweepIdx < 0 || sweepIdx >= sweeps.length) sweepIdx = sweeps.length - 1;
      if (sweeps.length > 1) {
        const tabs = node('div', '', 'sub-tabs');
        sweeps.forEach((s, idx) => {
          const b = node('button', s.arguments?.reference_mode === 'match_current' ? '전날·지난주 현재 연동' : '전날·지난주 100명 고정');
          b.type = 'button';
          b.setAttribute('aria-pressed', String(idx === sweepIdx));
          b.onclick = () => { sweepIdx = idx; renderVisual(data); };
          tabs.append(b);
        });
        visual.append(tabs);
      }
      const sliceStep = steps.find(s => s.verified_result?.underpredicted != null);
      renderSweep(visual, sweeps[sweepIdx], sliceStep);
      return;
    }

    if (compares.length) {
      if (cmpIdx < 0 || cmpIdx >= compares.length) cmpIdx = compares.length - 1;
      if (compares.length > 1) {
        const labels = compareTabLabels(compares);
        const tabs = node('div', '', 'sub-tabs');
        compares.forEach((s, idx) => {
          const b = node('button', labels[idx]);
          b.type = 'button';
          b.setAttribute('aria-pressed', String(idx === cmpIdx));
          b.onclick = () => { cmpIdx = idx; renderVisual(data); };
          tabs.append(b);
        });
        visual.append(tabs);
      }
      renderCompare(visual, compares[cmpIdx]);
      return;
    }

    if (replays.length) {
      renderReplay(visual, replays[replays.length - 1]);
    }
    if (slices.length) {
      renderSlice(visual, slices[slices.length - 1]);
    }
  }

  function show(data) {
    sweepIdx = -1;
    cmpIdx = -1;
    const allBlocked = (data.steps || []).length > 0 && (data.steps || []).every(s => s.guardrail_status === 'BLOCKED');
    let modeText = '오프라인 결과';
    if (data.mode === 'local') modeText = '즉시 재현 · 검증 결과';
    else if (data.mode === 'llm') modeText = '실시간 LLM · 수치 검증 완료';
    else if (data.mode === 'scope_notice') modeText = '실시간 LLM · 입력 범위 안내';
    else if (allBlocked) modeText = '안전장치 작동 · 차단 완료';
    else if (data.llm_used) modeText = '실시간 실행 · 도구 계산 요약';
    el('audit-mode').textContent = modeText;
    el('audit-answer').textContent = (data.answer || '').replace(/\*\*/g, '');
    renderVisual(data);

    const trace = el('audit-trace');
    trace.replaceChildren();
    for (const s of data.steps || []) {
      const li = node('li', '');
      const top = node('div', '', 'trace-top');
      const blocked = s.guardrail_status === 'BLOCKED';
      top.append(
        node('span', blocked ? '차단' : '통과', `tag-badge ${blocked ? 'blocked' : 'pass'}`),
        node('span', s.tool_name, 'trace-tool')
      );
      li.append(top, node('p', s.guardrail_message));
      const detail = node('details', '');
      detail.append(node('summary', '원시 JSON 보기'), node('pre', JSON.stringify({ arguments: s.arguments, result: s.verified_result, violation: s.violation }, null, 2)));
      li.append(detail);
      trace.append(li);
    }
  }

  async function runLocal(id) {
    el('audit-progress').hidden = false;
    try {
      const res = await fetch(`/api/audit/preset/${id}`);
      if (!res.ok) throw Error('감사 결과를 불러오지 못했습니다.');
      show(await res.json());
    } catch (err) {
      el('audit-mode').textContent = err.message;
    } finally {
      el('audit-progress').hidden = true;
    }
  }

  async function runLive() {
    const btn = el('audit-form').querySelector('[type="submit"]');
    btn.disabled = true;
    el('audit-progress').hidden = false;
    el('audit-mode').textContent = '';
    for (const id of ['audit-answer', 'audit-visual', 'audit-trace']) el(id).replaceChildren();
    try {
      const res = await fetch('/api/audit/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: el('audit-question').value.trim(),
          allow_sensor_glitch: el('audit-glitch').checked,
          allow_reveal: el('audit-reveal').checked
        })
      });
      if (!res.ok) throw Error('질문과 서버 상태를 확인해 주세요.');
      show(await res.json());
    } catch (err) {
      el('audit-mode').textContent = err.message;
    } finally {
      el('audit-progress').hidden = true;
      btn.disabled = false;
    }
  }

  function init() {
    PRESETS.forEach(p => {
      const btn = node('button', p.label);
      btn.type = 'button';
      btn.dataset.id = p.id;
      btn.setAttribute('aria-pressed', 'false');
      btn.addEventListener('click', () => {
        markPreset(p.id);
        el('audit-question').value = p.question;
        el('audit-glitch').checked = p.glitch;
        el('audit-reveal').checked = false;
        if (execMode === 'local') runLocal(p.id);
        else runLive();
      });
      el('audit-presets').append(btn);
    });
    setExecMode('llm');
    el('audit-question').value = DEFAULT_QUESTION;
    el('audit-question').addEventListener('input', () => markPreset(''));
    el('audit-question').addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        el('audit-form').requestSubmit();
      }
    });
    el('exec-local').addEventListener('click', () => setExecMode('local'));
    el('exec-llm').addEventListener('click', () => setExecMode('llm'));
    el('audit-form').addEventListener('submit', e => { e.preventDefault(); runLive(); });

    window.addEventListener('gym:tab', e => {
      if (e.detail === 'tab-audit' && !initialized) {
        initialized = true;
        el('audit-mode').textContent = '실시간 LLM 대기';
        el('audit-answer').textContent = '질문을 확인한 뒤 오른쪽 [실시간 실행] 버튼을 눌러주세요.';
      }
    });
  }

  init();
})();
