(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const weekdayNames = [...'월화수목금토일'];
  const clock = iso => iso.slice(11, 16);

  const SCENARIOS = [
    { label: '평일 오후 급증 · 6/30 16:20', date: '2026-06-30', time: '16:20' },
    { label: '퇴근 피크 진입 · 10/29 16:00', date: '2025-10-29', time: '16:00' },
    { label: '금요일 저녁 완화 · 2/27 18:30', date: '2026-02-27', time: '18:30' }
  ];

  let options = null;
  let result = null;
  let resultKind = 'replay';
  let revealed = false;
  let generation = 0;

  async function api(path, payload) {
    const res = await fetch('/api/' + path, payload ? {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
    } : {});
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || '요청을 처리하지 못했습니다.');
    }
    return res.json();
  }

  function setupTabs() {
    const tabs = [...document.querySelectorAll('.page-tabs [role="tab"]')];
    const panels = { 'tab-user': byId('panel-user'), 'tab-audit': byId('panel-audit') };
    function activate(tab, moveFocus = false) {
      for (const t of tabs) {
        const sel = t === tab;
        t.setAttribute('aria-selected', String(sel));
        t.tabIndex = sel ? 0 : -1;
        panels[t.id].hidden = !sel;
      }
      if (moveFocus) tab.focus();
      window.dispatchEvent(new CustomEvent('gym:tab', { detail: tab.id }));
    }
    tabs.forEach(t => t.addEventListener('click', () => activate(t)));
    document.querySelector('.page-tabs').addEventListener('keydown', e => {
      const idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;
      let next = idx;
      if (e.key === 'ArrowRight') next = (idx + 1) % tabs.length;
      else if (e.key === 'ArrowLeft') next = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === 'Home') next = 0;
      else if (e.key === 'End') next = tabs.length - 1;
      else return;
      e.preventDefault();
      activate(tabs[next], true);
    });
  }

  function markPill(activeIdx) {
    [...byId('demo-pills').children].forEach((btn, idx) => {
      btn.setAttribute('aria-pressed', String(idx === activeIdx));
    });
  }

  function evaluateState(r) {
    const targetClock = clock(r.target_time);
    const targetHour = Number(targetClock.slice(0, 2));
    const isSatClosed = r.weekday_kr === '토요일' && targetHour >= 18;
    const delta = r.predicted_count - r.current_count;

    if (isSatClosed) {
      return {
        tone: '마감',
        pill: '운영 종료',
        advice: '토요일은 18:00에 정규 마감해요. 도착 시각에는 입장이 어렵습니다.'
      };
    }
    if (r.predicted_grade === '여유') {
      return {
        tone: '여유',
        pill: '여유',
        advice: '도착 시점에도 여유로울 예정이에요. 지금 출발해도 기구 대기가 적습니다.'
      };
    }
    if (r.predicted_grade === '혼잡') {
      return {
        tone: '혼잡',
        pill: '혼잡',
        advice: delta >= 5
          ? '1시간 뒤 혼잡 구간(109명 이상)에 진입할 예정이에요. 방문 시간 조정을 추천해요.'
          : '도착 시점에도 붐비는 상태가 이어질 예정이에요. 조금 뒤에 방문하는 편이 좋아요.'
      };
    }
    if (delta >= 15) {
      return {
        tone: '보통',
        pill: '보통',
        advice: `지금(${Math.round(r.current_count)}명)보다 1시간 뒤 인원이 크게 늘어날 예정이에요. 피크 전 방문을 추천해요.`
      };
    }
    if (delta <= -10) {
      return {
        tone: '보통',
        pill: '보통',
        advice: `지금(${Math.round(r.current_count)}명)보다 1시간 뒤 인원이 줄어 한결 쾌적해질 예정이에요.`
      };
    }
    return {
      tone: '보통',
      pill: '보통',
      advice: '도착 시점까지 무난한 혼잡도가 유지될 예정이에요.'
    };
  }

  function renderHourlyBars(r) {
    const dowIdx = Math.max(0, weekdayNames.indexOf(r.weekday_kr.slice(0, 1)));
    const heatRow = options.heatmap.values[dowIdx] || [];
    const firstH = options.heatmap.firstHour;
    const issueH = Number(clock(r.issue_time).slice(0, 2));
    const targetH = Number(clock(r.target_time).slice(0, 2));
    const isSat = dowIdx === 5;

    const op = isSat ? options.operating_hours.saturday
      : dowIdx === 6 ? options.operating_hours.sunday
        : options.operating_hours.weekday;
    byId('hourly-sub').textContent = `${r.weekday_kr} 정규 운영 ${op.label}`;

    const hours = [];
    for (let h = 9; h <= 21; h++) {
      let val = heatRow[h - firstH] ?? 0;
      const closed = isSat && h >= 18;
      if (h === issueH) val = r.current_count;
      if (h === targetH && !closed) val = r.predicted_count;
      hours.push({ h, val, closed, isCur: h === issueH, isPred: h === targetH && !closed });
    }
    const maxV = Math.max(140, ...hours.map(item => item.val));

    const container = byId('hourly-bars');
    container.replaceChildren(...hours.map(item => {
      const col = document.createElement('div');
      col.className = 'bar-col';
      if (item.isCur) col.classList.add('is-cur');
      if (item.isPred) {
        col.classList.add('is-pred');
        if (r.predicted_grade === '혼잡') col.classList.add('is-crowded');
      }
      if (item.closed) {
        col.classList.add('is-closed');
        if (item.h === 18) col.classList.add('is-closed-label');
      }

      const valEl = document.createElement('span');
      valEl.className = 'bar-val';
      if (item.isPred) valEl.textContent = `${Math.round(item.val)}명`;
      else if (item.isCur) valEl.textContent = '현재';
      else if (item.closed && item.h === 18) valEl.textContent = '마감';

      const track = document.createElement('div');
      track.className = 'bar-track';
      const stick = document.createElement('div');
      stick.className = 'bar-stick';
      const px = Math.round(Math.max(8, Math.min(88, (item.val / maxV) * 88)));
      stick.style.height = `${px}px`;
      stick.title = item.closed ? `${item.h}시 운영 종료` : `${item.h}시 ${Math.round(item.val)}명`;
      track.append(valEl, stick);

      const hr = document.createElement('span');
      hr.className = 'bar-hr';
      hr.textContent = `${item.h}시`;

      col.append(track, hr);
      return col;
    }));
    container.setAttribute('aria-label', `${r.weekday_kr} 9시부터 21시 혼잡도 흐름, ${targetH}시 예상 ${Math.round(r.predicted_count)}명`);
  }

  function render() {
    if (!result) return;
    const r = result;
    const st = evaluateState(r);
    const dateFmt = r.issue_time.slice(0, 10).replaceAll('-', '.');
    const issueClock = clock(r.issue_time);
    const targetClock = clock(r.target_time);
    const diff = Math.round(r.predicted_count) - Math.round(r.current_count);

    byId('meta-time').textContent = `${dateFmt} ${r.weekday_kr} · ${issueClock} 기준`;
    const pill = byId('status-pill');
    pill.dataset.tone = st.tone;
    pill.lastElementChild.textContent = st.pill;

    byId('target-label').textContent = st.tone === '마감'
      ? `${targetClock} 도착 시점 안내`
      : `${targetClock} 예상 인원`;
    byId('pred-count').textContent = st.tone === '마감'
      ? '운영 종료'
      : `${Math.round(r.predicted_count)}명`;

    const deltaEl = byId('delta-pill');
    deltaEl.className = 'delta-pill';
    if (st.tone === '마감') {
      deltaEl.textContent = '토요일 18:00 마감';
    } else if (diff > 0) {
      deltaEl.classList.add('up');
      deltaEl.textContent = `지금보다 +${diff}명`;
    } else if (diff < 0) {
      deltaEl.classList.add('down');
      deltaEl.textContent = `지금보다 ${diff}명`;
    } else {
      deltaEl.textContent = '지금과 비슷함';
    }

    byId('current-line').textContent = st.tone === '마감'
      ? `현재 ${Math.round(r.current_count)}명 이용 중 · 모델 참고 예측 ${r.predicted_display.toFixed(1)}명`
      : `현재 ${Math.round(r.current_count)}명 이용 중 · 예측값 ${r.predicted_display.toFixed(1)}명 (${r.inference_ms.toFixed(1)}ms)`;

    const fill = byId('gauge-fill');
    fill.dataset.tone = st.tone;
    const gaugePct = st.tone === '마감' ? 0 : Math.min(100, (r.predicted_count / 170) * 100);
    fill.style.width = `${gaugePct.toFixed(1)}%`;

    const dot = byId('gauge-cur-dot');
    dot.hidden = st.tone === '마감';
    dot.style.left = `${Math.min(98, Math.max(2, (r.current_count / 170) * 100)).toFixed(1)}%`;

    const advice = byId('advice-box');
    advice.dataset.tone = st.tone;
    advice.textContent = st.advice;

    const revealWrap = byId('reveal-wrap');
    const isReplay = resultKind === 'replay' && r.actual_reveal;
    revealWrap.hidden = !isReplay;
    if (isReplay) {
      const btn = byId('reveal-btn');
      btn.setAttribute('aria-pressed', String(revealed));
      btn.textContent = revealed ? '실제 인원 숨기기' : '1시간 뒤 실제 인원 확인하기';
      const box = byId('reveal-box');
      box.hidden = !revealed;
      if (revealed) {
        const a = r.actual_reveal;
        const bestErr = Math.min(a.model_error, a.persistence_error, a.last_week_error);
        const tiles = [
          { label: `${targetClock} 실제 인원`, val: `${a.actual_count}명 (${a.actual_grade})`, win: false },
          { label: '우리 모델 오차', val: `${a.model_error.toFixed(1)}명`, win: a.model_error === bestErr },
          { label: '현재 인원 유지', val: `${a.persistence_error.toFixed(1)}명`, win: a.persistence_error === bestErr },
          { label: '지난주 같은 시각', val: `${a.last_week_error.toFixed(1)}명`, win: a.last_week_error === bestErr }
        ];
        byId('reveal-stats').replaceChildren(...tiles.map(t => {
          const div = document.createElement('div');
          div.className = t.win ? 'stat-tile win' : 'stat-tile';
          const sp = document.createElement('span'); sp.textContent = t.label;
          const stEl = document.createElement('strong'); stEl.textContent = t.val;
          div.append(sp, stEl);
          return div;
        }));
      }
    }

    renderHourlyBars(r);
  }

  async function runReplay(date, time, pillIdx = -1) {
    const token = ++generation;
    revealed = false;
    markPill(pillIdx);
    byId('user-error').hidden = true;
    try {
      const data = await api('predict/replay', { date, time });
      if (token !== generation) return;
      result = data;
      resultKind = 'replay';
      render();
    } catch (err) {
      if (token !== generation) return;
      byId('user-error').textContent = err.message;
      byId('user-error').hidden = false;
    }
  }

  async function runLive(sc, pillIdx = -1) {
    const token = ++generation;
    revealed = false;
    markPill(pillIdx);
    byId('user-error').hidden = true;
    try {
      const data = await api('predict/live', {
        date: sc.date, time: sc.time,
        current_count: sc.current, count_30m_ago: sc.ago30, count_60m_ago: sc.ago60
      });
      if (token !== generation) return;
      result = data;
      resultKind = 'live';
      render();
    } catch (err) {
      if (token !== generation) return;
      byId('user-error').textContent = err.message;
      byId('user-error').hidden = false;
    }
  }

  function setup() {
    setupTabs();
    const rDate = byId('replay-date');
    const rTime = byId('replay-time');
    rDate.min = options.date_min;
    rDate.max = options.date_max;
    rDate.value = '2026-06-30';
    rTime.replaceChildren(...options.times.map(t => new Option(t, t)));
    rTime.value = '16:20';

    SCENARIOS.forEach((sc, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = sc.label;
      btn.setAttribute('aria-pressed', String(idx === 0));
      btn.addEventListener('click', () => {
        rDate.value = sc.date;
        rTime.value = sc.time;
        runReplay(sc.date, sc.time, idx);
      });
      byId('demo-pills').append(btn);
    });

    byId('replay-form').addEventListener('submit', e => {
      e.preventDefault();
      runReplay(rDate.value, rTime.value, -1);
      e.target.closest('details').open = false;
    });
    byId('reveal-btn').addEventListener('click', () => {
      if (resultKind !== 'replay' || !result) return;
      revealed = !revealed;
      render();
    });

    runReplay('2026-06-30', '16:20', 0);
  }

  api('options')
    .then(data => { options = data; setup(); })
    .catch(() => { byId('load-error').hidden = false; });
})();
