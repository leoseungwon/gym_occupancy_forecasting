(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const weekdayNames = [...'월화수목금토일'];
  const decimalPeople = n => n.toFixed(1) + '명';
  const clock = iso => iso.slice(11, 16);
  const form = byId('live-form');
  let options, result, mode = 'replay', revealed = false, generation = 0;
  const scenarios = [
    ['평일 오후 상승세', '2026-11-26', '16:20', 62, 55, 50],
    ['토요일 17시', '2026-11-28', '17:00', 90, 105, 115],
    ['점심 정체 구간', '2026-11-25', '12:00', 72, 73, 71]
  ];

  async function api(path, payload) {
    const response = await fetch('/api/' + path, payload ? {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload)
    } : {});
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.detail || '서버 요청을 처리할 수 없습니다.');
    }
    return response.json();
  }

  function clearResult() {
    result = null;
    revealed = false;
    byId('reveal').disabled = true;
    byId('reveal').textContent = '실제 인원 공개';
    byId('reveal').setAttribute('aria-pressed', 'false');
    byId('comparison').hidden = true;
    byId('date-error').hidden = true;
    for (const id of ['current-count','forecast-count','actual-count','grade','chart-date']) byId(id).textContent = '—';
    byId('timing').textContent = '추론 대기';
    byId('forecast-chart').replaceChildren();
    byId('precision').textContent = '';
    byId('forecast-count').removeAttribute('title');
  }

  async function predict() {
    const token = ++generation;
    clearResult();
    let payload = {date: byId(mode + '-date').value, time: byId(mode + '-time').value};
    if (mode === 'live') {
      if (!form.reportValidity()) return;
      for (const [field, value] of new FormData(form)) {
        if (value !== '') payload[field] = Number(value);
      }
    }
    byId('timing').textContent = '추론 중…';
    try {
      const data = await api('predict/' + mode, payload);
      if (token !== generation) return;
      result = data;
      render();
    } catch (error) {
      if (token !== generation) return;
      byId('timing').textContent = '예측 보류';
      byId('date-error').textContent = error.message;
      byId('date-error').hidden = false;
    }
  }

  function render() {
    const live = mode === 'live', r = result;
    const actual = r.actual_reveal;
    byId('chart-date').textContent = r.issue_time.slice(0,10) + ' · ' + r.weekday_kr;
    byId('current-label').textContent = clock(r.issue_time) + (live ? ' 입력' : ' 관측');
    byId('current-count').textContent = r.current_count + '명';
    byId('forecast-label').textContent = clock(r.target_time) + ' CatBoost L1 예측';
    byId('forecast-count').textContent = decimalPeople(r.predicted_display);
    byId('forecast-count').title = '소수 둘째 자리 예측값 ' + r.predicted_count.toFixed(2) + '명';
    byId('actual-label').textContent = live ? '현재 대비 예상 증감' : clock(r.target_time) + ' 실제';
    byId('actual-count').textContent = live ? (r.delta_from_current > 0 ? '+' : '') + decimalPeople(r.delta_from_current)
      : revealed ? actual.actual_count + '명' : '공개 전';
    byId('actual-count').classList.toggle('unrevealed', !live && !revealed);
    byId('grade').textContent = r.predicted_grade;
    byId('timing').textContent = 'FastAPI 실시간 추론 · ' + r.inference_ms.toFixed(2) + ' ms';
    let note = '예측 ' + r.predicted_count.toFixed(2) + '명';
    if (live) {
      const labels = {count_120m_ago:'120분 전',same_time_yesterday:'전날 목표 시각',same_time_last_week:'지난주 목표 시각'};
      const defaults = Object.entries(r.used_defaults).map(([k,v]) => labels[k] + ' ' + decimalPeople(v));
      note += ' · 중간 10분 값은 선형 보간' + (defaults.length ? ' · 자동 입력 ' + defaults.join(', ') : '');
    }
    byId('precision').textContent = note;
    byId('comparison').hidden = live || !revealed;
    byId('reveal').disabled = live;
    byId('reveal').textContent = revealed ? '실제 인원 가리기' : '실제 인원 공개';
    byId('reveal').setAttribute('aria-pressed', String(revealed));
    if (revealed && actual) {
      byId('scenario-message').textContent = '실제 등급 ' + actual.actual_grade + ' · 같은 목표 시각의 절대오차';
      const items = [['CatBoost L1', actual.model_error], ['현재 인원 유지', actual.persistence_error], ['지난주 같은 목표 시각', actual.last_week_error]];
      byId('errors').replaceChildren(...items.map(([label,v]) => {
        const group = document.createElement('div'), dt = document.createElement('dt'), dd = document.createElement('dd');
        dt.textContent = label; dd.textContent = v.toFixed(2) + '명'; group.append(dt,dd); return group;
      }));
    }
    byId('status').textContent = clock(r.target_time) + ' 예측 ' + r.predicted_count.toFixed(2) + '명, ' + r.predicted_grade;
    drawChart();
  }

  function drawChart() {
    if (!result) return;
    const plot = byId('forecast-chart');
    const points = mode === 'live' ? result.input_series : result.history_series;
    const visible = revealed ? [...points, ...result.actual_reveal.future_series] : points;
    const width = Math.max(270, plot.clientWidth), height = 248;
    const left = 37, right = width - 30, bottom = 215;
    const peak = Math.max(40, Math.ceil((Math.max(result.predicted_count, ...visible.map(p=>p.count)) + 5)/40)*40);
    const x = i => left + (right-left)*i/18, y = n => bottom - n*(bottom-26)/peak;
    const grid = [0,1,2,3,4].map(i => {
      const level = peak*i/4;
      return `<line x1="${left}" x2="${right}" y1="${y(level)}" y2="${y(level)}" stroke="#e0e8e7"/><text x="${left-5}" y="${y(level)+4}" text-anchor="end">${level}</text>`;
    }).join('');
    const ticks = [[0,points[0].time],[6,points[6].time],[12,clock(result.issue_time)],[18,clock(result.target_time)]];
    const axis = ticks.map(([i,label])=>`<text x="${x(i)}" y="238" text-anchor="middle">${label}</text>`).join('');
    const line = visible.map((p,i)=>[x(i),y(p.count)].join(',')).join(' ');
    const endY = y(result.predicted_count);
    plot.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="기준 시각까지 두 시간의 인원과 한 시간 뒤 예측">
      <rect x="${x(12)}" y="22" width="${right-x(12)}" height="${bottom-22}" fill="#eef7f5"/>
      <g fill="#506079" font-size="12" font-family="inherit"><text x="1" y="13">인원 (명)</text>${grid}${axis}</g>
      <line x1="${x(12)}" x2="${x(12)}" y1="22" y2="${bottom}" stroke="#74838a" stroke-dasharray="4 4"/>
      <polyline fill="none" stroke="#74838a" stroke-width="3" points="${line}"/>
      <circle cx="${x(12)}" cy="${y(result.current_count)}" r="4" fill="#74838a"/>
      <path d="M ${right} ${endY-6} l 6 6 -6 6 -6 -6 Z" fill="#007770"/></svg>`;
  }
  function renderHeatmap() {
    const values = options.heatmap.values;
    const firstHour = options.heatmap.firstHour;
    const table = document.createElement('table');
    table.className = 'heatmap';
    const heading = values[0].map((_, index) =>
      '<th scope="col"><span class="hour-label">' + (firstHour + index) + '</span></th>').join('');
    // day는 행(요일), hour는 열(시각 오프셋)입니다. 평균 인원이 많으면 해당 구간의 색이 진해집니다.
    const rows = values.map((hours, day) => {
      const cells = hours.map((value, hour) => {
        const label = weekdayNames[day] + '요일 ' + (firstHour + hour) + '시 구간 평균 ' + decimalPeople(value);
        return `<td><span class="cell" style="--intensity:${Math.min(100, value / 1.2)}%" title="${label}"><span class="sr-only">${label}</span></span></td>`;
      });
      return '<tr><th scope="row" class="row-label">' + weekdayNames[day] + '</th>' + cells.join('') + '</tr>';
    });
    table.innerHTML = '<caption class="sr-only">요일과 시간대별 평균 인원</caption><thead><tr><th scope="col" class="row-label"><span class="sr-only">요일</span></th>'
      + heading + '</tr></thead><tbody>' + rows.join('') + '</tbody>';
    byId('heatmap').replaceChildren(table);
  }

  function setup() {
    for (const id of ['live-time','replay-time']) {
      byId(id).replaceChildren(...options.times.map(t => new Option(t,t)));
    }
    const dateField = byId('replay-date');
    dateField.min = options.date_min; dateField.max = options.date_max;
    function preset(p) {
      dateField.value = p.date; byId('replay-time').value = p.time;
      predict();
    }
    function addButton(container, label, action) {
      const btn = document.createElement('button');
      btn.type = 'button'; btn.textContent = label; btn.addEventListener('click',action);
      byId(container).append(btn);
    }
    for (const p of options.presets) addButton('presets', p.label + ' · ' + p.date, () => preset(p));
    for (const [label,date,time,current,ago30,ago60] of scenarios) {
      addButton('scenarios',label,() => {
        form.reset(); byId('live-date').value = date; byId('live-time').value = time;
        for (const [name,value] of Object.entries({current_count:current,count_30m_ago:ago30,count_60m_ago:ago60}))
          form.elements[name].value = value;
        predict();
      });
    }
    for (const tab of ['replay','live','audit']) {
      byId('mode-' + tab).addEventListener('click',() => {
        mode = tab;
        byId('audit').hidden = tab !== 'audit';
        byId('replay').hidden = tab === 'audit';
        byId('mode-audit').setAttribute('aria-pressed',String(tab === 'audit'));
        for (const other of ['replay','live']) {
          byId(other + '-form').hidden = other !== tab;
          byId('mode-' + other).setAttribute('aria-pressed',String(other === tab));
        }
        if (tab === 'audit') { ++generation; clearResult(); return; }
        byId('controls-title').textContent = tab === 'live' ? '상황 입력' : '테스트 시점 선택';
        byId('history-key').textContent = tab === 'live' ? '입력·보간 인원' : '센서 관측';
        predict();
      });
    }
    byId('replay-form').addEventListener('change',predict);
    byId('replay-form').addEventListener('submit',e=>{e.preventDefault();predict();});
    form.addEventListener('input',()=>{++generation; clearResult();});
    form.addEventListener('submit',e=>{e.preventDefault();predict();});
    byId('reveal').addEventListener('click',()=>{if(result) {revealed = !revealed; render();}});
    byId('live-time').value = '16:20';
    const scores = Object.entries(options.test_mae);
    const max = Math.ceil(Math.max(...scores.map(([,v])=>v)) / 5) * 5;
    for (const [label,v] of scores) {
      const row = document.createElement('div');
      row.className = label === options.model_name ? 'metric selected' : 'metric';
      row.innerHTML = `<span></span><div class="track"><div class="bar" style="width:${100*v/max}%"></div></div><strong>${v.toFixed(2)}</strong>`;
      row.firstChild.textContent = label; byId('metrics').append(row);
    }
    byId('test-period').textContent = options.date_min + ' ~ ' + options.date_max + ' · ' + options.test_n.toLocaleString('ko-KR') + '건';
    byId('split-summary').textContent = '세 반기의 검증 MAE로 모델을 선택하고, 2025년 7월 이전 자료로 다시 학습했습니다.';
    byId('source-window').textContent = options.source.rows.toLocaleString('ko-KR') + '개 원본 관측 · ' + options.source.firstUtc.slice(0,7) + ' ~ ' + options.source.lastUtc.slice(0,7);
    renderHeatmap();
    new ResizeObserver(drawChart).observe(byId('forecast-chart'));
    preset(options.presets[0]);
  }
  api('options').then(data => {options = data; setup();})
    .catch(() => {byId('load-error').hidden = false;});
})();
