/* Interactive Paper Dashboard */
let DATA = null;
let MESH = null;
let MESH_LOADING = null;
const ACTIVE_FAMILIES = new Set();
let TABLE_SORT = { key: 'reg_nh2015', asc: false };
const RENDERED_TABS = new Set();

const FAMILY_COLORS = {
  EnCodecMAE: '#4c4c9b',
  BEATs: '#e69d00',
  Dasheng: '#009999',
  'CNN9 (Kell2018)': '#f542f5',
  ResNet50: '#f542a7',
  Others: '#bc8f8f',
  Baseline: '#111827',
};

const COMP_NAMES = ['LF', 'HF', 'Broadband', 'Pitch', 'Speech', 'Music'];

function isDark() {
  return document.documentElement.getAttribute('data-theme') === 'dark';
}

function themeColors() {
  return isDark()
    ? { bg: '#111827', plot: '#111827', ink: '#e2e8f0', muted: '#94a3b8', grid: 'rgba(148,163,184,0.16)', stem: '#475569' }
    : { bg: '#ffffff', plot: '#ffffff', ink: '#0f172a', muted: '#475569', grid: 'rgba(15,23,42,0.09)', stem: '#cbd5e1' };
}

function baseLayout(overrides = {}) {
  const t = themeColors();
  return Object.assign({
    paper_bgcolor: t.bg,
    plot_bgcolor: t.plot,
    font: { family: 'Inter, system-ui, sans-serif', color: t.ink, size: 12 },
    margin: { l: 64, r: 24, t: 28, b: 52 },
    hoverlabel: { bgcolor: isDark() ? '#1e293b' : '#0f172a', font: { color: '#f8fafc', size: 12 } },
  }, overrides);
}

const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] };

/* ---- Statistical Helpers ---- */
function mean(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN; }

function pearson(xs, ys) {
  const n = xs.length;
  if (n < 3) return { r: NaN, p: NaN, slope: NaN, intercept: NaN };
  const mx = mean(xs), my = mean(ys);
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx, dy = ys[i] - my;
    num += dx * dy; dx2 += dx * dx; dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  const r = den > 0 ? num / den : 0;
  const slope = dx2 > 0 ? num / dx2 : 0;
  const intercept = my - slope * mx;
  const t = Math.abs(r) * Math.sqrt((n - 2) / Math.max(1 - r * r, 1e-15));
  const p = twoSidedTP(t, n - 2);
  return { r, p, slope, intercept };
}

function ranks(arr) {
  const idx = arr.map((v, i) => [v, i]).sort((a, b) => a[0] - b[0]);
  const r = new Array(arr.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) r[idx[k][1]] = avg;
    i = j + 1;
  }
  return r;
}

function spearman(xs, ys) {
  if (xs.length < 3) return { r: NaN, p: NaN };
  const res = pearson(ranks(xs), ranks(ys));
  return { r: res.r, p: res.p };
}

// Accurate regularized incomplete beta for Student-t p-value
function logGamma(z) {
  const g = 7;
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
  if (z < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a, b, x) {
  const MAXIT = 200, EPS = 3e-12, FPMIN = 1e-30;
  let qab = a + b, qap = a + 1, qam = a - 1;
  let c = 1, d = 1 - qab * x / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d; if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c; if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; const del = d * c; h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function betai(a, b, x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
  return 1 - bt * betacf(b, a, 1 - x) / b;
}

function twoSidedTP(t, df) {
  if (!isFinite(t) || df <= 0) return NaN;
  return betai(df / 2, 0.5, df / (df + t * t));
}

function fmtP(p) {
  if (!isFinite(p)) return '—';
  if (p < 1e-4) return p.toExponential(1);
  return p.toFixed(4);
}

/* ---- Metric Extraction ---- */
const AXIS_OPTIONS = [
  { id: 'ds_Overall', label: 'HEAREval Overall (z)' },
  { id: 'reg_nh2015', label: 'NH2015 Regression R²' },
  { id: 'reg_b2021', label: 'B2021 Regression R²' },
  { id: 'cn_reg_nh', label: 'CNeuroMod Regression R² (matched ROI)' },
  { id: 'cn_reg_top50', label: 'CNeuroMod Regression R² (Top-50)' },
  { id: 'rsa_nh2015', label: 'NH2015 CV-RSA ρ' },
  { id: 'rsa_b2021', label: 'B2021 CV-RSA ρ' },
  { id: 'cn_rsa_nh', label: 'CNeuroMod CV-RSA ρ (matched ROI)' },
  { id: 'cn_rsa_top50', label: 'CNeuroMod CV-RSA ρ (Top-50)' },
  { id: 'params_m', label: 'Model Parameters (Millions)' },
  { id: 'ds_ESC', label: 'HEAREval — ESC-50 (Acc)' },
  { id: 'ds_FSD', label: 'HEAREval — FSD-50K (mAP)' },
  { id: 'ds_GC', label: 'HEAREval — GTZAN Music Genre (Acc)' },
  { id: 'ds_ER', label: 'HEAREval — CREMA-D Emotion (Acc)' },
  { id: 'ds_SC', label: 'HEAREval — Speech Commands (Acc)' },
  { id: 'ds_NSynth', label: 'HEAREval — NSynth Pitch (Acc)' },
  { id: 'comp_0', label: 'NH2015 Component 1 — LF (R²)' },
  { id: 'comp_1', label: 'NH2015 Component 2 — HF (R²)' },
  { id: 'comp_2', label: 'NH2015 Component 3 — Broadband (R²)' },
  { id: 'comp_3', label: 'NH2015 Component 4 — Pitch (R²)' },
  { id: 'comp_4', label: 'NH2015 Component 5 — Speech (R²)' },
  { id: 'comp_5', label: 'NH2015 Component 6 — Music (R²)' },
];

function getMetricVal(m, key) {
  if (key.startsWith('ds_')) return m.downstream[key.slice(3)];
  if (key.startsWith('comp_')) return m.components[Number(key.slice(5))];
  if (key === 'cn_rsa_nh') return m.cn_rsa?.nh2015_coverage ?? null;
  if (key === 'cn_rsa_top50') return m.cn_rsa?.top50_predictable ?? null;
  return m[key] ?? null;
}

/* ==================== TAB 1: LEADERBOARDS ==================== */
function initLeaderboards() {
  const fams = ['EnCodecMAE', 'BEATs', 'Dasheng', 'CNN9 (Kell2018)', 'ResNet50', 'Others'];
  const wrap = document.getElementById('lb-family-chips');
  wrap.innerHTML = '';
  fams.forEach(f => {
    ACTIVE_FAMILIES.add(f);
    const btn = document.createElement('button');
    btn.className = 'fam-chip';
    btn.dataset.fam = f;
    btn.innerHTML = `<span class="fam-dot" style="background:${FAMILY_COLORS[f]}"></span>${f}`;
    btn.addEventListener('click', () => {
      if (ACTIVE_FAMILIES.has(f)) ACTIVE_FAMILIES.delete(f);
      else ACTIVE_FAMILIES.add(f);
      btn.classList.toggle('inactive', !ACTIVE_FAMILIES.has(f));
      renderLeaderboard();
      renderTable();
    });
    wrap.appendChild(btn);
  });

  ['lb-metric', 'lb-cn-roi', 'lb-cn-subj'].forEach(id => {
    document.getElementById(id).addEventListener('change', renderLeaderboard);
  });
  document.getElementById('lb-search').addEventListener('input', renderTable);
  document.getElementById('btn-export-csv').addEventListener('click', exportCSV);
  document.querySelectorAll('#lb-table th[data-sort]').forEach(th => {
    th.addEventListener('click', () => {
      const k = th.dataset.sort;
      if (TABLE_SORT.key === k) TABLE_SORT.asc = !TABLE_SORT.asc;
      else TABLE_SORT = { key: k, asc: k === 'label' || k === 'family' };
      renderTable();
    });
  });

  renderLeaderboard();
  renderTable();
}

function renderLeaderboard() {
  const metric = document.getElementById('lb-metric').value;
  const isCn = metric === 'cn_reg' || metric === 'cn_rsa';
  document.getElementById('lb-cn-roi-wrap').style.display = isCn ? 'flex' : 'none';
  document.getElementById('lb-cn-subj-wrap').style.display = metric === 'cn_reg' ? 'flex' : 'none';

  const roi = document.getElementById('lb-cn-roi').value;
  const subj = document.getElementById('lb-cn-subj').value;

  const metricLabel = document.querySelector(`#lb-metric option[value="${metric}"]`).textContent;
  document.getElementById('lb-plot-title').textContent = isCn
    ? `${metricLabel} — ${document.querySelector(`#lb-cn-roi option[value="${roi}"]`).textContent}`
    : metricLabel;

  let baselineVal = null, ceilingVal = null, xTitle = 'Score';
  const rows = [];

  DATA.models.forEach(m => {
    let val = null, se = null;
    if (metric === 'reg_nh2015') { val = m.reg_nh2015; se = m.reg_nh2015_se; xTitle = 'Voxelwise R² (NH2015)'; }
    else if (metric === 'reg_b2021') { val = m.reg_b2021; se = m.reg_b2021_se; xTitle = 'Voxelwise R² (B2021)'; }
    else if (metric === 'rsa_nh2015') { val = m.rsa_nh2015; se = m.rsa_nh2015_se; xTitle = 'Cross-Validated RSA ρ (NH2015)'; ceilingVal = DATA.ceilings.rsa_nh2015; }
    else if (metric === 'rsa_b2021') { val = m.rsa_b2021; se = m.rsa_b2021_se; xTitle = 'Cross-Validated RSA ρ (B2021)'; ceilingVal = DATA.ceilings.rsa_b2021; }
    else if (metric === 'cn_reg') {
      const arr = DATA.cn_subject_roi_r2[m.id]?.[roi];
      if (arr) val = subj === 'mean' ? mean(arr) : arr[Number(subj)];
      xTitle = 'Parcel Median R² (CNeuroMod)';
      ceilingVal = DATA.ceilings.cn_reg[roi] ?? null;
    } else if (metric === 'cn_rsa') {
      val = m.cn_rsa?.[roi] ?? null;
      xTitle = 'Cross-Validated RSA ρ (CNeuroMod)';
      ceilingVal = DATA.ceilings.cn_rsa[roi] ?? null;
    } else if (metric.startsWith('comp_')) {
      val = m.components[Number(metric.slice(5))];
      xTitle = `Component R² (${COMP_NAMES[Number(metric.slice(5))]})`;
    } else if (metric === 'ds_Overall') {
      val = m.downstream.Overall;
      xTitle = 'HEAREval Overall Downstream Score (z)';
    }

    if (m.id === 'braindnn_spectemp_filters') {
      baselineVal = val;
      return;
    }
    if (!ACTIVE_FAMILIES.has(m.family) || val === null || !isFinite(val)) return;
    rows.push({ m, val, se });
  });

  rows.sort((a, b) => a.val - b.val);
  const t = themeColors();
  const yLabels = rows.map(r => r.m.label);
  const xVals = rows.map(r => r.val);
  const stemsX = [], stemsY = [];
  const xOrigin = metric === 'ds_Overall' ? 0 : 0;
  rows.forEach(r => {
    stemsX.push(xOrigin, r.val, null);
    stemsY.push(r.m.label, r.m.label, null);
  });

  const traces = [
    {
      type: 'scatter', mode: 'lines', x: stemsX, y: stemsY,
      line: { color: t.stem, width: 2.6 }, hoverinfo: 'skip', showlegend: false,
    },
    {
      type: 'scatter', mode: 'markers', x: xVals, y: yLabels,
      marker: {
        symbol: 'diamond', size: 11,
        color: rows.map(r => r.m.color_detailed),
        line: { color: isDark() ? '#0f172a' : '#ffffff', width: 1 },
      },
      error_x: rows.some(r => r.se !== null) ? {
        type: 'data', array: rows.map(r => r.se || 0), visible: true,
        color: t.muted, thickness: 1.3, width: 3,
      } : undefined,
      customdata: rows.map(r => [r.m.family, r.m.params_m ?? '—', r.m.downstream.Overall ?? '—']),
      hovertemplate: '<b>%{y}</b><br>' + xTitle + ': <b>%{x:.4f}</b><br>Family: %{customdata[0]}<br>Params: %{customdata[1]} M<br>HEAREval (z): %{customdata[2]}<extra></extra>',
      showlegend: false,
    },
  ];

  const shapes = [], annotations = [];
  if (baselineVal !== null && isFinite(baselineVal)) {
    shapes.push({
      type: 'line', x0: baselineVal, x1: baselineVal, y0: -0.5, y1: rows.length - 0.5,
      line: { color: '#64748b', width: 1.7, dash: 'dash' },
    });
    annotations.push({
      x: baselineVal, y: 1.015, yref: 'paper', xanchor: 'left',
      text: ` Spectro-temporal (${baselineVal.toFixed(3)})`,
      showarrow: false, font: { size: 11, color: t.muted },
    });
  }
  if (ceilingVal !== null && isFinite(ceilingVal)) {
    shapes.push({
      type: 'line', x0: ceilingVal, x1: ceilingVal, y0: -0.5, y1: rows.length - 0.5,
      line: { color: '#0ea5e9', width: 2.0, dash: 'dot' },
    });
    annotations.push({
      x: ceilingVal, y: 1.015, yref: 'paper', xanchor: 'right',
      text: `LOSO inter-subject ceiling (${ceilingVal.toFixed(3)}) `,
      showarrow: false, font: { size: 11, color: '#0ea5e9' },
    });
  }

  const layout = baseLayout({
    height: Math.max(420, rows.length * 22 + 90),
    margin: { l: 145, r: 30, t: 36, b: 54 },
    xaxis: { title: xTitle, gridcolor: t.grid, zerolinecolor: t.grid },
    yaxis: { automargin: true, gridcolor: 'transparent', tickfont: { size: 11.5 } },
    shapes, annotations,
  });
  Plotly.newPlot('lb-plot', traces, layout, PLOT_CFG);
}

function renderTable() {
  const q = (document.getElementById('lb-search').value || '').trim().toLowerCase();
  const list = DATA.models.filter(m => {
    if (m.family !== 'Baseline' && !ACTIVE_FAMILIES.has(m.family)) return false;
    if (!q) return true;
    return m.label.toLowerCase().includes(q) || m.family.toLowerCase().includes(q) || m.id.toLowerCase().includes(q);
  });

  const valFor = (m, k) => {
    if (k === 'cn_rsa_nh') return m.cn_rsa?.nh2015_coverage ?? -Infinity;
    if (k === 'ds_overall') return m.downstream.Overall ?? -Infinity;
    return m[k] ?? -Infinity;
  };
  list.sort((a, b) => {
    const va = valFor(a, TABLE_SORT.key), vb = valFor(b, TABLE_SORT.key);
    if (typeof va === 'string') return TABLE_SORT.asc ? va.localeCompare(vb) : vb.localeCompare(va);
    return TABLE_SORT.asc ? va - vb : vb - va;
  });

  const f3 = v => (v === null || v === undefined || !isFinite(v)) ? '—' : Number(v).toFixed(3);
  const f1 = v => (v === null || v === undefined || !isFinite(v)) ? '—' : Number(v).toFixed(1);

  document.getElementById('lb-table-body').innerHTML = list.map(m => `
    <tr>
      <td><span class="fam-dot" style="background:${m.color_detailed};margin-right:6px;"></span><strong>${m.label}</strong></td>
      <td>${m.family}</td>
      <td class="num">${f1(m.params_m)}</td>
      <td class="num">${f3(m.reg_nh2015)}</td>
      <td class="num">${f3(m.reg_b2021)}</td>
      <td class="num">${f3(m.cn_reg_nh)}</td>
      <td class="num">${f3(m.cn_reg_top50)}</td>
      <td class="num">${f3(m.rsa_nh2015)}</td>
      <td class="num">${f3(m.rsa_b2021)}</td>
      <td class="num">${f3(m.cn_rsa?.nh2015_coverage)}</td>
      <td class="num">${f3(m.downstream.Overall)}</td>
    </tr>
  `).join('');
}

function exportCSV() {
  const hdr = ['model_id', 'label', 'family', 'params_m', 'reg_nh2015', 'reg_b2021', 'cn_reg_nh', 'cn_reg_top50', 'rsa_nh2015', 'rsa_b2021', 'cn_rsa_nh', 'downstream_global'];
  const lines = [hdr.join(',')].concat(DATA.models.map(m => [
    m.id, `"${m.label}"`, `"${m.family}"`, m.params_m ?? '', m.reg_nh2015 ?? '', m.reg_b2021 ?? '',
    m.cn_reg_nh ?? '', m.cn_reg_top50 ?? '', m.rsa_nh2015 ?? '', m.rsa_b2021 ?? '',
    m.cn_rsa?.nh2015_coverage ?? '', m.downstream.Overall ?? ''
  ].join(',')));
  const blob = new Blob([lines.join('\n')], { type: 'text/csv' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'braindnn_paper_results.csv';
  a.click();
}

/* ==================== TAB 2: 3D BRAIN MAPS ==================== */
async function ensureMesh() {
  if (MESH) return MESH;
  if (!MESH_LOADING) {
    MESH_LOADING = (async () => {
      const resp = await fetch('data/fsaverage5_mesh.json.gz');
      const ds = new DecompressionStream('gzip');
      const stream = resp.body.pipeThrough(ds);
      const text = await new Response(stream).text();
      MESH = JSON.parse(text);
      return MESH;
    })();
  }
  return MESH_LOADING;
}

function initBrainTab() {
  const selA = document.getElementById('brain-model-a');
  const selB = document.getElementById('brain-model-b');
  const sorted = [...DATA.models].sort((a, b) => (b.cn_reg_top50 || 0) - (a.cn_reg_top50 || 0));
  const opts = sorted.map(m => `<option value="${m.id}">${m.label}</option>`).join('');
  selA.innerHTML = opts;
  selB.innerHTML = opts;
  selA.value = 'dasheng_06B';
  selB.value = 'braindnn_s2t';

  ['brain-mode', 'brain-model-a', 'brain-model-b', 'brain-view', 'brain-mask'].forEach(id => {
    document.getElementById(id).addEventListener('change', renderBrainTab);
  });
}

async function renderBrainTab() {
  const mode = document.getElementById('brain-mode').value;
  document.getElementById('brain-model-a-wrap').style.display = mode !== 'mean' ? 'flex' : 'none';
  document.getElementById('brain-model-b-wrap').style.display = mode === 'diff' ? 'flex' : 'none';

  const mesh = await ensureMesh();
  const modA = document.getElementById('brain-model-a').value;
  const modB = document.getElementById('brain-model-b').value;
  const view = document.getElementById('brain-view').value;
  const maskMode = document.getElementById('brain-mask').value;

  const byId = Object.fromEntries(DATA.models.map(m => [m.id, m]));
  let parcelVals, title, colorscale = 'Inferno', cmin = 0, cmax = 0.28;
  if (mode === 'mean') {
    parcelVals = DATA.parcels_meta.map(p => p.mean_r2);
    title = 'CNeuroMod Whole-Brain Test R² — Mean Across All 36 Models';
    cmax = 0.28;
  } else if (mode === 'single') {
    parcelVals = DATA.parcel_r2_by_model[modA];
    title = `CNeuroMod Test R² — ${byId[modA].label}`;
    cmax = Math.max(0.25, ...parcelVals.slice().sort((a, b) => a - b).slice(985));
  } else {
    const va = DATA.parcel_r2_by_model[modA], vb = DATA.parcel_r2_by_model[modB];
    parcelVals = va.map((x, i) => x - vb[i]);
    title = `Contrast ΔR² — ${byId[modA].label} minus ${byId[modB].label}`;
    colorscale = 'RdBu';
    const mx = Math.max(0.05, ...parcelVals.map(Math.abs).sort((a, b) => a - b).slice(985));
    cmin = -mx; cmax = mx;
  }
  document.getElementById('brain-title').textContent = title;

  let keepSet = null;
  if (maskMode === 'nh2015_coverage') keepSet = new Set(DATA.rois.nh2015_coverage);
  else if (maskMode === 'top50_predictable') keepSet = new Set(DATA.rois.top50_predictable);
  else if (maskMode === 'auditory_all') keepSet = new Set([...DATA.rois.auditory_core, ...DATA.rois.auditory_belt, ...DATA.rois.auditory_parabelt]);

  const nhSet = DATA.rois.nh2015_coverage;
  const meanNh = mean(nhSet.map(i => parcelVals[i]));
  const meanTop50 = mean(DATA.rois.top50_predictable.map(i => parcelVals[i]));
  document.getElementById('brain-stats-pill').textContent =
    `Shared ROI mean: ${meanNh.toFixed(3)} · Top-50 mean: ${meanTop50.toFixed(3)}`;

  const camFor = (hemi) => {
    if (view === 'dorsal') return { eye: { x: 0, y: 0, z: 2.1 }, up: { x: 0, y: 1, z: 0 } };
    const xSign = (hemi === 'lh') ? (view === 'lateral' ? -1.9 : 1.9) : (view === 'lateral' ? 1.9 : -1.9);
    return { eye: { x: xSign, y: 0.05, z: 0.15 }, up: { x: 0, y: 0, z: 1 } };
  };

  const t = themeColors();
  ['lh', 'rh'].forEach(hemi => {
    const h = mesh[hemi];
    const nV = h.x.length;
    const intensity = new Float32Array(nV);
    const hover = new Array(nV);
    for (let v = 0; v < nV; v++) {
      const pIdx = h.v2p[v];
      if (pIdx < 0 || pIdx >= 1000) {
        intensity[v] = mode === 'diff' ? 0 : -0.02;
        hover[v] = 'Medial wall';
      } else {
        const pm = DATA.parcels_meta[pIdx];
        const raw = parcelVals[pIdx];
        intensity[v] = (keepSet && !keepSet.has(pIdx)) ? (mode === 'diff' ? 0 : -0.02) : raw;
        hover[v] = `<b>${pm.name}</b><br>${pm.region}${pm.mmp ? ' · ' + pm.mmp : ''}<br>Coverage: ${pm.cov}${pm.top50 ? ' · Top-50' : ''}<br>Value: <b>${raw.toFixed(4)}</b>`;
      }
    }
    const trace = {
      type: 'mesh3d',
      x: h.x, y: h.y, z: h.z, i: h.i, j: h.j, k: h.k,
      intensity: Array.from(intensity),
      colorscale, reversescale: mode === 'diff', cmin, cmax,
      showscale: hemi === 'rh',
      colorbar: { title: mode === 'diff' ? 'ΔR²' : 'R²', thickness: 14, len: 0.72, tickfont: { color: t.ink } },
      text: hover, hovertemplate: '%{text}<extra></extra>',
      lighting: { ambient: 0.72, diffuse: 0.55, specular: 0.08, roughness: 0.7 },
    };
    const layout = baseLayout({
      margin: { l: 0, r: hemi === 'rh' ? 45 : 0, t: 4, b: 4 },
      scene: {
        xaxis: { visible: false }, yaxis: { visible: false }, zaxis: { visible: false },
        aspectmode: 'data', camera: camFor(hemi), bgcolor: t.bg,
      },
    });
    Plotly.newPlot(`brain-${hemi}`, [trace], layout, PLOT_CFG);
  });

  renderRegionAndAgreement(parcelVals);
}

function renderRegionAndAgreement(parcelVals) {
  const t = themeColors();
  const byReg = {};
  DATA.parcels_meta.forEach((p, idx) => {
    (byReg[p.region] = byReg[p.region] || []).push(parcelVals[idx]);
  });
  const regRows = Object.entries(byReg)
    .map(([r, vs]) => ({ r, m: mean(vs), n: vs.length }))
    .sort((a, b) => a.m - b.m);

  Plotly.newPlot('brain-regions-plot', [{
    type: 'bar', orientation: 'h',
    x: regRows.map(d => d.m), y: regRows.map(d => d.r),
    marker: { color: regRows.map(d => d.r.startsWith('Auditory') ? '#2563eb' : '#94a3b8') },
    customdata: regRows.map(d => d.n),
    hovertemplate: '<b>%{y}</b> (n=%{customdata} parcels)<br>Mean: <b>%{x:.4f}</b><extra></extra>',
  }], baseLayout({
    margin: { l: 175, r: 20, t: 16, b: 46 },
    xaxis: { title: 'Mean parcel R²', gridcolor: t.grid },
    yaxis: { automargin: true },
  }), PLOT_CFG);

  // Panel 4C: NH2015 & B2021 parcel spatial agreement
  const nhX = [], nhY = [], nhT = [], b2X = [], b2Y = [], b2T = [];
  DATA.parcels_meta.forEach((p, idx) => {
    if (p.cov !== 'shared') return;
    if (p.nh_r2 !== null) { nhX.push(p.nh_r2); nhY.push(parcelVals[idx]); nhT.push(`${p.name} (${p.region})`); }
    if (p.b2_r2 !== null) { b2X.push(p.b2_r2); b2Y.push(parcelVals[idx]); b2T.push(`${p.name} (${p.region})`); }
  });
  const rNh = spearman(nhX, nhY).r, rB2 = spearman(b2X, b2Y).r;

  Plotly.newPlot('brain-agreement-plot', [
    {
      type: 'scatter', mode: 'markers', name: `NH2015 shared (r_S = ${rNh.toFixed(2)})`,
      x: nhX, y: nhY, text: nhT,
      marker: { color: '#E69F00', symbol: 'diamond', size: 7, opacity: 0.85 },
      hovertemplate: '<b>%{text}</b><br>NH2015 R²: %{x:.3f}<br>CNeuroMod: %{y:.3f}<extra></extra>',
    },
    {
      type: 'scatter', mode: 'markers', name: `B2021 shared (r_S = ${rB2.toFixed(2)})`,
      x: b2X, y: b2Y, text: b2T,
      marker: { color: '#0072B2', symbol: 'square', size: 7, opacity: 0.82 },
      hovertemplate: '<b>%{text}</b><br>B2021 R²: %{x:.3f}<br>CNeuroMod: %{y:.3f}<extra></extra>',
    },
  ], baseLayout({
    margin: { l: 58, r: 18, t: 16, b: 48 },
    xaxis: { title: 'Parcel-averaged voxel R² (NH2015 / B2021)', gridcolor: t.grid },
    yaxis: { title: 'CNeuroMod parcel R²', gridcolor: t.grid },
    legend: { x: 0.02, y: 0.98, bgcolor: 'rgba(0,0,0,0)' },
  }), PLOT_CFG);
}

/* ==================== TAB 3: CORRELATIONS & ROBUSTNESS ==================== */
const CORR_PRESETS = {
  fig7_nh:   { x: 'ds_Overall', y: 'reg_nh2015', logx: false },
  fig7_b2:   { x: 'ds_Overall', y: 'reg_b2021',  logx: false },
  fig7_cn:   { x: 'ds_Overall', y: 'cn_reg_nh',  logx: false },
  fig5_reg:  { x: 'reg_nh2015', y: 'cn_reg_nh',  logx: false },
  fig5_rsa:  { x: 'rsa_nh2015', y: 'cn_rsa_nh',  logx: false },
  fig3_m:    { x: 'reg_nh2015', y: 'rsa_nh2015', logx: false },
  fig_s2_nh: { x: 'params_m',   y: 'reg_nh2015', logx: true },
  fig_s2_cn: { x: 'params_m',   y: 'cn_reg_nh',  logx: true },
};

function initCorrelations() {
  const optsHtml = AXIS_OPTIONS.map(o => `<option value="${o.id}">${o.label}</option>`).join('');
  document.getElementById('corr-x').innerHTML = optsHtml;
  document.getElementById('corr-y').innerHTML = optsHtml;

  const applyPreset = () => {
    const p = CORR_PRESETS[document.getElementById('corr-preset').value];
    if (p) {
      document.getElementById('corr-x').value = p.x;
      document.getElementById('corr-y').value = p.y;
      document.getElementById('corr-logx').checked = p.logx;
    }
    renderCorrScatter();
  };
  document.getElementById('corr-preset').addEventListener('change', applyPreset);
  ['corr-x', 'corr-y', 'corr-logx', 'corr-labels'].forEach(id => {
    document.getElementById(id).addEventListener('change', () => {
      if (id === 'corr-x' || id === 'corr-y') document.getElementById('corr-preset').value = 'custom';
      renderCorrScatter();
    });
  });
  document.getElementById('t1-subset').addEventListener('change', renderTable1Heatmap);
  document.getElementById('ompf-metric').addEventListener('change', renderOmpfHist);

  applyPreset();
  renderTable1Heatmap();
  renderOmpfHist();
}

function renderCorrScatter() {
  const xk = document.getElementById('corr-x').value;
  const yk = document.getElementById('corr-y').value;
  const logx = document.getElementById('corr-logx').checked;
  const showLabels = document.getElementById('corr-labels').checked;
  const xLbl = AXIS_OPTIONS.find(o => o.id === xk)?.label || xk;
  const yLbl = AXIS_OPTIONS.find(o => o.id === yk)?.label || yk;

  const pts = DATA.models
    .map(m => ({ m, x: getMetricVal(m, xk), y: getMetricVal(m, yk) }))
    .filter(p => p.x !== null && p.y !== null && isFinite(p.x) && isFinite(p.y) && (!logx || p.x > 0));

  const xsRaw = pts.map(p => p.x);
  const xsFit = logx ? xsRaw.map(Math.log10) : xsRaw;
  const ys = pts.map(p => p.y);
  const pr = pearson(xsFit, ys);
  const sr = spearman(xsRaw, ys);

  let extraStat = '';
  if (xk === 'ds_Overall') {
    const hi = pts.filter(p => p.x > -1);
    const prHi = pearson(hi.map(p => p.x), hi.map(p => p.y));
    extraStat = ` · r(>-1) = ${prHi.r.toFixed(2)}`;
  } else if (xk === 'params_m') {
    const ge40 = pts.filter(p => p.x >= 40);
    const pr40 = pearson(ge40.map(p => Math.log10(p.x)), ge40.map(p => p.y));
    extraStat = ` · r(≥40M) = ${pr40.r >= 0 ? '+' : ''}${pr40.r.toFixed(2)}`;
  }

  document.getElementById('corr-title').textContent = `${xLbl}  vs.  ${yLbl}`;
  document.getElementById('corr-stats').textContent =
    `${logx ? 'r_log' : 'r'} = ${pr.r.toFixed(2)} (p = ${fmtP(pr.p)}) · r_S = ${sr.r.toFixed(2)}${extraStat} · n = ${pts.length}`;

  const t = themeColors();
  const minX = Math.min(...xsFit), maxX = Math.max(...xsFit);
  const gridFit = Array.from({ length: 60 }, (_, i) => minX + (maxX - minX) * i / 59);
  const gridX = logx ? gridFit.map(v => Math.pow(10, v)) : gridFit;
  const gridY = gridFit.map(v => pr.slope * v + pr.intercept);

  const traces = [{
    type: 'scatter', mode: 'lines', x: gridX, y: gridY,
    line: { color: t.muted, width: 1.8, dash: 'dash' }, hoverinfo: 'skip', showlegend: false,
  }];

  // Within-family scaling ladders when x == params_m
  if (xk === 'params_m') {
    const byId = Object.fromEntries(pts.map(p => [p.m.id, p]));
    [
      ['ECMAE S→B→L', ['mel256-ec-small', 'mel256-ec-base', 'mel256-ec-large'], '#4c4c9b'],
      ['Dasheng B→XL→XXL', ['dasheng_base', 'dasheng_06B', 'dasheng_12B'], '#009999'],
    ].forEach(([name, seq, col]) => {
      const lp = seq.map(id => byId[id]).filter(Boolean);
      if (lp.length >= 2) {
        traces.push({
          type: 'scatter', mode: 'lines', name,
          x: lp.map(p => p.x), y: lp.map(p => p.y),
          line: { color: col, width: 2.5 }, hoverinfo: 'skip',
        });
      }
    });
  }

  // Group scatter by family for clean legend
  const fams = ['EnCodecMAE', 'BEATs', 'Dasheng', 'CNN9 (Kell2018)', 'ResNet50', 'Others', 'Baseline'];
  fams.forEach(fam => {
    const sub = pts.filter(p => p.m.family === fam);
    if (!sub.length) return;
    traces.push({
      type: 'scatter',
      mode: showLabels ? 'markers+text' : 'markers',
      name: fam,
      x: sub.map(p => p.x),
      y: sub.map(p => p.y),
      text: sub.map(p => p.m.label),
      textposition: 'top center',
      textfont: { size: 9.5, color: t.muted },
      marker: {
        size: 10, color: FAMILY_COLORS[fam],
        line: { color: isDark() ? '#0f172a' : '#ffffff', width: 1 },
      },
      hovertemplate: `<b>%{text}</b> (${fam})<br>${xLbl}: <b>%{x:.4f}</b><br>${yLbl}: <b>%{y:.4f}</b><extra></extra>`,
    });
  });

  Plotly.newPlot('corr-scatter', traces, baseLayout({
    margin: { l: 68, r: 24, t: 18, b: 56 },
    xaxis: { title: xLbl, type: logx ? 'log' : 'linear', gridcolor: t.grid },
    yaxis: { title: yLbl, gridcolor: t.grid },
    legend: { orientation: 'h', y: -0.18, x: 0.5, xanchor: 'center' },
  }), PLOT_CFG);
}

function renderTable1Heatmap() {
  const subset = document.getElementById('t1-subset').value;
  const rows = DATA.table1.filter(r => r.subset === subset);
  const tasks = ['NSynth', 'GC', 'SC', 'ER', 'FSD', 'ESC', 'Overall'];
  const yLbls = rows.map(r => `${r.method === 'Component' ? 'Comp.' : r.method} — ${r.dataset}`);
  const z = rows.map(r => tasks.map(t => r.tasks[t].r));
  const text = rows.map(r => tasks.map(t => {
    const v = r.tasks[t];
    const star = v.p < 0.01 ? '**' : (v.p < 0.05 ? '*' : '');
    return `${v.r.toFixed(2)}${star}`;
  }));
  const hover = rows.map((r, ri) => tasks.map(t => {
    const v = r.tasks[t];
    return `<b>${yLbls[ri]} · ${t}</b><br>r = ${v.r.toFixed(3)}<br>p = ${fmtP(v.p)}`;
  }));

  Plotly.newPlot('table1-heatmap', [{
    type: 'heatmap', x: tasks, y: yLbls, z, text, texttemplate: '%{text}',
    customdata: hover, hovertemplate: '%{customdata}<extra></extra>',
    colorscale: 'RdYlGn', zmin: 0, zmax: 0.95,
    colorbar: { title: 'r', thickness: 12 },
  }], baseLayout({
    margin: { l: 155, r: 24, t: 14, b: 42 },
    yaxis: { autorange: 'reversed', automargin: true },
  }), PLOT_CFG);
}

function renderOmpfHist() {
  const key = document.getElementById('ompf-metric').value;
  const d = DATA.ompf_dists[key];
  const centers = d.edges.slice(0, -1).map((e, i) => (e + d.edges[i + 1]) / 2);
  const t = themeColors();

  Plotly.newPlot('ompf-hist', [{
    type: 'bar', x: centers, y: d.counts,
    marker: { color: '#2563eb', opacity: 0.72 },
    hovertemplate: 'r ≈ %{x:.3f}<br>Draws: %{y}<extra></extra>',
  }], baseLayout({
    margin: { l: 56, r: 20, t: 44, b: 50 },
    xaxis: { title: 'Pearson r across 2,560 OMPF draws (n=15 families)', gridcolor: t.grid },
    yaxis: { title: 'Count (out of 2,560)', gridcolor: t.grid },
    shapes: [
      { type: 'line', x0: d.obs_r, x1: d.obs_r, y0: 0, y1: 1, yref: 'paper', line: { color: t.ink, width: 2.2, dash: 'dash' } },
      { type: 'line', x0: d.r_median, x1: d.r_median, y0: 0, y1: 1, yref: 'paper', line: { color: '#dc2626', width: 2.2 } },
    ],
    annotations: [{
      x: 0.02, y: 1.09, xref: 'paper', yref: 'paper', showarrow: false, xanchor: 'left',
      text: `Full (n=36): r=${d.obs_r.toFixed(2)} · OMPF med: r=${d.r_median.toFixed(2)} [90%: ${d.r_q05.toFixed(2)}–${d.r_q95.toFixed(2)}] · p<0.05: <b>${d.pct_sig_05}%</b>`,
      font: { size: 11.2, color: t.ink },
    }],
  }), PLOT_CFG);
}

/* ==================== TAB 4: PRETRAINING DYNAMICS ==================== */
function initDynamics() {
  const sel = document.getElementById('dyn-ds-task');
  const pt = DATA.dynamics.downstream_per_task || {};
  Object.keys(pt).forEach(tname => {
    const opt = document.createElement('option');
    opt.value = tname;
    opt.textContent = `HEAREval — ${tname}`;
    sel.appendChild(opt);
  });
  document.getElementById('dyn-metric').addEventListener('change', renderDynamics);
  document.getElementById('dyn-ds-task').addEventListener('change', renderDynamics);
}

function renderDynamics() {
  const metric = document.getElementById('dyn-metric').value;
  const dsKey = document.getElementById('dyn-ds-task').value;
  const dyn = DATA.dynamics;
  const nhb2 = dyn.nh_b2_reg_cvrsa;
  const cneu = metric === 'reg' ? dyn.cneuromod_reg : dyn.cneuromod_rsa;
  const steps = Object.keys(cneu).map(Number).filter(s => String(s) in nhb2).sort((a, b) => a - b);

  let dsSteps = dyn.downstream_global_steps, dsVals = dyn.downstream_global_z, dsLabel = 'HEAREval Overall (z)';
  if (dsKey !== 'global' && dyn.downstream_per_task?.[dsKey]) {
    const raw = dyn.downstream_per_task[dsKey];
    const allS = dyn.roi_layerwise_steps;
    dsSteps = []; dsVals = [];
    raw.forEach((v, i) => { if (v !== null && i < allS.length) { dsSteps.push(allS[i]); dsVals.push(v); } });
    dsLabel = dsKey;
  }
  const dsMap = Object.fromEntries(dsSteps.map((s, i) => [s, dsVals[i]]));
  const sCommon = dsSteps.filter(s => String(s) in nhb2 && String(s) in cneu);
  const gCommon = sCommon.map(s => dsMap[s]);

  const series = metric === 'reg' ? [
    ['B2021', '#0072B2', steps.map(s => nhb2[s].reg_B2021.mean), sCommon.map(s => nhb2[s].reg_B2021.mean)],
    ['NH2015', '#E69F00', steps.map(s => nhb2[s].reg_NH2015.mean), sCommon.map(s => nhb2[s].reg_NH2015.mean)],
    ['CNeuroMod (Top-50)', '#7B2CBF', steps.map(s => cneu[s].top50.r2_mean), sCommon.map(s => cneu[s].top50.r2_mean)],
    ['CNeuroMod (NH∩B2)', '#009E73', steps.map(s => cneu[s].nh.r2_mean), sCommon.map(s => cneu[s].nh.r2_mean)],
  ] : [
    ['B2021', '#0072B2', steps.map(s => nhb2[s].cv_rsa_B2021.mean), sCommon.map(s => nhb2[s].cv_rsa_B2021.mean)],
    ['NH2015', '#E69F00', steps.map(s => nhb2[s].cv_rsa_NH2015.mean), sCommon.map(s => nhb2[s].cv_rsa_NH2015.mean)],
    ['CNeuroMod (Top-50)', '#7B2CBF', steps.map(s => cneu[s].top50.r_mean), sCommon.map(s => cneu[s].top50.r_mean)],
    ['CNeuroMod (NH∩B2)', '#009E73', steps.map(s => cneu[s].nh.r_mean), sCommon.map(s => cneu[s].nh.r_mean)],
  ];

  const traces = [];
  const statBits = [];
  series.forEach(([name, col, ys, yc]) => {
    const rs = spearman(gCommon, yc).r;
    statBits.push(`${name}: r_S=${rs >= 0 ? '+' : ''}${rs.toFixed(2)}`);
    traces.push({
      type: 'scatter', mode: 'lines+markers', name: `${name} (r_S=${rs >= 0 ? '+' : ''}${rs.toFixed(2)})`,
      x: steps, y: ys, line: { color: col, width: 2.5 }, marker: { size: 6 },
    });
  });
  traces.push({
    type: 'scatter', mode: 'lines+markers', name: dsLabel,
    x: dsSteps, y: dsVals, yaxis: 'y2',
    line: { color: isDark() ? '#f8fafc' : '#1f2937', width: 2.3, dash: 'dash' },
    marker: { symbol: 'diamond', size: 6 },
  });
  document.getElementById('dyn-stats').textContent = statBits.slice(0, 3).join(' · ');

  const t = themeColors();
  Plotly.newPlot('dyn-main-plot', traces, baseLayout({
    margin: { l: 64, r: 68, t: 16, b: 56 },
    xaxis: { title: 'Pretraining steps', gridcolor: t.grid },
    yaxis: { title: metric === 'reg' ? 'Voxelwise Regression R²' : 'Cross-Validated RSA ρ', gridcolor: t.grid },
    yaxis2: { title: dsLabel, overlaying: 'y', side: 'right', showgrid: false },
    legend: { orientation: 'h', y: -0.2, x: 0.5, xanchor: 'center' },
  }), PLOT_CFG);

  // Layerwise Primary & Posterior hierarchy
  const lIdxs = [0, 2, 4, 6, 8, 9];
  const lCols = { 0: '#94D2BD', 2: '#2A9D8F', 4: '#3A86FF', 6: '#1D3557', 8: '#D62828', 9: '#F77F00' };
  [['Primary', 'dyn-prim-plot'], ['Posterior', 'dyn-post-plot']].forEach(([roiName, divId]) => {
    const mat = dyn.roi_layerwise_rsa[roiName];
    const lTraces = lIdxs.map(li => ({
      type: 'scatter', mode: 'lines',
      name: `Layer ${li + 1}${li === 9 ? ' (final)' : ''}`,
      x: dyn.roi_layerwise_steps, y: mat[li],
      line: { color: lCols[li], width: li >= 6 ? 2.4 : 1.8, dash: li === 9 ? 'dash' : 'solid' },
    }));
    Plotly.newPlot(divId, lTraces, baseLayout({
      margin: { l: 58, r: 16, t: 12, b: 52 },
      xaxis: { title: 'Pretraining steps', gridcolor: t.grid },
      yaxis: { title: 'NH2015 layer-wise RSA ρ', gridcolor: t.grid },
      legend: { orientation: 'h', y: -0.24, x: 0.5, xanchor: 'center' },
    }), PLOT_CFG);
  });
}

/* ==================== TAB 5: CONTROLLED ABLATIONS ==================== */
function initAblations() {
  ['cat-dataset', 'cat-metric'].forEach(id => document.getElementById(id).addEventListener('change', renderCategoryPlot));
  document.getElementById('spec-ds').addEventListener('change', renderSpatialSpec);
  ['ctx-metric', 'ctx-roi', 'ctx-subj'].forEach(id => document.getElementById(id).addEventListener('change', renderContextSweep));
}

function renderCategoryPlot() {
  const ds = document.getElementById('cat-dataset').value;
  const kind = document.getElementById('cat-metric').value;
  const order = [
    'mel256-ec-base', 'mel256-ec-base-as', 'mel256-ec-base-ll', 'mel256-ec-base-fma',
    'BEATs_iter3', 'dasheng_base', 'braindnn_wav2vec2', 'braindnn_s2t',
    'braindnn_resnet50_word_speaker_audioset', 'braindnn_spectemp_filters',
  ];
  const byM = Object.fromEntries(DATA.category_stratified.filter(r => r.dataset === ds).map(r => [r.model, r]));
  const rows = order.map(m => byM[m]).filter(Boolean);
  const doms = [
    ['Speech+Voc', 'Speech & Vocal (n=30)', '#D55E00'],
    ['Music', 'Music & Song (n=35)', '#0072B2'],
    ['Environmental', 'Environmental (n=100)', '#009E73'],
  ];
  const traces = doms.map(([dk, lbl, col]) => ({
    type: 'bar', name: lbl,
    x: rows.map(r => r.label),
    y: rows.map(r => r[kind][dk][0]),
    error_y: { type: 'data', array: rows.map(r => r[kind][dk][1]), visible: true },
    marker: { color: col, opacity: 0.88 },
  }));
  const t = themeColors();
  Plotly.newPlot('cat-plot', traces, baseLayout({
    barmode: 'group', margin: { l: 62, r: 20, t: 28, b: 80 },
    yaxis: { title: kind === 'reg' ? `Held-out R² (${ds})` : `Within-domain RSA ρ (${ds})`, gridcolor: t.grid },
    legend: { orientation: 'h', y: 1.12, x: 0.5, xanchor: 'center' },
    shapes: [{
      type: 'rect', x0: -0.45, x1: 3.45, y0: 0, y1: 1, yref: 'paper',
      fillcolor: 'rgba(99,102,241,0.08)', line: { width: 0 }, layer: 'below',
    }],
    annotations: [{
      x: 1.5, y: 0.97, yref: 'paper', text: 'Controlled ECMAE data ablation',
      showarrow: false, font: { size: 11, color: '#4f46e5' },
    }],
  }), PLOT_CFG);
}

function renderSpatialHeatmap() {
  const sp = DATA.spatial;
  const n = sp.models.length;
  const comb = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1.0 : (i > j ? sp.corr_nh2015[i][j] : sp.corr_cneuromod_roi[i][j])))
  );
  const hover = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => {
      if (i === j) return `<b>${sp.labels[i]}</b> (self)`;
      const ds = i > j ? 'NH2015 voxels' : 'CNeuroMod matched ROI';
      return `<b>${sp.labels[i]} ↔ ${sp.labels[j]}</b><br>${ds}: r_S = <b>${comb[i][j].toFixed(3)}</b>`;
    })
  );
  document.getElementById('spatial-med-pill').textContent =
    `Med r_S: NH2015 = ${sp.median_nh2015.toFixed(3)} · CNeuroMod ROI = ${sp.median_cneuromod_roi.toFixed(3)}`;

  Plotly.newPlot('spatial-heatmap', [{
    type: 'heatmap', x: sp.labels, y: sp.labels, z: comb,
    customdata: hover, hovertemplate: '%{customdata}<extra></extra>',
    colorscale: 'Viridis', zmin: 0.55, zmax: 1.0,
    colorbar: { title: 'r_S', thickness: 12 },
  }], baseLayout({
    margin: { l: 112, r: 14, t: 12, b: 108 },
    xaxis: { tickangle: -90, tickfont: { size: 9 } },
    yaxis: { autorange: 'reversed', tickfont: { size: 9 } },
  }), PLOT_CFG);
}

function renderSpatialSpec() {
  const ds = document.getElementById('spec-ds').value;
  const rows = DATA.spatial.peak_vs_median;
  const t = themeColors();
  const fams = ['EnCodecMAE', 'BEATs', 'Dasheng', 'CNN9 (Kell2018)', 'ResNet50', 'Others', 'Baseline'];
  const traces = fams.map(fam => {
    const sub = rows.filter(r => r.family === fam);
    return {
      type: 'scatter', mode: 'markers+text', name: fam,
      x: sub.map(r => ds === 'nh' ? r.nh_med : r.cn_med),
      y: sub.map(r => ds === 'nh' ? r.nh_p95 : r.cn_p95),
      text: sub.map(r => r.label), textposition: 'top center', textfont: { size: 8.5, color: t.muted },
      customdata: sub.map(r => ds === 'nh' ? r.nh_ratio : r.cn_ratio),
      marker: { size: 10, color: FAMILY_COLORS[fam], line: { color: '#fff', width: 0.8 } },
      hovertemplate: '<b>%{text}</b><br>Median R²: %{x:.3f}<br>Peak (95th pct) R²: %{y:.3f}<br>Peak/Median ratio: <b>%{customdata:.2f}×</b><extra></extra>',
    };
  });
  Plotly.newPlot('spatial-spec-plot', traces, baseLayout({
    margin: { l: 62, r: 18, t: 14, b: 56 },
    xaxis: { title: 'Median R² across voxels / parcels', gridcolor: t.grid },
    yaxis: { title: 'Peak R² (95th percentile)', gridcolor: t.grid },
    legend: { orientation: 'h', y: -0.2, x: 0.5, xanchor: 'center' },
  }), PLOT_CFG);
}

function renderContextSweep() {
  const kind = document.getElementById('ctx-metric').value;
  const roi = document.getElementById('ctx-roi').value;
  const showSubj = document.getElementById('ctx-subj').checked;
  const src = DATA.context_sweep[kind];
  const t = themeColors();
  const traces = [];

  [['BEATs_iter3', 'BEATs (It 3)', '#e69d00', 'solid'], ['dasheng_06B', 'Dasheng (XL)', '#009999', 'dash']].forEach(([base, lbl, col, dash]) => {
    const pts = Object.entries(src)
      .filter(([v]) => v === base || v.startsWith(base + '_ctx'))
      .map(([, rec]) => ({ w: rec.window, sv: rec.per_roi[roi] }))
      .filter(p => p.sv && p.sv.length)
      .sort((a, b) => a.w - b.w);

    const xs = pts.map(p => p.w);
    if (showSubj) {
      for (let si = 0; si < pts[0].sv.length; si++) {
        traces.push({
          type: 'scatter', mode: 'lines', x: xs, y: pts.map(p => p.sv[si]),
          line: { color: col, width: 1.1, dash }, opacity: 0.28,
          hoverinfo: 'skip', showlegend: false,
        });
      }
    }
    traces.push({
      type: 'scatter', mode: 'lines+markers', name: lbl,
      x: xs, y: pts.map(p => mean(p.sv)),
      line: { color: col, width: 3, dash }, marker: { size: 8 },
    });
  });

  const ecVals = src['mel256-ec-base_st-nopn']?.per_roi?.[roi] || [];
  const shapes = [], annotations = [];
  if (ecVals.length) {
    const ecM = mean(ecVals);
    shapes.push({
      type: 'line', x0: 1.3, x1: 10.2, y0: ecM, y1: ecM,
      line: { color: '#4c4c9b', width: 2.2, dash: 'dot' },
    });
    annotations.push({
      x: 10.1, y: ecM, xanchor: 'right', yanchor: 'bottom',
      text: `ECMAE (It 2) [4s training]: ${ecM.toFixed(3)}`,
      showarrow: false, font: { size: 11, color: '#4c4c9b' },
    });
  }

  Plotly.newPlot('ctx-plot', traces, baseLayout({
    margin: { l: 64, r: 24, t: 16, b: 52 },
    xaxis: { title: 'Causal audio context window (s)', tickvals: [1.49, 4, 6, 8, 10], gridcolor: t.grid },
    yaxis: { title: kind === 'reg' ? 'CNeuroMod Regression R²' : 'CNeuroMod CV-RSA ρ', gridcolor: t.grid },
    shapes, annotations,
    legend: { orientation: 'h', y: 1.1, x: 0.5, xanchor: 'center' },
  }), PLOT_CFG);
}

/* ==================== NAVIGATION & BOOTSTRAP ==================== */
function activateTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.tab === tabId));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === `tab-${tabId}`));

  if (!RENDERED_TABS.has(tabId)) {
    RENDERED_TABS.add(tabId);
    if (tabId === 'brain') renderBrainTab();
    else if (tabId === 'correlations') initCorrelations();
    else if (tabId === 'dynamics') { initDynamics(); renderDynamics(); }
    else if (tabId === 'ablations') { initAblations(); renderCategoryPlot(); renderSpatialHeatmap(); renderSpatialSpec(); renderContextSweep(); }
  }
  setTimeout(() => {
    document.querySelectorAll(`#tab-${tabId} .plot-box`).forEach(el => {
      if (el.data) Plotly.Plots.resize(el);
    });
  }, 50);
}

function rerenderActiveTheme() {
  const activeTab = document.querySelector('.tab-btn.active').dataset.tab;
  RENDERED_TABS.clear();
  renderLeaderboard();
  if (activeTab === 'brain') { RENDERED_TABS.add('brain'); renderBrainTab(); }
  else if (activeTab === 'correlations') { RENDERED_TABS.add('correlations'); renderCorrScatter(); renderTable1Heatmap(); renderOmpfHist(); }
  else if (activeTab === 'dynamics') { RENDERED_TABS.add('dynamics'); renderDynamics(); }
  else if (activeTab === 'ablations') { RENDERED_TABS.add('ablations'); renderCategoryPlot(); renderSpatialHeatmap(); renderSpatialSpec(); renderContextSweep(); }
}

async function boot() {
  try {
    const resp = await fetch('data/paper_data.json');
    DATA = await resp.json();
    initLeaderboards();
    initBrainTab();
    RENDERED_TABS.add('leaderboards');

    document.querySelectorAll('.tab-btn').forEach(btn => {
      btn.addEventListener('click', () => activateTab(btn.dataset.tab));
    });
    document.getElementById('theme-toggle').addEventListener('click', () => {
      const next = isDark() ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      document.getElementById('theme-toggle').textContent = next === 'dark' ? '☀️ Light' : '🌙 Dark';
      rerenderActiveTheme();
    });
  } catch (err) {
    document.getElementById('loading-text').textContent = 'Failed to load data/paper_data.json: ' + err.message;
    return;
  }
  document.getElementById('loading-overlay').classList.add('hidden');
}

document.addEventListener('DOMContentLoaded', boot);
