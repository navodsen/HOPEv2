// Point this at your backend. Defaults to local dev.
const API_BASE = window.RENAL_MATCH_API_BASE || "http://localhost:8000";

const ALLELE_POOLS = {
  A: Array.from({length:9}, (_,i)=>String(i+1).padStart(2,'0')+':01'),
  B: Array.from({length:9}, (_,i)=>String(i+7).padStart(2,'0')+':01'),
  DR: Array.from({length:9}, (_,i)=>String(i+1).padStart(2,'0')+':01'),
};
const COLORS = ['#14625F','#C05621','#3B6FB6','#8B5CF6','#B6463B','#2F8F7A','#9C6F00'];

let CITIES = [];
let chartInstance = null;

// ---------------------------------------------------------------------
// Build form
// ---------------------------------------------------------------------
const cityEl = document.getElementById('city');
const hlaGrid = document.getElementById('hlaGrid');
const hlaSelects = {};
['A','B','DR'].forEach(locus => {
  const lab = document.createElement('div'); lab.className='lab'; lab.textContent = 'HLA-'+locus;
  hlaGrid.appendChild(lab);
  hlaSelects[locus] = [];
  for (let k=0;k<2;k++) {
    const sel = document.createElement('select');
    ALLELE_POOLS[locus].forEach(a => { const o=document.createElement('option'); o.value=a; o.textContent=a; sel.appendChild(o); });
    hlaGrid.appendChild(sel);
    hlaSelects[locus].push(sel);
  }
});

document.getElementById('biomarker').addEventListener('input', e => {
  document.getElementById('biomarkerVal').textContent = parseFloat(e.target.value).toFixed(1);
});

const weightDefs = [
  {key:'hla', label:'HLA match', def:0.35},
  {key:'distance', label:'Distance', def:0.25},
  {key:'organ_health', label:'Organ health', def:0.25},
  {key:'age', label:'Donor age', def:0.15},
];
const weightsEl = document.getElementById('weights');
const weightInputs = {};
weightDefs.forEach(w => {
  const row = document.createElement('div'); row.className='wrow';
  const lab = document.createElement('div'); lab.className='wlabel'; lab.textContent = w.label;
  const inp = document.createElement('input'); inp.type='range'; inp.min=0; inp.max=1; inp.step=0.05; inp.value=w.def;
  const val = document.createElement('div'); val.className='wval'; val.textContent = w.def.toFixed(2);
  inp.addEventListener('input', ()=> val.textContent = parseFloat(inp.value).toFixed(2));
  row.appendChild(lab); row.appendChild(inp); row.appendChild(val);
  weightsEl.appendChild(row);
  weightInputs[w.key] = inp;
});

function randomAllele(locus) { return ALLELE_POOLS[locus][Math.floor(Math.random()*ALLELE_POOLS[locus].length)]; }
function randomizePatient() {
  document.getElementById('bloodType').value = ['O','A','B','AB'][Math.floor(Math.random()*4)];
  document.getElementById('age').value = Math.round(20 + Math.random()*60);
  document.getElementById('bmi').value = (19 + Math.random()*15).toFixed(1);
  const bm = (Math.random()*10).toFixed(1);
  document.getElementById('biomarker').value = bm;
  document.getElementById('biomarkerVal').textContent = bm;
  if (CITIES.length) cityEl.value = CITIES[Math.floor(Math.random()*CITIES.length)].name;
  ['A','B','DR'].forEach(locus => hlaSelects[locus].forEach(sel => sel.value = randomAllele(locus)));
}
document.getElementById('randomizeBtn').addEventListener('click', randomizePatient);

// ---------------------------------------------------------------------
// API calls
// ---------------------------------------------------------------------
async function loadMeta() {
  const statusEl = document.getElementById('apiStatus');
  try {
    const [health, meta] = await Promise.all([
      fetch(`${API_BASE}/api/health`).then(r=>r.json()),
      fetch(`${API_BASE}/api/meta`).then(r=>r.json()),
    ]);
    statusEl.textContent = `connected · ${health.donor_pool_size} donors in pool`;
    document.getElementById('modelBanner').style.display = health.cox_model_loaded ? 'none' : 'block';

    CITIES = meta.cities;
    cityEl.innerHTML = '';
    CITIES.forEach(c => { const o=document.createElement('option'); o.value=c.name; o.textContent=c.name; cityEl.appendChild(o); });
    randomizePatient();
  } catch (err) {
    statusEl.textContent = 'API unreachable — is the backend running?';
    document.getElementById('runBtn').disabled = true;
    document.getElementById('tableWrap').innerHTML =
      `<div class="errorbox">Could not reach the backend at ${API_BASE}.<br>Start it with <code>uvicorn app.main:app --reload</code> from the backend/ folder.</div>`;
  }
}

async function runMatching() {
  const runBtn = document.getElementById('runBtn');
  runBtn.disabled = true; runBtn.textContent = 'Matching…';

  const city = CITIES.find(c => c.name === cityEl.value) || CITIES[0];
  const payload = {
    recipient: {
      blood_type: document.getElementById('bloodType').value,
      age: parseFloat(document.getElementById('age').value),
      bmi: parseFloat(document.getElementById('bmi').value),
      biological_markers: parseFloat(document.getElementById('biomarker').value),
      latitude: city.latitude,
      longitude: city.longitude,
      hla: {
        A: [hlaSelects.A[0].value, hlaSelects.A[1].value],
        B: [hlaSelects.B[0].value, hlaSelects.B[1].value],
        DR: [hlaSelects.DR[0].value, hlaSelects.DR[1].value],
      },
    },
    weights: {
      hla: parseFloat(weightInputs.hla.value),
      distance: parseFloat(weightInputs.distance.value),
      organ_health: parseFloat(weightInputs.organ_health.value),
      age: parseFloat(weightInputs.age.value),
    },
    shortlist_size: 30,
    top_n: 5,
  };

  try {
    const res = await fetch(`${API_BASE}/api/match`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(()=>({detail: res.statusText}));
      throw new Error(err.detail || 'Request failed');
    }
    const data = await res.json();
    renderSummary(payload.recipient, data, city.name);
    renderTable(data);
    renderChart(data.top_curves);
  } catch (err) {
    document.getElementById('tableWrap').innerHTML = `<div class="errorbox">${err.message}</div>`;
  } finally {
    runBtn.disabled = false; runBtn.textContent = 'Find & rank donors';
  }
}
document.getElementById('runBtn').addEventListener('click', runMatching);

// ---------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------
function renderSummary(recipient, data, cityName) {
  const bar = document.getElementById('summaryBar');
  bar.style.display = 'flex';
  bar.innerHTML = `
    <div class="stat"><div class="v">${data.n_abo_compatible}/${data.n_total_donor_pool}</div><div class="l">ABO-compatible donors</div></div>
    <div class="stat"><div class="v">${recipient.blood_type}</div><div class="l">Recipient blood type</div></div>
    <div class="stat"><div class="v">${cityName}</div><div class="l">Recipient location</div></div>
  `;
}

function renderTable(data) {
  const topIds = new Set(data.top_curves.map(c => c.donor_id));
  const rows = data.candidates.slice(0, 15).map(d => {
    const isTop = topIds.has(d.donor_id);
    const survCell = d.predicted_survival_at_horizon != null
      ? `<span class="pill ${d.predicted_survival_at_horizon>0.85?'pill-good':'pill-warn'}">${(d.predicted_survival_at_horizon*100).toFixed(1)}%</span>`
      : '<span style="color:#9aa4ab">—</span>';
    return `<tr class="${isTop?'top':''}">
      <td>${d.donor_id}</td><td>${d.blood_type}</td><td>${d.age}</td><td>${d.city}</td>
      <td>${d.distance_km.toFixed(0)} km</td><td>${d.driving_duration_hours.toFixed(1)} h</td>
      <td>${d.hla_matched_total}/6</td><td>${d.organ_health_score.toFixed(2)}</td>
      <td>${d.combined_score.toFixed(3)}</td><td>${survCell}</td>
    </tr>`;
  }).join('');
  document.getElementById('tableWrap').innerHTML = `
    <table>
      <thead><tr><th>Donor</th><th>ABO</th><th>Age</th><th>City</th><th>Distance</th><th>Est. CIT</th><th>HLA</th><th>Organ hlth</th><th>Combined</th><th>5y survival*</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <div class="footnote">*From the trained Cox model on the server (rank_shortlist_by_predicted_survival) — the authoritative final ranking. combined_score is the cheap pre-filter used to build the shortlist. Rows outlined in teal are charted above.</div>
  `;
}

function renderChart(curves) {
  const ctx = document.getElementById('survChart').getContext('2d');
  if (chartInstance) chartInstance.destroy();
  if (!curves || curves.length === 0) {
    document.getElementById('chartLegend').innerHTML = '';
    document.getElementById('chartFoot').textContent = 'No Cox model loaded on the server — survival curves unavailable.';
    return;
  }
  const labels = curves[0].time_years.map(y => y.toFixed(1));
  const datasets = curves.map((c,i) => ({
    label: c.donor_id, data: c.survival, borderColor: COLORS[i%COLORS.length],
    backgroundColor: COLORS[i%COLORS.length], borderWidth: 2.25, pointRadius: 0, tension: 0.15,
  }));
  chartInstance = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive:true, maintainAspectRatio:false, interaction: { mode:'index', intersect:false },
      scales: {
        x: { title:{display:true, text:'Years post-transplant', font:{family:"monospace", size:11}}, ticks:{maxTicksLimit:13, font:{family:"monospace", size:10}}, grid:{color:'#EEF1F2'} },
        y: { min:0, max:1, title:{display:true, text:'Predicted graft survival', font:{family:"monospace", size:11}}, ticks:{font:{family:"monospace", size:10}}, grid:{color:'#EEF1F2'} },
      },
      plugins: { legend:{display:false} },
    }
  });
  document.getElementById('chartLegend').innerHTML = curves.map((c,i)=>
    `<div class="li"><span class="swatch" style="background:${COLORS[i%COLORS.length]}"></span>${c.donor_id}</div>`
  ).join('');
  document.getElementById('chartFoot').textContent = 'Curves from the Cox proportional-hazards model loaded server-side (your exported cox_model.pkl).';
}

loadMeta();
