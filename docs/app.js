const MODELS = {
  "llama3-70b": { name: "Llama-3 70B", weightsGb: 140, kvBytesPerTok: 327680, flopsPerTok: 1.4e11 },
  "qwen25-32b": { name: "Qwen-2.5 32B", weightsGb: 64, kvBytesPerTok: 262144, flopsPerTok: 6.4e10 },
  "deepseek-v3": { name: "DeepSeek-V3 (MLA)", weightsGb: 135, kvBytesPerTok: 70272, flopsPerTok: 7.4e10 },
  "mistral-7b": { name: "Mistral 7B", weightsGb: 14, kvBytesPerTok: 131072, flopsPerTok: 1.4e10 }
};

const GPUS = {
  "h100": { name: "H100 SXM", bwTBps: 3.35, peakTflops: 989, hbmGb: 80 },
  "a100": { name: "A100 80GB", bwTBps: 2.04, peakTflops: 312, hbmGb: 80 },
  "l40s": { name: "L40S", bwTBps: 0.86, peakTflops: 362, hbmGb: 48 }
};

const els = {
  modelPreset: document.getElementById("modelPreset"),
  gpuPreset: document.getElementById("gpuPreset"),
  batchSlider: document.getElementById("batchSlider"),
  ctxSlider: document.getElementById("ctxSlider"),
  prefixSlider: document.getElementById("prefixSlider"),
  batchVal: document.getElementById("batchVal"),
  ctxVal: document.getElementById("ctxVal"),
  prefixVal: document.getElementById("prefixVal"),
  aiVal: document.getElementById("aiVal"),
  tpotVal: document.getElementById("tpotVal"),
  kvMemVal: document.getElementById("kvMemVal"),
  savingsVal: document.getElementById("savingsVal"),
  regimeCard: document.getElementById("regimeCard"),
  regimeVal: document.getElementById("regimeVal"),
  regimeNote: document.getElementById("regimeNote"),
  segWeights: document.getElementById("segWeights"),
  segKv: document.getElementById("segKv"),
  segFree: document.getElementById("segFree"),
  canvas: document.getElementById("rooflineCanvas"),
  jsonUpload: document.getElementById("jsonUpload"),
  exportBtn: document.getElementById("exportBtn")
};

const ctx = els.canvas.getContext("2d");

function computeMetrics() {
  const m = MODELS[els.modelPreset.value];
  const g = GPUS[els.gpuPreset.value];
  const batch = Number(els.batchSlider.value);
  const seq = Number(els.ctxSlider.value);
  const prefixHit = Number(els.prefixSlider.value) / 100;

  const rawKvGb = (batch * seq * m.kvBytesPerTok) / 1e9;
  const effKvGb = rawKvGb * (1 - prefixHit);
  const savingsGb = rawKvGb - effKvGb;

  const bytesRead = (m.weightsGb * 1e9) + (effKvGb * 1e9);
  const flops = batch * m.flopsPerTok;
  const ai = flops / bytesRead;

  const ridgePoint = (g.peakTflops * 1e12) / (g.bwTBps * 1e12);
  const attainableTflops = Math.min(g.peakTflops, ai * g.bwTBps);
  const tokPerSec = (attainableTflops * 1e12) / m.flopsPerTok;

  return { m, g, batch, seq, prefixHit, rawKvGb, effKvGb, savingsGb, ai, ridgePoint, attainableTflops, tokPerSec };
}

function drawRoofline(res) {
  const w = els.canvas.width;
  const h = els.canvas.height;
  ctx.clearRect(0, 0, w, h);

  const pad = { l: 58, r: 24, t: 24, b: 40 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const mapX = (ai) => pad.l + ((Math.log10(Math.max(0.1, Math.min(1000, ai))) - (-1)) / 4) * pw;
  const mapY = (tf) => pad.t + ph - ((Math.log10(Math.max(1, Math.min(2000, tf))) - 0) / 3.3) * ph;

  ctx.strokeStyle = "#1f2937";
  ctx.lineWidth = 1;
  [0.1, 1, 10, 100, 1000].forEach((v) => {
    const x = mapX(v);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, pad.t + ph); ctx.stroke();
    ctx.fillStyle = "#6b7280";
    ctx.font = "11px monospace";
    ctx.fillText(String(v), x - 8, h - 16);
  });
  [1, 10, 100, 1000].forEach((v) => {
    const y = mapY(v);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(pad.l + pw, y); ctx.stroke();
    ctx.fillStyle = "#6b7280";
    ctx.fillText(String(v), 14, y + 4);
  });

  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(mapX(0.1), mapY(0.1 * res.g.bwTBps));
  ctx.lineTo(mapX(res.ridgePoint), mapY(res.g.peakTflops));
  ctx.lineTo(mapX(1000), mapY(res.g.peakTflops));
  ctx.stroke();

  const ox = mapX(res.ai);
  const oy = mapY(res.attainableTflops);
  ctx.fillStyle = res.ai >= res.ridgePoint ? "#34d399" : "#fbbf24";
  ctx.beginPath();
  ctx.arc(ox, oy, 7, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#e5e7eb";
  ctx.font = "12px monospace";
  ctx.fillText(`AI: ${res.ai.toFixed(1)} FLOP/B`, Math.min(ox + 10, w - 140), Math.max(oy - 10, 30));
  ctx.fillText("Arithmetic Intensity (FLOP/Byte)", w / 2 - 100, h - 4);
}

function render() {
  const res = computeMetrics();
  els.batchVal.textContent = res.batch;
  els.ctxVal.textContent = res.seq.toLocaleString();
  els.prefixVal.textContent = `${Math.round(res.prefixHit * 100)}%`;

  els.aiVal.innerHTML = `${res.ai.toFixed(1)} <span class="unit">FLOP/B</span>`;
  els.tpotVal.innerHTML = `${Math.round(res.tokPerSec).toLocaleString()} <span class="unit">tok/s</span>`;
  els.kvMemVal.innerHTML = `${res.effKvGb.toFixed(1)} <span class="unit">GB</span>`;
  els.savingsVal.innerHTML = `${res.savingsGb.toFixed(1)} <span class="unit">GB</span>`;

  const isCompute = res.ai >= res.ridgePoint;
  els.regimeCard.classList.toggle("compute", isCompute);
  els.regimeVal.textContent = isCompute ? "COMPUTE-BOUND" : "MEMORY-BANDWIDTH BOUND";
  els.regimeNote.textContent = isCompute
    ? "Tensor cores saturated! Further batching yields diminishing throughput gains."
    : "KV-cache & weight reads dominate step latency. Increase batch size or prefix sharing.";

  const totalHbm = res.g.hbmGb;
  const wPct = Math.min(100, (res.m.weightsGb / totalHbm) * 100);
  const kvPct = Math.min(100 - wPct, (res.effKvGb / totalHbm) * 100);
  const fPct = Math.max(0, 100 - wPct - kvPct);
  els.segWeights.style.width = `${wPct}%`;
  els.segKv.style.width = `${kvPct}%`;
  els.segFree.style.width = `${fPct}%`;

  drawRoofline(res);
}

[els.modelPreset, els.gpuPreset, els.batchSlider, els.ctxSlider, els.prefixSlider].forEach((el) => {
  el.addEventListener("input", render);
});

els.exportBtn.addEventListener("click", () => {
  const res = computeMetrics();
  const blob = new Blob([JSON.stringify(res, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `kv-roofline-${els.modelPreset.value}.json`;
  a.click();
});

render();
