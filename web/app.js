// Interactive visual explainer — Hero + Screen 1 (offline-first, deterministic replay).
(function () {
  "use strict";

  const DATA = window.CHIMERIC_DATA;
  const I18N = window.CHIMERIC_I18N;
  const PALETTE = DATA.palette;

  const ICON_PLAY = '<polygon points="2.5,1.5 11,6 2.5,10.5"></polygon>';
  const ICON_PAUSE = '<rect x="2" y="1.5" width="3" height="9" rx="0.8"></rect><rect x="7" y="1.5" width="3" height="9" rx="0.8"></rect>';
  const ICON_PLAY_14 = '<polygon points="3,2 12.5,7 3,12"></polygon>';
  const ICON_PAUSE_14 = '<rect x="2.5" y="2" width="3.2" height="10" rx="0.9"></rect><rect x="8.3" y="2" width="3.2" height="10" rx="0.9"></rect>';

  let currentLang = "en";

  function t(key, vars) {
    const dict = I18N[currentLang];
    let text = dict[key];
    if (typeof text !== "string") return "";
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        text = text.replaceAll("{" + k + "}", String(v));
      }
    }
    return text;
  }

  function fmtPct(frac, digits = 1) {
    return (frac * 100).toFixed(digits) + "%";
  }

  function fmtInt(n) {
    return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f");
  }

  function ruleColor(ruleName) {
    return PALETTE[ruleName] || "#555555";
  }

  // ---------- Deterministic swap replay engine (zero rule logic in JS) ----------

  class RunReplay {
    constructor(runData) {
      this.data = runData;
      this.n = runData.n;
      this.swapsTotal = runData.swaps_total;
      this.swaps = runData.swaps;
      this.matchingPairs = runData.matching_pairs;
      this.values = new Int32Array(this.n);
      this.labels = new Int32Array(this.n);
      this.step = 0;
      this.lastSwap = null;
      this.reset();
    }

    reset() {
      for (let i = 0; i < this.n; i++) {
        this.values[i] = this.data.init_values[i];
        this.labels[i] = this.data.init_labels[i];
      }
      this.step = 0;
      this.lastSwap = null;
    }

    seek(target) {
      const clamped = Math.max(0, Math.min(this.swapsTotal, Math.round(target)));
      if (clamped === this.step) return;
      if (clamped > this.step) {
        while (this.step < clamped) {
          const base = this.step * 2;
          const a = this.swaps[base];
          const b = this.swaps[base + 1];
          const tv = this.values[a];
          this.values[a] = this.values[b];
          this.values[b] = tv;
          const tl = this.labels[a];
          this.labels[a] = this.labels[b];
          this.labels[b] = tl;
          this.step++;
        }
      } else {
        while (this.step > clamped) {
          this.step--;
          const base = this.step * 2;
          const a = this.swaps[base];
          const b = this.swaps[base + 1];
          const tv = this.values[a];
          this.values[a] = this.values[b];
          this.values[b] = tv;
          const tl = this.labels[a];
          this.labels[a] = this.labels[b];
          this.labels[b] = tl;
        }
      }
      if (this.step > 0) {
        const base = (this.step - 1) * 2;
        this.lastSwap = [this.swaps[base], this.swaps[base + 1]];
      } else {
        this.lastSwap = null;
      }
    }

    neighborsShare() {
      return this.matchingPairs[this.step] / (this.n - 1);
    }

    labelRule(label) {
      return this.data.algotypes[String(label)];
    }
  }

  // ---------- High-DPI canvas helpers ----------

  function prepareCanvas(canvas) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(10, Math.round(rect.width));
    const h = Math.max(10, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function fillCapsule(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h - rr);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rr, y + h);
    ctx.lineTo(x + rr, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rr);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.closePath();
    ctx.fill();
  }

  function roundedTopRect(ctx, x, y, w, h, r) {
    const rr = Math.min(r, w / 2, h);
    ctx.beginPath();
    ctx.moveTo(x, y + h);
    ctx.lineTo(x, y + rr);
    ctx.quadraticCurveTo(x, y, x + rr, y);
    ctx.lineTo(x + w - rr, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rr);
    ctx.lineTo(x + w, y + h);
    ctx.closePath();
    ctx.fill();
  }

  function drawBars(canvas, replay, opts = {}) {
    const { ctx, w, h } = prepareCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const n = replay.n;
    const padX = 4;
    const topArcSpace = opts.showArc ? 26 : 12;
    const ribbonSpace = 16;
    const plotW = w - padX * 2;
    const plotH = h - topArcSpace - ribbonSpace - 6;
    const stepX = plotW / n;
    const barGap = stepX > 6 ? 1.5 : stepX > 4 ? 1.0 : 0.5;
    const barW = Math.max(1.2, stepX - barGap);
    const baseY = topArcSpace + plotH;

    // Subtle baseline
    ctx.strokeStyle = "#2c313c";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padX, baseY + 0.5);
    ctx.lineTo(w - padX, baseY + 0.5);
    ctx.stroke();

    const swapPair = opts.showArc ? replay.lastSwap : null;
    const hoveredIdx = typeof opts.hoverIndex === "number" ? opts.hoverIndex : -1;
    const maxVal = typeof opts.maxVal === "number" ? opts.maxVal : n;
    const colorMap = opts.labelColorMap || null;

    // Optional sorted-left-prefix highlight (Screen 3)
    if (opts.highlightSortedPrefix) {
      const suffixMin = new Int32Array(n);
      suffixMin[n - 1] = replay.values[n - 1];
      for (let i = n - 2; i >= 0; i--) {
        suffixMin[i] = Math.min(replay.values[i], suffixMin[i + 1]);
      }
      let prefixLen = 0;
      let prev = -1;
      for (let i = 0; i < n; i++) {
        const v = replay.values[i];
        if (v < prev) break;
        if (i < n - 1 && v > suffixMin[i + 1]) break;
        prev = v;
        prefixLen = i + 1;
      }
      if (prefixLen > 0) {
        const pw = prefixLen * stepX;
        ctx.fillStyle = "rgba(230, 118, 37, 0.11)";
        ctx.fillRect(padX, topArcSpace, pw, plotH);
        ctx.strokeStyle = "rgba(242, 154, 75, 0.55)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(padX + pw, topArcSpace);
        ctx.lineTo(padX + pw, baseY);
        ctx.stroke();
      }
    }

    // Optional equal-value plateau dividers (Screen 5, 10x10)
    if (opts.plateauDividers) {
      ctx.strokeStyle = "rgba(236, 234, 228, 0.08)";
      ctx.lineWidth = 1;
      for (let g = 10; g < n; g += 10) {
        const gx = padX + g * stepX;
        ctx.beginPath();
        ctx.moveTo(gx, topArcSpace);
        ctx.lineTo(gx, baseY);
        ctx.stroke();
      }
    }

    // Draw bars
    for (let i = 0; i < n; i++) {
      const val = replay.values[i];
      const frac = (val + 1) / maxVal;
      const barH = Math.max(4, frac * plotH);
      const x = padX + i * stepX + barGap / 2;
      const y = baseY - barH;
      const color = colorMap
        ? colorMap[replay.labels[i]] || "#888"
        : ruleColor(replay.labelRule(replay.labels[i]));

      const isSwapped = swapPair && (i === swapPair[0] || i === swapPair[1]);
      const isHovered = i === hoveredIdx;

      ctx.fillStyle = color;
      ctx.globalAlpha = isHovered ? 1.0 : isSwapped ? 1.0 : 0.86;
      roundedTopRect(ctx, x, y, barW, barH, Math.min(2.5, barW * 0.4));

      if (isHovered || isSwapped) {
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = "#eceae4";
        ctx.lineWidth = isHovered ? 1.5 : 1.1;
        ctx.strokeRect(x - 0.3, y - 0.3, barW + 0.6, barH + 0.6);
      }
    }
    ctx.globalAlpha = 1.0;

    // Subtle swap arc connecting the last swapped pair
    if (swapPair && swapPair[0] !== swapPair[1]) {
      const i0 = Math.min(swapPair[0], swapPair[1]);
      const i1 = Math.max(swapPair[0], swapPair[1]);
      const x0 = padX + (i0 + 0.5) * stepX;
      const x1 = padX + (i1 + 0.5) * stepX;
      const midX = (x0 + x1) / 2;
      const span = x1 - x0;
      const arcTop = Math.max(4, topArcSpace - Math.min(22, 6 + span * 0.14));

      ctx.strokeStyle = "rgba(236, 234, 228, 0.42)";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(x0, topArcSpace - 1);
      ctx.quadraticCurveTo(midX, arcTop - 6, x1, topArcSpace - 1);
      ctx.stroke();

      ctx.fillStyle = "#eceae4";
      for (const xp of [x0, x1]) {
        ctx.beginPath();
        ctx.arc(xp, topArcSpace - 1, 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Same-color cluster ribbon below baseline (contiguous runs of length >= 3)
    const ribbonY = baseY + 7;
    const ribbonH = 5;
    let runStart = 0;
    while (runStart < n) {
      let runEnd = runStart + 1;
      while (runEnd < n && replay.labels[runEnd] === replay.labels[runStart]) {
        runEnd++;
      }
      const len = runEnd - runStart;
      if (len >= 3) {
        const rx = padX + runStart * stepX + 0.5;
        const rw = Math.max(3, len * stepX - 1);
        const color = colorMap
          ? colorMap[replay.labels[runStart]] || "#888"
          : ruleColor(replay.labelRule(replay.labels[runStart]));
        ctx.fillStyle = color;
        ctx.globalAlpha = Math.min(0.95, 0.38 + (len - 3) * 0.09);
        fillCapsule(ctx, rx, ribbonY, rw, ribbonH, ribbonH / 2);
      }
      runStart = runEnd;
    }
    ctx.globalAlpha = 1.0;
  }

  // ---------- Bespoke curve canvas (Screen 1) ----------

  function drawCurve(canvas, replay) {
    const { ctx, w, h } = prepareCanvas(canvas);
    ctx.clearRect(0, 0, w, h);

    const data = replay.data;
    const n = data.n;
    const total = data.swaps_total;
    const mp = data.matching_pairs;
    const rand = data.random_level;
    const avg101 = data.series.mean_curve_101;

    const padL = 42;
    const padR = w < 520 ? 14 : 104;
    const padT = 18;
    const padB = 28;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);

    // Dynamic y-bounds with clean padding
    const isTriple = Object.keys(data.algotypes).length >= 3;
    const yMin = isTriple ? 0.20 : 0.38;
    const yMax = isTriple ? 0.65 : 0.80;

    const xOf = (step) => padL + (step / total) * plotW;
    const yOf = (val) => padT + (1 - (val - yMin) / (yMax - yMin)) * plotH;

    // Save layout for click/drag hit-testing
    canvas._plotLayout = { padL, plotW, total };

    // Faint horizontal guide grid (3 ticks)
    const ticks = isTriple ? [0.25, 0.40, 0.55] : [0.45, 0.60, 0.75];
    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-mono");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tv of ticks) {
      const yy = yOf(tv);
      ctx.strokeStyle = "#262b34";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + plotW, yy);
      ctx.stroke();

      ctx.fillStyle = "#7d7b74";
      ctx.fillText(Math.round(tv * 100) + "%", padL - 8, yy);
    }

    // Soft excess fill above random level for the current run
    const randY = yOf(rand);
    const sampleCount = Math.min(total + 1, Math.max(220, Math.round(plotW * 1.5)));
    const runPts = [];
    for (let k = 0; k < sampleCount; k++) {
      const s = Math.round((k / (sampleCount - 1)) * total);
      runPts.push([xOf(s), yOf(mp[s] / (n - 1)), mp[s] / (n - 1)]);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, Math.max(0, randY - padT));
    ctx.clip();

    ctx.beginPath();
    ctx.moveTo(runPts[0][0], randY);
    for (const [px, py] of runPts) {
      ctx.lineTo(px, py);
    }
    ctx.lineTo(runPts[runPts.length - 1][0], randY);
    ctx.closePath();
    ctx.fillStyle = "rgba(230, 118, 37, 0.16)";
    ctx.fill();
    ctx.restore();

    // Dashed random chance line
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#6c707a";
    ctx.lineWidth = 1.15;
    ctx.beginPath();
    ctx.moveTo(padL, randY);
    ctx.lineTo(padL + plotW, randY);
    ctx.stroke();
    ctx.restore();

    // 100-run series mean curve (faint thin reference)
    ctx.strokeStyle = "rgba(92, 179, 232, 0.62)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let i = 0; i < avg101.length; i++) {
      const px = padL + (i / 100) * plotW;
      const py = yOf(avg101[i]);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Current run exact curve
    ctx.strokeStyle = "#eceae4";
    ctx.lineWidth = 1.85;
    ctx.lineJoin = "round";
    ctx.beginPath();
    for (let k = 0; k < runPts.length; k++) {
      const [px, py] = runPts[k];
      if (k === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();

    // Subtle peak pin on current run
    const pkStep = data.run_peak.step;
    const pkX = xOf(pkStep);
    const pkY = yOf(data.run_peak.value);
    ctx.fillStyle = "rgba(242, 154, 75, 0.28)";
    ctx.beginPath();
    ctx.arc(pkX, pkY, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#f29a4b";
    ctx.beginPath();
    ctx.arc(pkX, pkY, 2.8, 0, Math.PI * 2);
    ctx.fill();

    // Direct inline line labels (no legend box!)
    ctx.font = "600 11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    if (w >= 520) {
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const lx = padL + plotW + 8;
      ctx.fillStyle = "#8c8a83";
      ctx.fillText(t("curveLabelChance"), lx, randY);

      const avgEndY = yOf(avg101[avg101.length - 1]);
      const avgLabelY = Math.abs(avgEndY - randY) < 13 ? randY - 14 : avgEndY;
      ctx.fillStyle = "rgba(92, 179, 232, 0.92)";
      ctx.fillText(t("curveLabelAvg"), lx, avgLabelY);

      const runEndY = runPts[runPts.length - 1][1];
      let runLabelY = runEndY;
      if (Math.abs(runLabelY - randY) < 13) runLabelY = randY + 14;
      if (Math.abs(runLabelY - avgLabelY) < 13) runLabelY = avgLabelY + 14;
      ctx.fillStyle = "#eceae4";
      ctx.fillText(t("curveLabelRun"), lx, runLabelY);
    } else {
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillStyle = "#8c8a83";
      ctx.fillText(t("curveLabelChance") + " · " + fmtPct(rand), padL + plotW - 2, randY - 4);
    }

    // Peak label near peak dot
    ctx.font = "600 10.5px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    ctx.fillStyle = "#f29a4b";
    ctx.textAlign = pkX > padL + plotW * 0.72 ? "right" : "left";
    ctx.textBaseline = "bottom";
    const pkLabelX = pkX > padL + plotW * 0.72 ? pkX - 8 : pkX + 8;
    ctx.fillText(t("curveLabelPeak") + " · " + fmtPct(data.run_peak.value), pkLabelX, Math.max(padT + 10, pkY - 2));

    // Live vertical hairline + moving dot for current step
    const curX = xOf(replay.step);
    const curVal = replay.neighborsShare();
    const curY = yOf(curVal);

    ctx.strokeStyle = "rgba(236, 234, 228, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + plotH);
    ctx.stroke();

    ctx.fillStyle = "#1b1e24";
    ctx.beginPath();
    ctx.arc(curX, curY, 6.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = "#eceae4";
    ctx.lineWidth = 2.4;
    ctx.stroke();

    ctx.fillStyle = curVal > rand + 0.05 ? "#f29a4b" : "#eceae4";
    ctx.beginPath();
    ctx.arc(curX, curY, 2.7, 0, Math.PI * 2);
    ctx.fill();

    // X-axis clean labels
    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    ctx.fillStyle = "#7d7b74";
    ctx.textBaseline = "top";
    const axisY = padT + plotH + 9;
    ctx.textAlign = "left";
    ctx.fillText(t("curveAxisStart"), padL, axisY);
    ctx.textAlign = "center";
    ctx.fillText(t("curveAxisMid"), padL + plotW / 2, axisY);
    ctx.textAlign = "right";
    ctx.fillText(t("curveAxisEnd"), padL + plotW, axisY);
  }

  // ---------- HERO CONTROLLER ----------

  const heroMix = DATA.screen1.mixes[DATA.hero.mix_id];
  const heroReplay = new RunReplay(heroMix);
  const heroCanvas = document.getElementById("hero-canvas");
  const heroColorKey = document.getElementById("hero-color-key");
  const heroNeighborsVal = document.getElementById("hero-neighbors-val");
  const heroNeighborsChance = document.getElementById("hero-neighbors-chance");
  const heroPill = document.getElementById("hero-pill");
  const heroCallout = document.getElementById("hero-callout");
  const heroProgressFill = document.getElementById("hero-progress-fill");
  const heroToggleBtn = document.getElementById("hero-toggle");
  const heroToggleIcon = document.getElementById("hero-toggle-icon");

  const prefersReducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let heroPlaying = !prefersReducedMotion;
  let heroStepFloat = prefersReducedMotion ? heroMix.run_peak.step : 0;
  let heroPauseUntil = 0;
  let heroPausedAtPeak = false;
  let heroLastTs = 0;

  if (prefersReducedMotion) {
    heroReplay.seek(heroMix.run_peak.step);
  }

  function renderHeroColorKey() {
    heroColorKey.innerHTML = "";
    const rules = Object.values(heroMix.algotypes);
    for (const r of rules) {
      const item = document.createElement("span");
      item.className = "color-key-item";
      item.innerHTML =
        '<span class="swatch" style="background:' + ruleColor(r) + '"></span>' +
        "<span>" + I18N[currentLang].rules[r].name + "</span>";
      heroColorKey.appendChild(item);
    }
  }

  function renderHeroUI() {
    drawBars(heroCanvas, heroReplay, { showArc: true });
    const share = heroReplay.neighborsShare();
    heroNeighborsVal.textContent = fmtPct(share);
    heroNeighborsChance.textContent = "(" + fmtPct(heroMix.random_level) + " " + t("heroChanceShort") + ")";
    heroPill.classList.toggle("is-elevated", share >= heroMix.random_level + 0.08);
    heroProgressFill.style.width = ((heroReplay.step / heroReplay.swapsTotal) * 100).toFixed(1) + "%";

    const nearPeak = Math.abs(heroReplay.step - heroMix.run_peak.step) <= 45;
    const atEnd = heroReplay.step >= heroReplay.swapsTotal - 5;
    if (nearPeak) {
      heroCallout.textContent = t("heroPeakCallout");
      heroCallout.classList.add("is-visible");
    } else if (atEnd) {
      heroCallout.textContent = t("heroSortedCallout");
      heroCallout.classList.add("is-visible");
    } else {
      heroCallout.classList.remove("is-visible");
    }

    heroToggleIcon.innerHTML = heroPlaying ? ICON_PAUSE_14 : ICON_PLAY_14;
    heroToggleBtn.setAttribute("aria-label", heroPlaying ? t("heroPause") : t("heroPlay"));
  }

  heroToggleBtn.addEventListener("click", () => {
    heroPlaying = !heroPlaying;
    heroPauseUntil = 0;
    heroLastTs = 0;
    renderHeroUI();
  });

  function tickHero(ts) {
    if (!heroPlaying) return;
    if (!heroLastTs) {
      heroLastTs = ts;
      return;
    }
    const dt = Math.min(0.05, (ts - heroLastTs) / 1000);
    heroLastTs = ts;

    if (ts < heroPauseUntil) return;

    const pk = heroMix.run_peak.step;
    // Calm 0.5x pacing matching Screen 1's 0.5x default
    const rate = heroStepFloat < pk * 1.4 ? 35 : 75;
    const prev = heroStepFloat;
    heroStepFloat += rate * dt;

    if (!heroPausedAtPeak && prev < pk && heroStepFloat >= pk) {
      heroStepFloat = pk;
      heroPausedAtPeak = true;
      heroPauseUntil = ts + 1900;
    } else if (heroStepFloat >= heroReplay.swapsTotal) {
      if (heroReplay.step < heroReplay.swapsTotal) {
        heroStepFloat = heroReplay.swapsTotal;
        heroPauseUntil = ts + 1500;
      } else {
        heroStepFloat = 0;
        heroPausedAtPeak = false;
        heroReplay.reset();
        heroPauseUntil = ts + 500;
      }
    }

    heroReplay.seek(Math.floor(heroStepFloat));
    renderHeroUI();
  }

  // ---------- SCREEN 1 CONTROLLER ----------

  const s1MixBar = document.getElementById("s1-mix-bar");
  const s1BarsCanvas = document.getElementById("s1-bars");
  const s1CurveCanvas = document.getElementById("s1-curve");
  const s1ValNeighbors = document.getElementById("s1-val-neighbors");
  const s1SubNeighbors = document.getElementById("s1-sub-neighbors");
  const s1TipNeighbors = document.getElementById("s1-tip-neighbors");
  const s1ValPeak = document.getElementById("s1-val-peak");
  const s1SubPeak = document.getElementById("s1-sub-peak");
  const s1TipPeak = document.getElementById("s1-tip-peak");
  const s1ValSwaps = document.getElementById("s1-val-swaps");
  const s1SubSwaps = document.getElementById("s1-sub-swaps");
  const s1TipSwaps = document.getElementById("s1-tip-swaps");
  const s1BarHover = document.getElementById("s1-bar-hover");
  const s1PlayBtn = document.getElementById("s1-play");
  const s1PlayIcon = document.getElementById("s1-play-icon");
  const s1PlayText = document.getElementById("s1-play-text");
  const s1ResetBtn = document.getElementById("s1-reset");
  const s1StepBackBtn = document.getElementById("s1-step-back");
  const s1StepFwdBtn = document.getElementById("s1-step-fwd");
  const s1JumpPeakBtn = document.getElementById("s1-jump-peak");
  const s1Slider = document.getElementById("s1-slider");
  const s1Speeds = document.getElementById("s1-speeds");
  const s1RulesStrip = document.getElementById("s1-rules-strip");

  let s1MixId = DATA.screen1.default_mix;
  let s1Replay = new RunReplay(DATA.screen1.mixes[s1MixId]);
  let s1Playing = false;
  let s1Speed = 0.5;
  let s1StepFloat = 0;
  let s1LastTs = 0;
  let s1HoverIdx = -1;

  function buildMixBar() {
    s1MixBar.innerHTML = "";
    for (const id of DATA.screen1.order) {
      const m = DATA.screen1.mixes[id];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mix-pill" + (id === s1MixId ? " is-active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", id === s1MixId ? "true" : "false");
      btn.dataset.mix = id;

      const dots = Object.values(m.algotypes)
        .map((r) => '<span style="background:' + ruleColor(r) + '"></span>')
        .join("");

      btn.innerHTML =
        '<span class="mix-dots" aria-hidden="true">' + dots + "</span>" +
        '<span class="mix-label-full">' + I18N[currentLang].mixNames[id] + "</span>" +
        '<span class="mix-label-short">' + I18N[currentLang].mixShort[id] + "</span>";

      btn.addEventListener("click", () => selectMix(id));
      s1MixBar.appendChild(btn);
    }
  }

  function renderRulesStrip() {
    s1RulesStrip.innerHTML = "";
    const rules = Object.values(s1Replay.data.algotypes);
    for (const r of rules) {
      const info = I18N[currentLang].rules[r];
      const card = document.createElement("div");
      card.className = "rule-card";
      card.innerHTML =
        '<span class="swatch" style="background:' + ruleColor(r) + '"></span>' +
        '<div><p class="rule-name">' + info.name + '</p><p class="rule-desc">' + info.desc + "</p></div>";
      s1RulesStrip.appendChild(card);
    }
  }

  function selectMix(id) {
    if (!DATA.screen1.mixes[id]) return;
    s1MixId = id;
    s1Playing = false;
    s1LastTs = 0;
    s1HoverIdx = -1;
    s1Replay = new RunReplay(DATA.screen1.mixes[id]);
    // Open right at the start (0) or keep calm? Start at peak? Let's start at peak on first load only,
    // and at 0 when user switches mixes so they can press Play from start — actually starting Screen 1
    // at 0 is clearest with the "Jump to peak" button right next to Play!
    s1StepFloat = 0;
    s1Slider.max = String(s1Replay.swapsTotal);
    s1Slider.value = "0";
    buildMixBar();
    renderRulesStrip();
    renderScreen1();
  }

  function updateSliderFill() {
    const pct = s1Replay.swapsTotal > 0 ? (s1Replay.step / s1Replay.swapsTotal) * 100 : 0;
    s1Slider.style.background =
      "linear-gradient(to right, #eceae4 0%, #eceae4 " + pct.toFixed(2) + "%, #3c4250 " + pct.toFixed(2) + "%, #3c4250 100%)";
  }

  function renderScreen1() {
    const d = s1Replay.data;
    const share = s1Replay.neighborsShare();
    const chanceStr = fmtPct(d.random_level);
    const pctDone = Math.round((s1Replay.step / d.swaps_total) * 100);

    s1ValNeighbors.textContent = fmtPct(share);
    s1ValNeighbors.classList.toggle("is-elevated", share >= d.random_level + 0.07);
    s1SubNeighbors.textContent = t("metricNeighborsSub", { chance: chanceStr });
    s1TipNeighbors.textContent = t("metricNeighborsTip", { chance: chanceStr });

    s1ValPeak.textContent = fmtPct(d.run_peak.value);
    s1SubPeak.textContent = t("metricPeakSub", { pct: d.run_peak.percent, seriesPeak: fmtPct(d.series.peak) });
    s1TipPeak.textContent = t("metricPeakTip", {
      runPeak: fmtPct(d.run_peak.value),
      runStep: fmtInt(d.run_peak.step),
      total: fmtInt(d.swaps_total),
      seed: d.seed,
      seriesPeak: fmtPct(d.series.peak),
      seriesPct: d.series.peak_percent,
      recolorN: fmtInt(d.series.recolor_repeats),
    });

    s1ValSwaps.textContent = fmtInt(s1Replay.step) + " / " + fmtInt(d.swaps_total);
    s1SubSwaps.textContent = t("metricSwapsSub", { pct: pctDone });
    s1TipSwaps.textContent = t("metricSwapsTip", { seed: d.seed, n: d.n });

    s1Slider.max = String(d.swaps_total);
    s1Slider.value = String(s1Replay.step);
    s1Slider.setAttribute("aria-label", t("ctrlSliderAria"));
    updateSliderFill();

    s1PlayIcon.innerHTML = s1Playing ? ICON_PAUSE : ICON_PLAY;
    s1PlayText.textContent = s1Playing ? t("ctrlPause") : t("ctrlPlay");
    s1StepBackBtn.disabled = s1Replay.step <= 0;
    s1StepFwdBtn.disabled = s1Replay.step >= d.swaps_total;
    s1StepBackBtn.title = t("ctrlStepBack");
    s1StepFwdBtn.title = t("ctrlStepFwd");

    if (s1HoverIdx >= 0 && s1HoverIdx < s1Replay.n) {
      const ruleName = I18N[currentLang].rules[s1Replay.labelRule(s1Replay.labels[s1HoverIdx])].name;
      s1BarHover.textContent = t("barHover", {
        pos: s1HoverIdx + 1,
        val: s1Replay.values[s1HoverIdx] + 1,
        rule: ruleName,
      });
    } else {
      s1BarHover.textContent = "";
    }

    drawBars(s1BarsCanvas, s1Replay, { showArc: true, hoverIndex: s1HoverIdx });
    drawCurve(s1CurveCanvas, s1Replay);
  }

  function setS1Step(step, stopPlayback = true) {
    if (stopPlayback) {
      s1Playing = false;
      s1LastTs = 0;
    }
    s1Replay.seek(step);
    s1StepFloat = s1Replay.step;
    renderScreen1();
  }

  s1PlayBtn.addEventListener("click", () => {
    if (!s1Playing && s1Replay.step >= s1Replay.swapsTotal) {
      s1Replay.reset();
      s1StepFloat = 0;
    }
    s1Playing = !s1Playing;
    s1LastTs = 0;
    renderScreen1();
  });

  s1ResetBtn.addEventListener("click", () => setS1Step(0, true));
  s1StepBackBtn.addEventListener("click", () => setS1Step(s1Replay.step - 1, true));
  s1StepFwdBtn.addEventListener("click", () => setS1Step(s1Replay.step + 1, true));
  s1JumpPeakBtn.addEventListener("click", () => setS1Step(s1Replay.data.run_peak.step, true));

  s1Slider.addEventListener("input", () => setS1Step(Number(s1Slider.value), true));

  s1Speeds.addEventListener("click", (e) => {
    const btn = e.target.closest(".speed-btn");
    if (!btn) return;
    s1Speed = Number(btn.dataset.speed) || 1;
    for (const b of s1Speeds.querySelectorAll(".speed-btn")) {
      b.classList.toggle("is-active", b === btn);
    }
  });

  // Click / drag directly on the curve to scrub
  let curveDragging = false;
  function scrubCurveFromEvent(e) {
    const layout = s1CurveCanvas._plotLayout;
    if (!layout) return;
    const rect = s1CurveCanvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const frac = Math.max(0, Math.min(1, (x - layout.padL) / layout.plotW));
    setS1Step(Math.round(frac * layout.total), true);
  }

  s1CurveCanvas.addEventListener("pointerdown", (e) => {
    curveDragging = true;
    s1CurveCanvas.setPointerCapture(e.pointerId);
    scrubCurveFromEvent(e);
  });
  s1CurveCanvas.addEventListener("pointermove", (e) => {
    if (!curveDragging) return;
    scrubCurveFromEvent(e);
  });
  s1CurveCanvas.addEventListener("pointerup", () => {
    curveDragging = false;
  });
  s1CurveCanvas.addEventListener("pointercancel", () => {
    curveDragging = false;
  });

  // Hover individual bars on Screen 1
  s1BarsCanvas.addEventListener("pointermove", (e) => {
    const rect = s1BarsCanvas.getBoundingClientRect();
    const padX = 4;
    const frac = (e.clientX - rect.left - padX) / Math.max(1, rect.width - padX * 2);
    const idx = Math.floor(frac * s1Replay.n);
    const next = idx >= 0 && idx < s1Replay.n ? idx : -1;
    if (next !== s1HoverIdx) {
      s1HoverIdx = next;
      renderScreen1();
    }
  });
  s1BarsCanvas.addEventListener("pointerleave", () => {
    if (s1HoverIdx !== -1) {
      s1HoverIdx = -1;
      renderScreen1();
    }
  });

  function tickScreen1(ts) {
    if (!s1Playing) return;
    if (!s1LastTs) {
      s1LastTs = ts;
      return;
    }
    const dt = Math.min(0.05, (ts - s1LastTs) / 1000);
    s1LastTs = ts;

    // Base speed = ~75 swaps/sec at 1x
    s1StepFloat += 75 * s1Speed * dt;
    if (s1StepFloat >= s1Replay.swapsTotal) {
      s1StepFloat = s1Replay.swapsTotal;
      s1Playing = false;
    }
    s1Replay.seek(Math.floor(s1StepFloat));
    renderScreen1();
  }

  // ---------- Tooltips (accessible on click/tap for touch screens) ----------

  document.addEventListener("click", (e) => {
    const btn = e.target.closest(".tip-btn");
    const openWraps = document.querySelectorAll(".tip-wrap.is-open");
    for (const wrap of openWraps) {
      if (!btn || !wrap.contains(btn)) {
        wrap.classList.remove("is-open");
        const b = wrap.querySelector(".tip-btn");
        if (b) b.setAttribute("aria-expanded", "false");
      }
    }
    if (btn) {
      const wrap = btn.closest(".tip-wrap");
      const nowOpen = !wrap.classList.contains("is-open");
      wrap.classList.toggle("is-open", nowOpen);
      btn.setAttribute("aria-expanded", nowOpen ? "true" : "false");
    }
  });

  // ---------- SCREEN 2: EXPERIMENT VS CONTROL ----------

  function setSliderTrack(slider, frac) {
    const pct = Math.max(0, Math.min(100, frac * 100));
    slider.style.background =
      "linear-gradient(to right, #eceae4 0%, #eceae4 " + pct.toFixed(2) + "%, #3c4250 " + pct.toFixed(2) + "%, #3c4250 100%)";
  }

  const s2PairBar = document.getElementById("s2-pair-bar");
  const s2BarsMix = document.getElementById("s2-bars-mix");
  const s2BarsCtrl = document.getElementById("s2-bars-ctrl");
  const s2KeyMix = document.getElementById("s2-key-mix");
  const s2KeyCtrl = document.getElementById("s2-key-ctrl");
  const s2Curve = document.getElementById("s2-curve");
  const s2ValMix = document.getElementById("s2-val-mix");
  const s2SubMix = document.getElementById("s2-sub-mix");
  const s2TipMix = document.getElementById("s2-tip-mix");
  const s2ValCtrl = document.getElementById("s2-val-ctrl");
  const s2SubCtrl = document.getElementById("s2-sub-ctrl");
  const s2TipCtrl = document.getElementById("s2-tip-ctrl");
  const s2ValProg = document.getElementById("s2-val-progress");
  const s2SubProg = document.getElementById("s2-sub-progress");
  const s2TipProg = document.getElementById("s2-tip-progress");
  const s2PlayBtn = document.getElementById("s2-play");
  const s2PlayIcon = document.getElementById("s2-play-icon");
  const s2PlayText = document.getElementById("s2-play-text");
  const s2ResetBtn = document.getElementById("s2-reset");
  const s2PeakBtn = document.getElementById("s2-jump-peak");
  const s2Slider = document.getElementById("s2-slider");

  let s2PairId = DATA.screen2.default_pair;
  let s2PairObj = DATA.screen2.pairs.find((p) => p.id === s2PairId);
  let s2MixReplay = new RunReplay(DATA.screen1.mixes[s2PairObj.mix_id]);
  let s2CtrlReplay = new RunReplay(DATA.screen2.controls[s2PairObj.control_id]);
  let s2Frac = s2MixReplay.data.run_peak.step / s2MixReplay.swapsTotal;
  let s2Playing = false;
  let s2LastTs = 0;

  function s2PaintMap() {
    // Use the exact same two paint colors as the mix so both lines start visually identical
    const a = s2MixReplay.data.algotypes;
    return { 0: ruleColor(a["0"]), 1: ruleColor(a["1"]) };
  }

  function buildS2PairBar() {
    s2PairBar.innerHTML = "";
    for (const pair of DATA.screen2.pairs) {
      const m = DATA.screen1.mixes[pair.mix_id];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mix-pill" + (pair.id === s2PairId ? " is-active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", pair.id === s2PairId ? "true" : "false");
      const dots = Object.values(m.algotypes)
        .map((r) => '<span style="background:' + ruleColor(r) + '"></span>')
        .join("");
      btn.innerHTML =
        '<span class="mix-dots" aria-hidden="true">' + dots + "</span>" +
        '<span class="mix-label-full">' + I18N[currentLang].s2PairLabels[pair.id] + "</span>" +
        '<span class="mix-label-short">' + I18N[currentLang].s2PairShort[pair.id] + "</span>";
      btn.addEventListener("click", () => selectS2Pair(pair.id));
      s2PairBar.appendChild(btn);
    }
  }

  function selectS2Pair(id) {
    const found = DATA.screen2.pairs.find((p) => p.id === id);
    if (!found) return;
    s2PairId = id;
    s2PairObj = found;
    s2Playing = false;
    s2LastTs = 0;
    s2MixReplay = new RunReplay(DATA.screen1.mixes[found.mix_id]);
    s2CtrlReplay = new RunReplay(DATA.screen2.controls[found.control_id]);
    s2Frac = s2MixReplay.data.run_peak.step / s2MixReplay.swapsTotal;
    buildS2PairBar();
    renderScreen2();
  }

  function drawS2Curve() {
    const { ctx, w, h } = prepareCanvas(s2Curve);
    ctx.clearRect(0, 0, w, h);

    const dm = s2MixReplay.data;
    const dc = s2CtrlReplay.data;
    const rand = dm.random_level;
    const padL = 42;
    const padR = w < 520 ? 14 : 84;
    const padT = 18;
    const padB = 28;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);
    const yMin = 0.38;
    const yMax = 0.78;
    const xOf = (f) => padL + f * plotW;
    const yOf = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;
    s2Curve._plotLayout = { padL, plotW };

    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-mono");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tv of [0.45, 0.60, 0.75]) {
      const yy = yOf(tv);
      ctx.strokeStyle = "#262b34";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + plotW, yy);
      ctx.stroke();
      ctx.fillStyle = "#7d7b74";
      ctx.fillText(Math.round(tv * 100) + "%", padL - 8, yy);
    }

    const randY = yOf(rand);
    const samples = Math.min(260, Math.max(180, Math.round(plotW)));
    const mixPts = [];
    const ctrlPts = [];
    for (let k = 0; k < samples; k++) {
      const f = k / (samples - 1);
      const sm = Math.round(f * dm.swaps_total);
      const sc = Math.round(f * dc.swaps_total);
      mixPts.push([xOf(f), yOf(dm.matching_pairs[sm] / (dm.n - 1))]);
      ctrlPts.push([xOf(f), yOf(dc.matching_pairs[sc] / (dc.n - 1))]);
    }

    // Soft excess fill for mix above random level
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, Math.max(0, randY - padT));
    ctx.clip();
    ctx.beginPath();
    ctx.moveTo(mixPts[0][0], randY);
    for (const [px, py] of mixPts) ctx.lineTo(px, py);
    ctx.lineTo(mixPts[mixPts.length - 1][0], randY);
    ctx.closePath();
    ctx.fillStyle = "rgba(230, 118, 37, 0.16)";
    ctx.fill();
    ctx.restore();

    // Random line
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#6c707a";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(padL, randY);
    ctx.lineTo(padL + plotW, randY);
    ctx.stroke();
    ctx.restore();

    // Control curve (muted blue-gray)
    ctx.strokeStyle = "rgba(150, 165, 185, 0.72)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    for (let k = 0; k < ctrlPts.length; k++) {
      if (k === 0) ctx.moveTo(ctrlPts[k][0], ctrlPts[k][1]);
      else ctx.lineTo(ctrlPts[k][0], ctrlPts[k][1]);
    }
    ctx.stroke();

    // Mix curve (crisp warm off-white)
    ctx.strokeStyle = "#eceae4";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    for (let k = 0; k < mixPts.length; k++) {
      if (k === 0) ctx.moveTo(mixPts[k][0], mixPts[k][1]);
      else ctx.lineTo(mixPts[k][0], mixPts[k][1]);
    }
    ctx.stroke();

    // Inline labels
    ctx.font = "600 11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    if (w >= 520) {
      const lx = padL + plotW + 8;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#eceae4";
      ctx.fillText(t("s2CurveMixLabel"), lx, randY - 14);
      ctx.fillStyle = "#8c8a83";
      ctx.fillText(t("curveLabelChance"), lx, randY);
      ctx.fillStyle = "rgba(150, 165, 185, 0.92)";
      ctx.fillText(t("s2CurveCtrlLabel"), lx, randY + 14);
    }

    // Synced hairline & two dots
    const curX = xOf(s2Frac);
    const mixY = yOf(s2MixReplay.neighborsShare());
    const ctrlY = yOf(s2CtrlReplay.neighborsShare());
    ctx.strokeStyle = "rgba(236, 234, 228, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(curX, padT);
    ctx.lineTo(curX, padT + plotH);
    ctx.stroke();

    for (const [cy, stroke, fill] of [
      [ctrlY, "#96a5b9", "#1b1e24"],
      [mixY, "#eceae4", "#f29a4b"],
    ]) {
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(curX, cy, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // X-axis
    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    ctx.fillStyle = "#7d7b74";
    ctx.textBaseline = "top";
    const axisY = padT + plotH + 9;
    ctx.textAlign = "left";
    ctx.fillText(t("curveAxisStart"), padL, axisY);
    ctx.textAlign = "center";
    ctx.fillText(t("curveAxisMid"), padL + plotW / 2, axisY);
    ctx.textAlign = "right";
    ctx.fillText(t("curveAxisEnd"), padL + plotW, axisY);
  }

  function renderScreen2() {
    const dm = s2MixReplay.data;
    const dc = s2CtrlReplay.data;
    s2MixReplay.seek(Math.round(s2Frac * dm.swaps_total));
    s2CtrlReplay.seek(Math.round(s2Frac * dc.swaps_total));

    const mShare = s2MixReplay.neighborsShare();
    const cShare = s2CtrlReplay.neighborsShare();
    const cmap = s2PaintMap();

    s2KeyMix.innerHTML = Object.entries(dm.algotypes)
      .map(
        ([lbl, r]) =>
          '<span class="color-key-item"><span class="swatch" style="background:' +
          cmap[Number(lbl)] +
          '"></span><span>' +
          I18N[currentLang].rules[r].name +
          "</span></span>"
      )
      .join("");

    const ctrlRuleName = I18N[currentLang].rules[dc.algotypes["0"]].name;
    s2KeyCtrl.innerHTML =
      '<span class="color-key-item"><span class="swatch" style="background:' + cmap[0] + '"></span>' +
      '<span class="swatch" style="background:' + cmap[1] + '"></span>' +
      "<span>" + ctrlRuleName + "</span></span>";

    s2ValMix.textContent = fmtPct(mShare);
    s2ValMix.classList.toggle("is-elevated", mShare >= dm.random_level + 0.07);
    s2SubMix.textContent = t("s2MetricMixSub", { peak: fmtPct(dm.series.peak) });
    s2TipMix.textContent = t("s2MetricMixTip", {
      seed: dm.seed,
      diff: fmtPct(s2PairObj.bootstrap_diff_peak),
      lo: fmtPct(s2PairObj.bootstrap_ci_low),
      hi: fmtPct(s2PairObj.bootstrap_ci_high),
    });

    s2ValCtrl.textContent = fmtPct(cShare);
    s2SubCtrl.textContent = t("s2MetricCtrlSub", { peak: fmtPct(dc.series.peak) });
    s2TipCtrl.textContent = t("s2MetricCtrlTip", {
      seed: dc.seed,
      peak: fmtPct(dc.series.peak),
      chance: fmtPct(dc.random_level),
    });

    s2ValProg.textContent = Math.round(s2Frac * 100) + "%";
    s2SubProg.textContent = t("s2MetricProgressSub", {
      mixSwap: fmtInt(s2MixReplay.step),
      ctrlSwap: fmtInt(s2CtrlReplay.step),
    });
    s2TipProg.textContent = t("s2MetricProgressTip");

    s2Slider.value = String(Math.round(s2Frac * 1000));
    setSliderTrack(s2Slider, s2Frac);
    s2PlayIcon.innerHTML = s2Playing ? ICON_PAUSE : ICON_PLAY;
    s2PlayText.textContent = s2Playing ? t("ctrlPause") : t("ctrlPlay");

    drawBars(s2BarsMix, s2MixReplay, { showArc: true, labelColorMap: cmap });
    drawBars(s2BarsCtrl, s2CtrlReplay, { showArc: true, labelColorMap: cmap });
    drawS2Curve();
  }

  s2PlayBtn.addEventListener("click", () => {
    if (!s2Playing && s2Frac >= 0.999) s2Frac = 0;
    s2Playing = !s2Playing;
    s2LastTs = 0;
    renderScreen2();
  });
  s2ResetBtn.addEventListener("click", () => {
    s2Playing = false;
    s2Frac = 0;
    renderScreen2();
  });
  s2PeakBtn.addEventListener("click", () => {
    s2Playing = false;
    s2Frac = s2MixReplay.data.run_peak.step / s2MixReplay.swapsTotal;
    renderScreen2();
  });
  s2Slider.addEventListener("input", () => {
    s2Playing = false;
    s2Frac = Number(s2Slider.value) / 1000;
    renderScreen2();
  });

  let s2Dragging = false;
  function scrubS2Curve(e) {
    const layout = s2Curve._plotLayout;
    if (!layout) return;
    const rect = s2Curve.getBoundingClientRect();
    s2Playing = false;
    s2Frac = Math.max(0, Math.min(1, (e.clientX - rect.left - layout.padL) / layout.plotW));
    renderScreen2();
  }
  s2Curve.addEventListener("pointerdown", (e) => {
    s2Dragging = true;
    s2Curve.setPointerCapture(e.pointerId);
    scrubS2Curve(e);
  });
  s2Curve.addEventListener("pointermove", (e) => { if (s2Dragging) scrubS2Curve(e); });
  s2Curve.addEventListener("pointerup", () => { s2Dragging = false; });
  s2Curve.addEventListener("pointercancel", () => { s2Dragging = false; });

  function tickScreen2(ts) {
    if (!s2Playing) return;
    if (!s2LastTs) { s2LastTs = ts; return; }
    const dt = Math.min(0.05, (ts - s2LastTs) / 1000);
    s2LastTs = ts;
    s2Frac = Math.min(1, s2Frac + 0.045 * dt);
    if (s2Frac >= 1) s2Playing = false;
    renderScreen2();
  }

  // ---------- SCREEN 3: WHY IT HAPPENS (SORTED LEFT EDGE + SLOW BUBBLE) ----------

  const s3Data = DATA.screen3;
  const s3LeftReplay = new RunReplay(DATA.screen1.mixes[s3Data.mix_id]);
  const s3RightReplay = new RunReplay(s3Data.bb5_run);
  s3LeftReplay.seek(s3LeftReplay.data.run_peak.step);
  s3RightReplay.seek(s3RightReplay.data.run_peak.step);

  const s3LeftBars = document.getElementById("s3-bars-left");
  const s3RightBars = document.getElementById("s3-bars-right");
  const s3KeyLeft = document.getElementById("s3-key-left");
  const s3KeyRight = document.getElementById("s3-key-right");
  const s3LeftPlay = document.getElementById("s3-left-play");
  const s3LeftPeak = document.getElementById("s3-left-peak");
  const s3LeftSlider = document.getElementById("s3-left-slider");
  const s3RightPlay = document.getElementById("s3-right-play");
  const s3RightPeak = document.getElementById("s3-right-peak");
  const s3RightSlider = document.getElementById("s3-right-slider");
  const s3LeftBadge = document.getElementById("s3-left-badge");
  const s3TipLeft = document.getElementById("s3-tip-left");
  const s3RightBadge = document.getElementById("s3-right-badge");
  const s3TipRight = document.getElementById("s3-tip-right");

  const BB5_COLORS = { 0: PALETTE.bubble, 1: "#9B8AC4" };
  let s3LeftPlaying = false;
  let s3LeftFloat = s3LeftReplay.step;
  let s3LeftTs = 0;
  let s3RightPlaying = false;
  let s3RightFloat = s3RightReplay.step;
  let s3RightTs = 0;

  function renderScreen3() {
    s3KeyLeft.innerHTML = Object.values(s3LeftReplay.data.algotypes)
      .map(
        (r) =>
          '<span class="color-key-item"><span class="swatch" style="background:' +
          ruleColor(r) +
          '"></span><span>' +
          I18N[currentLang].rules[r].name +
          "</span></span>"
      )
      .join("");
    s3KeyRight.innerHTML =
      '<span class="color-key-item"><span class="swatch" style="background:' + BB5_COLORS[0] + '"></span><span>' + t("s3RightFast") + "</span></span>" +
      '<span class="color-key-item"><span class="swatch" style="background:' + BB5_COLORS[1] + '"></span><span>' + t("s3RightSlow") + "</span></span>";

    s3LeftPlay.textContent = s3LeftPlaying ? t("ctrlPause") : t("ctrlPlay");
    s3RightPlay.textContent = s3RightPlaying ? t("ctrlPause") : t("ctrlPlay");
    s3LeftSlider.max = String(s3LeftReplay.swapsTotal);
    s3LeftSlider.value = String(s3LeftReplay.step);
    setSliderTrack(s3LeftSlider, s3LeftReplay.step / s3LeftReplay.swapsTotal);
    s3RightSlider.max = String(s3RightReplay.swapsTotal);
    s3RightSlider.value = String(s3RightReplay.step);
    setSliderTrack(s3RightSlider, s3RightReplay.step / s3RightReplay.swapsTotal);

    s3LeftBadge.textContent = t("s3LeftBadge", { pct: fmtPct(s3Data.is_zones_explained, 0) });
    s3TipLeft.textContent = t("s3LeftTip", {
      pct: fmtPct(s3Data.is_zones_explained, 0),
      bsPct: fmtPct(s3Data.bs_zones_explained, 0),
    });

    s3RightBadge.textContent = t("s3RightBadge", { peak: fmtPct(s3Data.bb5_series_peak) });
    s3TipRight.textContent = t("s3RightTip", {
      peak: fmtPct(s3Data.bb5_series_peak),
      diff: fmtPct(s3Data.bb5_boot_diff),
      bsPeak: fmtPct(s3Data.bs_series_peak),
    });

    drawBars(s3LeftBars, s3LeftReplay, { showArc: false, highlightSortedPrefix: true });
    drawBars(s3RightBars, s3RightReplay, { showArc: false, labelColorMap: BB5_COLORS });
  }

  s3LeftPlay.addEventListener("click", () => {
    if (!s3LeftPlaying && s3LeftReplay.step >= s3LeftReplay.swapsTotal) {
      s3LeftReplay.reset();
      s3LeftFloat = 0;
    }
    s3LeftPlaying = !s3LeftPlaying;
    s3LeftTs = 0;
    renderScreen3();
  });
  s3LeftPeak.addEventListener("click", () => {
    s3LeftPlaying = false;
    s3LeftReplay.seek(s3LeftReplay.data.run_peak.step);
    s3LeftFloat = s3LeftReplay.step;
    renderScreen3();
  });
  s3LeftSlider.addEventListener("input", () => {
    s3LeftPlaying = false;
    s3LeftReplay.seek(Number(s3LeftSlider.value));
    s3LeftFloat = s3LeftReplay.step;
    renderScreen3();
  });

  s3RightPlay.addEventListener("click", () => {
    if (!s3RightPlaying && s3RightReplay.step >= s3RightReplay.swapsTotal) {
      s3RightReplay.reset();
      s3RightFloat = 0;
    }
    s3RightPlaying = !s3RightPlaying;
    s3RightTs = 0;
    renderScreen3();
  });
  s3RightPeak.addEventListener("click", () => {
    s3RightPlaying = false;
    s3RightReplay.seek(s3RightReplay.data.run_peak.step);
    s3RightFloat = s3RightReplay.step;
    renderScreen3();
  });
  s3RightSlider.addEventListener("input", () => {
    s3RightPlaying = false;
    s3RightReplay.seek(Number(s3RightSlider.value));
    s3RightFloat = s3RightReplay.step;
    renderScreen3();
  });

  function tickScreen3(ts) {
    if (s3LeftPlaying) {
      if (!s3LeftTs) s3LeftTs = ts;
      else {
        const dt = Math.min(0.05, (ts - s3LeftTs) / 1000);
        s3LeftTs = ts;
        s3LeftFloat = Math.min(s3LeftReplay.swapsTotal, s3LeftFloat + 50 * dt);
        if (s3LeftFloat >= s3LeftReplay.swapsTotal) s3LeftPlaying = false;
        s3LeftReplay.seek(Math.floor(s3LeftFloat));
        renderScreen3();
      }
    }
    if (s3RightPlaying) {
      if (!s3RightTs) s3RightTs = ts;
      else {
        const dt = Math.min(0.05, (ts - s3RightTs) / 1000);
        s3RightTs = ts;
        s3RightFloat = Math.min(s3RightReplay.swapsTotal, s3RightFloat + 80 * dt);
        if (s3RightFloat >= s3RightReplay.swapsTotal) s3RightPlaying = false;
        s3RightReplay.seek(Math.floor(s3RightFloat));
        renderScreen3();
      }
    }
  }

  // ---------- SCREEN 4: BURSTS & AUTHORS' THREADS ----------

  const s4Data = DATA.screen4;
  const s4BurstBar = document.getElementById("s4-burst-bar");
  const s4Bars = document.getElementById("s4-bars");
  const s4Curve = document.getElementById("s4-curve");
  const s4ValPeak = document.getElementById("s4-val-peak");
  const s4SubPeak = document.getElementById("s4-sub-peak");
  const s4TipPeak = document.getElementById("s4-tip-peak");
  const s4ValSwaps = document.getElementById("s4-val-swaps");
  const s4SubSwaps = document.getElementById("s4-sub-swaps");
  const s4TipSwaps = document.getElementById("s4-tip-swaps");
  const s4SubAuthors = document.getElementById("s4-sub-authors");
  const s4TipAuthors = document.getElementById("s4-tip-authors");
  const s4AuthorsNote = document.getElementById("s4-authors-note");
  const s4PlayBtn = document.getElementById("s4-play");
  const s4PlayIcon = document.getElementById("s4-play-icon");
  const s4PlayText = document.getElementById("s4-play-text");
  const s4ResetBtn = document.getElementById("s4-reset");
  const s4PeakBtn = document.getElementById("s4-jump-peak");
  const s4Slider = document.getElementById("s4-slider");

  let s4BurstKey = s4Data.default_burst;
  let s4Replay = new RunReplay(s4Data.bursts[s4BurstKey]);
  s4Replay.seek(s4Replay.data.run_peak.step);
  let s4Playing = false;
  let s4Float = s4Replay.step;
  let s4LastTs = 0;

  function buildS4BurstBar() {
    s4BurstBar.innerHTML = "";
    for (const k of s4Data.order) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mix-pill" + (k === s4BurstKey ? " is-active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", k === s4BurstKey ? "true" : "false");
      btn.innerHTML =
        '<span class="mix-label-full">' + I18N[currentLang].s4BurstLabels[k] + "</span>" +
        '<span class="mix-label-short">' + I18N[currentLang].s4BurstShort[k] + "</span>";
      btn.addEventListener("click", () => selectS4Burst(k));
      s4BurstBar.appendChild(btn);
    }
  }

  function selectS4Burst(k) {
    if (!s4Data.bursts[k]) return;
    s4BurstKey = k;
    s4Playing = false;
    s4LastTs = 0;
    s4Replay = new RunReplay(s4Data.bursts[k]);
    s4Replay.seek(s4Replay.data.run_peak.step);
    s4Float = s4Replay.step;
    buildS4BurstBar();
    renderScreen4();
  }

  function drawS4Curve() {
    const { ctx, w, h } = prepareCanvas(s4Curve);
    ctx.clearRect(0, 0, w, h);

    const padL = 42;
    const padR = w < 520 ? 14 : 68;
    const padT = 18;
    const padB = 28;
    const plotW = Math.max(40, w - padL - padR);
    const plotH = Math.max(40, h - padT - padB);
    const yMin = 0.44;
    const yMax = 0.76;
    const xOf = (f) => padL + f * plotW;
    const yOf = (v) => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-mono");
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const tv of [0.50, 0.60, 0.70]) {
      const yy = yOf(tv);
      ctx.strokeStyle = "#262b34";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padL, yy);
      ctx.lineTo(padL + plotW, yy);
      ctx.stroke();
      ctx.fillStyle = "#7d7b74";
      ctx.fillText(Math.round(tv * 100) + "%", padL - 8, yy);
    }

    const randY = yOf(s4Replay.data.random_level);
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#6c707a";
    ctx.lineWidth = 1.1;
    ctx.beginPath();
    ctx.moveTo(padL, randY);
    ctx.lineTo(padL + plotW, randY);
    ctx.stroke();
    ctx.restore();

    // Draw all 4 burst mean curves; highlight selected burst
    for (const k of s4Data.order) {
      const b = s4Data.bursts[k];
      const curve = b.series_mean_curve_101;
      const active = k === s4BurstKey;
      ctx.strokeStyle = active ? "#f29a4b" : "rgba(166, 163, 155, 0.28)";
      ctx.lineWidth = active ? 2.4 : 1.3;
      ctx.beginPath();
      for (let i = 0; i < curve.length; i++) {
        const px = xOf(i / 100);
        const py = yOf(curve[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Peak label for active curve
      if (active) {
        let bestI = 0;
        for (let i = 1; i < curve.length; i++) {
          if (curve[i] > curve[bestI]) bestI = i;
        }
        const px = xOf(bestI / 100);
        const py = yOf(curve[bestI]);
        ctx.fillStyle = "#f29a4b";
        ctx.beginPath();
        ctx.arc(px, py, 4, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = "600 11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
        ctx.textAlign = bestI > 68 ? "right" : "left";
        ctx.textBaseline = "bottom";
        ctx.fillText((k === "inf" ? "∞" : k) + " · " + fmtPct(curve[bestI]), bestI > 68 ? px - 7 : px + 7, py - 4);
      }
    }

    // Current position hairline on active burst curve
    const frac = s4Replay.step / s4Replay.swapsTotal;
    const cx = xOf(frac);
    ctx.strokeStyle = "rgba(236, 234, 228, 0.25)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();

    ctx.font = "11px " + getComputedStyle(document.documentElement).getPropertyValue("--font-sans");
    ctx.fillStyle = "#7d7b74";
    ctx.textBaseline = "top";
    const axisY = padT + plotH + 9;
    ctx.textAlign = "left";
    ctx.fillText(t("curveAxisStart"), padL, axisY);
    ctx.textAlign = "center";
    ctx.fillText(t("curveAxisMid"), padL + plotW / 2, axisY);
    ctx.textAlign = "right";
    ctx.fillText(t("curveAxisEnd"), padL + plotW, axisY);
  }

  function renderScreen4() {
    const b = s4Replay.data;
    const ac = s4Data.authors_code;
    const blDisp = s4BurstKey === "inf" ? "∞" : s4BurstKey;

    s4ValPeak.textContent = fmtPct(b.series_pairs_peak);
    s4SubPeak.textContent = t("s4MetricPeakSub", { burst: blDisp });
    s4TipPeak.textContent = t("s4MetricPeakTip", {
      burst: blDisp,
      pairsPeak: fmtPct(b.series_pairs_peak),
      authPeak: fmtPct(b.series_authors_peak),
    });

    s4ValSwaps.textContent = fmtInt(b.ss_swaps_mean);
    s4SubSwaps.textContent = t("s4MetricSwapsSub", { paperSwaps: fmtInt(s4Data.paper_ss_swaps) });
    s4TipSwaps.textContent = t("s4MetricSwapsTip", {
      burst: blDisp,
      swaps: fmtInt(b.ss_swaps_mean),
      paperSwaps: s4Data.paper_ss_swaps.toFixed(1),
    });

    s4SubAuthors.textContent = t("s4MetricAuthorsSub", {
      seqSwaps: fmtInt(ac.ss_swaps_sequential),
      parSwaps: fmtInt(ac.ss_swaps_parallel),
    });
    s4TipAuthors.textContent = t("s4MetricAuthorsTip", {
      bPar: ac.bs_bubble_swaps_parallel.toFixed(2),
      bSeq: ac.bs_bubble_swaps_sequential.toFixed(2),
      seqSwaps: fmtInt(ac.ss_swaps_sequential),
      parSwaps: fmtInt(ac.ss_swaps_parallel),
      paperSwaps: s4Data.paper_ss_swaps.toFixed(1),
      b2: fmtPct(ac.bs_b2_parallel),
    });
    s4AuthorsNote.textContent = t("s4AuthorsNote", {
      seqSwaps: fmtInt(ac.ss_swaps_sequential),
      parSwaps: fmtInt(ac.ss_swaps_parallel),
      paperSwaps: s4Data.paper_ss_swaps.toFixed(1),
    });

    s4Slider.max = String(s4Replay.swapsTotal);
    s4Slider.value = String(s4Replay.step);
    setSliderTrack(s4Slider, s4Replay.step / s4Replay.swapsTotal);
    s4PlayIcon.innerHTML = s4Playing ? ICON_PAUSE : ICON_PLAY;
    s4PlayText.textContent = s4Playing ? t("ctrlPause") : t("ctrlPlay");

    drawBars(s4Bars, s4Replay, { showArc: true });
    drawS4Curve();
  }

  s4PlayBtn.addEventListener("click", () => {
    if (!s4Playing && s4Replay.step >= s4Replay.swapsTotal) {
      s4Replay.reset();
      s4Float = 0;
    }
    s4Playing = !s4Playing;
    s4LastTs = 0;
    renderScreen4();
  });
  s4ResetBtn.addEventListener("click", () => {
    s4Playing = false;
    s4Replay.reset();
    s4Float = 0;
    renderScreen4();
  });
  s4PeakBtn.addEventListener("click", () => {
    s4Playing = false;
    s4Replay.seek(s4Replay.data.run_peak.step);
    s4Float = s4Replay.step;
    renderScreen4();
  });
  s4Slider.addEventListener("input", () => {
    s4Playing = false;
    s4Replay.seek(Number(s4Slider.value));
    s4Float = s4Replay.step;
    renderScreen4();
  });

  function tickScreen4(ts) {
    if (!s4Playing) return;
    if (!s4LastTs) { s4LastTs = ts; return; }
    const dt = Math.min(0.05, (ts - s4LastTs) / 1000);
    s4LastTs = ts;
    s4Float = Math.min(s4Replay.swapsTotal, s4Float + 55 * dt);
    if (s4Float >= s4Replay.swapsTotal) s4Playing = false;
    s4Replay.seek(Math.floor(s4Float));
    renderScreen4();
  }

  // ---------- SCREEN 5: DUPLICATE VALUES ----------

  const s5Data = DATA.screen5;
  const s5ModeBar = document.getElementById("s5-mode-bar");
  const s5Bars = document.getElementById("s5-bars");
  const s5ValFinal = document.getElementById("s5-val-final");
  const s5SubFinal = document.getElementById("s5-sub-final");
  const s5TipFinal = document.getElementById("s5-tip-final");
  const s5ValLadder = document.getElementById("s5-val-ladder");
  const s5TipLadder = document.getElementById("s5-tip-ladder");
  const s5Caption = document.getElementById("s5-caption");
  const s5ColorKey = document.getElementById("s5-color-key");
  const s5PlayBtn = document.getElementById("s5-play");
  const s5PlayIcon = document.getElementById("s5-play-icon");
  const s5PlayText = document.getElementById("s5-play-text");
  const s5ResetBtn = document.getElementById("s5-reset");
  const s5FinishBtn = document.getElementById("s5-finish");
  const s5Slider = document.getElementById("s5-slider");

  let s5Mode = s5Data.default_mode;
  let s5Replay = new RunReplay(s5Data.modes[s5Mode]);
  s5Replay.seek(s5Replay.swapsTotal); // Open at the finished staircase so the color split pops immediately
  let s5Playing = false;
  let s5Float = s5Replay.step;
  let s5LastTs = 0;

  function renderScreen5() {
    const m = s5Replay.data;
    const eqMode = s5Mode === "equality";

    for (const btn of s5ModeBar.querySelectorAll(".mix-pill")) {
      btn.classList.toggle("is-active", btn.dataset.mode === s5Mode);
    }

    const curShare = s5Replay.neighborsShare();
    s5ValFinal.textContent = fmtPct(curShare);
    s5ValFinal.classList.toggle("is-elevated", curShare >= m.random_level + 0.08);
    s5SubFinal.textContent = t("s5MetricFinalSub", {
      seriesFinal: fmtPct(m.series_final_pairs),
      runFinal: fmtPct(m.matching_pairs[m.swaps_total] / (m.n - 1)),
    });
    s5TipFinal.textContent = t("s5MetricFinalTip", {
      seed: m.seed,
      seriesFinal: fmtPct(m.series_final_pairs),
      seriesAuth: fmtPct(m.series_final_authors),
      tbFinal: fmtPct(s5Data.modes.tie_break.series_final_pairs),
      c1Sorted: s5Data.c1_sorted_runs,
      c1Total: s5Data.c1_total_runs,
    });

    s5ValLadder.textContent =
      fmtPct(m.selection_left_share, 0) + " → " + fmtPct(m.selection_right_share, 0);
    s5TipLadder.textContent = t("s5MetricLadderTip");
    s5Caption.textContent = eqMode ? t("s5CaptionEq") : t("s5CaptionTb");

    s5ColorKey.innerHTML = Object.values(m.algotypes)
      .map(
        (r) =>
          '<span class="color-key-item"><span class="swatch" style="background:' +
          ruleColor(r) +
          '"></span><span>' +
          I18N[currentLang].rules[r].name +
          "</span></span>"
      )
      .join("");

    s5Slider.max = String(s5Replay.swapsTotal);
    s5Slider.value = String(s5Replay.step);
    setSliderTrack(s5Slider, s5Replay.step / s5Replay.swapsTotal);
    s5PlayIcon.innerHTML = s5Playing ? ICON_PAUSE : ICON_PLAY;
    s5PlayText.textContent = s5Playing ? t("ctrlPause") : t("ctrlPlay");

    drawBars(s5Bars, s5Replay, {
      showArc: s5Replay.step < s5Replay.swapsTotal,
      maxVal: 10,
      plateauDividers: s5Replay.step >= s5Replay.swapsTotal * 0.85,
    });
  }

  s5ModeBar.addEventListener("click", (e) => {
    const btn = e.target.closest(".mix-pill");
    if (!btn || btn.dataset.mode === s5Mode) return;
    s5Mode = btn.dataset.mode;
    s5Playing = false;
    s5LastTs = 0;
    s5Replay = new RunReplay(s5Data.modes[s5Mode]);
    s5Replay.seek(s5Replay.swapsTotal);
    s5Float = s5Replay.step;
    renderScreen5();
  });
  s5PlayBtn.addEventListener("click", () => {
    if (!s5Playing && s5Replay.step >= s5Replay.swapsTotal) {
      s5Replay.reset();
      s5Float = 0;
    }
    s5Playing = !s5Playing;
    s5LastTs = 0;
    renderScreen5();
  });
  s5ResetBtn.addEventListener("click", () => {
    s5Playing = false;
    s5Replay.reset();
    s5Float = 0;
    renderScreen5();
  });
  s5FinishBtn.addEventListener("click", () => {
    s5Playing = false;
    s5Replay.seek(s5Replay.swapsTotal);
    s5Float = s5Replay.step;
    renderScreen5();
  });
  s5Slider.addEventListener("input", () => {
    s5Playing = false;
    s5Replay.seek(Number(s5Slider.value));
    s5Float = s5Replay.step;
    renderScreen5();
  });

  function tickScreen5(ts) {
    if (!s5Playing) return;
    if (!s5LastTs) { s5LastTs = ts; return; }
    const dt = Math.min(0.05, (ts - s5LastTs) / 1000);
    s5LastTs = ts;
    s5Float = Math.min(s5Replay.swapsTotal, s5Float + 55 * dt);
    if (s5Float >= s5Replay.swapsTotal) s5Playing = false;
    s5Replay.seek(Math.floor(s5Float));
    renderScreen5();
  }

  // ---------- SCREEN 6: OPPOSING GOALS ----------

  const s6Data = DATA.screen6;
  const s6LeftReplay = new RunReplay(s6Data.frozen_run);
  s6LeftReplay.seek(s6LeftReplay.swapsTotal);

  function makeSegmentReplay(osc, segName) {
    const seg = osc[segName];
    return new RunReplay({
      n: osc.n,
      swaps_total: seg.swaps_count,
      algotypes: osc.algotypes,
      init_values: seg.init_values,
      init_labels: seg.init_labels,
      swaps: seg.swaps,
      matching_pairs: seg.matching_pairs,
      random_level: osc.random_level,
    });
  }

  let s6RightMode = "tail"; // Start right on the live ceiling oscillation so the contrast is unmistakable
  let s6RightReplay = makeSegmentReplay(s6Data.oscillating_run, "tail");
  let s6RightPlaying = !prefersReducedMotion;
  let s6RightFloat = 0;
  let s6RightTs = 0;

  let s6LeftPlaying = false;
  let s6LeftFloat = s6LeftReplay.step;
  let s6LeftTs = 0;

  const s6BarsLeft = document.getElementById("s6-bars-left");
  const s6BarsRight = document.getElementById("s6-bars-right");
  const s6KeyLeft = document.getElementById("s6-key-left");
  const s6KeyRight = document.getElementById("s6-key-right");
  const s6LeftStatus = document.getElementById("s6-left-status");
  const s6RightStatus = document.getElementById("s6-right-status");
  const s6LeftPlay = document.getElementById("s6-left-play");
  const s6LeftReset = document.getElementById("s6-left-reset");
  const s6LeftSlider = document.getElementById("s6-left-slider");
  const s6LeftMetric = document.getElementById("s6-left-metric");
  const s6LeftSub = document.getElementById("s6-left-sub");
  const s6TipLeft = document.getElementById("s6-tip-left");
  const s6RightPlay = document.getElementById("s6-right-play");
  const s6RightHead = document.getElementById("s6-right-head");
  const s6RightTail = document.getElementById("s6-right-tail");
  const s6RightMetric = document.getElementById("s6-right-metric");
  const s6RightSub = document.getElementById("s6-right-sub");
  const s6TipRight = document.getElementById("s6-tip-right");

  function renderScreen6() {
    const fr = s6Data.frozen_run;
    const osc = s6Data.oscillating_run;

    s6KeyLeft.innerHTML =
      '<span class="color-key-item"><span class="swatch" style="background:' + PALETTE.insertion + '"></span><span>' + I18N[currentLang].rules.insertion.name + " " + t("s6DirUp") + "</span></span>" +
      '<span class="color-key-item"><span class="swatch" style="background:' + PALETTE.selection + '"></span><span>' + I18N[currentLang].rules.selection.name + " " + t("s6DirDown") + "</span></span>";
    s6KeyRight.innerHTML =
      '<span class="color-key-item"><span class="swatch" style="background:' + PALETTE.selection + '"></span><span>' + I18N[currentLang].rules.selection.name + " " + t("s6DirUp") + "</span></span>" +
      '<span class="color-key-item"><span class="swatch" style="background:' + PALETTE.bubble + '"></span><span>' + I18N[currentLang].rules.bubble.name + " " + t("s6DirDown") + "</span></span>";

    const isFrozenNow = s6LeftReplay.step >= s6LeftReplay.swapsTotal;
    s6LeftStatus.textContent = isFrozenNow ? t("s6LeftBadgeFrozen") : t("s6LeftBadgeMoving");
    s6LeftStatus.className = "status-badge " + (isFrozenNow ? "is-teal" : "is-muted");

    s6RightStatus.textContent = s6RightMode === "tail" ? t("s6RightBadgeOsc") : t("s6RightBadgeHead");

    s6LeftPlay.textContent = s6LeftPlaying ? t("ctrlPause") : t("ctrlPlay");
    s6RightPlay.textContent = s6RightPlaying ? t("ctrlPause") : t("ctrlPlay");
    s6LeftSlider.max = String(s6LeftReplay.swapsTotal);
    s6LeftSlider.value = String(s6LeftReplay.step);
    setSliderTrack(s6LeftSlider, s6LeftReplay.step / s6LeftReplay.swapsTotal);

    s6LeftMetric.textContent = t("s6LeftMetric", { pct: fmtPct(fr.series_frozen_share, 0) });
    s6LeftSub.textContent = t("s6LeftSub", {
      swaps: fmtInt(fr.series_swaps_mean),
      final: fmtPct(fr.series_final_pairs),
    });
    s6TipLeft.textContent = t("s6LeftTip", {
      pct: fmtPct(fr.series_frozen_share, 0),
      swaps: fmtInt(fr.series_swaps_mean),
    });

    s6RightMetric.textContent = t("s6RightMetric", { pct: fmtPct(osc.series_limit_share, 0) });
    s6RightSub.textContent = t("s6RightSub", {
      moving: osc.series_moving_mean.toFixed(1),
      pct50: fmtPct(osc.series_limit_50k_share, 0),
    });
    s6TipRight.textContent = t("s6RightTip", {
      pct: fmtPct(osc.series_limit_share, 0),
      pct50: fmtPct(osc.series_limit_50k_share, 0),
      moving: osc.series_moving_mean.toFixed(1),
    });

    drawBars(s6BarsLeft, s6LeftReplay, { showArc: !isFrozenNow });
    drawBars(s6BarsRight, s6RightReplay, { showArc: true });
  }

  s6LeftPlay.addEventListener("click", () => {
    if (!s6LeftPlaying && s6LeftReplay.step >= s6LeftReplay.swapsTotal) {
      s6LeftReplay.reset();
      s6LeftFloat = 0;
    }
    s6LeftPlaying = !s6LeftPlaying;
    s6LeftTs = 0;
    renderScreen6();
  });
  s6LeftReset.addEventListener("click", () => {
    s6LeftPlaying = false;
    s6LeftReplay.reset();
    s6LeftFloat = 0;
    renderScreen6();
  });
  s6LeftSlider.addEventListener("input", () => {
    s6LeftPlaying = false;
    s6LeftReplay.seek(Number(s6LeftSlider.value));
    s6LeftFloat = s6LeftReplay.step;
    renderScreen6();
  });

  s6RightPlay.addEventListener("click", () => {
    s6RightPlaying = !s6RightPlaying;
    s6RightTs = 0;
    renderScreen6();
  });
  s6RightHead.addEventListener("click", () => {
    s6RightMode = "head";
    s6RightReplay = makeSegmentReplay(s6Data.oscillating_run, "head");
    s6RightFloat = 0;
    s6RightPlaying = true;
    s6RightTs = 0;
    renderScreen6();
  });
  s6RightTail.addEventListener("click", () => {
    s6RightMode = "tail";
    s6RightReplay = makeSegmentReplay(s6Data.oscillating_run, "tail");
    s6RightFloat = 0;
    s6RightPlaying = true;
    s6RightTs = 0;
    renderScreen6();
  });

  function tickScreen6(ts) {
    if (s6LeftPlaying) {
      if (!s6LeftTs) s6LeftTs = ts;
      else {
        const dt = Math.min(0.05, (ts - s6LeftTs) / 1000);
        s6LeftTs = ts;
        s6LeftFloat = Math.min(s6LeftReplay.swapsTotal, s6LeftFloat + 32 * dt);
        if (s6LeftFloat >= s6LeftReplay.swapsTotal) s6LeftPlaying = false;
        s6LeftReplay.seek(Math.floor(s6LeftFloat));
        renderScreen6();
      }
    }
    if (s6RightPlaying) {
      if (!s6RightTs) s6RightTs = ts;
      else {
        const dt = Math.min(0.05, (ts - s6RightTs) / 1000);
        s6RightTs = ts;
        const speed = s6RightMode === "tail" ? 18 : 48;
        s6RightFloat += speed * dt;
        if (s6RightFloat >= s6RightReplay.swapsTotal) {
          if (s6RightMode === "head") {
            s6RightMode = "tail";
            s6RightReplay = makeSegmentReplay(s6Data.oscillating_run, "tail");
            s6RightFloat = 0;
          } else {
            // Loop endlessly at the ceiling to visualize non-freezing oscillation
            s6RightReplay.reset();
            s6RightFloat = 0;
          }
        }
        s6RightReplay.seek(Math.floor(s6RightFloat));
        renderScreen6();
      }
    }
  }

  // ---------- SCREEN 7: VERDICT CARDS ----------

  const s7Verdicts = document.getElementById("s7-verdicts");

  function renderScreen7() {
    const d7 = DATA.screen7;
    const vars = {
      sortedTotal: fmtInt(d7.sorted_total_runs),
      ssSeq: fmtInt(d7.ss_authors_seq),
      ssPar: fmtInt(d7.ss_authors_parallel),
      ssPaper: d7.ss_paper.toFixed(1),
      isZones: fmtPct(d7.is_zones_explained, 0),
      bb5Peak: fmtPct(d7.bb5_peak),
      dupEq: fmtPct(d7.dup_eq_final),
      dupTb: fmtPct(d7.dup_tb_final),
      isFrozen: fmtPct(d7.is_frozen_share, 0),
      sbLimit: fmtPct(d7.sb_limit_share, 0),
      tripleMain: fmtPct(d7.triple_peak_main),
      tripleBurst: fmtPct(d7.triple_peak_burst_auth),
      triplePaper: fmtPct(d7.triple_paper, 0),
    };
    const reportBase = t("reportHref");
    const cards = I18N[currentLang].s7Cards;
    s7Verdicts.innerHTML = "";

    for (const c of cards) {
      let bodyText = c.verdict;
      for (const [k, v] of Object.entries(vars)) {
        bodyText = bodyText.replaceAll("{" + k + "}", String(v));
      }
      const anchor = currentLang === "ru" ? c.anchorRu : c.anchorEn;
      const el = document.createElement("article");
      el.className = "verdict-card tone-" + c.tone;
      el.innerHTML =
        '<div class="verdict-head">' +
          '<h3 class="verdict-claim">' + c.claim + "</h3>" +
          '<span class="status-badge is-' + c.tone + '">' + t(c.statusKey) + "</span>" +
        "</div>" +
        '<p class="verdict-body">' + bodyText + "</p>" +
        '<a class="verdict-link" href="' + reportBase + anchor + '">' +
          t("s7OpenReport") + " · " + c.refLabel + " ↗</a>";
      s7Verdicts.appendChild(el);
    }
  }

  // ---------- Language switch (instant, zero reload) ----------

  function applyLanguage(lang) {
    if (!I18N[lang]) return;
    currentLang = lang;
    document.documentElement.lang = lang;
    document.title = t("pageTitle");

    for (const el of document.querySelectorAll("[data-i18n]")) {
      el.textContent = t(el.dataset.i18n);
    }

    const reportHref = t("reportHref");
    document.getElementById("report-link").href = reportHref;
    document.getElementById("footer-report-link").href = reportHref;

    for (const btn of document.querySelectorAll(".lang-btn")) {
      btn.classList.toggle("is-active", btn.dataset.lang === lang);
    }

    renderHeroColorKey();
    renderHeroUI();
    buildMixBar();
    renderRulesStrip();
    renderScreen1();
    buildS2PairBar();
    renderScreen2();
    renderScreen3();
    buildS4BurstBar();
    renderScreen4();
    renderScreen5();
    renderScreen6();
    renderScreen7();
  }

  for (const btn of document.querySelectorAll(".lang-btn")) {
    btn.addEventListener("click", () => applyLanguage(btn.dataset.lang));
  }

  // ---------- Scroll border & animation loop & resize ----------

  const topbar = document.getElementById("topbar");
  window.addEventListener(
    "scroll",
    () => {
      topbar.classList.toggle("is-scrolled", window.scrollY > 8);
    },
    { passive: true }
  );

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      renderHeroUI();
      renderScreen1();
      renderScreen2();
      renderScreen3();
      renderScreen4();
      renderScreen5();
      renderScreen6();
    }, 60);
  });

  function frame(ts) {
    tickHero(ts);
    tickScreen1(ts);
    tickScreen2(ts);
    tickScreen3(ts);
    tickScreen4(ts);
    tickScreen5(ts);
    tickScreen6(ts);
    requestAnimationFrame(frame);
  }

  // Initial state: Screen 1 opens right at the peak frame so the clustering is immediately visible
  // even before the user clicks Play, while the slider/Play lets them replay from 0 or step by 1!
  s1Replay.seek(s1Replay.data.run_peak.step);
  s1StepFloat = s1Replay.step;

  const urlLang = new URLSearchParams(window.location.search).get("lang");
  applyLanguage(urlLang === "ru" ? "ru" : "en");
  requestAnimationFrame(frame);
})();
