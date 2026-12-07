/**
 * PROJECT HALO — Bento-Grid River Telemetry & Anomaly Dashboard Frontend
 * =====================================================================
 * - Light ocean/sky frosted-glass UI matching maritime reference layout
 * - 60fps continuous strip-chart flow with monotone cubic spline
 * - Window Status Donut, 48h Error Polar Rose, Residual Spectrum, Sparkline
 * - Tabbed Event Log / 50-Epoch Training Loss / Architecture Diagram
 * - Clickable CWC station leaderboard & full WebSocket replay controls
 */

document.addEventListener('DOMContentLoaded', () => {

    // ─────────────────────────────────────────────────────────────
    // 1. REAL PROJECT DATA (FROM TRAINED CHECKPOINTS & SAVED CSVs)
    // ─────────────────────────────────────────────────────────────
    const W48_TRAIN_LOSS = [
        0.034350, 0.004202, 0.002430, 0.001920, 0.001305, 0.001120, 0.000938, 0.000777, 0.000667, 0.000567,
        0.000531, 0.000486, 0.000470, 0.000444, 0.000402, 0.000363, 0.000331, 0.000321, 0.000285, 0.000280,
        0.000268, 0.000253, 0.000245, 0.000226, 0.000223, 0.000214, 0.000211, 0.000192, 0.000186, 0.000181,
        0.000169, 0.000165, 0.000157, 0.000150, 0.000147, 0.000138, 0.000135, 0.000132, 0.000128, 0.000125,
        0.000122, 0.000119, 0.000117, 0.000115, 0.000114, 0.000112, 0.000111, 0.000110, 0.000110, 0.000109
    ];

    const W48_VAL_LOSS = [
        0.011613, 0.003546, 0.004937, 0.001945, 0.001499, 0.001360, 0.001505, 0.000775, 0.000673, 0.000667,
        0.000590, 0.000594, 0.000455, 0.000521, 0.000469, 0.000425, 0.000353, 0.000675, 0.000382, 0.000374,
        0.000503, 0.000302, 0.000346, 0.000298, 0.000327, 0.000287, 0.000254, 0.000235, 0.000269, 0.000223,
        0.000199, 0.000220, 0.000202, 0.000188, 0.000184, 0.000203, 0.000173, 0.000169, 0.000172, 0.000161,
        0.000174, 0.000156, 0.000151, 0.000157, 0.000150, 0.000146, 0.000146, 0.000145, 0.000146, 0.000144
    ];

    // Mode B 2025 benchmark figures from cwc_headline_015_per_station.csv
    const CWC_STATION_BENCH = {
        'cwc_jamsholaghat':  { auroc: '0.999', recall: '100.0%', title: 'Jamsholaghat (Subarnarekha)', sub: 'Mode B Fine-Tuned (2025)', tag: 'FAR 4.16%' },
        'cwc_adityapur':     { auroc: '0.997', recall: '72.5%',  title: 'Adityapur (Subarnarekha)',    sub: 'Mode B Fine-Tuned (2025)', tag: 'FAR 0.11%' },
        'cwc_jamshedpur':    { auroc: '0.994', recall: '79.3%',  title: 'Jamshedpur (Subarnarekha)',   sub: 'Mode B Fine-Tuned (2025)', tag: 'FAR 0.53%' },
        'cwc_rajghat':       { auroc: '0.991', recall: '90.5%',  title: 'Rajghat (Subarnarekha)',      sub: 'Mode B Fine-Tuned (2025)', tag: 'FAR 0.14%' },
        'cwc_muri':          { auroc: '0.975', recall: '62.2%*', title: 'Muri (Subarnarekha)',         sub: 'Mode B Recalibrated τ*',   tag: 'FAR 0.00%' },
        'cwc_ghatsila':      { auroc: '0.970', recall: '70.5%',  title: 'Ghatsila (Subarnarekha)',     sub: 'Mode B Fine-Tuned (2025)', tag: 'FAR 2.19%' },
        'cwc_gopiballavpur': { auroc: '0.922', recall: '21.3%',  title: 'Gopiballavpur (Subarnarekha)',sub: 'Baseline Drift Flagged',   tag: 'FAR 0.00%' },
        'cwc_govindpur':     { auroc: '0.563', recall: '0.0%',   title: 'Govindpur (Tidal)',           sub: 'Excluded · Tidal Regime',  tag: 'Tidal' }
    };

    const CAMELS_BENCH = {
        auroc: '1.000',
        recall: '84.6%',
        title: 'Model Benchmark',
        sub: 'CAMELS W=48 Headline',
        tag: '63.6K params'
    };

    // ─────────────────────────────────────────────────────────────
    // 2. DOM REFERENCES (ALL 45+ BENTO ELEMENTS)
    // ─────────────────────────────────────────────────────────────
    const headerStationSub   = document.getElementById('header-station-sub');
    const btnPlay            = document.getElementById('btn-play');
    const btnPause           = document.getElementById('btn-pause');
    const btnStep            = document.getElementById('btn-step');
    const btnReset           = document.getElementById('btn-reset');
    const speedPills         = document.querySelectorAll('.speed-pill');
    const streamSelect       = document.getElementById('stream-select');
    const connBadge          = document.getElementById('conn-badge');
    const liveDot            = document.getElementById('live-dot');
    const connLabel          = document.getElementById('conn-label');

    // KPI Cards
    const gaugeNum           = document.getElementById('gauge-num');
    const gaugeRoc           = document.getElementById('gauge-roc');
    const kpiStageRange      = document.getElementById('kpi-stage-range');
    const kpiStageMean       = document.getElementById('kpi-stage-mean');
    const mseVal             = document.getElementById('mse-val');
    const ratioVal           = document.getElementById('ratio-val');
    const tauVal             = document.getElementById('tau-val');
    const warningBadge       = document.getElementById('warning-badge');
    const warnTxt            = document.getElementById('warn-txt');
    const anomalyNum         = document.getElementById('anomaly-num');
    const kpiAnomPct         = document.getElementById('kpi-anom-pct');
    const anomalyBar         = document.getElementById('anomaly-bar');
    const tauMarker          = document.getElementById('tau-marker');
    const kpiPerfTitle       = document.getElementById('kpi-perf-title');
    const kpiAurocVal        = document.getElementById('kpi-auroc-val');
    const kpiRecallVal       = document.getElementById('kpi-recall-val');
    const kpiPerfSub         = document.getElementById('kpi-perf-sub');
    const kpiPerfTag         = document.getElementById('kpi-perf-tag');

    // Hero Card
    const hydroStreamLabel   = document.getElementById('hydro-stream-label');
    const heroWeatherIcon    = document.getElementById('hero-weather-icon');
    const heroStageBig       = document.getElementById('hero-stage-big');
    const hydroTs            = document.getElementById('hydro-ts');
    const heroPeakVal        = document.getElementById('hero-peak-val');
    const heroProgressPct    = document.getElementById('hero-progress-pct');
    const heroStatusText     = document.getElementById('hero-status-text');
    const aiDiagnosisText    = document.getElementById('ai-diagnosis-text');
    const hydroProgress      = document.getElementById('hydro-progress');

    // Donut & Legend
    const donutCanvas        = document.getElementById('donutCanvas');
    const cntNormal          = document.getElementById('cnt-normal');
    const cntElevated        = document.getElementById('cnt-elevated');
    const cntWarning         = document.getElementById('cnt-warning');
    const cntCritical        = document.getElementById('cnt-critical');

    // Hydro & Rose
    const hydroTitle         = document.getElementById('hydro-title');
    const hydroCanvas        = document.getElementById('hydroCanvas');
    const roseCanvas         = document.getElementById('roseCanvas');

    // Inject, Gauge Range, Spectrum, Tau
    const gaugeFill          = document.getElementById('gauge-fill');
    const gaugeMinLbl        = document.getElementById('gauge-min-lbl');
    const gaugeMaxLbl        = document.getElementById('gauge-max-lbl');
    const spectrumCanvas     = document.getElementById('spectrumCanvas');
    const tauP99Lbl          = document.getElementById('tau-p99-lbl');
    const anomalySparkCanvas = document.getElementById('anomalySparkCanvas');

    // Bottom Row
    const cwcRankList        = document.getElementById('cwc-rank-list');
    const botRightTitle      = document.getElementById('bot-right-title');
    const miniTabs           = document.querySelectorAll('.mini-tab');
    const logCount           = document.getElementById('log-count');
    const logScroll          = document.getElementById('log-scroll');
    const logList            = document.getElementById('log-list');
    const trainingCanvas     = document.getElementById('trainingCanvas');
    const archCanvas         = document.getElementById('archCanvas');

    // Footer, Alert, Tooltip
    const footReset          = document.getElementById('foot-reset');
    const footStep           = document.getElementById('foot-step');
    const footTrain          = document.getElementById('foot-train');
    const footerUpdateTxt    = document.getElementById('footer-update-txt');
    const alertBanner        = document.getElementById('alert-banner');
    const alertTitle         = document.getElementById('alert-title');
    const alertDesc          = document.getElementById('alert-desc');
    const alertAck           = document.getElementById('alert-ack');
    const tooltipBox         = document.getElementById('tooltip-box');

    // ─────────────────────────────────────────────────────────────
    // 3. LIVE STATE & SMOOTH ANIMATION STATE
    // ─────────────────────────────────────────────────────────────
    let ws = null;
    let currentStreamName   = "event";
    let currentStatus       = "STOPPED";
    let currentSpeed        = 1.0;

    let actualLevels        = new Array(48).fill(0.36);
    let reconstructedLevels = new Array(48).fill(0.36);
    let anomalyHistory      = new Array(40).fill(0.024);
    let targetSpectrum      = new Array(48).fill(0.00004);
    let smoothSpectrum      = new Array(48).fill(0.00004);

    // 49-point sliding buffers for 60fps continuous scroll
    let extActual           = [...actualLevels];
    let extRecon            = [...reconstructedLevels];
    let sparkExt            = [...anomalyHistory];
    let slideActive         = false;
    let sparkSlideActive    = false;
    let slideStartTime      = performance.now();
    let lastFrameArrival    = 0;
    let tickDurationMs      = 980;

    let currentStage        = 0.36;
    let currentRoc          = 0.0;
    let currentMse          = 0.000042;
    let currentAnomalyIndex = 0.024;
    let currentWarningLevel = "NORMAL";
    let tauThreshold        = 0.0023615;

    let smoothMinY          = 0.0;
    let smoothMaxY          = 2.6;
    let targetMinY          = 0.0;
    let targetMaxY          = 2.6;

    let logCounter          = 4;
    let lastAlertState      = false;
    let hoverMouse          = null;
    let activeBotPane       = "log";

    // ─────────────────────────────────────────────────────────────
    // 4. CANVAS SIZING & ROUNDED RECT SAFE HELPER
    // ─────────────────────────────────────────────────────────────
    const canvasDims = new WeakMap();

    function syncCanvasSize(canvas) {
        if (!canvas || !canvas.parentElement) return null;
        const rect = canvas.parentElement.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return null;
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = Math.floor(rect.width);
        const h = Math.floor(rect.height);
        const prev = canvasDims.get(canvas);
        if (!prev || prev.w !== w || prev.h !== h || prev.dpr !== dpr) {
            canvas.width  = Math.floor(w * dpr);
            canvas.height = Math.floor(h * dpr);
            canvasDims.set(canvas, { w, h, dpr });
        }
        return { w, h, dpr };
    }

    function getCanvasCtx(canvas) {
        const dims = syncCanvasSize(canvas);
        if (!dims) return null;
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dims.dpr, 0, 0, dims.dpr, 0, 0);
        return { ctx, w: dims.w, h: dims.h };
    }

    function drawRoundedRect(ctx, x, y, w, h, r) {
        ctx.beginPath();
        if (typeof ctx.roundRect === 'function') {
            ctx.roundRect(x, y, w, h, r);
        } else {
            ctx.rect(x, y, w, h);
        }
    }

    // ─────────────────────────────────────────────────────────────
    // 5. BOTTOM-RIGHT MINI-TABS & INFO TOOLTIPS
    // ─────────────────────────────────────────────────────────────
    const PANE_TITLES = {
        log:   "Live Telemetry Log",
        train: "50-Epoch Training History",
        arch:  "HALO LSTM-AE Architecture"
    };

    function activateBotPane(pane) {
        activeBotPane = pane;
        miniTabs.forEach(t => t.classList.toggle('active', t.dataset.pane === pane));
        document.querySelectorAll('.bot-pane').forEach(p => p.classList.toggle('active', p.id === `pane-${pane}`));
        if (botRightTitle && PANE_TITLES[pane]) botRightTitle.textContent = PANE_TITLES[pane];

        requestAnimationFrame(() => {
            if (pane === 'train') drawTrainingCanvas();
            if (pane === 'arch')  drawArchitectureCanvas();
        });
    }

    miniTabs.forEach(btn => {
        btn.addEventListener('click', () => {
            const pane = btn.dataset.pane;
            if (pane) activateBotPane(pane);
        });
    });

    document.querySelectorAll('.i-btn').forEach(btn => {
        const showTip = () => {
            const tipText = btn.getAttribute('data-tooltip');
            if (!tipText || !tooltipBox) return;
            tooltipBox.textContent = tipText;
            tooltipBox.style.display = 'block';
            const rect = btn.getBoundingClientRect();
            let top = rect.bottom + 8;
            let left = rect.left - 110;
            if (left < 10) left = 10;
            if (left + 230 > window.innerWidth) left = window.innerWidth - 240;
            if (top + 100 > window.innerHeight) top = Math.max(10, rect.top - 90);
            tooltipBox.style.top = `${top}px`;
            tooltipBox.style.left = `${left}px`;
        };
        btn.addEventListener('mouseenter', showTip);
        btn.addEventListener('mouseleave', () => { if (tooltipBox) tooltipBox.style.display = 'none'; });
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (tooltipBox.style.display === 'block') tooltipBox.style.display = 'none';
            else showTip();
        });
    });

    document.addEventListener('click', () => {
        if (tooltipBox) tooltipBox.style.display = 'none';
    });

    // ─────────────────────────────────────────────────────────────
    // 6. MONOTONE CUBIC SPLINE HELPER (SMOOTH CURVES, NO OVERSHOOT)
    // ─────────────────────────────────────────────────────────────
    function computeMonotoneTangents(pts) {
        const n = pts.length;
        const m = new Array(n).fill(0);
        if (n < 2) return m;

        const d = new Array(n - 1);
        for (let i = 0; i < n - 1; i++) {
            const dx = pts[i + 1].x - pts[i].x;
            d[i] = Math.abs(dx) > 1e-6 ? (pts[i + 1].y - pts[i].y) / dx : 0;
        }
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for (let i = 1; i < n - 1; i++) {
            m[i] = (d[i - 1] * d[i] <= 0) ? 0 : (d[i - 1] + d[i]) * 0.5;
        }
        for (let i = 0; i < n - 1; i++) {
            if (Math.abs(d[i]) < 1e-9) {
                m[i] = 0;
                m[i + 1] = 0;
            } else {
                const a = m[i] / d[i];
                const b = m[i + 1] / d[i];
                const h = Math.hypot(a, b);
                if (h > 3) {
                    const t = 3 / h;
                    m[i]     = t * a * d[i];
                    m[i + 1] = t * b * d[i];
                }
            }
        }
        return m;
    }

    function traceMonotoneSpline(ctx, pts, moveToFirst = true) {
        const n = pts.length;
        if (n === 0) return;
        if (moveToFirst) ctx.moveTo(pts[0].x, pts[0].y);
        else ctx.lineTo(pts[0].x, pts[0].y);
        if (n === 1) return;
        if (n === 2) {
            ctx.lineTo(pts[1].x, pts[1].y);
            return;
        }
        const m = computeMonotoneTangents(pts);
        for (let i = 0; i < n - 1; i++) {
            const p0 = pts[i];
            const p1 = pts[i + 1];
            const dx = (p1.x - p0.x) / 3;
            ctx.bezierCurveTo(
                p0.x + dx, p0.y + m[i] * dx,
                p1.x - dx, p1.y - m[i + 1] * dx,
                p1.x, p1.y
            );
        }
    }

    // ─────────────────────────────────────────────────────────────
    // 7. 60FPS CANVAS RENDERERS (LIGHT MARITIME BENTO PALETTE)
    // ─────────────────────────────────────────────────────────────
    function computeTargetYRange() {
        if (!currentStreamName.startsWith('cwc_')) {
            targetMinY = 0.0;
            targetMaxY = 2.6;
            return;
        }
        const allVals = extActual.concat(extRecon).filter(v => Number.isFinite(v));
        if (allVals.length === 0) return;
        const lo = Math.min(...allVals);
        const hi = Math.max(...allVals);
        const span = Math.max(1.8, hi - lo);
        let mn = Math.max(0.0, Math.floor((lo - 0.16 * span) * 2) / 2);
        let mx = Math.ceil((hi + 0.16 * span) * 2) / 2;
        if (mx - mn < 2.0) mx = mn + 2.0;
        targetMinY = mn;
        targetMaxY = mx;
    }

    function renderHydroFrame(u) {
        const g = getCanvasCtx(hydroCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const padLeft   = 48;
        const padRight  = 14;
        const padTop    = 14;
        const padBottom = 22;
        const plotW     = Math.max(40, w - padLeft - padRight);
        const plotH     = Math.max(40, h - padTop - padBottom);

        smoothMinY += (targetMinY - smoothMinY) * 0.14;
        smoothMaxY += (targetMaxY - smoothMaxY) * 0.14;
        if (Math.abs(targetMinY - smoothMinY) < 0.001) smoothMinY = targetMinY;
        if (Math.abs(targetMaxY - smoothMaxY) < 0.001) smoothMaxY = targetMaxY;

        const minY = smoothMinY;
        const maxY = Math.max(minY + 0.5, smoothMaxY);
        const toY = (val) => {
            const norm = (val - minY) / (maxY - minY);
            return padTop + (1.0 - Math.max(-0.05, Math.min(1.05, norm))) * plotH;
        };

        // 1. Horizontal Gridlines + Navy Y-Axis Ticks
        const ticks = 4;
        ctx.font = "500 10px 'JetBrains Mono', monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        for (let i = 0; i <= ticks; i++) {
            const frac = i / ticks;
            const lvl = maxY - frac * (maxY - minY);
            const y = padTop + frac * plotH;

            ctx.beginPath();
            ctx.strokeStyle = (i === ticks) ? "rgba(30, 58, 95, 0.22)" : "rgba(30, 58, 95, 0.09)";
            ctx.lineWidth = 1;
            ctx.moveTo(padLeft, y);
            ctx.lineTo(padLeft + plotW, y);
            ctx.stroke();

            ctx.fillStyle = "rgba(58, 90, 128, 0.82)";
            ctx.fillText(`${lvl.toFixed(1)}m`, padLeft - 7, y);
        }

        // 2. Vertical Gridlines & X-Axis Labels
        const xMarks = [
            { pos: 0.0,     label: "t-47h" },
            { pos: 11 / 47, label: "t-36h" },
            { pos: 23 / 47, label: "t-24h" },
            { pos: 35 / 47, label: "t-12h" },
            { pos: 1.0,     label: "NOW" }
        ];
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        xMarks.forEach((mk, idx) => {
            const x = padLeft + mk.pos * plotW;
            ctx.beginPath();
            ctx.strokeStyle = "rgba(30, 58, 95, 0.06)";
            ctx.lineWidth = 1;
            ctx.moveTo(x, padTop);
            ctx.lineTo(x, padTop + plotH);
            ctx.stroke();

            ctx.fillStyle = idx === xMarks.length - 1 ? "#2b7bba" : "rgba(107, 138, 170, 0.9)";
            ctx.font = idx === xMarks.length - 1 ? "700 10px 'JetBrains Mono', monospace" : "500 10px 'JetBrains Mono', monospace";
            ctx.fillText(mk.label, idx === 0 ? x + 12 : (idx === xMarks.length - 1 ? x - 12 : x), padTop + plotH + 6);
        });

        // 3. Sliding Point Coordinates (49-point sequence gliding leftward)
        const stepX = plotW / 47;
        const shift = slideActive ? u : 0;

        const actPts = extActual.map((lvl, idx) => ({
            x: padLeft + (idx - shift) * stepX,
            y: toY(lvl),
            val: lvl
        }));
        const recPts = extRecon.map((lvl, idx) => ({
            x: padLeft + (idx - shift) * stepX,
            y: toY(lvl),
            val: lvl
        }));

        ctx.save();
        ctx.beginPath();
        ctx.rect(padLeft, padTop - 4, plotW, plotH + 8);
        ctx.clip();

        // 4. Area Fill Under Actual Stage Curve
        const areaGrad = ctx.createLinearGradient(0, padTop, 0, padTop + plotH);
        if (currentWarningLevel === "CRITICAL") {
            areaGrad.addColorStop(0, "rgba(244, 63, 94, 0.28)");
            areaGrad.addColorStop(1, "rgba(244, 63, 94, 0.02)");
        } else if (currentWarningLevel === "HIGH" || currentWarningLevel === "MODERATE") {
            areaGrad.addColorStop(0, "rgba(245, 158, 11, 0.24)");
            areaGrad.addColorStop(1, "rgba(245, 158, 11, 0.02)");
        } else {
            areaGrad.addColorStop(0, "rgba(43, 123, 186, 0.34)");
            areaGrad.addColorStop(1, "rgba(56, 189, 248, 0.04)");
        }

        if (actPts.length >= 2) {
            ctx.beginPath();
            traceMonotoneSpline(ctx, actPts, true);
            ctx.lineTo(actPts[actPts.length - 1].x, padTop + plotH);
            ctx.lineTo(actPts[0].x, padTop + plotH);
            ctx.closePath();
            ctx.fillStyle = areaGrad;
            ctx.fill();
        }

        // 5. LSTM Reconstructed Curve (Navy dashed spline, matches reference overlay line)
        if (recPts.length >= 2) {
            ctx.beginPath();
            ctx.setLineDash([5, 4]);
            traceMonotoneSpline(ctx, recPts, true);
            ctx.strokeStyle = "#1e3a5f";
            ctx.lineWidth = 1.8;
            ctx.stroke();
            ctx.setLineDash([]);
        }

        // 6. Actual Stage Curve (Ocean Blue / Warning Accent)
        const lineColor = currentWarningLevel === "CRITICAL" ? "#e11d48"
                        : (currentWarningLevel === "HIGH" || currentWarningLevel === "MODERATE" ? "#d97706" : "#2b7bba");
        if (actPts.length >= 2) {
            ctx.beginPath();
            traceMonotoneSpline(ctx, actPts, true);
            ctx.strokeStyle = lineColor;
            ctx.lineWidth = 2.4;
            ctx.stroke();
        }

        ctx.restore();

        // 7. Leading "NOW" Cursor Dot
        const rightX = padLeft + plotW;
        let headLevel;
        if (slideActive && extActual.length >= 49) {
            headLevel = extActual[47] + (extActual[48] - extActual[47]) * u;
        } else {
            headLevel = actualLevels[47] ?? currentStage;
        }
        const headY = toY(headLevel);

        ctx.beginPath();
        ctx.arc(rightX, headY, 6, 0, Math.PI * 2);
        ctx.fillStyle = currentWarningLevel === "CRITICAL" ? "rgba(244, 63, 94, 0.25)" : "rgba(43, 123, 186, 0.25)";
        ctx.fill();

        ctx.beginPath();
        ctx.arc(rightX, headY, 3.2, 0, Math.PI * 2);
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = lineColor;
        ctx.lineWidth = 2;
        ctx.fill();
        ctx.stroke();

        // 8. Interactive Hover Crosshair
        if (hoverMouse && hoverMouse.x >= padLeft && hoverMouse.x <= padLeft + plotW &&
            hoverMouse.y >= padTop && hoverMouse.y <= padTop + plotH) {
            const relSlot = Math.round(((hoverMouse.x - padLeft) / plotW) * 47);
            const idx = Math.max(0, Math.min(47, relSlot));
            const snapX = padLeft + idx * stepX;
            const aVal = actualLevels[idx];
            const rVal = reconstructedLevels[idx];
            const diff = aVal - rVal;

            ctx.beginPath();
            ctx.setLineDash([3, 3]);
            ctx.strokeStyle = "rgba(30, 58, 95, 0.35)";
            ctx.lineWidth = 1;
            ctx.moveTo(snapX, padTop);
            ctx.lineTo(snapX, padTop + plotH);
            ctx.stroke();
            ctx.setLineDash([]);

            [{ y: toY(aVal), c: lineColor }, { y: toY(rVal), c: "#1e3a5f" }].forEach(pt => {
                ctx.beginPath();
                ctx.arc(snapX, pt.y, 4, 0, Math.PI * 2);
                ctx.fillStyle = pt.c;
                ctx.fill();
                ctx.strokeStyle = "#ffffff";
                ctx.lineWidth = 1.5;
                ctx.stroke();
            });

            const labelAge = idx === 47 ? "NOW" : `t-${47 - idx}h`;
            const text = `${labelAge} | Actual: ${aVal.toFixed(3)}m · Recon: ${rVal.toFixed(3)}m · Δ: ${diff >= 0 ? '+' : ''}${diff.toFixed(3)}m`;
            ctx.font = "600 10px 'JetBrains Mono', monospace";
            const tw = ctx.measureText(text).width + 16;
            const bx = Math.min(padLeft + plotW - tw, Math.max(padLeft, snapX - tw / 2));
            const by = padTop + 2;

            ctx.fillStyle = "rgba(30, 58, 95, 0.94)";
            ctx.strokeStyle = "rgba(255, 255, 255, 0.5)";
            ctx.lineWidth = 1;
            drawRoundedRect(ctx, bx, by, tw, 21, 5);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#ffffff";
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(text, bx + 8, by + 11);
        }
    }

    function computeWindowBucketCounts() {
        let normal = 0, elevated = 0, warning = 0, critical = 0;
        const thr = Math.max(1e-6, tauThreshold);
        for (let i = 0; i < smoothSpectrum.length; i++) {
            const err = smoothSpectrum[i];
            if (err >= thr) critical++;
            else if (err >= thr * 0.5) warning++;
            else if (err >= thr * 0.25) elevated++;
            else normal++;
        }
        return { normal, elevated, warning, critical };
    }

    function renderDonutCanvas(counts) {
        const g = getCanvasCtx(donutCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const cx = w / 2;
        const cy = h / 2;
        const radius = Math.max(24, Math.min(cx, cy) - 10);
        const lineW = Math.max(10, radius * 0.34);

        const segments = [
            { val: counts.normal,   color: "#10b981" },
            { val: counts.elevated, color: "#38bdf8" },
            { val: counts.warning,  color: "#f59e0b" },
            { val: counts.critical, color: "#f43f5e" }
        ];
        const total = Math.max(1, counts.normal + counts.elevated + counts.warning + counts.critical);

        // Background track ring
        ctx.beginPath();
        ctx.arc(cx, cy, radius - lineW / 2, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(43, 123, 186, 0.12)";
        ctx.lineWidth = lineW;
        ctx.stroke();

        let angle = -Math.PI / 2;
        segments.forEach(seg => {
            if (seg.val <= 0) return;
            const slice = (seg.val / total) * Math.PI * 2;
            ctx.beginPath();
            ctx.arc(cx, cy, radius - lineW / 2, angle, angle + slice - (total > 1 ? 0.03 : 0));
            ctx.strokeStyle = seg.color;
            ctx.lineWidth = lineW;
            ctx.lineCap = "butt";
            ctx.stroke();
            angle += slice;
        });

        // Center Text
        ctx.fillStyle = "#1e3a5f";
        ctx.font = "800 17px 'Inter', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`${total}h`, cx, cy - 5);

        ctx.fillStyle = "#6b8aaa";
        ctx.font = "600 9px 'Inter', sans-serif";
        const dom = counts.critical > 0 ? "CRITICAL" : (counts.warning > 0 ? "WARNING" : "WINDOW");
        ctx.fillText(dom, cx, cy + 10);
    }

    function renderRoseCanvas() {
        const g = getCanvasCtx(roseCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const cx = w / 2;
        const cy = h / 2;
        const maxR = Math.max(24, Math.min(cx, cy) - 18);

        // Concentric guide rings
        [0.33, 0.66, 1.0].forEach(frac => {
            ctx.beginPath();
            ctx.arc(cx, cy, maxR * frac, 0, Math.PI * 2);
            ctx.strokeStyle = "rgba(30, 58, 95, 0.12)";
            ctx.lineWidth = 1;
            ctx.stroke();
        });

        // Axes cross
        ctx.beginPath();
        ctx.strokeStyle = "rgba(30, 58, 95, 0.10)";
        ctx.moveTo(cx - maxR, cy); ctx.lineTo(cx + maxR, cy);
        ctx.moveTo(cx, cy - maxR); ctx.lineTo(cx, cy + maxR);
        ctx.stroke();

        // 12 sectors (4 hours per sector, clockwise from Top/N)
        const sectors = 12;
        const thr = Math.max(1e-6, tauThreshold);
        const wedgeSpan = (Math.PI * 2) / sectors;

        for (let s = 0; s < sectors; s++) {
            const startIdx = s * 4;
            let sum = 0;
            for (let k = 0; k < 4; k++) sum += (smoothSpectrum[startIdx + k] || 0);
            const meanErr = sum / 4;
            const ratio = meanErr / thr;

            // Normalized visual radius between 0.20 and 1.0 of maxR
            const rNorm = Math.max(0.20, Math.min(1.0, (meanErr / (thr * 1.5)) * 0.8 + 0.2));
            const r = maxR * rNorm;

            const a0 = -Math.PI / 2 + s * wedgeSpan + 0.04;
            const a1 = -Math.PI / 2 + (s + 1) * wedgeSpan - 0.04;

            if (ratio >= 1.0)       ctx.fillStyle = "rgba(244, 63, 94, 0.65)";
            else if (ratio >= 0.50) ctx.fillStyle = "rgba(245, 158, 11, 0.62)";
            else if (ratio >= 0.25) ctx.fillStyle = "rgba(56, 189, 248, 0.62)";
            else                    ctx.fillStyle = "rgba(16, 185, 129, 0.50)";

            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.arc(cx, cy, r, a0, a1);
            ctx.closePath();
            ctx.fill();

            ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
            ctx.lineWidth = 1;
            ctx.stroke();
        }

        // Compass Labels
        ctx.fillStyle = "#1e3a5f";
        ctx.font = "700 9px 'Inter', sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("NOW", cx, cy - maxR - 9);
        ctx.fillText("-12h", cx + maxR + 12, cy);
        ctx.fillText("-24h", cx, cy + maxR + 9);
        ctx.fillText("-36h", cx - maxR - 12, cy);
    }

    function renderSpectrumFrame() {
        const g = getCanvasCtx(spectrumCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const padLeft   = 40;
        const padRight  = 12;
        const padTop    = 10;
        const padBottom = 18;
        const plotW     = Math.max(40, w - padLeft - padRight);
        const plotH     = Math.max(30, h - padTop - padBottom);

        for (let i = 0; i < 48; i++) {
            smoothSpectrum[i] += (targetSpectrum[i] - smoothSpectrum[i]) * 0.25;
        }

        const peak = Math.max(...smoothSpectrum, tauThreshold * 1.4, 1e-6);
        const maxVal = peak * 1.15;

        // Baseline
        ctx.beginPath();
        ctx.strokeStyle = "rgba(30, 58, 95, 0.16)";
        ctx.lineWidth = 1;
        ctx.moveTo(padLeft, padTop + plotH);
        ctx.lineTo(padLeft + plotW, padTop + plotH);
        ctx.stroke();

        // Bars
        const count = 48;
        const slotW = plotW / count;
        const barW = Math.max(2, slotW - 2.5);
        smoothSpectrum.forEach((err, idx) => {
            const x = padLeft + idx * slotW + 1;
            const barH = Math.max(2, Math.min(plotH, (err / maxVal) * plotH));
            const y = padTop + plotH - barH;

            if (err >= tauThreshold)            ctx.fillStyle = "#f43f5e";
            else if (err >= tauThreshold * 0.5) ctx.fillStyle = "#f59e0b";
            else                                ctx.fillStyle = "rgba(43, 123, 186, 0.72)";

            drawRoundedRect(ctx, x, y, barW, barH, [2, 2, 0, 0]);
            ctx.fill();
        });

        // Tau threshold dashed line
        const tauRatio = Math.min(1, tauThreshold / maxVal);
        const tauY = padTop + plotH - tauRatio * plotH;
        ctx.beginPath();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = "#d97706";
        ctx.lineWidth = 1.4;
        ctx.moveTo(padLeft, tauY);
        ctx.lineTo(padLeft + plotW, tauY);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.font = "700 9px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#d97706";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText("τ", padLeft - 6, tauY);

        ctx.fillStyle = "#6b8aaa";
        ctx.font = "500 9px 'JetBrains Mono', monospace";
        ctx.textAlign = "left";
        ctx.textBaseline = "top";
        ctx.fillText("t-47h", padLeft, padTop + plotH + 4);
        ctx.textAlign = "right";
        ctx.fillText("NOW", padLeft + plotW, padTop + plotH + 4);
    }

    function renderSparkFrame(u) {
        const g = getCanvasCtx(anomalySparkCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const padY = 4;
        const plotH = h - padY * 2;
        const n = 40;
        const stepX = w / (n - 1);
        const shift = sparkSlideActive ? u : 0;

        // 0.50 Threshold Line
        const thrY = padY + (1 - 0.5) * plotH;
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(217, 119, 6, 0.45)";
        ctx.lineWidth = 1;
        ctx.moveTo(0, thrY);
        ctx.lineTo(w, thrY);
        ctx.stroke();
        ctx.setLineDash([]);

        const pts = sparkExt.map((v, idx) => ({
            x: (idx - shift) * stepX,
            y: padY + (1 - Math.max(0, Math.min(1, v))) * plotH
        }));

        if (pts.length >= 2) {
            ctx.beginPath();
            traceMonotoneSpline(ctx, pts, true);
            ctx.lineTo(pts[pts.length - 1].x, h);
            ctx.lineTo(pts[0].x, h);
            ctx.closePath();
            ctx.fillStyle = currentAnomalyIndex > 0.5 ? "rgba(244, 63, 94, 0.22)" : "rgba(43, 123, 186, 0.18)";
            ctx.fill();

            ctx.beginPath();
            traceMonotoneSpline(ctx, pts, true);
            ctx.strokeStyle = currentAnomalyIndex > 0.5 ? "#f43f5e" : "#2b7bba";
            ctx.lineWidth = 1.8;
            ctx.stroke();
        }
    }

    function updateDonutCountsUI(counts) {
        if (cntNormal)   cntNormal.textContent   = counts.normal;
        if (cntElevated) cntElevated.textContent = counts.elevated;
        if (cntWarning)  cntWarning.textContent  = counts.warning;
        if (cntCritical) cntCritical.textContent = counts.critical;
    }

    function animationLoop(now) {
        let u = 1.0;
        if (slideActive) {
            u = Math.min(1.0, Math.max(0.0, (now - slideStartTime) / tickDurationMs));
            if (u >= 1.0) {
                slideActive = false;
                sparkSlideActive = false;
                extActual = [...actualLevels];
                extRecon  = [...reconstructedLevels];
                sparkExt  = [...anomalyHistory];
            }
        }

        renderHydroFrame(u);
        renderSpectrumFrame();
        renderSparkFrame(u);
        const counts = computeWindowBucketCounts();
        renderDonutCanvas(counts);
        updateDonutCountsUI(counts);
        renderRoseCanvas();

        requestAnimationFrame(animationLoop);
    }

    if (hydroCanvas) {
        hydroCanvas.addEventListener('mousemove', (e) => {
            const rect = hydroCanvas.getBoundingClientRect();
            hoverMouse = { x: e.clientX - rect.left, y: e.clientY - rect.top };
        });
        hydroCanvas.addEventListener('mouseleave', () => {
            hoverMouse = null;
        });
    }

    // ─────────────────────────────────────────────────────────────
    // 8. TABBED PANES: TRAINING CURVE & ARCHITECTURE (LIGHT THEME)
    // ─────────────────────────────────────────────────────────────
    function drawTrainingCanvas() {
        const g = getCanvasCtx(trainingCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const padLeft = 46, padRight = 14, padTop = 10, padBottom = 22;
        const plotW = Math.max(40, w - padLeft - padRight);
        const plotH = Math.max(40, h - padTop - padBottom);

        const minLoss = 0.00008, maxLoss = 0.04;
        const toY = (val) => {
            const norm = (Math.log10(val) - Math.log10(minLoss)) / (Math.log10(maxLoss) - Math.log10(minLoss));
            return padTop + (1 - Math.max(0, Math.min(1, norm))) * plotH;
        };

        ctx.font = "500 9px 'JetBrains Mono', monospace";
        [0.0001, 0.001, 0.01].forEach(tick => {
            const y = toY(tick);
            ctx.beginPath();
            ctx.strokeStyle = "rgba(30, 58, 95, 0.10)";
            ctx.lineWidth = 1;
            ctx.moveTo(padLeft, y);
            ctx.lineTo(w - padRight, y);
            ctx.stroke();

            ctx.fillStyle = "#6b8aaa";
            ctx.textAlign = "right";
            ctx.textBaseline = "middle";
            ctx.fillText(tick.toString(), padLeft - 6, y);
        });

        // Train loss
        ctx.beginPath();
        W48_TRAIN_LOSS.forEach((v, i) => {
            const x = padLeft + (i / 49) * plotW;
            const y = toY(v);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = "#2b7bba";
        ctx.lineWidth = 2;
        ctx.stroke();

        // Val loss
        ctx.beginPath();
        ctx.setLineDash([4, 3]);
        W48_VAL_LOSS.forEach((v, i) => {
            const x = padLeft + (i / 49) * plotW;
            const y = toY(v);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = "#d97706";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.setLineDash([]);

        // Best Epoch dot
        const bestX = padLeft + plotW;
        const bestY = toY(0.000144);
        ctx.beginPath();
        ctx.arc(bestX, bestY, 4, 0, Math.PI * 2);
        ctx.fillStyle = "#d97706";
        ctx.fill();

        ctx.fillStyle = "#6b8aaa";
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        [0, 9, 19, 29, 39, 49].forEach(ep => {
            const x = padLeft + (ep / 49) * plotW;
            ctx.fillText(`Ep${ep + 1}`, x, h - 16);
        });
    }

    function drawArchitectureCanvas() {
        const g = getCanvasCtx(archCanvas);
        if (!g) return;
        const { ctx, w, h } = g;
        ctx.clearRect(0, 0, w, h);

        const nodes = [
            { name: "IN",   sub: "48×2", color: "#3a5a80" },
            { name: "E1",   sub: "64",   color: "#2b7bba" },
            { name: "E2",   sub: "32",   color: "#2b7bba" },
            { name: "Z",    sub: "32d",  color: "#d97706", bottleneck: true },
            { name: "D1",   sub: "32",   color: "#0284c7" },
            { name: "D2",   sub: "64",   color: "#0284c7" },
            { name: "OUT",  sub: "48×2", color: "#10b981" }
        ];

        const marginX = 10;
        const usableW = w - marginX * 2;
        const gap = 6;
        const boxW = Math.max(28, (usableW - gap * (nodes.length - 1)) / nodes.length);
        const totalW = boxW * nodes.length + gap * (nodes.length - 1);
        let curX = (w - totalW) / 2;
        const centerY = h / 2 - 8;

        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(43, 123, 186, 0.35)";
        ctx.lineWidth = 1.5;
        ctx.moveTo(curX + 6, centerY);
        ctx.lineTo(curX + totalW - 6, centerY);
        ctx.stroke();
        ctx.setLineDash([]);

        nodes.forEach(n => {
            const boxH = n.bottleneck ? 64 : 50;
            const boxY = centerY - boxH / 2;

            ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
            ctx.strokeStyle = n.color;
            ctx.lineWidth = n.bottleneck ? 2 : 1.2;
            drawRoundedRect(ctx, curX, boxY, boxW, boxH, 6);
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = "#1e3a5f";
            ctx.font = "700 10px 'Inter', sans-serif";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(n.name, curX + boxW / 2, boxY + (n.bottleneck ? 20 : 17));

            ctx.fillStyle = n.color;
            ctx.font = "600 9px 'JetBrains Mono', monospace";
            ctx.fillText(n.sub, curX + boxW / 2, boxY + (n.bottleneck ? 38 : 34));

            curX += boxW + gap;
        });

        ctx.fillStyle = "#6b8aaa";
        ctx.font = "500 9px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText("63,618 Weights · Features: [Stage, Δh/h] · Masked MSE", w / 2, h - 4);
    }

    // ─────────────────────────────────────────────────────────────
    // 9. WEBSOCKET, STREAM SWITCHING & DOM UPDATES
    // ─────────────────────────────────────────────────────────────
    function connectWebSocket() {
        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;
        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            if (connBadge) connBadge.className = "conn-pill connected";
            if (liveDot)   liveDot.className   = "live-dot";
            if (connLabel) connLabel.textContent = "LIVE";
        };

        ws.onmessage = (e) => {
            try {
                handleMessage(JSON.parse(e.data));
            } catch (err) {
                console.error("Telemetry parse error:", err);
            }
        };

        ws.onclose = () => {
            if (connBadge) connBadge.className = "conn-pill error";
            if (connLabel) connLabel.textContent = "OFFLINE";
            setTimeout(connectWebSocket, 2000);
        };
    }

    function sendCmd(cmd) {
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify(cmd));
        } else {
            fetch('/api/replay/control', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(cmd)
            }).catch(console.error);
        }
    }

    function arraysShiftedByOne(prevArr, nextArr) {
        if (!Array.isArray(prevArr) || !Array.isArray(nextArr)) return false;
        if (prevArr.length !== 48 || nextArr.length !== 48) return false;
        for (let i = 0; i < 47; i++) {
            if (Math.abs(nextArr[i] - prevArr[i + 1]) > 0.003) return false;
        }
        return true;
    }

    function updateBenchmarkKPI(streamName) {
        const bench = CWC_STATION_BENCH[streamName] || CAMELS_BENCH;
        if (kpiAurocVal)  kpiAurocVal.textContent  = bench.auroc;
        if (kpiRecallVal) {
            kpiRecallVal.textContent = `▲ ${bench.recall} Recall`;
            kpiRecallVal.className = bench.auroc === '0.563' ? 'kpi-delta down' : 'kpi-delta up';
        }
        if (kpiPerfTitle) kpiPerfTitle.textContent = bench.title;
        if (kpiPerfSub)   kpiPerfSub.textContent   = bench.sub;
        if (kpiPerfTag)   kpiPerfTag.textContent   = bench.tag;

        // Highlight active row in CWC leaderboard
        if (cwcRankList) {
            cwcRankList.querySelectorAll('.rk-row[data-stream]').forEach(row => {
                row.classList.toggle('active-stream', row.dataset.stream === streamName);
            });
        }
    }

    function handleMessage(msg) {
        if (msg.type === "INIT_HANDSHAKE" || msg.type === "STATUS_UPDATE") {
            if (msg.stream) currentStreamName = msg.stream;
            if (msg.status) {
                currentStatus = msg.status;
                if (btnPlay) btnPlay.classList.toggle('active-playing', currentStatus === "PLAYING");
                if (heroStatusText) heroStatusText.textContent = currentStatus;
            }
            if (msg.speed) currentSpeed = msg.speed;

            if (msg.station_name && msg.river_name) {
                const sub = msg.basin_name
                    ? `${msg.station_name} · ${msg.river_name} Basin`
                    : `${msg.station_name} · ${msg.river_name}`;
                if (headerStationSub) headerStationSub.textContent = sub;
                if (hydroTitle) hydroTitle.textContent = `River Stage Over Time · ${msg.station_name} (${msg.river_name})`;
            }
            if (msg.tau_p99) {
                tauThreshold = msg.tau_p99;
                if (tauVal)    tauVal.textContent    = tauThreshold.toFixed(6);
                if (tauP99Lbl) tauP99Lbl.textContent = tauThreshold.toFixed(5);
            }
            if (hydroStreamLabel && currentStreamName) {
                const selOpt = streamSelect ? Array.from(streamSelect.options).find(o => o.value === currentStreamName) : null;
                const cleanLbl = (selOpt ? selOpt.text : currentStreamName).replace(/^(CAMELS:|CWC:)\s*/i, '');
                hydroStreamLabel.textContent = cleanLbl.toUpperCase();
            }
            if (streamSelect && msg.stream && streamSelect.value !== msg.stream) {
                streamSelect.value = msg.stream;
            }
            updateBenchmarkKPI(currentStreamName);

            if (msg.type === "STATUS_UPDATE") return;
        }

        if (msg.type === "INIT_HANDSHAKE" || msg.type === "TELEMETRY_FRAME") {
            const m   = msg.metrics;
            const obs = msg.obs;
            if (!m) return;

            if (obs) {
                if (obs.stream_name) currentStreamName = obs.stream_name;
                if (obs.status) {
                    currentStatus = obs.status;
                    if (btnPlay) btnPlay.classList.toggle('active-playing', currentStatus === "PLAYING");
                    if (heroStatusText) heroStatusText.textContent = currentStatus;
                }
                if (obs.speed) currentSpeed = obs.speed;
            }

            const now = performance.now();
            if (lastFrameArrival > 0) {
                const dt = now - lastFrameArrival;
                if (dt > 30 && dt < 2000) {
                    tickDurationMs = tickDurationMs * 0.65 + dt * 0.35;
                }
            } else {
                tickDurationMs = Math.max(80, 1000 / Math.max(0.5, currentSpeed));
            }
            lastFrameArrival = now;

            const prevActual = [...actualLevels];
            const prevRecon  = [...reconstructedLevels];
            const prevSpark  = [...anomalyHistory];

            currentStage        = m.water_level;
            currentRoc          = m.rate_of_change;
            currentMse          = m.mse;
            currentAnomalyIndex = m.anomaly_index;
            currentWarningLevel = m.warning_level;
            tauThreshold        = m.tau_threshold || tauThreshold;

            const newAct = (m.recent_actual && m.recent_actual.length === 48)
                ? m.recent_actual
                : [...prevActual.slice(1), currentStage];
            const newRec = (m.recent_reconstructed && m.recent_reconstructed.length === 48)
                ? m.recent_reconstructed
                : [...prevRecon.slice(1), m.reconstructed_level ?? currentStage];

            const isShift = msg.type === "TELEMETRY_FRAME" && arraysShiftedByOne(prevActual, newAct);

            actualLevels        = newAct;
            reconstructedLevels = newRec;

            if (isShift) {
                extActual = [prevActual[0], ...newAct];
                extRecon  = [prevRecon[0], ...newRec];
                slideActive = true;
                slideStartTime = now;

                sparkExt = [...prevSpark, currentAnomalyIndex];
                sparkSlideActive = true;
            } else {
                extActual = [...newAct];
                extRecon  = [...newRec];
                slideActive = false;
                sparkSlideActive = false;
            }

            anomalyHistory.push(currentAnomalyIndex);
            if (anomalyHistory.length > 40) anomalyHistory.shift();
            if (!sparkSlideActive) sparkExt = [...anomalyHistory];

            // Align raw squared stage error proportionally to normalized window MSE
            const rawSq = actualLevels.map((act, i) => {
                const rec = reconstructedLevels[i] ?? act;
                return Math.pow(act - rec, 2);
            });
            const rawMean = rawSq.reduce((a, b) => a + b, 0) / Math.max(1, rawSq.length);
            if (rawMean > 1e-9 && currentMse > 0) {
                const scaleFactor = currentMse / rawMean;
                targetSpectrum = rawSq.map(v => v * scaleFactor);
            } else {
                targetSpectrum = new Array(48).fill(currentMse);
            }

            if (!isShift) {
                smoothSpectrum = [...targetSpectrum];
            }

            computeTargetYRange();
            if (!isShift) {
                smoothMinY = targetMinY;
                smoothMaxY = targetMaxY;
            }

            updateUI(m, obs);
        } else if (msg.type === "FAULT_INJECTED") {
            appendLog(`Fault injected: ${(msg.fault_type || '').toUpperCase()}`, "warn");
        }
    }

    function updateUI(m, obs) {
        // KPI 1: Stage & Rate of Change
        if (gaugeNum) gaugeNum.innerHTML = `${currentStage.toFixed(2)}<span class="kpi-unit"> m</span>`;
        if (heroStageBig) heroStageBig.textContent = `${currentStage.toFixed(2)} m`;

        if (gaugeRoc) {
            const sign = currentRoc >= 0 ? '+' : '';
            const arrow = currentRoc >= 0 ? '▲' : '▼';
            gaugeRoc.textContent = `${arrow} ${sign}${currentRoc.toFixed(2)} m/h`;
            if (Math.abs(currentRoc) > 0.15) {
                gaugeRoc.className = currentRoc > 0 ? "kpi-delta down" : "kpi-delta up";
            } else {
                gaugeRoc.className = "kpi-delta neutral";
            }
        }

        const scaleMin = currentStreamName.startsWith('cwc_') ? targetMinY : 0.0;
        const scaleMax = currentStreamName.startsWith('cwc_') ? targetMaxY : 2.5;
        if (kpiStageRange) kpiStageRange.textContent = `Scale ${scaleMin.toFixed(1)}–${scaleMax.toFixed(1)} m`;

        const actMean = actualLevels.reduce((a, b) => a + b, 0) / Math.max(1, actualLevels.length);
        const actPeak = Math.max(...actualLevels);
        if (kpiStageMean) kpiStageMean.textContent = `Mean ${actMean.toFixed(2)} m`;
        if (heroPeakVal)  heroPeakVal.textContent  = `${actPeak.toFixed(2)} m`;

        if (gaugeMinLbl) gaugeMinLbl.textContent = `${scaleMin.toFixed(1)}`;
        if (gaugeMaxLbl) gaugeMaxLbl.textContent = `${scaleMax.toFixed(1)}m`;

        if (gaugeFill) {
            const span = Math.max(0.5, scaleMax - scaleMin);
            const pct = Math.min(100, Math.max(4, ((currentStage - scaleMin) / span) * 100));
            gaugeFill.style.width = `${pct.toFixed(1)}%`;
            if (currentWarningLevel === "CRITICAL") {
                gaugeFill.style.background = "linear-gradient(90deg, #be123c, #f43f5e)";
            } else if (currentWarningLevel === "HIGH" || currentWarningLevel === "MODERATE") {
                gaugeFill.style.background = "linear-gradient(90deg, #d97706, #f59e0b)";
            } else {
                gaugeFill.style.background = "linear-gradient(90deg, #2b7bba, #38bdf8)";
            }
        }

        // KPI 2: MSE & Tau
        if (mseVal)    mseVal.textContent    = currentMse.toFixed(6);
        if (tauVal)    tauVal.textContent    = tauThreshold.toFixed(6);
        if (tauP99Lbl) tauP99Lbl.textContent = tauThreshold.toFixed(5);
        if (ratioVal)  ratioVal.textContent  = `${(currentMse / (tauThreshold || 0.0023615)).toFixed(2)}× τ`;

        // KPI 3: Anomaly Index
        if (anomalyNum) {
            anomalyNum.textContent = currentAnomalyIndex.toFixed(3);
            anomalyNum.style.color = currentAnomalyIndex > 0.5 ? "#e11d48" : (currentAnomalyIndex > 0.3 ? "#d97706" : "#1e3a5f");
        }
        if (kpiAnomPct) {
            kpiAnomPct.textContent = currentAnomalyIndex >= 0.5 ? "Score ≥ 0.50" : "Score < 0.50";
            kpiAnomPct.className = currentAnomalyIndex >= 0.5 ? "kpi-delta down" : "kpi-delta neutral";
        }
        if (anomalyBar) {
            anomalyBar.style.width = `${Math.min(100, Math.max(2, currentAnomalyIndex * 100)).toFixed(1)}%`;
            anomalyBar.className = currentAnomalyIndex >= 0.75 ? "kpi-bar-fill crit"
                                 : (currentAnomalyIndex >= 0.50 ? "kpi-bar-fill warn" : "kpi-bar-fill");
        }
        if (tauMarker) tauMarker.style.left = "50%";

        if (warningBadge && warnTxt) {
            warnTxt.textContent = currentWarningLevel;
            warningBadge.className = `warning-badge level-${currentWarningLevel.toLowerCase()}`;
        }

        // Hero Weather/River SVG tint feedback
        if (heroWeatherIcon) {
            heroWeatherIcon.style.filter = currentWarningLevel === "CRITICAL"
                ? "drop-shadow(0 0 6px rgba(244,63,94,0.45))"
                : "none";
        }

        if (aiDiagnosisText && m.ai_diagnosis) {
            aiDiagnosisText.textContent = m.ai_diagnosis;
            aiDiagnosisText.title = m.ai_diagnosis;
        }

        if (obs) {
            const pct = obs.progress_pct || 0;
            if (hydroProgress)   hydroProgress.style.width   = `${pct}%`;
            if (heroProgressPct) heroProgressPct.textContent = `${pct.toFixed(1)}%`;
            if (hydroTs)         hydroTs.textContent         = obs.timestamp ? `${obs.timestamp}` : `48/48h context`;
            if (footerUpdateTxt) footerUpdateTxt.textContent = `⏱ LSTM-AE W=48 · ${obs.stream_name || currentStreamName} · ${obs.timestamp || 'Live'} (${pct.toFixed(1)}%)`;
        }

        const isAlert = m.is_alert || currentWarningLevel === "CRITICAL" || currentWarningLevel === "HIGH";
        if (isAlert && !lastAlertState) {
            triggerAlert(m, obs);
            appendLog(`Anomaly detected · Index ${m.anomaly_index.toFixed(3)} · MSE ${m.mse.toFixed(6)}`, "alert");
        } else if (!isAlert && lastAlertState) {
            dismissAlert();
            appendLog("Telemetry returned below τ threshold", "ok");
        }
        lastAlertState = isAlert;

        if (obs && obs.index % 15 === 0) {
            appendLog(`Step ${obs.index}: Stage=${currentStage.toFixed(2)}m · MSE=${currentMse.toFixed(6)}`, "ok");
        }
    }

    function triggerAlert(m, obs) {
        if (!alertBanner) return;
        const fault = (obs && obs.injected_fault) ? `[${obs.injected_fault}]` : "HYDROLOGICAL ANOMALY";
        if (alertTitle) alertTitle.textContent = `${fault} DETECTED`;
        if (alertDesc)  alertDesc.textContent  = `Window MSE (${m.mse.toFixed(6)}) exceeded τ (${tauThreshold.toFixed(6)})`;
        alertBanner.classList.add('visible');
    }

    function dismissAlert() {
        if (alertBanner) alertBanner.classList.remove('visible');
    }
    if (alertAck) alertAck.addEventListener('click', dismissAlert);

    function appendLog(msg, status = "ok") {
        if (!logList) return;
        logCounter++;
        const row = document.createElement('div');
        row.className = 'log-row';
        const tStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        row.innerHTML = `<span class="log-t">${tStr}</span><span class="log-s ${status}">${status.toUpperCase()}</span><span class="log-m"></span>`;
        row.querySelector('.log-m').textContent = msg;
        logList.appendChild(row);
        if (logList.children.length > 60) logList.removeChild(logList.firstElementChild);
        if (logCount)  logCount.textContent = `${String(logCounter).padStart(4, '0')} ENTRIES`;
        if (logScroll) logScroll.scrollTop = logScroll.scrollHeight;
    }

    // ─────────────────────────────────────────────────────────────
    // 10. CONTROLS (PLAY / PAUSE / STEP / RESET / SPEED / STREAM)
    // ─────────────────────────────────────────────────────────────
    function doReset() {
        currentStatus = "STOPPED";
        if (btnPlay) btnPlay.classList.remove('active-playing');
        if (heroStatusText) heroStatusText.textContent = "STOPPED";
        lastFrameArrival = 0;
        slideActive = false;
        sparkSlideActive = false;
        sendCmd({ action: 'reset' });
        appendLog("Stream reset to index 0", "ok");
    }

    function doStep() {
        currentStatus = "PAUSED";
        if (btnPlay) btnPlay.classList.remove('active-playing');
        if (heroStatusText) heroStatusText.textContent = "PAUSED";
        sendCmd({ action: 'step' });
    }

    if (btnPlay) {
        btnPlay.addEventListener('click', () => {
            currentStatus = "PLAYING";
            btnPlay.classList.add('active-playing');
            if (heroStatusText) heroStatusText.textContent = "PLAYING";
            tickDurationMs = Math.max(80, 1000 / Math.max(0.5, currentSpeed));
            sendCmd({ action: 'start' });
        });
    }

    if (btnPause) {
        btnPause.addEventListener('click', () => {
            currentStatus = "PAUSED";
            if (btnPlay) btnPlay.classList.remove('active-playing');
            if (heroStatusText) heroStatusText.textContent = "PAUSED";
            sendCmd({ action: 'pause' });
        });
    }

    if (btnStep)  btnStep.addEventListener('click', doStep);
    if (btnReset) btnReset.addEventListener('click', doReset);
    if (footStep)  footStep.addEventListener('click', doStep);
    if (footReset) footReset.addEventListener('click', doReset);
    if (footTrain) {
        footTrain.addEventListener('click', () => activateBotPane('train'));
    }

    speedPills.forEach(pill => {
        pill.addEventListener('click', () => {
            const spd = parseFloat(pill.getAttribute('data-speed') || "1");
            currentSpeed = spd;
            tickDurationMs = Math.max(60, 1000 / spd);
            speedPills.forEach(p => p.classList.toggle('active', p === pill));
            sendCmd({ action: 'set_speed', speed: spd });
            appendLog(`Playback speed set to ${spd}×`, "ok");
        });
    });

    function switchStream(stream) {
        lastFrameArrival = 0;
        slideActive = false;
        sparkSlideActive = false;
        if (streamSelect && streamSelect.value !== stream) {
            streamSelect.value = stream;
        }
        sendCmd({ action: 'set_stream', stream });
        const selOpt = streamSelect ? Array.from(streamSelect.options).find(o => o.value === stream) : null;
        const selText = selOpt ? selOpt.text : stream;
        if (hydroStreamLabel) {
            hydroStreamLabel.textContent = selText.replace(/^(CAMELS:|CWC:)\s*/i, '').toUpperCase();
        }
        updateBenchmarkKPI(stream);
        appendLog(`Switched stream → ${selText}`, "ok");
    }

    if (streamSelect) {
        streamSelect.addEventListener('change', (e) => {
            switchStream(e.target.value);
        });
    }

    if (cwcRankList) {
        cwcRankList.querySelectorAll('.rk-row[data-stream]').forEach(row => {
            row.addEventListener('click', () => {
                const stream = row.dataset.stream;
                if (stream) switchStream(stream);
            });
        });
    }

    document.querySelectorAll('.inj-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const faultType = btn.getAttribute('data-fault');
            sendCmd({ action: 'inject', fault_type: faultType });
            btn.classList.add('active');
            setTimeout(() => { btn.classList.remove('active'); }, 450);
        });
    });

    // ─────────────────────────────────────────────────────────────
    // 11. BOOT
    // ─────────────────────────────────────────────────────────────
    if (window.ResizeObserver) {
        const ro = new ResizeObserver(() => {
            if (activeBotPane === 'train') drawTrainingCanvas();
            if (activeBotPane === 'arch')  drawArchitectureCanvas();
        });
        [hydroCanvas, spectrumCanvas, anomalySparkCanvas, donutCanvas, roseCanvas, trainingCanvas, archCanvas].forEach(c => {
            if (c && c.parentElement) ro.observe(c.parentElement);
        });
    }

    computeTargetYRange();
    smoothMinY = targetMinY;
    smoothMaxY = targetMaxY;
    updateBenchmarkKPI(currentStreamName);
    connectWebSocket();
    requestAnimationFrame(animationLoop);
});
