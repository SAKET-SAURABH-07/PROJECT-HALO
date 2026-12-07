/**
 * PROJECT HALO — Real-Time Telemetry & Scientific Observatory Dashboard
 * ======================================================================
 * Renders actual project data, real LSTM-AE model architecture, 50-epoch
 * training history from checkpoints, Phase 2 ablation comparisons,
 * real-time inference telemetries, and interactive tooltips explaining
 * what every graphic shows and what it is for.
 */

document.addEventListener('DOMContentLoaded', () => {

    // ─────────────────────────────────────────────────────────────
    // 1. REAL PROJECT DATA ARRAYS (DIRECTLY FROM TRAINED CHECKPOINTS)
    // ─────────────────────────────────────────────────────────────

    // 50 Epochs History from checkpoints/W48/checkpoint_best.pt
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

    const W48_LR = [
        0.001000, 0.000999, 0.000996, 0.000991, 0.000984, 0.000976, 0.000965, 0.000953, 0.000939, 0.000923,
        0.000905, 0.000886, 0.000866, 0.000844, 0.000821, 0.000796, 0.000770, 0.000743, 0.000716, 0.000687,
        0.000658, 0.000628, 0.000598, 0.000567, 0.000536, 0.000505, 0.000474, 0.000443, 0.000412, 0.000382,
        0.000352, 0.000323, 0.000294, 0.000267, 0.000240, 0.000214, 0.000189, 0.000166, 0.000144, 0.000124,
        0.000105, 0.000087, 0.000071, 0.000057, 0.000045, 0.000034, 0.000026, 0.000019, 0.000014, 0.000011
    ];

    // Phase 2 Ablation Study Data (reports/phase2/ablation_comparison_table.csv)
    const ABLATIONS = [
        { name: "HALO (W48)", headline: 1.000, hard: 0.805, recall: 0.846 },
        { name: "W24_full",   headline: 0.995, hard: 0.863, recall: 0.923 },
        { name: "Level-Only", headline: 1.000, hard: 0.623, recall: 0.846 },
        { name: "Latent-16",  headline: 1.000, hard: 0.796, recall: 0.846 },
        { name: "Latent-64",  headline: 1.000, hard: 0.814, recall: 0.885 }
    ];

    // ─────────────────────────────────────────────────────────────
    // 2. DOM ELEMENT REFERENCES
    // ─────────────────────────────────────────────────────────────
    const hydroCanvas = document.getElementById('hydroCanvas');
    const archCanvas = document.getElementById('archCanvas');
    const trainingCanvas = document.getElementById('trainingCanvas');
    const ablationCanvas = document.getElementById('ablationCanvas');
    const anomalySparkCanvas = document.getElementById('anomalySparkCanvas');
    const spectrumCanvas = document.getElementById('spectrumCanvas');
    const tauCanvas = document.getElementById('tauCanvas');

    const gaugeNum = document.getElementById('gauge-num');
    const gaugeRoc = document.getElementById('gauge-roc');
    const gaugeFill = document.getElementById('gauge-fill');
    
    const anomalyNum = document.getElementById('anomaly-num');
    const anomalyBar = document.getElementById('anomaly-bar');
    const warningBadge = document.getElementById('warning-badge');
    const warnTxt = document.getElementById('warn-txt');
    const mseVal = document.getElementById('mse-val');
    const tauVal = document.getElementById('tau-val');
    const ratioVal = document.getElementById('ratio-val');

    const hydroProgress = document.getElementById('hydro-progress');
    const hydroTs = document.getElementById('hydro-ts');
    const hydroStreamLabel = document.getElementById('hydro-stream-label');

    const connBadge = document.getElementById('conn-badge');
    const liveDot = document.getElementById('live-dot');
    const connLabel = document.getElementById('conn-label');

    const logList = document.getElementById('log-list');
    const logScroll = document.getElementById('log-scroll');
    const logCount = document.getElementById('log-count');

    const alertBanner = document.getElementById('alert-banner');
    const alertTitle = document.getElementById('alert-title');
    const alertDesc = document.getElementById('alert-desc');
    const alertAck = document.getElementById('alert-ack');

    const btnPlay = document.getElementById('btn-play');
    const btnPause = document.getElementById('btn-pause');
    const btnReset = document.getElementById('btn-reset');
    const streamSelect = document.getElementById('stream-select');
    const tooltipBox = document.getElementById('tooltip-box');

    // ─────────────────────────────────────────────────────────────
    // 3. APPLICATION STATE
    // ─────────────────────────────────────────────────────────────
    let ws = null;
    let wsConnected = false;
    let actualLevels = new Array(48).fill(0.36);
    let reconstructedLevels = new Array(48).fill(0.36);
    let anomalyHistory = new Array(40).fill(0.024);
    let errorSpectrum = new Array(48).fill(0.00004);

    let currentStage = 0.36;
    let currentRoc = 0.0;
    let currentMse = 0.000042;
    let currentAnomalyIndex = 0.024;
    let currentWarningLevel = "NORMAL";
    let tauThreshold = 0.0023615;
    let currentStreamName = "event";
    let gaugeScaleMin = 0.0;
    let gaugeScaleMax = 2.5;
    let logCounter = 4;
    let lastAlertState = false;

    // ─────────────────────────────────────────────────────────────
    // 4. INTERACTIVE INFO TOOLTIP SYSTEM ("i" BUTTONS)
    // ─────────────────────────────────────────────────────────────
    const infoButtons = document.querySelectorAll('.i-btn');
    infoButtons.forEach(btn => {
        btn.addEventListener('mouseenter', (e) => {
            const tipText = btn.getAttribute('data-tooltip');
            if (!tipText) return;
            tooltipBox.textContent = tipText;
            tooltipBox.style.display = 'block';
            
            const rect = btn.getBoundingClientRect();
            let top = rect.bottom + 8;
            let left = rect.left - 120;
            
            // Boundary clamping
            if (left < 10) left = 10;
            if (left + 310 > window.innerWidth) left = window.innerWidth - 320;
            if (top + 100 > window.innerHeight) top = rect.top - 90;

            tooltipBox.style.top = `${top}px`;
            tooltipBox.style.left = `${left}px`;
        });

        btn.addEventListener('mouseleave', () => {
            tooltipBox.style.display = 'none';
        });

        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const tipText = btn.getAttribute('data-tooltip');
            if (tooltipBox.style.display === 'block') {
                tooltipBox.style.display = 'none';
            } else {
                tooltipBox.textContent = tipText;
                tooltipBox.style.display = 'block';
                const rect = btn.getBoundingClientRect();
                tooltipBox.style.top = `${rect.bottom + 8}px`;
                tooltipBox.style.left = `${Math.max(10, rect.left - 120)}px`;
            }
        });
    });

    document.addEventListener('click', () => {
        if (tooltipBox) tooltipBox.style.display = 'none';
    });

    // ─────────────────────────────────────────────────────────────
    // 5. GRAPHIC 1: MODEL ARCHITECTURE VISUALIZATION (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function drawArchitectureCanvas() {
        if (!archCanvas) return;
        const ctx = archCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = archCanvas.parentElement.getBoundingClientRect();
        archCanvas.width = (rect.width - 28) * dpr;
        archCanvas.height = 200 * dpr;
        ctx.scale(dpr, dpr);

        const w = archCanvas.width / dpr;
        const h = archCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        // Architecture Pipeline Nodes
        const nodes = [
            { name: "INPUT", sub: "48 × 2", w: 42, color: "#94a3b8" },
            { name: "ENC LSTM1", sub: "64 units", w: 56, color: "#00f0ff" },
            { name: "ENC LSTM2", sub: "32 units", w: 56, color: "#00f0ff" },
            { name: "LATENT Z", sub: "32-dim", w: 52, color: "#fbbf24", isBottleneck: true },
            { name: "DEC LSTM1", sub: "32 units", w: 56, color: "#38bdf8" },
            { name: "DEC LSTM2", sub: "64 units", w: 56, color: "#38bdf8" },
            { name: "LINEAR", sub: "48 × 2", w: 44, color: "#22c55e" }
        ];

        const totalNodeW = nodes.reduce((a, b) => a + b.w, 0);
        const gap = (w - 20 - totalNodeW) / (nodes.length - 1);
        let curX = 10;
        const centerY = h / 2 - 10;

        // Draw Interconnecting Flow Lines
        ctx.beginPath();
        ctx.strokeStyle = "rgba(0, 240, 255, 0.25)";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.moveTo(10, centerY);
        ctx.lineTo(w - 10, centerY);
        ctx.stroke();
        ctx.setLineDash([]);

        // Draw Layer Boxes
        nodes.forEach((n, idx) => {
            const boxH = n.isBottleneck ? 70 : 54;
            const boxY = centerY - boxH / 2;

            // Gradient Box Fill
            const grad = ctx.createLinearGradient(curX, boxY, curX, boxY + boxH);
            grad.addColorStop(0, "rgba(255,255,255,0.08)");
            grad.addColorStop(1, "rgba(0,0,0,0.6)");

            ctx.fillStyle = grad;
            ctx.strokeStyle = n.color;
            ctx.lineWidth = n.isBottleneck ? 2 : 1;
            
            // Rounded rect
            ctx.beginPath();
            ctx.roundRect(curX, boxY, n.w, boxH, 4);
            ctx.fill();
            ctx.stroke();

            if (n.isBottleneck) {
                ctx.shadowColor = "#fbbf24";
                ctx.shadowBlur = 8;
                ctx.stroke();
                ctx.shadowBlur = 0;
            }

            // Layer Labels
            ctx.fillStyle = "#ffffff";
            ctx.font = "bold 9px 'JetBrains Mono', monospace";
            ctx.textAlign = "center";
            ctx.fillText(n.name, curX + n.w / 2, boxY + 20);

            ctx.fillStyle = n.color;
            ctx.font = "8px 'JetBrains Mono', monospace";
            ctx.fillText(n.sub, curX + n.w / 2, boxY + 34);

            if (n.isBottleneck) {
                ctx.fillStyle = "rgba(251,191,36,0.8)";
                ctx.font = "7px 'JetBrains Mono', monospace";
                ctx.fillText("BOTTLENECK", curX + n.w / 2, boxY + 50);
            }

            curX += n.w + gap;
        });

        // Bottom Architecture Footer Labels
        ctx.fillStyle = "rgba(241,245,249,0.5)";
        ctx.font = "10px 'Rajdhani', sans-serif";
        ctx.textAlign = "left";
        ctx.fillText("PARAMETER COUNT: 63,618 WEIGHTS · LOSS: MASKED MSE ON VALID SAMPLES", 10, h - 14);

        ctx.textAlign = "right";
        ctx.fillStyle = "#00f0ff";
        ctx.fillText("NORMAL RANGE: τp99 = 0.002362", w - 10, h - 14);
    }

    // ─────────────────────────────────────────────────────────────
    // 6. GRAPHIC 2: 50-EPOCH TRAINING HISTORY (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function drawTrainingCanvas() {
        if (!trainingCanvas) return;
        const ctx = trainingCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = trainingCanvas.parentElement.getBoundingClientRect();
        trainingCanvas.width = (rect.width - 28) * dpr;
        trainingCanvas.height = 160 * dpr;
        ctx.scale(dpr, dpr);

        const w = trainingCanvas.width / dpr;
        const h = trainingCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        const padLeft = 35;
        const padRight = 10;
        const padTop = 15;
        const padBottom = 22;
        const plotW = w - padLeft - padRight;
        const plotH = h - padTop - padBottom;

        // Logarithmic / Scaled Loss mapping (min=0.0001, max=0.04)
        const minLoss = 0.00008;
        const maxLoss = 0.035;
        const toY = (val) => {
            const norm = (Math.log10(val) - Math.log10(minLoss)) / (Math.log10(maxLoss) - Math.log10(minLoss));
            return padTop + (1 - Math.max(0, Math.min(1, norm))) * plotH;
        };

        // Grid lines
        ctx.strokeStyle = "rgba(255,255,255,0.05)";
        ctx.lineWidth = 1;
        [0.0001, 0.001, 0.01].forEach(tick => {
            const y = toY(tick);
            ctx.beginPath();
            ctx.moveTo(padLeft, y);
            ctx.lineTo(w - padRight, y);
            ctx.stroke();

            ctx.fillStyle = "rgba(241,245,249,0.3)";
            ctx.font = "8px 'JetBrains Mono', monospace";
            ctx.textAlign = "right";
            ctx.fillText(tick.toString(), padLeft - 4, y + 3);
        });

        // 1. Train Loss Line (Cyan)
        ctx.beginPath();
        W48_TRAIN_LOSS.forEach((v, i) => {
            const x = padLeft + (i / 49) * plotW;
            const y = toY(v);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = "#00f0ff";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // 2. Val Loss Line (Amber)
        ctx.beginPath();
        W48_VAL_LOSS.forEach((v, i) => {
            const x = padLeft + (i / 49) * plotW;
            const y = toY(v);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.6;
        ctx.stroke();

        // 3. Mark Best Epoch (Epoch 50, val_loss = 0.000144)
        const bestX = padLeft + plotW;
        const bestY = toY(0.000144);
        ctx.beginPath();
        ctx.arc(bestX, bestY, 3.5, 0, Math.PI * 2);
        ctx.fillStyle = "#fbbf24";
        ctx.shadowColor = "#fbbf24";
        ctx.shadowBlur = 8;
        ctx.fill();
        ctx.shadowBlur = 0;

        // X-Axis Epoch Labels
        ctx.fillStyle = "rgba(241,245,249,0.35)";
        ctx.font = "8px 'JetBrains Mono', monospace";
        ctx.textAlign = "center";
        [0, 10, 20, 30, 40, 49].forEach(ep => {
            const x = padLeft + (ep / 49) * plotW;
            ctx.fillText(`Ep ${ep + 1}`, x, h - 6);
        });
    }

    // ─────────────────────────────────────────────────────────────
    // 7. GRAPHIC 3: ABLATION STUDY COMPARISON (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function drawAblationCanvas() {
        if (!ablationCanvas) return;
        const ctx = ablationCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = ablationCanvas.parentElement.getBoundingClientRect();
        ablationCanvas.width = (rect.width - 28) * dpr;
        ablationCanvas.height = 160 * dpr;
        ctx.scale(dpr, dpr);

        const w = ablationCanvas.width / dpr;
        const h = ablationCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        const padLeft = 70;
        const padRight = 35;
        const padTop = 15;
        const padBottom = 20;
        const rowH = (h - padTop - padBottom) / ABLATIONS.length;

        ABLATIONS.forEach((item, idx) => {
            const y = padTop + idx * rowH;

            // Model Name
            ctx.fillStyle = idx === 0 ? "#00f0ff" : "rgba(241,245,249,0.7)";
            ctx.font = idx === 0 ? "bold 10px 'JetBrains Mono'" : "9px 'JetBrains Mono'";
            ctx.textAlign = "right";
            ctx.fillText(item.name, padLeft - 8, y + rowH * 0.6);

            const maxBarW = w - padLeft - padRight;

            // Background Bar Track
            ctx.fillStyle = "rgba(255,255,255,0.04)";
            ctx.fillRect(padLeft, y + 4, maxBarW, rowH - 8);

            // Headline Set Bar (Cyan)
            const headW = maxBarW * (item.headline - 0.4) / 0.6; // scale 0.40 -> 1.00
            ctx.fillStyle = idx === 0 ? "#00f0ff" : "rgba(0,240,255,0.7)";
            ctx.fillRect(padLeft, y + 5, Math.max(2, headW), (rowH - 10) / 2);

            // Hard Set Bar (Amber)
            const hardW = maxBarW * (item.hard - 0.4) / 0.6;
            ctx.fillStyle = idx === 0 ? "#fbbf24" : "rgba(251,191,36,0.6)";
            ctx.fillRect(padLeft, y + 5 + (rowH - 10) / 2, Math.max(2, hardW), (rowH - 10) / 2);

            // Value text
            ctx.fillStyle = "#ffffff";
            ctx.font = "8px 'JetBrains Mono'";
            ctx.textAlign = "left";
            ctx.fillText(`${item.headline.toFixed(3)} / ${item.hard.toFixed(3)}`, padLeft + maxBarW + 4, y + rowH * 0.65);
        });

        // Legend at bottom
        ctx.fillStyle = "#00f0ff";
        ctx.fillRect(padLeft, h - 10, 10, 3);
        ctx.fillStyle = "rgba(241,245,249,0.5)";
        ctx.font = "8px 'Rajdhani'";
        ctx.textAlign = "left";
        ctx.fillText("HEADLINE AUROC", padLeft + 14, h - 7);

        ctx.fillStyle = "#fbbf24";
        ctx.fillRect(padLeft + 100, h - 10, 10, 3);
        ctx.fillStyle = "rgba(241,245,249,0.5)";
        ctx.fillText("HARD SET AUROC", padLeft + 114, h - 7);
    }

    // ─────────────────────────────────────────────────────────────
    // 8. GRAPHIC 4: THRESHOLD CALIBRATION TAU SWEEP (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function drawTauCanvas() {
        if (!tauCanvas) return;
        const ctx = tauCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = tauCanvas.parentElement.getBoundingClientRect();
        tauCanvas.width = (rect.width - 28) * dpr;
        tauCanvas.height = 100 * dpr;
        ctx.scale(dpr, dpr);

        const w = tauCanvas.width / dpr;
        const h = tauCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        // Distribution of Validation Normal Residuals
        ctx.beginPath();
        ctx.strokeStyle = "rgba(0,240,255,0.4)";
        ctx.lineWidth = 1.5;
        ctx.moveTo(10, h - 15);

        // Skewed normal residual density
        for (let x = 10; x <= w - 10; x += 3) {
            const t = (x - 10) / (w - 20);
            const y = (h - 15) - Math.exp(-Math.pow(t * 3.5 - 0.4, 2) / 0.3) * (h - 30);
            ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Active p99 threshold marker
        const p99X = 10 + (w - 20) * 0.68;
        ctx.beginPath();
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "#00f0ff";
        ctx.lineWidth = 1.8;
        ctx.moveTo(p99X, 10);
        ctx.lineTo(p99X, h - 15);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = "#00f0ff";
        ctx.font = "bold 9px 'JetBrains Mono'";
        ctx.textAlign = "center";
        ctx.fillText("τ p99 (0.002362)", p99X, 18);
        ctx.fillText("ACTIVE", p99X, 28);
    }

    // ─────────────────────────────────────────────────────────────
    // 9. GRAPHIC 5: LIVE DYNAMIC HYDROGRAPH & RECONSTRUCTION (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function initHydroCanvas() {
        if (!hydroCanvas) return;
        const ctx = hydroCanvas.getContext('2d');

        function resize() {
            const rect = hydroCanvas.parentElement.getBoundingClientRect();
            const dpr = window.devicePixelRatio || 1;
            hydroCanvas.width = (rect.width - 40) * dpr;
            hydroCanvas.height = 220 * dpr;
            ctx.scale(dpr, dpr);
        }
        resize();
        window.addEventListener('resize', resize);

        function render() {
            const dpr = window.devicePixelRatio || 1;
            const w = hydroCanvas.width / dpr;
            const h = hydroCanvas.height / dpr;
            ctx.clearRect(0, 0, w, h);

            const padLeft = 10;
            const padRight = 10;
            const padTop = 15;
            const padBottom = 20;
            const plotW = w - padLeft - padRight;
            const plotH = h - padTop - padBottom;
            let minY = 0.0;
            let maxY = 2.6;
            if (currentStreamName.startsWith('cwc_')) {
                const allVals = actualLevels.concat(reconstructedLevels).filter(v => Number.isFinite(v));
                if (allVals.length > 0) {
                    const lo = Math.min(...allVals);
                    const hi = Math.max(...allVals);
                    const span = Math.max(2.0, hi - lo);
                    minY = Math.max(0.0, Math.floor((lo - 0.15 * span) * 2) / 2);
                    maxY = Math.ceil((hi + 0.15 * span) * 2) / 2;
                    if (maxY - minY < 2.0) maxY = minY + 2.0;
                }
            }
            gaugeScaleMin = minY;
            gaugeScaleMax = currentStreamName.startsWith('cwc_') ? maxY : 2.5;

            const toY = (lvl) => padTop + (1.0 - Math.max(0, Math.min(1, (lvl - minY) / (maxY - minY)))) * plotH;
            const stepX = plotW / 47;

            // Update dynamic Y-axis labels
            const hydroYLabels = document.querySelectorAll('.hydro-y-labels span');
            if (hydroYLabels.length === 5) {
                if (!currentStreamName.startsWith('cwc_')) {
                    ['2.5', '1.9', '1.3', '0.7', '0.1'].forEach((t, i) => { hydroYLabels[i].textContent = t; });
                } else {
                    for (let i = 0; i < 5; i++) {
                        const v = maxY - (i / 4) * (maxY - minY);
                        hydroYLabels[i].textContent = v.toFixed(1);
                    }
                }
            }

            // Grid Lines
            ctx.strokeStyle = "rgba(255, 255, 255, 0.04)";
            ctx.lineWidth = 1;
            const gridSteps = 4;
            for (let g = 1; g <= gridSteps; g++) {
                const lvl = minY + (g / (gridSteps + 1)) * (maxY - minY);
                const y = toY(lvl);
                ctx.beginPath();
                ctx.moveTo(padLeft, y);
                ctx.lineTo(w - padRight, y);
                ctx.stroke();
            }

            // Area Gradient between actual and bottom
            const areaGrad = ctx.createLinearGradient(0, padTop, 0, h - padBottom);
            if (currentWarningLevel === "CRITICAL") {
                areaGrad.addColorStop(0, "rgba(255, 34, 85, 0.35)");
                areaGrad.addColorStop(1, "rgba(255, 34, 85, 0.0)");
            } else if (currentWarningLevel === "HIGH" || currentWarningLevel === "MODERATE") {
                areaGrad.addColorStop(0, "rgba(251, 191, 36, 0.28)");
                areaGrad.addColorStop(1, "rgba(251, 191, 36, 0.0)");
            } else {
                areaGrad.addColorStop(0, "rgba(0, 240, 255, 0.22)");
                areaGrad.addColorStop(1, "rgba(0, 240, 255, 0.0)");
            }

            // Draw Area
            ctx.beginPath();
            ctx.moveTo(padLeft, h - padBottom);
            actualLevels.forEach((lvl, idx) => {
                const x = padLeft + idx * stepX;
                const y = toY(lvl);
                ctx.lineTo(x, y);
            });
            ctx.lineTo(padLeft + 47 * stepX, h - padBottom);
            ctx.closePath();
            ctx.fillStyle = areaGrad;
            ctx.fill();

            // 1. Reconstructed Twin Trace (Amber dashed line from LSTM decoder)
            ctx.beginPath();
            ctx.setLineDash([4, 4]);
            reconstructedLevels.forEach((lvl, idx) => {
                const x = padLeft + idx * stepX;
                const y = toY(lvl);
                if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.strokeStyle = "rgba(251, 191, 36, 0.75)";
            ctx.lineWidth = 1.6;
            ctx.stroke();
            ctx.setLineDash([]);

            // 2. Actual Stage Line (Cyan or Red on alert)
            ctx.beginPath();
            actualLevels.forEach((lvl, idx) => {
                const x = padLeft + idx * stepX;
                const y = toY(lvl);
                if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.strokeStyle = currentWarningLevel === "CRITICAL" ? "#ff2255" : (currentWarningLevel === "HIGH" ? "#f97316" : "#00f0ff");
            ctx.lineWidth = 2.4;
            ctx.shadowColor = ctx.strokeStyle;
            ctx.shadowBlur = 8;
            ctx.stroke();
            ctx.shadowBlur = 0;

            // Current timestamp marker circle
            const lastX = padLeft + 47 * stepX;
            const lastY = toY(actualLevels[47] || currentStage);
            ctx.beginPath();
            ctx.arc(lastX, lastY, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = "#ffffff";
            ctx.shadowColor = "#00f0ff";
            ctx.shadowBlur = 10;
            ctx.fill();
            ctx.shadowBlur = 0;

            requestAnimationFrame(render);
        }
        render();
    }

    // ─────────────────────────────────────────────────────────────
    // 10. GRAPHIC 6: RESIDUAL SPECTRUM BARS & SPARKLINE (CANVAS)
    // ─────────────────────────────────────────────────────────────
    function drawSpectrumCanvas() {
        if (!spectrumCanvas) return;
        const ctx = spectrumCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = spectrumCanvas.parentElement.getBoundingClientRect();
        spectrumCanvas.width = (rect.width - 28) * dpr;
        spectrumCanvas.height = 100 * dpr;
        ctx.scale(dpr, dpr);

        const w = spectrumCanvas.width / dpr;
        const h = spectrumCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        const count = 48;
        const barW = (w - (count - 1) * 2) / count;
        const maxVal = Math.max(tauThreshold * 2.5, Math.max(...errorSpectrum) * 1.2);

        errorSpectrum.forEach((err, idx) => {
            const x = idx * (barW + 2);
            const barH = Math.max(3, (err / maxVal) * (h - 16));
            const y = h - 10 - barH;

            if (err >= tauThreshold) {
                ctx.fillStyle = "#ff2255";
            } else if (err >= tauThreshold * 0.5) {
                ctx.fillStyle = "#fbbf24";
            } else {
                ctx.fillStyle = "#00f0ff";
            }

            ctx.fillRect(x, y, barW, barH);
        });

        // Threshold dashed line
        const tauY = h - 10 - (tauThreshold / maxVal) * (h - 16);
        ctx.beginPath();
        ctx.setLineDash([2, 3]);
        ctx.strokeStyle = "rgba(251, 191, 36, 0.7)";
        ctx.lineWidth = 1;
        ctx.moveTo(0, tauY);
        ctx.lineTo(w, tauY);
        ctx.stroke();
        ctx.setLineDash([]);
    }

    function drawAnomalySparkCanvas() {
        if (!anomalySparkCanvas) return;
        const ctx = anomalySparkCanvas.getContext('2d');
        const dpr = window.devicePixelRatio || 1;
        const rect = anomalySparkCanvas.parentElement.getBoundingClientRect();
        anomalySparkCanvas.width = (rect.width - 28) * dpr;
        anomalySparkCanvas.height = 60 * dpr;
        ctx.scale(dpr, dpr);

        const w = anomalySparkCanvas.width / dpr;
        const h = anomalySparkCanvas.height / dpr;
        ctx.clearRect(0, 0, w, h);

        const n = anomalyHistory.length;
        const stepX = w / (n - 1);

        // Area Gradient
        ctx.beginPath();
        ctx.moveTo(0, h);
        anomalyHistory.forEach((v, idx) => {
            const x = idx * stepX;
            const y = h - v * (h - 8) - 4;
            ctx.lineTo(x, y);
        });
        ctx.lineTo(w, h);
        ctx.closePath();
        ctx.fillStyle = currentAnomalyIndex > 0.5 ? "rgba(255,34,85,0.25)" : "rgba(0,240,255,0.15)";
        ctx.fill();

        // Sparkline Line
        ctx.beginPath();
        anomalyHistory.forEach((v, idx) => {
            const x = idx * stepX;
            const y = h - v * (h - 8) - 4;
            if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.strokeStyle = currentAnomalyIndex > 0.5 ? "#ff2255" : "#00f0ff";
        ctx.lineWidth = 1.8;
        ctx.stroke();
    }

    // ─────────────────────────────────────────────────────────────
    // 11. WEBSOCKET TELEMETRY & LIVE STATE DISPATCH
    // ─────────────────────────────────────────────────────────────
    function connectWebSocket() {
        const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${proto}//${window.location.host}/ws/telemetry`;

        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            wsConnected = true;
            liveDot.className = "live-dot online";
            connLabel.textContent = "LIVE INFERENCE";
            connBadge.style.borderColor = "rgba(0,240,255,0.4)";
        };

        ws.onmessage = (e) => {
            try {
                const msg = JSON.parse(e.data);
                handleMessage(msg);
            } catch (err) {
                console.error("Payload error:", err);
            }
        };

        ws.onclose = () => {
            wsConnected = false;
            liveDot.className = "live-dot offline";
            connLabel.textContent = "OFFLINE (RETRY)";
            connBadge.style.borderColor = "rgba(255,34,85,0.4)";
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

    function handleMessage(msg) {
        if (msg.type === "INIT_HANDSHAKE" || msg.type === "STATUS_UPDATE") {
            if (msg.stream) currentStreamName = msg.stream;
            if (msg.station_name && msg.river_name) {
                const titleElem = document.querySelector('.panel-hydrograph .panel-title');
                if (titleElem) titleElem.textContent = `LIVE HYDROGRAPH · ${msg.station_name.toUpperCase()} (${msg.river_name.toUpperCase()})`;
            }
            if (msg.tau_p99) {
                tauThreshold = msg.tau_p99;
                if (tauVal) tauVal.textContent = tauThreshold.toFixed(6);
            }
            if (msg.type === "STATUS_UPDATE") {
                if (msg.stream && hydroStreamLabel) {
                    hydroStreamLabel.textContent = `REPLAY: ${msg.stream.toUpperCase()}`;
                }
                if (streamSelect && msg.stream && streamSelect.value !== msg.stream) {
                    streamSelect.value = msg.stream;
                }
                return;
            }
        }

        if (msg.type === "INIT_HANDSHAKE" || msg.type === "TELEMETRY_FRAME") {
            const metrics = msg.metrics;
            const obs = msg.obs;
            if (!metrics) return;
            if (obs && obs.stream_name) currentStreamName = obs.stream_name;

            currentStage = metrics.water_level;
            currentRoc = metrics.rate_of_change;
            currentMse = metrics.mse;
            currentAnomalyIndex = metrics.anomaly_index;
            currentWarningLevel = metrics.warning_level;
            tauThreshold = metrics.tau_threshold || tauThreshold;

            // Arrays
            if (metrics.recent_actual && metrics.recent_actual.length === 48) {
                actualLevels = metrics.recent_actual;
            }
            if (metrics.recent_reconstructed && metrics.recent_reconstructed.length === 48) {
                reconstructedLevels = metrics.recent_reconstructed;
            }

            anomalyHistory.push(currentAnomalyIndex);
            if (anomalyHistory.length > 40) anomalyHistory.shift();

            // Synthesize error spectrum from window residuals
            errorSpectrum = actualLevels.map((act, i) => {
                const rec = reconstructedLevels[i] || act;
                return Math.pow(act - rec, 2);
            });

            updateUI(metrics, obs);
        } else if (msg.type === "FAULT_INJECTED") {
            appendLog(`FAULT INJECTED: [${msg.fault_type.toUpperCase()}]`, "warn");
        }
    }

    function updateUI(m, obs) {
        // Digital Stage & Tube
        if (gaugeNum) gaugeNum.innerHTML = `${currentStage.toFixed(2)}<span class="gauge-unit">m</span>`;
        if (gaugeRoc) {
            const sign = currentRoc >= 0 ? '+' : '';
            gaugeRoc.textContent = `Δ ${sign}${currentRoc.toFixed(2)} m/h`;
            gaugeRoc.style.color = Math.abs(currentRoc) > 0.15 ? (currentRoc > 0 ? "#ff2255" : "#fbbf24") : "rgba(241,245,249,0.5)";
        }
        const gaugeMarks = document.querySelectorAll('.gauge-marks span');
        if (gaugeMarks.length === 6) {
            for (let i = 0; i < 6; i++) {
                const v = gaugeScaleMax - (i / 5) * (gaugeScaleMax - gaugeScaleMin);
                gaugeMarks[i].textContent = v.toFixed(1);
            }
        }
        if (gaugeFill) {
            const span = Math.max(0.5, gaugeScaleMax - gaugeScaleMin);
            const normLvl = (currentStage - gaugeScaleMin) / span;
            const pct = Math.min(96, Math.max(6, normLvl * 90 + 6));
            gaugeFill.style.height = `${pct}%`;
            if (currentWarningLevel === "CRITICAL") {
                gaugeFill.style.background = "linear-gradient(180deg, #fff 0%, #ff2255 50%, #880022 100%)";
            } else if (currentWarningLevel === "HIGH" || currentWarningLevel === "MODERATE") {
                gaugeFill.style.background = "linear-gradient(180deg, #fff 0%, #fbbf24 50%, #b45309 100%)";
            } else {
                gaugeFill.style.background = "linear-gradient(180deg, #fff 0%, #00f0ff 50%, #0369a1 100%)";
            }
        }

        // Anomaly Index & Bar
        if (anomalyNum) {
            anomalyNum.textContent = currentAnomalyIndex.toFixed(3);
            anomalyNum.style.color = currentAnomalyIndex > 0.5 ? "#ff2255" : (currentAnomalyIndex > 0.3 ? "#fbbf24" : "#ffffff");
        }
        if (anomalyBar) {
            anomalyBar.style.width = `${(currentAnomalyIndex * 100).toFixed(1)}%`;
            anomalyBar.style.background = currentAnomalyIndex > 0.5 ? "#ff2255" : "linear-gradient(90deg, #00f0ff, #fbbf24)";
        }
        if (warningBadge && warnTxt) {
            warnTxt.textContent = currentWarningLevel;
            warningBadge.className = `warning-badge level-${currentWarningLevel.toLowerCase()}`;
        }
        if (mseVal) mseVal.textContent = currentMse.toFixed(6);
        if (tauVal) tauVal.textContent = tauThreshold.toFixed(6);
        if (ratioVal) ratioVal.textContent = `${(currentMse / (tauThreshold || 0.0023615)).toFixed(2)}×`;

        // Progress Track & Timestamp
        if (obs) {
            if (hydroProgress) hydroProgress.style.width = `${obs.progress_pct || 0}%`;
            if (hydroTs) hydroTs.textContent = `${obs.timestamp} (${obs.progress_pct || 0}%)`;
        }

        // Alert Check
        const isAlert = m.is_alert || currentWarningLevel === "CRITICAL" || currentWarningLevel === "HIGH";
        if (isAlert && !lastAlertState) {
            triggerAlert(m, obs);
            appendLog(`ANOMALY DETECTED: Index ${m.anomaly_index.toFixed(3)} | MSE ${m.mse.toFixed(6)}`, "alert");
        } else if (!isAlert && lastAlertState) {
            dismissAlert();
            appendLog(`Telemetry recovered to normal bounds (< τ)`, "ok");
        }
        lastAlertState = isAlert;

        // Periodic Log
        if (Math.random() < 0.06 && obs) {
            appendLog(`Step ${obs.index}: Stage=${currentStage.toFixed(2)}m MSE=${currentMse.toFixed(6)}`, "ok");
        }

        // Update Small Canvases
        drawSpectrumCanvas();
        drawAnomalySparkCanvas();
    }

    function triggerAlert(m, obs) {
        if (!alertBanner) return;
        const fault = (obs && obs.injected_fault) ? `[${obs.injected_fault}]` : "HYDROLOGICAL ANOMALY";
        alertTitle.textContent = `${fault} DETECTED`;
        alertDesc.textContent = `Window MSE (${m.mse.toFixed(6)}) exceeded calibrated τ (${tauThreshold.toFixed(6)})`;
        alertBanner.classList.add('shown');
    }

    function dismissAlert() {
        if (alertBanner) alertBanner.classList.remove('shown');
    }

    if (alertAck) alertAck.addEventListener('click', dismissAlert);

    function appendLog(msg, status = "ok") {
        if (!logList) return;
        logCounter++;
        const row = document.createElement('div');
        row.className = 'log-row';
        const now = new Date();
        const tStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

        row.innerHTML = `
            <span class="log-t">${tStr}</span>
            <span class="log-s ${status}">${status.toUpperCase()}</span>
            <span class="log-m">${msg}</span>
        `;
        logList.appendChild(row);
        if (logList.children.length > 60) logList.removeChild(logList.firstElementChild);
        if (logCount) logCount.textContent = `${String(logCounter).padStart(4, '0')} ENTRIES`;
        if (logScroll) logScroll.scrollTop = logScroll.scrollHeight;
    }

    // ─────────────────────────────────────────────────────────────
    // 12. USER INTERACTION CONTROLS
    // ─────────────────────────────────────────────────────────────
    if (btnPlay) {
        btnPlay.addEventListener('click', () => {
            sendCmd({ action: 'start' });
            btnPlay.classList.add('play');
        });
    }

    if (btnPause) {
        btnPause.addEventListener('click', () => {
            sendCmd({ action: 'pause' });
            if (btnPlay) btnPlay.classList.remove('play');
        });
    }

    if (btnReset) {
        btnReset.addEventListener('click', () => {
            sendCmd({ action: 'reset' });
            if (btnPlay) btnPlay.classList.remove('play');
            appendLog("Replay buffer reset to index 0", "ok");
        });
    }

    if (streamSelect) {
        streamSelect.addEventListener('change', (e) => {
            const stream = e.target.value;
            sendCmd({ action: 'set_stream', stream: stream });
            const selText = streamSelect.options[streamSelect.selectedIndex].text;
            if (hydroStreamLabel) hydroStreamLabel.textContent = `REPLAY: ${selText.toUpperCase()}`;
            appendLog(`Switched active stream to [${selText}]`, "ok");
        });
    }

    const injButtons = document.querySelectorAll('.inj-btn');
    injButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            const faultType = btn.getAttribute('data-fault');
            sendCmd({ action: 'inject', fault_type: faultType });
            btn.style.borderColor = "#ff2255";
            setTimeout(() => { btn.style.borderColor = "rgba(255,255,255,0.09)"; }, 400);
        });
    });

    // ─────────────────────────────────────────────────────────────
    // 13. BOOT INITIALIZATION
    // ─────────────────────────────────────────────────────────────
    drawArchitectureCanvas();
    drawTrainingCanvas();
    drawAblationCanvas();
    drawTauCanvas();
    drawSpectrumCanvas();
    drawAnomalySparkCanvas();
    initHydroCanvas();
    connectWebSocket();

    window.addEventListener('resize', () => {
        drawArchitectureCanvas();
        drawTrainingCanvas();
        drawAblationCanvas();
        drawTauCanvas();
        drawSpectrumCanvas();
        drawAnomalySparkCanvas();
    });
});
