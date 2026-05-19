/**
 * FakeSTormer — Frontend Application Logic
 * ==========================================
 * Handles file upload, progress tracking via SSE, and results rendering.
 * Supports two modes: "Fakest Frame Finder" and "Standard Analysis".
 */

// ─── DOM References ─────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const uploadSection = $('#upload-section');
const progressSection = $('#progress-section');
const resultsSection = $('#results-section');
const fakestResultsSection = $('#fakest-results-section');
const temporalResultsSection = $('#temporal-results-section');
const errorSection = $('#error-section');

const uploadZone = $('#upload-zone');
const fileInput = $('#file-input');
const fileInfo = $('#file-info');
const fileName = $('#file-name');
const fileSize = $('#file-size');
const btnChangeFile = $('#btn-change-file');
const previewState = $('#preview-state');
const btnAnalyze = $('#btn-analyze');
const btnAnalyzeText = $('#btn-analyze-text');
const skipFaceCrop = $('#skip-face-crop');
const videoPreviewContainer = $('#video-preview-container');
const videoPreview = $('#video-preview');

const progressBar = $('#progress-bar');
const progressPercentage = $('#progress-percentage');
const progressMessage = $('#progress-message');
const progressFilename = $('#progress-filename');

const headerStatus = $('#header-status');

let selectedFile = null;
let currentJobId = null;
let currentView = 'overlay';
let currentResults = null;
let currentMode = 'temporal'; // 'temporal', 'fakest' or 'standard'

// ─── Mode Toggle ────────────────────────────────────────────────

$$('.mode-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        $$('.mode-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentMode = btn.dataset.mode;

        // Update UI
        const standardOpts = $('#standard-options');
        const temporalOpts = $('#temporal-options');
        if (currentMode === 'standard') {
            standardOpts.style.display = 'flex';
            temporalOpts.style.display = 'none';
            btnAnalyzeText.textContent = 'Analyze Video';
            $('#btn-analyze .btn-icon svg').innerHTML = '<path d="M21 21L15 15M17 10C17 13.866 13.866 17 10 17C6.134 17 3 13.866 3 10C3 6.134 6.134 3 10 3C13.866 3 17 6.134 17 10Z"/>';
        } else if (currentMode === 'temporal') {
            standardOpts.style.display = 'none';
            temporalOpts.style.display = 'flex';
            btnAnalyzeText.textContent = 'Run Temporal Analysis';
            $('#btn-analyze .btn-icon svg').innerHTML = '<path d="M3 12h4l3-9 4 18 3-9h4"/>';
        } else {
            standardOpts.style.display = 'none';
            temporalOpts.style.display = 'none';
            btnAnalyzeText.textContent = 'Find Fakest Frame';
            $('#btn-analyze .btn-icon svg').innerHTML = '<path d="M12 2l3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/>';
        }
    });
});

// Temporal option sliders
const fpsSlider = $('#temporal-fps');
const topkSlider = $('#temporal-topk');
if (fpsSlider) {
    fpsSlider.addEventListener('input', () => {
        $('#temporal-fps-value').textContent = fpsSlider.value;
    });
}
if (topkSlider) {
    topkSlider.addEventListener('input', () => {
        $('#temporal-topk-value').textContent = topkSlider.value;
    });
}

// ─── File Upload ────────────────────────────────────────────────

uploadZone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) selectFile(e.target.files[0]);
});

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('drag-over');
});
uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('drag-over');
});
uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('drag-over');
    if (e.dataTransfer.files.length > 0) selectFile(e.dataTransfer.files[0]);
});

function selectFile(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    const validExts = ['mp4', 'avi', 'mov', 'mkv', 'webm', 'flv', 'wmv', 'm4v'];

    if (!validExts.includes(ext) && !file.type.startsWith('video/')) {
        showError('Please select a video file (MP4, AVI, MOV, MKV, WebM)');
        return;
    }
    if (file.size > 100 * 1024 * 1024) {
        showError(`File too large (${formatSize(file.size)}). Maximum size is 100MB.`);
        return;
    }

    selectedFile = file;
    fileName.textContent = file.name;
    fileSize.textContent = formatSize(file.size);
    
    // Hide upload zone and show preview state
    uploadZone.classList.add('hidden');
    previewState.classList.remove('hidden');

    // Show video preview
    if (videoPreview.src) URL.revokeObjectURL(videoPreview.src);
    const blobUrl = URL.createObjectURL(file);
    videoPreview.src = blobUrl;
}

btnChangeFile.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
});

function clearFile() {
    selectedFile = null;
    fileInput.value = '';
    
    // Hide preview state and show upload zone
    previewState.classList.add('hidden');
    uploadZone.classList.remove('hidden');

    // Hide video preview and free memory
    if (videoPreview.src) URL.revokeObjectURL(videoPreview.src);
    videoPreview.src = '';
    videoPreview.load();
}

// ─── Analyze ────────────────────────────────────────────────────

btnAnalyze.addEventListener('click', startAnalysis);

async function startAnalysis() {
    if (!selectedFile) return;
    btnAnalyze.disabled = true;

    const formData = new FormData();
    formData.append('video', selectedFile);

    showSection('progress');
    progressFilename.textContent = selectedFile.name;
    headerStatus.textContent = 'Analyzing...';
    $('.badge-dot').style.background = 'var(--accent-blue)';

    if (currentMode === 'temporal') {
        // Temporal Analysis mode
        const fps = fpsSlider ? fpsSlider.value : '10';
        const topk = topkSlider ? topkSlider.value : '3';
        formData.append('fps', fps);
        formData.append('top_k', topk);
        updateProgress(0, 'queued', `Uploading video for temporal analysis (${fps} fps)...`);
        $('#progress-title').textContent = 'Temporal Deepfake Analysis';

        try {
            const response = await fetch('/api/analyze-temporal', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Upload failed');
            }
            const data = await response.json();
            currentJobId = data.job_id;
            trackProgress(currentJobId, 'temporal');
        } catch (err) {
            showError(err.message);
            btnAnalyze.disabled = false;
        }
    } else if (currentMode === 'fakest') {
        // Fakest Frame mode
        formData.append('fps', '30');
        updateProgress(0, 'queued', 'Uploading video for full-frame scan...');
        $('#progress-title').textContent = 'Scanning Every Frame';

        try {
            const response = await fetch('/api/analyze-fakest', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Upload failed');
            }
            const data = await response.json();
            currentJobId = data.job_id;
            trackProgress(currentJobId, 'fakest');
        } catch (err) {
            showError(err.message);
            btnAnalyze.disabled = false;
        }
    } else {
        // Standard mode
        formData.append('skip_face_crop', skipFaceCrop.checked ? 'true' : 'false');
        updateProgress(0, 'queued', 'Uploading video...');
        $('#progress-title').textContent = 'Analyzing Video';

        try {
            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData,
            });
            if (!response.ok) {
                const err = await response.json();
                throw new Error(err.detail || 'Upload failed');
            }
            const data = await response.json();
            currentJobId = data.job_id;
            trackProgress(currentJobId, 'standard');
        } catch (err) {
            showError(err.message);
            btnAnalyze.disabled = false;
        }
    }
}

// ─── Progress Tracking via SSE ──────────────────────────────────

function trackProgress(jobId, mode) {
    const evtSource = new EventSource(`/api/status/${jobId}`);

    evtSource.onmessage = (event) => {
        const data = JSON.parse(event.data);
        updateProgress(data.progress, data.stage, data.message);

        if (data.status === 'complete') {
            evtSource.close();
            fetchResults(jobId, mode);
        } else if (data.status === 'error') {
            evtSource.close();
            showError(data.message);
        }
    };

    evtSource.onerror = () => {
        evtSource.close();
        setTimeout(() => fetchResults(jobId, mode), 1000);
    };
}

const STAGE_ORDER = [
    'extracting_frames',
    'detecting_faces',
    'preprocessing',
    'analyzing',
    'generating_heatmaps',
    'complete',
];

function updateProgress(percent, stage, message) {
    progressBar.style.width = `${percent}%`;
    progressPercentage.textContent = `${percent}%`;
    progressMessage.textContent = message;

    const stageIndex = STAGE_ORDER.indexOf(stage);
    $$('.stage').forEach((el) => {
        const elStage = el.dataset.stage;
        const elIndex = STAGE_ORDER.indexOf(elStage);
        el.classList.remove('active', 'done');
        if (elIndex < stageIndex) {
            el.classList.add('done');
        } else if (elIndex === stageIndex) {
            el.classList.add('active');
        }
    });
}

// ─── Fetch Results ──────────────────────────────────────────────

async function fetchResults(jobId, mode) {
    try {
        const response = await fetch(`/api/results/${jobId}`);
        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Failed to fetch results');
        }

        const results = await response.json();
        if (results.status && results.status !== 'complete') {
            setTimeout(() => fetchResults(jobId, mode), 2000);
            return;
        }

        currentResults = results;

        if (mode === 'temporal') {
            renderTemporalResults(results, jobId);
            showSection('temporal-results');
        } else if (mode === 'fakest') {
            renderFakestResults(results, jobId);
            showSection('fakest-results');
        } else {
            renderResults(results, jobId);
            showSection('results');
        }

        headerStatus.textContent = 'Ready';
        $('.badge-dot').style.background = 'var(--accent-green)';

    } catch (err) {
        showError(err.message);
    }
}

// ═══════════════════════════════════════════════════════════════
//  Fakest Frame Results Rendering
// ═══════════════════════════════════════════════════════════════

function renderFakestResults(r, jobId) {
    const isFake = r.label === 'FAKE';
    const baseUrl = `/api/results/${jobId}/frames`;

    // Verdict card (ring and text)
    const card = $('#ff-verdict-card');
    const badge = $('#ff-verdict-badge');
    
    badge.className = `verdict-badge badge-${isFake ? 'fake' : 'real'}`;
    badge.textContent = isFake ? 'FAKE DETECTED' : 'LIKELY REAL';
    
    $('#ff-verdict-headline').textContent = isFake ? 'This video shows signs of manipulation' : 'This video appears authentic';
    $('#ff-verdict-detail').textContent = isFake
        ? `Highest manipulation detected at t = ${r.fakest_frame.timestamp}s with ${(r.fakest_frame.fake_score * 100).toFixed(1)}% fake probability`
        : `No significant manipulation found (max score: ${(r.fakest_frame.fake_score * 100).toFixed(1)}%)`;

    // Animate ring
    const ringFill = $('#ff-ring-fill');
    const ringValue = $('#ff-ring-value');
    const score = Math.round(r.fakest_frame.fake_score * 100);
    const offset = 427.26 - (427.26 * score) / 100;
    
    setTimeout(() => {
        ringFill.style.strokeDashoffset = offset;
        ringFill.style.stroke = isFake ? 'var(--accent-red)' : 'var(--accent-green)';
        animateValue(ringValue, 0, score, 1500, '%');
    }, 100);

    // Hero images
    $('#ff-hero-original').src = `${baseUrl}/${r.fakest_frame.original}`;
    $('#ff-hero-heatmap').src = `${baseUrl}/${r.fakest_frame.heatmap}`;
    $('#ff-hero-overlay').src = `${baseUrl}/${r.fakest_frame.overlay}`;



    // Stats (3 only)
    $('#ff-stat-score').textContent = `${(r.fakest_frame.fake_score * 100).toFixed(1)}%`;
    $('#ff-stat-score').style.color = isFake ? 'var(--accent-red)' : 'var(--text-primary)';
    $('#ff-stat-location').textContent = `${r.fakest_frame.timestamp}s`;
    $('#ff-stat-frames').textContent = r.video_info.sampled_frames;

    // Timeline Color Bar
    renderColorBarTimeline($('#ff-timeline-bar'), $('#ff-timeline-tooltip'), r.timeline, r.video_info.duration, 'ff', r.top5 ? [] : [], r.threshold);

    // Top 5
    renderTop5(r.top5, isFake);

    // Clip frames
    renderClipFrames(r.clip_frames, jobId);

    // Info grid inside technical details
    $('#ff-info-grid').innerHTML = `
        <div class="ff-info-item"><span class="ff-info-label">Model</span><span class="ff-info-value">${r.model}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Device</span><span class="ff-info-value">${r.device.toUpperCase()}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Threshold</span><span class="ff-info-value">${r.threshold}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Video FPS</span><span class="ff-info-value">${r.video_info.fps}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Duration</span><span class="ff-info-value">${r.video_info.duration}s</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Total Frames</span><span class="ff-info-value">${r.video_info.total_frames}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Sampled</span><span class="ff-info-value">${r.video_info.sampled_frames} frames</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Scan Time</span><span class="ff-info-value">${r.scan_time}s</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Total Time</span><span class="ff-info-value">${r.total_time}s</span></div>
    `;

    setupShareButton('ff-btn-share', r, isFake);
    setupNavbarAnalyzeButton();
    btnAnalyze.disabled = false;
}

// ── Old renderFakestTimeline removed ──

function renderTop5(top5, isFake) {
    const container = $('#ff-top5');
    container.innerHTML = '';

    top5.forEach((entry, i) => {
        const rank = i + 1;
        const row = document.createElement('div');
        row.className = 'ff-top5-row';
        row.style.animationDelay = `${i * 0.1}s`;

        const isFirst = i === 0;
        const scorePct = (entry.fake_score * 100).toFixed(1);
        const barColor = isFirst
            ? 'linear-gradient(90deg, #FF6B6B, #ee5a24)'
            : (entry.fake_score > 0.45
                ? 'linear-gradient(90deg, #f87171, #fb923c)'
                : 'linear-gradient(90deg, #34d399, #38bdf8)');

        row.innerHTML = `
            <div class="ff-top5-rank ${isFirst ? 'gold' : ''}">#${rank}</div>
            <div class="ff-top5-info">
                <div class="ff-top5-header">
                    <span class="ff-top5-label">Frame #${entry.index + 1} at t = ${entry.timestamp}s</span>
                    <span class="ff-top5-score ${isFirst ? 'text-red' : ''}">${scorePct}%</span>
                </div>
                <div class="ff-top5-bar-container">
                    <div class="ff-top5-bar" style="width: 0%; background: ${barColor};"></div>
                </div>
            </div>
        `;

        container.appendChild(row);

        setTimeout(() => {
            row.querySelector('.ff-top5-bar').style.width = `${scorePct}%`;
        }, 300 + i * 150);
    });
}

function renderClipFrames(clipFrames, jobId) {
    const grid = $('#ff-clip-grid');
    grid.innerHTML = '';
    const baseUrl = `/api/results/${jobId}/frames`;

    clipFrames.forEach((cf, i) => {
        const card = document.createElement('div');
        card.className = 'frame-card';
        if (cf.is_fakest) card.classList.add('fakest-card');
        card.style.animationDelay = `${i * 0.1}s`;

        const scorePct = (cf.sp_score * 100).toFixed(1);
        const barColor = cf.sp_score > 0.5
            ? 'linear-gradient(90deg, #f87171, #fb923c)'
            : 'linear-gradient(90deg, #34d399, #38bdf8)';

        const imgSrc = `${baseUrl}/${cf[currentView === 'overlay' ? 'overlay' : 'original']}`;

        card.innerHTML = `
            <div class="frame-image-container">
                <img src="${imgSrc}" alt="Clip Frame ${i}"
                     data-original="${baseUrl}/${cf.original}"
                     data-overlay="${baseUrl}/${cf.overlay}">
                <div class="frame-badge">${cf.is_fakest ? '★ FAKEST' : `Frame ${cf.global_index + 1}`}</div>
            </div>
            <div class="frame-card-info">
                <div class="frame-label">t = ${cf.timestamp}s • Score: ${scorePct}%</div>
                <div class="frame-prob-bar-container">
                    <div class="frame-prob-bar" style="width: 0%; background: ${barColor};"></div>
                </div>
                <div class="frame-prob-text">${scorePct}%</div>
            </div>
        `;

        grid.appendChild(card);

        setTimeout(() => {
            card.querySelector('.frame-prob-bar').style.width = `${scorePct}%`;
        }, 400 + i * 150);
    });
}

// ─── Clip Frame View Toggle (Fakest) ────────────────────────────
$$('#fakest-results-section .view-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        $$('#fakest-results-section .view-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentView = btn.dataset.view;
        $$('#ff-clip-grid .frame-image-container img').forEach((img) => {
            const src = img.dataset[currentView];
            if (src) img.src = src;
        });
    });
});

// ═══════════════════════════════════════════════════════════════
//  Standard Results Rendering (unchanged from original)
// ═══════════════════════════════════════════════════════════════

function renderResults(results, jobId) {
    const isFake = results.label === 'FAKE';

    const banner = $('#verdict-banner');
    banner.className = `verdict-banner ${isFake ? 'fake' : 'real'}`;
    $('#verdict-icon').textContent = isFake ? '⚠️' : '✅';
    $('#verdict-label').textContent = isFake ? 'FAKE DETECTED' : 'LIKELY REAL';
    $('#verdict-subtitle').textContent = isFake
        ? `Manipulation detected with ${(results.decision_score * 100).toFixed(1)}% confidence`
        : `No manipulation detected (confidence: ${((1 - results.decision_score) * 100).toFixed(1)}%)`;

    animateGauge('decision', results.decision_score, isFake);
    animateGauge('cls', results.cls_prob, isFake);

    $('#info-model').textContent = results.model;
    $('#info-device').textContent = results.device.toUpperCase();
    $('#info-time').textContent = `${results.inference_time.toFixed(1)}s`;
    $('#info-threshold').textContent = results.threshold.toFixed(2);
    $('#info-frames').textContent = results.num_frames;

    renderTemporalChart(results.spatial_probs, results.threshold);
    renderFrameCards(results.frames, jobId);
    $('#summary-image').src = `/api/results/${jobId}/frames/summary.png`;

    btnAnalyze.disabled = false;
}

function animateGauge(key, value, isFake) {
    const circumference = 2 * Math.PI * 52;
    const offset = circumference * (1 - value);
    const fillEl = $(`#gauge-fill-${key}`);
    const valueEl = $(`#score-${key}`);

    fillEl.style.stroke = value > 0.5 ? 'var(--accent-red)' : 'var(--accent-green)';
    setTimeout(() => {
        fillEl.style.strokeDashoffset = offset;
    }, 300);
    animateCounter(valueEl, 0, value, 1500);
}

function animateCounter(el, from, to, duration) {
    const start = performance.now();
    const update = (now) => {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = from + (to - from) * eased;
        el.textContent = current.toFixed(4);
        if (progress < 1) requestAnimationFrame(update);
    };
    requestAnimationFrame(update);
}

function renderTemporalChart(probs, threshold) {
    const container = $('#temporal-chart');
    container.innerHTML = '';

    probs.forEach((prob, i) => {
        const group = document.createElement('div');
        group.className = 'temporal-bar-group';

        const wrapper = document.createElement('div');
        wrapper.className = 'temporal-bar-wrapper';

        const bar = document.createElement('div');
        bar.className = 'temporal-bar';
        const heightPct = Math.max(prob * 100, 3);
        const color = prob > threshold
            ? `linear-gradient(180deg, #f87171 0%, #fb923c 100%)`
            : `linear-gradient(180deg, #34d399 0%, #38bdf8 100%)`;
        bar.style.background = color;
        bar.style.height = '0%';
        bar.dataset.value = `${(prob * 100).toFixed(1)}%`;

        const label = document.createElement('div');
        label.className = 'temporal-bar-label';
        label.textContent = `Frame ${i + 1}`;

        wrapper.appendChild(bar);
        group.appendChild(wrapper);
        group.appendChild(label);
        container.appendChild(group);

        setTimeout(() => {
            bar.style.height = `${heightPct}%`;
        }, 200 + i * 150);
    });
}

function renderFrameCards(frames, jobId) {
    const grid = $('#frames-grid');
    grid.innerHTML = '';

    frames.forEach((frame, i) => {
        const card = document.createElement('div');
        card.className = 'frame-card';
        card.style.animationDelay = `${i * 0.1}s`;

        const prob = frame.spatial_prob;
        const probPct = (prob * 100).toFixed(1);
        const barColor = prob > 0.5
            ? 'linear-gradient(90deg, #f87171, #fb923c)'
            : 'linear-gradient(90deg, #34d399, #38bdf8)';

        const stdView = currentView === 'overlay' ? 'overlay' : (currentView === 'heatmap' ? 'heatmap' : 'original');
        const imgSrc = `/api/results/${jobId}/frames/${frame[stdView]}`;

        card.innerHTML = `
            <div class="frame-image-container">
                <img src="${imgSrc}" alt="Frame ${i}" loading="lazy"
                     data-original="/api/results/${jobId}/frames/${frame.original}"
                     data-heatmap="/api/results/${jobId}/frames/${frame.heatmap}"
                     data-overlay="/api/results/${jobId}/frames/${frame.overlay}">
                <div class="frame-badge">Frame ${i + 1}</div>
            </div>
            <div class="frame-card-info">
                <div class="frame-label">Manipulation Probability</div>
                <div class="frame-prob-bar-container">
                    <div class="frame-prob-bar" style="width: 0%; background: ${barColor};"></div>
                </div>
                <div class="frame-prob-text">${probPct}%</div>
            </div>
        `;

        grid.appendChild(card);

        setTimeout(() => {
            card.querySelector('.frame-prob-bar').style.width = `${probPct}%`;
        }, 400 + i * 150);
    });
}

// ─── Standard View Toggle ───────────────────────────────────────
$$('#results-section .view-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
        $$('#results-section .view-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentView = btn.dataset.view;
        $$('#frames-grid .frame-image-container img').forEach((img) => {
            const src = img.dataset[currentView];
            if (src) img.src = src;
        });
    });
});

// ─── New Analysis ───────────────────────────────────────────────

const btnNewStd = $('#btn-new-analysis-std');
if (btnNewStd) btnNewStd.addEventListener('click', resetToUpload);
$('#btn-retry').addEventListener('click', resetToUpload);

const btnHeaderAnalyze = $('#btn-header-analyze');
if (btnHeaderAnalyze) btnHeaderAnalyze.addEventListener('click', resetToUpload);

function resetToUpload() {
    clearFile();
    currentJobId = null;
    currentResults = null;
    currentView = 'overlay';
    showSection('upload');
    headerStatus.textContent = 'Ready';
    $('.badge-dot').style.background = 'var(--accent-green)';
    $$('.view-btn').forEach(b => b.classList.remove('active'));
    $$('.view-btn[data-view="overlay"]').forEach(b => b.classList.add('active'));
    // Hide navbar analyze button when back on upload
    const nb = $('#btn-header-analyze');
    if (nb) nb.classList.add('hidden');
}

// ─── Section Management ─────────────────────────────────────────

function showSection(name) {
    uploadSection.classList.toggle('hidden', name !== 'upload');
    progressSection.classList.toggle('hidden', name !== 'progress');
    resultsSection.classList.toggle('hidden', name !== 'results');
    fakestResultsSection.classList.toggle('hidden', name !== 'fakest-results');
    temporalResultsSection.classList.toggle('hidden', name !== 'temporal-results');
    errorSection.classList.toggle('hidden', name !== 'error');
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function showError(message) {
    $('#error-message').textContent = message;
    showSection('error');
    headerStatus.textContent = 'Error';
    $('.badge-dot').style.background = 'var(--accent-red)';
    btnAnalyze.disabled = false;
}

// ─── Utilities ──────────────────────────────────────────────────

function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

// ─── Keyboard Shortcuts ─────────────────────────────────────────
document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        resetToUpload();
    }
});

// ─── Init ───────────────────────────────────────────────────────
console.log('🔍 FakeSTormer Deepfake Detection loaded');


// ═══════════════════════════════════════════════════════════════
//  Temporal Analysis Results Rendering
// ═══════════════════════════════════════════════════════════════

const SEGMENT_COLORS = ['#FF6B6B', '#4ECDC4', '#FFD93D', '#58A6FF', '#C084FC'];

function renderTemporalResults(r, jobId) {
    const isFake = r.label === 'FAKE';
    const baseUrl = `/api/results/${jobId}/frames`;
    const segs = r.segments || [];

    // ── Verdict Card ──
    const badge = $('#tp-verdict-badge');
    badge.className = `verdict-badge badge-${isFake ? 'fake' : 'real'}`;
    badge.textContent = isFake ? 'FAKE DETECTED' : 'LIKELY REAL';

    $('#tp-verdict-headline').textContent = isFake
        ? 'This video shows signs of manipulation'
        : 'This video appears authentic';
    $('#tp-verdict-detail').textContent = isFake
        ? `Found ${segs.length} suspicious segment${segs.length > 1 ? 's' : ''}. Maximum confidence is ${(r.video_score * 100).toFixed(1)}%.`
        : `No suspicious segments found. Overall confidence is ${(r.video_score * 100).toFixed(1)}%.`;

    // Animate ring
    const ringFill = $('#tp-ring-fill');
    const ringValue = $('#tp-ring-value');
    const score = Math.round(r.video_score * 100);
    const ringOffset = 427.26 - (427.26 * score) / 100;
    setTimeout(() => {
        ringFill.style.strokeDashoffset = ringOffset;
        ringFill.style.stroke = isFake ? 'var(--accent-red)' : 'var(--accent-green)';
        animateValue(ringValue, 0, score, 1500, '%');
    }, 100);

    // ── Stats (3 only) ──
    $('#tp-stat-score').textContent = `${(r.video_score * 100).toFixed(1)}%`;
    $('#tp-stat-score').style.color = isFake ? 'var(--accent-red)' : 'var(--text-primary)';
    $('#tp-stat-segments').textContent = segs.length;
    $('#tp-stat-frames').textContent = r.video_info.sampled_frames;

    // ── Timeline Color Bar ──
    renderColorBarTimeline($('#tp-timeline-bar'), $('#tp-timeline-tooltip'), r.timeline, r.video_info.duration, 'tp', segs, r.threshold);

    // ── Segments tabbed UI ──
    renderSegmentCards(segs, baseUrl);

    // Info Grid inside technical details
    $('#tp-info-grid').innerHTML = `
        <div class="ff-info-item"><span class="ff-info-label">Model</span><span class="ff-info-value">${r.model}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Device</span><span class="ff-info-value">${r.device.toUpperCase()}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Threshold</span><span class="ff-info-value">${r.threshold}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Video FPS</span><span class="ff-info-value">${r.video_info.fps}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Duration</span><span class="ff-info-value">${r.video_info.duration}s</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Total Frames</span><span class="ff-info-value">${r.video_info.total_frames}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Sampled</span><span class="ff-info-value">${r.video_info.sampled_frames} frames</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Clips</span><span class="ff-info-value">${r.video_info.clips_scanned}</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Scan Time</span><span class="ff-info-value">${r.scan_time}s</span></div>
        <div class="ff-info-item"><span class="ff-info-label">Total Time</span><span class="ff-info-value">${r.total_time}s</span></div>
    `;

    setupShareButton('tp-btn-share', r, isFake);
    setupNavbarAnalyzeButton();
    btnAnalyze.disabled = false;
}

// ── Segment Cards — Tabbed UI ──
function renderSegmentCards(segs, baseUrl) {
    const tabBar   = $('#seg-tab-bar');
    const panel    = $('#seg-detail-panel');
    tabBar.innerHTML = '';
    panel.innerHTML  = '';

    if (!segs || segs.length === 0) {
        panel.innerHTML = '<p style="color:var(--text-secondary);text-align:center;padding:24px">No suspicious segments detected</p>';
        return;
    }

    // ── Build tab buttons ──────────────────────────────────────────
    segs.forEach((seg, i) => {
        const color   = SEGMENT_COLORS[i % SEGMENT_COLORS.length];
        const scorePct = (seg.peak_score * 100).toFixed(1);

        const btn = document.createElement('button');
        btn.className   = 'seg-tab-btn' + (i === 0 ? ' active' : '');
        btn.dataset.idx = i;
        btn.style.setProperty('--seg-color', color);
        btn.innerHTML = `
            <span class="seg-tab-label">Seg #${i + 1}</span>
            <span class="seg-tab-score">${scorePct}%</span>
            <span class="seg-tab-time">${seg.start_time}s – ${seg.end_time}s</span>`;
        btn.addEventListener('click', () => {
            tabBar.querySelectorAll('.seg-tab-btn').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            renderSegmentPanel(segs[i], i, baseUrl, color, panel);
        });
        tabBar.appendChild(btn);
    });

    // ── Render first segment by default ───────────────────────────
    renderSegmentPanel(segs[0], 0, baseUrl, SEGMENT_COLORS[0], panel);
}

// ── Render single segment detail into the shared panel ──
function renderSegmentPanel(seg, i, baseUrl, color, panel) {
    const scorePct = (seg.peak_score * 100).toFixed(1);
    const clsPct   = (seg.cls_prob   * 100).toFixed(1);

    // ── Video / fallback images ──────────────────────────────────
    let videoHtml = '';
    if (seg.video_clip) {
        videoHtml = `
            <div class="segment-video-wrap">
                <video controls preload="metadata" class="segment-video">
                    <source src="${baseUrl}/${seg.video_clip}?t=${Date.now()}" type="video/mp4">
                </video>
                <div class="segment-explanation">Video clip with temporal context (${seg.start_time}s – ${seg.end_time}s ±2s padding)</div>
            </div>`;
    } else {
        videoHtml = `
            <div class="tp-segment-images">
                <div class="tp-segment-image-wrap">
                    <div class="tp-segment-image-label">Original Frame</div>
                    <img src="${baseUrl}/${seg.original}" alt="Segment ${i + 1} original">
                </div>
                <div class="tp-segment-image-wrap">
                    <div class="tp-segment-image-label">Gradient × Attention</div>
                    <img src="${baseUrl}/${seg.overlay}" alt="Segment ${i + 1} overlay">
                </div>
                <div class="tp-segment-image-wrap">
                    <div class="tp-segment-image-label">Heatmap</div>
                    <img src="${baseUrl}/${seg.heatmap}" alt="Segment ${i + 1} heatmap">
                </div>
            </div>`;
    }

    // ── Clip cards (clickable, show 2×2 heatmap grid) ────────────
    let clipCardsHtml = '';
    if (seg.clip_scores && seg.clip_scores.length > 0) {
        clipCardsHtml = `
            <div class="seg-clips-section">
                <div class="seg-clips-header">
                    <span class="seg-clips-title">Clips (${seg.clip_scores.length})</span>
                    <span class="seg-clips-hint">Click a clip to view heatmaps</span>
                </div>
                <div class="seg-clips-row" id="seg-clips-row-${i}">
                    ${seg.clip_scores.map((cs, ci) => {
                        const pct = (cs.cls_score * 100).toFixed(1);
                        let tagColor = '#10b981';
                        if (cs.cls_score >= 0.5) tagColor = '#ef4444';
                        else if (cs.cls_score >= 0.3) tagColor = '#f59e0b';
                        const hasFrames = cs.frames && cs.frames.length > 0;
                        return `<button class="seg-clip-btn${hasFrames ? ' has-frames' : ''}" data-seg="${i}" data-clip="${ci}" style="--clip-color:${tagColor}">
                            <span class="seg-clip-time">@${cs.clip_start}</span>
                            <span class="seg-clip-badge" style="background:${tagColor}20;color:${tagColor}">${pct}%</span>
                        </button>`;
                    }).join('')}
                </div>
                <!-- 2×2 heatmap grid, shown on clip click -->
                <div class="seg-heatmap-grid hidden" id="seg-heatmap-grid-${i}"></div>
            </div>`;
    }

    panel.style.animation = 'none';
    panel.innerHTML = `
        <div class="seg-panel-card" style="border-left-color:${color}">
            <div class="tp-segment-header" style="background:${color}18">
                <span class="tp-segment-rank" style="background:${color};color:#fff">#${i + 1}</span>
                <span class="tp-segment-time">${seg.start_time}s — ${seg.end_time}s</span>
                <span class="tp-segment-score" style="color:${color}">${scorePct}%</span>
            </div>
            ${videoHtml}
            <div class="tp-segment-meta">
                <div class="tp-meta-item"><span class="tp-meta-label">Peak Confidence</span><span class="tp-meta-value" style="color:${color}">${scorePct}%</span></div>
                <div class="tp-meta-item"><span class="tp-meta-label">Cls Probability</span><span class="tp-meta-value">${clsPct}%</span></div>
                <div class="tp-meta-item"><span class="tp-meta-label">Time Range</span><span class="tp-meta-value">${seg.start_time}s – ${seg.end_time}s</span></div>
                <div class="tp-meta-item"><span class="tp-meta-label">Frames</span><span class="tp-meta-value">${seg.start_frame} – ${seg.end_frame}</span></div>
            </div>
            ${clipCardsHtml}
        </div>`;

    // Trigger re-animation
    requestAnimationFrame(() => {
        panel.style.animation = 'fadeSlideUp 0.35s cubic-bezier(0.16,1,0.3,1) both';
    });

    // ── Wire clip buttons → 2×2 heatmap grid ────────────────────
    const clipsRow = panel.querySelector(`#seg-clips-row-${i}`);
    const heatGrid = panel.querySelector(`#seg-heatmap-grid-${i}`);
    if (!clipsRow || !heatGrid) return;

    clipsRow.querySelectorAll('.seg-clip-btn.has-frames').forEach(btn => {
        btn.addEventListener('click', () => {
            const ci = parseInt(btn.dataset.clip);
            const clipData = seg.clip_scores[ci];

            // Toggle: clicking same clip again hides grid
            if (btn.classList.contains('selected')) {
                btn.classList.remove('selected');
                heatGrid.classList.add('hidden');
                heatGrid.innerHTML = '';
                return;
            }

            // Deselect all, select this
            clipsRow.querySelectorAll('.seg-clip-btn').forEach(b => b.classList.remove('selected'));
            btn.classList.add('selected');

            if (!clipData || !clipData.frames || clipData.frames.length === 0) return;

            // Build 2×2 (up to 4) heatmap tiles
            const frames = clipData.frames.slice(0, 4);
            heatGrid.innerHTML = frames.map((f, fi) => {
                const spPct = (f.sp_score * 100).toFixed(1);
                let spColor = '#10b981';
                if (f.sp_score >= 0.5) spColor = '#ef4444';
                else if (f.sp_score >= 0.3) spColor = '#f59e0b';
                return `<div class="hm-tile">
                    <div class="hm-tile-label">Frame ${fi + 1}</div>
                    <img src="${baseUrl}/${f.overlay}" alt="Heatmap frame ${fi + 1}" class="hm-tile-img">
                    <div class="hm-tile-score" style="color:${spColor}">${spPct}%
                        <div class="hm-tile-bar-bg"><div class="hm-tile-bar" style="width:${spPct}%;background:${spColor}"></div></div>
                    </div>
                </div>`;
            }).join('');

            heatGrid.classList.remove('hidden');
            heatGrid.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        });
    });
}

// ═══════════════════════════════════════════════════════════════
//  Shared Utility Functions — Color Bar, Share, Navbar, Animate
// ═══════════════════════════════════════════════════════════════

// ── Color Bar Timeline (with click-to-drilldown) ──
let _storedTimelines = {};  // prefix → { timeline, segments, threshold }

function renderColorBarTimeline(container, tooltip, timeline, duration, prefix, segments, threshold) {
    container.innerHTML = '';
    if (!timeline || timeline.length === 0) return;

    // Store data for drilldown
    _storedTimelines[prefix || 'default'] = { timeline, segments: segments || [], threshold: threshold || 0.5 };

    timeline.forEach((pt, idx) => {
        const seg = document.createElement('div');
        seg.className = 'tl-segment';
        seg.style.flex = '1';

        const score = pt.smoothed_score ?? pt.raw_score ?? pt.fake_score ?? 0;
        let bgColor = '#10b981';
        if (score >= 0.5) bgColor = '#ef4444';
        else if (score >= 0.3) bgColor = '#f59e0b';
        seg.style.backgroundColor = bgColor;

        // Hover tooltip
        seg.addEventListener('mousemove', (e) => {
            const rect = container.getBoundingClientRect();
            tooltip.style.left = `${e.clientX - rect.left}px`;
            tooltip.style.top = '-36px';
            tooltip.textContent = `t=${pt.timestamp}s | ${(score * 100).toFixed(1)}%`;
            tooltip.classList.remove('hidden');
        });
        seg.addEventListener('mouseleave', () => tooltip.classList.add('hidden'));

        // Click → drilldown chart
        seg.addEventListener('click', () => {
            const pfx = prefix || 'default';
            const data = _storedTimelines[pfx];
            if (data) {
                renderDrilldownChart(pfx, idx, data.timeline, data.segments, data.threshold);
            }
        });

        container.appendChild(seg);
    });

    // ── Overlay segment labels on the bar ──
    if (segments && segments.length > 0 && timeline.length > 1) {
        const maxT = timeline[timeline.length - 1].timestamp;
        const minT = timeline[0].timestamp;
        const range = maxT - minT || 1;

        segments.forEach((s, si) => {
            const color = SEGMENT_COLORS[si % SEGMENT_COLORS.length];
            const leftPct = ((s.start_time - minT) / range) * 100;
            const widthPct = ((s.end_time - s.start_time) / range) * 100;

            // Bracket overlay
            const bracket = document.createElement('div');
            bracket.className = 'tl-seg-bracket';
            bracket.style.left = `${leftPct}%`;
            bracket.style.width = `${Math.max(widthPct, 2)}%`;
            bracket.style.borderColor = color;
            container.appendChild(bracket);

            // Label tag
            const label = document.createElement('div');
            label.className = 'tl-seg-label';
            label.style.left = `${leftPct + widthPct / 2}%`;
            label.style.background = color;
            label.textContent = `Seg #${si + 1}`;
            container.appendChild(label);
        });
    }

    // Wire close button
    const closeBtn = $(`#${prefix}-drilldown-close`);
    if (closeBtn) {
        closeBtn.onclick = () => {
            const wrap = $(`#${prefix}-drilldown-wrap`);
            if (wrap) wrap.classList.add('hidden');
        };
    }
}

// ── Drill-Down Line Chart ──
function renderDrilldownChart(prefix, clickedIdx, timeline, segments, threshold) {
    const wrap = $(`#${prefix}-drilldown-wrap`);
    const canvas = $(`#${prefix}-drilldown-canvas`);
    const titleEl = $(`#${prefix}-drilldown-title`);
    if (!wrap || !canvas || !timeline || timeline.length === 0) return;

    // Show wrap
    wrap.classList.remove('hidden');
    // Reset animation
    wrap.style.animation = 'none';
    void wrap.offsetHeight;
    wrap.style.animation = '';

    const clickedPt = timeline[clickedIdx];
    const clickedScore = clickedPt.smoothed_score ?? clickedPt.raw_score ?? clickedPt.fake_score ?? 0;

    // Find which segment the clicked point belongs to
    let clickedSegIdx = -1;
    if (segments && segments.length > 0) {
        segments.forEach((seg, si) => {
            if (clickedPt.timestamp >= seg.start_time && clickedPt.timestamp <= seg.end_time) {
                clickedSegIdx = si;
            }
        });
    }

    titleEl.textContent = clickedSegIdx >= 0
        ? `Segment #${clickedSegIdx + 1} — Detail at t=${clickedPt.timestamp}s`
        : `Frame Detail at t=${clickedPt.timestamp}s`;

    // ── Canvas setup ──
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.parentElement.getBoundingClientRect();
    const W = Math.max(rect.width - 16, 400);
    const H = 280;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;

    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const pad = { top: 24, right: 20, bottom: 36, left: 50 };
    const plotW = W - pad.left - pad.right;
    const plotH = H - pad.top - pad.bottom;

    const maxT = timeline[timeline.length - 1].timestamp;
    const xScale = (t) => pad.left + (t / Math.max(maxT, 0.01)) * plotW;
    const yScale = (v) => pad.top + plotH - v * plotH;

    // ── Background ──
    ctx.fillStyle = '#fafbfc';
    ctx.fillRect(0, 0, W, H);

    // ── Segment shading ──
    if (segments && segments.length > 0) {
        segments.forEach((seg, si) => {
            const isClicked = si === clickedSegIdx;
            const color = SEGMENT_COLORS[si % SEGMENT_COLORS.length];
            ctx.fillStyle = isClicked ? color + '30' : color + '10';
            const x1 = xScale(seg.start_time);
            const x2 = xScale(seg.end_time);
            ctx.fillRect(x1, pad.top, x2 - x1, plotH);

            // Segment label at top
            ctx.fillStyle = color;
            ctx.font = `${isClicked ? 'bold ' : ''}11px Inter, sans-serif`;
            ctx.textAlign = 'left';
            ctx.fillText(`Seg #${si + 1}`, x1 + 4, pad.top + 14);
        });
    }

    // ── Grid lines ──
    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'right';
    for (let p = 0; p <= 100; p += 20) {
        const y = yScale(p / 100);
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(W - pad.right, y);
        ctx.stroke();
        ctx.fillStyle = '#94a3b8';
        ctx.fillText(`${p}%`, pad.left - 6, y + 4);
    }

    // ── Threshold line ──
    const threshY = yScale(threshold);
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = '#f59e0b88';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(pad.left, threshY);
    ctx.lineTo(W - pad.right, threshY);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#f59e0b';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText(`Threshold ${(threshold * 100).toFixed(0)}%`, W - pad.right - 80, threshY - 6);

    // ── Animated line drawing ──
    const scores = timeline.map(pt => pt.smoothed_score ?? pt.raw_score ?? pt.fake_score ?? 0);

    // Area fill under curve (gradient)
    const grad = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
    grad.addColorStop(0, 'rgba(239, 68, 68, 0.12)');
    grad.addColorStop(0.5, 'rgba(245, 158, 11, 0.06)');
    grad.addColorStop(1, 'rgba(16, 185, 129, 0.02)');
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(xScale(timeline[0].timestamp), yScale(scores[0]));
    for (let i = 1; i < timeline.length; i++) {
        const x = xScale(timeline[i].timestamp);
        const y = yScale(scores[i]);
        // Smooth curve using cubic bezier
        const prevX = xScale(timeline[i - 1].timestamp);
        const prevY = yScale(scores[i - 1]);
        const cpx = (prevX + x) / 2;
        ctx.bezierCurveTo(cpx, prevY, cpx, y, x, y);
    }
    ctx.lineTo(xScale(timeline[timeline.length - 1].timestamp), yScale(0));
    ctx.lineTo(xScale(timeline[0].timestamp), yScale(0));
    ctx.closePath();
    ctx.fill();

    // Main smooth line
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 2.5;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(xScale(timeline[0].timestamp), yScale(scores[0]));
    for (let i = 1; i < timeline.length; i++) {
        const x = xScale(timeline[i].timestamp);
        const y = yScale(scores[i]);
        const prevX = xScale(timeline[i - 1].timestamp);
        const prevY = yScale(scores[i - 1]);
        const cpx = (prevX + x) / 2;
        ctx.bezierCurveTo(cpx, prevY, cpx, y, x, y);
    }
    ctx.stroke();

    // ── Color-coded score dots ──
    timeline.forEach((pt, i) => {
        const x = xScale(pt.timestamp);
        const y = yScale(scores[i]);
        const r = i === clickedIdx ? 7 : 3;
        let dotColor = '#10b981';
        if (scores[i] >= 0.5) dotColor = '#ef4444';
        else if (scores[i] >= 0.3) dotColor = '#f59e0b';

        ctx.fillStyle = dotColor;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();

        if (i === clickedIdx) {
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 2;
            ctx.stroke();
            ctx.strokeStyle = dotColor;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(x, y, r + 2, 0, Math.PI * 2);
            ctx.stroke();
        }
    });

    // ── Peak markers per segment ──
    if (segments && segments.length > 0) {
        segments.forEach((seg, si) => {
            const color = SEGMENT_COLORS[si % SEGMENT_COLORS.length];
            // Find peak in this segment
            let peakScore = 0, peakTime = seg.start_time;
            timeline.forEach(pt => {
                const s = pt.smoothed_score ?? pt.raw_score ?? pt.fake_score ?? 0;
                if (pt.timestamp >= seg.start_time && pt.timestamp <= seg.end_time && s > peakScore) {
                    peakScore = s;
                    peakTime = pt.timestamp;
                }
            });

            const px = xScale(peakTime);
            const py = yScale(peakScore);

            // Diamond marker
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.moveTo(px, py - 7);
            ctx.lineTo(px + 5, py);
            ctx.lineTo(px, py + 7);
            ctx.lineTo(px - 5, py);
            ctx.closePath();
            ctx.fill();
            ctx.strokeStyle = '#fff';
            ctx.lineWidth = 1.5;
            ctx.stroke();

            // Label
            ctx.fillStyle = color;
            ctx.font = 'bold 11px Inter, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText(`${(peakScore * 100).toFixed(0)}%`, px, py - 14);
        });
    }

    // ── Clicked point label ──
    const cx = xScale(clickedPt.timestamp);
    const cy = yScale(clickedScore);
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    const labelY = cy < 50 ? cy + 24 : cy - 18;
    ctx.fillText(`${(clickedScore * 100).toFixed(1)}% at ${clickedPt.timestamp}s`, cx, labelY);

    // ── X-axis labels ──
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'center';
    const tickCount = Math.min(12, Math.floor(maxT / 2) + 1);
    for (let i = 0; i <= tickCount; i++) {
        const t = (maxT * i) / tickCount;
        ctx.fillText(`${t.toFixed(1)}s`, xScale(t), H - pad.bottom + 16);
    }
    
    // Scroll into view gently
    wrap.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}


// ── Animate Numeric Value ──
function animateValue(el, from, to, duration, suffix) {
    const start = performance.now();
    const update = (now) => {
        const elapsed = now - start;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        const current = Math.round(from + (to - from) * eased);
        el.textContent = `${current}${suffix || ''}`;
        if (progress < 1) requestAnimationFrame(update);
    };
    requestAnimationFrame(update);
}

// ── Setup Navbar Analyze Button ──
function setupNavbarAnalyzeButton() {
    const nb = $('#btn-header-analyze');
    if (nb) nb.classList.remove('hidden');
}

// ── Share Result Card ──
function setupShareButton(btnId, results, isFake) {
    const btn = $(`#${btnId}`);
    if (!btn) return;
    btn.onclick = () => generateShareCard(results, isFake);
}

function generateShareCard(r, isFake) {
    const canvas = $('#share-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const W = 600, H = 340;
    canvas.width = W; canvas.height = H;

    // Background
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, W, H);

    // Header bar
    const grd = ctx.createLinearGradient(0, 0, W, 0);
    grd.addColorStop(0, '#3b82f6');
    grd.addColorStop(1, '#8b5cf6');
    ctx.fillStyle = grd;
    ctx.fillRect(0, 0, W, 6);

    // Logo text
    ctx.fillStyle = '#0f172a';
    ctx.font = 'bold 26px Outfit, Inter, sans-serif';
    ctx.fillText('FakeSTormer', 30, 50);
    ctx.fillStyle = '#64748b';
    ctx.font = '13px Inter, sans-serif';
    ctx.fillText('AI Deepfake Detection', 30, 72);

    // Verdict
    const score = r.fakest_frame ? r.fakest_frame.fake_score : r.video_score;
    const scorePct = (score * 100).toFixed(1);
    ctx.font = 'bold 56px Outfit, Inter, sans-serif';
    ctx.fillStyle = isFake ? '#ef4444' : '#10b981';
    ctx.fillText(`${scorePct}%`, 30, 150);

    ctx.font = 'bold 20px Inter, sans-serif';
    ctx.fillStyle = '#0f172a';
    ctx.fillText(isFake ? 'FAKE DETECTED' : 'LIKELY AUTHENTIC', 30, 185);

    ctx.font = '14px Inter, sans-serif';
    ctx.fillStyle = '#64748b';
    const detail = isFake
        ? 'Signs of digital manipulation were found in this video.'
        : 'No significant manipulation was detected in this video.';
    ctx.fillText(detail, 30, 210);

    // Stats bar
    ctx.fillStyle = '#f1f5f9';
    ctx.fillRect(30, 240, W - 60, 60);
    ctx.fillStyle = '#334155';
    ctx.font = '12px Inter, sans-serif';
    ctx.fillText('FRAMES ANALYZED', 50, 262);
    ctx.fillText('SEGMENTS', 230, 262);
    ctx.font = 'bold 18px Inter, sans-serif';
    ctx.fillStyle = '#0f172a';
    const frames = r.video_info ? r.video_info.sampled_frames : '—';
    const segs = r.segments ? r.segments.length : (r.top5 ? r.top5.length : '—');
    ctx.fillText(String(frames), 50, 286);
    ctx.fillText(String(segs), 230, 286);

    // Footer
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px Inter, sans-serif';
    ctx.fillText('Powered by FakeSTormer — ICCV 2025', 30, 325);

    // Download or share
    canvas.toBlob((blob) => {
        if (navigator.share && blob) {
            navigator.share({
                title: 'FakeSTormer Result',
                text: `Deepfake Score: ${scorePct}% — ${isFake ? 'FAKE' : 'AUTHENTIC'}`,
                files: [new File([blob], 'fakestormer-result.png', { type: 'image/png' })]
            }).catch(() => downloadBlob(blob));
        } else if (blob) {
            downloadBlob(blob);
        }
    }, 'image/png');
}

function downloadBlob(blob) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'fakestormer-result.png';
    a.click();
    URL.revokeObjectURL(url);
}
