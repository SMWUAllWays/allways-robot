(() => {
  "use strict";

  const $ = (selector) => document.querySelector(selector);
  const tabs = [...document.querySelectorAll(".tab")];
  let armed = false;
  let driving = false;
  let pointer = { x: 400, y: 400 };
  let lastMoveAt = 0;
  let inspectionActive = false;
  let lastRecords = [];
  let metricFiles = [];
  let experimentModels = [];
  let datasetStatus = { active: false, session_id: null, sample_count: 0 };

  function setTab(name) {
    tabs.forEach((tab) => {
      const selected = tab.dataset.tab === name;
      tab.classList.toggle("active", selected);
      tab.setAttribute("aria-selected", String(selected));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      const selected = panel.id === `panel-${name}`;
      panel.hidden = !selected;
      panel.classList.toggle("active", selected);
    });
  }

  async function postJson(path, payload) {
    const response = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      cache: "no-store",
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "요청을 처리하지 못했습니다.");
    return result;
  }

  function setManualState(isArmed, isDriving = false) {
    armed = isArmed;
    driving = isDriving;
    $("#manual-state").textContent = driving ? "수동 주행 중" : armed ? "조작 준비" : "조작 비활성";
    $("#manual-state").className = `badge ${driving ? "red" : armed ? "green" : "muted"}`;
    $("#arm-button").textContent = armed ? "수동 조작 비활성화" : "수동 조작 활성화";
    $("#stop-button").disabled = !armed;
    $("#drive-view").classList.toggle("armed", armed);
    $("#drive-hint").textContent = driving ? "마지막 조향·속도 유지 · 즉시 정지 버튼으로 멈춤" : armed ? "화면을 눌러 주행을 시작하고 움직여 조작" : "수동 조작을 활성화해 주세요";
    updateDatasetControls();
  }

  function updateDatasetControls() {
    const start = $("#dataset-start");
    if (!start) return;
    start.disabled = !armed || datasetStatus.active;
    $("#dataset-stop").disabled = !datasetStatus.active;
    const download = $("#dataset-download");
    const hasClosedSession = Boolean(datasetStatus.session_id && !datasetStatus.active);
    download.hidden = !hasClosedSession;
    if (hasClosedSession) download.href = `/api/datasets/${encodeURIComponent(datasetStatus.session_id)}.zip`;
    if (datasetStatus.active) {
      $("#dataset-state").textContent = `수집 중 · 학습 샘플 ${Number(datasetStatus.sample_count || 0).toLocaleString("ko-KR")}세트 · 최대 5세트/초`;
    } else if (datasetStatus.session_id) {
      const error = datasetStatus.last_error ? ` · ${datasetStatus.last_error}` : "";
      $("#dataset-state").textContent = `수집 종료 · 학습 샘플 ${Number(datasetStatus.sample_count || 0).toLocaleString("ko-KR")}세트 저장${error}`;
    } else {
      $("#dataset-state").textContent = armed ? "트랙 이름을 입력하세요. 원본·GI 학습 이미지와 조향·센서 라벨을 함께 저장합니다." : "수동 조작을 활성화한 뒤 트랙 이름을 입력하세요.";
    }
  }

  function setDatasetStatus(status) {
    datasetStatus = status || { active: false, session_id: null, sample_count: 0 };
    updateDatasetControls();
  }

  function positionFromEvent(event) {
    const rect = $("#drive-view").getBoundingClientRect();
    const x = Math.max(0, Math.min(799, Math.round((event.clientX - rect.left) / rect.width * 800)));
    const y = Math.max(0, Math.min(479, Math.round((event.clientY - rect.top) / rect.height * 480)));
    pointer = { x, y };
    $("#drive-crosshair").style.left = `${x / 8}%`;
    $("#drive-crosshair").style.top = `${y / 4.8}%`;
    const steer = x < 320 ? "좌측" : x > 480 ? "우측" : "중앙";
    $("#steer-readout").textContent = `${steer} · X ${x}`;
  }

  async function sendControl(action) {
    try {
      await postJson("/api/control", { action, ...pointer });
      $("#manual-error").textContent = "";
    } catch (error) {
      $("#manual-error").textContent = error.message;
      if (action !== "arm") setManualState(false);
    }
  }

  async function stopAndDisarm() {
    driving = false;
    if (datasetStatus.active) {
      try { setDatasetStatus(await postJson("/api/dataset/stop", {})); } catch (error) {
        $("#dataset-state").textContent = error.message;
      }
    }
    try { await postJson("/api/control", { action: "stop" }); } catch (error) {
      $("#manual-error").textContent = error.message;
    }
    setManualState(false);
  }

  function formatNumber(value, digits = 0) {
    return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "—";
  }

  function formatTime(epochSeconds) {
    if (!epochSeconds) return "—";
    return new Date(epochSeconds * 1000).toLocaleTimeString("ko-KR", { hour12: false });
  }

  const statusText = {
    passable: "통과 가능",
    caution: "주의",
    blocked: "기준 미달",
    unknown: "확인 필요",
  };

  function setAssessment(node, key) {
    node.textContent = statusText[key] || "확인 대기";
    node.className = `assessment-${key || "unknown"}`;
  }

  function updateSensors(sensorState, demo = false) {
    const badge = $("#sensor-badge");
    if (!sensorState?.connected || !sensorState.reading) {
      badge.textContent = "센서 연결 오류";
      badge.className = "badge red";
      ["right-value", "left-value", "front-value", "slope-value"].forEach((id) => { $(`#${id}`).textContent = "—"; });
      $("#sensor-footnote").textContent = sensorState?.error || "센서값을 받을 수 없습니다.";
      $("#ready-sensors").className = "";
      $("#ready-sensors-text").textContent = sensorState?.error ? "센서 처리 오류" : "센서값 수신 대기";
      ["front-assessment", "width-assessment", "slope-assessment"].forEach((id) => setAssessment($(`#${id}`), "unknown"));
      return;
    }
    const r = sensorState.reading;
    badge.textContent = demo ? "예시값 · 시연" : "실측 연결됨";
    badge.className = `badge ${demo ? "amber" : "green"}`;
    $("#right-value").textContent = formatNumber(r.right_mm);
    $("#left-value").textContent = formatNumber(r.left_mm);
    $("#front-value").textContent = formatNumber(r.front_mm);
    $("#slope-value").textContent = formatNumber(r.slope_deg, 1);
    $("#sensor-footnote").textContent = demo ? "시연용 가상 데이터 · 실제 센서값이 아닙니다" : `측정 ${formatTime(r.measured_at)} · 센서 오류 없이 연결 중`;
    $("#ready-sensors").className = demo ? "demo" : "ready";
    $("#ready-sensors-text").textContent = demo ? "오프라인 예시 데이터" : "실측 센서값 수신 중";
    $("#width-detail").textContent = `계산 폭 ${formatNumber(r.width_mm)} mm · 통행 기준 900 mm + 여유 50 mm`;
    setAssessment($("#front-assessment"), r.front_mm == null ? "unknown" : r.front_mm <= 300 ? "blocked" : "passable");
    const widthKey = r.width_mm == null ? "unknown" : r.width_mm < 900 ? "blocked" : r.width_mm < 950 ? "caution" : "passable";
    setAssessment($("#width-assessment"), widthKey);
    const slopeKey = r.slope_percent == null ? "unknown" : Math.abs(r.slope_percent) > 8 ? "blocked" : "passable";
    setAssessment($("#slope-assessment"), slopeKey);
  }

  function colorFor(status) {
    return ({ passable: "#56bd87", caution: "#e9ae54", blocked: "#e46d68", unknown: "#697680" })[status] || "#697680";
  }

  function updateRoute(records) {
    lastRecords = records;
    const counts = { passable: 0, caution: 0, blocked: 0, unknown: 0 };
    records.forEach((record) => { counts[record.passability in counts ? record.passability : "unknown"] += 1; });
    $("#pass-count").textContent = counts.passable;
    $("#caution-count").textContent = counts.caution;
    $("#blocked-count").textContent = counts.blocked;
    $("#unknown-count").textContent = counts.unknown;
    $("#sample-count").textContent = records.length;
    $("#route-count").textContent = `${records.length.toLocaleString("ko-KR")}개 측정 지점`;
    const overall = $("#overall-result");
    const overallTitle = $("#overall-title");
    const overallDetail = $("#overall-detail");
    const statusKey = !records.length ? "unknown"
      : counts.blocked ? "blocked"
        : counts.unknown ? "unknown"
          : counts.caution ? "caution" : "passable";
    overall.className = `overall-result ${statusKey}`;
    overallTitle.textContent = !records.length ? "측정 대기"
      : counts.blocked ? "기준 미달 구간이 기록됐습니다"
        : counts.unknown ? "센서 확인이 필요한 구간이 있습니다"
          : counts.caution ? "주의 구간이 기록됐습니다" : "모든 측정 샘플이 기본 기준을 충족했습니다";
    overallDetail.textContent = !records.length ? "실제 센서 샘플을 기록하면 이동 판정 요약을 표시합니다."
      : `${records.length.toLocaleString("ko-KR")}개 센서 샘플 기준 · 통과 ${counts.passable} · 주의 ${counts.caution} · 기준 미달 ${counts.blocked} · 확인 필요 ${counts.unknown}`;

    const svg = $("#route-map");
    if (!records.length) {
      svg.innerHTML = '<text x="500" y="115" text-anchor="middle" class="map-empty">기록을 시작하면 측정 경로가 표시됩니다</text>';
    } else {
      const maxPoints = 46;
      const stride = Math.max(1, Math.ceil(records.length / maxPoints));
      const points = records.filter((_, index) => index % stride === 0 || index === records.length - 1);
      const coordinates = points.map((record, index) => ({
        x: 55 + (index * 890) / Math.max(1, points.length - 1),
        y: 112 + Math.sin(index * 0.82) * 43 + Math.cos(index * 0.27) * 19,
        status: record.passability || "unknown",
        record,
      }));
      const lines = coordinates.slice(1).map((point, index) => {
        const prev = coordinates[index];
        return `<line x1="${prev.x}" y1="${prev.y}" x2="${point.x}" y2="${point.y}" stroke="${colorFor(point.status)}" stroke-width="8" stroke-linecap="round" />`;
      }).join("");
      const nodes = coordinates.map((point, index) => `<g><circle cx="${point.x}" cy="${point.y}" r="${index === 0 || index === coordinates.length - 1 ? 13 : 7}" fill="${colorFor(point.status)}" stroke="#f6f8fa" stroke-width="3"/><text x="${point.x}" y="${point.y - 18}" text-anchor="middle" class="map-node-label">${index + 1}</text></g>`).join("");
      svg.innerHTML = `<path d="M 28 112 H 55" stroke="#6b7781" stroke-width="3" stroke-dasharray="5 7"/>${lines}${nodes}<path d="M 945 112 H 972" stroke="#6b7781" stroke-width="3" stroke-dasharray="5 7"/><text x="28" y="205" class="map-end-label">START</text><text x="972" y="205" text-anchor="end" class="map-end-label">END</text>`;
    }

    const rows = records.slice(-80).reverse();
    $("#result-rows").innerHTML = rows.length ? rows.map((r, reverseIndex) => {
      const order = records.length - reverseIndex;
      const status = r.passability || "unknown";
      const obstacleText = r.front_mm == null ? "확인 불가" : r.front_mm <= 300 ? "정지 기준 이내" : "기준 밖";
      return `<tr><td><b>${order.toLocaleString("ko-KR")}</b><small>${formatTime(r.measured_at)} · ${escapeHtml(r.checkpoint || "")}</small></td><td><span class="result-pill ${status}">${statusText[status] || statusText.unknown}</span></td><td>${obstacleText}<small>${formatNumber(r.front_mm)} mm</small></td><td>${formatNumber(r.left_mm)} mm</td><td>${formatNumber(r.right_mm)} mm</td><td>${formatNumber(r.width_mm)} mm</td><td>${formatNumber(r.slope_deg, 1)}°<small>${r.slope_status || ""}</small></td></tr>`;
    }).join("") : '<tr><td colspan="7" class="empty-row">아직 점검 기록이 없습니다.</td></tr>';
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (char) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[char]);
  }

  async function refresh() {
    try {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error("GI 상태를 가져올 수 없습니다.");
      const status = await response.json();
      $("#system-dot").classList.add("on");
      $("#system-state").textContent = "라즈베리파이 연결됨";
      $("#camera-state").textContent = status.camera === "ready" ? "실시간 수신" : "GI 화면 대기";
      updateSensors(status.sensors);
      if (status.control) setManualState(status.control.armed, status.control.driving);
      setDatasetStatus(status.dataset);
      inspectionActive = Boolean(status.inspection?.active);
      $("#inspection-state").textContent = inspectionActive ? "점검 기록 중" : status.inspection?.sample_count ? "기록 완료" : "기록 대기";
      $("#inspection-state").className = `badge ${inspectionActive ? "green" : "muted"}`;
      $("#inspection-start").disabled = inspectionActive;
      $("#inspection-stop").disabled = !inspectionActive;
      $("#checkpoint-mark").disabled = !inspectionActive;
      const recordsResponse = await fetch("/api/inspection.json", { cache: "no-store" });
      if (recordsResponse.ok) updateRoute((await recordsResponse.json()).records || []);
    } catch {
      $("#system-dot").classList.remove("on");
      $("#system-state").textContent = "라즈베리파이 연결 대기";
      $("#camera-state").textContent = "서버 연결 필요";
      $("#camera-offline").hidden = false;
    }
  }

  function drawChart(epochs) {
    const canvas = $("#metrics-chart");
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(320, canvas.clientWidth);
    const height = 240;
    canvas.width = width * ratio;
    canvas.height = height * ratio;
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    ctx.clearRect(0, 0, width, height);
    const left = 44, right = width - 38, top = 18, bottom = height - 30;
    const losses = epochs.flatMap((e) => [e.train_loss, e.train_mse, e.val_loss, e.val_mae]).filter(Number.isFinite);
    const maxLoss = Math.max(0.01, ...losses) * 1.08;
    ctx.font = "11px system-ui";
    ctx.strokeStyle = "#26343c";
    ctx.fillStyle = "#8f9da4";
    for (let i = 0; i <= 4; i += 1) {
      const y = top + (bottom - top) * i / 4;
      ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
      ctx.fillText((maxLoss * (1 - i / 4)).toFixed(2), 3, y + 4);
      ctx.fillText(`${100 - i * 25}%`, right + 5, y + 4);
    }
    const drawSeries = (key, color, transform) => {
      const values = epochs.map((item) => item[key]);
      ctx.beginPath(); ctx.strokeStyle = color; ctx.lineWidth = 2.2;
      let started = false;
      values.forEach((value, index) => {
        if (!Number.isFinite(value)) { started = false; return; }
        const x = left + (right - left) * index / Math.max(1, epochs.length - 1);
        const y = top + (bottom - top) * (1 - transform(value));
        if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; }
      });
      ctx.stroke();
    };
    const trainKey = epochs.some((e) => Number.isFinite(e.train_mse)) ? "train_mse" : "train_loss";
    const valKey = epochs.some((e) => Number.isFinite(e.val_mae)) ? "val_mae" : "val_loss";
    drawSeries(trainKey, "#52bd88", (value) => value / maxLoss);
    drawSeries(valKey, "#e7a95a", (value) => value / maxLoss);
    drawSeries("accuracy", "#6da6ec", (value) => value > 1 ? value / 100 : value);
    $("#train-legend").textContent = trainKey;
    $("#val-legend").textContent = valKey;
    document.querySelector(".chart-legend span:last-child").hidden = !epochs.some((e) => Number.isFinite(e.accuracy));
    ctx.fillStyle = "#8f9da4";
    ctx.fillText("1", left, height - 8);
    ctx.fillText(String(epochs.length), right - 6, height - 8);
  }

  async function loadMetrics(file) {
    const raw = await file.text();
    const parsed = JSON.parse(raw);
    const epochs = Array.isArray(parsed) ? parsed : parsed.epochs || parsed.hist;
    if (!Array.isArray(epochs) || !epochs.length) throw new Error("epochs 배열이 들어 있는 JSON 파일을 선택해 주세요.");
    const normalized = epochs.map((item, index) => ({
      epoch: Number(item.epoch ?? index + 1),
      train_loss: item.train_loss == null ? NaN : Number(item.train_loss),
      train_mse: item.train_mse == null ? NaN : Number(item.train_mse),
      val_loss: item.val_loss == null ? NaN : Number(item.val_loss),
      val_mae: item.val_mae == null ? NaN : Number(item.val_mae),
      accuracy: item.accuracy == null ? NaN : Number(item.accuracy),
    }));
    if (!normalized.some((item) => Number.isFinite(item.train_loss) || Number.isFinite(item.train_mse) || Number.isFinite(item.val_loss) || Number.isFinite(item.val_mae) || Number.isFinite(item.accuracy))) {
      throw new Error("각 epoch에 train_loss, train_mse, val_loss, val_mae, accuracy 중 하나 이상이 필요합니다.");
    }
    drawChart(normalized);
    const valLoss = normalized.map((item) => Number.isFinite(item.val_loss) ? item.val_loss : item.val_mae).filter(Number.isFinite);
    const accuracy = normalized.map((item) => item.accuracy).filter(Number.isFinite);
    $("#metrics-label").textContent = file.name;
    $("#metrics-summary-title").textContent = "IMPORTED TRAINING LOG";
    $("#metric-count-label").textContent = "기록 epoch 수";
    $("#metric-primary-label").textContent = "최저 검증 지표";
    $("#metric-secondary-label").textContent = "최고 accuracy";
    $("#epoch-count").textContent = normalized.length.toLocaleString("ko-KR");
    $("#best-loss").textContent = valLoss.length ? Math.min(...valLoss).toFixed(4) : "—";
    $("#best-accuracy").textContent = accuracy.length ? `${(Math.max(...accuracy) * (Math.max(...accuracy) <= 1 ? 100 : 1)).toFixed(1)}%` : "—";
    $("#metrics-source").textContent = parsed.test?.mae != null
      ? `시험 MAE ${Number(parsed.test.mae).toFixed(4)} · 선택한 JSON 결과`
      : "선택한 JSON 파일의 학습 기록";
    $("#metrics-error").textContent = "";
  }

  function showExperiment(model) {
    if (!model) return;
    drawChart(model.history || []);
    const metrics = model.metrics || {};
    $("#metrics-label").textContent = `${model.key} · ${model.run_count}회 평균`;
    $("#metrics-summary-title").textContent = "TEST SET SUMMARY";
    $("#metric-count-label").textContent = "반복 실험 수";
    $("#metric-primary-label").textContent = "시험 MAE";
    $("#metric-secondary-label").textContent = "곡선 구간 MAE";
    $("#epoch-count").textContent = `${model.run_count}회`;
    $("#best-loss").textContent = Number.isFinite(metrics.mae) ? metrics.mae.toFixed(4) : "—";
    $("#best-accuracy").textContent = Number.isFinite(metrics.mae_curve) ? metrics.mae_curve.toFixed(4) : "—";
    $("#metrics-source").textContent = "공개 시뮬레이터 주행 데이터 · 시험셋 MAE";
    $("#training-state").textContent = "저장 결과 연결됨";
    $("#training-state").className = "badge green";
    $("#metrics-error").textContent = "";
  }

  async function loadRepositoryExperiments() {
    try {
      const response = await fetch("/api/training/results", { cache: "no-store" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "저장된 학습 결과를 불러오지 못했습니다.");
      experimentModels = result.models || [];
      const select = $("#model-select");
      select.innerHTML = experimentModels.length
        ? experimentModels.map((model, index) => `<option value="experiment:${index}">${escapeHtml(model.key)} · ${escapeHtml(model.name)} (${model.run_count}회)</option>`).join("")
        : "<option>저장된 모델 결과가 없습니다</option>";
      select.disabled = experimentModels.length === 0;
      if (experimentModels.length) showExperiment(experimentModels[0]);
      else throw new Error("표시할 학습 결과가 없습니다.");
    } catch (error) {
      $("#training-state").textContent = "Pi 서버 연결 필요";
      $("#training-state").className = "badge amber";
      $("#model-select").innerHTML = "<option>서버 결과를 불러올 수 없습니다</option>";
      $("#model-select").disabled = true;
      $("#metrics-error").textContent = error.message;
    }
  }

  function initializeOfflinePreview() {
    const now = Date.now() / 1000;
    const demoRecords = [
      { measured_at: now - 24, checkpoint: "출발", right_mm: 520, left_mm: 500, front_mm: 760, width_mm: 1120, slope_deg: 2.1, slope_percent: 3.7, slope_status: "통행 가능", passability: "passable" },
      { measured_at: now - 18, checkpoint: "본관 앞", right_mm: 470, left_mm: 450, front_mm: 620, width_mm: 1020, slope_deg: 3.2, slope_percent: 5.6, slope_status: "통행 가능", passability: "passable" },
      { measured_at: now - 12, checkpoint: "도서관 방향", right_mm: 430, left_mm: 390, front_mm: 520, width_mm: 920, slope_deg: 3.6, slope_percent: 6.3, slope_status: "통행 가능", passability: "caution" },
      { measured_at: now - 7, checkpoint: "경사로 구간", right_mm: 390, left_mm: 400, front_mm: 230, width_mm: 890, slope_deg: 5.8, slope_percent: 10.1, slope_status: "경사 심함", passability: "blocked" },
      { measured_at: now - 2, checkpoint: "도착", right_mm: 510, left_mm: null, front_mm: 700, width_mm: null, slope_deg: 1.4, slope_percent: 2.4, slope_status: "통행 가능", passability: "unknown" },
    ];
    const previewReading = { ...demoRecords[1], measured_at: now };
    $("#demo-banner").hidden = false;
    $("#system-dot").classList.remove("on");
    $("#system-state").textContent = "오프라인 미리보기";
    $("#camera-state").textContent = "카메라 미연결";
    $("#camera-feed").removeAttribute("src");
    $("#drive-feed").removeAttribute("src");
    $("#camera-feed").hidden = true;
    $("#drive-feed").hidden = true;
    $("#camera-offline").textContent = "라즈베리파이 없이 화면 미리보기";
    $("#camera-offline").hidden = false;
    $("#drive-view").classList.add("demo-mode");
    $("#drive-hint").textContent = "오프라인 미리보기 · 실제 조작 불가";
    $("#arm-button").disabled = true;
    $("#arm-button").textContent = "실제 연결 후 조작 가능";
    $("#stop-button").disabled = true;
    $("#manual-state").textContent = "미리보기 전용";
    $("#manual-state").className = "badge amber";
    $("#inspection-state").textContent = "시연용 샘플";
    $("#inspection-state").className = "badge amber";
    $("#inspection-start").disabled = true;
    $("#inspection-stop").disabled = true;
    $("#checkpoint-name").disabled = true;
    $("#checkpoint-mark").disabled = true;
    $("#download-report").disabled = true;
    $("#dataset-start").disabled = true;
    $("#dataset-stop").disabled = true;
    $("#dataset-state").textContent = "오프라인 미리보기에서는 데이터가 저장되지 않습니다.";
    $("#training-state").textContent = "저장 결과 대기";
    $("#model-select").innerHTML = "<option value=\"\">Pi 서버 연결 또는 결과 JSON 불러오기</option>";
    $("#model-select").disabled = true;
    $("#metrics-source").textContent = "오프라인 미리보기에는 모델 결과 API가 연결되지 않습니다. 실제 Pi 서버에 접속하거나 결과 JSON 파일을 불러오세요.";
    updateSensors({ connected: true, reading: previewReading }, true);
    updateRoute(demoRecords);
  }

  tabs.forEach((tab) => tab.addEventListener("click", () => setTab(tab.dataset.tab)));
  $("#arm-button").addEventListener("click", async () => {
    if (armed) return stopAndDisarm();
    try { await postJson("/api/control", { action: "arm" }); setManualState(true); }
    catch (error) { $("#manual-error").textContent = error.message; }
  });
  $("#stop-button").addEventListener("click", stopAndDisarm);
  $("#dataset-start").addEventListener("click", async () => {
    try {
      const trackId = $("#dataset-track").value.trim();
      if (!trackId) throw new Error("트랙 이름을 입력해 주세요.");
      setDatasetStatus(await postJson("/api/dataset/start", { track_id: trackId }));
      $("#manual-error").textContent = "";
    } catch (error) { $("#dataset-state").textContent = error.message; }
  });
  $("#dataset-stop").addEventListener("click", async () => {
    try { setDatasetStatus(await postJson("/api/dataset/stop", {})); }
    catch (error) { $("#dataset-state").textContent = error.message; }
  });
  $("#drive-view").addEventListener("pointerdown", (event) => {
    if (!armed) return;
    event.preventDefault();
    positionFromEvent(event);
    event.currentTarget.setPointerCapture(event.pointerId);
    sendControl("press");
    setManualState(true, true);
  });
  $("#drive-view").addEventListener("pointermove", (event) => {
    if (!driving) return;
    positionFromEvent(event);
    const now = performance.now();
    if (now - lastMoveAt > 80) { lastMoveAt = now; sendControl("move"); }
  });
  const releasePointer = () => {
    if (!driving) return;
    // Pointer release only refreshes the connection watchdog. The last command remains active.
    sendControl("release");
  };
  $("#drive-view").addEventListener("pointerup", releasePointer);
  $("#drive-view").addEventListener("pointercancel", releasePointer);
  window.addEventListener("blur", releasePointer);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stopAndDisarm(); });
  setInterval(() => { if (driving) sendControl("move"); }, 250);

  $("#inspection-start").addEventListener("click", async () => {
    try { await postJson("/api/inspection/start", {}); await refresh(); }
    catch (error) { $("#inspection-state").textContent = error.message; }
  });
  $("#inspection-stop").addEventListener("click", async () => {
    try { await postJson("/api/inspection/stop", {}); await refresh(); }
    catch (error) { $("#inspection-state").textContent = error.message; }
  });
  $("#checkpoint-mark").addEventListener("click", async () => {
    const checkpoint = $("#checkpoint-name").value.trim();
    try { await postJson("/api/inspection/mark", { checkpoint }); $("#checkpoint-name").value = ""; }
    catch (error) { $("#inspection-state").textContent = error.message; }
  });
  $("#download-report").addEventListener("click", () => { window.location.href = "/api/inspection.csv"; });
  $("#metrics-file").addEventListener("change", async (event) => {
    metricFiles = [...(event.target.files || [])];
    const select = $("#model-select");
    select.innerHTML = metricFiles.length
      ? metricFiles.map((file, index) => `<option value="${index}">${escapeHtml(file.name)}</option>`).join("")
      : "<option>결과 JSON을 추가해 주세요</option>";
    select.disabled = metricFiles.length === 0;
    if (metricFiles.length) {
      try { await loadMetrics(metricFiles[0]); }
      catch (error) { $("#metrics-error").textContent = error.message; }
    }
  });
  $("#model-select").addEventListener("change", async (event) => {
    if (event.target.value.startsWith("experiment:")) {
      showExperiment(experimentModels[Number(event.target.value.split(":")[1])]);
      return;
    }
    const file = metricFiles[Number(event.target.value)];
    if (!file) return;
    try { await loadMetrics(file); }
    catch (error) { $("#metrics-error").textContent = error.message; }
  });
  $("#camera-feed").addEventListener("error", () => { $("#camera-offline").hidden = false; });
  $("#camera-feed").addEventListener("load", () => { $("#camera-offline").hidden = true; });
  $("#drive-feed").addEventListener("error", () => { $("#drive-hint").textContent = "GI 카메라 연결 대기"; });
  function updateClock() { $("#clock").textContent = new Date().toLocaleTimeString("ko-KR", { hour12: false }); }
  updateClock();
  setInterval(updateClock, 1000);
  if (new URLSearchParams(window.location.search).get("demo") === "1") {
    initializeOfflinePreview();
  } else {
    $("#camera-feed").src = $("#camera-feed").dataset.liveSrc;
    $("#drive-feed").src = $("#drive-feed").dataset.liveSrc;
    refresh();
    loadRepositoryExperiments();
    setInterval(refresh, 1000);
  }
})();

(() => {
  const $ = id => document.getElementById(id);

  async function request(path, payload) {
    const response = await fetch(path, payload ? {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    } : {cache: "no-store"});

    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    return data;
  }

  function drawLoss(history) {
    const canvas = $("dl-chart");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;

    ctx.clearRect(0, 0, w, h);

    if (!history.length) return;

    const max = Math.max(
      1,
      ...history.map(x => x.train_loss),
      ...history.map(x => x.val_loss)
    );

    function line(key, color) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();

      history.forEach((row, i) => {
        const x = 30 + i * (w - 60) /
                  Math.max(1, history.length - 1);
        const y = h - 25 - row[key] / max * (h - 50);

        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });

      ctx.stroke();
    }

    line("train_loss", "#52bd88");
    line("val_loss", "#ed9950");

    ctx.fillStyle = "#52bd88";
    ctx.fillText("Train Loss", 30, 15);

    ctx.fillStyle = "#ed9950";
    ctx.fillText("Valid Loss", 130, 15);
  }

  async function refreshTraining() {
    try {
      const s = await request("/api/training/status");
      const select = $("dl-dataset");
      const previous = select.value;

      const options = s.datasets.map(d =>
        new Option(`${d.id} (${d.count}장)`, d.id)
      );

      select.replaceChildren(...options);
      if (s.datasets.some(d => d.id === previous)) {
        select.value = previous;
      }

      $("dl-start").disabled = s.running;
      $("dl-stop").disabled = !s.running;

      $("dl-log").textContent = s.log || "학습 로그 대기 중";

      const last = s.history[s.history.length - 1];

      $("dl-progress").value = last
        ? last.epoch / last.total * 100 : 0;

      $("dl-status").textContent = s.running
        ? "모델 학습 중"
        : s.run
          ? (s.exit_code === 0 ? "학습 완료" : "학습 종료")
          : "학습 대기";

      if (last) {
        $("dl-status").textContent +=
          ` · ${last.epoch}/${last.total}` +
          ` · Train ${last.train_loss.toFixed(4)}` +
          ` · Valid ${last.val_loss.toFixed(4)}`;
      }

      drawLoss(s.history);

    } catch (error) {
      $("dl-status").textContent = error.message;
    }
  }

  $("dl-start").onclick = async () => {
    try {
      await request("/api/training/start", {
        dataset: $("dl-dataset").value,
        model_name: $("dl-model-name").value.trim(),
        epochs: Number($("dl-epochs").value)
      });

      await refreshTraining();
    } catch (error) {
      $("dl-status").textContent = error.message;
    }
  };

  $("dl-stop").onclick = async () => {
    try {
      await request("/api/training/stop", {});
      await refreshTraining();
    } catch (error) {
      $("dl-status").textContent = error.message;
    }
  };

  refreshTraining();
  setInterval(refreshTraining, 2000);
})();

(() => {
  const select = document.getElementById("dl-resume-run");
  const button = document.getElementById("dl-resume");
  const status = document.getElementById("dl-status");

  async function refreshResumeRuns() {
    try {
      const response = await fetch("/api/training/status", {
        cache: "no-store"
      });

      if (!response.ok) {
        throw new Error("학습 상태 조회 실패");
      }

      const data = await response.json();
      const runs = data.resumable_runs || [];
      const previous = select.value;

      select.replaceChildren(
        new Option("이전 학습 선택", ""),
        ...runs.map(run =>
          new Option(
            `${run.id} · ${run.epoch}/${run.total} Epoch`,
            run.id
          )
        )
      );

      if (runs.some(run => run.id === previous)) {
        select.value = previous;
      }

      button.disabled = data.running || !select.value;
      select.disabled = data.running;

    } catch (error) {
      button.disabled = true;
    }
  }

  select.addEventListener("change", refreshResumeRuns);

  button.addEventListener("click", async () => {
    button.disabled = true;

    try {
      const response = await fetch("/api/training/resume", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
          run: select.value,
          epochs: Number(
            document.getElementById("dl-epochs").value
          )
        })
      });

      const result = await response.json();

      if (!response.ok) {
        throw new Error(result.error);
      }

      status.textContent = "이전 학습을 이어서 진행합니다.";

    } catch (error) {
      status.textContent = error.message;
    }

    await refreshResumeRuns();
  });

  refreshResumeRuns();
  setInterval(refreshResumeRuns, 2000);
})();

(() => {
  const $ = id => document.getElementById(id);

  const format = value =>
    Number.isFinite(value) ? value.toFixed(2) : "—";

  async function refreshDLResult() {
    try {
      const response = await fetch("/api/training/status", {
        cache: "no-store"
      });

      if (!response.ok) return;

      const data = await response.json();
      const r = data.result;

      $("dl-result-epoch").textContent = r?.epoch ?? "—";
      $("dl-result-loss").textContent = format(r?.best_valid_loss);
      $("dl-result-mae").textContent = format(r?.mae);
      $("dl-result-mse").textContent = format(r?.mse);
      $("dl-result-rmse").textContent = format(r?.rmse);
      $("dl-result-r2").textContent = format(r?.r2);

      $("dl-result-time").textContent = r
        ? `${Math.floor(r.learning_time / 60)}분 ${r.learning_time % 60}초`
        : "—";

      $("dl-result-data").textContent = r
        ? `훈련 ${r.train_count}장 · 검증 ${r.valid_count}장 · 테스트 ${r.test_count}장`
        : "학습 완료 후 결과가 표시됩니다.";

      const rows = (r?.predictions || []).map((p, i) => {
        const row = document.createElement("tr");

        [
          i + 1,
          format(p.actual),
          format(p.predicted),
          format(p.error)
        ].forEach(value => {
          const td = document.createElement("td");
          td.textContent = value;
          row.appendChild(td);
        });

        return row;
      });

      $("dl-predictions").replaceChildren(...rows);

    } catch (error) {
      console.error("학습 결과 조회 실패", error);
    }
  }

  refreshDLResult();
  setInterval(refreshDLResult, 3000);
})();

(() => {
  const $ = id => document.getElementById(id);

  const owner = Array.from(
    crypto.getRandomValues(new Uint8Array(16)),
    x => x.toString(16).padStart(2, "0")
  ).join("");

  let ownsDrive = false;

  async function request(path, payload) {
    const response = await fetch(path, payload ? {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload)
    } : {cache: "no-store"});

    const data = await response.json();

    if (!response.ok) {
      throw new Error(data.error);
    }

    return data;
  }

  async function refreshModels() {
    const data = await request("/api/autonomous/models");
    const select = $("auto-model");
    const previous = select.value;

    select.replaceChildren(
      ...data.models.map(model =>
        new Option(model.name || model.id, model.id)
      )
    );

    if (data.models.some(model => model.id === previous)) {
      select.value = previous;
    }
  }

  $("auto-start").onclick = async () => {
    $("auto-start").disabled = true;

    try {
      await request("/api/autonomous/start", {
        model: $("auto-model").value,
        speed: Number($("auto-speed").value),
        owner,
        detour: $("auto-detour").checked,
        cm_per_sec: Number($("auto-cmps").value),
        deg_per_sec: Number($("auto-dps").value),
        stop_front_mm: Number($("auto-front").value)
      });

      ownsDrive = true;

    } catch (error) {
      $("auto-status").textContent = error.message;
    }
  };

  $("auto-stop").onclick = async () => {
    ownsDrive = false;

    try {
      await request("/api/autonomous/stop", {});
    } catch (error) {
      $("auto-status").textContent = error.message;
    }
  };

  async function refreshStatus() {
    try {
      if (ownsDrive) {
        await request("/api/autonomous/heartbeat", {owner});
      }

      const state = await request("/api/autonomous/status");

      if (!state.active) ownsDrive = false;

      $("auto-status").textContent = state.reason;

      $("auto-prediction").textContent =
        Number.isFinite(state.prediction)
          ? state.prediction.toFixed(2)
          : "—";

      $("auto-start").disabled =
        state.active || !$("auto-model").value;

      $("auto-model").disabled = state.active;
      $("auto-speed").disabled = state.active;
      ["auto-detour", "auto-cmps", "auto-dps", "auto-front"].forEach(id => { $(id).disabled = state.active; });
      const nav = state.nav;
      $("auto-nav").hidden = !nav;
      if (nav) {
        $("nav-phase").textContent = nav.phase || "-";
        $("nav-edge").textContent = nav.edge || "-";
        $("nav-route").textContent = (nav.route || []).join(" → ") || "-";
        $("nav-trace").textContent = (nav.trace || []).join(" → ") || "-";
        $("nav-blocked").textContent = (nav.blocked || []).map(b => `${b.from}→${b.to} (${b.reason})`).join(", ") || "없음";
        $("nav-events").replaceChildren(...(nav.events || []).slice(-6).map(e => { const li = document.createElement("li"); li.textContent = e; return li; }));
      }

    } catch (error) {
      ownsDrive = false;
      $("auto-start").disabled = true;
      $("auto-status").textContent = "서버 연결 끊김";
    }
  }

  refreshModels().then(refreshStatus).catch(console.error);

  setInterval(refreshStatus, 500);
  setInterval(() => {
    if (!ownsDrive) refreshModels().catch(console.error);
  }, 5000);
})();

(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const svg = $("route-reco-map");
  if (!svg) return;
  const NS = "http://www.w3.org/2000/svg";
  const NODE_LABEL = { S: "출발 S", G: "도착 G", X: "교차 X", LL: "LL", LR: "LR", UL: "UL", UR: "UR" };
  let profile = "wheelchair";
  let last = null;

  async function api(path, body) {
    const res = await fetch(path, body === undefined ? { cache: "no-store" } : {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), cache: "no-store"
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "요청 실패");
    return data;
  }

  const px = ([x, y]) => [30 + x * 3, 455 - y * 2.9];
  function el(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text != null) n.textContent = text;
    return n;
  }
  function curve(a, b) {             // 8자 고리처럼 살짝 휘게
    const [x1, y1] = px(a), [x2, y2] = px(b);
    const mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
    const dx = x2 - x1, dy = y2 - y1, len = Math.hypot(dx, dy) || 1;
    const bend = Math.abs(dx) > 20 && Math.abs(dy) > 20 ? 0.18 : 0;
    const side = (mx < 210) ? -1 : 1;
    const cx = mx + side * Math.abs(dy / len) * len * bend, cy = my;
    return `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`;
  }

  function draw(d) {
    svg.replaceChildren();
    const color = { pass: "#50bd87", blocked: "#e66f69", unknown: "#5d6c71" };
    const onRoute = new Set(d.route_edges);
    d.edges.forEach(e => {
      const path = curve(d.nodes[e.a], d.nodes[e.b]);
      if (onRoute.has(e.id)) svg.append(el("path", { d: path, stroke: "#6da6ec", "stroke-width": 16, fill: "none", "stroke-linecap": "round", opacity: .35 }));
      svg.append(el("path", { d: path, stroke: color[e.status], "stroke-width": onRoute.has(e.id) ? 7 : 5, fill: "none",
        "stroke-linecap": "round", "stroke-dasharray": e.status === "unknown" ? "6 7" : (e.source === "example" ? "14 5" : "none") }));
      if (e.status === "blocked") {
        const [x1, y1] = px(d.nodes[e.a]), [x2, y2] = px(d.nodes[e.b]);
        const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
        svg.append(el("circle", { cx, cy, r: 12, fill: "#2f1d1c", stroke: "#e66f69", "stroke-width": 2 }));
        svg.append(el("text", { x: cx, y: cy + 4.5, "text-anchor": "middle", fill: "#e66f69", "font-size": 14, "font-weight": 700 }, "✕"));
        const short = (e.reason || "").split(" (")[0];
        svg.append(el("text", { x: cx + (cx < 210 ? -18 : 18), y: cy + 4, "text-anchor": cx < 210 ? "end" : "start", fill: "#f0a19c", "font-size": 11 }, short));
      }
    });
    Object.entries(d.nodes).forEach(([k, p]) => {
      const [x, y] = px(p);
      const end = k === d.start || k === d.goal;
      svg.append(el("circle", { cx: x, cy: y, r: end ? 13 : 9, fill: end ? "#6da6ec" : "#22323a", stroke: "#dce5e4", "stroke-width": 2 }));
      svg.append(el("text", { x, y: y + (k === "G" ? -20 : k === "S" ? 28 : 4), dx: k === "G" || k === "S" ? 0 : (x < 210 ? -18 : 18),
        "text-anchor": k === "G" || k === "S" ? "middle" : (x < 210 ? "end" : "start"), fill: "#dce5e4", "font-size": 12, "font-weight": 600 }, NODE_LABEL[k] || k));
    });
  }

  function render(d) {
    last = d;
    $("route-profiles").replaceChildren(...Object.entries(d.profiles).map(([id, p]) => {
      const b = document.createElement("button");
      b.className = id === profile ? "active" : "";
      b.innerHTML = `<b></b><small></small>`;
      b.querySelector("b").textContent = p.label;
      b.querySelector("small").textContent = p.avoid_stairs
        ? `폭 ${p.min_width_cm}cm↑ · 경사 ${p.max_slope_deg}°↓ · 계단 X` : "제한 없음";
      b.onclick = () => { profile = id; update(); };
      return b;
    }));
    ["route-start", "route-goal"].forEach(id => {
      const s = $(id), keep = s.value || (id === "route-start" ? "S" : "G");
      if (!s.options.length) s.replaceChildren(...Object.keys(d.nodes).map(k => new Option(NODE_LABEL[k] || k, k)));
      s.value = keep;
    });
    const box = $("route-answer");
    box.className = "route-answer" + (!d.route.length ? " none" : (d.unknown_on_route.length || d.example_on_route.length) ? " warn" : "");
    box.querySelector("b").textContent = d.route.length ? d.route.join(" → ") : "추천 경로 없음";
    box.querySelector("span").textContent = d.message + (d.length_cm ? ` · 약 ${Math.round(d.length_cm)}cm` : "");
    $("route-edge-list").replaceChildren(...d.edges.map(e => {
      const li = document.createElement("li");
      li.className = e.status;
      const name = document.createElement("span");
      name.textContent = `${e.a}–${e.b} ${e.name}`;
      if (e.source === "example") { const t = document.createElement("span"); t.className = "tag"; t.textContent = "예시"; name.append(t); }
      const st = document.createElement("em");
      st.textContent = e.status === "blocked" ? e.reason : e.status === "pass" ? "통과" : "미측정";
      li.append(name, st);
      return li;
    }));
    $("route-example-banner").hidden = !d.has_example;
    $("route-source").textContent = d.measured ? `로봇 실측 ${d.measured}/${d.edges.length}개 길` : (d.has_example ? "예시 데이터" : "측정 대기");
    draw(d);
  }

  async function update() {
    try {
      render(await api("/api/route/recommend", { profile, start: $("route-start").value || "S", goal: $("route-goal").value || "G" }));
    } catch (err) {
      $("route-answer").className = "route-answer none";
      $("route-answer").querySelector("b").textContent = err.message;
    }
  }

  $("route-start").onchange = update;
  $("route-goal").onchange = update;
  $("route-example").onclick = async () => { try { await api("/api/route/example", {}); update(); } catch (e) { $("route-answer").querySelector("span").textContent = e.message; } };
  $("route-reset").onclick = async () => { try { await api("/api/route/reset", {}); } catch (e) { $("route-answer").querySelector("span").textContent = e.message; } update(); };
  update();
  setInterval(() => { if (!$("panel-route").hidden) update(); }, 3000);
})();
