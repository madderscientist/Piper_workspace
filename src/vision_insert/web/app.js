(() => {
  'use strict';

  const STAGE_ORDER = ['approach', 'touchdown', 'search', 'final_push', 'done'];
  const STAGE_LABELS = {
    idle: '待机',
    jog: '独立点动',
    approach: '预接近',
    standoff: '悬停待确认',
    touchdown: '缓降找面',
    search: '力控搜索',
    force_hold: '开环下压',
    final_push: '大力终插',
    done: '完成',
  };

  const $ = (id) => document.getElementById(id);

  let latestStatus = null;
  let statusVersion = 0;
  let noticeUntil = 0;
  let imgNaturalW = 720;
  let imgNaturalH = 480;

  // ------------------------------------------------------------------
  // HTTP API Helpers
  // ------------------------------------------------------------------

  async function apiPost(path, body = {}) {
    try {
      const resp = await fetch(path, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await resp.json();
      if (!resp.ok || data.ok === false) throw new Error(data.error || data.message || `HTTP ${resp.status}`);
      statusVersion++;
      if (data.message) setNotice(data.message);
      return data;
    } catch (err) {
      setNotice(err.message, true);
      throw err;
    }
  }

  function setNotice(text, isError = false, polling = false) {
    if (polling && Date.now() < noticeUntil) return;
    if (!polling) noticeUntil = Date.now() + (isError ? 6000 : 1600);
    const bar = $('notice-bar');
    bar.classList.toggle('error', !!isError);
    $('notice-text').textContent = text;
  }

  // ------------------------------------------------------------------
  // Wrist image and model prediction overlay
  // ------------------------------------------------------------------

  const overlayCanvas = $('vision-overlay');
  const overlayCtx = overlayCanvas.getContext('2d');
  const wristImg = $('wrist-stream');

  function syncCanvasResolution() {
    const w = wristImg.naturalWidth || imgNaturalW || 720;
    const h = wristImg.naturalHeight || imgNaturalH || 480;
    if (w > 0 && h > 0) {
      imgNaturalW = w;
      imgNaturalH = h;
    }
    if (overlayCanvas.width !== imgNaturalW || overlayCanvas.height !== imgNaturalH) {
      overlayCanvas.width = imgNaturalW;
      overlayCanvas.height = imgNaturalH;
      $('camera-stage').style.setProperty('--frame-aspect', imgNaturalW / imgNaturalH);
    }
  }

  function drawArrow(ctx, x0, y0, x1, y1, color, width, label, dashed = false) {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.lineTo(x1, y1);
    ctx.stroke();
    ctx.setLineDash([]);

    const ang = Math.atan2(y1 - y0, x1 - x0);
    const len = Math.hypot(x1 - x0, y1 - y0);
    if (len > 6) {
      const head = Math.min(13, Math.max(7, len * 0.16));
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - head * Math.cos(ang - 0.42), y1 - head * Math.sin(ang - 0.42));
      ctx.lineTo(x1 - head * Math.cos(ang + 0.42), y1 - head * Math.sin(ang + 0.42));
      ctx.closePath();
      ctx.fill();
    }

    if (label && len > 6) {
      ctx.font = 'bold 14px ui-monospace, SFMono-Regular, Menlo, sans-serif';
      const lx = x1 + Math.cos(ang) * 14;
      const ly = y1 + Math.sin(ang) * 14;
      ctx.lineWidth = 3.5;
      ctx.strokeStyle = 'rgba(15, 23, 42, 0.85)';
      ctx.strokeText(label, lx - 10, ly + 5);
      ctx.fillText(label, lx - 10, ly + 5);
    }
    ctx.restore();
  }

  function computeCenterCrop43(w, h) {
    const scale = Math.floor(Math.min(w / 4, h / 3));
    const wc = 4 * scale, hc = 3 * scale;
    return { x0: Math.floor((w - wc) / 2), y0: Math.floor((h - hc) / 2), wc, hc };
  }

  function drawVisionOverlay() {
    syncCanvasResolution();
    const ctx = overlayCtx;
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    // 0. Dashed 4:3 (640x480) center-crop region actually sent to POST /predict
    const crop = computeCenterCrop43(overlayCanvas.width, overlayCanvas.height);
    if (crop.wc !== overlayCanvas.width || crop.hc !== overlayCanvas.height) {
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
      ctx.lineWidth = 1.6;
      ctx.setLineDash([8, 6]);
      ctx.strokeRect(crop.x0 + 1, crop.y0 + 1, crop.wc - 2, crop.hc - 2);
      ctx.setLineDash([]);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
      ctx.fillRect(crop.x0 + 8, crop.y0 + 8, 230, 22);
      ctx.fillStyle = '#7dd3fc';
      ctx.font = '600 12px ui-monospace, SFMono-Regular, Menlo, sans-serif';
      ctx.fillText(`模型裁剪区 4:3 (${crop.wc}×${crop.hc}→640×480)`, crop.x0 + 13, crop.y0 + 23);
      ctx.restore();
    }

    const vi = latestStatus && latestStatus.vision_insert;
    const pred = vi && !vi.vision_last_error && vi.last_prediction;
    if (pred?.plug_uv && pred.hole_uv) {
      const [pu, pv] = pred.plug_uv;
      const [hu, hv] = pred.hole_uv;

      if (pred.socket_quad_uv) {
        const [first, ...corners] = pred.socket_quad_uv;
        ctx.save();
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(...first);
        for (const point of corners) ctx.lineTo(...point);
        ctx.closePath();
        ctx.stroke();
        ctx.restore();
      }
      if (pred.tool_axes_uv) {
        drawArrow(ctx, pu, pv, ...pred.tool_axes_uv[0], '#ef4444', 2.8, '+X');
        drawArrow(ctx, pu, pv, ...pred.tool_axes_uv[1], '#10b981', 2.8, '+Y');
      }
      drawArrow(ctx, pu, pv, hu, hv, '#f59e0b', 2.8, '', true);
      // Plug center marker (cyan)
      ctx.save();
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(pu, pv, 8, 0, Math.PI * 2);
      ctx.stroke();
      // Hole center marker (amber)
      ctx.strokeStyle = '#fbbf24';
      ctx.beginPath();
      ctx.moveTo(hu - 9, hv); ctx.lineTo(hu + 9, hv);
      ctx.moveTo(hu, hv - 9); ctx.lineTo(hu, hv + 9);
      ctx.stroke();
      ctx.restore();
    }
  }

  // ------------------------------------------------------------------
  // Real-Time Force & Depth Canvas Chart
  // ------------------------------------------------------------------

  const chartCanvas = $('force-chart');
  const chartCtx = chartCanvas.getContext('2d');

  function drawForceChart(samples) {
    const w = chartCanvas.width;
    const h = chartCanvas.height;
    const ctx = chartCtx;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, w, h);

    // Horizontal grid lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const y = (h / 5) * i;
      ctx.beginPath();
      ctx.moveTo(46, y);
      ctx.lineTo(w - 14, y);
      ctx.stroke();
    }

    if (!samples || samples.length < 2) {
      ctx.fillStyle = '#64748b';
      ctx.font = '13px sans-serif';
      ctx.fillText('下压时显示 Fz 实测力（绿）与标称力（蓝虚线）', 60, h / 2 + 4);
      return;
    }

    let maxF = 4.0, minF = -1.0;
    for (const s of samples) {
      maxF = Math.max(maxF, s.fz_n, s.target_f_n);
      minF = Math.min(minF, s.fz_n, s.target_f_n);
    }
    maxF = Math.ceil(maxF * 1.15);
    minF = Math.floor(minF);

    const mapX = (i) => 46 + (i / Math.max(1, samples.length - 1)) * (w - 60);
    const mapY = (val) => h - 18 - ((val - minF) / (maxF - minF)) * (h - 32);

    // Y axis ticks
    ctx.fillStyle = '#94a3b8';
    ctx.font = '11px ui-monospace, monospace';
    [minF, 0, maxF / 2, maxF].forEach((v) => {
      ctx.fillText(`${v.toFixed(1)}N`, 4, mapY(v) + 4);
    });

    // Target force curve (dashed sky blue)
    ctx.save();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    samples.forEach((s, i) => {
      const x = mapX(i), y = mapY(s.target_f_n || 0);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // Measured Fz curve (solid emerald)
    ctx.save();
    ctx.strokeStyle = '#34d399';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    samples.forEach((s, i) => {
      const x = mapX(i), y = mapY(s.fz_n || 0);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();

    // Legend
    ctx.fillStyle = '#34d399';
    ctx.fillText('— 实测 Fz', w - 165, 16);
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('-- 标称力', w - 85, 16);
  }

  // ------------------------------------------------------------------
  // UI Rendering From /api/status
  // ------------------------------------------------------------------

  function parseKpText(text) {
    const vals = text.split(',').map((s) => s.trim() ? Number(s) : NaN);
    if (vals.length !== 6 || vals.some((v) => !Number.isFinite(v) || v < 0)) {
      throw new Error('刚度需要 6 个非负数字，用逗号分隔');
    }
    return vals;
  }

  function renderVisionResultBar(vi) {
    const bar = $('vision-result-bar');
    if (vi.vision_last_error) {
      bar.textContent = `视觉状态：${vi.vision_last_error}`;
      return;
    }
    const pred = vi.last_prediction;
    const mapped = vi.last_mapped_delta;
    const dec = vi.last_decision;
    if (!pred) {
      let text = vi.config.vision_configured
        ? `已配置模型地址：${vi.config.vision_url}（等待请求）`
        : '请先设置视觉模型 HTTP 地址';
      if (!(vi.config.opening_side_mm > 0)) text += '；请设置插孔 Box 实际边长 (mm)';
      bar.textContent = text;
      return;
    }
    let text = `像素 (Δu=${pred.du_px.toFixed(1)}, Δv=${pred.dv_px.toFixed(1)} px, yaw=${pred.angle_deg.toFixed(1)}°)`;
    if (mapped) {
      const mapping = pred.source === 'http' ? '逐帧 Box' : '手动输入';
      text += ` → ${mapping} (ΔX=${mapped.dx_mm >= 0 ? '+' : ''}${mapped.dx_mm.toFixed(2)}, ` +
        `ΔY=${mapped.dy_mm >= 0 ? '+' : ''}${mapped.dy_mm.toFixed(2)} mm, ` +
        `顺时针=${mapped.cw_deg >= 0 ? '+' : ''}${mapped.cw_deg.toFixed(1)}°)`;
    } else if (pred.source === 'http') {
      text += ' → 未换算：请设置插孔 Box 实际边长 (mm)';
    }
    if (pred.model_latency_ms != null) {
      text += ` | 推理 ${pred.model_latency_ms.toFixed(0)} ms (往返 ${pred.latency_ms.toFixed(0)} ms)`;
    } else if (pred.latency_ms > 0) {
      text += ` | 往返 ${pred.latency_ms.toFixed(0)} ms`;
    }
    if (dec) {
      text += ` | 决策 [${dec.axis.toUpperCase()}]`;
      if (dec.reversed_axes.length) text += ` ${dec.reversed_axes.join('+').toUpperCase()} 从实测重算`;
      if (dec.halved) text += ` ${dec.halved_axes.join('+').toUpperCase()} 折半`;
    }
    bar.textContent = text;
  }

  function renderVisionHealthBar(vi) {
    const bar = $('vision-health-bar');
    const h = vi && vi.vision_health;
    if (!h) {
      bar.textContent = '服务状态：未检测（服务开启后可点击「检查连通」访问 GET /health）';
      return;
    }
    if (h.ok) {
      bar.textContent = `服务在线 (${h.checked_at})：${h.task} · ${h.device || ''} · ${h.model_id || ''} · ${h.lora_dir || ''} (${h.latency_ms || 0} ms)`;
    } else {
      bar.textContent = `服务未连通 (${h.checked_at})：${h.error || '请确认视觉服务已启动'}`;
    }
  }

  const configFields = {
    vision_url: 'input-vision-url', vision_timeout_s: 'input-vision-timeout',
    opening_side_mm: 'input-opening-side',
    search_force_n: 'input-search-force', push_force_n: 'input-push-force', touch_force_n: 'input-touch-force',
    standoff_mm: 'input-standoff', target_depth_offset_mm: 'input-target-depth',
    step_xy_mm: 'input-step-xy', min_step_xy_mm: 'input-min-step-xy', max_step_rot_deg: 'input-max-rot',
    pos_deadband_mm: 'input-pos-deadband', angle_deadband_deg: 'input-angle-deadband',
    settle_wait_s: 'input-settle-wait', step_mode: 'select-step-mode', on_done_action: 'select-done-action',
    approach_speed_mm_s: 'input-approach-speed', touch_speed_mm_s: 'input-touch-speed', step_duration_s: 'input-step-dur',
    auto_tare_at_standoff: 'chk-auto-tare',
    search_kp: 'input-search-kp', push_kp: 'input-push-kp',
  };
  const tipFields = ['input-tip-x-cm', 'input-tip-y-cm', 'input-tip-z-cm'];
  const dirty = new Set();
  document.addEventListener('input', e => dirty.add(e.target.id));

  function syncInput(id, value) {
    const el = $(id);
    if (dirty.has(id) || document.activeElement === el) return;
    if (el.type === 'checkbox') el.checked = value;
    else el.value = Array.isArray(value) ? value.join(', ') : value;
  }

  function updateButtons() {
    const vi = latestStatus?.vision_insert;
    const canStep = latestStatus?.policy.mode === 'vision_insert' && ['search', 'force_hold'].includes(vi.stage);
    $('btn-query-step').disabled = !canStep || !(vi?.config?.opening_side_mm > 0) || !!vi?.vision_busy || vi?.step_ready === false;
    $('btn-query-once').disabled = !!vi?.vision_busy;
    $('btn-force-push').disabled = !canStep;
    $('btn-start-approach').disabled = !latestStatus?.goal;
    $('btn-touchdown').disabled = vi?.stage !== 'standoff';
  }

  function renderStatus(data) {
    latestStatus = data;
    const arm = data.arm || {};
    const wrench = data.wrench || {};
    const pol = data.policy || {};
    const vi = data.vision_insert || {};

    $('can-badge').textContent = `${arm.id || 'arm'} · ${arm.can_port || ''}`;
    $('conn-pill').dataset.state = arm.online ? 'online' : 'offline';
    $('conn-pill').textContent = arm.online ? '遥测在线' : '等待遥测';
    $('power-pill').dataset.state = arm.power_state || 'unknown';
    $('power-pill').textContent = arm.power_state === 'enabled' ? '已使能' : (arm.power_state === 'disabled' ? '已失能' : '使能未知');
    $('mode-pill').dataset.mode = pol.mode || 'idle';
    $('mode-pill').textContent = `模式：${pol.mode || 'idle'}`;
    $('stage-pill').dataset.stage = vi.stage || 'idle';
    $('stage-pill').textContent = `阶段：${STAGE_LABELS[vi.stage] || vi.stage || '待机'}`;

    if (pol.status_message) {
      setNotice(pol.status_message, !!pol.last_error, true);
    }

    // Camera status
    $('camera-status-badge').textContent = !vi.wrist_preview_enabled ? '预览已暂停'
      : vi.camera_online ? `相机在线 (${vi.camera_size.join('×')})` : '相机等待中';
    $('btn-toggle-camera').textContent = vi.wrist_preview_enabled ? '暂停预览' : '开启预览';

    // HUD readouts
    $('img-rot-val').textContent = `${vi.gizmo.image_rot_deg}°`;
    $('hud-tool-cw').textContent = vi.tool_cw_deg != null ? `${vi.tool_cw_deg >= 0 ? '+' : ''}${vi.tool_cw_deg.toFixed(1)}°` : '—';
    $('hud-model-cw').textContent = vi.last_mapped_delta && !vi.vision_last_error
      ? `${vi.last_mapped_delta.cw_deg >= 0 ? '+' : ''}${vi.last_mapped_delta.cw_deg.toFixed(1)}°` : '—';

    for (const [field, id] of Object.entries(configFields)) syncInput(id, vi.config[field]);
    if (pol.tip_offset_cm) tipFields.forEach((id, i) => syncInput(id, pol.tip_offset_cm[i]));
    syncInput('select-wrench-source', wrench.source);
    syncInput('input-grip-effort', data.gripper.effort);
    $('grip-effort-val').textContent = Number($('input-grip-effort').value).toFixed(2);
    updateButtons();

    // Gripper & Goal
    $('grip-actual-mm').textContent = arm.gripper_width_mm != null ? `${arm.gripper_width_mm.toFixed(1)} mm` : '— mm';
    if (data.goal) {
      $('goal-badge').textContent = '孔位：已记录';
      const p = data.goal.position_mm || [0, 0, 0];
      const ax = data.goal.insertion_axis_b || [0, 0, -1];
      $('recorded-summary').textContent =
        `孔底 B系: [${p.map((v) => v.toFixed(1)).join(', ')}] mm | 插入轴: [${ax.map((v) => v.toFixed(2)).join(', ')}]`;
    } else {
      $('goal-badge').textContent = '孔位：未记录';
      $('recorded-summary').textContent = '尚未记录孔位：请先夹紧插头，在零力拖动下插入孔中并点击「记录孔位」。';
    }

    // KPIs
    const tipF = wrench.tip_t || [0, 0, 0, 0, 0, 0];
    $('kpi-fz').textContent = `${Number(tipF[2] || 0).toFixed(2)} N`;
    $('kpi-target-f').textContent = `${Number(vi.active_target_force_n || 0).toFixed(2)} N`;
    $('kpi-press-offset').textContent = `${Number(vi.press_offset_mm || 0).toFixed(2)} mm`;
    $('kpi-drop').textContent = vi.drop_below_board_mm != null ? `${vi.drop_below_board_mm.toFixed(2)} mm` : '—';
    $('kpi-z-hole').textContent = vi.z_h_mm != null ? `${vi.z_h_mm.toFixed(2)} mm` : '—';
    const caps = (vi.planner && vi.planner.step_cap) || { x: 5, y: 5 };
    $('kpi-step-cap').textContent = `${Number(caps.x).toFixed(2)} / ${Number(caps.y).toFixed(2)} mm`;

    const srcHz = wrench.source === 'paxini' ? wrench.paxini_hz : wrench.estimated_hz;
    $('rate-badge').textContent = `${Number(pol.rate_hz || 0).toFixed(0)} Hz · ${wrench.source || 'paxini'} ${Number(srcHz || 0).toFixed(0)} Hz`;

    // Stage stepper highlight
    const activeIdx = STAGE_ORDER.indexOf({ standoff: 'approach', force_hold: 'search' }[vi.stage] || vi.stage);
    document.querySelectorAll('#stage-stepper .stage-node').forEach((el) => {
      const idx = STAGE_ORDER.indexOf(el.dataset.stage);
      if (el.dataset.stage === 'search') el.textContent = '3. 力控逐步对齐';
      el.classList.toggle('active', idx === activeIdx && activeIdx >= 0);
      el.classList.toggle('done', vi.stage !== 'force_hold' && activeIdx > idx && idx >= 0);
    });

    renderVisionHealthBar(vi);
    renderVisionResultBar(vi);
    drawForceChart(vi.force_history || []);
    drawVisionOverlay();

    // Logs
    const logs = data.logs || [];
    const logBox = $('log-box');
    const html = logs.slice(-25).reverse().map((l) => (
      `<div class="log-row"><span class="log-time">${l.time}</span><span class="log-lvl-${l.level}">[${l.level}]</span><span>${escapeHtml(l.msg)}</span></div>`
    )).join('');
    if (logBox.dataset.lastHtml !== html) {
      logBox.dataset.lastHtml = html;
      logBox.innerHTML = html;
    }
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // ------------------------------------------------------------------
  // Button & Input Bindings
  // ------------------------------------------------------------------

  $('btn-enable').onclick = () => apiPost('/api/power', { enable: true }).catch(() => {});
  $('btn-disable').onclick = () => cancelRun('/api/power', { enable: false });

  let rotationWrite = Promise.resolve();
  function rotateImage(deg) {
    if (!latestStatus) return setNotice('等待相机配置加载', true);
    modelInput.hidden = true;
    modelInput.removeAttribute('src');
    const request = rotationWrite.catch(() => {}).then(async () => {
      const angle = latestStatus.vision_insert.gizmo.image_rot_deg;
      const result = await apiPost('/api/gizmo', { image_rot_deg: (angle + deg) % 360 });
      const vi = latestStatus.vision_insert;
      vi.gizmo = result.gizmo;
      $('img-rot-val').textContent = `${vi.gizmo.image_rot_deg}°`;
      vi.last_prediction = vi.last_mapped_delta = vi.last_decision = null;
      drawVisionOverlay();
    });
    rotationWrite = request;
    request.catch(() => {}).finally(() => {
      if (rotationWrite === request) rotationWrite = Promise.resolve();
    });
  }
  $('btn-img-rot-cw').onclick = () => rotateImage(90);
  $('btn-img-rot-180').onclick = () => rotateImage(180);

  const modelInput = $('model-input-preview');
  $('btn-model-input').onclick = async () => {
    try {
      await rotationWrite;
      modelInput.hidden = true;
      modelInput.src = `/api/vision/input.png?t=${Date.now()}`;
    } catch (err) { setNotice(err.message, true); }
  };
  modelInput.onload = () => { modelInput.hidden = false; };
  modelInput.onerror = () => setNotice('无法获取模型输入预览，请检查腕部相机', true);

  $('btn-toggle-camera').onclick = () => {
    const currentlyOn = latestStatus && latestStatus.vision_insert ? latestStatus.vision_insert.wrist_preview_enabled : true;
    apiPost('/api/wrist/preview', { enabled: !currentlyOn }).catch(() => {});
  };

  // Manual 3-DOF jogs
  const jogStepMm = () => Number($('input-jog-mm').value);
  const jogStepDeg = () => Number($('input-jog-deg').value);
  $('btn-jog-cw').onclick = () => apiPost('/api/vision_insert/jog', { cw_deg: jogStepDeg() }).catch(() => {});
  $('btn-jog-ccw').onclick = () => apiPost('/api/vision_insert/jog', { cw_deg: -jogStepDeg() }).catch(() => {});
  $('btn-jog-xp').onclick = () => apiPost('/api/vision_insert/jog', { dx_mm: jogStepMm() }).catch(() => {});
  $('btn-jog-xm').onclick = () => apiPost('/api/vision_insert/jog', { dx_mm: -jogStepMm() }).catch(() => {});
  $('btn-jog-yp').onclick = () => apiPost('/api/vision_insert/jog', { dy_mm: jogStepMm() }).catch(() => {});
  $('btn-jog-ym').onclick = () => apiPost('/api/vision_insert/jog', { dy_mm: -jogStepMm() }).catch(() => {});

  // Vision settings and model queries
  $('btn-save-vision-url').onclick = () => applyConfig(['vision_url']).catch(() => {});
  $('btn-save-opening-side').onclick = () => applyConfig(['opening_side_mm']).catch(() => {});
  $('btn-check-health').onclick = async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      await applyConfig(['vision_url']);
      await apiPost('/api/vision/health', { timeout_s: 5.0 });
    } catch (_) {} finally { btn.disabled = false; }
  };
  async function queryVision(execute_step) {
    const version = runVersion;
    try {
      await rotationWrite;
      await applyConfig(['vision_url', 'vision_timeout_s', 'opening_side_mm']);
      if (version !== runVersion) return;
      await apiPost('/api/vision/query', { execute_step });
    } catch (err) { setNotice(err.message, true); }
  }
  $('btn-query-once').onclick = () => queryVision(false);
  $('btn-query-step').onclick = () => queryVision(true);

  // Gripper, drag, hole recording & tare
  $('btn-grip-close').onclick = () => apiPost('/api/gripper', {
    action: 'close', effort: Number($('input-grip-effort').value),
  }).catch(() => {});
  $('btn-grip-open').onclick = () => apiPost('/api/gripper', {
    action: 'open', effort: Number($('input-grip-effort').value),
  }).catch(() => {});
  $('btn-grip-release').onclick = () => apiPost('/api/gripper', { action: 'release' }).catch(() => {});
  $('input-grip-effort').oninput = () => {
    $('grip-effort-val').textContent = Number($('input-grip-effort').value).toFixed(2);
  };
  $('input-grip-effort').onchange = () => apiPost('/api/gripper', {
    action: 'effort', effort: Number($('input-grip-effort').value),
  }).finally(() => dirty.delete('input-grip-effort')).catch(() => {});

  $('btn-enter-drag').onclick = () => cancelRun('/api/drag');
  async function submitTip(path) {
    try {
      const offset = tipFields.map(numeric);
      await apiPost(path, { tip_offset_cm: offset });
      tipFields.forEach((id, i) => { if ($(id).valueAsNumber === offset[i]) dirty.delete(id); });
    } catch (err) { setNotice(err.message, true); }
  }
  $('btn-apply-tip').onclick = () => submitTip('/api/parameters');
  $('btn-record-goal').onclick = () => submitTip('/api/goal/record');
  $('btn-clear-goal').onclick = () => apiPost('/api/goal/clear').catch(() => {});
  $('btn-tare-wrench').onclick = () => apiPost('/api/wrench/tare').catch(() => {});
  $('select-wrench-source').onchange = () => apiPost('/api/wrench/source', {
    source: $('select-wrench-source').value,
  }).finally(() => dirty.delete('select-wrench-source')).catch(() => {});

  // Apply press / search / push configuration
  function numeric(id) {
    const v = $(id).valueAsNumber;
    if (!Number.isFinite(v)) throw new Error(`请输入有效数字：${$(id).labels[0]?.textContent || id}`);
    return v;
  }

  let configWrite = Promise.resolve();
  async function applyConfig(fields = Object.keys(configFields)) {
    try {
      const body = {};
      const edits = new Map();
      for (const field of fields) {
        const el = $(configFields[field]);
        if (!dirty.has(el.id)) continue;
        edits.set(el, el.type === 'checkbox' ? el.checked : el.value);
        body[field] = el.type === 'number' ? numeric(el.id) : el.type === 'checkbox' ? el.checked
          : field.endsWith('_kp') ? parseKpText(el.value) : el.value.trim();
      }
      if (edits.size) {
        configWrite = configWrite.catch(() => {}).then(() => apiPost('/api/vision/config', body));
      }
      const request = configWrite;
      try {
        await request;
      } finally {
        if (request === configWrite) configWrite = Promise.resolve();
      }
      for (const [el, value] of edits) {
        if ((el.type === 'checkbox' ? el.checked : el.value) === value) dirty.delete(el.id);
      }
    } catch (e) {
      setNotice(e.message, true);
      throw e;
    }
  }

  $('btn-apply-config').onclick = () => applyConfig().catch(() => {});
  for (const [field, id] of Object.entries(configFields)) {
    if ($(id).type === 'checkbox') $(id).onchange = () => applyConfig([field]).catch(() => dirty.delete(id));
  }

  // Flow controls
  let runVersion = 0;
  async function startRun(start_stage) {
    const version = ++runVersion;
    try {
      await Promise.all([rotationWrite, applyConfig()]);
      if (version === runVersion) await apiPost('/api/vision_insert/start', { start_stage, manual: true });
    } catch (err) { setNotice(err.message, true); }
  }
  function cancelRun(path, body) {
    runVersion++;
    return apiPost(path, body).catch(() => {});
  }
  $('btn-start-approach').onclick = () => startRun('approach');
  $('btn-touchdown').onclick = () => apiPost('/api/vision_insert/touchdown').catch(() => {});

  $('btn-force-push').onclick = () => apiPost('/api/vision_insert/force_push').catch(() => {});
  $('btn-stop-hold').onclick = () => cancelRun('/api/vision_insert/stop', { mode: 'hold' });
  $('btn-stop-drag').onclick = () => cancelRun('/api/vision_insert/stop', { mode: 'drag' });

  // ------------------------------------------------------------------
  // Initial Load & Telemetry Polling Loop
  // ------------------------------------------------------------------

  wristImg.addEventListener('load', drawVisionOverlay);
  wristImg.addEventListener('error', () => {
    setTimeout(() => { wristImg.src = '/api/stream/wrist'; }, 1000);
  });
  updateButtons();
  drawVisionOverlay();

  async function poll() {
    try {
      const version = statusVersion;
      const resp = await fetch('/api/status', { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (version === statusVersion) renderStatus(data);
    } catch (_) {
      $('conn-pill').dataset.state = 'offline';
      $('conn-pill').textContent = '连接中断';
    }
    setTimeout(poll, 160);
  }
  poll();
})();
