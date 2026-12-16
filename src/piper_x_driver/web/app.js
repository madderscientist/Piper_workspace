(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);

  const HISTORY_MAX = 360;

  const state = {
    armId: null,
    lastData: null,
    history: [],
    historySeq: null,
    posStepMm: 10,
    rotStepDeg: 5,
    plane: 'xy',
    syncedAdmArm: null,
    syncedPoseArm: null,
    syncedSpringArm: null,
    admFormDirty: false,
  };

  function setNotice(text, level = '') {
    const bar = $('notice-bar');
    bar.className = 'notice-bar' + (level ? ' ' + level : '');
    $('notice-text').textContent = text;
  }

  async function api(method, url, body = null) {
    const opts = { method, headers: {} };
    if (body !== null) {
      opts.headers['Content-Type'] = 'application/json';
      opts.body = JSON.stringify(body);
    }
    const res = await fetch(url, opts);
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.ok === false) {
      throw new Error(data.error || data.message || `HTTP ${res.status}`);
    }
    return data;
  }

  function armUrl(action) {
    return `/api/arm/${encodeURIComponent(state.armId)}/${action}`;
  }

  function num(id) {
    const v = parseFloat($(id).value);
    return Number.isFinite(v) ? v : 0;
  }

  function setVal(id, val, digits = 3) {
    const el = $(id);
    if (!el || val === null || val === undefined) return;
    const rounded = Number(val).toFixed(digits).replace(/\.?0+$/, '');
    el.value = rounded === '-0' ? '0' : rounded;
  }

  // [domId, admKey, digits, fallback, affectsPreview]
  const ADM_FIELDS = [
    ['adm-mass',         'mass_kg',           3, undefined, true],
    ['adm-inertia',      'inertia_kgm2',      4, undefined, true],
    ['adm-zeta',         'damping_ratio',     3, undefined, true],
    ['adm-vel-ff',       'vel_ff_lpf_hz',     2, 0,         true],
    ['adm-accel-ff',     'accel_ff_gain',     2, 0.5,       false],
    ['adm-inner-kp-pos', 'inner_kp_pos',      1, undefined, true],
    ['adm-inner-kp-rot', 'inner_kp_rot',      2, undefined, true],
    ['adm-dpos',         'damping_pos',       2, undefined, true],
    ['adm-drot',         'damping_rot',       3, undefined, true],
    ['adm-mindpos',      'min_damping_pos',   2, 20,        true],
    ['adm-mindrot',      'min_damping_rot',   3, 1,         true],
    ['adm-lpf',          'wrench_lpf_hz',     1, undefined, true],
    ['adm-timeout',      'wrench_timeout_s',  3, undefined, false],
    ['adm-fdz',          'force_deadzone_n',  3, undefined, false],
    ['adm-tdz',          'torque_deadzone_nm',4, undefined, false],
    ['adm-vmax',         'max_vel_mps',       3, undefined, false],
    ['adm-wmax',         'max_omega_radps',   3, undefined, false],
    ['adm-plag',         'max_pos_lag_m',     4, undefined, false],
    ['adm-rlag',         'max_rot_lag_rad',   3, undefined, false],
  ];

  const sliderPairs = [
    ['adm-mass-range', 'adm-mass'],
    ['adm-inertia-range', 'adm-inertia'],
  ];
  for (const [rId, nId] of sliderPairs) {
    $(rId).addEventListener('input', () => { $(nId).value = $(rId).value; state.admFormDirty = true; updateDerivedPreview(); });
    $(nId).addEventListener('input', () => { $(rId).value = $(nId).value; state.admFormDirty = true; updateDerivedPreview(); });
  }

  function syncSlidersFromNumbers() {
    for (const [rId, nId] of sliderPairs) {
      $(rId).value = $(nId).value;
    }
  }

  for (let i = 0; i < 6; i++) {
    $(`kp-${i}`).addEventListener('input', () => {
      if ($(i < 3 ? 'kp-sync-pos' : 'kp-sync-rot').checked) {
        const val = $(`kp-${i}`).value;
        const start = i < 3 ? 0 : 3;
        for (let j = start; j < start + 3; j++) {
          if (j !== i) $(`kp-${j}`).value = val;
        }
      }
      state.admFormDirty = true;
      updateDerivedPreview();
    });
  }
  for (const [id, , , , affectsPreview] of ADM_FIELDS) {
    if (!affectsPreview || id === 'adm-mass' || id === 'adm-inertia') continue;
    $(id).addEventListener('input', () => {
      state.admFormDirty = true;
      updateDerivedPreview();
    });
  }

  function autoVelFfCutoffHz(wrenchLpfHz, innerKp, effInertia) {
    const twoPi = 2 * Math.PI;
    const tauW = wrenchLpfHz > 0 ? 1 / (twoPi * wrenchLpfHz) : 0;
    const tauLoop = Math.max(0.021 + tauW, 1e-3);
    const fDelay = 1 / (2 * twoPi * tauLoop);
    const omegaIn = Math.min(Math.sqrt(Math.max(innerKp, 0) / Math.max(effInertia, 1e-4)), 22.0);
    const fInner = (0.8 * omegaIn) / twoPi;
    return Math.max(0, Math.min(fDelay, fInner));
  }

  function formatFfCutoffs(cfgHz, fcPos, fcRot) {
    if (cfgHz < 0) return '已关闭';
    const tag = cfgHz > 0 ? '手动' : '经验初值';
    const bw3 = (0.6436 * fcPos).toFixed(2);
    return `${fcPos.toFixed(2)} / ${fcRot.toFixed(2)} Hz（-3dB≈${bw3} Hz，${tag}）`;
  }

  function updateDerivedPreview() {
    const arm = state.lastData?.arm || null;
    const adm = arm?.control_state?.admittance || null;
    const cmdKp = Array.isArray(arm?.command?.kp) && arm.command.kp.length === 6 ? arm.command.kp : null;
    const useLive = !state.admFormDirty && !!(adm && adm.enabled && adm.initialized);

    const mEff = adm?.m_eff_kg > 0 ? adm.m_eff_kg : 1.5;
    const iEff = adm?.i_eff_kgm2 > 0 ? adm.i_eff_kgm2 : 0.03;

    let mV, dV, dW, kpPosAxes, kpRotAxes, innerKpPosEff, fcPos, fcRot, velFfCfg;
    if (useLive) {
      mV = Math.max(Number(adm.mass_kg) || 2.0, 0.2);
      dV = Number(adm.damping_pos_eff) || 0;
      dW = Number(adm.damping_rot_eff) || 0;
      kpPosAxes = cmdKp ? cmdKp.slice(0, 3) : [num('kp-0'), num('kp-1'), num('kp-2')];
      kpRotAxes = cmdKp ? cmdKp.slice(3, 6) : [num('kp-3'), num('kp-4'), num('kp-5')];
      const baseInnerPos = Number(adm.inner_kp_pos) || 800;
      innerKpPosEff = kpPosAxes.reduce((acc, k) => acc + Math.max(baseInnerPos, Math.max(k, 0)), 0) / 3;
      velFfCfg = Number(adm.vel_ff_lpf_hz ?? 0);
      fcPos = Number(adm.vel_ff_cutoff_pos_hz) || 0;
      fcRot = Number(adm.vel_ff_cutoff_rot_hz) || 0;
      $('drv-source').textContent = '驱动生效中（实时遥测）';
    } else {
      mV = Math.max(num('adm-mass'), 0.2);
      const iV = Math.max(num('adm-inertia'), 0.005);
      const zeta = Math.max(num('adm-zeta'), 0.1);
      kpPosAxes = [num('kp-0'), num('kp-1'), num('kp-2')].map((k) => Math.max(k, 0));
      kpRotAxes = [num('kp-3'), num('kp-4'), num('kp-5')].map((k) => Math.max(k, 0));
      const kpPosMean = (kpPosAxes[0] + kpPosAxes[1] + kpPosAxes[2]) / 3;
      const kpRotMean = (kpRotAxes[0] + kpRotAxes[1] + kpRotAxes[2]) / 3;
      const dPosManual = num('adm-dpos');
      const dRotManual = num('adm-drot');
      const minDPos = Math.max(num('adm-mindpos'), 0);
      const minDRot = Math.max(num('adm-mindrot'), 0);
      dV = dPosManual > 0 ? dPosManual : Math.max(minDPos, 2 * zeta * Math.sqrt(mV * kpPosMean));
      dW = dRotManual > 0 ? dRotManual : Math.max(minDRot, 2 * zeta * Math.sqrt(iV * kpRotMean));

      // 与 C++ 保持完全一致：逐轴 max(inner_kp, outer_kp_i) 后取三轴均值
      const baseInnerPos = Math.max(num('adm-inner-kp-pos'), 1);
      const baseInnerRot = Math.max(num('adm-inner-kp-rot'), 0.5);
      innerKpPosEff = kpPosAxes.reduce((acc, k) => acc + Math.max(baseInnerPos, k), 0) / 3;
      const innerKpRotEff = kpRotAxes.reduce((acc, k) => acc + Math.max(baseInnerRot, k), 0) / 3;

      velFfCfg = num('adm-vel-ff');
      const wrenchLpf = num('adm-lpf');
      if (velFfCfg < 0) {
        fcPos = 0; fcRot = 0;
      } else if (velFfCfg > 0) {
        fcPos = velFfCfg; fcRot = velFfCfg;
      } else {
        fcPos = autoVelFfCutoffHz(wrenchLpf, innerKpPosEff, mEff);
        fcRot = autoVelFfCutoffHz(wrenchLpf, innerKpRotEff, iEff);
      }
      $('drv-source').textContent = state.admFormDirty ? '草稿预览（未应用）' : '本地估算（导纳未激活）';
    }

    const kpPosMean = (kpPosAxes[0] + kpPosAxes[1] + kpPosAxes[2]) / 3;
    const fOut = kpPosMean > 0 ? Math.sqrt(kpPosMean / mV) / (2 * Math.PI) : 0;
    const fIn = Math.min(Math.sqrt(Math.max(innerKpPosEff, 1) / mEff), 22.0) / (2 * Math.PI);

    $('drv-damp').textContent = `${dV.toFixed(1)} N·s/m  /  ${dW.toFixed(2)} Nm·s/rad`;
    $('drv-bw').textContent = `${fOut.toFixed(2)} Hz  /  ${fIn.toFixed(2)} Hz`;
    $('drv-ff').textContent = formatFfCutoffs(velFfCfg, fcPos, fcRot);

    const warns = [];
    if (fOut > fIn * 0.95) {
      warns.push(`外环固有频率 (${fOut.toFixed(2)} Hz) 已接近/超过内环代理上限 (${fIn.toFixed(2)} Hz)，硬接触可能振铃`);
    }
    if (mV < 0.7) {
      warns.push(`虚拟质量 (${mV.toFixed(2)} kg) 接近夹爪自身惯量 (~0.56 kg)，轻载高频裕度会变小`);
    }
    const warnEl = $('drv-warn');
    if (warns.length > 0) {
      warnEl.textContent = `提示：${warns.join('；')}`;
      warnEl.hidden = false;
    } else {
      warnEl.hidden = true;
    }
  }

  function populateAdmittanceFromDriver(adm) {
    if (!adm) return;
    $('adm-enabled').checked = !!adm.enabled;
    for (const [id, key, digits, fallback] of ADM_FIELDS) {
      setVal(id, adm[key] ?? fallback, digits);
    }
    syncSlidersFromNumbers();
    state.admFormDirty = false;
    updateDerivedPreview();
  }

  function updateJogFrame() {
    const toolFrame = $('use-tool-frame');
    const axes = toolFrame.dataset.jogFrame === 'gripper' ? '夹爪系 · +X 左、+Y 上、+Z 前' : 'link6 法兰系';
    $('jog-frame').textContent = toolFrame.checked ? `${axes} · 从实测位姿` : '基座系 · 从目标位姿';
  }

  $('use-tool-frame').addEventListener('change', updateJogFrame);

  function populateSpringFromCmd(cmd) {
    if (!cmd) return;
    const toolFrame = $('use-tool-frame');
    toolFrame.dataset.jogFrame = cmd.tool_jog_frame || 'link6';
    toolFrame.disabled = typeof cmd.use_tool_frame !== 'boolean';
    toolFrame.checked = cmd.use_tool_frame === true;
    updateJogFrame();
    toolFrame.parentElement.title = toolFrame.disabled ? '请先重新构建并重启驱动与 Web 服务' : '';
    if (Array.isArray(cmd.kp) && cmd.kp.length === 6) {
      for (let i = 0; i < 6; i++) setVal(`kp-${i}`, cmd.kp[i], 2);
    }
    if (Array.isArray(cmd.tool_offset_mm) && cmd.tool_offset_mm.length === 3) {
      ['off-x', 'off-y', 'off-z'].forEach((id, i) => setVal(id, cmd.tool_offset_mm[i], 1));
    }
    updateDerivedPreview();
  }

  function populateTargetInputs(pose) {
    if (!pose) return;
    ['tgt-x', 'tgt-y', 'tgt-z'].forEach((id, i) => setVal(id, pose.position_mm[i], 2));
    ['tgt-r', 'tgt-p', 'tgt-yaw'].forEach((id, i) => setVal(id, pose.rpy_deg[i], 2));
  }

  function readSpringPayload() {
    return {
      kp: [0, 1, 2, 3, 4, 5].map((i) => num(`kp-${i}`)),
      tool_offset_mm: [num('off-x'), num('off-y'), num('off-z')],
      use_tool_frame: $('use-tool-frame').checked,
    };
  }

  function readAdmittancePayload() {
    const out = { admittance_enabled: $('adm-enabled').checked };
    for (const [id, key] of ADM_FIELDS) {
      out[`admittance_${key}`] = num(id);
    }
    return out;
  }

  async function applyAdmittance(payload = null) {
    if (!state.armId) return;
    try {
      const body = payload || readAdmittancePayload();
      const res = await api('POST', armUrl('admittance'), body);
      if (!payload) {
        state.admFormDirty = false;
      }
      setNotice(`[${state.armId}] 虚拟质量/导纳参数已更新：${res.message || 'OK'}`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] 设置导纳参数失败：${e.message}`, 'error');
    }
  }

  const ADM_PRESETS = {
    light:    { mass: 1.0, inertia: 0.03, zeta: 1.0 },
    standard: { mass: 2.0, inertia: 0.06, zeta: 1.0 },
    heavy:    { mass: 5.0, inertia: 0.15, zeta: 1.0 },
  };
  document.querySelectorAll('[data-adm-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = ADM_PRESETS[btn.dataset.admPreset];
      if (!p) return;
      $('adm-enabled').checked = true;
      setVal('adm-mass', p.mass, 2);
      setVal('adm-inertia', p.inertia, 3);
      setVal('adm-zeta', p.zeta, 2);
      syncSlidersFromNumbers();
      // 预设仅提交它声明修改的字段，避免无意覆盖折叠面板内未提交的高级草稿
      applyAdmittance({
        admittance_enabled: true,
        admittance_mass_kg: p.mass,
        admittance_inertia_kgm2: p.inertia,
        admittance_damping_ratio: p.zeta,
      });
    });
  });

  const KP_PRESETS = {
    soft:  [150, 150, 150, 5, 5, 5],
    std:   [400, 400, 400, 12, 12, 12],
    stiff: [700, 700, 700, 20, 20, 20],
    zero:  [0, 0, 0, 0, 0, 0],
  };
  document.querySelectorAll('[data-kp-preset]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const vals = KP_PRESETS[btn.dataset.kpPreset];
      if (!vals) return;
      vals.forEach((v, i) => setVal(`kp-${i}`, v, 1));
      try {
        await api('POST', armUrl('target'), { ...readSpringPayload(), update_only: true });
        state.admFormDirty = false;
        updateDerivedPreview();
        setNotice(`[${state.armId}] 弹簧刚度已更新为 [${vals.join(', ')}]`, 'ok');
      } catch (e) {
        setNotice(`[${state.armId}] 更新弹簧失败：${e.message}`, 'error');
      }
    });
  });

  $('btn-apply-adm').addEventListener('click', () => applyAdmittance());
  $('adm-enabled').addEventListener('change', () => {
    applyAdmittance({ admittance_enabled: $('adm-enabled').checked });
  });
  $('btn-sync-adm').addEventListener('click', () => {
    const adm = state.lastData?.arm?.control_state?.admittance;
    if (adm) {
      populateAdmittanceFromDriver(adm);
      setNotice(`[${state.armId}] 已从驱动回读当前导纳参数`, 'ok');
    } else {
      setNotice(`[${state.armId}] 暂无驱动导纳参数遥测`, 'error');
    }
  });

  $('btn-update-spring').addEventListener('click', async () => {
    if (!state.armId) return;
    try {
      await api('POST', armUrl('target'), { ...readSpringPayload(), update_only: true });
      state.admFormDirty = false;
      updateDerivedPreview();
      setNotice(`[${state.armId}] 弹簧刚度与作用点已更新`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] 更新失败：${e.message}`, 'error');
    }
  });

  $('btn-sync-pose').addEventListener('click', () => {
    const pose = state.lastData?.arm?.actual_pose;
    if (!pose) {
      setNotice(`[${state.armId}] 尚无实时关节反馈，无法同步位姿`, 'error');
      return;
    }
    populateTargetInputs(pose);
    setNotice(`[${state.armId}] 已将当前实际位姿同步到输入框`, 'ok');
  });

  $('btn-lock-current').addEventListener('click', async () => {
    if (!state.armId) return;
    try {
      const res = await api('POST', armUrl('target'), { ...readSpringPayload(), lock_current: true, active: true });
      populateTargetInputs(res);
      setNotice(`[${state.armId}] 已锁定当前位姿并以 50 Hz 施加弹簧控制`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] 锁定失败：${e.message}`, 'error');
    }
  });

  $('btn-apply-target').addEventListener('click', async () => {
    if (!state.armId) return;
    try {
      const payload = {
        ...readSpringPayload(),
        position_mm: [num('tgt-x'), num('tgt-y'), num('tgt-z')],
        rpy_deg: [num('tgt-r'), num('tgt-p'), num('tgt-yaw')],
        active: true,
      };
      const res = await api('POST', armUrl('target'), payload);
      populateTargetInputs(res);
      setNotice(`[${state.armId}] 已以 50 Hz 施加目标位置`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] 施加目标失败：${e.message}`, 'error');
    }
  });

  $('btn-stop-target').addEventListener('click', async () => {
    if (!state.armId) return;
    try {
      await api('POST', armUrl('stop'), {});
      setNotice(`[${state.armId}] 已停止发送目标（驱动将在 0.2 s 内回退为零力重力+摩擦补偿）`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] 停止失败：${e.message}`, 'error');
    }
  });

  function bindChipGroup(attr, onPick) {
    const btns = document.querySelectorAll(`[${attr}]`);
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        btns.forEach((b) => b.classList.toggle('active', b === btn));
        onPick(btn);
      });
    });
  }

  bindChipGroup('data-pos-step', (btn) => { state.posStepMm = parseFloat(btn.dataset.posStep); });
  bindChipGroup('data-rot-step', (btn) => { state.rotStepDeg = parseFloat(btn.dataset.rotStep); });

  document.querySelectorAll('[data-jog]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      if (!state.armId) return;
      const axis = btn.dataset.jog;
      const dir = parseFloat(btn.dataset.dir);
      const payload = { ...readSpringPayload(), active: true };
      const posIdx = { x: 0, y: 1, z: 2 }[axis];
      const rotIdx = { r: 0, p: 1, yaw: 2 }[axis];
      if (posIdx !== undefined) {
        const d = [0, 0, 0];
        d[posIdx] = dir * state.posStepMm;
        payload.delta_mm = d;
      } else {
        const d = [0, 0, 0];
        d[rotIdx] = dir * state.rotStepDeg;
        payload.delta_rpy_deg = d;
      }
      try {
        const res = await api('POST', armUrl('target'), payload);
        populateTargetInputs(res);
        setNotice(`[${state.armId}] 目标已微调 (${btn.textContent})`, 'ok');
      } catch (e) {
        setNotice(`[${state.armId}] 微调失败：${e.message}`, 'error');
      }
    });
  });

  async function runArmAction(label, action, body, preAction = null) {
    if (!state.armId) return;
    try {
      if (preAction) await preAction();
      const r = await api('POST', armUrl(action), body);
      setNotice(`[${state.armId}] ${label}：${r.message || '成功'}`, 'ok');
    } catch (e) {
      setNotice(`[${state.armId}] ${label}失败：${e.message}`, 'error');
    }
  }

  $('btn-enable').addEventListener('click', () => runArmAction('使能', 'enable', { enabled: true }));
  $('btn-disable').addEventListener('click', () =>
    runArmAction('失能', 'enable', { enabled: false }, () => api('POST', armUrl('stop'), {})));
  $('btn-mode-mit').addEventListener('click', () => runArmAction('模式切换 MIT', 'mode', { mode: 'mit' }));
  $('btn-tare').addEventListener('click', () => runArmAction('力传感器负载清零', 'tare', { clear: false }));
  $('btn-clear-tare').addEventListener('click', () => runArmAction('清除负载清零', 'tare', { clear: true }));

  for (const [id, width_m, effort] of [
    ['btn-grip-open', 0.05, 1.5],
    ['btn-grip-close', 0.0, 2.0],
    ['btn-grip-release', 0.0, 0.0],
  ]) {
    $(id).addEventListener('click', () =>
      api('POST', armUrl('gripper'), { width_m, effort }).catch((e) => setNotice(e.message, 'error')));
  }

  bindChipGroup('data-plane', (btn) => {
    state.plane = btn.dataset.plane;
    $('traj-title').textContent = `末端轨迹 (${state.plane.toUpperCase()}, mm)`;
    if (state.lastData) drawCharts(state.lastData.arm);
  });
  $('btn-clear-hist').addEventListener('click', async () => {
    if (!state.armId) return;
    await api('POST', armUrl('clear_history'), {}).catch(() => {});
    state.history = [];
    state.historySeq = null;
  });

  $('arm-select').addEventListener('change', () => {
    state.armId = $('arm-select').value;
    state.history = [];
    state.historySeq = null;
    state.syncedAdmArm = null;
    state.syncedPoseArm = null;
    state.syncedSpringArm = null;
    poll();
  });

  function drawCharts(arm) {
    drawTrajectory(arm);
    drawTimeSeries(arm);
  }

  function drawTrajectory(arm) {
    const canvas = $('canvas-traj');
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const pad = 34;

    const axes = { xy: [0, 1, 'X', 'Y'], xz: [0, 2, 'X', 'Z'], yz: [1, 2, 'Y', 'Z'] }[state.plane];
    const [ax, ay, lx, ly] = axes;
    const hist = arm.history || [];

    const pts = [];
    for (const h of hist) {
      if (h.p_mm) pts.push([h.p_mm[ax], h.p_mm[ay]]);
      if (h.p_ref_mm) pts.push([h.p_ref_mm[ax], h.p_ref_mm[ay]]);
    }
    if (arm.actual_pose) pts.push([arm.actual_pose.position_mm[ax], arm.actual_pose.position_mm[ay]]);
    if (arm.command?.target_pose) pts.push([arm.command.target_pose.position_mm[ax], arm.command.target_pose.position_mm[ay]]);

    if (pts.length === 0) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px sans-serif';
      ctx.fillText('等待机械臂位姿遥测…', W / 2 - 60, H / 2);
      return;
    }

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (const [x, y] of pts) {
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
    }
    const cx = 0.5 * (minX + maxX), cy = 0.5 * (minY + maxY);
    const span = Math.max(40, (maxX - minX) * 1.25, (maxY - minY) * 1.25);
    const scale = Math.min((W - 2 * pad) / span, (H - 2 * pad) / span);
    const toX = (x) => W / 2 + (x - cx) * scale;
    const toY = (y) => H / 2 - (y - cy) * scale;

    ctx.strokeStyle = '#e2e8f0';
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad / 2, W - 2 * pad, H - 1.5 * pad);
    ctx.fillStyle = '#64748b';
    ctx.font = '10.5px monospace';
    ctx.fillText(`${lx}: ${(cx - span / 2).toFixed(0)}..${(cx + span / 2).toFixed(0)} mm`, pad, H - 6);
    ctx.fillText(`${ly}`, 8, pad);

    const strokePath = (key, color, width, dash = null) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      if (dash) ctx.setLineDash(dash);
      ctx.beginPath();
      let started = false;
      for (const h of hist) {
        const pt = h[key];
        if (!pt) { started = false; continue; }
        const px = toX(pt[ax]), py = toY(pt[ay]);
        if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    };
    strokePath('p_ref_mm', '#16a34a', 1.6, [4, 3]);
    strokePath('p_mm', '#2563eb', 2);

    if (arm.command?.target_pose) {
      const tx = toX(arm.command.target_pose.position_mm[ax]);
      const ty = toY(arm.command.target_pose.position_mm[ay]);
      ctx.strokeStyle = '#dc2626';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(tx - 6, ty); ctx.lineTo(tx + 6, ty);
      ctx.moveTo(tx, ty - 6); ctx.lineTo(tx, ty + 6);
      ctx.stroke();
    }

    if (arm.actual_pose) {
      const axp = toX(arm.actual_pose.position_mm[ax]);
      const ayp = toY(arm.actual_pose.position_mm[ay]);
      ctx.fillStyle = '#2563eb';
      ctx.beginPath();
      ctx.arc(axp, ayp, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawTimeSeries(arm) {
    const canvas = $('canvas-ts');
    const ctx = canvas.getContext('2d');
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const padL = 34, padR = 34, padT = 16, padB = 22;
    const pw = W - padL - padR, ph = H - padT - padB;
    const hist = arm.history || [];

    ctx.strokeStyle = '#e2e8f0';
    ctx.strokeRect(padL, padT, pw, ph);
    if (hist.length < 2) {
      ctx.fillStyle = '#94a3b8';
      ctx.font = '12px sans-serif';
      ctx.fillText('等待时序数据…', W / 2 - 42, H / 2);
      return;
    }

    let maxErr = 10;
    let maxF = 5;
    for (const h of hist) {
      if (h.err_mm > maxErr) maxErr = h.err_mm;
      for (const v of h.f_n ?? []) maxF = Math.max(maxF, Math.abs(v));
    }
    maxErr *= 1.15;
    maxF *= 1.15;

    const midY = padT + ph / 2;
    ctx.strokeStyle = '#cbd5e1';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(padL, midY); ctx.lineTo(padL + pw, midY); ctx.stroke();
    ctx.setLineDash([]);

    const plotLine = (axis, color) => {
      const isForce = axis !== null;
      ctx.strokeStyle = color;
      ctx.lineWidth = isForce ? 1.3 : 2;
      ctx.beginPath();
      let started = false;
      hist.forEach((h, idx) => {
        const value = isForce ? h.f_n?.[axis] : h.err_mm;
        if (!Number.isFinite(value)) { started = false; return; }
        const x = padL + (idx / (hist.length - 1)) * pw;
        const y = isForce ? midY - (value / maxF) * (ph / 2) : padT + ph - (value / maxErr) * ph;
        if (!started || (isForce && h.f_frame !== hist[idx - 1].f_frame)) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        started = true;
      });
      ctx.stroke();
    };

    plotLine(0, '#dc2626');
    plotLine(1, '#16a34a');
    plotLine(2, '#d97706');
    plotLine(null, '#2563eb');

    ctx.fillStyle = '#2563eb';
    ctx.font = '10px monospace';
    ctx.fillText(`${maxErr.toFixed(0)}mm`, 2, padT + 8);
    ctx.fillText('0mm', 6, padT + ph);

    ctx.fillStyle = '#64748b';
    ctx.fillText(`+${maxF.toFixed(0)}N`, padL + pw + 3, padT + 8);
    ctx.fillText(`-${maxF.toFixed(0)}N`, padL + pw + 3, padT + ph);
  }

  function render(data) {
    state.lastData = data;
    const sel = $('arm-select');
    if (sel.options.length !== data.arms.length) {
      sel.innerHTML = '';
      for (const a of data.arms) {
        const opt = document.createElement('option');
        opt.value = a.id;
        opt.textContent = `${a.id} (${a.can_port} · ${a.end_effector})`;
        sel.appendChild(opt);
      }
    }
    if (!state.armId) state.armId = data.selected_arm;
    sel.value = data.selected_arm;

    const arm = data.arm;
    if (Array.isArray(arm.history)) {
      state.history = arm.history.slice(-HISTORY_MAX);
    } else if (Array.isArray(arm.history_delta)) {
      if (arm.history_reset) {
        state.history = arm.history_delta.slice(-HISTORY_MAX);
      } else if (arm.history_delta.length > 0) {
        state.history.push(...arm.history_delta);
        if (state.history.length > HISTORY_MAX) {
          state.history.splice(0, state.history.length - HISTORY_MAX);
        }
      }
    }
    if (typeof arm.history_seq === 'number') {
      state.historySeq = arm.history_seq;
    }
    arm.history = state.history;
    const cs = arm.control_state || {};
    const adm = cs.admittance || null;

    if (adm && state.syncedAdmArm !== arm.id) {
      populateAdmittanceFromDriver(adm);
      state.syncedAdmArm = arm.id;
    }
    if (state.syncedSpringArm !== arm.id) {
      populateSpringFromCmd(arm.command);
      state.syncedSpringArm = arm.id;
    }
    if (arm.actual_pose && state.syncedPoseArm !== arm.id) {
      populateTargetInputs(arm.command?.target_pose || arm.actual_pose);
      state.syncedPoseArm = arm.id;
    }

    const setPill = (id, text, st) => { const el = $(id); el.textContent = text; el.dataset.state = st; };
    if (!arm.online) {
      setPill('pill-mode', '驱动离线', 'offline');
    } else {
      const rate = cs.rates?.loop_hz ? ` ${cs.rates.loop_hz.toFixed(0)}Hz` : '';
      setPill('pill-mode', `模式: ${cs.mode || '?'}${rate}`, cs.mode === 'mit' && cs.mit_ready ? 'ok' : 'warn');
    }

    const enList = arm.status?.enabled;
    if (Array.isArray(enList) && enList.length === 6) {
      const allOn = enList.every(Boolean), anyOn = enList.some(Boolean);
      setPill('pill-power', allOn ? '6轴已使能' : anyOn ? '部分使能' : '已失能', allOn ? 'ok' : anyOn ? 'warn' : 'off');
    } else {
      setPill('pill-power', '使能未知', 'unknown');
    }

    const admOn = adm ? !!adm.enabled : !!cs.admittance_enabled;
    setPill('pill-adm', admOn ? `导纳 ON (M=${adm?.mass_kg ?? '?'}kg)` : '导纳 OFF', admOn ? 'on' : 'off');
    setPill('pill-wrench', arm.paxini?.fresh ? `PX6D 在线 (${arm.paxini.frame_id || 'link6'})` : 'PX6D 未连', arm.paxini?.fresh ? 'ok' : 'off');
    setPill('pill-stream', arm.command?.active ? '50Hz 下发中' : '未发送 (零力拖动)', arm.command?.active ? 'ok' : 'off');

    if (arm.actual_pose) {
      ['act-x', 'act-y', 'act-z'].forEach((id, i) => { $(id).textContent = `实测 ${arm.actual_pose.position_mm[i].toFixed(1)}`; });
      ['act-r', 'act-p', 'act-yaw'].forEach((id, i) => { $(id).textContent = `实测 ${arm.actual_pose.rpy_deg[i].toFixed(1)}°`; });
    } else {
      ['act-x', 'act-y', 'act-z', 'act-r', 'act-p', 'act-yaw'].forEach((id) => { $(id).textContent = '—'; });
    }

    $('grip-width').textContent = arm.gripper_width_mm !== null && arm.gripper_width_mm !== undefined
      ? `${arm.gripper_width_mm.toFixed(1)} mm` : '— mm';

    if (arm.tracking) {
      $('m-err-mm').textContent = `${arm.tracking.norm_mm.toFixed(2)} mm`;
      $('m-dp-mm').textContent = `Δ: [${arm.tracking.dp_mm.map((v) => v.toFixed(1)).join(', ')}] mm`;
      $('m-err-deg').textContent = `${arm.tracking.att_deg.toFixed(2)} °`;
    } else {
      $('m-err-mm').textContent = '— mm';
      $('m-dp-mm').textContent = '未设定目标';
      $('m-err-deg').textContent = '— °';
    }
    if (adm?.ref_position) {
      $('m-pref-mm').textContent = `p_ref: [${adm.ref_position.map((v) => (v * 1000).toFixed(1)).join(', ')}] mm`;
    } else {
      $('m-pref-mm').textContent = 'p_ref: 未激活';
    }

    let f3 = null, m3 = null, wSrc = '';
    if (arm.online && cs.cartesian_mit_active && adm?.enabled && adm.initialized && adm.wrench_fresh
        && adm.ext_force?.length === 3 && adm.ext_torque?.length === 3) {
      f3 = adm.ext_force; m3 = adm.ext_torque; wSrc = '驱动滤波/base';
    } else if (arm.paxini?.fresh && arm.paxini.wrench?.length === 6) {
      f3 = arm.paxini.wrench.slice(0, 3); m3 = arm.paxini.wrench.slice(3, 6);
      wSrc = arm.paxini.frame_id || 'link6';
    }
    if (f3 && m3) {
      const fn = Math.hypot(f3[0], f3[1], f3[2]);
      const mn = Math.hypot(m3[0], m3[1], m3[2]);
      $('m-force-norm').textContent = `${fn.toFixed(2)} N`;
      $('m-force-xyz').textContent = `[${f3.map((v) => v.toFixed(2)).join(', ')}] (${wSrc})`;
      $('m-torque-norm').textContent = `${mn.toFixed(3)} Nm`;
      $('m-torque-xyz').textContent = `[${m3.map((v) => v.toFixed(3)).join(', ')}] (${wSrc})`;
    } else {
      $('m-force-norm').textContent = '— N';
      $('m-force-xyz').textContent = '无力传感器数据';
      $('m-torque-norm').textContent = '— Nm';
      $('m-torque-xyz').textContent = '—';
    }

    if (cs.last_error) {
      setNotice(`[${arm.id}] 驱动提示：${cs.last_error}`, 'error');
    }

    updateDerivedPreview();
    drawCharts(arm);
  }

  let pollInFlight = false;
  let pollTimer = null;
  function schedulePoll() {
    clearTimeout(pollTimer);
    const delay = document.hidden ? 500 : 100;
    pollTimer = setTimeout(poll, delay);
  }

  async function poll() {
    if (pollInFlight) return;
    pollInFlight = true;
    clearTimeout(pollTimer);
    try {
      const params = new URLSearchParams();
      if (state.armId) params.set('arm', state.armId);
      if (state.historySeq !== null) params.set('since', String(state.historySeq));
      const qs = params.toString();
      const data = await api('GET', `/api/state${qs ? `?${qs}` : ''}`);
      render(data);
    } catch (e) {
      setNotice(`连接 Web 服务中断：${e.message}`, 'error');
    } finally {
      pollInFlight = false;
      schedulePoll();
    }
  }

  document.addEventListener('visibilitychange', () => {
    if (!document.hidden) poll();
  });
  poll();
})();
