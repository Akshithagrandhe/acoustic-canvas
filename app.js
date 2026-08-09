/**
 * ══════════════════════════════════════════════════════════
 * Acoustic Canvas — app.js
 * Real-time audio → generative art renderer
 *
 * Architecture:
 *   AudioEngine  – microphone capture + Web Audio API analysis
 *   Renderer     – Canvas 2D drawing engine with multiple layers
 *   ParticleSystem – physics-driven particle pool
 *   ThemeManager – colour palettes per theme
 *   AcousticCanvas – top-level controller, wires everything together
 * ══════════════════════════════════════════════════════════
 */

'use strict';

/* ─────────────────────────────────────────────────────────────
   1. THEME DEFINITIONS
   Each theme has:
     bgColors   – [dark, mid, light] stops for the base gradient
     bassColors – colours driven by low frequencies
     midColors  – colours driven by mid frequencies
     trebleColors – colours driven by high frequencies
     particleColor – base particle tint (rgba function)
     waveColor  – waveform line colour
───────────────────────────────────────────────────────────── */
const THEMES = {
  'neon-dusk': {
    name: 'Neon Dusk',
    bgStart:       [  6,   5,  16],  // deep indigo night
    bgEnd:         [ 30,  10,  50],  // rich purple
    bassHue:       270,  // purple/violet bass shifts
    midHue:        200,  // cyan-blue mids
    trebleHue:     320,  // hot pink treble
    particlePalette: ['#f0abfc','#818cf8','#38bdf8','#fb7185','#fbbf24'],
    waveColor:     'rgba(167, 139, 250, 0.7)',
    orbColor:      'rgba(139, 92, 246, 0.15)',
    ringColor:     '#c084fc',
  },
  'ocean-drift': {
    name: 'Ocean Drift',
    bgStart:       [  2,  20,  45],
    bgEnd:         [  5,  40,  70],
    bassHue:       200,
    midHue:        160,
    trebleHue:     180,
    particlePalette: ['#67e8f9','#34d399','#a7f3d0','#bae6fd','#e0f2fe'],
    waveColor:     'rgba(56, 189, 248, 0.7)',
    orbColor:      'rgba(6, 182, 212, 0.12)',
    ringColor:     '#22d3ee',
  },
  'mono-chrome': {
    name: 'Minimal Monochrome',
    bgStart:       [  5,   5,   5],
    bgEnd:         [ 18,  18,  18],
    bassHue:       0,
    midHue:        0,
    trebleHue:     0,
    particlePalette: ['#ffffff','#d4d4d4','#a3a3a3','#737373','#e2e2e2'],
    waveColor:     'rgba(200, 200, 200, 0.55)',
    orbColor:      'rgba(255, 255, 255, 0.06)',
    ringColor:     '#e5e5e5',
  },
  'aurora': {
    name: 'Aurora Borealis',
    bgStart:       [  2,  14,  22],
    bgEnd:         [  8,  30,  20],
    bassHue:       140,
    midHue:        280,
    trebleHue:     60,
    particlePalette: ['#4ade80','#a78bfa','#facc15','#34d399','#818cf8'],
    waveColor:     'rgba(74, 222, 128, 0.65)',
    orbColor:      'rgba(74, 222, 128, 0.1)',
    ringColor:     '#86efac',
  },
};

/* ─────────────────────────────────────────────────────────────
   2. UTILITY HELPERS
───────────────────────────────────────────────────────────── */
const lerp    = (a, b, t) => a + (b - a) * t;
const clamp   = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const randBetween = (lo, hi) => lo + Math.random() * (hi - lo);
const TAU     = Math.PI * 2;

/** Convert an [r,g,b] array + alpha to an rgba() string */
const toRgba  = ([r, g, b], a = 1) => `rgba(${r},${g},${b},${a})`;

/** Smoothly interpolate between two [r,g,b] arrays */
function lerpColor(c0, c1, t) {
  return [
    Math.round(lerp(c0[0], c1[0], t)),
    Math.round(lerp(c0[1], c1[1], t)),
    Math.round(lerp(c0[2], c1[2], t)),
  ];
}

/** Parse hex colour → [r,g,b] */
function hexToRgb(hex) {
  const n = parseInt(hex.replace('#', ''), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

/* ─────────────────────────────────────────────────────────────
   3. AUDIO ENGINE
   Wraps the Web Audio API – captures mic, provides smoothed
   band energy values (bass / mid / treble) and raw FFT data.
───────────────────────────────────────────────────────────── */
class AudioEngine {
  constructor() {
    this.ctx       = null;  // AudioContext
    this.analyser  = null;
    this.source    = null;
    this.stream    = null;

    this.FFT_SIZE   = 2048;
    this.dataArray  = null;   // Uint8Array – frequency data

    // Smoothed band energies [0, 1]
    this.bass   = 0;
    this.mid    = 0;
    this.treble = 0;
    this.volume = 0;

    // Sensitivity multiplier (1 = default, set from slider)
    this.sensitivity = 1.0;

    // Internal smoothing coefficients
    this._SMOOTH_FAST = 0.35;  // attack
    this._SMOOTH_SLOW = 0.08;  // decay
  }

  /** Request microphone, build Web Audio graph */
  async start() {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
    this.stream = stream;
    this.ctx    = new (window.AudioContext || window.webkitAudioContext)();

    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize               = this.FFT_SIZE;
    this.analyser.smoothingTimeConstant = 0.75; // built-in temporal smoothing

    this.source = this.ctx.createMediaStreamSource(stream);
    this.source.connect(this.analyser);
    // NOT connected to destination – we don't play audio back

    this.dataArray = new Uint8Array(this.analyser.frequencyBinCount);
  }

  stop() {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    if (this.ctx)    this.ctx.close();
    this.stream = this.ctx = this.analyser = null;
  }

  /** Call once per animation frame to refresh band values */
  update() {
    if (!this.analyser) return;
    this.analyser.getByteFrequencyData(this.dataArray);

    const bins    = this.dataArray;
    const nyquist = this.ctx.sampleRate / 2;          // e.g. 22 050 Hz
    const binHz   = nyquist / bins.length;             // Hz per bin

    // Frequency band boundaries (Hz)
    const BASS_END   = 250;
    const MID_END    = 4000;
    const TREBLE_END = nyquist;

    const rawBass   = this._bandEnergy(bins, 20,       BASS_END,   binHz);
    const rawMid    = this._bandEnergy(bins, BASS_END,  MID_END,    binHz);
    const rawTreble = this._bandEnergy(bins, MID_END,  TREBLE_END,  binHz);

    // Apply sensitivity then clamp
    const s = this.sensitivity;
    const nb = clamp(rawBass   * s, 0, 1);
    const nm = clamp(rawMid    * s, 0, 1);
    const nt = clamp(rawTreble * s, 0, 1);

    // One-pole smoothing: faster attack, slower decay
    this.bass   = this._smooth(this.bass,   nb);
    this.mid    = this._smooth(this.mid,    nm);
    this.treble = this._smooth(this.treble, nt);
    this.volume = (this.bass + this.mid + this.treble) / 3;
  }

  /** Average normalised energy in a frequency band */
  _bandEnergy(bins, freqLo, freqHi, binHz) {
    const lo = Math.floor(freqLo / binHz);
    const hi = Math.min(Math.ceil(freqHi / binHz), bins.length - 1);
    let sum = 0;
    for (let i = lo; i <= hi; i++) sum += bins[i];
    return (sum / ((hi - lo + 1) * 255));
  }

  /** Asymmetric one-pole filter: fast attack, slow decay */
  _smooth(prev, next) {
    const coeff = next > prev ? this._SMOOTH_FAST : this._SMOOTH_SLOW;
    return lerp(prev, next, coeff);
  }
}

/* ─────────────────────────────────────────────────────────────
   4. PARTICLE SYSTEM
   Object pool of particles with physics – no GC pressure.
───────────────────────────────────────────────────────────── */
class Particle {
  constructor() { this.reset(0, 0, '#fff', 0); }

  reset(x, y, color, energy) {
    this.x     = x;
    this.y     = y;
    this.color = color;
    this.life  = 1.0;
    // velocity direction: random but biased upward on energy burst
    const angle = randBetween(0, TAU);
    const spd   = randBetween(0.5, 2.5 + energy * 4);
    this.vx    = Math.cos(angle) * spd;
    this.vy    = Math.sin(angle) * spd - energy * 2;  // upward bias
    this.radius = randBetween(1.5, 3.5 + energy * 4);
    this.decay  = randBetween(0.008, 0.022);
    this.trail  = [];
    return this;
  }

  update() {
    // Save last position for trail
    if (this.trail.length > 5) this.trail.shift();
    this.trail.push({ x: this.x, y: this.y, a: this.life });

    this.x   += this.vx;
    this.y   += this.vy;
    this.vy  += 0.04;  // gravity
    this.vx  *= 0.99;  // drag
    this.life -= this.decay;
  }

  get alive() { return this.life > 0; }
}

class ParticleSystem {
  constructor(maxCount = 600) {
    this.pool   = Array.from({ length: maxCount }, () => new Particle());
    this.active = new Set();
    this._ptr   = 0;
  }

  /** Spawn `count` particles at (cx, cy) */
  burst(cx, cy, count, color, energy) {
    for (let i = 0; i < count; i++) {
      // Recycle from pool
      const p = this.pool[this._ptr % this.pool.length];
      this._ptr++;
      p.reset(cx + randBetween(-5, 5), cy + randBetween(-5, 5), color, energy);
      this.active.add(p);
    }
  }

  update() {
    for (const p of this.active) {
      p.update();
      if (!p.alive) this.active.delete(p);
    }
  }

  draw(ctx) {
    for (const p of this.active) {
      // Draw trail
      if (p.trail.length > 1) {
        ctx.beginPath();
        ctx.moveTo(p.trail[0].x, p.trail[0].y);
        for (let i = 1; i < p.trail.length; i++) {
          ctx.lineTo(p.trail[i].x, p.trail[i].y);
        }
        ctx.strokeStyle = p.color.replace('1)', `${p.life * 0.3})`).replace('rgb(', 'rgba(');
        ctx.lineWidth   = p.radius * 0.5;
        ctx.stroke();
      }
      // Draw main dot
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.radius * p.life, 0, TAU);
      // Parse color and add alpha
      ctx.fillStyle = p.color;
      ctx.globalAlpha = p.life * 0.85;
      ctx.fill();
      ctx.globalAlpha = 1;
    }
  }
}

/* ─────────────────────────────────────────────────────────────
   5. BLOB / ORB SYSTEM
   Slow-moving organic blobs that inflate with bass
───────────────────────────────────────────────────────────── */
class Blob {
  constructor(w, h, theme) {
    this.x      = randBetween(w * 0.2, w * 0.8);
    this.y      = randBetween(h * 0.2, h * 0.8);
    this.vx     = randBetween(-0.3, 0.3);
    this.vy     = randBetween(-0.2, 0.2);
    this.baseR  = randBetween(80, 200);
    this.r      = this.baseR;
    this.phase  = Math.random() * TAU;
    this.speed  = randBetween(0.004, 0.01);
    this.color  = theme.orbColor;
    this.hueOffset = randBetween(0, 60);
  }

  update(w, h, bassEnergy, t) {
    this.phase += this.speed;
    const pulse = 1 + bassEnergy * 0.8 * (0.5 + 0.5 * Math.sin(t * 0.02 + this.phase));
    this.r = this.baseR * pulse;

    this.x += this.vx;
    this.y += this.vy;

    // Soft boundary bounce
    if (this.x < -this.r || this.x > w + this.r) this.vx *= -1;
    if (this.y < -this.r || this.y > h + this.r) this.vy *= -1;
    this.x = clamp(this.x, -this.r * 0.5, w + this.r * 0.5);
    this.y = clamp(this.y, -this.r * 0.5, h + this.r * 0.5);
  }

  draw(ctx, theme, bassEnergy) {
    const grad = ctx.createRadialGradient(this.x, this.y, 0, this.x, this.y, this.r);
    const alpha = 0.08 + bassEnergy * 0.18;
    grad.addColorStop(0,   theme.orbColor.replace(/[\d.]+\)$/, `${alpha})`));
    grad.addColorStop(0.5, theme.orbColor.replace(/[\d.]+\)$/, `${alpha * 0.4})`));
    grad.addColorStop(1,   'transparent');
    ctx.beginPath();
    ctx.arc(this.x, this.y, this.r, 0, TAU);
    ctx.fillStyle = grad;
    ctx.fill();
  }
}

/* ─────────────────────────────────────────────────────────────
   6. RING SYSTEM
   Concentric expanding rings on beat hits
───────────────────────────────────────────────────────────── */
class Ring {
  constructor(x, y, color) {
    this.x      = x;
    this.y      = y;
    this.r      = 10;
    this.maxR   = randBetween(120, 300);
    this.alpha  = 0.7;
    this.color  = color;
    this.speed  = randBetween(2.5, 5);
  }

  update() {
    this.r     += this.speed;
    this.alpha *= 0.95;
  }

  draw(ctx) {
    ctx.beginPath();
    ctx.arc(this.x, this.y, this.r, 0, TAU);
    ctx.strokeStyle = this.color;
    ctx.globalAlpha = this.alpha;
    ctx.lineWidth   = 1.5;
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  get alive() { return this.r < this.maxR && this.alpha > 0.01; }
}

/* ─────────────────────────────────────────────────────────────
   7. WAVEFORM VISUALISER
   Draws the raw time-domain waveform as a smooth line
───────────────────────────────────────────────────────────── */
class Waveform {
  draw(ctx, analyser, w, h, theme, volume) {
    if (!analyser) return;

    const bufLen  = analyser.fftSize;
    const timeBuf = new Uint8Array(bufLen);
    analyser.getByteTimeDomainData(timeBuf);

    // Centre the wave vertically; amplitude scales with volume
    const amplitude = 60 + volume * 120;
    const midY      = h * 0.5;
    const step      = w / (bufLen - 1);

    ctx.beginPath();
    for (let i = 0; i < bufLen; i++) {
      const norm = (timeBuf[i] / 128.0) - 1;  // [-1, 1]
      const x    = i * step;
      const y    = midY + norm * amplitude;
      if (i === 0) ctx.moveTo(x, y);
      else         ctx.lineTo(x, y);
    }

    ctx.strokeStyle = theme.waveColor;
    ctx.lineWidth   = 1.5 + volume * 2;
    ctx.shadowColor = theme.waveColor;
    ctx.shadowBlur  = 8 + volume * 14;
    ctx.stroke();
    ctx.shadowBlur  = 0;
  }
}

/* ─────────────────────────────────────────────────────────────
   8. FREQUENCY BARS (radial spectrum)
   A circular spectrum around centre; treble drives bar height
───────────────────────────────────────────────────────────── */
class RadialSpectrum {
  draw(ctx, analyser, cx, cy, theme, treble, t) {
    if (!analyser) return;

    const bufLen  = analyser.frequencyBinCount;
    const freqBuf = new Uint8Array(bufLen);
    analyser.getByteFrequencyData(freqBuf);

    const BAR_COUNT = 180;
    const step      = Math.floor(bufLen / BAR_COUNT);
    const baseR     = 80 + treble * 20;
    const maxHeight = 120 + treble * 80;

    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(t * 0.0005);

    for (let i = 0; i < BAR_COUNT; i++) {
      const value   = freqBuf[i * step] / 255;
      const barH    = value * maxHeight;
      const angle   = (i / BAR_COUNT) * TAU - Math.PI / 2;
      const x0      = Math.cos(angle) * baseR;
      const y0      = Math.sin(angle) * baseR;
      const x1      = Math.cos(angle) * (baseR + barH);
      const y1      = Math.sin(angle) * (baseR + barH);

      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);

      // Colour: gradient from bass hue (inner) to treble hue (outer)
      const hue    = theme.bassHue + (theme.trebleHue - theme.bassHue) * value;
      const sat    = theme.name === 'Minimal Monochrome' ? '0%' : '85%';
      const lum    = 55 + value * 30;
      ctx.strokeStyle = `hsl(${hue},${sat},${lum}%)`;
      ctx.lineWidth   = 1.8;
      ctx.globalAlpha = 0.55 + value * 0.45;
      ctx.stroke();
    }

    ctx.globalAlpha = 1;
    ctx.restore();
  }
}

/* ─────────────────────────────────────────────────────────────
   9. BACKGROUND RENDERER
   Paints the animated gradient background driven by bass
───────────────────────────────────────────────────────────── */
class BackgroundRenderer {
  constructor() {
    this._t = 0;
    this._hueOffset = 0;
  }

  draw(ctx, w, h, theme, bass, mid, t) {
    this._hueOffset += bass * 0.4 + 0.05;  // slowly shift hue over time

    // Interpolate background colour toward bass-driven variant
    const baseColor  = theme.bgStart;
    const peakColor  = theme.bgEnd.map((v, i) => Math.min(255, v + bass * 60));
    const currColor  = lerpColor(baseColor, peakColor, bass);

    // Two-stop gradient: dark bottom → lit top on bass
    const grad = ctx.createLinearGradient(0, h, w * 0.5, 0);
    grad.addColorStop(0, toRgba(currColor, 1));

    // Mid accent colour in the gradient
    const midColor = [
      Math.round(currColor[0] * 0.5 + (theme.midHue % 100) * 0.5),
      Math.round(currColor[1] * 1.2),
      Math.round(currColor[2] * 1.4 + mid * 40),
    ].map(v => clamp(v, 0, 255));
    grad.addColorStop(0.5, toRgba(midColor, 1));

    const lightColor = lerpColor(currColor, theme.bgEnd, 0.3 + bass * 0.5);
    grad.addColorStop(1, toRgba(lightColor, 1));

    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);
  }
}

/* ─────────────────────────────────────────────────────────────
   10. MAIN CONTROLLER  –  AcousticCanvas
───────────────────────────────────────────────────────────── */
class AcousticCanvas {
  constructor() {
    /* ── DOM references ── */
    this.$canvas      = document.getElementById('acoustic-canvas');
    this.$overlay     = document.getElementById('idle-overlay');
    this.$startBtn    = document.getElementById('start-btn');
    this.$toggleBtn   = document.getElementById('toggle-btn');
    this.$iconPause   = document.getElementById('icon-pause');
    this.$iconPlay    = document.getElementById('icon-play');
    this.$slider      = document.getElementById('sensitivity-slider');
    this.$themeSelect = document.getElementById('theme-select');
    this.$fsBtn       = document.getElementById('fullscreen-btn');
    this.$meterBass   = document.getElementById('meter-bass');
    this.$meterMid    = document.getElementById('meter-mid');
    this.$meterTreble = document.getElementById('meter-treble');
    this.$errToast    = document.getElementById('error-toast');

    this.ctx = this.$canvas.getContext('2d');

    /* ── Sub-systems ── */
    this.audio    = new AudioEngine();
    this.particles= new ParticleSystem(800);
    this.waveform = new Waveform();
    this.spectrum = new RadialSpectrum();
    this.bgRender = new BackgroundRenderer();

    this.blobs = [];
    this.rings = [];

    /* ── State ── */
    this.running     = false;
    this.paused      = false;
    this.activeTheme = THEMES['neon-dusk'];
    this.frameCount  = 0;
    this.animId      = null;

    /* Beat detection state */
    this._prevBass    = 0;
    this._beatCooldown= 0;

    this._initEvents();
    this._resize();
  }

  /* ── Event wiring ─────────────────────────────────────── */
  _initEvents() {
    this.$startBtn.addEventListener('click',  () => this._start());
    this.$toggleBtn.addEventListener('click', () => this._togglePause());
    this.$fsBtn.addEventListener('click',     () => this._toggleFullscreen());

    this.$slider.addEventListener('input', e => {
      this.audio.sensitivity = parseFloat(e.target.value) / 5;  // [0.2, 2.0]
    });

    this.$themeSelect.addEventListener('change', e => {
      this.activeTheme = THEMES[e.target.value] || THEMES['neon-dusk'];
      this._resetBlobs();
    });

    window.addEventListener('resize', () => this._resize());
    document.addEventListener('keydown', e => {
      if (e.code === 'Space') { e.preventDefault(); this._togglePause(); }
      if (e.code === 'KeyF')  { this._toggleFullscreen(); }
    });
  }

  /* ── Canvas resize ─────────────────────────────────────── */
  _resize() {
    this.$canvas.width  = window.innerWidth;
    this.$canvas.height = window.innerHeight;
    this._resetBlobs();
  }

  /* ── Create / recreate blobs ───────────────────────────── */
  _resetBlobs() {
    const w = this.$canvas.width, h = this.$canvas.height;
    this.blobs = Array.from({ length: 6 }, () => new Blob(w, h, this.activeTheme));
  }

  /* ── Start experience ───────────────────────────────────── */
  async _start() {
    try {
      await this.audio.start();
      this.audio.sensitivity = parseFloat(this.$slider.value) / 5;
      this._resetBlobs();

      this.$overlay.classList.add('hidden');
      this.running = true;
      this._loop();
    } catch (err) {
      console.error('Microphone error:', err);
      let msg = '🎙️ Microphone access denied.';
      if (err.name === 'NotFoundError') msg = '🎙️ No microphone found on this device.';
      this._showError(msg + ' Please allow microphone access and reload.');
    }
  }

  /* ── Pause / Resume ─────────────────────────────────────── */
  _togglePause() {
    if (!this.running) return;
    this.paused = !this.paused;

    if (this.paused) {
      this.audio.ctx?.suspend();
      this.$iconPause.style.display = 'none';
      this.$iconPlay.style.display  = 'block';
      cancelAnimationFrame(this.animId);
    } else {
      this.audio.ctx?.resume();
      this.$iconPause.style.display = 'block';
      this.$iconPlay.style.display  = 'none';
      this._loop();
    }
  }

  /* ── Fullscreen ─────────────────────────────────────────── */
  _toggleFullscreen() {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.();
    } else {
      document.exitFullscreen?.();
    }
  }

  /* ── Error toast ────────────────────────────────────────── */
  _showError(msg) {
    this.$errToast.textContent = msg;
    this.$errToast.classList.add('show');
    setTimeout(() => this.$errToast.classList.remove('show'), 6000);
  }

  /* ── Beat detection ─────────────────────────────────────── */
  _detectBeat(bass) {
    const delta = bass - this._prevBass;
    this._prevBass = bass;
    if (this._beatCooldown > 0) { this._beatCooldown--; return false; }
    if (delta > 0.06 && bass > 0.15) {
      this._beatCooldown = 18;  // ~300ms at 60fps
      return true;
    }
    return false;
  }

  /* ── Update HUD meters ──────────────────────────────────── */
  _updateMeters(bass, mid, treble) {
    this.$meterBass.style.height   = `${bass   * 100}%`;
    this.$meterMid.style.height    = `${mid    * 100}%`;
    this.$meterTreble.style.height = `${treble * 100}%`;
  }

  /* ─────────────────────────────────────────────────────────
     MAIN ANIMATION LOOP
  ───────────────────────────────────────────────────────── */
  _loop() {
    this.animId = requestAnimationFrame(() => this._loop());
    this.frameCount++;

    const t = this.frameCount;
    this.audio.update();

    const { bass, mid, treble, volume } = this.audio;
    const theme = this.activeTheme;
    const w = this.$canvas.width, h = this.$canvas.height;
    const cx = w * 0.5, cy = h * 0.5;

    /* ── 1. Background ── */
    this.bgRender.draw(this.ctx, w, h, theme, bass, mid, t);

    /* ── 2. Ambient glow blobs ── */
    this.blobs.forEach(blob => {
      blob.update(w, h, bass, t);
      blob.draw(this.ctx, theme, bass);
    });

    /* ── 3. Waveform ── */
    this.waveform.draw(this.ctx, this.audio.analyser, w, h, theme, volume);

    /* ── 4. Radial spectrum ── */
    this.spectrum.draw(this.ctx, this.audio.analyser, cx, cy, theme, treble, t);

    /* ── 5. Beat-driven rings & particle burst ── */
    if (this._detectBeat(bass)) {
      const palette = theme.particlePalette;
      const color   = palette[Math.floor(Math.random() * palette.length)];

      // Ring from a random point
      const rx = randBetween(cx * 0.5, cx * 1.5);
      const ry = randBetween(cy * 0.5, cy * 1.5);
      this.rings.push(new Ring(rx, ry, theme.ringColor));

      // Particle burst at beat origin
      const burstCount = Math.round(10 + bass * 40);
      this.particles.burst(rx, ry, burstCount, color, bass);

      // Extra ring from centre on strong hits
      if (bass > 0.45) {
        this.rings.push(new Ring(cx, cy, theme.ringColor));
        this.particles.burst(cx, cy, Math.round(burstCount * 0.6), color, bass);
      }
    }

    /* ── 6. Mid-driven ambient particles (always) ── */
    if (mid > 0.08 && t % 3 === 0) {
      const palette = theme.particlePalette;
      const color   = palette[Math.floor(Math.random() * palette.length)];
      const sx = randBetween(0, w), sy = randBetween(0, h);
      this.particles.burst(sx, sy, 1 + Math.round(mid * 4), color, mid * 0.4);
    }

    /* ── 7. Treble-driven geometric shapes ── */
    if (treble > 0.12) {
      this._drawTrebleShapes(t, treble, theme, w, h);
    }

    /* ── 8. Draw & update particles ── */
    this.particles.update();
    this.particles.draw(this.ctx);

    /* ── 9. Rings ── */
    this.rings = this.rings.filter(r => r.alive);
    this.rings.forEach(r => { r.update(); r.draw(this.ctx); });

    /* ── 10. Update HUD meters ── */
    this._updateMeters(bass, mid, treble);

    /* ── 11. Subtle vignette overlay (keeps edges dark) ── */
    this._drawVignette(w, h);
  }

  /* ── Treble-driven geometry ─────────────────────────────── */
  _drawTrebleShapes(t, treble, theme, w, h) {
    const ctx = this.ctx;
    const sides = Math.floor(3 + treble * 5);  // triangle → octagon
    const size  = 20 + treble * 60;
    const cx    = w * 0.5, cy = h * 0.5;

    // Rotate slowly + wobble
    const angle = t * 0.008 + treble;
    const offsetX = Math.sin(t * 0.02) * w * 0.12;
    const offsetY = Math.cos(t * 0.018) * h * 0.10;

    ctx.save();
    ctx.translate(cx + offsetX, cy + offsetY);
    ctx.rotate(angle);

    ctx.beginPath();
    for (let i = 0; i < sides; i++) {
      const a = (i / sides) * TAU - Math.PI / 2;
      const x = Math.cos(a) * size;
      const y = Math.sin(a) * size;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();

    const hue = theme.trebleHue + Math.sin(t * 0.05) * 30;
    const sat = theme.name === 'Minimal Monochrome' ? '0%' : '90%';
    ctx.strokeStyle = `hsl(${hue},${sat},70%)`;
    ctx.lineWidth   = 1.5 + treble * 2;
    ctx.globalAlpha = 0.3 + treble * 0.5;
    ctx.shadowColor = `hsl(${hue},${sat},70%)`;
    ctx.shadowBlur  = 10 + treble * 20;
    ctx.stroke();

    // Inner shape (counter-rotated)
    if (treble > 0.3) {
      ctx.rotate(-angle * 2);
      ctx.beginPath();
      const innerSize = size * 0.55;
      for (let i = 0; i < sides; i++) {
        const a = (i / sides) * TAU - Math.PI / 2;
        const x = Math.cos(a) * innerSize;
        const y = Math.sin(a) * innerSize;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.closePath();
      ctx.globalAlpha = 0.2 + treble * 0.3;
      ctx.stroke();
    }

    ctx.globalAlpha = 1;
    ctx.shadowBlur  = 0;
    ctx.restore();
  }

  /* ── Vignette overlay ───────────────────────────────────── */
  _drawVignette(w, h) {
    const grad = this.ctx.createRadialGradient(w/2, h/2, h * 0.3, w/2, h/2, h * 0.85);
    grad.addColorStop(0, 'rgba(0,0,0,0)');
    grad.addColorStop(1, 'rgba(0,0,0,0.45)');
    this.ctx.fillStyle = grad;
    this.ctx.fillRect(0, 0, w, h);
  }
}

/* ─────────────────────────────────────────────────────────────
   BOOTSTRAP  –  create app when DOM is ready
───────────────────────────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  window._acousticCanvas = new AcousticCanvas();
});
