import { useRef, useEffect, useCallback } from 'react';
import type { ScenarioData, Vehicle, Intersection } from '../types/simulation';

/* ─── Props ─── */
interface TrafficCanvasProps {
  state: ScenarioData | null;
  label?: string;
  showComm?: boolean;
}

/* ─── Constants ─── */
const CANVAS_SIZE = 700;
const MARGIN = 55;
const GRID_COLS = 4;
const SPACING = (CANVAS_SIZE - 2 * MARGIN) / (GRID_COLS - 1);

/* ─── Color constants ─── */
const COLORS = {
  road: '#1e293b',
  roadLine: 'rgba(148, 163, 184, 0.15)',
  gridDot: 'rgba(99, 102, 241, 0.08)',
  intersectionBg: '#0f172a',
  controlledBorder: '#a855f7',
  fixedBorder: '#475569',
  labelText: '#94a3b8',
  commLink: '#06b6d4',
};

const CONGESTION_COLORS = [
  { threshold: 0.25, color: '#22c55e' },
  { threshold: 0.5, color: '#eab308' },
  { threshold: 0.75, color: '#f97316' },
  { threshold: Infinity, color: '#ef4444' },
];

const SIGNAL_COLORS: Record<string, string> = {
  green: '#22c55e',
  yellow: '#eab308',
  red: '#ef4444',
};

/* ─── Helpers ─── */
function getCongestionColor(c: number): string {
  for (const cc of CONGESTION_COLORS) {
    if (c < cc.threshold) return cc.color;
  }
  return '#ef4444';
}

function gridToCanvas(gx: number, gy: number): [number, number] {
  return [MARGIN + gx * SPACING, MARGIN + (3 - gy) * SPACING];
}

function parseIntersectionId(id: string): [number, number] {
  const col = id.charCodeAt(0) - 65; // A=0, B=1, C=2, D=3
  const row = parseInt(id[1], 10);
  return [col, row];
}

/* ─── Vehicle sizing ─── */
function getVehicleSize(type: string): [number, number] {
  switch (type) {
    case 'bus': return [22, 8];
    case 'truck': return [17, 8];
    case 'fire_truck': return [20, 8];
    case 'ambulance': return [14, 7];
    default: return [11, 7]; // car
  }
}

/* ─── Component ─── */
export default function TrafficCanvas({ state, label, showComm = false }: TrafficCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const animFrameRef = useRef<number>(0);
  const prevVehiclesRef = useRef<Map<string, { x: number; y: number; angle: number }>>(new Map());
  const interpVehiclesRef = useRef<Map<string, { x: number; y: number; angle: number; tx: number; ty: number; ta: number }>>(new Map());
  const timeRef = useRef<number>(0);
  const dashOffsetRef = useRef<number>(0);

  /* Update interpolation targets when new state arrives */
  useEffect(() => {
    if (!state?.vehicles) return;
    const prev = prevVehiclesRef.current;
    const interp = interpVehiclesRef.current;

    const currentIds = new Set<string>();
    for (const v of state.vehicles) {
      currentIds.add(v.id);
      const existing = interp.get(v.id);
      if (existing) {
        // Update targets
        existing.tx = v.x;
        existing.ty = v.y;
        existing.ta = v.angle;
      } else {
        // New vehicle — set immediately
        interp.set(v.id, { x: v.x, y: v.y, angle: v.angle, tx: v.x, ty: v.y, ta: v.angle });
      }
      prev.set(v.id, { x: v.x, y: v.y, angle: v.angle });
    }

    // Remove vehicles that disappeared
    for (const id of interp.keys()) {
      if (!currentIds.has(id)) interp.delete(id);
    }
    for (const id of prev.keys()) {
      if (!currentIds.has(id)) prev.delete(id);
    }
  }, [state]);

  /* ─── Draw frame ─── */
  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const w = CANVAS_SIZE;
    const h = CANVAS_SIZE;

    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
      ctx.scale(dpr, dpr);
    }

    const now = performance.now();
    const dt = (now - timeRef.current) / 1000;
    timeRef.current = now;
    dashOffsetRef.current += dt * 30;

    /* Interpolate vehicle positions */
    const lerpFactor = Math.min(dt * 8, 1);
    const interp = interpVehiclesRef.current;
    for (const [, v] of interp) {
      v.x += (v.tx - v.x) * lerpFactor;
      v.y += (v.ty - v.y) * lerpFactor;
      // Angle lerp (handle wraparound)
      let da = v.ta - v.angle;
      if (da > 180) da -= 360;
      if (da < -180) da += 360;
      v.angle += da * lerpFactor;
    }

    /* ─── Layer 0: Background ─── */
    ctx.clearRect(0, 0, w, h);

    // Subtle radial gradient background
    const bgGrad = ctx.createRadialGradient(w / 2, h / 2, 0, w / 2, h / 2, w * 0.7);
    bgGrad.addColorStop(0, 'rgba(15, 23, 42, 0.3)');
    bgGrad.addColorStop(1, 'rgba(10, 14, 26, 0.0)');
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    // Grid dots
    for (let i = 0; i < GRID_COLS; i++) {
      for (let j = 0; j < GRID_COLS; j++) {
        const [gx, gy] = gridToCanvas(i, j);
        ctx.beginPath();
        ctx.arc(gx, gy, 2, 0, Math.PI * 2);
        ctx.fillStyle = COLORS.gridDot;
        ctx.fill();
      }
    }

    if (!state) {
      /* No data — draw a placeholder */
      ctx.fillStyle = '#64748b';
      ctx.font = '500 14px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('Waiting for simulation data…', w / 2, h / 2);
      animFrameRef.current = requestAnimationFrame(draw);
      return;
    }

    const { intersections, vehicles, roads, communications, rlInsights } = state;

    /* Build intersection map for road drawing */
    const intMap = new Map<string, Intersection>();
    for (const int of intersections) intMap.set(int.id, int);

    /* ─── Layer 1: Roads ─── */
    for (const road of roads) {
      const fromInt = intMap.get(road.from);
      const toInt = intMap.get(road.to);
      if (!fromInt || !toInt) continue;

      const [x1, y1] = gridToCanvas(fromInt.x, fromInt.y);
      const [x2, y2] = gridToCanvas(toInt.x, toInt.y);

      const congColor = getCongestionColor(road.congestion);
      const roadWidth = 24 + road.congestion * 4;

      // Road shadow/glow
      ctx.save();
      ctx.strokeStyle = congColor;
      ctx.lineWidth = roadWidth + 6;
      ctx.globalAlpha = 0.08 + road.congestion * 0.12;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.restore();

      // Road base (dark)
      ctx.strokeStyle = COLORS.road;
      ctx.lineWidth = roadWidth;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();

      // Road center line
      ctx.strokeStyle = COLORS.roadLine;
      ctx.lineWidth = 1;
      ctx.setLineDash([8, 8]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Congestion overlay
      ctx.save();
      ctx.strokeStyle = congColor;
      ctx.lineWidth = roadWidth - 4;
      ctx.globalAlpha = 0.06 + road.congestion * 0.1;
      ctx.lineCap = 'round';
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.restore();

      // Direction arrow
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2;
      const angle = Math.atan2(y2 - y1, x2 - x1);
      const arrowSize = 5;
      ctx.save();
      ctx.translate(mx, my);
      ctx.rotate(angle);
      ctx.fillStyle = 'rgba(148, 163, 184, 0.25)';
      ctx.beginPath();
      ctx.moveTo(arrowSize, 0);
      ctx.lineTo(-arrowSize, -arrowSize * 0.6);
      ctx.lineTo(-arrowSize, arrowSize * 0.6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();

      // Emergency indicator on road
      if (road.hasEmergency) {
        const flashPhase = Math.sin(now / 150) > 0;
        ctx.save();
        ctx.strokeStyle = flashPhase ? '#ef4444' : '#3b82f6';
        ctx.lineWidth = roadWidth + 2;
        ctx.globalAlpha = 0.2;
        ctx.lineCap = 'round';
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
        ctx.restore();
      }
    }

    /* ─── Layer 2: Communication Links ─── */
    if (showComm && communications && communications.length > 0) {
      for (const comm of communications) {
        if (!comm.active) continue;
        const fromInt = intMap.get(comm.from);
        const toInt = intMap.get(comm.to);
        if (!fromInt || !toInt) continue;

        const [x1, y1] = gridToCanvas(fromInt.x, fromInt.y);
        const [x2, y2] = gridToCanvas(toInt.x, toInt.y);

        // Offset comm links slightly to not overlap roads
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.sqrt(dx * dx + dy * dy);
        const nx = -dy / len * 14;
        const ny = dx / len * 14;

        ctx.save();
        ctx.strokeStyle = COLORS.commLink;
        ctx.lineWidth = 2;
        ctx.globalAlpha = 0.2 + comm.weight * 0.6;
        ctx.setLineDash([6, 4]);
        ctx.lineDashOffset = -dashOffsetRef.current;
        ctx.beginPath();
        ctx.moveTo(x1 + nx, y1 + ny);
        ctx.lineTo(x2 + nx, y2 + ny);
        ctx.stroke();

        // Glow
        ctx.strokeStyle = COLORS.commLink;
        ctx.lineWidth = 6;
        ctx.globalAlpha = comm.weight * 0.08;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(x1 + nx, y1 + ny);
        ctx.lineTo(x2 + nx, y2 + ny);
        ctx.stroke();
        ctx.restore();

        // Weight label
        ctx.save();
        const lx = (x1 + x2) / 2 + nx;
        const ly = (y1 + y2) / 2 + ny;
        ctx.fillStyle = COLORS.commLink;
        ctx.globalAlpha = 0.5 + comm.weight * 0.4;
        ctx.font = '500 9px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(comm.weight.toFixed(2), lx, ly - 4);
        ctx.restore();
      }
    }

    /* ─── Layer 3: Intersections ─── */
    for (const int of intersections) {
      const [cx, cy] = gridToCanvas(int.x, int.y);
      const size = 26;
      const half = size / 2;

      // Background
      ctx.save();
      ctx.fillStyle = COLORS.intersectionBg;
      ctx.beginPath();
      roundRect(ctx, cx - half, cy - half, size, size, 6);
      ctx.fill();

      // Border
      const borderColor = int.controlled ? COLORS.controlledBorder : COLORS.fixedBorder;
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = int.controlled ? 2.5 : 1.5;
      ctx.beginPath();
      roundRect(ctx, cx - half, cy - half, size, size, 6);
      ctx.stroke();

      // Glow for controlled
      if (int.controlled) {
        ctx.shadowColor = COLORS.controlledBorder;
        ctx.shadowBlur = 12 + Math.sin(now / 400) * 4;
        ctx.strokeStyle = COLORS.controlledBorder;
        ctx.lineWidth = 1;
        ctx.beginPath();
        roundRect(ctx, cx - half, cy - half, size, size, 6);
        ctx.stroke();
        ctx.shadowBlur = 0;
      }
      ctx.restore();

      /* ─── Layer 4: Traffic Signals ─── */
      const sigSize = 5;
      const sigOffset = half + 6;

      // NS signals (top and bottom)
      const nsColor = SIGNAL_COLORS[int.signal.nsColor] || '#64748b';
      drawSignalDot(ctx, cx, cy - sigOffset, sigSize, nsColor, now);
      drawSignalDot(ctx, cx, cy + sigOffset, sigSize, nsColor, now);

      // EW signals (left and right)
      const ewColor = SIGNAL_COLORS[int.signal.ewColor] || '#64748b';
      drawSignalDot(ctx, cx - sigOffset, cy, sigSize, ewColor, now);
      drawSignalDot(ctx, cx + sigOffset, cy, sigSize, ewColor, now);

      // Label
      ctx.fillStyle = COLORS.labelText;
      ctx.font = '600 9px JetBrains Mono, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(int.id, cx, cy);

      // Countdown (tiny, below label)
      if (int.signal.countdown > 0) {
        ctx.fillStyle = '#64748b';
        ctx.font = '400 7px JetBrains Mono, monospace';
        ctx.fillText(`${int.signal.countdown}s`, cx, cy + half + 16);
      }
    }

    /* ─── Layer 5: Vehicles ─── */
    const vehicleMap = new Map<string, Vehicle>();
    for (const v of vehicles) vehicleMap.set(v.id, v);

    for (const v of vehicles) {
      const interpPos = interp.get(v.id);
      const vx = interpPos ? interpPos.x : v.x;
      const vy = interpPos ? interpPos.y : v.y;
      const va = interpPos ? interpPos.angle : v.angle;

      const [cx, cy] = gridToCanvas(vx, vy);
      const [vw, vh] = getVehicleSize(v.type);

      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate((va * Math.PI) / 180);

      // Emergency vehicle glow
      if (v.is_emergency) {
        const flashPhase = Math.sin(now / 125);
        const glowColor1 = 'rgba(239, 68, 68, 0.6)';
        const glowColor2 = 'rgba(59, 130, 246, 0.6)';

        ctx.shadowColor = flashPhase > 0 ? glowColor1 : glowColor2;
        ctx.shadowBlur = 14 + Math.abs(flashPhase) * 6;

        // Outer glow ring
        ctx.beginPath();
        ctx.arc(0, 0, Math.max(vw, vh) * 0.8, 0, Math.PI * 2);
        ctx.fillStyle = flashPhase > 0 ? 'rgba(239, 68, 68, 0.12)' : 'rgba(59, 130, 246, 0.12)';
        ctx.fill();
      }

      // Vehicle shadow
      ctx.fillStyle = 'rgba(0,0,0,0.3)';
      ctx.beginPath();
      roundRect(ctx, -vw / 2 + 1, -vh / 2 + 1, vw, vh, 2.5);
      ctx.fill();

      // Vehicle body
      ctx.fillStyle = v.color;
      ctx.beginPath();
      roundRect(ctx, -vw / 2, -vh / 2, vw, vh, 2.5);
      ctx.fill();

      // Windshield highlight
      ctx.fillStyle = 'rgba(255,255,255,0.15)';
      ctx.fillRect(-vw / 2 + 1.5, -vh / 2 + 1, vw * 0.3, vh - 2);

      // Emergency lights on top
      if (v.is_emergency && v.flashing) {
        const flash = Math.sin(now / 100) > 0;
        ctx.fillStyle = flash ? '#ef4444' : '#3b82f6';
        ctx.beginPath();
        ctx.arc(vw / 4, 0, 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = flash ? '#3b82f6' : '#ef4444';
        ctx.beginPath();
        ctx.arc(-vw / 4, 0, 2, 0, Math.PI * 2);
        ctx.fill();
      }

      ctx.shadowBlur = 0;
      ctx.restore();
    }

    /* ─── Layer 6: Attention heatmap visualization (subtle) ─── */
    if (showComm && rlInsights?.attentionMatrix) {
      const controlledInts = intersections.filter(i => i.controlled);
      for (let i = 0; i < controlledInts.length; i++) {
        for (let j = i + 1; j < controlledInts.length; j++) {
          if (i >= rlInsights.attentionMatrix.length || j >= rlInsights.attentionMatrix[i].length) continue;
          const weight = rlInsights.attentionMatrix[i][j];
          if (weight < 0.3) continue;

          const [x1, y1] = gridToCanvas(controlledInts[i].x, controlledInts[i].y);
          const [x2, y2] = gridToCanvas(controlledInts[j].x, controlledInts[j].y);

          ctx.save();
          ctx.strokeStyle = '#a855f7';
          ctx.lineWidth = 1 + weight * 2;
          ctx.globalAlpha = weight * 0.15;
          ctx.setLineDash([3, 6]);
          ctx.lineDashOffset = dashOffsetRef.current * 0.5;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    /* ─── Label overlay ─── */
    if (label) {
      ctx.save();
      ctx.fillStyle = 'rgba(15, 23, 42, 0.8)';
      ctx.fillRect(0, 0, w, 28);
      ctx.fillStyle = '#e2e8f0';
      ctx.font = '600 11px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(label, w / 2, 18);
      ctx.restore();
    }

    animFrameRef.current = requestAnimationFrame(draw);
  }, [state, showComm, label]);

  /* ─── Start/stop render loop ─── */
  useEffect(() => {
    timeRef.current = performance.now();
    animFrameRef.current = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(animFrameRef.current);
  }, [draw]);

  return (
    <div className="canvas-container" style={{ width: CANVAS_SIZE, maxWidth: '100%', aspectRatio: '1' }}>
      <canvas
        ref={canvasRef}
        style={{ width: '100%', height: '100%' }}
      />
    </div>
  );
}

/* ─── Utility: rounded rect ─── */
function roundRect(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, w: number, h: number, r: number
) {
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.arcTo(x + w, y, x + w, y + r, r);
  ctx.lineTo(x + w, y + h - r);
  ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
  ctx.lineTo(x + r, y + h);
  ctx.arcTo(x, y + h, x, y + h - r, r);
  ctx.lineTo(x, y + r);
  ctx.arcTo(x, y, x + r, y, r);
}

/* ─── Utility: signal dot ─── */
function drawSignalDot(
  ctx: CanvasRenderingContext2D,
  x: number, y: number, r: number, color: string, now: number
) {
  // Glow
  ctx.save();
  ctx.shadowColor = color;
  ctx.shadowBlur = color === '#22c55e' ? 6 + Math.sin(now / 300) * 2 : 4;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Bright center
  ctx.fillStyle = 'rgba(255,255,255,0.3)';
  ctx.beginPath();
  ctx.arc(x, y, r * 0.4, 0, Math.PI * 2);
  ctx.fill();
}
