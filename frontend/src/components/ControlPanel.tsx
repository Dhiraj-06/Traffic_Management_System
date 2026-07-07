import { useState } from 'react';
import { motion } from 'framer-motion';
import {
  Play,
  Pause,
  RotateCcw,
  Clock,
  Gauge,
  Wifi,
  WifiOff,
  GitCompare,
  Radio,
  Car,
} from 'lucide-react';
import type { SimulationState, DensityLevel, SimMode } from '../types/simulation';

interface ControlPanelProps {
  state: SimulationState | null;
  isConnected: boolean;
  onPause: () => void;
  onResume: () => void;
  onReset: () => void;
  onSetSpeed: (s: number) => void;
  onSetDensity: (d: DensityLevel) => void;
  onSetMode: (m: SimMode) => void;
  onToggleComparison: (v: boolean) => void;
  onToggleCommunication: (v: boolean) => void;
}

const DENSITIES: { label: string; value: DensityLevel }[] = [
  { label: 'Low', value: 'low' },
  { label: 'Medium', value: 'medium' },
  { label: 'High', value: 'high' },
  { label: 'Rush Hour', value: 'rush_hour' },
];

const MODES: { label: string; value: SimMode }[] = [
  { label: 'RL + Comm', value: 'rl_comm' },
  { label: 'RL No Comm', value: 'rl_no_comm' },
  { label: 'RL No GAT', value: 'rl_no_gat' },
  { label: 'Fixed-Time', value: 'fixed_time' },
  { label: 'Random', value: 'random' },
];

function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
}

export default function ControlPanel({
  state,
  isConnected,
  onPause,
  onResume,
  onReset,
  onSetSpeed,
  onSetDensity,
  onSetMode,
  onToggleComparison,
  onToggleCommunication,
}: ControlPanelProps) {
  const [localSpeed, setLocalSpeed] = useState(state?.speed ?? 1);

  const paused = state?.paused ?? false;
  const simTime = state?.simTime ?? 0;
  const density = (state?.density ?? 'medium') as DensityLevel;
  const mode = (state?.mode ?? 'rl_comm') as SimMode;
  const comparisonEnabled = state?.comparisonEnabled ?? false;
  const totalVehicles = state?.rl.metrics.totalVehicles ?? 0;

  const handleSpeedChange = (v: number) => {
    setLocalSpeed(v);
    onSetSpeed(v);
  };

  return (
    <motion.div
      className="glass px-4 py-2.5 flex items-center gap-4 flex-wrap"
      initial={{ opacity: 0, y: -10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
    >
      {/* ─── Connection indicator ─── */}
      <div className="flex items-center gap-2">
        <div
          className={`w-2 h-2 rounded-full ${
            isConnected ? 'bg-green-400 shadow-[0_0_6px_rgba(34,197,94,0.6)]' : 'bg-red-400 shadow-[0_0_6px_rgba(239,68,68,0.6)]'
          }`}
        />
        <span className="text-[10px] text-gray-500 font-mono uppercase">
          {isConnected ? 'LIVE' : 'OFFLINE'}
        </span>
      </div>

      {/* ─── Divider ─── */}
      <div className="w-px h-6 bg-gray-700/50" />

      {/* ─── Play/Pause & Reset ─── */}
      <div className="flex items-center gap-1.5">
        <button
          onClick={paused ? onResume : onPause}
          className="p-2 rounded-lg hover:bg-white/5 transition-all duration-200 group"
          title={paused ? 'Resume' : 'Pause'}
        >
          {paused ? (
            <Play size={16} className="text-green-400 group-hover:drop-shadow-[0_0_4px_rgba(34,197,94,0.5)]" />
          ) : (
            <Pause size={16} className="text-cyan-400 group-hover:drop-shadow-[0_0_4px_rgba(6,182,212,0.5)]" />
          )}
        </button>
        <button
          onClick={onReset}
          className="p-2 rounded-lg hover:bg-white/5 transition-all duration-200 group"
          title="Reset Simulation"
        >
          <RotateCcw size={14} className="text-gray-400 group-hover:text-amber-400 transition-colors" />
        </button>
      </div>

      {/* ─── Clock ─── */}
      <div className="flex items-center gap-1.5">
        <Clock size={12} className="text-gray-500" />
        <span className="text-sm font-mono text-cyan-300 tabular-nums">
          {formatTime(simTime)}
        </span>
        {state && (
          <span className="text-[10px] text-gray-500 font-mono">
            T{state.tick}
          </span>
        )}
      </div>

      <div className="w-px h-6 bg-gray-700/50" />

      {/* ─── Speed Slider ─── */}
      <div className="flex items-center gap-2">
        <Gauge size={12} className="text-gray-500" />
        <input
          type="range"
          min={0.5}
          max={5}
          step={0.5}
          value={localSpeed}
          onChange={(e) => handleSpeedChange(parseFloat(e.target.value))}
          className="w-20"
        />
        <span className="text-[11px] font-mono text-cyan-400 w-8 text-center tabular-nums">
          {localSpeed}x
        </span>
      </div>

      <div className="w-px h-6 bg-gray-700/50" />

      {/* ─── Density Selector ─── */}
      <div className="flex items-center gap-0.5 bg-black/20 rounded-lg p-0.5">
        {DENSITIES.map((d) => (
          <button
            key={d.value}
            onClick={() => onSetDensity(d.value)}
            className={`px-2.5 py-1 rounded-md text-[11px] font-medium transition-all duration-200 ${
              density === d.value
                ? 'bg-cyan-500/15 text-cyan-400 shadow-[0_0_8px_rgba(6,182,212,0.15)]'
                : 'text-gray-500 hover:text-gray-300 hover:bg-white/5'
            }`}
          >
            {d.label}
          </button>
        ))}
      </div>

      <div className="w-px h-6 bg-gray-700/50" />

      {/* ─── Mode Dropdown ─── */}
      <select
        value={mode}
        onChange={(e) => onSetMode(e.target.value as SimMode)}
        className="bg-black/30 border border-gray-700/50 rounded-lg px-3 py-1.5 text-[11px] text-gray-300 font-medium focus:outline-none focus:border-cyan-500/30 cursor-pointer"
      >
        {MODES.map((m) => (
          <option key={m.value} value={m.value}>
            {m.label}
          </option>
        ))}
      </select>

      <div className="w-px h-6 bg-gray-700/50" />

      {/* ─── Toggle: Comparison ─── */}
      <ToggleSwitch
        label="Compare"
        icon={<GitCompare size={12} />}
        checked={comparisonEnabled}
        onChange={onToggleComparison}
        activeColor="purple"
      />

      {/* ─── Toggle: Communication (only when not comparing) ─── */}
      {!comparisonEnabled && (
        <ToggleSwitch
          label="Comm"
          icon={isConnected ? <Radio size={12} /> : <WifiOff size={12} />}
          checked={mode === 'rl_comm'}
          onChange={onToggleCommunication}
          activeColor="cyan"
        />
      )}

      {/* ─── Vehicle Count ─── */}
      <div className="ml-auto flex items-center gap-1.5">
        <Car size={12} className="text-gray-500" />
        <span className="px-2 py-0.5 rounded-full text-[11px] font-mono bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 tabular-nums">
          {totalVehicles}
        </span>
      </div>
    </motion.div>
  );
}

/* ─── Toggle Switch Sub-component ─── */
function ToggleSwitch({
  label,
  icon,
  checked,
  onChange,
  activeColor,
}: {
  label: string;
  icon: React.ReactNode;
  checked: boolean;
  onChange: (v: boolean) => void;
  activeColor: 'cyan' | 'purple' | 'green';
}) {
  const colorMap = {
    cyan: { bg: 'bg-cyan-500', shadow: 'shadow-[0_0_8px_rgba(6,182,212,0.4)]', text: 'text-cyan-400' },
    purple: { bg: 'bg-purple-500', shadow: 'shadow-[0_0_8px_rgba(168,85,247,0.4)]', text: 'text-purple-400' },
    green: { bg: 'bg-green-500', shadow: 'shadow-[0_0_8px_rgba(34,197,94,0.4)]', text: 'text-green-400' },
  };
  const c = colorMap[activeColor];

  return (
    <button
      onClick={() => onChange(!checked)}
      className="flex items-center gap-1.5 group"
    >
      <span className={`text-[11px] font-medium ${checked ? c.text : 'text-gray-500'} transition-colors`}>
        {icon}
      </span>
      <span className={`text-[11px] font-medium ${checked ? c.text : 'text-gray-500'} transition-colors`}>
        {label}
      </span>
      <div
        className={`relative w-8 h-4 rounded-full transition-all duration-300 ${
          checked ? `${c.bg}/30 ${c.shadow}` : 'bg-gray-700/50'
        }`}
      >
        <div
          className={`absolute top-0.5 w-3 h-3 rounded-full transition-all duration-300 ${
            checked ? `${c.bg} translate-x-4` : 'bg-gray-500 translate-x-0.5'
          }`}
        />
      </div>
    </button>
  );
}
