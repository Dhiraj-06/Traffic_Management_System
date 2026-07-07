import { motion } from 'framer-motion';
import { useSimulation } from './hooks/useSimulation';
import ControlPanel from './components/ControlPanel';
import MetricsDashboard from './components/MetricsDashboard';
import TrafficCanvas from './components/TrafficCanvas';
import ComparisonView from './components/ComparisonView';
import VehicleSpawner from './components/VehicleSpawner';
import AnalyticsPanel from './components/AnalyticsPanel';
import CommVisualization from './components/CommVisualization';
import { Shield, Activity, Radio, Cpu, RefreshCw } from 'lucide-react';

export default function App() {
  const {
    state,
    isConnected,
    spawnVehicle,
    setMode,
    setDensity,
    setSpeed,
    pause,
    resume,
    reset,
    clearTraffic,
    toggleCommunication,
    toggleComparison,
    burstTraffic,
  } = useSimulation();

  const handleToggleCommunication = (enabled: boolean) => {
    // If enabling communication, switch to 'rl_comm', else switch to 'rl_no_comm'
    setMode(enabled ? 'rl_comm' : 'rl_no_comm');
    toggleCommunication(enabled);
  };

  const handleToggleComparison = (enabled: boolean) => {
    toggleComparison(enabled);
  };

  // Determine active emergency count
  const rlEmergencyCount = state?.rl.vehicles.filter((v) => v.is_emergency).length ?? 0;
  const baseEmergencyCount = state?.baseline?.vehicles.filter((v) => v.is_emergency).length ?? 0;
  const totalEmergencyVehicles = rlEmergencyCount + baseEmergencyCount;

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#0a0e1a] via-[#121829] to-[#0d111e] text-slate-100 flex flex-col p-4 md:p-6 gap-6 relative select-none">
      {/* ─── Background Cyber Glow Grid ─── */}
      <div className="absolute inset-0 pointer-events-none overflow-hidden opacity-30">
        <div className="absolute top-[-10%] left-[-10%] w-[50%] h-[50%] bg-[radial-gradient(circle,rgba(6,182,212,0.15)_0%,transparent_70%)] rounded-full blur-[100px]" />
        <div className="absolute bottom-[-10%] right-[-10%] w-[50%] h-[50%] bg-[radial-gradient(circle,rgba(168,85,247,0.15)_0%,transparent_70%)] rounded-full blur-[100px]" />
      </div>

      {/* ─── Premium Header Bar ─── */}
      <header className="flex flex-col lg:flex-row items-start lg:items-center justify-between gap-4 glass p-4 md:px-6 md:py-4 z-10">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-gradient-to-tr from-cyan-500/10 to-purple-500/10 border border-cyan-500/20 text-cyan-400 relative">
            <Cpu size={24} className="animate-pulse" />
            <span className="absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-xl md:text-2xl font-black uppercase tracking-wider bg-gradient-to-r from-cyan-400 via-indigo-200 to-purple-400 bg-clip-text text-transparent">
                Cooperative MARL Traffic Control
              </h1>
              <span className="text-[9px] font-mono font-black border border-purple-500/30 text-purple-400 px-2 py-0.5 rounded-full bg-purple-500/5">
                v2.0
              </span>
            </div>
            <p className="text-[10px] md:text-xs text-slate-400 font-medium max-w-xl leading-relaxed mt-0.5">
              Urban Traffic Control Platform via Communication-Aware Graph Attention Networks (GAT) with Side-by-Side A/B Simulation
            </p>
          </div>
        </div>

        {/* ─── Real-Time Stream Status & Stats ─── */}
        <div className="flex items-center gap-4 flex-wrap w-full lg:w-auto justify-start lg:justify-end">
          {isConnected && state && (
            <div className="flex items-center gap-3 bg-black/30 border border-slate-800/80 px-3.5 py-1.5 rounded-xl font-mono text-[10px] md:text-xs text-slate-400">
              <div className="flex items-center gap-1.5 border-r border-slate-800/80 pr-3">
                <Activity size={12} className="text-cyan-400" />
                <span>Tick: <span className="text-cyan-300 font-semibold">{state.tick}</span></span>
              </div>
              <div className="flex items-center gap-1.5 border-r border-slate-800/80 pr-3 pl-0.5">
                <Radio size={12} className={state.mode === 'rl_comm' ? 'text-purple-400' : 'text-slate-500'} />
                <span>GAT Comm: <span className={state.mode === 'rl_comm' ? 'text-purple-300 font-semibold' : 'text-slate-500'}>{state.mode === 'rl_comm' ? 'ON' : 'OFF'}</span></span>
              </div>
              {totalEmergencyVehicles > 0 && (
                <div className="flex items-center gap-1.5 pl-0.5 text-red-400 animate-pulse">
                  <Shield size={12} />
                  <span>Sirens: <span className="font-bold">{totalEmergencyVehicles}</span></span>
                </div>
              )}
            </div>
          )}

          <div className="flex items-center gap-2">
            <span
              className={`w-2.5 h-2.5 rounded-full ${
                isConnected
                  ? 'bg-green-400 shadow-[0_0_10px_rgba(74,222,128,0.5)] animate-pulse'
                  : 'bg-red-500 shadow-[0_0_10px_rgba(239,68,68,0.5)]'
              }`}
            />
            <span className="text-xs font-mono font-bold tracking-wider uppercase text-slate-300">
              {isConnected ? 'STREAMING ACTIVE' : 'CONNECTING...'}
            </span>
          </div>
        </div>
      </header>

      {/* ─── Connected Dashboard State ─── */}
      {!isConnected ? (
        <div className="flex-1 flex flex-col items-center justify-center min-h-[50vh] relative z-10">
          <motion.div
            className="glass p-8 max-w-md w-full text-center flex flex-col items-center gap-6"
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.4 }}
          >
            <div className="relative">
              <div className="w-20 h-20 rounded-full border-2 border-slate-800/50 flex items-center justify-center relative">
                <RefreshCw size={36} className="text-cyan-500 animate-spin-slow" />
              </div>
              <span className="absolute inset-0 w-20 h-20 rounded-full border-2 border-cyan-500/20 animate-ping" />
            </div>

            <div className="space-y-2">
              <h3 className="text-lg font-bold text-slate-100 uppercase tracking-widest text-glow-cyan text-cyan-400">
                Awaiting Connection
              </h3>
              <p className="text-xs text-slate-400 leading-relaxed">
                Attempting to establish real-time stream connection with the Python FastAPI traffic simulation control server...
              </p>
            </div>

            <div className="w-full bg-black/45 border border-slate-800/60 p-3.5 rounded-xl font-mono text-[10px] text-slate-500 text-left space-y-1 leading-relaxed">
              <div className="flex justify-between">
                <span>Target WebSocket:</span>
                <span className="text-cyan-400">ws://localhost:8000/ws/simulation</span>
              </div>
              <div className="flex justify-between">
                <span>Target REST API:</span>
                <span className="text-purple-400">http://localhost:8000/api</span>
              </div>
              <div className="mt-2 border-t border-slate-800/40 pt-2 flex items-center justify-center gap-1.5 text-center text-slate-400">
                <span className="w-1.5 h-1.5 rounded-full bg-amber-400 animate-ping" />
                <span>Start backend: <code>python main.py server</code></span>
              </div>
            </div>
          </motion.div>
        </div>
      ) : (
        <main className="flex-1 flex flex-col gap-5 z-10">
          {/* ─── Top Bar metrics ─── */}
          <MetricsDashboard
            metrics={state?.rl.metrics ?? null}
            baselineMetrics={state?.baseline?.metrics ?? null}
            history={state?.metricsHistory ?? null}
            comparisonEnabled={state?.comparisonEnabled ?? false}
          />

          {/* ─── Simulation Controls panel ─── */}
          <ControlPanel
            state={state}
            isConnected={isConnected}
            onPause={pause}
            onResume={resume}
            onReset={reset}
            onSetSpeed={setSpeed}
            onSetDensity={setDensity}
            onSetMode={setMode}
            onToggleComparison={handleToggleComparison}
            onToggleCommunication={handleToggleCommunication}
          />

          {/* ─── Layout Switch: Comparison vs Standard RL Grid ─── */}
          {state?.comparisonEnabled ? (
            /* Side-by-side Simulation Canvas Panels */
            <div className="flex flex-col xl:flex-row gap-5 items-start">
              <div className="w-full xl:w-[70%]">
                <ComparisonView state={state} />
              </div>
              <div className="w-full xl:w-[30%] flex flex-col gap-4">
                <VehicleSpawner
                  onSpawn={spawnVehicle}
                  onBurst={burstTraffic}
                  onClear={clearTraffic}
                  totalVehicles={state.rl.metrics.totalVehicles}
                />
                <AnalyticsPanel
                  history={state.metricsHistory}
                  rlInsights={state.rl.rlInsights ?? null}
                  rlMetrics={state.rl.metrics}
                  baselineMetrics={state.baseline?.metrics ?? null}
                  comparisonEnabled={true}
                />
              </div>
            </div>
          ) : (
            /* Single Grid Simulation Canvas Layout with GAT and MARL Focus */
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              {/* Left Grid: 2D Traffic Animation and manual vehicle spawner */}
              <div className="lg:col-span-5 flex flex-col gap-5">
                <div className="glass p-3 flex flex-col items-center">
                  <div className="flex items-center gap-2 mb-2 w-full px-2">
                    <span className="text-md">🤖</span>
                    <h3 className="text-xs font-bold tracking-wider text-slate-400 uppercase">
                      MARL GAT Signal Control Network
                    </h3>
                    <span className="ml-auto px-2 py-0.5 text-[9px] font-mono rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 uppercase">
                      {state?.mode.replace('_', ' ')}
                    </span>
                  </div>
                  <TrafficCanvas state={state?.rl ?? null} showComm={true} label="RL Signal Network" />
                </div>

                <VehicleSpawner
                  onSpawn={spawnVehicle}
                  onBurst={burstTraffic}
                  onClear={clearTraffic}
                  totalVehicles={state?.rl.metrics.totalVehicles ?? 0}
                />
              </div>

              {/* Middle Column: Communication Insights, policy confidence logs */}
              <div className="lg:col-span-3 flex flex-col gap-5">
                {state && <CommVisualization state={state} />}
              </div>

              {/* Right Column: In-depth Recharts metrics timeline and Attention heatmaps */}
              <div className="lg:col-span-4 flex flex-col gap-5">
                <AnalyticsPanel
                  history={state?.metricsHistory ?? null}
                  rlInsights={state?.rl.rlInsights ?? null}
                  rlMetrics={state?.rl.metrics ?? null}
                  baselineMetrics={state?.baseline?.metrics ?? null}
                  comparisonEnabled={false}
                />
              </div>
            </div>
          )}
        </main>
      )}
    </div>
  );
}
