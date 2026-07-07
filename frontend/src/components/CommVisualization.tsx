import { motion } from 'framer-motion';
import type { SimulationState } from '../types/simulation';

interface CommVisualizationProps {
  state: SimulationState;
}

export default function CommVisualization({ state }: CommVisualizationProps) {
  const rlState = state.rl;
  const insights = rlState.rlInsights;
  const commEnabled = state.mode === 'rl_comm';

  const controlled = ['B1', 'B2', 'C1', 'C2'];

  // Messages per second (dynamic mockup based on ticks/vehicles/speed)
  const messagesPerSec = commEnabled && !state.paused
    ? Math.round(15 + (rlState.vehicles.length * 0.4) * state.speed)
    : 0;

  // Average gate activation
  const avgActivation = commEnabled && insights?.agents
    ? Math.round(
        (controlled.reduce((sum, id) => sum + (insights.agents[id]?.gateValue || 0), 0) / 4) * 100
      )
    : 0;

  return (
    <div className="w-full flex flex-col gap-4">
      {/* ─── Communication Status Card ─── */}
      <div className="glass p-4 relative overflow-hidden">
        <div className="flex items-center justify-between mb-3">
          <h4 className="text-xs font-bold tracking-wider text-gray-400 uppercase">
            GAT Communication
          </h4>
          <span
            className={`flex items-center gap-1.5 px-2.5 py-0.5 text-[10px] font-semibold rounded-full border ${
              commEnabled
                ? 'bg-cyan-500/10 text-cyan-400 border-cyan-500/30'
                : 'bg-gray-500/10 text-gray-500 border-gray-500/20'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                commEnabled ? 'bg-cyan-400 animate-pulse' : 'bg-gray-500'
              }`}
            />
            {commEnabled ? 'ACTIVE' : 'DISABLED'}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-3 mt-4">
          <div className="glass-sm p-3">
            <span className="text-[10px] text-gray-400 block mb-1">Exchange Rate</span>
            <span className="text-xl font-bold font-mono text-cyan-400 text-glow-cyan">
              {messagesPerSec} <span className="text-xs font-normal text-gray-500">msg/s</span>
            </span>
          </div>
          <div className="glass-sm p-3">
            <span className="text-[10px] text-gray-400 block mb-1">Avg Gate Activation</span>
            <span className="text-xl font-bold font-mono text-purple-400 text-glow-purple">
              {avgActivation}%
            </span>
          </div>
        </div>
      </div>

      {/* ─── Gate Activation Per Agent ─── */}
      {commEnabled && (
        <div className="glass p-4">
          <h4 className="text-xs font-bold tracking-wider text-gray-400 uppercase mb-4">
            Gate Activation Ratio
          </h4>
          <div className="flex flex-col gap-3">
            {controlled.map((id) => {
              const gateVal = insights?.agents?.[id]?.gateValue || 0;
              const pct = Math.round(gateVal * 100);

              return (
                <div key={id} className="flex items-center justify-between gap-4">
                  <span className="text-xs font-mono font-bold text-gray-300 w-6">{id}</span>
                  <div className="flex-1 h-2 bg-gray-900 rounded-full overflow-hidden border border-gray-800">
                    <motion.div
                      className="h-full bg-gradient-to-r from-cyan-500 to-purple-500 rounded-full"
                      initial={{ width: 0 }}
                      animate={{ width: `${pct}%` }}
                      transition={{ duration: 0.3 }}
                    />
                  </div>
                  <span className="text-xs font-mono text-cyan-400 w-10 text-right">{pct}%</span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* ─── Controlled Agent Status Cards ─── */}
      <div className="flex flex-col gap-3">
        <h4 className="text-xs font-bold tracking-wider text-gray-400 uppercase px-1">
          MARL Policy Agents
        </h4>
        <div className="grid grid-cols-2 gap-3">
          {controlled.map((id) => {
            const agent = insights?.agents?.[id];
            const confidence = agent?.confidence || 0.25;
            const reward = agent?.reward || 0;
            const congestion = agent?.congestionScore || 0;

            const intersection = rlState.intersections.find((i) => i.id === id);
            const countdown = intersection?.signal.countdown || 0;
            const phase = agent?.phase || 'NS_GREEN';

            // Phase display label
            const phaseLabel = phase.replace('_', ' ');

            // Color scheme based on signal status
            const activeColor = intersection?.signal.nsColor === 'green' || intersection?.signal.ewColor === 'green'
              ? 'text-green-400'
              : intersection?.signal.nsColor === 'yellow' || intersection?.signal.ewColor === 'yellow'
              ? 'text-yellow-400'
              : 'text-red-400';

            return (
              <motion.div
                key={id}
                className="glass p-3 relative overflow-hidden"
                whileHover={{ scale: 1.02, borderColor: 'rgba(168, 85, 247, 0.4)' }}
                transition={{ duration: 0.2 }}
              >
                {/* Glow bar */}
                <div className="absolute top-0 left-0 right-0 h-1 bg-gradient-to-r from-purple-500 to-cyan-500" />

                <div className="flex justify-between items-center mb-2">
                  <span className="text-sm font-bold font-mono text-glow-purple text-purple-400">
                    Agent {id}
                  </span>
                  <span className="text-[10px] font-mono text-gray-500 font-semibold bg-gray-900/50 px-1.5 py-0.5 rounded border border-gray-800">
                    {countdown}s
                  </span>
                </div>

                <div className="flex flex-col gap-1.5">
                  <div>
                    <span className="text-[9px] text-gray-500 block leading-tight">Current Phase</span>
                    <span className={`text-[11px] font-semibold uppercase leading-tight ${activeColor}`}>
                      {phaseLabel}
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2 mt-1">
                    <div>
                      <span className="text-[9px] text-gray-500 block leading-tight">Confidence</span>
                      <span className="text-xs font-mono font-bold text-gray-300">
                        {Math.round(confidence * 100)}%
                      </span>
                    </div>
                    <div>
                      <span className="text-[9px] text-gray-500 block leading-tight">Congestion</span>
                      <span
                        className={`text-xs font-mono font-bold ${
                          congestion > 0.6
                            ? 'text-red-400'
                            : congestion > 0.3
                            ? 'text-yellow-400'
                            : 'text-green-400'
                        }`}
                      >
                        {Math.round(congestion * 100)}%
                      </span>
                    </div>
                  </div>

                  <div className="border-t border-gray-800/80 pt-1.5 mt-1.5 flex justify-between items-center">
                    <span className="text-[9px] text-gray-500">Local Reward</span>
                    <span
                      className={`text-xs font-mono font-bold ${
                        reward >= 0 ? 'text-green-400' : 'text-red-400'
                      }`}
                    >
                      {reward >= 0 ? '+' : ''}
                      {reward.toFixed(2)}
                    </span>
                  </div>
                </div>
              </motion.div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
