import { motion } from 'framer-motion';
import TrafficCanvas from './TrafficCanvas';
import type { SimulationState } from '../types/simulation';

interface ComparisonViewProps {
  state: SimulationState;
}

export default function ComparisonView({ state }: ComparisonViewProps) {
  const rlMetrics = state.rl.metrics;
  const baseMetrics = state.baseline?.metrics;

  const deltas = baseMetrics
    ? [
        {
          label: 'Wait Time',
          rl: rlMetrics.avgWaitingTime,
          base: baseMetrics.avgWaitingTime,
          unit: 's',
          lowerBetter: true,
        },
        {
          label: 'Throughput',
          rl: rlMetrics.throughput,
          base: baseMetrics.throughput,
          unit: '/m',
          lowerBetter: false,
        },
        {
          label: 'Queue',
          rl: rlMetrics.avgQueueLength,
          base: baseMetrics.avgQueueLength,
          unit: '',
          lowerBetter: true,
        },
        {
          label: 'Speed',
          rl: rlMetrics.avgSpeed,
          base: baseMetrics.avgSpeed,
          unit: 'km/h',
          lowerBetter: false,
        },
        {
          label: 'CO₂',
          rl: rlMetrics.co2Estimate,
          base: baseMetrics.co2Estimate,
          unit: 'g',
          lowerBetter: true,
        },
      ]
    : [];

  return (
    <div className="flex flex-col gap-3 w-full">
      <div className="flex gap-4 w-full items-start">
        {/* RL Panel */}
        <motion.div
          className="flex-1 glass p-3"
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.4 }}
        >
          <div className="flex items-center gap-2 mb-3 px-2">
            <span className="text-lg">🤖</span>
            <h3 className="text-sm font-semibold bg-gradient-to-r from-cyan-400 to-purple-400 bg-clip-text text-transparent">
              RL + Communication + GAT
            </h3>
            <span className="ml-auto px-2 py-0.5 text-[10px] font-mono rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
              LIVE
            </span>
          </div>
          <div className="flex justify-center">
            <TrafficCanvas state={state.rl} showComm label="RL Agent Network" />
          </div>
        </motion.div>

        {/* Baseline Panel */}
        <motion.div
          className="flex-1 glass p-3"
          initial={{ opacity: 0, x: 20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.4, delay: 0.1 }}
        >
          <div className="flex items-center gap-2 mb-3 px-2">
            <span className="text-lg">🚦</span>
            <h3 className="text-sm font-semibold text-gray-400">
              Traditional Fixed-Time Signals
            </h3>
            <span className="ml-auto px-2 py-0.5 text-[10px] font-mono rounded-full bg-gray-500/10 text-gray-400 border border-gray-500/20">
              BASELINE
            </span>
          </div>
          <div className="flex justify-center">
            <TrafficCanvas
              state={state.baseline || state.rl}
              showComm={false}
              label="Fixed-Time Control"
            />
          </div>
        </motion.div>
      </div>

      {/* Delta Metrics Bar */}
      {deltas.length > 0 && (
        <motion.div
          className="glass-sm p-3 flex items-center justify-center gap-6 flex-wrap"
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3, delay: 0.2 }}
        >
          <span className="text-[11px] text-gray-500 font-semibold uppercase tracking-wider">
            Improvement
          </span>
          {deltas.map((d) => {
            const pct =
              d.base !== 0
                ? ((d.rl - d.base) / Math.abs(d.base)) * 100
                : 0;
            const improved = d.lowerBetter ? pct < 0 : pct > 0;
            const absPct = Math.abs(pct);

            return (
              <div key={d.label} className="flex items-center gap-1.5">
                <span className="text-[11px] text-gray-400">{d.label}:</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-semibold font-mono ${
                    improved
                      ? 'bg-green-500/10 text-green-400 border border-green-500/20'
                      : 'bg-red-500/10 text-red-400 border border-red-500/20'
                  }`}
                >
                  {improved ? '↓' : '↑'} {absPct.toFixed(1)}%
                </span>
              </div>
            );
          })}
        </motion.div>
      )}
    </div>
  );
}
