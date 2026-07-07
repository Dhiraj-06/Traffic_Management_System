import { useState, useMemo } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  Radar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import type { MetricsHistory, RLInsights, Metrics } from '../types/simulation';

interface AnalyticsPanelProps {
  history: MetricsHistory | null;
  rlInsights: RLInsights | null;
  rlMetrics: Metrics | null;
  baselineMetrics: Metrics | null;
  comparisonEnabled: boolean;
}

const TABS = ['Performance', 'Comparison', 'RL Insights'] as const;
type Tab = (typeof TABS)[number];

const CHART_COLORS = {
  cyan: '#06b6d4',
  purple: '#a855f7',
  green: '#22c55e',
  amber: '#f59e0b',
  red: '#ef4444',
  gray: '#64748b',
};

const GRID_STROKE = 'rgba(99,102,241,0.08)';
const AXIS_TICK = { fill: '#64748b', fontSize: 10 };

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload) return null;
  return (
    <div className="glass-sm px-3 py-2 text-[11px]">
      <p className="text-gray-400 mb-1">T={label}</p>
      {payload.map((p: any, i: number) => (
        <p key={i} style={{ color: p.stroke || p.fill }} className="font-mono">
          {p.name}: {typeof p.value === 'number' ? p.value.toFixed(2) : p.value}
        </p>
      ))}
    </div>
  );
};

export default function AnalyticsPanel({
  history,
  rlInsights,
  rlMetrics,
  baselineMetrics,
  comparisonEnabled,
}: AnalyticsPanelProps) {
  const [activeTab, setActiveTab] = useState<Tab>('Performance');

  /* ─── Formatted line chart data ─── */
  const lineData = useMemo(() => {
    if (!history) return [];
    const len = history.timestamps.length;
    const last = Math.min(len, 60);
    const start = len - last;
    return history.timestamps.slice(start).map((t, i) => ({
      t,
      rlWait: history.rl.waitingTime[start + i] ?? 0,
      rlThroughput: history.rl.throughput[start + i] ?? 0,
      rlQueue: history.rl.queueLength[start + i] ?? 0,
      rlSpeed: history.rl.speed[start + i] ?? 0,
      baseWait: history.baseline.waitingTime[start + i] ?? 0,
      baseThroughput: history.baseline.throughput[start + i] ?? 0,
      baseQueue: history.baseline.queueLength[start + i] ?? 0,
      baseSpeed: history.baseline.speed[start + i] ?? 0,
    }));
  }, [history]);

  /* ─── Comparison bar chart data ─── */
  const barData = useMemo(() => {
    if (!rlMetrics || !baselineMetrics) return [];
    return [
      { name: 'Wait Time', RL: rlMetrics.avgWaitingTime, Baseline: baselineMetrics.avgWaitingTime },
      { name: 'Queue', RL: rlMetrics.avgQueueLength, Baseline: baselineMetrics.avgQueueLength },
      { name: 'Throughput', RL: rlMetrics.throughput, Baseline: baselineMetrics.throughput },
      { name: 'Speed', RL: rlMetrics.avgSpeed, Baseline: baselineMetrics.avgSpeed },
      { name: 'Congestion', RL: rlMetrics.congestionPct, Baseline: baselineMetrics.congestionPct },
    ];
  }, [rlMetrics, baselineMetrics]);

  /* ─── Radar data ─── */
  const radarData = useMemo(() => {
    if (!rlMetrics || !baselineMetrics) return [];
    const normalize = (val: number, max: number) => Math.min(100, (val / max) * 100);
    return [
      { metric: 'Speed', RL: normalize(rlMetrics.avgSpeed, 60), Baseline: normalize(baselineMetrics.avgSpeed, 60) },
      { metric: 'Throughput', RL: normalize(rlMetrics.throughput, 30), Baseline: normalize(baselineMetrics.throughput, 30) },
      { metric: 'Low Wait', RL: normalize(100 - rlMetrics.avgWaitingTime, 100), Baseline: normalize(100 - baselineMetrics.avgWaitingTime, 100) },
      { metric: 'Short Queue', RL: normalize(10 - rlMetrics.avgQueueLength, 10), Baseline: normalize(10 - baselineMetrics.avgQueueLength, 10) },
      { metric: 'Low Congest.', RL: normalize(100 - rlMetrics.congestionPct, 100), Baseline: normalize(100 - baselineMetrics.congestionPct, 100) },
      { metric: 'Cleared', RL: normalize(rlMetrics.vehiclesCleared, 300), Baseline: normalize(baselineMetrics.vehiclesCleared, 300) },
    ];
  }, [rlMetrics, baselineMetrics]);

  /* ─── Attention heatmap ─── */
  const controlledIds = useMemo(() => {
    if (!rlInsights?.agents) return [];
    return Object.keys(rlInsights.agents);
  }, [rlInsights]);

  return (
    <motion.div
      className="glass overflow-hidden"
      initial={{ opacity: 0, y: 15 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay: 0.2 }}
    >
      {/* Tab bar */}
      <div className="flex items-center border-b border-gray-700/30 px-4">
        {TABS.map((tab) => {
          if (tab === 'Comparison' && !comparisonEnabled) return null;
          return (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-4 py-2.5 text-[12px] font-semibold transition-all duration-200 border-b-2 ${
                activeTab === tab
                  ? 'border-cyan-400 text-cyan-400'
                  : 'border-transparent text-gray-500 hover:text-gray-300'
              }`}
            >
              {tab}
            </button>
          );
        })}
      </div>

      {/* Tab content */}
      <div className="p-4">
        <AnimatePresence mode="wait">
          {activeTab === 'Performance' && (
            <motion.div
              key="perf"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="grid grid-cols-1 md:grid-cols-2 gap-4"
            >
              {/* Waiting Time Chart */}
              <ChartCard title="Waiting Time">
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart data={lineData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
                    <XAxis dataKey="t" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <Tooltip content={<CustomTooltip />} />
                    <Line type="monotone" dataKey="rlWait" name="RL" stroke={CHART_COLORS.cyan} strokeWidth={2} dot={false} isAnimationActive={false} />
                    {comparisonEnabled && (
                      <Line type="monotone" dataKey="baseWait" name="Baseline" stroke={CHART_COLORS.gray} strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>

              {/* Throughput Chart */}
              <ChartCard title="Throughput">
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart data={lineData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
                    <XAxis dataKey="t" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <Tooltip content={<CustomTooltip />} />
                    <Line type="monotone" dataKey="rlThroughput" name="RL" stroke={CHART_COLORS.green} strokeWidth={2} dot={false} isAnimationActive={false} />
                    {comparisonEnabled && (
                      <Line type="monotone" dataKey="baseThroughput" name="Baseline" stroke={CHART_COLORS.gray} strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>

              {/* Queue Length Chart */}
              <ChartCard title="Queue Length">
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart data={lineData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
                    <XAxis dataKey="t" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <Tooltip content={<CustomTooltip />} />
                    <Line type="monotone" dataKey="rlQueue" name="RL" stroke={CHART_COLORS.purple} strokeWidth={2} dot={false} isAnimationActive={false} />
                    {comparisonEnabled && (
                      <Line type="monotone" dataKey="baseQueue" name="Baseline" stroke={CHART_COLORS.gray} strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>

              {/* Speed Chart */}
              <ChartCard title="Average Speed">
                <ResponsiveContainer width="100%" height={180}>
                  <LineChart data={lineData}>
                    <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
                    <XAxis dataKey="t" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <Tooltip content={<CustomTooltip />} />
                    <Line type="monotone" dataKey="rlSpeed" name="RL" stroke={CHART_COLORS.amber} strokeWidth={2} dot={false} isAnimationActive={false} />
                    {comparisonEnabled && (
                      <Line type="monotone" dataKey="baseSpeed" name="Baseline" stroke={CHART_COLORS.gray} strokeWidth={1.5} strokeDasharray="4 4" dot={false} isAnimationActive={false} />
                    )}
                  </LineChart>
                </ResponsiveContainer>
              </ChartCard>
            </motion.div>
          )}

          {activeTab === 'Comparison' && comparisonEnabled && (
            <motion.div
              key="comp"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="grid grid-cols-1 md:grid-cols-2 gap-4"
            >
              {/* Bar Chart */}
              <ChartCard title="RL vs Baseline Metrics">
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={barData} barGap={4}>
                    <CartesianGrid strokeDasharray="3 3" stroke={GRID_STROKE} />
                    <XAxis dataKey="name" tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <YAxis tick={AXIS_TICK} axisLine={false} tickLine={false} />
                    <Tooltip content={<CustomTooltip />} />
                    <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8' }} />
                    <Bar dataKey="RL" fill={CHART_COLORS.cyan} radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Baseline" fill={CHART_COLORS.gray} radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </ChartCard>

              {/* Radar Chart */}
              <ChartCard title="Overall Performance Comparison">
                <ResponsiveContainer width="100%" height={220}>
                  <RadarChart data={radarData} cx="50%" cy="50%" outerRadius="70%">
                    <PolarGrid stroke={GRID_STROKE} />
                    <PolarAngleAxis dataKey="metric" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                    <Radar name="RL" dataKey="RL" stroke={CHART_COLORS.cyan} fill={CHART_COLORS.cyan} fillOpacity={0.15} strokeWidth={2} />
                    <Radar name="Baseline" dataKey="Baseline" stroke={CHART_COLORS.gray} fill={CHART_COLORS.gray} fillOpacity={0.08} strokeWidth={1.5} />
                    <Tooltip content={<CustomTooltip />} />
                    <Legend wrapperStyle={{ fontSize: 11, color: '#94a3b8' }} />
                  </RadarChart>
                </ResponsiveContainer>
              </ChartCard>

              {/* Improvement badges */}
              <div className="md:col-span-2 flex flex-wrap gap-3 items-center justify-center">
                {barData.map((d) => {
                  if (d.Baseline === 0) return null;
                  const pct = ((d.RL - d.Baseline) / Math.abs(d.Baseline)) * 100;
                  const lowerBetter = ['Wait Time', 'Queue', 'Congestion'].includes(d.name);
                  const improved = lowerBetter ? pct < 0 : pct > 0;
                  return (
                    <div
                      key={d.name}
                      className={`px-3 py-1.5 rounded-lg text-[11px] font-semibold border ${
                        improved
                          ? 'bg-green-500/10 border-green-500/20 text-green-400'
                          : 'bg-red-500/10 border-red-500/20 text-red-400'
                      }`}
                    >
                      {d.name}: {improved ? '✓' : '✗'} {Math.abs(pct).toFixed(1)}%
                    </div>
                  );
                })}
              </div>
            </motion.div>
          )}

          {activeTab === 'RL Insights' && (
            <motion.div
              key="rl"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="grid grid-cols-1 md:grid-cols-3 gap-4"
            >
              {/* Attention Heatmap */}
              <ChartCard title="Attention Weight Heatmap">
                {rlInsights?.attentionMatrix ? (
                  <div className="flex flex-col items-center gap-1 py-2">
                    {/* Column headers */}
                    <div className="flex gap-1 ml-10">
                      {controlledIds.map((id) => (
                        <div key={id} className="w-12 text-center text-[10px] font-mono text-gray-400">
                          {id}
                        </div>
                      ))}
                    </div>
                    {/* Rows */}
                    {rlInsights.attentionMatrix.map((row, i) => (
                      <div key={i} className="flex items-center gap-1">
                        <span className="w-8 text-right text-[10px] font-mono text-gray-400">
                          {controlledIds[i] ?? `R${i}`}
                        </span>
                        {row.map((val, j) => {
                          const hue = val > 0.7 ? 280 : val > 0.4 ? 200 : 210;
                          const lightness = 20 + val * 30;
                          const opacity = 0.3 + val * 0.7;
                          return (
                            <div
                              key={j}
                              className="w-12 h-10 rounded flex items-center justify-center text-[10px] font-mono border border-gray-700/30"
                              style={{
                                backgroundColor: `hsla(${hue}, 70%, ${lightness}%, ${opacity})`,
                              }}
                              title={`${controlledIds[i] ?? i} → ${controlledIds[j] ?? j}: ${val.toFixed(2)}`}
                            >
                              {val.toFixed(2)}
                            </div>
                          );
                        })}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="flex items-center justify-center h-40 text-gray-500 text-sm">
                    No attention data
                  </div>
                )}
              </ChartCard>

              {/* Gate Activation + Confidence */}
              <ChartCard title="Gate Activation & Confidence">
                <div className="space-y-3 py-2">
                  {rlInsights?.agents &&
                    Object.entries(rlInsights.agents).map(([id, agent]) => (
                      <div key={id} className="space-y-1">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-mono text-purple-400 font-semibold">{id}</span>
                          <span className="text-[10px] font-mono text-gray-500">
                            Gate: {(agent.gateValue * 100).toFixed(0)}%
                          </span>
                        </div>
                        {/* Gate bar */}
                        <div className="h-2 bg-gray-800 rounded-full overflow-hidden">
                          <motion.div
                            className="h-full rounded-full bg-gradient-to-r from-purple-600 to-cyan-400"
                            initial={{ width: 0 }}
                            animate={{ width: `${agent.gateValue * 100}%` }}
                            transition={{ duration: 0.5 }}
                          />
                        </div>
                        {/* Confidence bar */}
                        <div className="flex items-center gap-2">
                          <span className="text-[9px] text-gray-500 w-14">Confidence</span>
                          <div className="flex-1 h-1.5 bg-gray-800 rounded-full overflow-hidden">
                            <motion.div
                              className="h-full rounded-full bg-gradient-to-r from-green-600 to-green-400"
                              initial={{ width: 0 }}
                              animate={{ width: `${agent.confidence * 100}%` }}
                              transition={{ duration: 0.5 }}
                            />
                          </div>
                          <span className="text-[9px] font-mono text-green-400 w-8 text-right">
                            {(agent.confidence * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  {(!rlInsights?.agents || Object.keys(rlInsights.agents).length === 0) && (
                    <div className="flex items-center justify-center h-32 text-gray-500 text-sm">
                      No agent data
                    </div>
                  )}
                </div>
              </ChartCard>

              {/* Agent Actions/Phases */}
              <ChartCard title="Agent Actions & Phases">
                <div className="space-y-2 py-2">
                  {rlInsights?.agents &&
                    Object.entries(rlInsights.agents).map(([id, agent]) => (
                      <div
                        key={id}
                        className="p-2.5 rounded-lg bg-black/20 border border-gray-700/30 space-y-1.5"
                      >
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-semibold text-gray-200 font-mono">{id}</span>
                          <span
                            className={`px-1.5 py-0.5 rounded text-[9px] font-mono ${
                              agent.phase.includes('NS')
                                ? 'bg-green-500/10 text-green-400 border border-green-500/20'
                                : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                            }`}
                          >
                            {agent.phase}
                          </span>
                        </div>
                        <div className="grid grid-cols-2 gap-x-4 gap-y-0.5 text-[10px]">
                          <span className="text-gray-500">Action</span>
                          <span className="text-gray-300 font-mono text-right">{agent.action}</span>
                          <span className="text-gray-500">Reward</span>
                          <span className="text-amber-400 font-mono text-right">{agent.reward.toFixed(3)}</span>
                          <span className="text-gray-500">Congestion</span>
                          <span
                            className={`font-mono text-right ${
                              agent.congestionScore > 0.7
                                ? 'text-red-400'
                                : agent.congestionScore > 0.4
                                ? 'text-amber-400'
                                : 'text-green-400'
                            }`}
                          >
                            {(agent.congestionScore * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  {(!rlInsights?.agents || Object.keys(rlInsights.agents).length === 0) && (
                    <div className="flex items-center justify-center h-32 text-gray-500 text-sm">
                      No agent data
                    </div>
                  )}
                </div>
              </ChartCard>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.div>
  );
}

/* ─── Reusable chart card wrapper ─── */
function ChartCard({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="glass-sm p-3">
      <h4 className="text-[11px] font-semibold text-gray-400 uppercase tracking-wider mb-2">
        {title}
      </h4>
      {children}
    </div>
  );
}
