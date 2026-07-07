import { useMemo } from 'react';
import { motion } from 'framer-motion';
import {
  LineChart,
  Line,
  ResponsiveContainer,
} from 'recharts';
import {
  Timer,
  BarChart3,
  Zap,
  Gauge,
  AlertCircle,
  CheckCircle2,
  Trophy,
  Leaf,
} from 'lucide-react';
import type { Metrics, MetricsHistory } from '../types/simulation';

interface MetricsDashboardProps {
  metrics: Metrics | null;
  baselineMetrics?: Metrics | null;
  history: MetricsHistory | null;
  comparisonEnabled: boolean;
}

interface MetricCardDef {
  key: string;
  label: string;
  icon: React.ReactNode;
  unit: string;
  color: string;
  sparkColor: string;
  getValue: (m: Metrics) => number;
  lowerBetter: boolean;
  historyKey?: keyof MetricsHistory['rl'];
  format?: (v: number) => string;
}

const METRIC_CARDS: MetricCardDef[] = [
  {
    key: 'waitTime',
    label: 'Avg Wait Time',
    icon: <Timer size={14} />,
    unit: 's',
    color: 'text-cyan-400',
    sparkColor: '#06b6d4',
    getValue: (m) => m.avgWaitingTime,
    lowerBetter: true,
    historyKey: 'waitingTime',
  },
  {
    key: 'queue',
    label: 'Queue Length',
    icon: <BarChart3 size={14} />,
    unit: '',
    color: 'text-purple-400',
    sparkColor: '#a855f7',
    getValue: (m) => m.avgQueueLength,
    lowerBetter: true,
    historyKey: 'queueLength',
  },
  {
    key: 'throughput',
    label: 'Throughput',
    icon: <Zap size={14} />,
    unit: '/min',
    color: 'text-green-400',
    sparkColor: '#22c55e',
    getValue: (m) => m.throughput,
    lowerBetter: false,
    historyKey: 'throughput',
  },
  {
    key: 'speed',
    label: 'Avg Speed',
    icon: <Gauge size={14} />,
    unit: 'km/h',
    color: 'text-amber-400',
    sparkColor: '#f59e0b',
    getValue: (m) => m.avgSpeed,
    lowerBetter: false,
    historyKey: 'speed',
  },
  {
    key: 'congestion',
    label: 'Congestion',
    icon: <AlertCircle size={14} />,
    unit: '%',
    color: 'text-red-400',
    sparkColor: '#ef4444',
    getValue: (m) => m.congestionPct,
    lowerBetter: true,
  },
  {
    key: 'cleared',
    label: 'Vehicles Cleared',
    icon: <CheckCircle2 size={14} />,
    unit: '',
    color: 'text-emerald-400',
    sparkColor: '#10b981',
    getValue: (m) => m.vehiclesCleared,
    lowerBetter: false,
    format: (v) => Math.round(v).toString(),
  },
  {
    key: 'reward',
    label: 'RL Reward',
    icon: <Trophy size={14} />,
    unit: '',
    color: 'text-yellow-400',
    sparkColor: '#eab308',
    getValue: (m) => m.reward,
    lowerBetter: false,
    format: (v) => v.toFixed(2),
  },
  {
    key: 'co2',
    label: 'CO₂ Emissions',
    icon: <Leaf size={14} />,
    unit: 'g',
    color: 'text-lime-400',
    sparkColor: '#84cc16',
    getValue: (m) => m.co2Estimate,
    lowerBetter: true,
    format: (v) => v >= 1000 ? `${(v / 1000).toFixed(1)}k` : Math.round(v).toString(),
  },
];

export default function MetricsDashboard({
  metrics,
  baselineMetrics,
  history,
  comparisonEnabled,
}: MetricsDashboardProps) {
  return (
    <div className="grid grid-cols-4 lg:grid-cols-8 gap-2">
      {METRIC_CARDS.map((card, idx) => (
        <MetricCard
          key={card.key}
          def={card}
          metrics={metrics}
          baselineMetrics={baselineMetrics}
          history={history}
          comparisonEnabled={comparisonEnabled}
          delay={idx * 0.05}
        />
      ))}
    </div>
  );
}

function MetricCard({
  def,
  metrics,
  baselineMetrics,
  history,
  comparisonEnabled,
  delay,
}: {
  def: MetricCardDef;
  metrics: Metrics | null;
  baselineMetrics?: Metrics | null;
  history: MetricsHistory | null;
  comparisonEnabled: boolean;
  delay: number;
}) {
  const value = metrics ? def.getValue(metrics) : 0;
  const baseValue = baselineMetrics ? def.getValue(baselineMetrics) : null;
  const displayValue = def.format ? def.format(value) : value.toFixed(1);

  /* Sparkline data (last 20 points) */
  const sparkData = useMemo(() => {
    if (!history || !def.historyKey) return [];
    const arr = history.rl[def.historyKey];
    const last20 = arr.slice(-20);
    return last20.map((v, i) => ({ v, i }));
  }, [history, def.historyKey]);

  /* Trend: compare last vs second-to-last in history */
  const trend = useMemo(() => {
    if (!history || !def.historyKey) return null;
    const arr = history.rl[def.historyKey];
    if (arr.length < 2) return null;
    const curr = arr[arr.length - 1];
    const prev = arr[arr.length - 2];
    if (prev === 0) return null;
    const diff = ((curr - prev) / Math.abs(prev)) * 100;
    const improved = def.lowerBetter ? diff < 0 : diff > 0;
    return { diff, improved };
  }, [history, def.historyKey, def.lowerBetter]);

  /* Comparison delta */
  const delta = useMemo(() => {
    if (!comparisonEnabled || !baseValue || baseValue === 0) return null;
    const pct = ((value - baseValue) / Math.abs(baseValue)) * 100;
    const improved = def.lowerBetter ? pct < 0 : pct > 0;
    return { pct, improved };
  }, [comparisonEnabled, value, baseValue, def.lowerBetter]);

  return (
    <motion.div
      className="glass-sm p-2.5 flex flex-col gap-1 glass-hover cursor-default"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay }}
    >
      {/* Header row */}
      <div className="flex items-center justify-between">
        <span className={`${def.color} opacity-70`}>{def.icon}</span>
        {trend && (
          <span
            className={`text-[9px] font-semibold ${
              trend.improved ? 'text-green-400' : 'text-red-400'
            }`}
          >
            {trend.improved ? '↓' : '↑'}
          </span>
        )}
      </div>

      {/* Value */}
      <div className="flex items-baseline gap-0.5">
        <span className="text-lg font-bold text-gray-100 tabular-nums leading-none">
          {metrics ? displayValue : '—'}
        </span>
        <span className="text-[9px] text-gray-500">{def.unit}</span>
      </div>

      {/* Label */}
      <span className="text-[9px] text-gray-500 font-medium leading-tight">{def.label}</span>

      {/* Sparkline */}
      {sparkData.length > 2 && (
        <div className="h-5 -mx-1">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sparkData}>
              <Line
                type="monotone"
                dataKey="v"
                stroke={def.sparkColor}
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      {/* Comparison delta */}
      {delta && (
        <span
          className={`text-[9px] font-semibold font-mono ${
            delta.improved ? 'text-green-400' : 'text-red-400'
          }`}
        >
          {delta.improved ? '↓' : '↑'} {Math.abs(delta.pct).toFixed(1)}% vs base
        </span>
      )}
    </motion.div>
  );
}
