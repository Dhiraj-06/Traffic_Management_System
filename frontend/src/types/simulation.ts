/* ─── Signal ─── */
export interface Signal {
  phase: string;
  countdown: number;
  nsColor: 'green' | 'yellow' | 'red';
  ewColor: 'green' | 'yellow' | 'red';
}

/* ─── Intersection ─── */
export interface Intersection {
  id: string;
  x: number;
  y: number;
  controlled: boolean;
  signal: Signal;
}

/* ─── Vehicle ─── */
export interface Vehicle {
  id: string;
  type: 'car' | 'bus' | 'truck' | 'ambulance' | 'fire_truck';
  x: number;
  y: number;
  angle: number;
  speed: number;
  color: string;
  waiting: boolean;
  is_emergency: boolean;
  flashing?: boolean;
}

/* ─── Road ─── */
export interface Road {
  from: string;
  to: string;
  congestion: number;
  vehicleCount: number;
  hasEmergency: boolean;
}

/* ─── Communication Link ─── */
export interface Communication {
  from: string;
  to: string;
  weight: number;
  active: boolean;
}

/* ─── Metrics ─── */
export interface Metrics {
  avgWaitingTime: number;
  avgQueueLength: number;
  throughput: number;
  avgSpeed: number;
  congestionPct: number;
  vehiclesCleared: number;
  reward: number;
  co2Estimate: number;
  totalVehicles: number;
  commUsagePct: number;
  fuelEstimate: number;
}

/* ─── RL Agent Insight ─── */
export interface AgentInsight {
  action: number;
  phase: string;
  reward: number;
  confidence: number;
  gateValue: number;
  congestionScore: number;
}

/* ─── RL Insights ─── */
export interface RLInsights {
  agents: Record<string, AgentInsight>;
  attentionMatrix: number[][];
}

/* ─── Scenario Data (RL or Baseline) ─── */
export interface ScenarioData {
  intersections: Intersection[];
  vehicles: Vehicle[];
  roads: Road[];
  communications?: Communication[];
  metrics: Metrics;
  rlInsights?: RLInsights;
}

/* ─── Metrics History (for charts) ─── */
export interface MetricsTimeSeries {
  waitingTime: number[];
  throughput: number[];
  queueLength: number[];
  speed: number[];
}

export interface MetricsHistory {
  timestamps: number[];
  rl: MetricsTimeSeries;
  baseline: MetricsTimeSeries;
}

/* ─── Full Simulation State ─── */
export interface SimulationState {
  tick: number;
  simTime: number;
  paused: boolean;
  speed: number;
  density: string;
  mode: string;
  comparisonEnabled: boolean;
  rl: ScenarioData;
  baseline: ScenarioData | null;
  metricsHistory: MetricsHistory;
}

/* ─── API Request Types ─── */
export interface SpawnRequest {
  source: string;
  destination: string;
  type: 'car' | 'bus' | 'truck' | 'ambulance' | 'fire_truck';
}

export type DensityLevel = 'low' | 'medium' | 'high' | 'rush_hour';

export type SimMode = 'rl_comm' | 'rl_no_comm' | 'rl_no_gat' | 'fixed_time' | 'random';
