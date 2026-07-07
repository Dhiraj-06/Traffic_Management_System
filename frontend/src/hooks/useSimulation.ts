import { useState, useEffect, useRef, useCallback } from 'react';
import type { SimulationState, SpawnRequest, DensityLevel, SimMode } from '../types/simulation';

const WS_URL = 'ws://localhost:8000/ws/simulation';
const API_BASE = 'http://localhost:8000/api';

async function post(endpoint: string, body?: Record<string, unknown>) {
  try {
    const res = await fetch(`${API_BASE}${endpoint}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
    });
    return res.ok;
  } catch {
    console.error(`API call failed: ${endpoint}`);
    return false;
  }
}

export function useSimulation() {
  const [state, setState] = useState<SimulationState | null>(null);
  const [isConnected, setIsConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(WS_URL);
    wsRef.current = ws;

    ws.onopen = () => {
      setIsConnected(true);
      console.log('[WS] Connected to simulation server');
    };

    ws.onmessage = (ev) => {
      try {
        const raw = JSON.parse(ev.data);
        if (raw.error) {
          console.error('[WS] Server error:', raw.error);
          return;
        }

        const topology = raw.topology || { nodes: [], controlled: [], positions: {} };
        const rlInsightsRaw = raw.rl_insights || {};
        
        // Helper: map intersection
        const mapIntersection = (nodeId: string, signalData: any): any => {
          const pos = topology.positions[nodeId] || [0, 0];
          const phase = signalData?.phase || 'NS_GREEN';
          const countdown = signalData?.countdown || 0;
          const isYellow = signalData?.is_yellow || false;
          const greenDirs = signalData?.green_directions || [];
          
          const nsColor = greenDirs.includes('N') || greenDirs.includes('S')
            ? (isYellow ? 'yellow' : 'green')
            : 'red';
          const ewColor = greenDirs.includes('E') || greenDirs.includes('W')
            ? (isYellow ? 'yellow' : 'green')
            : 'red';

          return {
            id: nodeId,
            x: pos[0],
            y: pos[1],
            controlled: topology.controlled.includes(nodeId),
            signal: { phase, countdown, nsColor, ewColor }
          };
        };

        // Helper: map GAT communication links
        const mapCommunications = (): any[] => {
          const comms: any[] = [];
          const gateValues = rlInsightsRaw.gate_values || [0, 0, 0, 0];
          const commEnabled = rlInsightsRaw.comm_enabled !== false;
          const adjacencies = [
            { from: 'B1', to: 'B2', fromIdx: 0, toIdx: 1 },
            { from: 'B2', to: 'B1', fromIdx: 1, toIdx: 0 },
            { from: 'C1', to: 'C2', fromIdx: 2, toIdx: 3 },
            { from: 'C2', to: 'C1', fromIdx: 3, toIdx: 2 },
            { from: 'B1', to: 'C1', fromIdx: 0, toIdx: 2 },
            { from: 'C1', to: 'B1', fromIdx: 2, toIdx: 0 },
            { from: 'B2', to: 'C2', fromIdx: 1, toIdx: 3 },
            { from: 'C2', to: 'B2', fromIdx: 3, toIdx: 1 },
          ];

          adjacencies.forEach(adj => {
            let weight = 0.5;
            if (rlInsightsRaw.comm_attention) {
              weight = rlInsightsRaw.comm_attention[adj.fromIdx]?.[adj.toIdx] ?? 0.5;
            } else if (rlInsightsRaw.attention_weights) {
              const layers = rlInsightsRaw.attention_weights;
              if (Array.isArray(layers) && layers.length > 0) {
                const lastLayer = layers[layers.length - 1];
                weight = lastLayer[adj.fromIdx]?.[adj.toIdx] ?? 0.5;
              }
            }
            const fromGate = gateValues[adj.fromIdx] ?? 0.5;
            const active = commEnabled && fromGate > 0.5;

            comms.push({
              from: adj.from,
              to: adj.to,
              weight,
              active,
            });
          });
          return comms;
        };

        // Helper: map roads
        const mapRoads = (roadsRaw: any[]): any[] => {
          return (roadsRaw || []).map(r => ({
            from: r.from,
            to: r.to,
            congestion: r.congestion || 0,
            vehicleCount: r.vehicle_count || 0,
            hasEmergency: r.has_emergency || false,
          }));
        };

        // Helper: map vehicles
        const mapVehicles = (vehsRaw: any[]): any[] => {
          return (vehsRaw || []).map(v => ({
            id: v.id,
            type: v.type,
            x: v.x,
            y: v.y,
            angle: v.angle,
            speed: v.speed,
            color: v.color,
            waiting: v.waiting || false,
            is_emergency: v.is_emergency || false,
            flashing: v.flashing || false,
          }));
        };

        // Helper: map metrics
        const mapMetrics = (latest: any): any => {
          return {
            avgWaitingTime: latest?.avg_waiting_time ?? 0,
            avgQueueLength: latest?.avg_queue_length ?? 0,
            throughput: latest?.throughput ?? 0,
            avgSpeed: latest?.avg_speed ?? 0,
            congestionPct: latest?.congestion_pct ?? 0,
            vehiclesCleared: latest?.vehicles_cleared ?? 0,
            reward: latest?.reward ?? 0,
            co2Estimate: latest?.co2_estimate ?? 0,
            totalVehicles: latest?.total_vehicles ?? 0,
            commUsagePct: latest?.comm_usage_pct ?? 0,
            fuelEstimate: latest?.fuel_estimate ?? 0,
          };
        };

        // Build RL scenario data
        const rlGrid = raw.rl || {};
        const rlMetricsRaw = raw.rl_metrics || {};
        const rlMetrics = mapMetrics(rlMetricsRaw.latest);
        const rlIntersections = topology.nodes.map((n: string) => mapIntersection(n, rlGrid.signals?.[n]));
        const rlVehicles = mapVehicles(rlGrid.vehicles);
        const rlRoads = mapRoads(rlGrid.roads);
        const rlComms = mapCommunications();

        // Build RL Insights for Agent Visualization
        const agents: Record<string, any> = {};
        const controlled = ['B1', 'B2', 'C1', 'C2'];
        const gateValues = rlInsightsRaw.gate_values || [0, 0, 0, 0];
        controlled.forEach((aid, idx) => {
          const action = rlInsightsRaw.actions?.[aid] ?? 0;
          const probs = rlInsightsRaw.policy_probs?.[aid] || [0.25, 0.25, 0.25, 0.25];
          const confidence = probs[action] ?? 0.25;
          const gateValue = gateValues[idx] ?? 0;

          let localCongestion = 0;
          let incomingCount = 0;
          rlRoads.forEach(r => {
            if (r.to === aid) {
              localCongestion += r.congestion;
              incomingCount++;
            }
          });
          const congestionScore = incomingCount > 0 ? localCongestion / incomingCount : 0;

          agents[aid] = {
            action,
            phase: rlGrid.signals?.[aid]?.phase || 'NS_GREEN',
            reward: (rlMetrics.reward) / 4,
            confidence,
            gateValue,
            congestionScore,
          };
        });

        let attentionMatrix = [
          [1, 0, 0, 0],
          [0, 1, 0, 0],
          [0, 0, 1, 0],
          [0, 0, 0, 1]
        ];
        if (rlInsightsRaw.comm_attention) {
          attentionMatrix = rlInsightsRaw.comm_attention;
        } else if (rlInsightsRaw.attention_weights) {
          const layers = rlInsightsRaw.attention_weights;
          if (Array.isArray(layers) && layers.length > 0) {
            attentionMatrix = layers[layers.length - 1];
          }
        }

        const rlInsights = { agents, attentionMatrix };

        const rlScenario = {
          intersections: rlIntersections,
          vehicles: rlVehicles,
          roads: rlRoads,
          communications: rlComms,
          metrics: rlMetrics,
          rlInsights,
        };

        // Build Baseline scenario data (if active)
        let baselineScenario = null;
        if (raw.comparison && raw.baseline) {
          const blGrid = raw.baseline;
          const blMetricsRaw = raw.baseline_metrics || {};
          const blMetrics = mapMetrics(blMetricsRaw.latest);
          const blIntersections = topology.nodes.map((n: string) => mapIntersection(n, blGrid.signals?.[n]));
          const blVehicles = mapVehicles(blGrid.vehicles);
          const blRoads = mapRoads(blGrid.roads);

          baselineScenario = {
            intersections: blIntersections,
            vehicles: blVehicles,
            roads: blRoads,
            metrics: blMetrics,
          };
        }

        // Build Metrics History for charts
        const rlHistory = rlMetricsRaw.history || [];
        const blHistory = raw.baseline_metrics?.history || [];
        const timestamps = rlHistory.map((h: any) => h.sim_time);

        const metricsHistory = {
          timestamps,
          rl: {
            waitingTime: rlHistory.map((h: any) => h.avg_waiting_time),
            throughput: rlHistory.map((h: any) => h.throughput),
            queueLength: rlHistory.map((h: any) => h.avg_queue_length),
            speed: rlHistory.map((h: any) => h.avg_speed),
          },
          baseline: {
            waitingTime: blHistory.map((h: any) => h.avg_waiting_time),
            throughput: blHistory.map((h: any) => h.throughput),
            queueLength: blHistory.map((h: any) => h.avg_queue_length),
            speed: blHistory.map((h: any) => h.avg_speed),
          },
        };

        const mappedState: SimulationState = {
          tick: raw.tick || 0,
          simTime: raw.sim_time || 0,
          paused: raw.paused || false,
          speed: raw.speed || 1.0,
          density: raw.density || 'medium',
          mode: raw.mode || 'rl_comm',
          comparisonEnabled: raw.comparison || false,
          rl: rlScenario,
          baseline: baselineScenario,
          metricsHistory,
        };

        setState(mappedState);
      } catch (e) {
        console.error('[WS] Failed to parse frame', e);
      }
    };

    ws.onclose = () => {
      setIsConnected(false);
      wsRef.current = null;
      console.log('[WS] Disconnected — reconnecting in 2s');
      reconnectTimerRef.current = setTimeout(connect, 2000);
    };

    ws.onerror = () => {
      ws.close();
    };
  }, []);

  useEffect(() => {
    connect();
    return () => {
      clearTimeout(reconnectTimerRef.current);
      wsRef.current?.close();
    };
  }, [connect]);

  /* ── API helpers ── */
  const spawnVehicle = useCallback(
    (req: SpawnRequest) => post('/spawn-vehicle', req as unknown as Record<string, unknown>),
    []
  );
  const setMode = useCallback((mode: SimMode) => post('/set-mode', { mode }), []);
  const setDensity = useCallback((density: DensityLevel) => post('/set-density', { density }), []);
  const setSpeed = useCallback((speed: number) => post('/set-speed', { speed }), []);
  const pause = useCallback(() => post('/pause'), []);
  const resume = useCallback(() => post('/resume'), []);
  const reset = useCallback(() => post('/reset'), []);
  const clearTraffic = useCallback(() => post('/clear-traffic'), []);
  const toggleCommunication = useCallback((enabled: boolean) => post('/toggle-communication', { enabled }), []);
  const toggleComparison = useCallback((enabled: boolean) => post('/toggle-comparison', { enabled }), []);
  const burstTraffic = useCallback((count: number) => post('/burst-traffic', { count }), []);

  return {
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
  };
}
