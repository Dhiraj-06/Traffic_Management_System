import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
  Car,
  Bus,
  Truck,
  Siren,
  Flame,
  Zap,
  Trash2,
  Plus,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import type { SpawnRequest } from '../types/simulation';

/* ─── Intersection IDs (4x4 grid: A0-D3) ─── */
const INTERSECTIONS = (() => {
  const ids: string[] = [];
  for (const col of ['A', 'B', 'C', 'D']) {
    for (const row of [0, 1, 2, 3]) {
      ids.push(`${col}${row}`);
    }
  }
  return ids;
})();

const VEHICLE_TYPES: {
  type: SpawnRequest['type'];
  label: string;
  icon: React.ReactNode;
  emergency?: boolean;
  color: string;
}[] = [
  { type: 'car', label: 'Car', icon: <Car size={14} />, color: 'text-cyan-400' },
  { type: 'bus', label: 'Bus', icon: <Bus size={14} />, color: 'text-amber-400' },
  { type: 'truck', label: 'Truck', icon: <Truck size={14} />, color: 'text-gray-400' },
  {
    type: 'ambulance',
    label: 'Ambulance',
    icon: <Siren size={14} />,
    emergency: true,
    color: 'text-red-400',
  },
  {
    type: 'fire_truck',
    label: 'Fire Truck',
    icon: <Flame size={14} />,
    emergency: true,
    color: 'text-orange-400',
  },
];

interface VehicleSpawnerProps {
  onSpawn: (req: SpawnRequest) => void;
  onBurst: (count: number) => void;
  onClear: () => void;
  totalVehicles: number;
}

export default function VehicleSpawner({
  onSpawn,
  onBurst,
  onClear,
  totalVehicles,
}: VehicleSpawnerProps) {
  const [expanded, setExpanded] = useState(true);
  const [source, setSource] = useState('A0');
  const [destination, setDestination] = useState('D3');
  const [vehicleType, setVehicleType] = useState<SpawnRequest['type']>('car');
  const [burstCount, setBurstCount] = useState(10);

  const handleSpawn = () => {
    onSpawn({ source, destination, type: vehicleType });
  };

  const selectedTypeInfo = VEHICLE_TYPES.find((v) => v.type === vehicleType);

  return (
    <div className="glass-sm overflow-hidden">
      {/* Header */}
      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full flex items-center justify-between px-4 py-3 hover:bg-white/3 transition-colors"
      >
        <div className="flex items-center gap-2">
          <Plus size={14} className="text-cyan-400" />
          <span className="text-sm font-semibold text-gray-200">Spawn Vehicles</span>
          <span className="px-1.5 py-0.5 rounded-full text-[10px] font-mono bg-cyan-500/10 text-cyan-400 border border-cyan-500/20 tabular-nums">
            {totalVehicles}
          </span>
        </div>
        {expanded ? (
          <ChevronUp size={14} className="text-gray-500" />
        ) : (
          <ChevronDown size={14} className="text-gray-500" />
        )}
      </button>

      <AnimatePresence>
        {expanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-4 space-y-3">
              {/* Source & Destination */}
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-[10px] text-gray-500 uppercase tracking-wider font-semibold mb-1 block">
                    Source
                  </label>
                  <select
                    value={source}
                    onChange={(e) => setSource(e.target.value)}
                    className="w-full bg-black/30 border border-gray-700/50 rounded-lg px-2.5 py-1.5 text-[12px] text-gray-300 font-mono focus:outline-none focus:border-cyan-500/30"
                  >
                    {INTERSECTIONS.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-[10px] text-gray-500 uppercase tracking-wider font-semibold mb-1 block">
                    Destination
                  </label>
                  <select
                    value={destination}
                    onChange={(e) => setDestination(e.target.value)}
                    className="w-full bg-black/30 border border-gray-700/50 rounded-lg px-2.5 py-1.5 text-[12px] text-gray-300 font-mono focus:outline-none focus:border-cyan-500/30"
                  >
                    {INTERSECTIONS.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {/* Vehicle Type Selector */}
              <div>
                <label className="text-[10px] text-gray-500 uppercase tracking-wider font-semibold mb-1.5 block">
                  Vehicle Type
                </label>
                <div className="grid grid-cols-5 gap-1">
                  {VEHICLE_TYPES.map((vt) => (
                    <button
                      key={vt.type}
                      onClick={() => setVehicleType(vt.type)}
                      className={`flex flex-col items-center gap-1 py-2 px-1 rounded-lg text-[10px] font-medium transition-all duration-200 ${
                        vehicleType === vt.type
                          ? vt.emergency
                            ? 'bg-red-500/15 text-red-400 border border-red-500/30 shadow-[0_0_8px_rgba(239,68,68,0.15)]'
                            : 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30 shadow-[0_0_8px_rgba(6,182,212,0.15)]'
                          : 'bg-black/20 text-gray-500 border border-transparent hover:bg-white/5 hover:text-gray-300'
                      }`}
                    >
                      <span className={vt.color}>{vt.icon}</span>
                      <span>{vt.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              {/* Emergency indicator */}
              {selectedTypeInfo?.emergency && (
                <div className="flex items-center gap-2 px-2 py-1.5 rounded-lg bg-red-500/10 border border-red-500/20">
                  <Siren size={12} className="text-red-400" />
                  <span className="text-[10px] text-red-400 font-medium">
                    Emergency — gets signal priority
                  </span>
                </div>
              )}

              {/* Spawn Button */}
              <button
                onClick={handleSpawn}
                className="w-full py-2 rounded-lg bg-gradient-to-r from-cyan-500/20 to-purple-500/20 border border-cyan-500/30 text-cyan-400 text-sm font-semibold hover:from-cyan-500/30 hover:to-purple-500/30 transition-all duration-200 hover:shadow-[0_0_12px_rgba(6,182,212,0.2)]"
              >
                Spawn {selectedTypeInfo?.label}
              </button>

              {/* Divider */}
              <div className="border-t border-gray-700/30" />

              {/* Burst Traffic */}
              <div>
                <label className="text-[10px] text-gray-500 uppercase tracking-wider font-semibold mb-1.5 block">
                  Burst Traffic
                </label>
                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    min={5}
                    max={50}
                    step={5}
                    value={burstCount}
                    onChange={(e) => setBurstCount(parseInt(e.target.value))}
                    className="flex-1"
                  />
                  <span className="text-[11px] font-mono text-amber-400 w-6 text-center tabular-nums">
                    {burstCount}
                  </span>
                  <button
                    onClick={() => onBurst(burstCount)}
                    className="px-3 py-1.5 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-400 text-[11px] font-semibold hover:bg-amber-500/25 transition-all duration-200 flex items-center gap-1"
                  >
                    <Zap size={11} />
                    Burst
                  </button>
                </div>
              </div>

              {/* Clear All */}
              <button
                onClick={onClear}
                className="w-full py-1.5 rounded-lg bg-red-500/10 border border-red-500/20 text-red-400 text-[11px] font-semibold hover:bg-red-500/20 transition-all duration-200 flex items-center justify-center gap-1.5"
              >
                <Trash2 size={11} />
                Clear All Vehicles
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
