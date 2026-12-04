import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { CheckCircle2, Target } from 'lucide-react';
import { computeFinancialOptimization } from '../lib/stats';

interface TabFinancialOptimizerProps {
  trainPredictions: Array<{ y: number; prob: number }>;
  testPredictions: Array<{ y: number; prob: number }>;
  cutoff: number;
  onApplyOptimalCutoff: (optimalCutoff: number) => void;
}

export const TabFinancialOptimizer: React.FC<TabFinancialOptimizerProps> = ({
  trainPredictions,
  testPredictions,
  cutoff,
  onApplyOptimalCutoff,
}) => {
  const [beneficio, setBeneficio] = useState<number>(500);
  const [costo, setCosto] = useState<number>(100);
  const [evalSplit, setEvalSplit] = useState<'test' | 'train'>('test');
  const [appliedToast, setAppliedToast] = useState<boolean>(false);

  const activePredictions = useMemo(() => {
    if (evalSplit === 'test' && testPredictions.length >= 2) return testPredictions;
    return trainPredictions;
  }, [evalSplit, testPredictions, trainPredictions]);

  const optimization = useMemo(
    () => computeFinancialOptimization(activePredictions, beneficio, costo),
    [activePredictions, beneficio, costo]
  );

  const winsVsCutoffData = useMemo(
    () =>
      optimization.points.map((p) => ({
        cutoff: Number(p.cutoff.toFixed(2)),
        wins: Number(p.wins.toFixed(2)),
        precisionPct: Number((p.precision * 100).toFixed(1)),
        recallPct: Number((p.recall * 100).toFixed(1)),
      })),
    [optimization.points]
  );

  const winsVsPrecisionData = useMemo(
    () =>
      optimization.points
        .filter((p) => p.tp + p.fp > 0)
        .map((p) => ({
          precisionPct: Number((p.precision * 100).toFixed(2)),
          wins: Number(p.wins.toFixed(2)),
          cutoff: Number(p.cutoff.toFixed(2)),
        })),
    [optimization.points]
  );

  const currentPoint = useMemo(() => {
    const rounded = Number(cutoff.toFixed(2));
    return (
      optimization.points.find((p) => Math.abs(p.cutoff - rounded) < 0.005) ??
      optimization.optimalPoint
    );
  }, [optimization.points, optimization.optimalPoint, cutoff]);

  const handleApply = () => {
    onApplyOptimalCutoff(optimization.optimalPoint.cutoff);
    setAppliedToast(true);
    window.setTimeout(() => setAppliedToast(false), 2500);
  };

  const totalObs = activePredictions.length;
  const totalExpectedPortfolioGain = optimization.optimalPoint.wins * totalObs;

  return (
    <div className="space-y-6">
      {/* Row 1: Parameters & Optimal Summary */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Optimizador de Ganancia Financiera Esperada (Wins)
            </h2>
            <p className="text-xs text-slate-500 mt-1 font-mono">
              Wins = P(Y=1) × Recall × (Beneficio − Costo / Precision)
            </p>
          </div>

          <div className="flex items-center gap-2">
            <div className="inline-flex p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => setEvalSplit('test')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  evalSplit === 'test'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Prueba (Test)
              </button>
              <button
                type="button"
                onClick={() => setEvalSplit('train')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                  evalSplit === 'train'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Entrenamiento (Train)
              </button>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-5 items-end">
          <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label
                htmlFor="beneficio-input"
                className="block text-xs font-semibold text-slate-700 mb-1.5"
              >
                Beneficio por Acierto Positivo
              </label>
              <input
                id="beneficio-input"
                type="number"
                min={0}
                step={10}
                value={beneficio}
                onChange={(e) => setBeneficio(Math.max(0, Number(e.target.value) || 0))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-emerald-600"
              />
            </div>

            <div>
              <label
                htmlFor="costo-input"
                className="block text-xs font-semibold text-slate-700 mb-1.5"
              >
                Costo por Intervención / Gestión
              </label>
              <input
                id="costo-input"
                type="number"
                min={0}
                step={10}
                value={costo}
                onChange={(e) => setCosto(Math.max(0, Number(e.target.value) || 0))}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-emerald-600"
              />
            </div>
          </div>

          <div className="lg:col-span-7 flex flex-wrap items-center justify-between gap-4 p-4 rounded-md bg-slate-50 border border-slate-200">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-5 flex-1">
              <div>
                <div className="text-[11px] text-slate-500">Corte Óptimo</div>
                <div className="text-xl font-mono font-bold tabular-nums text-emerald-700 mt-0.5">
                  {optimization.optimalPoint.cutoff.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Wins Máximo / Reg.</div>
                <div className="text-xl font-mono font-bold tabular-nums text-slate-900 mt-0.5">
                  {optimization.optimalPoint.wins.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Ganancia Total ({totalObs})</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {totalExpectedPortfolioGain.toLocaleString('es-ES', {
                    maximumFractionDigits: 0,
                  })}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-500">Wins Corte Actual ({cutoff.toFixed(2)})</div>
                <div className="text-xl font-mono font-semibold tabular-nums text-amber-700 mt-0.5">
                  {currentPoint.wins.toFixed(2)}
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={handleApply}
              className="px-4 py-2 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-700 text-white transition-colors whitespace-nowrap inline-flex items-center gap-1.5 shrink-0"
            >
              {appliedToast ? (
                <>
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  <span>Corte Aplicado ({optimization.optimalPoint.cutoff.toFixed(2)})</span>
                </>
              ) : (
                <>
                  <Target className="w-3.5 h-3.5" />
                  <span>Aplicar corte óptimo al evaluador</span>
                </>
              )}
            </button>
          </div>
        </div>
      </section>

      {/* Row 2: Two Interactive Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Chart 1: Wins vs Cutoff */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Ganancia (Wins) vs. Punto de Corte (Cutoff)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                El marcador indica el punto de corte óptimo ({optimization.optimalPoint.cutoff.toFixed(2)}) que maximiza la utilidad esperada.
              </p>
            </div>
          </div>

          <div className="pt-4">
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={winsVsCutoffData} margin={{ top: 14, right: 20, bottom: 18, left: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="cutoff"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{
                    value: 'Punto de Corte (Cutoff)',
                    position: 'insideBottom',
                    offset: -12,
                    fontSize: 11,
                    fill: '#64748b',
                  }}
                />
                <YAxis
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{
                    value: 'Ganancia Esperada (Wins)',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 10,
                    fontSize: 11,
                    fill: '#64748b',
                  }}
                />
                <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                <ReferenceLine
                  x={optimization.optimalPoint.cutoff}
                  stroke="#059669"
                  strokeDasharray="4 4"
                  label={{
                    value: `Óptimo ${optimization.optimalPoint.cutoff.toFixed(2)}`,
                    position: 'top',
                    fontSize: 11,
                    fill: '#059669',
                  }}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || payload.length === 0) return null;
                    const pt = payload[0].payload as {
                      cutoff: number;
                      wins: number;
                      precisionPct: number;
                      recallPct: number;
                    };
                    return (
                      <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                        <div className="font-sans font-semibold text-emerald-300 mb-1">
                          Corte: {pt.cutoff.toFixed(2)}
                        </div>
                        <div>Ganancia (Wins): {pt.wins.toFixed(2)}</div>
                        <div>Precisión: {pt.precisionPct.toFixed(1)}%</div>
                        <div>Recall: {pt.recallPct.toFixed(1)}%</div>
                      </div>
                    );
                  }}
                />
                <Line type="monotone" dataKey="wins" stroke="#0f172a" strokeWidth={2.2} dot={false} />
                <ReferenceDot
                  x={Number(optimization.optimalPoint.cutoff.toFixed(2))}
                  y={Number(optimization.optimalPoint.wins.toFixed(2))}
                  r={6}
                  fill="#059669"
                  stroke="#ffffff"
                  strokeWidth={2}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Chart 2: Wins vs Precision */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Ganancia (Wins) vs. Precisión (%)
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Relación entre la exactitud de las alertas positivas y el rendimiento económico neto.
              </p>
            </div>
          </div>

          <div className="pt-4">
            <ResponsiveContainer width="100%" height={300}>
              <ScatterChart margin={{ top: 14, right: 20, bottom: 18, left: 6 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="precisionPct"
                  domain={[0, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{
                    value: 'Precisión (PPV %)',
                    position: 'insideBottom',
                    offset: -12,
                    fontSize: 11,
                    fill: '#64748b',
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="wins"
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{
                    value: 'Ganancia Esperada (Wins)',
                    angle: -90,
                    position: 'insideLeft',
                    offset: 10,
                    fontSize: 11,
                    fill: '#64748b',
                  }}
                />
                <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || payload.length === 0) return null;
                    const pt = payload[0].payload as {
                      precisionPct: number;
                      wins: number;
                      cutoff: number;
                    };
                    return (
                      <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                        <div className="font-sans font-semibold text-emerald-300 mb-1">
                          Corte: {pt.cutoff.toFixed(2)}
                        </div>
                        <div>Precisión: {pt.precisionPct.toFixed(1)}%</div>
                        <div>Ganancia (Wins): {pt.wins.toFixed(2)}</div>
                      </div>
                    );
                  }}
                />
                <Scatter
                  name="Puntos de Corte"
                  data={winsVsPrecisionData}
                  fill="#0284c7"
                  fillOpacity={0.75}
                />
                <ReferenceDot
                  x={Number((optimization.optimalPoint.precision * 100).toFixed(2))}
                  y={Number(optimization.optimalPoint.wins.toFixed(2))}
                  r={6}
                  fill="#059669"
                  stroke="#ffffff"
                  strokeWidth={2}
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
};
