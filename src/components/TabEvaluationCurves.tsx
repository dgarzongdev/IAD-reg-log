import React, { useMemo } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ConfusionMatrixMetrics, EvaluationCurves } from '../types/logit';
import { computeConfusionMatrix, computeEvaluationCurves } from '../lib/stats';

interface ModelComparisonSnapshot {
  originalTest: ConfusionMatrixMetrics;
  originalAuc: number;
  balancedTest: ConfusionMatrixMetrics;
  balancedAuc: number;
}

interface TabEvaluationCurvesProps {
  cutoff: number;
  onCutoffChange: (cutoff: number) => void;
  trainPredictions: Array<{ y: number; prob: number }>;
  testPredictions: Array<{ y: number; prob: number }>;
  validationPredictions: Array<{ y: number; prob: number }>;
  undersamplingActive: boolean;
  comparison: ModelComparisonSnapshot;
}

const ConfusionMatrixCard: React.FC<{
  title: string;
  subtitle: string;
  metrics: ConfusionMatrixMetrics;
}> = ({ title, subtitle, metrics }) => {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>
        </div>
        <span className="text-xs font-mono tabular-nums text-slate-500">
          n = {metrics.total}
        </span>
      </div>

      <div className="grid grid-cols-3 gap-2 text-xs mt-4 items-center">
        <div />
        <div className="text-center font-medium text-slate-500">Real: 0</div>
        <div className="text-center font-medium text-slate-500">Real: 1</div>

        <div className="font-medium text-slate-600 pr-2 text-right">Pred: 0</div>
        <div className="p-3 rounded-md bg-slate-50 border border-slate-200 text-center">
          <div className="text-[10px] text-slate-500">Verdadero Neg. (VN)</div>
          <div className="text-base font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {metrics.tn}
          </div>
        </div>
        <div className="p-3 rounded-md bg-amber-50/70 border border-amber-200 text-center">
          <div className="text-[10px] text-amber-800">Falso Neg. (FN)</div>
          <div className="text-base font-mono font-semibold tabular-nums text-amber-800 mt-0.5">
            {metrics.fn}
          </div>
        </div>

        <div className="font-medium text-slate-600 pr-2 text-right">Pred: 1</div>
        <div className="p-3 rounded-md bg-rose-50/70 border border-rose-200 text-center">
          <div className="text-[10px] text-rose-800">Falso Pos. (FP)</div>
          <div className="text-base font-mono font-semibold tabular-nums text-rose-700 mt-0.5">
            {metrics.fp}
          </div>
        </div>
        <div className="p-3 rounded-md bg-emerald-50/80 border border-emerald-200 text-center">
          <div className="text-[10px] text-emerald-800">Verdadero Pos. (VP)</div>
          <div className="text-base font-mono font-semibold tabular-nums text-emerald-700 mt-0.5">
            {metrics.tp}
          </div>
        </div>
      </div>

      <div className="grid grid-cols-5 gap-2 pt-4 mt-4 border-t border-slate-200 text-center">
        <div>
          <div className="text-[10px] text-slate-500">Exactitud</div>
          <div className="text-xs font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {(metrics.accuracy * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[10px] text-slate-500">Sensibilidad</div>
          <div className="text-xs font-mono font-semibold tabular-nums text-emerald-700 mt-0.5">
            {(metrics.recall * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[10px] text-slate-500">Especificidad</div>
          <div className="text-xs font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {(metrics.specificity * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[10px] text-slate-500">Precisión</div>
          <div className="text-xs font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {(metrics.precision * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[10px] text-slate-500">F1-Score</div>
          <div className="text-xs font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
            {(metrics.f1 * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>
  );
};

export const TabEvaluationCurves: React.FC<TabEvaluationCurvesProps> = ({
  cutoff,
  onCutoffChange,
  trainPredictions,
  testPredictions,
  validationPredictions,
  undersamplingActive,
  comparison,
}) => {
  const trainMetrics = useMemo(
    () => computeConfusionMatrix(trainPredictions, cutoff),
    [trainPredictions, cutoff]
  );
  const testMetrics = useMemo(
    () => computeConfusionMatrix(testPredictions, cutoff),
    [testPredictions, cutoff]
  );
  const valMetrics = useMemo(
    () => computeConfusionMatrix(validationPredictions, cutoff),
    [validationPredictions, cutoff]
  );

  const testCurves: EvaluationCurves = useMemo(
    () => computeEvaluationCurves(testPredictions.length >= 2 ? testPredictions : trainPredictions),
    [testPredictions, trainPredictions]
  );

  const activeCutoffPoint = useMemo(() => {
    const targetPreds = testPredictions.length >= 2 ? testPredictions : trainPredictions;
    const m = computeConfusionMatrix(targetPreds, cutoff);
    return {
      fpr: m.fpr,
      tpr: m.recall,
      rpp: m.rpp,
      precision: m.tp + m.fp === 0 ? 1 : m.precision,
      recall: m.recall,
    };
  }, [testPredictions, trainPredictions, cutoff]);

  // Sorted arrays for clean Recharts line paths
  const rocSeries = useMemo(
    () =>
      [...testCurves.rocPoints]
        .sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr)
        .map((p) => ({
          fpr: Number(p.fpr.toFixed(4)),
          tpr: Number(p.tpr.toFixed(4)),
          cutoff: p.cutoff,
        })),
    [testCurves.rocPoints]
  );

  const gainSeries = useMemo(
    () =>
      [...testCurves.rocPoints]
        .sort((a, b) => a.rpp - b.rpp || a.tpr - b.tpr)
        .map((p) => ({
          rpp: Number(p.rpp.toFixed(4)),
          tpr: Number(p.tpr.toFixed(4)),
          cutoff: p.cutoff,
        })),
    [testCurves.rocPoints]
  );

  const prSeries = useMemo(
    () =>
      [...testCurves.rocPoints]
        .sort((a, b) => a.recall - b.recall || b.precision - a.precision)
        .map((p) => ({
          recall: Number(p.recall.toFixed(4)),
          precision: Number(p.precision.toFixed(4)),
          cutoff: p.cutoff,
        })),
    [testCurves.rocPoints]
  );

  const curveSourceLabel = testPredictions.length >= 2 ? 'Prueba (Test)' : 'Entrenamiento (Train)';

  return (
    <div className="space-y-6">
      {/* Row 1: Interactive Cutoff Slider */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Umbral de Decisión Interactivo (Cutoff)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Desliza el punto de corte entre 0.01 y 0.99 para recalcular matrices de confusión y métricas diagnósticas al instante.
            </p>
          </div>
          <div className="flex items-center gap-4">
            <div className="text-right">
              <div className="text-[11px] text-slate-500">Corte Activo</div>
              <div className="text-2xl font-mono font-bold tabular-nums text-emerald-700">
                {cutoff.toFixed(2)}
              </div>
            </div>
            <button
              type="button"
              onClick={() => onCutoffChange(0.5)}
              className="px-3 py-1.5 text-xs font-medium rounded-md border border-slate-300 text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap"
            >
              Fijar 0.50
            </button>
          </div>
        </div>

        <div className="mt-4">
          <input
            type="range"
            min={0.01}
            max={0.99}
            step={0.01}
            value={cutoff}
            onChange={(e) => onCutoffChange(Number(e.target.value))}
            aria-label="Umbral de decisión"
            className="w-full h-2 bg-slate-200 rounded-lg cursor-pointer"
          />
          <div className="flex justify-between text-[11px] font-mono tabular-nums text-slate-400 mt-1">
            <span>0.01 (Alta Sensibilidad)</span>
            <span>0.50 (Estándar)</span>
            <span>0.99 (Alta Precisión)</span>
          </div>
        </div>
      </section>

      {/* Row 2: Confusion Matrices */}
      <div className={`grid grid-cols-1 gap-6 ${undersamplingActive ? 'xl:grid-cols-3' : 'lg:grid-cols-2'}`}>
        <ConfusionMatrixCard
          title="Matriz de Confusión — Entrenamiento (Train)"
          subtitle={undersamplingActive ? 'Muestra balanceada 50/50' : 'Ajuste in-sample'}
          metrics={trainMetrics}
        />
        {undersamplingActive && validationPredictions.length > 0 && (
          <ConfusionMatrixCard
            title="Matriz de Confusión — Validación"
            subtitle="Remanente post-submuestreo"
            metrics={valMetrics}
          />
        )}
        <ConfusionMatrixCard
          title="Matriz de Confusión — Prueba (Test)"
          subtitle="Evaluación fuera de muestra (out-of-sample)"
          metrics={testMetrics}
        />
      </div>

      {/* Row 3: 3 Diagnostic Curves */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* 1. ROC Curve */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Curva ROC</h3>
              <p className="text-[11px] text-slate-500">TPR vs. FPR ({curveSourceLabel})</p>
            </div>
            <div className="text-right">
              <span className="text-[11px] text-slate-500">AUC: </span>
              <span className="text-sm font-mono font-bold tabular-nums text-emerald-700">
                {testCurves.auc.toFixed(4)}
              </span>
            </div>
          </div>

          <div className="pt-4">
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={rocSeries} margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="fpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'FPR (1 - Especificidad)', position: 'insideBottom', offset: -10, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  dataKey="tpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: 1, y: 1 },
                  ]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || payload.length === 0) return null;
                    const pt = payload[0].payload as { fpr: number; tpr: number; cutoff: number };
                    return (
                      <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                        <div className="text-emerald-300 font-semibold mb-1">
                          Corte: {pt.cutoff.toFixed(2)}
                        </div>
                        <div>TPR (Sensibilidad): {(pt.tpr * 100).toFixed(1)}%</div>
                        <div>FPR: {(pt.fpr * 100).toFixed(1)}%</div>
                      </div>
                    );
                  }}
                />
                <Line type="monotone" dataKey="tpr" stroke="#059669" strokeWidth={2.2} dot={false} />
                <ReferenceDot
                  x={activeCutoffPoint.fpr}
                  y={activeCutoffPoint.tpr}
                  r={5}
                  fill="#d97706"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* 2. Gain / Lift Curve */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Curva de Ganancia / Lift</h3>
              <p className="text-[11px] text-slate-500">TPR vs. Tasa Pred. Positivas RPP ({curveSourceLabel})</p>
            </div>
          </div>

          <div className="pt-4">
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={gainSeries} margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="rpp"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'RPP (Tasa Pred. Positivas)', position: 'insideBottom', offset: -10, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  dataKey="tpr"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <ReferenceLine
                  segment={[
                    { x: 0, y: 0 },
                    { x: 1, y: 1 },
                  ]}
                  stroke="#94a3b8"
                  strokeDasharray="4 4"
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || payload.length === 0) return null;
                    const pt = payload[0].payload as { rpp: number; tpr: number; cutoff: number };
                    const lift = pt.rpp > 0 ? pt.tpr / pt.rpp : 0;
                    return (
                      <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                        <div className="text-emerald-300 font-semibold mb-1">
                          Corte: {pt.cutoff.toFixed(2)}
                        </div>
                        <div>TPR Capturado: {(pt.tpr * 100).toFixed(1)}%</div>
                        <div>RPP Población: {(pt.rpp * 100).toFixed(1)}%</div>
                        <div>Lift: {lift.toFixed(2)}x</div>
                      </div>
                    );
                  }}
                />
                <Line type="monotone" dataKey="tpr" stroke="#0f172a" strokeWidth={2.2} dot={false} />
                <ReferenceDot
                  x={activeCutoffPoint.rpp}
                  y={activeCutoffPoint.tpr}
                  r={5}
                  fill="#d97706"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* 3. Precision-Recall Curve */}
        <section className="bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex items-baseline justify-between gap-2 pb-3 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Precisión vs. Exhaustividad</h3>
              <p className="text-[11px] text-slate-500">Precision-Recall ({curveSourceLabel})</p>
            </div>
            <div className="text-right">
              <span className="text-[11px] text-slate-500">PR-AUC: </span>
              <span className="text-sm font-mono font-bold tabular-nums text-slate-900">
                {testCurves.prAuc.toFixed(4)}
              </span>
            </div>
          </div>

          <div className="pt-4">
            <ResponsiveContainer width="100%" height={250}>
              <LineChart data={prSeries} margin={{ top: 8, right: 12, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  type="number"
                  dataKey="recall"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                  label={{ value: 'Exhaustividad (Recall / TPR)', position: 'insideBottom', offset: -10, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  dataKey="precision"
                  domain={[0, 1]}
                  tick={{ fontSize: 11, fill: '#475569' }}
                />
                <Tooltip
                  content={({ active, payload }) => {
                    if (!active || !payload || payload.length === 0) return null;
                    const pt = payload[0].payload as { recall: number; precision: number; cutoff: number };
                    return (
                      <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                        <div className="text-emerald-300 font-semibold mb-1">
                          Corte: {pt.cutoff.toFixed(2)}
                        </div>
                        <div>Precisión: {(pt.precision * 100).toFixed(1)}%</div>
                        <div>Exhaustividad: {(pt.recall * 100).toFixed(1)}%</div>
                      </div>
                    );
                  }}
                />
                <Line type="monotone" dataKey="precision" stroke="#0284c7" strokeWidth={2.2} dot={false} />
                <ReferenceDot
                  x={activeCutoffPoint.recall}
                  y={activeCutoffPoint.precision}
                  r={5}
                  fill="#d97706"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Row 4: Original vs Balanced Model Comparator */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-200">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Comparador: Modelo Original vs. Modelo Balanceado (Submuestreo 50/50)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Contraste en conjunto de prueba (Test) con el punto de corte activo ({cutoff.toFixed(2)}).
            </p>
          </div>
          <span className="text-xs text-slate-600">
            Modelo activo en uso:{' '}
            <strong className="text-slate-900">
              {undersamplingActive ? 'Balanceado (50/50)' : 'Original (Sin balancear)'}
            </strong>
          </span>
        </div>

        <div className="overflow-x-auto mt-3 border border-slate-200 rounded-md">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2.5 px-3 text-left font-medium">Métrica (Conjunto Test)</th>
                <th className="py-2.5 px-3 text-right font-medium">Modelo Original</th>
                <th className="py-2.5 px-3 text-right font-medium">Modelo Balanceado (50/50)</th>
                <th className="py-2.5 px-3 text-right font-medium">Diferencia (Bal. − Orig.)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {[
                {
                  label: 'AUC (Curva ROC)',
                  orig: comparison.originalAuc,
                  bal: comparison.balancedAuc,
                  isPct: false,
                },
                {
                  label: 'Sensibilidad (Recall / TPR)',
                  orig: comparison.originalTest.recall,
                  bal: comparison.balancedTest.recall,
                  isPct: true,
                },
                {
                  label: 'Especificidad (TNR)',
                  orig: comparison.originalTest.specificity,
                  bal: comparison.balancedTest.specificity,
                  isPct: true,
                },
                {
                  label: 'Precisión (PPV)',
                  orig: comparison.originalTest.precision,
                  bal: comparison.balancedTest.precision,
                  isPct: true,
                },
                {
                  label: 'F1-Score',
                  orig: comparison.originalTest.f1,
                  bal: comparison.balancedTest.f1,
                  isPct: true,
                },
                {
                  label: 'Exactitud (Accuracy)',
                  orig: comparison.originalTest.accuracy,
                  bal: comparison.balancedTest.accuracy,
                  isPct: true,
                },
              ].map((row) => {
                const diff = row.bal - row.orig;
                const fmt = (v: number) => (row.isPct ? `${(v * 100).toFixed(2)}%` : v.toFixed(4));
                const fmtDiff = (d: number) =>
                  row.isPct
                    ? `${d >= 0 ? '+' : ''}${(d * 100).toFixed(2)} pp`
                    : `${d >= 0 ? '+' : ''}${d.toFixed(4)}`;

                return (
                  <tr key={row.label} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-3 font-medium text-slate-900">{row.label}</td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {fmt(row.orig)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900 font-semibold">
                      {fmt(row.bal)}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-mono tabular-nums font-medium ${
                        diff > 0.001 ? 'text-emerald-700' : diff < -0.001 ? 'text-rose-700' : 'text-slate-500'
                      }`}
                    >
                      {fmtDiff(diff)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
