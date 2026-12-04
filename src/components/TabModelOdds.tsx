import React, { useEffect, useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Calculator, RotateCcw, Sparkles, TrendingUp } from 'lucide-react';
import {
  EncodedFeature,
  LogitModelResult,
  StepwiseLogEntry,
} from '../types/logit';
import { predictProbability } from '../lib/stats';

interface TabModelOddsProps {
  model: LogitModelResult;
  allActiveFeatures: string[];
  encodedFeatures: EncodedFeature[];
  stepwiseSteps: StepwiseLogEntry[] | null;
  isStepwiseApplied: boolean;
  onRunStepwise: () => void;
  onResetStepwise: () => void;
  cutoff: number;
}

function formatPValue(p: number): { text: string; sig: string } {
  if (!Number.isFinite(p)) return { text: '1.0000', sig: '' };
  const sig = p < 0.001 ? '***' : p < 0.01 ? '**' : p < 0.05 ? '*' : p < 0.1 ? '.' : '';
  if (p < 0.0001) return { text: '< 0.0001', sig };
  return { text: p.toFixed(4), sig };
}

export const TabModelOdds: React.FC<TabModelOddsProps> = ({
  model,
  allActiveFeatures,
  encodedFeatures,
  stepwiseSteps,
  isStepwiseApplied,
  onRunStepwise,
  onResetStepwise,
  cutoff,
}) => {
  const modelPredictors = useMemo(
    () => model.coefficients.filter((c) => !c.isIntercept).map((c) => c.name),
    [model.coefficients]
  );

  // Sensitivity Simulator state
  const [simVar, setSimVar] = useState<string>('');
  const [stepMultiplier, setStepMultiplier] = useState<number>(1);

  const effectiveSimVar = useMemo(() => {
    if (modelPredictors.includes(simVar)) return simVar;
    return modelPredictors[0] ?? '';
  }, [modelPredictors, simVar]);

  const simChartData = useMemo(() => {
    const coef = model.coefficients.find((c) => c.name === effectiveSimVar);
    if (!coef) return [];
    const points = [];
    for (let step = -10; step <= 17; step++) {
      const exponent = Math.max(-30, Math.min(30, coef.beta * step * stepMultiplier));
      const odd = model.oddBase * Math.exp(exponent);
      const prob = odd / (1 + odd);
      points.push({
        step,
        odd,
        probPct: Number((prob * 100).toFixed(2)),
        prob,
      });
    }
    return points;
  }, [model.coefficients, model.oddBase, effectiveSimVar, stepMultiplier]);

  // Individual Prediction Calculator state
  const [calcInputs, setCalcInputs] = useState<Record<string, number>>({});

  // Sync default values when feature list changes (using edad=41, saldo=1000 when present)
  useEffect(() => {
    setCalcInputs((prev) => {
      const next: Record<string, number> = {};
      for (const fname of modelPredictors) {
        if (prev[fname] !== undefined && Number.isFinite(prev[fname])) {
          next[fname] = prev[fname];
        } else if (fname.toLowerCase() === 'edad') {
          next[fname] = 41;
        } else if (fname.toLowerCase() === 'saldo') {
          next[fname] = 1000;
        } else {
          const meta = encodedFeatures.find((f) => f.name === fname);
          if (meta?.isDummy) {
            next[fname] = 0;
          } else if (meta) {
            next[fname] = Number(meta.mean.toFixed(2));
          } else {
            next[fname] = 0;
          }
        }
      }
      return next;
    });
  }, [modelPredictors, encodedFeatures]);

  const prediction = useMemo(
    () => predictProbability(model, calcInputs),
    [model, calcInputs]
  );

  const featureMap = useMemo(
    () => new Map(encodedFeatures.map((f) => [f.name, f])),
    [encodedFeatures]
  );

  return (
    <div className="space-y-6">
      {/* Row 1: Model Fit KPIs + Stepwise Controls */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Ajuste GLM Binomial (Enlace Logit) y Selección Stepwise
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Estimación por IRLS / Newton-Raphson sobre el conjunto de entrenamiento ({model.nObs} observaciones).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onRunStepwise}
              disabled={allActiveFeatures.length < 2}
              className="px-3.5 py-2 text-xs font-medium rounded-md bg-slate-900 hover:bg-slate-800 disabled:opacity-40 text-white transition-colors whitespace-nowrap inline-flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
              <span>Ejecutar Stepwise (direction = &quot;both&quot;)</span>
            </button>
            {isStepwiseApplied && (
              <button
                type="button"
                onClick={onResetStepwise}
                className="px-3 py-2 text-xs font-medium rounded-md border border-slate-300 text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap inline-flex items-center gap-1.5"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Restaurar Modelo Completo</span>
              </button>
            )}
          </div>
        </div>

        {/* KPI Strip */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 pt-4">
          <div>
            <div className="text-[11px] text-slate-500">AIC</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
              {model.aic.toFixed(2)}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-slate-500">Desvianza Residual</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
              {model.residualDeviance.toFixed(2)}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-slate-500">Desvianza Nula</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-slate-700 mt-0.5">
              {model.nullDeviance.toFixed(2)}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-slate-500">Pseudo-R² (McFadden)</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-emerald-700 mt-0.5">
              {(model.pseudoR2 * 100).toFixed(2)}%
            </div>
          </div>
          <div>
            <div className="text-[11px] text-slate-500">Odd Base (Train)</div>
            <div className="text-lg font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
              {model.oddBase.toFixed(4)}
            </div>
          </div>
          <div>
            <div className="text-[11px] text-slate-500">Convergencia IRLS</div>
            <div className="text-sm font-mono font-semibold tabular-nums text-slate-900 mt-1">
              {model.converged ? `Sí (${model.iterations} iter)` : `Parcial (${model.iterations} iter)`}
            </div>
          </div>
        </div>

        {model.warning && (
          <div className="mt-4 p-3 rounded-md bg-amber-50 border border-amber-200 text-xs text-amber-900">
            {model.warning}
          </div>
        )}

        {/* Stepwise Log */}
        {stepwiseSteps && stepwiseSteps.length > 0 && (
          <div className="mt-5 pt-4 border-t border-slate-200">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-xs font-semibold text-slate-800">
                Bitácora de Selección Bidireccional Stepwise (Criterio AIC)
              </h3>
              <span className="text-[11px] font-mono text-emerald-700">
                {modelPredictors.length} variables seleccionadas
              </span>
            </div>
            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-1.5 px-3 text-left font-medium">Paso</th>
                    <th className="py-1.5 px-3 text-left font-medium">Acción</th>
                    <th className="py-1.5 px-3 text-left font-medium">Variable / Detalle</th>
                    <th className="py-1.5 px-3 text-right font-medium">Variables Activas</th>
                    <th className="py-1.5 px-3 text-right font-medium">AIC</th>
                    <th className="py-1.5 px-3 text-right font-medium">Δ AIC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {stepwiseSteps.map((st) => (
                    <tr key={st.step} className="hover:bg-slate-50">
                      <td className="py-1.5 px-3 font-mono tabular-nums text-slate-500">{st.step}</td>
                      <td className="py-1.5 px-3 font-medium">
                        <span
                          className={
                            st.action === 'Eliminar'
                              ? 'text-rose-700'
                              : st.action === 'Agregar'
                              ? 'text-emerald-700'
                              : 'text-slate-700'
                          }
                        >
                          {st.action}
                        </span>
                      </td>
                      <td className="py-1.5 px-3 font-mono text-slate-800">{st.variable}</td>
                      <td className="py-1.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {st.activeCount}
                      </td>
                      <td className="py-1.5 px-3 text-right font-mono tabular-nums text-slate-900 font-medium">
                        {st.aic.toFixed(3)}
                      </td>
                      <td className="py-1.5 px-3 text-right font-mono tabular-nums text-emerald-700">
                        {st.deltaAic === 0 ? '—' : st.deltaAic.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {/* Row 2: Coefficients & Odds Ratios Table */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3 border-b border-slate-200">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Tabla de Coeficientes, Odds Ratios e Interpretación a 1 Paso
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Significancia: *** p &lt; 0.001 · ** p &lt; 0.01 · * p &lt; 0.05 · . p &lt; 0.10
            </p>
          </div>
        </div>

        <div className="overflow-x-auto mt-3 border border-slate-200 rounded-md">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2.5 px-3 text-left font-medium">Variable</th>
                <th className="py-2.5 px-3 text-right font-medium">β (Coef.)</th>
                <th className="py-2.5 px-3 text-right font-medium">Error Est.</th>
                <th className="py-2.5 px-3 text-right font-medium">Estadístico z</th>
                <th className="py-2.5 px-3 text-right font-medium">p-valor</th>
                <th className="py-2.5 px-3 text-right font-medium">Odds Ratio exp(β)</th>
                <th className="py-2.5 px-3 text-right font-medium">Odd Final</th>
                <th className="py-2.5 px-3 text-right font-medium">Prob. 1 Paso</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {model.coefficients.map((row) => {
                const pFmt = formatPValue(row.pValue);
                return (
                  <tr
                    key={row.name}
                    className={row.isIntercept ? 'bg-slate-50/70' : 'hover:bg-slate-50/70'}
                  >
                    <td className="py-2.5 px-3 font-mono font-medium text-slate-900">
                      {row.name}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-mono tabular-nums font-medium ${
                        row.beta > 0 ? 'text-emerald-700' : row.beta < 0 ? 'text-rose-700' : 'text-slate-700'
                      }`}
                    >
                      {row.beta.toFixed(5)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                      {row.se.toFixed(5)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                      {row.zStat.toFixed(3)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {pFmt.text}{' '}
                      {pFmt.sig && (
                        <span className="font-bold text-emerald-700">{pFmt.sig}</span>
                      )}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                      {row.oddsRatio > 1000 ? row.oddsRatio.toExponential(2) : row.oddsRatio.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-800">
                      {row.oddFinal > 1000 ? row.oddFinal.toExponential(2) : row.oddFinal.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono tabular-nums font-semibold text-slate-900">
                      {(row.probOneStep * 100).toFixed(2)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Row 3: Step Sensitivity Simulator (-10 to +17) & Individual Prediction Calculator */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Step Sensitivity Simulator */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                <TrendingUp className="w-4 h-4 text-emerald-600" />
                <span>Simulador de Sensibilidad por Pasos (-10 a +17)</span>
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Evolución de la probabilidad estimada a partir del Odd Base ({model.oddBase.toFixed(3)}) en el paso 0.
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <select
                value={effectiveSimVar}
                onChange={(e) => setSimVar(e.target.value)}
                aria-label="Variable a simular"
                className="px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded text-slate-900"
              >
                {modelPredictors.map((p) => (
                  <option key={p} value={p}>
                    {p}
                  </option>
                ))}
              </select>

              <select
                value={stepMultiplier}
                onChange={(e) => setStepMultiplier(Number(e.target.value))}
                aria-label="Magnitud del paso"
                className="px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded text-slate-700"
              >
                <option value={1}>Paso: 1 unidad</option>
                <option value={10}>Paso: 10 unidades</option>
                <option value={100}>Paso: 100 unidades</option>
                <option value={500}>Paso: 500 unidades</option>
              </select>
            </div>
          </div>

          <div className="pt-4">
            {simChartData.length === 0 ? (
              <div className="h-[260px] flex items-center justify-center text-xs text-slate-500">
                No hay variables predictoras activas en el modelo.
              </div>
            ) : (
              <>
                <ResponsiveContainer width="100%" height={250}>
                  <AreaChart data={simChartData} margin={{ top: 10, right: 16, bottom: 5, left: 0 }}>
                    <defs>
                      <linearGradient id="probFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#059669" stopOpacity={0.25} />
                        <stop offset="95%" stopColor="#059669" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis
                      dataKey="step"
                      tick={{ fontSize: 11, fill: '#475569' }}
                      stroke="#cbd5e1"
                    />
                    <YAxis
                      domain={[0, 100]}
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 11, fill: '#475569' }}
                      stroke="#cbd5e1"
                    />
                    <ReferenceLine
                      x={0}
                      stroke="#0f172a"
                      strokeDasharray="4 4"
                      label={{ value: 'Base (0)', position: 'top', fontSize: 10, fill: '#0f172a' }}
                    />
                    <Tooltip
                      content={({ active, payload }) => {
                        if (!active || !payload || payload.length === 0) return null;
                        const pt = payload[0].payload as { step: number; odd: number; probPct: number };
                        return (
                          <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                            <div className="font-sans font-semibold text-emerald-300 mb-1">
                              Paso {pt.step > 0 ? `+${pt.step}` : pt.step} ({effectiveSimVar})
                            </div>
                            <div>Probabilidad: {pt.probPct.toFixed(2)}%</div>
                            <div>Odd acumulado: {pt.odd > 1000 ? pt.odd.toExponential(2) : pt.odd.toFixed(4)}</div>
                          </div>
                        );
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="probPct"
                      stroke="#059669"
                      strokeWidth={2}
                      fill="url(#probFill)"
                    />
                  </AreaChart>
                </ResponsiveContainer>

                <div className="mt-3 max-h-36 overflow-y-auto border border-slate-200 rounded-md">
                  <table className="w-full text-[11px]">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 sticky top-0">
                      <tr>
                        <th className="py-1.5 px-2.5 text-left font-medium">Paso</th>
                        <th className="py-1.5 px-2.5 text-right font-medium">Δ Variable</th>
                        <th className="py-1.5 px-2.5 text-right font-medium">Odd</th>
                        <th className="py-1.5 px-2.5 text-right font-medium">Probabilidad</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {simChartData.map((pt) => (
                        <tr
                          key={pt.step}
                          className={pt.step === 0 ? 'bg-emerald-50/70 font-semibold' : 'hover:bg-slate-50'}
                        >
                          <td className="py-1 px-2.5 font-mono tabular-nums text-slate-800">
                            {pt.step > 0 ? `+${pt.step}` : pt.step} {pt.step === 0 ? '(Base)' : ''}
                          </td>
                          <td className="py-1 px-2.5 text-right font-mono tabular-nums text-slate-600">
                            {pt.step * stepMultiplier > 0 ? `+${pt.step * stepMultiplier}` : pt.step * stepMultiplier}
                          </td>
                          <td className="py-1 px-2.5 text-right font-mono tabular-nums text-slate-700">
                            {pt.odd > 1000 ? pt.odd.toExponential(2) : pt.odd.toFixed(4)}
                          </td>
                          <td className="py-1 px-2.5 text-right font-mono tabular-nums text-emerald-700">
                            {pt.probPct.toFixed(2)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </section>

        {/* Individual Prediction Calculator */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
          <div>
            <div className="pb-4 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-1.5">
                <Calculator className="w-4 h-4 text-slate-700" />
                <span>Calculadora de Predicción Individual</span>
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Ajusta las variables activas para calcular al instante el logit, los odds y P(Y=1|X).
              </p>
            </div>

            <div className="space-y-3.5 pt-4 max-h-72 overflow-y-auto pr-1">
              {modelPredictors.map((fname) => {
                const meta = featureMap.get(fname);
                const val = calcInputs[fname] ?? 0;
                const isDummy = meta?.isDummy ?? false;
                const minVal = meta ? meta.min : -100;
                const maxVal = meta ? meta.max : 100;
                const range = Math.max(1e-6, maxVal - minVal);
                const step = Number.isInteger(minVal) && Number.isInteger(maxVal) && range > 5 ? 1 : Number((range / 100).toPrecision(2));

                return (
                  <div key={fname} className="space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <label
                        htmlFor={`calc-${fname}`}
                        className="text-xs font-mono text-slate-800 truncate"
                      >
                        {fname}
                      </label>
                      {isDummy ? (
                        <div className="inline-flex rounded border border-slate-300 overflow-hidden">
                          {[0, 1].map((opt) => (
                            <button
                              key={opt}
                              type="button"
                              onClick={() => setCalcInputs((prev) => ({ ...prev, [fname]: opt }))}
                              className={`px-2.5 py-0.5 text-xs font-mono transition-colors ${
                                val === opt
                                  ? 'bg-slate-900 text-white'
                                  : 'bg-white text-slate-600 hover:bg-slate-50'
                              }`}
                            >
                              {opt}
                            </button>
                          ))}
                        </div>
                      ) : (
                        <input
                          id={`calc-${fname}`}
                          type="number"
                          step="any"
                          value={val}
                          onChange={(e) =>
                            setCalcInputs((prev) => ({
                              ...prev,
                              [fname]: Number(e.target.value) || 0,
                            }))
                          }
                          className="w-24 px-2 py-1 text-xs font-mono tabular-nums text-right border border-slate-300 rounded text-slate-900"
                        />
                      )}
                    </div>
                    {!isDummy && meta && (
                      <input
                        type="range"
                        min={minVal}
                        max={maxVal}
                        step={step}
                        value={Math.max(minVal, Math.min(maxVal, val))}
                        onChange={(e) =>
                          setCalcInputs((prev) => ({
                            ...prev,
                            [fname]: Number(e.target.value),
                          }))
                        }
                        className="w-full h-1.5 bg-slate-200 rounded-lg cursor-pointer"
                      />
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-4 mt-4 border-t border-slate-200 space-y-3">
            <div className="grid grid-cols-3 gap-3">
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="text-[11px] text-slate-500">Logit (η)</div>
                <div className="text-sm font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {prediction.eta.toFixed(4)}
                </div>
              </div>
              <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200">
                <div className="text-[11px] text-slate-500">Odds</div>
                <div className="text-sm font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                  {prediction.odds > 1000 ? prediction.odds.toExponential(2) : prediction.odds.toFixed(4)}
                </div>
              </div>
              <div className="p-2.5 rounded-md bg-emerald-50 border border-emerald-200">
                <div className="text-[11px] text-emerald-800">P(Y = 1 | X)</div>
                <div className="text-sm font-mono font-bold tabular-nums text-emerald-700 mt-0.5">
                  {(prediction.probability * 100).toFixed(2)}%
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between text-xs pt-1">
              <span className="text-slate-600">
                Decisión con umbral <span className="font-mono font-semibold">{cutoff.toFixed(2)}</span>:
              </span>
              <span
                className={`font-semibold ${
                  prediction.probability >= cutoff ? 'text-emerald-700' : 'text-slate-700'
                }`}
              >
                {prediction.probability >= cutoff
                  ? 'Clase Predicha: 1 (Positiva)'
                  : 'Clase Predicha: 0 (Negativa)'}
              </span>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
