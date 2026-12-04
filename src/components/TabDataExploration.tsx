import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, ArrowLeftRight, CheckSquare, Scale, Square } from 'lucide-react';
import {
  ColumnMeta,
  EncodedFeature,
  NullHandlingStrategy,
  PartitionResult,
  PreparedRow,
  RawRow,
} from '../types/logit';

interface TabDataExplorationProps {
  rows: RawRow[];
  columns: ColumnMeta[];
  nullStrategy: NullHandlingStrategy;
  onNullStrategyChange: (strategy: NullHandlingStrategy) => void;
  targetColumn: string;
  onTargetColumnChange: (col: string) => void;
  positiveValue: string;
  onPositiveValueChange: (val: string) => void;
  selectedPredictors: string[];
  onTogglePredictor: (col: string) => void;
  onToggleColumnType: (col: string) => void;
  encodedFeatures: EncodedFeature[];
  excludedEncodedFeatures: Set<string>;
  onToggleEncodedFeature: (featureName: string) => void;
  preparedRows: PreparedRow[];
  partition: PartitionResult;
  trainRatio: number;
  onTrainRatioChange: (ratio: number) => void;
  undersampling: boolean;
  onUndersamplingChange: (active: boolean) => void;
  seed: number;
  onSeedChange: (seed: number) => void;
}

export const TabDataExploration: React.FC<TabDataExplorationProps> = ({
  rows,
  columns,
  nullStrategy,
  onNullStrategyChange,
  targetColumn,
  onTargetColumnChange,
  positiveValue,
  onPositiveValueChange,
  selectedPredictors,
  onTogglePredictor,
  onToggleColumnType,
  encodedFeatures,
  excludedEncodedFeatures,
  onToggleEncodedFeature,
  preparedRows,
  partition,
  trainRatio,
  onTrainRatioChange,
  undersampling,
  onUndersamplingChange,
  seed,
  onSeedChange,
}) => {
  const numericFeatures = useMemo(
    () => encodedFeatures.filter((f) => !f.isDummy),
    [encodedFeatures]
  );

  const allScatterAxes = useMemo(
    () => (numericFeatures.length >= 2 ? numericFeatures : encodedFeatures),
    [numericFeatures, encodedFeatures]
  );

  const [scatterX, setScatterX] = useState<string>('');
  const [scatterY, setScatterY] = useState<string>('');

  const effectiveX = useMemo(() => {
    if (allScatterAxes.some((f) => f.name === scatterX)) return scatterX;
    return allScatterAxes[0]?.name ?? '';
  }, [allScatterAxes, scatterX]);

  const effectiveY = useMemo(() => {
    if (allScatterAxes.some((f) => f.name === scatterY)) return scatterY;
    return allScatterAxes[1]?.name ?? allScatterAxes[0]?.name ?? '';
  }, [allScatterAxes, scatterY]);

  const scatterData = useMemo(() => {
    if (!effectiveX || !effectiveY) return { class0: [], class1: [] };
    const sample = preparedRows.slice(0, 600);
    const class0: Array<{ x: number; y: number }> = [];
    const class1: Array<{ x: number; y: number }> = [];
    for (const r of sample) {
      const pt = {
        x: r.features[effectiveX] ?? 0,
        y: r.features[effectiveY] ?? 0,
      };
      if (r.y === 1) class1.push(pt);
      else class0.push(pt);
    }
    return { class0, class1 };
  }, [preparedRows, effectiveX, effectiveY]);

  const totalNulls = useMemo(
    () => columns.reduce((acc, c) => acc + c.nullCount, 0),
    [columns]
  );

  const targetMeta = columns.find((c) => c.name === targetColumn);
  const binaryEligibleColumns = columns.filter((c) => c.isBinaryEligible);

  const totalSummary = partition.summary.find((s) => s.split === 'Total Dataset');
  const trainSummary = partition.summary.find((s) => s.split === 'Entrenamiento (Train)');

  return (
    <div className="space-y-6">
      {/* Row 1: Variable Configuration + Null Handling */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Configuración de Variables y Preprocesamiento
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Define la variable objetivo binaria (Y), selecciona predictoras (X) y depura variables dummy o colineales.
            </p>
          </div>
          <div className="flex items-center gap-3 text-xs text-slate-600 font-mono tabular-nums">
            <span>{rows.length} registros</span>
            <span aria-hidden="true">·</span>
            <span>{columns.length} columnas</span>
            <span aria-hidden="true">·</span>
            <span className={totalNulls > 0 ? 'text-amber-700 font-medium' : 'text-slate-600'}>
              {totalNulls} nulos detectados
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-5">
          {/* Left: Target & Null Strategy */}
          <div className="lg:col-span-4 space-y-4">
            <div>
              <label htmlFor="target-select" className="block text-xs font-semibold text-slate-700 mb-1.5">
                Variable Objetivo Binaria (Y)
              </label>
              <select
                id="target-select"
                value={targetColumn}
                onChange={(e) => onTargetColumnChange(e.target.value)}
                className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-emerald-600"
              >
                {(binaryEligibleColumns.length > 0 ? binaryEligibleColumns : columns).map((c) => (
                  <option key={c.name} value={c.name}>
                    {c.name} ({c.uniqueCount} valores únicos)
                  </option>
                ))}
              </select>
              {targetMeta && targetMeta.uniqueValues.length >= 2 && (
                <div className="mt-2 flex items-center justify-between gap-2 text-xs text-slate-600">
                  <span>
                    Clase positiva (<span className="font-mono font-semibold text-emerald-700">1</span>):{' '}
                    <span className="font-mono font-semibold text-slate-900">{positiveValue}</span>
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      const alt = targetMeta.uniqueValues.find((v) => String(v) !== positiveValue);
                      if (alt !== undefined) onPositiveValueChange(String(alt));
                    }}
                    className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-700 hover:text-emerald-700 transition-colors"
                  >
                    <ArrowLeftRight className="w-3 h-3" />
                    Invertir clase
                  </button>
                </div>
              )}
            </div>

            <div>
              <label htmlFor="null-strategy" className="block text-xs font-semibold text-slate-700 mb-1.5">
                Manejo de Valores Nulos
              </label>
              <select
                id="null-strategy"
                value={nullStrategy}
                onChange={(e) => onNullStrategyChange(e.target.value as NullHandlingStrategy)}
                className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-emerald-600"
              >
                <option value="drop">Eliminar filas con valores nulos</option>
                <option value="impute">Imputar media (numéricas) / moda (categóricas)</option>
                <option value="keep_category">Imputar media y mantener nulos como &quot;Sin_Dato&quot;</option>
              </select>
            </div>

            <div>
              <div className="text-xs font-semibold text-slate-700 mb-2">
                Variables Predictoras Disponibles (X)
              </div>
              <div className="max-h-44 overflow-y-auto divide-y divide-slate-100 border border-slate-200 rounded-md">
                {columns
                  .filter((c) => c.name !== targetColumn)
                  .map((col) => {
                    const checked = selectedPredictors.includes(col.name);
                    return (
                      <div
                        key={col.name}
                        className="flex items-center justify-between gap-2 px-3 py-2 text-xs hover:bg-slate-50"
                      >
                        <label className="flex items-center gap-2 min-w-0 cursor-pointer flex-1">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => onTogglePredictor(col.name)}
                            className="rounded border-slate-300 text-emerald-600 focus:ring-emerald-500"
                          />
                          <span className="font-mono text-slate-800 truncate">{col.name}</span>
                        </label>
                        <button
                          type="button"
                          onClick={() => onToggleColumnType(col.name)}
                          title="Haz clic para alternar entre Numérica y Categórica"
                          className="text-[11px] text-slate-600 hover:text-emerald-700 underline decoration-dotted shrink-0"
                        >
                          {col.type === 'numeric' ? 'Numérica' : `Categórica (${col.uniqueCount})`}
                        </button>
                      </div>
                    );
                  })}
              </div>
            </div>
          </div>

          {/* Right: Dummy Encoding & Collinearity Inspection */}
          <div className="lg:col-span-8 flex flex-col">
            <div className="flex items-center justify-between gap-2 mb-2">
              <div className="text-xs font-semibold text-slate-700">
                Matriz de Diseño y Codificación Dummy (dummyVars)
              </div>
              <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                {encodedFeatures.filter((f) => !excludedEncodedFeatures.has(f.name) && !f.isConstant).length} activas de {encodedFeatures.length} generadas
              </div>
            </div>

            {encodedFeatures.length === 0 ? (
              <div className="flex-1 flex items-center justify-center border border-slate-200 rounded-md p-8 text-xs text-slate-500">
                Selecciona al menos una variable predictora para construir las variables del modelo.
              </div>
            ) : (
              <div className="overflow-x-auto border border-slate-200 rounded-md">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="py-2 px-3 font-medium">Incluir</th>
                      <th className="py-2 px-3 font-medium">Variable en Modelo</th>
                      <th className="py-2 px-3 font-medium">Origen / Tipo</th>
                      <th className="py-2 px-3 font-medium text-right">Media</th>
                      <th className="py-2 px-3 font-medium text-right">Desv. Est.</th>
                      <th className="py-2 px-3 font-medium">Diagnóstico</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {encodedFeatures.map((feat) => {
                      const active = !excludedEncodedFeatures.has(feat.name) && !feat.isConstant;
                      return (
                        <tr key={feat.name} className="hover:bg-slate-50/80">
                          <td className="py-2 px-3">
                            <button
                              type="button"
                              disabled={feat.isConstant}
                              onClick={() => onToggleEncodedFeature(feat.name)}
                              className="text-slate-700 hover:text-emerald-700 disabled:opacity-40"
                              aria-label={`Alternar ${feat.name}`}
                            >
                              {active ? (
                                <CheckSquare className="w-4 h-4 text-emerald-600" />
                              ) : (
                                <Square className="w-4 h-4 text-slate-400" />
                              )}
                            </button>
                          </td>
                          <td className="py-2 px-3 font-mono text-slate-900 font-medium">
                            {feat.name}
                          </td>
                          <td className="py-2 px-3 text-slate-600">
                            {feat.isDummy
                              ? `Dummy de ${feat.sourceColumn} (Ref: ${feat.referenceLevel})`
                              : 'Numérica continua'}
                          </td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                            {feat.mean.toFixed(2)}
                          </td>
                          <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                            {feat.std.toFixed(2)}
                          </td>
                          <td className="py-2 px-3">
                            {feat.isConstant ? (
                              <span className="text-rose-700 font-medium">Varianza nula (excluida)</span>
                            ) : feat.collinearWith ? (
                              <span className="inline-flex items-center gap-1 text-amber-700 font-medium">
                                <AlertTriangle className="w-3.5 h-3.5" />
                                Alta colinealidad con {feat.collinearWith}
                              </span>
                            ) : (
                              <span className="text-emerald-700">Apta</span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Row 2: Class Distribution + Scatter Plot */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Class Distribution & Odd Base */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Distribución de Clases y Odd Base
            </h3>
            <p className="text-xs text-slate-500 mt-0.5 mb-4">
              Proporción observada en el dataset completo y razón de momios base P(Y=1) / P(Y=0).
            </p>

            {totalSummary && (
              <div className="overflow-x-auto border border-slate-200 rounded-md">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="py-2 px-3 text-left font-medium">Clase</th>
                      <th className="py-2 px-3 text-right font-medium">Conteo</th>
                      <th className="py-2 px-3 text-right font-medium">Proporción</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    <tr>
                      <td className="py-2.5 px-3 font-medium text-slate-800">Clase 0 (Negativa)</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                        {totalSummary.count0}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {totalSummary.pct0.toFixed(2)}%
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-3 font-medium text-emerald-700">Clase 1 (Positiva)</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                        {totalSummary.count1}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-emerald-700 font-semibold">
                        {totalSummary.pct1.toFixed(2)}%
                      </td>
                    </tr>
                    <tr className="bg-slate-50 font-medium">
                      <td className="py-2 px-3 text-slate-700">Total Válido</td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-900">
                        {totalSummary.total}
                      </td>
                      <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-700">
                        100.00%
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-4 pt-4 mt-4 border-t border-slate-200">
            <div>
              <div className="text-[11px] text-slate-500">Odd Base (Dataset)</div>
              <div className="text-xl font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                {totalSummary ? totalSummary.oddBase.toFixed(4) : '—'}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Odd Base (Entrenamiento)</div>
              <div className="text-xl font-mono font-semibold tabular-nums text-emerald-700 mt-0.5">
                {trainSummary ? trainSummary.oddBase.toFixed(4) : '—'}
              </div>
            </div>
          </div>
        </section>

        {/* Interactive Scatter Plot */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5">
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-200">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Dispersión Exploratoria por Clase
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Visualiza la separación lineal entre clase 0 (pizarra) y clase 1 (esmeralda).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <label className="text-xs text-slate-600 flex items-center gap-1.5">
                <span>Eje X:</span>
                <select
                  value={effectiveX}
                  onChange={(e) => setScatterX(e.target.value)}
                  className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded text-slate-800"
                >
                  {allScatterAxes.map((f) => (
                    <option key={f.name} value={f.name}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </label>
              <label className="text-xs text-slate-600 flex items-center gap-1.5">
                <span>Eje Y:</span>
                <select
                  value={effectiveY}
                  onChange={(e) => setScatterY(e.target.value)}
                  className="px-2 py-1 text-xs font-mono bg-white border border-slate-300 rounded text-slate-800"
                >
                  {allScatterAxes.map((f) => (
                    <option key={f.name} value={f.name}>
                      {f.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          </div>

          <div className="pt-4">
            <div className="flex items-center gap-5 text-xs text-slate-600 mb-2">
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-slate-600 inline-block" />
                <span>Clase 0 ({targetColumn} = 0)</span>
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="w-2.5 h-2.5 rounded-sm bg-emerald-600 inline-block" />
                <span>Clase 1 ({targetColumn} = 1)</span>
              </span>
            </div>
            {allScatterAxes.length === 0 ? (
              <div className="h-[240px] flex items-center justify-center text-xs text-slate-500">
                No hay variables numéricas suficientes para graficar.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height={240}>
                <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    type="number"
                    dataKey="x"
                    name={effectiveX}
                    tick={{ fontSize: 11, fill: '#475569' }}
                    stroke="#cbd5e1"
                  />
                  <YAxis
                    type="number"
                    dataKey="y"
                    name={effectiveY}
                    tick={{ fontSize: 11, fill: '#475569' }}
                    stroke="#cbd5e1"
                  />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    content={({ active, payload }) => {
                      if (!active || !payload || payload.length === 0) return null;
                      const pt = payload[0].payload as { x: number; y: number };
                      const seriesName = payload[0].name;
                      return (
                        <div className="bg-slate-900 text-white text-xs rounded-md px-3 py-2 shadow-lg font-mono tabular-nums">
                          <div className="font-sans font-semibold text-emerald-300 mb-1">
                            {seriesName}
                          </div>
                          <div>
                            {effectiveX}: {pt.x.toLocaleString('es-ES', { maximumFractionDigits: 3 })}
                          </div>
                          <div>
                            {effectiveY}: {pt.y.toLocaleString('es-ES', { maximumFractionDigits: 3 })}
                          </div>
                        </div>
                      );
                    }}
                  />
                  <Scatter name="Clase 0" data={scatterData.class0} fill="#475569" fillOpacity={0.75} />
                  <Scatter name="Clase 1" data={scatterData.class1} fill="#059669" fillOpacity={0.85} />
                </ScatterChart>
              </ResponsiveContainer>
            )}
          </div>
        </section>
      </div>

      {/* Row 3: Partition & Undersampling Balance Scheme */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Partición Estratificada y Balanceo por Submuestreo (Undersampling)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Controla la semilla reproducible, porcentaje de partición y el esquema de submuestreo estratificado 50/50 en Train.
            </p>
          </div>

          <button
            type="button"
            onClick={() => onUndersamplingChange(!undersampling)}
            className={`px-3.5 py-2 text-xs font-medium rounded-md border transition-colors whitespace-nowrap inline-flex items-center gap-2 ${
              undersampling
                ? 'bg-emerald-600 border-emerald-600 text-white hover:bg-emerald-700'
                : 'bg-white border-slate-300 text-slate-700 hover:bg-slate-50'
            }`}
          >
            <Scale className="w-3.5 h-3.5" />
            <span>
              Balanceo por Submuestreo: {undersampling ? 'Activado (50/50)' : 'Desactivado'}
            </span>
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-4">
          <div className="lg:col-span-4 space-y-4">
            <div>
              <label htmlFor="partition-seed" className="block text-xs font-semibold text-slate-700 mb-1">
                Semilla Aleatoria de Partición
              </label>
              <input
                id="partition-seed"
                type="number"
                value={seed}
                onChange={(e) => onSeedChange(Math.max(1, Number(e.target.value) || 1545867))}
                className="w-full px-3 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
              />
            </div>

            {!undersampling ? (
              <div>
                <div className="flex justify-between text-xs text-slate-700 mb-1">
                  <span className="font-semibold">Proporción Entrenamiento / Prueba</span>
                  <span className="font-mono tabular-nums">
                    {Math.round(trainRatio * 100)}% / {Math.round((1 - trainRatio) * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={0.9}
                  step={0.05}
                  value={trainRatio}
                  onChange={(e) => onTrainRatioChange(Number(e.target.value))}
                  className="w-full h-1.5 bg-slate-200 rounded-lg cursor-pointer"
                />
              </div>
            ) : (
              <div className="p-3 rounded-md bg-slate-50 border border-slate-200 text-xs text-slate-700 leading-relaxed">
                <div className="font-semibold text-slate-900 mb-1">Esquema Activo:</div>
                Reserva 20% estratificado de cada clase para Prueba (Test). Divide la clase minoritaria restante 50%/50% entre Train y Validation, y muestrea igual cantidad de la clase mayoritaria para lograr 50%/50% exacto en Train.
              </div>
            )}
          </div>

          <div className="lg:col-span-8">
            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="py-2 px-3 text-left font-medium">Partición</th>
                    <th className="py-2 px-3 text-right font-medium">Clase 0</th>
                    <th className="py-2 px-3 text-right font-medium">Clase 1</th>
                    <th className="py-2 px-3 text-right font-medium">Total</th>
                    <th className="py-2 px-3 text-right font-medium">% Clase 0</th>
                    <th className="py-2 px-3 text-right font-medium">% Clase 1</th>
                    <th className="py-2 px-3 text-right font-medium">Odd Base</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {partition.summary.map((row) => (
                    <tr
                      key={row.split}
                      className={row.split === 'Total Dataset' ? 'bg-slate-50 font-medium' : 'hover:bg-slate-50/70'}
                    >
                      <td className="py-2.5 px-3 text-slate-900 font-medium">{row.split}</td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-700">
                        {row.count0}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-emerald-700 font-semibold">
                        {row.count1}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                        {row.total}
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                        {row.pct0.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-emerald-700">
                        {row.pct1.toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                        {row.oddBase.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </section>

      {/* Row 4: Data Preview Table */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-center justify-between gap-2 pb-3 border-b border-slate-200">
          <h3 className="text-sm font-semibold text-slate-900">
            Vista Previa del Dataset (Primeras 15 Filas)
          </h3>
          <span className="text-xs font-mono tabular-nums text-slate-500">
            Mostrando {Math.min(15, rows.length)} de {rows.length} registros
          </span>
        </div>

        <div className="overflow-x-auto mt-3 border border-slate-200 rounded-md">
          <table className="w-full text-xs">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2 px-3 text-left font-medium w-10">#</th>
                {columns.map((col) => (
                  <th key={col.name} className="py-2 px-3 text-left font-medium font-mono whitespace-nowrap">
                    {col.name}
                    <span className="block text-[10px] font-sans font-normal text-slate-400">
                      {col.type === 'numeric' ? 'num' : 'cat'}
                      {col.nullCount > 0 ? ` · ${col.nullCount} nulos` : ''}
                    </span>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {rows.slice(0, 15).map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50/70">
                  <td className="py-2 px-3 font-mono tabular-nums text-slate-400">{idx + 1}</td>
                  {columns.map((col) => {
                    const val = row[col.name];
                    const isNull = val === null || val === undefined || val === '';
                    return (
                      <td
                        key={col.name}
                        className={`py-2 px-3 font-mono tabular-nums whitespace-nowrap ${
                          isNull
                            ? 'text-amber-600 italic'
                            : col.name === targetColumn
                            ? 'font-semibold text-emerald-700'
                            : 'text-slate-700'
                        }`}
                      >
                        {isNull ? 'NA' : String(val)}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
