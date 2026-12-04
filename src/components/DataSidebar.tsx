import React, { useRef, useState } from 'react';
import { Database, FileSpreadsheet, RefreshCw, Sliders, UploadCloud } from 'lucide-react';
import { DatasetState } from '../types/logit';
import { parseUploadedDatasetFile } from '../lib/datasets';

export type DataInputMode = 'upload' | 'presets';
export type PresetId = 'financial_basic' | 'portfolio_delays' | 'custom_synthetic';

interface DataSidebarProps {
  activeMode: DataInputMode;
  onModeChange: (mode: DataInputMode) => void;
  activePreset: PresetId;
  onSelectFinancialBasic: (nRows: number) => void;
  onSelectPortfolioDelays: (nRows: number, positiveRate: number) => void;
  onGenerateCustomSynthetic: (params: {
    n: number;
    numPredictors: number;
    positiveRate: number;
    noiseLevel: number;
    includeCategorical: boolean;
  }) => void;
  onUploadRows: (fileName: string, rows: Record<string, string | number | null | undefined>[]) => void;
  dataset: DatasetState;
  seed: number;
  onSeedChange: (seed: number) => void;
}

export const DataSidebar: React.FC<DataSidebarProps> = ({
  activeMode,
  onModeChange,
  activePreset,
  onSelectFinancialBasic,
  onSelectPortfolioDelays,
  onGenerateCustomSynthetic,
  onUploadRows,
  dataset,
  seed,
  onSeedChange,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [isParsing, setIsParsing] = useState(false);

  // Preset 1: Financial basic expansion count
  const [financialExpandN, setFinancialExpandN] = useState<number>(200);

  // Preset 2: Portfolio delays parameters
  const [portfolioN, setPortfolioN] = useState<number>(500);
  const [portfolioPosRate, setPortfolioPosRate] = useState<number>(20);

  // Preset 3: Custom synthetic parameters
  const [customN, setCustomN] = useState<number>(400);
  const [customPredictors, setCustomPredictors] = useState<number>(5);
  const [customPosRate, setCustomPosRate] = useState<number>(25);
  const [customNoise, setCustomNoise] = useState<number>(0.6);
  const [customIncludeCat, setCustomIncludeCat] = useState<boolean>(true);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setUploadError(null);
    setIsParsing(true);
    try {
      const rows = await parseUploadedDatasetFile(file);
      onUploadRows(file.name, rows);
    } catch (err) {
      setUploadError(
        err instanceof Error ? err.message : 'No se pudo procesar el archivo seleccionado.'
      );
    } finally {
      setIsParsing(false);
    }
  };

  return (
    <aside className="w-full lg:w-[290px] shrink-0 bg-slate-900 text-slate-100 border-b lg:border-b-0 lg:border-r border-slate-800 flex flex-col">
      {/* Mode Switcher */}
      <div className="p-4 border-b border-slate-800">
        <div className="text-xs font-medium text-slate-400 mb-2.5">
          Fuente de Datos
        </div>
        <div className="grid grid-cols-2 gap-1 p-1 bg-slate-950 rounded-lg border border-slate-800">
          <button
            type="button"
            onClick={() => onModeChange('presets')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap flex items-center justify-center gap-1.5 ${
              activeMode === 'presets'
                ? 'bg-slate-800 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Database className="w-3.5 h-3.5 shrink-0" />
            <span>Sintético / Casos</span>
          </button>
          <button
            type="button"
            onClick={() => onModeChange('upload')}
            className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap flex items-center justify-center gap-1.5 ${
              activeMode === 'upload'
                ? 'bg-slate-800 text-white'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <UploadCloud className="w-3.5 h-3.5 shrink-0" />
            <span>Cargar Archivo</span>
          </button>
        </div>
      </div>

      {/* Mode Content */}
      <div className="p-4 space-y-5 flex-1 overflow-y-auto">
        {activeMode === 'upload' ? (
          <div className="space-y-3">
            <div className="text-xs font-semibold text-slate-200">
              Modo A — Cargar Dataset (.csv, .xlsx, .xls)
            </div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragging(false);
                void handleFiles(e.dataTransfer.files);
              }}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  fileInputRef.current?.click();
                }
              }}
              className={`border border-dashed rounded-lg p-5 text-center cursor-pointer transition-colors ${
                isDragging
                  ? 'border-emerald-400 bg-emerald-950/30'
                  : 'border-slate-700 hover:border-slate-500 bg-slate-950/50'
              }`}
            >
              <FileSpreadsheet className="w-7 h-7 mx-auto text-emerald-400 mb-2" />
              <p className="text-xs font-medium text-slate-200">
                {isParsing ? 'Procesando archivo...' : 'Arrastra tu archivo aquí'}
              </p>
              <p className="text-[11px] text-slate-400 mt-1">
                o haz clic para seleccionar CSV / Excel
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".csv,.xlsx,.xls"
                className="hidden"
                onChange={(e) => void handleFiles(e.target.files)}
              />
            </div>

            {uploadError && (
              <div className="p-2.5 rounded-md bg-rose-950/60 border border-rose-800 text-xs text-rose-200">
                {uploadError}
              </div>
            )}

            <div className="text-[11px] text-slate-400 leading-relaxed pt-1">
              Detección automática de delimitadores, tipos numéricos/categóricos y diagnóstico de valores nulos en la pestaña de Exploración.
            </div>
          </div>
        ) : (
          <div className="space-y-4">
            {/* Case 1: Financial Satisfaction */}
            <div
              className={`p-3 rounded-lg border transition-colors ${
                activePreset === 'financial_basic'
                  ? 'border-emerald-500/60 bg-slate-800/70'
                  : 'border-slate-800 bg-slate-950/40'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-xs font-semibold text-white">
                  1. Satisfacción Financiera
                </span>
                <span className="text-[11px] font-mono tabular-nums text-emerald-400">
                  Caso Básico
                </span>
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed mb-3">
                12 registros base exactos (<span className="font-mono text-slate-300">edad</span>, <span className="font-mono text-slate-300">saldo</span>, <span className="font-mono text-slate-300">satisfecho</span>).
              </p>
              <div className="flex items-center gap-2 mb-2">
                <button
                  type="button"
                  onClick={() => onSelectFinancialBasic(12)}
                  className="flex-1 px-2.5 py-1.5 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-500 text-white transition-colors whitespace-nowrap"
                >
                  Cargar 12 Base
                </button>
              </div>
              <div className="pt-2 border-t border-slate-800/80 flex items-center gap-2">
                <label className="text-[11px] text-slate-400 shrink-0" htmlFor="expand-n-input">
                  Ampliar N:
                </label>
                <input
                  id="expand-n-input"
                  type="number"
                  min={20}
                  max={2000}
                  step={20}
                  value={financialExpandN}
                  onChange={(e) => setFinancialExpandN(Math.max(12, Math.min(2000, Number(e.target.value) || 12)))}
                  className="w-16 px-2 py-1 text-xs font-mono tabular-nums bg-slate-950 border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-emerald-500"
                />
                <button
                  type="button"
                  onClick={() => onSelectFinancialBasic(financialExpandN)}
                  className="flex-1 px-2 py-1 text-[11px] font-medium rounded bg-slate-700 hover:bg-slate-600 text-slate-100 transition-colors whitespace-nowrap"
                >
                  Ampliar
                </button>
              </div>
            </div>

            {/* Case 2: Portfolio Delays */}
            <div
              className={`p-3 rounded-lg border transition-colors ${
                activePreset === 'portfolio_delays'
                  ? 'border-emerald-500/60 bg-slate-800/70'
                  : 'border-slate-800 bg-slate-950/40'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1.5">
                <span className="text-xs font-semibold text-white">
                  2. Riesgo de Cartera
                </span>
                <span className="text-[11px] font-mono tabular-nums text-amber-400">
                  Empresarial
                </span>
              </div>
              <p className="text-[11px] text-slate-400 leading-relaxed mb-3">
                7 variables predictoras incl. <span className="font-mono text-slate-300">TIPO_ips</span> (1–5) y objetivo <span className="font-mono text-slate-300">retrasos</span>.
              </p>

              <div className="space-y-2.5 mb-3">
                <div>
                  <div className="flex justify-between text-[11px] text-slate-300 mb-1">
                    <span>Registros (N)</span>
                    <span className="font-mono tabular-nums">{portfolioN}</span>
                  </div>
                  <input
                    type="range"
                    min={100}
                    max={2000}
                    step={50}
                    value={portfolioN}
                    onChange={(e) => setPortfolioN(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-700 rounded-lg cursor-pointer"
                  />
                </div>
                <div>
                  <div className="flex justify-between text-[11px] text-slate-300 mb-1">
                    <span>Tasa Positiva (Desbalanceo)</span>
                    <span className="font-mono tabular-nums">{portfolioPosRate}%</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={50}
                    step={1}
                    value={portfolioPosRate}
                    onChange={(e) => setPortfolioPosRate(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-700 rounded-lg cursor-pointer"
                  />
                </div>
              </div>

              <button
                type="button"
                onClick={() => onSelectPortfolioDelays(portfolioN, portfolioPosRate / 100)}
                className="w-full px-3 py-1.5 text-xs font-medium rounded-md bg-emerald-600 hover:bg-emerald-500 text-white transition-colors whitespace-nowrap"
              >
                Generar Cartera ({portfolioN})
              </button>
            </div>

            {/* Case 3: Custom Synthetic Generator */}
            <div
              className={`p-3 rounded-lg border transition-colors ${
                activePreset === 'custom_synthetic'
                  ? 'border-emerald-500/60 bg-slate-800/70'
                  : 'border-slate-800 bg-slate-950/40'
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-2">
                <span className="text-xs font-semibold text-white">
                  3. Sintético Personalizado
                </span>
                <Sliders className="w-3.5 h-3.5 text-slate-400" />
              </div>

              <div className="space-y-2.5 mb-3">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1" htmlFor="synth-n">
                      Obs. (N)
                    </label>
                    <input
                      id="synth-n"
                      type="number"
                      min={50}
                      max={2500}
                      step={50}
                      value={customN}
                      onChange={(e) => setCustomN(Math.max(50, Math.min(2500, Number(e.target.value) || 100)))}
                      className="w-full px-2 py-1 text-xs font-mono tabular-nums bg-slate-950 border border-slate-700 rounded text-slate-100"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] text-slate-400 mb-1" htmlFor="synth-p">
                      Predictoras
                    </label>
                    <input
                      id="synth-p"
                      type="number"
                      min={2}
                      max={10}
                      value={customPredictors}
                      onChange={(e) => setCustomPredictors(Math.max(2, Math.min(10, Number(e.target.value) || 2)))}
                      className="w-full px-2 py-1 text-xs font-mono tabular-nums bg-slate-950 border border-slate-700 rounded text-slate-100"
                    />
                  </div>
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-slate-300 mb-1">
                    <span>Clase Positiva</span>
                    <span className="font-mono tabular-nums">{customPosRate}%</span>
                  </div>
                  <input
                    type="range"
                    min={5}
                    max={50}
                    step={1}
                    value={customPosRate}
                    onChange={(e) => setCustomPosRate(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-700 rounded-lg cursor-pointer"
                  />
                </div>

                <div>
                  <div className="flex justify-between text-[11px] text-slate-300 mb-1">
                    <span>Nivel de Ruido (σ)</span>
                    <span className="font-mono tabular-nums">{customNoise.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={2.0}
                    step={0.1}
                    value={customNoise}
                    onChange={(e) => setCustomNoise(Number(e.target.value))}
                    className="w-full h-1.5 bg-slate-700 rounded-lg cursor-pointer"
                  />
                </div>

                <label className="flex items-center gap-2 text-[11px] text-slate-300 cursor-pointer pt-0.5">
                  <input
                    type="checkbox"
                    checked={customIncludeCat}
                    onChange={(e) => setCustomIncludeCat(e.target.checked)}
                    className="rounded border-slate-600 bg-slate-950 text-emerald-500"
                  />
                  <span>Incluir variable categórica (A/B/C)</span>
                </label>
              </div>

              <button
                type="button"
                onClick={() =>
                  onGenerateCustomSynthetic({
                    n: customN,
                    numPredictors: customPredictors,
                    positiveRate: customPosRate / 100,
                    noiseLevel: customNoise,
                    includeCategorical: customIncludeCat,
                  })
                }
                className="w-full px-3 py-1.5 text-xs font-medium rounded-md bg-slate-700 hover:bg-slate-600 text-white transition-colors whitespace-nowrap flex items-center justify-center gap-1.5"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>Generar Sintético</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Active Dataset Summary & Seed Footer */}
      <div className="p-4 border-t border-slate-800 bg-slate-950/60 space-y-3">
        <div>
          <div className="text-[11px] text-slate-400">Dataset Activo</div>
          <div className="text-xs font-semibold text-white truncate mt-0.5">{dataset.name}</div>
          <div className="text-[11px] font-mono tabular-nums text-slate-400 mt-0.5">
            {dataset.rows.length} filas · {dataset.columns.length} columnas
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1">
            <label htmlFor="global-seed-input">Semilla Aleatoria</label>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => onSeedChange(1545867)}
                className="text-[10px] font-mono text-emerald-400 hover:underline"
              >
                1545867
              </button>
              <span className="text-slate-600">·</span>
              <button
                type="button"
                onClick={() => onSeedChange(24029114)}
                className="text-[10px] font-mono text-emerald-400 hover:underline"
              >
                24029114
              </button>
            </div>
          </div>
          <input
            id="global-seed-input"
            type="number"
            value={seed}
            onChange={(e) => onSeedChange(Math.max(1, Number(e.target.value) || 1545867))}
            className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-slate-900 border border-slate-700 rounded text-slate-100 focus:outline-none focus:border-emerald-500"
          />
        </div>
      </div>
    </aside>
  );
};
