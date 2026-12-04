import React, { useCallback, useMemo, useState } from 'react';
import { Download, PanelLeftClose, PanelLeftOpen } from 'lucide-react';
import {
  analyzeColumns,
  generateCustomSyntheticDataset,
  generateFinancialExpandedDataset,
  generatePortfolioDelaysDataset,
  normalizeRowsWithNullHandling,
} from './lib/datasets';
import {
  buildEncodedDataset,
  computeConfusionMatrix,
  computeEvaluationCurves,
  fitLogisticRegression,
  partitionDataset,
  predictDataset,
  predictProbability,
  runStepwiseSelection,
} from './lib/stats';
import {
  ColumnType,
  DatasetState,
  NullHandlingStrategy,
  RawRow,
  StepwiseLogEntry,
} from './types/logit';
import { DataInputMode, DataSidebar, PresetId } from './components/DataSidebar';
import { TabDataExploration } from './components/TabDataExploration';
import { TabModelOdds } from './components/TabModelOdds';
import { TabEvaluationCurves } from './components/TabEvaluationCurves';
import { TabFinancialOptimizer } from './components/TabFinancialOptimizer';

type WorkspaceTab = 'data' | 'model' | 'evaluation' | 'optimizer';

function createInitialPortfolioDataset(): DatasetState {
  const rows = generatePortfolioDelaysDataset(500, 0.2, 24029114);
  return {
    id: 'portfolio_delays',
    name: 'Riesgo de Cartera / Retrasos',
    sourceLabel: 'Caso Empresarial (500 registros)',
    rows,
    columns: analyzeColumns(rows),
  };
}

export default function App() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('data');
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(true);
  const [dataMode, setDataMode] = useState<DataInputMode>('presets');
  const [activePreset, setActivePreset] = useState<PresetId>('portfolio_delays');

  const [dataset, setDataset] = useState<DatasetState>(() => createInitialPortfolioDataset());
  const [typeOverrides, setTypeOverrides] = useState<Record<string, ColumnType>>({});
  const [nullStrategy, setNullStrategy] = useState<NullHandlingStrategy>('drop');

  // Modeling configuration
  const [targetColumn, setTargetColumn] = useState<string>('retrasos');
  const [positiveValue, setPositiveValue] = useState<string>('1');
  const [selectedPredictors, setSelectedPredictors] = useState<string[]>([
    'IGUAL_DUENO',
    'anos_direccion_actual',
    'porc_pasivo_venta_anual',
    'cartera_actual_insumos_A',
    'cartera_actual_insumos_B',
    'VENTAS_MENS_PROMEDIO',
    'TIPO_ips',
  ]);
  const [excludedEncodedFeatures, setExcludedEncodedFeatures] = useState<Set<string>>(new Set());

  // Partition & Balancing
  const [seed, setSeed] = useState<number>(24029114);
  const [trainRatio, setTrainRatio] = useState<number>(0.75);
  const [undersampling, setUndersampling] = useState<boolean>(false);

  // Stepwise selection state
  const [stepwiseFeatures, setStepwiseFeatures] = useState<string[] | null>(null);
  const [stepwiseSteps, setStepwiseSteps] = useState<StepwiseLogEntry[] | null>(null);

  // Evaluation Cutoff
  const [cutoff, setCutoff] = useState<number>(0.5);

  const effectiveColumns = useMemo(
    () => analyzeColumns(dataset.rows, typeOverrides),
    [dataset.rows, typeOverrides]
  );

  const applyNewDataset = useCallback(
    (newDataset: DatasetState, preferredTarget?: string) => {
      setDataset(newDataset);
      setTypeOverrides({});
      setExcludedEncodedFeatures(new Set());
      setStepwiseFeatures(null);
      setStepwiseSteps(null);

      const cols = newDataset.columns;
      const binaryCols = cols.filter((c) => c.isBinaryEligible);
      let nextTarget =
        preferredTarget && cols.some((c) => c.name === preferredTarget)
          ? preferredTarget
          : binaryCols[binaryCols.length - 1]?.name ?? cols[cols.length - 1]?.name ?? '';

      const targetMeta = cols.find((c) => c.name === nextTarget);
      let nextPos = '1';
      if (targetMeta && targetMeta.uniqueValues.length >= 2) {
        const hasOne = targetMeta.uniqueValues.find((v) => String(v) === '1');
        nextPos =
          hasOne !== undefined
            ? '1'
            : String(targetMeta.uniqueValues[targetMeta.uniqueValues.length - 1]);
      }

      setTargetColumn(nextTarget);
      setPositiveValue(nextPos);
      setSelectedPredictors(cols.filter((c) => c.name !== nextTarget).map((c) => c.name));
    },
    []
  );

  const handleSelectFinancialBasic = useCallback(
    (nRows: number) => {
      const rows = generateFinancialExpandedDataset(nRows, seed);
      setActivePreset('financial_basic');
      setDataMode('presets');
      applyNewDataset(
        {
          id: `financial_${nRows}`,
          name:
            nRows <= 12
              ? 'Satisfacción Financiera (12 Base)'
              : `Satisfacción Financiera (Ampliado N=${nRows})`,
          sourceLabel: nRows <= 12 ? 'Caso Básico 12 filas' : `Ampliado sintético (${nRows} filas)`,
          rows,
          columns: analyzeColumns(rows),
        },
        'satisfecho'
      );
    },
    [seed, applyNewDataset]
  );

  const handleSelectPortfolioDelays = useCallback(
    (nRows: number, positiveRate: number) => {
      const rows = generatePortfolioDelaysDataset(nRows, positiveRate, seed);
      setActivePreset('portfolio_delays');
      setDataMode('presets');
      applyNewDataset(
        {
          id: `portfolio_${nRows}_${Math.round(positiveRate * 100)}`,
          name: 'Riesgo de Cartera / Retrasos',
          sourceLabel: `Caso Empresarial (${nRows} filas)`,
          rows,
          columns: analyzeColumns(rows),
        },
        'retrasos'
      );
    },
    [seed, applyNewDataset]
  );

  const handleGenerateCustomSynthetic = useCallback(
    (params: {
      n: number;
      numPredictors: number;
      positiveRate: number;
      noiseLevel: number;
      includeCategorical: boolean;
    }) => {
      const rows = generateCustomSyntheticDataset({ ...params, seed });
      setActivePreset('custom_synthetic');
      setDataMode('presets');
      applyNewDataset(
        {
          id: `synthetic_${params.n}_${params.numPredictors}`,
          name: `Dataset Sintético (${params.n} × ${params.numPredictors})`,
          sourceLabel: 'Generador Personalizado',
          rows,
          columns: analyzeColumns(rows),
        },
        'objetivo'
      );
    },
    [seed, applyNewDataset]
  );

  const handleUploadRows = useCallback(
    (fileName: string, rows: RawRow[]) => {
      const cols = analyzeColumns(rows);
      setDataMode('upload');
      applyNewDataset({
        id: `upload_${fileName}`,
        name: fileName,
        sourceLabel: 'Archivo Cargado',
        rows,
        columns: cols,
      });
    },
    [applyNewDataset]
  );

  const handleTargetColumnChange = useCallback(
    (nextTarget: string) => {
      setTargetColumn(nextTarget);
      const meta = effectiveColumns.find((c) => c.name === nextTarget);
      if (meta && meta.uniqueValues.length >= 2) {
        const hasOne = meta.uniqueValues.find((v) => String(v) === '1');
        setPositiveValue(
          hasOne !== undefined
            ? '1'
            : String(meta.uniqueValues[meta.uniqueValues.length - 1])
        );
      }
      setSelectedPredictors((prev) => prev.filter((p) => p !== nextTarget));
      setStepwiseFeatures(null);
      setStepwiseSteps(null);
    },
    [effectiveColumns]
  );

  const handleTogglePredictor = useCallback((colName: string) => {
    setSelectedPredictors((prev) =>
      prev.includes(colName) ? prev.filter((p) => p !== colName) : [...prev, colName]
    );
    setStepwiseFeatures(null);
    setStepwiseSteps(null);
  }, []);

  const handleToggleColumnType = useCallback(
    (colName: string) => {
      const current = effectiveColumns.find((c) => c.name === colName)?.type ?? 'numeric';
      setTypeOverrides((prev) => ({
        ...prev,
        [colName]: current === 'numeric' ? 'categorical' : 'numeric',
      }));
      setExcludedEncodedFeatures(new Set());
      setStepwiseFeatures(null);
      setStepwiseSteps(null);
    },
    [effectiveColumns]
  );

  const handleToggleEncodedFeature = useCallback((featureName: string) => {
    setExcludedEncodedFeatures((prev) => {
      const next = new Set(prev);
      if (next.has(featureName)) next.delete(featureName);
      else next.add(featureName);
      return next;
    });
    setStepwiseFeatures(null);
    setStepwiseSteps(null);
  }, []);

  // Clean rows according to null handling strategy
  const cleanedRows = useMemo(() => {
    const activeCols = targetColumn ? [targetColumn, ...selectedPredictors] : selectedPredictors;
    return normalizeRowsWithNullHandling(dataset.rows, effectiveColumns, nullStrategy, activeCols);
  }, [dataset.rows, effectiveColumns, nullStrategy, targetColumn, selectedPredictors]);

  // Build dummy-encoded dataset
  const { preparedRows, encodedFeatures } = useMemo(
    () =>
      buildEncodedDataset({
        rows: cleanedRows,
        columns: effectiveColumns,
        targetColumn,
        positiveValue,
        selectedPredictors,
        excludedEncodedFeatures,
      }),
    [
      cleanedRows,
      effectiveColumns,
      targetColumn,
      positiveValue,
      selectedPredictors,
      excludedEncodedFeatures,
    ]
  );

  const allActiveFeatures = useMemo(
    () =>
      encodedFeatures
        .filter((f) => !excludedEncodedFeatures.has(f.name) && !f.isConstant)
        .map((f) => f.name),
    [encodedFeatures, excludedEncodedFeatures]
  );

  const modelFeaturesInUse = useMemo(() => {
    if (!stepwiseFeatures) return allActiveFeatures;
    const valid = stepwiseFeatures.filter((f) => allActiveFeatures.includes(f));
    return valid.length > 0 ? valid : allActiveFeatures;
  }, [stepwiseFeatures, allActiveFeatures]);

  // Partitions (active, plus original & balanced snapshots for side-by-side comparison)
  const partitionOriginal = useMemo(
    () =>
      partitionDataset({
        rows: preparedRows,
        seed,
        trainRatio,
        undersampling: false,
      }),
    [preparedRows, seed, trainRatio]
  );

  const partitionBalanced = useMemo(
    () =>
      partitionDataset({
        rows: preparedRows,
        seed,
        trainRatio,
        undersampling: true,
      }),
    [preparedRows, seed, trainRatio]
  );

  const activePartition = undersampling ? partitionBalanced : partitionOriginal;

  // Fit models
  const originalModel = useMemo(
    () => fitLogisticRegression(partitionOriginal.train, modelFeaturesInUse),
    [partitionOriginal.train, modelFeaturesInUse]
  );

  const balancedModel = useMemo(
    () => fitLogisticRegression(partitionBalanced.train, modelFeaturesInUse),
    [partitionBalanced.train, modelFeaturesInUse]
  );

  const activeModel = undersampling ? balancedModel : originalModel;

  const handleRunStepwise = useCallback(() => {
    if (allActiveFeatures.length < 2 || activePartition.train.length < 4) return;
    const result = runStepwiseSelection(activePartition.train, allActiveFeatures);
    setStepwiseFeatures(result.selectedFeatures);
    setStepwiseSteps(result.steps);
  }, [allActiveFeatures, activePartition.train]);

  const handleResetStepwise = useCallback(() => {
    setStepwiseFeatures(null);
    setStepwiseSteps(null);
  }, []);

  // Predictions for evaluation
  const trainPredictions = useMemo(
    () => predictDataset(activeModel, activePartition.train),
    [activeModel, activePartition.train]
  );

  const testPredictions = useMemo(
    () => predictDataset(activeModel, activePartition.test),
    [activeModel, activePartition.test]
  );

  const validationPredictions = useMemo(
    () => predictDataset(activeModel, activePartition.validation),
    [activeModel, activePartition.validation]
  );

  // Comparison metrics (Original vs Balanced on their respective Test splits)
  const comparison = useMemo(() => {
    const origPreds = predictDataset(
      originalModel,
      partitionOriginal.test.length >= 2 ? partitionOriginal.test : partitionOriginal.train
    );
    const balPreds = predictDataset(
      balancedModel,
      partitionBalanced.test.length >= 2 ? partitionBalanced.test : partitionBalanced.train
    );
    return {
      originalTest: computeConfusionMatrix(origPreds, cutoff),
      originalAuc: computeEvaluationCurves(origPreds).auc,
      balancedTest: computeConfusionMatrix(balPreds, cutoff),
      balancedAuc: computeEvaluationCurves(balPreds).auc,
    };
  }, [originalModel, balancedModel, partitionOriginal, partitionBalanced, cutoff]);

  const activeTestAuc = undersampling ? comparison.balancedAuc : comparison.originalAuc;

  const handleDownloadPredictionsCsv = () => {
    if (preparedRows.length === 0) return;
    const rawCols = effectiveColumns.map((c) => c.name);
    const headers = [...rawCols, 'logit_eta', 'probabilidad_predicha', 'clase_predicha'];
    const lines = [headers.join(',')];

    for (const pr of preparedRows) {
      const pred = predictProbability(activeModel, pr.features);
      const predClass = pred.probability >= cutoff ? 1 : 0;
      const cells = rawCols.map((c) => {
        const val = pr.raw[c];
        const s = val === null || val === undefined ? '' : String(val);
        return s.includes(',') ? `"${s.replace(/"/g, '""')}"` : s;
      });
      cells.push(pred.eta.toFixed(6), pred.probability.toFixed(6), String(predClass));
      lines.push(cells.join(','));
    }

    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `logitlab_predicciones_${dataset.id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const navTabs: Array<{ id: WorkspaceTab; label: string }> = [
    { id: 'data', label: '1. Datos y Exploración' },
    { id: 'model', label: '2. Modelo y Odds Ratios' },
    { id: 'evaluation', label: '3. Evaluación y Curvas ROC/Gain' },
    { id: 'optimizer', label: '4. Optimizador Financiero y Simulador' },
  ];

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar Contract: Brand wordmark — 4 concise single-line tabs — 1 primary CTA */}
      <header className="bg-white border-b border-slate-200 px-5 py-3 flex items-center justify-between gap-8 sticky top-0 z-30">
        <span className="text-lg font-display font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
          LogitLab
        </span>

        <nav
          aria-label="Módulos analíticos"
          className="hidden xl:flex items-center gap-6 text-xs font-medium text-slate-600"
        >
          {navTabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`py-1.5 border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'border-emerald-600 text-slate-900 font-semibold'
                    : 'border-transparent hover:text-slate-900 hover:border-slate-300'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={handleDownloadPredictionsCsv}
            disabled={preparedRows.length === 0}
            className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-40 rounded-md transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>Exportar CSV</span>
          </button>
        </div>
      </header>

      {/* Responsive Tab Strip for screens < xl */}
      <div className="xl:hidden bg-white border-b border-slate-200 px-4 py-2 overflow-x-auto flex items-center gap-2">
        {navTabs.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                isActive
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
              }`}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Main Workspace Layout: Sidebar + Analytical Canvas */}
      <div className="flex-1 flex flex-col lg:flex-row min-h-0">
        {sidebarOpen && (
          <DataSidebar
            activeMode={dataMode}
            onModeChange={setDataMode}
            activePreset={activePreset}
            onSelectFinancialBasic={handleSelectFinancialBasic}
            onSelectPortfolioDelays={handleSelectPortfolioDelays}
            onGenerateCustomSynthetic={handleGenerateCustomSynthetic}
            onUploadRows={handleUploadRows}
            dataset={{ ...dataset, columns: effectiveColumns }}
            seed={seed}
            onSeedChange={setSeed}
          />
        )}

        <main className="flex-1 min-w-0 p-5 lg:p-6 overflow-y-auto">
          {/* Quiet Context Strip (Zero-Pill Unboxed Metadata) */}
          <div className="flex flex-wrap items-center justify-between gap-4 pb-5 mb-5 border-b border-slate-200">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setSidebarOpen((v) => !v)}
                className="p-1.5 rounded-md border border-slate-200 bg-white text-slate-600 hover:text-slate-900 hover:bg-slate-50 transition-colors shrink-0"
                title={sidebarOpen ? 'Ocultar panel de datos' : 'Mostrar panel de datos'}
                aria-label={sidebarOpen ? 'Ocultar panel de datos' : 'Mostrar panel de datos'}
              >
                {sidebarOpen ? (
                  <PanelLeftClose className="w-4 h-4" />
                ) : (
                  <PanelLeftOpen className="w-4 h-4" />
                )}
              </button>
              <div className="min-w-0">
                <h1 className="text-lg font-display font-bold text-slate-900 truncate">
                  Analítica de Regresión Logística y Optimización de Decisiones
                </h1>
                <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 mt-0.5 font-mono tabular-nums">
                  <span className="font-sans text-slate-700 font-medium">{dataset.name}</span>
                  <span aria-hidden="true">·</span>
                  <span>Y = {targetColumn || '—'}</span>
                  <span aria-hidden="true">·</span>
                  <span>{modelFeaturesInUse.length} variables activas</span>
                  <span aria-hidden="true">·</span>
                  <span>AIC {activeModel.aic.toFixed(1)}</span>
                  <span aria-hidden="true">·</span>
                  <span className="text-emerald-700 font-semibold">
                    AUC Test {activeTestAuc.toFixed(4)}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span>Corte {cutoff.toFixed(2)}</span>
                </div>
              </div>
            </div>
          </div>

          {preparedRows.length < 4 ? (
            <div className="bg-white border border-slate-200 rounded-lg p-8 text-center">
              <p className="text-sm font-semibold text-slate-900">
                No hay suficientes registros válidos para ajustar el modelo
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Verifica la variable objetivo binaria seleccionada, el manejo de valores nulos o carga otro dataset desde la barra lateral.
              </p>
            </div>
          ) : (
            <>
              {activeTab === 'data' && (
                <TabDataExploration
                  rows={cleanedRows}
                  columns={effectiveColumns}
                  nullStrategy={nullStrategy}
                  onNullStrategyChange={setNullStrategy}
                  targetColumn={targetColumn}
                  onTargetColumnChange={handleTargetColumnChange}
                  positiveValue={positiveValue}
                  onPositiveValueChange={setPositiveValue}
                  selectedPredictors={selectedPredictors}
                  onTogglePredictor={handleTogglePredictor}
                  onToggleColumnType={handleToggleColumnType}
                  encodedFeatures={encodedFeatures}
                  excludedEncodedFeatures={excludedEncodedFeatures}
                  onToggleEncodedFeature={handleToggleEncodedFeature}
                  preparedRows={preparedRows}
                  partition={activePartition}
                  trainRatio={trainRatio}
                  onTrainRatioChange={setTrainRatio}
                  undersampling={undersampling}
                  onUndersamplingChange={setUndersampling}
                  seed={seed}
                  onSeedChange={setSeed}
                />
              )}

              {activeTab === 'model' && (
                <TabModelOdds
                  model={activeModel}
                  allActiveFeatures={allActiveFeatures}
                  encodedFeatures={encodedFeatures}
                  stepwiseSteps={stepwiseSteps}
                  isStepwiseApplied={stepwiseFeatures !== null}
                  onRunStepwise={handleRunStepwise}
                  onResetStepwise={handleResetStepwise}
                  cutoff={cutoff}
                />
              )}

              {activeTab === 'evaluation' && (
                <TabEvaluationCurves
                  cutoff={cutoff}
                  onCutoffChange={setCutoff}
                  trainPredictions={trainPredictions}
                  testPredictions={testPredictions}
                  validationPredictions={validationPredictions}
                  undersamplingActive={undersampling}
                  comparison={comparison}
                />
              )}

              {activeTab === 'optimizer' && (
                <TabFinancialOptimizer
                  trainPredictions={trainPredictions}
                  testPredictions={testPredictions}
                  cutoff={cutoff}
                  onApplyOptimalCutoff={setCutoff}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
