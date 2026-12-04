export type ColumnType = 'numeric' | 'categorical';

export type NullHandlingStrategy = 'drop' | 'impute' | 'keep_category';

export interface ColumnMeta {
  name: string;
  type: ColumnType;
  nullCount: number;
  uniqueCount: number;
  uniqueValues: (string | number)[];
  isBinaryEligible: boolean;
  min?: number;
  max?: number;
  mean?: number;
}

export type RawRow = Record<string, string | number | null | undefined>;

export interface DatasetState {
  id: string;
  name: string;
  sourceLabel: string;
  rows: RawRow[];
  columns: ColumnMeta[];
}

export interface EncodedFeature {
  name: string;
  sourceColumn: string;
  isDummy: boolean;
  dummyLevel?: string;
  referenceLevel?: string;
  included: boolean;
  collinearWith?: string;
  isConstant?: boolean;
  mean: number;
  std: number;
  min: number;
  max: number;
}

export interface PreparedRow {
  rowIndex: number;
  y: number; // 0 or 1
  features: Record<string, number>;
  raw: RawRow;
}

export interface PartitionSummaryRow {
  split: 'Entrenamiento (Train)' | 'Validación (Validation)' | 'Prueba (Test)' | 'Total Dataset';
  count0: number;
  count1: number;
  total: number;
  pct0: number;
  pct1: number;
  oddBase: number;
}

export interface PartitionResult {
  train: PreparedRow[];
  validation: PreparedRow[];
  test: PreparedRow[];
  summary: PartitionSummaryRow[];
  undersamplingActive: boolean;
}

export interface CoefficientRow {
  name: string;
  isIntercept: boolean;
  beta: number;
  se: number;
  zStat: number;
  pValue: number;
  oddsRatio: number;
  oddFinal: number;
  probOneStep: number;
}

export interface LogitModelResult {
  features: string[];
  coefficients: CoefficientRow[];
  nullDeviance: number;
  residualDeviance: number;
  aic: number;
  pseudoR2: number;
  logLikelihood: number;
  iterations: number;
  converged: boolean;
  oddBase: number;
  nObs: number;
  posCount: number;
  negCount: number;
  warning?: string;
}

export interface StepwiseLogEntry {
  step: number;
  action: 'Inicio' | 'Eliminar' | 'Agregar' | 'Final';
  variable: string;
  aic: number;
  deltaAic: number;
  activeCount: number;
}

export interface StepwiseResult {
  selectedFeatures: string[];
  steps: StepwiseLogEntry[];
  model: LogitModelResult;
}

export interface ConfusionMatrixMetrics {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  total: number;
  accuracy: number;
  recall: number; // TPR / Sensibilidad
  specificity: number; // TNR / Especificidad
  precision: number; // PPV
  f1: number;
  fpr: number;
  rpp: number; // Rate of Positive Predictions
}

export interface CurvePoint {
  cutoff: number;
  tpr: number;
  fpr: number;
  rpp: number;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  accuracy: number;
}

export interface EvaluationCurves {
  rocPoints: CurvePoint[];
  auc: number;
  prAuc: number;
}

export interface FinancialPoint {
  cutoff: number;
  wins: number;
  precision: number;
  recall: number;
  rpp: number;
  tp: number;
  fp: number;
}

export interface FinancialOptimizationResult {
  points: FinancialPoint[];
  optimalPoint: FinancialPoint;
  prevalence: number;
}
