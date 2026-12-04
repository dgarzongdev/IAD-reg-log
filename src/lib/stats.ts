import {
  ColumnMeta,
  ConfusionMatrixMetrics,
  CurvePoint,
  EncodedFeature,
  EvaluationCurves,
  FinancialOptimizationResult,
  FinancialPoint,
  LogitModelResult,
  PartitionResult,
  PartitionSummaryRow,
  PreparedRow,
  RawRow,
  StepwiseLogEntry,
  StepwiseResult,
} from '../types/logit';
import { createSeededRng, seededShuffle } from './prng';

/**
 * Standard Normal CDF via Abramowitz & Stegun / complementary error function approximation.
 */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? r : 2 - r;
}

export function normalCdf(x: number): number {
  return 0.5 * erfc(-x / Math.SQRT2);
}

export function twoTailedPValue(z: number): number {
  if (!Number.isFinite(z)) return 1;
  const p = 2 * (1 - normalCdf(Math.abs(z)));
  return Math.max(0, Math.min(1, p));
}

export function sigmoid(eta: number): number {
  if (eta > 30) return 1 - 1e-13;
  if (eta < -30) return 1e-13;
  return 1 / (1 + Math.exp(-eta));
}

/**
 * Encode selected predictors (with dummyVars-style K-1 encoding for categorical columns)
 * and map target column to {0, 1}.
 */
export function buildEncodedDataset(params: {
  rows: RawRow[];
  columns: ColumnMeta[];
  targetColumn: string;
  positiveValue: string;
  selectedPredictors: string[];
  excludedEncodedFeatures?: Set<string>;
}): {
  preparedRows: PreparedRow[];
  encodedFeatures: EncodedFeature[];
} {
  const { rows, columns, targetColumn, positiveValue, selectedPredictors, excludedEncodedFeatures } = params;
  const colMap = new Map(columns.map((c) => [c.name, c]));

  // Determine dummy levels for categorical predictors
  const categoricalLevels = new Map<string, string[]>();
  for (const pred of selectedPredictors) {
    const meta = colMap.get(pred);
    if (meta && meta.type === 'categorical') {
      const levelsSet = new Set<string>();
      for (const r of rows) {
        const v = r[pred];
        if (v !== null && v !== undefined && String(v).trim() !== '') {
          levelsSet.add(String(v).trim());
        }
      }
      const sorted = Array.from(levelsSet).sort((a, b) =>
        a.localeCompare(b, 'es', { numeric: true })
      );
      categoricalLevels.set(pred, sorted);
    }
  }

  // Build prepared rows
  const preparedRows: PreparedRow[] = [];
  const featureValues = new Map<string, number[]>();

  const featureDescriptors: Array<{
    name: string;
    sourceColumn: string;
    isDummy: boolean;
    dummyLevel?: string;
    referenceLevel?: string;
  }> = [];

  for (const pred of selectedPredictors) {
    const meta = colMap.get(pred);
    if (!meta) continue;
    if (meta.type === 'numeric') {
      featureDescriptors.push({
        name: pred,
        sourceColumn: pred,
        isDummy: false,
      });
    } else {
      const levels = categoricalLevels.get(pred) ?? [];
      if (levels.length >= 2) {
        const ref = levels[0];
        for (let i = 1; i < levels.length; i++) {
          const lvl = levels[i];
          featureDescriptors.push({
            name: `${pred}_${lvl}`,
            sourceColumn: pred,
            isDummy: true,
            dummyLevel: lvl,
            referenceLevel: ref,
          });
        }
      }
    }
  }

  featureDescriptors.forEach((fd) => featureValues.set(fd.name, []));

  for (let idx = 0; idx < rows.length; idx++) {
    const r = rows[idx];
    const rawTarget = r[targetColumn];
    if (rawTarget === null || rawTarget === undefined) continue;
    const y = String(rawTarget).trim() === positiveValue ? 1 : 0;

    const features: Record<string, number> = {};
    let valid = true;

    for (const fd of featureDescriptors) {
      const rawVal = r[fd.sourceColumn];
      if (rawVal === null || rawVal === undefined) {
        valid = false;
        break;
      }
      let numVal = 0;
      if (fd.isDummy) {
        numVal = String(rawVal).trim() === fd.dummyLevel ? 1 : 0;
      } else {
        numVal = typeof rawVal === 'number' ? rawVal : Number(String(rawVal).replace(',', '.'));
        if (!Number.isFinite(numVal)) {
          valid = false;
          break;
        }
      }
      features[fd.name] = numVal;
    }

    if (valid) {
      preparedRows.push({ rowIndex: idx, y, features, raw: r });
      for (const fd of featureDescriptors) {
        featureValues.get(fd.name)!.push(features[fd.name]);
      }
    }
  }

  // Compute summary stats and detect constant or highly collinear features
  const encodedFeatures: EncodedFeature[] = featureDescriptors.map((fd) => {
    const vals = featureValues.get(fd.name) ?? [];
    const n = vals.length;
    const mean = n > 0 ? vals.reduce((a, b) => a + b, 0) / n : 0;
    const variance = n > 1 ? vals.reduce((a, b) => a + (b - mean) ** 2, 0) / n : 0;
    const std = Math.sqrt(variance);
    const min = n > 0 ? Math.min(...vals) : 0;
    const max = n > 0 ? Math.max(...vals) : 0;
    const isConstant = std < 1e-10;
    return {
      ...fd,
      included: excludedEncodedFeatures ? !excludedEncodedFeatures.has(fd.name) : !isConstant,
      isConstant,
      mean,
      std,
      min,
      max,
    };
  });

  // Flag pairwise collinearity (|r| > 0.92)
  for (let i = 0; i < encodedFeatures.length; i++) {
    if (encodedFeatures[i].isConstant) continue;
    const valsI = featureValues.get(encodedFeatures[i].name)!;
    for (let j = 0; j < i; j++) {
      if (encodedFeatures[j].isConstant) continue;
      const valsJ = featureValues.get(encodedFeatures[j].name)!;
      let cov = 0;
      const n = valsI.length;
      for (let k = 0; k < n; k++) {
        cov += (valsI[k] - encodedFeatures[i].mean) * (valsJ[k] - encodedFeatures[j].mean);
      }
      const r = cov / (n * encodedFeatures[i].std * encodedFeatures[j].std);
      if (Math.abs(r) > 0.92) {
        encodedFeatures[i].collinearWith = encodedFeatures[j].name;
        break;
      }
    }
  }

  return { preparedRows, encodedFeatures };
}

function summarizeSplit(
  split: PartitionSummaryRow['split'],
  rows: PreparedRow[]
): PartitionSummaryRow {
  let count0 = 0;
  let count1 = 0;
  for (const r of rows) {
    if (r.y === 1) count1++;
    else count0++;
  }
  const total = count0 + count1;
  const pct0 = total > 0 ? (count0 / total) * 100 : 0;
  const pct1 = total > 0 ? (count1 / total) * 100 : 0;
  const oddBase = count0 > 0 ? count1 / count0 : count1 > 0 ? 1 : 0;
  return { split, count0, count1, total, pct0, pct1, oddBase };
}

/**
 * Partition dataset either via standard stratified Train/Test split
 * OR via the Undersampling scheme:
 * - Separate 0s and 1s
 * - Reserve 20% of each group for Test
 * - Split remaining minority class 50%/50% between Train and Validation
 * - Sample equal number from remaining majority class so Train is strictly 50%/50%
 * - Remaining majority class goes to Validation
 */
export function partitionDataset(params: {
  rows: PreparedRow[];
  seed: number;
  trainRatio: number; // e.g., 0.75
  undersampling: boolean;
}): PartitionResult {
  const { rows, seed, trainRatio, undersampling } = params;
  const rng = createSeededRng(seed);

  const zeros = seededShuffle(
    rows.filter((r) => r.y === 0),
    rng
  );
  const ones = seededShuffle(
    rows.filter((r) => r.y === 1),
    rng
  );

  if (!undersampling) {
    const n0Train = Math.max(1, Math.min(zeros.length - 1, Math.round(zeros.length * trainRatio)));
    const n1Train = Math.max(1, Math.min(ones.length - 1, Math.round(ones.length * trainRatio)));

    const train = seededShuffle([...zeros.slice(0, n0Train), ...ones.slice(0, n1Train)], rng);
    const test = seededShuffle([...zeros.slice(n0Train), ...ones.slice(n1Train)], rng);

    return {
      train,
      validation: [],
      test,
      undersamplingActive: false,
      summary: [
        summarizeSplit('Entrenamiento (Train)', train),
        summarizeSplit('Prueba (Test)', test),
        summarizeSplit('Total Dataset', rows),
      ],
    };
  }

  // Undersampling scheme
  const n0Test = Math.max(1, Math.round(zeros.length * 0.2));
  const n1Test = Math.max(1, Math.round(ones.length * 0.2));

  const testZeros = zeros.slice(0, n0Test);
  const testOnes = ones.slice(0, n1Test);
  const remZeros = zeros.slice(n0Test);
  const remOnes = ones.slice(n1Test);

  const minorityIsOnes = remOnes.length <= remZeros.length;
  const remMinority = minorityIsOnes ? remOnes : remZeros;
  const remMajority = minorityIsOnes ? remZeros : remOnes;

  const halfMin = Math.max(1, Math.floor(remMinority.length * 0.5));
  const trainMinority = remMinority.slice(0, halfMin);
  const valMinority = remMinority.slice(halfMin);

  const majSampleCount = Math.min(remMajority.length, trainMinority.length);
  const trainMajority = remMajority.slice(0, majSampleCount);
  const valMajority = remMajority.slice(majSampleCount);

  const train = seededShuffle([...trainMinority, ...trainMajority], rng);
  const validation = seededShuffle([...valMinority, ...valMajority], rng);
  const test = seededShuffle([...testZeros, ...testOnes], rng);

  return {
    train,
    validation,
    test,
    undersamplingActive: true,
    summary: [
      summarizeSplit('Entrenamiento (Train)', train),
      summarizeSplit('Validación (Validation)', validation),
      summarizeSplit('Prueba (Test)', test),
      summarizeSplit('Total Dataset', rows),
    ],
  };
}

/**
 * Invert an (m x m) symmetric positive-definite / regularized matrix via Gauss-Jordan elimination.
 */
function invertMatrix(matrix: number[][]): number[][] | null {
  const n = matrix.length;
  const aug: number[][] = matrix.map((row, i) => {
    const ext = new Array(2 * n).fill(0);
    for (let j = 0; j < n; j++) ext[j] = row[j];
    ext[n + i] = 1;
    return ext;
  });

  for (let i = 0; i < n; i++) {
    let pivotRow = i;
    let maxVal = Math.abs(aug[i][i]);
    for (let r = i + 1; r < n; r++) {
      if (Math.abs(aug[r][i]) > maxVal) {
        maxVal = Math.abs(aug[r][i]);
        pivotRow = r;
      }
    }
    if (maxVal < 1e-13) return null;

    if (pivotRow !== i) {
      const tmp = aug[i];
      aug[i] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[i][i];
    for (let j = 0; j < 2 * n; j++) {
      aug[i][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const factor = aug[r][i];
      if (Math.abs(factor) < 1e-15) continue;
      for (let j = 0; j < 2 * n; j++) {
        aug[r][j] -= factor * aug[i][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const inv = invertMatrix(A);
  if (!inv) return null;
  const n = b.length;
  const x = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    let sum = 0;
    for (let j = 0; j < n; j++) {
      sum += inv[i][j] * b[j];
    }
    x[i] = sum;
  }
  return x;
}

/**
 * Fits Binomial Logistic Regression (Logit link) via IRLS / Newton-Raphson with
 * internal feature standardization + Jacobian covariance unscaling for rock-solid numerical stability.
 */
export function fitLogisticRegression(
  rows: PreparedRow[],
  featureNames: string[]
): LogitModelResult {
  const n = rows.length;
  let posCount = 0;
  for (const r of rows) {
    if (r.y === 1) posCount++;
  }
  const negCount = n - posCount;
  const oddBase = negCount > 0 ? posCount / negCount : 1;

  if (n < 2 || posCount === 0 || negCount === 0) {
    return {
      features: featureNames,
      coefficients: [
        {
          name: '(Intercepto)',
          isIntercept: true,
          beta: 0,
          se: 0,
          zStat: 0,
          pValue: 1,
          oddsRatio: 1,
          oddFinal: oddBase,
          probOneStep: oddBase / (1 + oddBase),
        },
      ],
      nullDeviance: 0,
      residualDeviance: 0,
      aic: 2,
      pseudoR2: 0,
      logLikelihood: 0,
      iterations: 0,
      converged: false,
      oddBase,
      nObs: n,
      posCount,
      negCount,
      warning: 'Se requieren observaciones de ambas clases (0 y 1) para ajustar el modelo.',
    };
  }

  const pBar = Math.max(1e-12, Math.min(1 - 1e-12, posCount / n));
  const nullLogLik = posCount * Math.log(pBar) + negCount * Math.log(1 - pBar);
  const nullDeviance = -2 * nullLogLik;

  // Filter out strictly constant features internally if any slipped through
  const validFeatures: string[] = [];
  const means: number[] = [];
  const stds: number[] = [];

  for (const fname of featureNames) {
    let sum = 0;
    for (let i = 0; i < n; i++) sum += rows[i].features[fname] ?? 0;
    const mean = sum / n;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const d = (rows[i].features[fname] ?? 0) - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / n);
    if (std > 1e-10) {
      validFeatures.push(fname);
      means.push(mean);
      stds.push(std);
    }
  }

  const p = validFeatures.length;
  const k = p + 1;

  // Build standardized design matrix Z (n x k)
  const Z: number[][] = new Array(n);
  const y = new Array<number>(n);
  for (let i = 0; i < n; i++) {
    y[i] = rows[i].y;
    const rowZ = new Array<number>(k);
    rowZ[0] = 1;
    for (let j = 0; j < p; j++) {
      rowZ[j + 1] = ((rows[i].features[validFeatures[j]] ?? 0) - means[j]) / stds[j];
    }
    Z[i] = rowZ;
  }

  const gamma = new Array<number>(k).fill(0);
  gamma[0] = Math.log(pBar / (1 - pBar));

  const computeLogLik = (gVec: number[]): { ll: number; probs: number[] } => {
    let ll = 0;
    const probs = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      let eta = 0;
      const zi = Z[i];
      for (let j = 0; j < k; j++) eta += zi[j] * gVec[j];
      const pi = Math.max(1e-12, Math.min(1 - 1e-12, sigmoid(eta)));
      probs[i] = pi;
      ll += y[i] === 1 ? Math.log(pi) : Math.log(1 - pi);
    }
    return { ll, probs };
  };

  let { ll: currentLl, probs } = computeLogLik(gamma);
  let converged = false;
  let iterations = 0;
  let damping = 1e-9;

  for (let iter = 1; iter <= 50; iter++) {
    iterations = iter;
    const grad = new Array<number>(k).fill(0);
    const H: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));

    for (let i = 0; i < n; i++) {
      const pi = probs[i];
      const wi = Math.max(1e-10, pi * (1 - pi));
      const diff = y[i] - pi;
      const zi = Z[i];
      for (let a = 0; a < k; a++) {
        grad[a] += zi[a] * diff;
        const wza = wi * zi[a];
        for (let b = a; b < k; b++) {
          H[a][b] += wza * zi[b];
        }
      }
    }

    for (let a = 0; a < k; a++) {
      for (let b = 0; b < a; b++) H[a][b] = H[b][a];
      H[a][a] += damping;
    }

    let delta = solveLinearSystem(H, grad);
    if (!delta) {
      damping = Math.max(damping * 100, 1e-4);
      for (let a = 0; a < k; a++) H[a][a] += damping;
      delta = solveLinearSystem(H, grad);
      if (!delta) break;
    }

    // Backtracking line search
    let step = 1.0;
    let improved = false;
    let nextGamma = [...gamma];
    let nextState = { ll: currentLl, probs };

    for (let ls = 0; ls < 12; ls++) {
      nextGamma = gamma.map((v, idx) => v + step * delta![idx]);
      const candidate = computeLogLik(nextGamma);
      if (candidate.ll >= currentLl - 1e-9) {
        nextState = candidate;
        improved = true;
        break;
      }
      step *= 0.5;
    }

    if (!improved) {
      damping = Math.min(1e-2, damping * 10);
      continue;
    }

    let maxDelta = 0;
    for (let j = 0; j < k; j++) {
      gamma[j] = nextGamma[j];
      maxDelta = Math.max(maxDelta, Math.abs(step * delta[j]));
    }
    const llDiff = Math.abs(nextState.ll - currentLl);
    currentLl = nextState.ll;
    probs = nextState.probs;

    if (maxDelta < 1e-7 && llDiff < 1e-8) {
      converged = true;
      break;
    }
  }

  // Final Fisher Information Matrix in standardized space for Covariance
  const infoStd: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  for (let i = 0; i < n; i++) {
    const wi = Math.max(1e-10, probs[i] * (1 - probs[i]));
    const zi = Z[i];
    for (let a = 0; a < k; a++) {
      for (let b = a; b < k; b++) {
        infoStd[a][b] += wi * zi[a] * zi[b];
      }
    }
  }
  for (let a = 0; a < k; a++) {
    for (let b = 0; b < a; b++) infoStd[a][b] = infoStd[b][a];
    infoStd[a][a] += 1e-9;
  }

  const covStd = invertMatrix(infoStd) ?? Array.from({ length: k }, () => new Array<number>(k).fill(0));

  // Unscale coefficients: beta = A * gamma
  // A[0] = [1, -mu_1/s_1, ..., -mu_p/s_p], A[j] = [0, ..., 1/s_j, ..., 0]
  const A: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  A[0][0] = 1;
  for (let j = 0; j < p; j++) {
    A[0][j + 1] = -means[j] / stds[j];
    A[j + 1][j + 1] = 1 / stds[j];
  }

  const beta = new Array<number>(k).fill(0);
  for (let i = 0; i < k; i++) {
    let sum = 0;
    for (let j = 0; j < k; j++) sum += A[i][j] * gamma[j];
    beta[i] = sum;
  }

  // Cov(beta) = A * covStd * A^T (we only need diagonal variances!)
  const se = new Array<number>(k).fill(0);
  for (let i = 0; i < k; i++) {
    let v = 0;
    for (let a = 0; a < k; a++) {
      if (A[i][a] === 0) continue;
      for (let b = 0; b < k; b++) {
        if (A[i][b] === 0) continue;
        v += A[i][a] * covStd[a][b] * A[i][b];
      }
    }
    se[i] = Math.sqrt(Math.max(1e-16, v));
  }

  const residualDeviance = -2 * currentLl;
  const aic = residualDeviance + 2 * k;
  const pseudoR2 = nullDeviance > 0 ? Math.max(0, 1 - residualDeviance / nullDeviance) : 0;

  const coefficients = [
    {
      name: '(Intercepto)',
      isIntercept: true,
      beta: beta[0],
      se: se[0],
      zStat: beta[0] / se[0],
      pValue: twoTailedPValue(beta[0] / se[0]),
      oddsRatio: Math.exp(Math.max(-30, Math.min(30, beta[0]))),
      oddFinal: oddBase * Math.exp(Math.max(-30, Math.min(30, beta[0]))),
      probOneStep:
        (oddBase * Math.exp(Math.max(-30, Math.min(30, beta[0])))) /
        (1 + oddBase * Math.exp(Math.max(-30, Math.min(30, beta[0])))),
    },
    ...validFeatures.map((fname, idx) => {
      const bVal = beta[idx + 1];
      const seVal = se[idx + 1];
      const z = bVal / seVal;
      const or = Math.exp(Math.max(-30, Math.min(30, bVal)));
      const oddFin = oddBase * or;
      return {
        name: fname,
        isIntercept: false,
        beta: bVal,
        se: seVal,
        zStat: z,
        pValue: twoTailedPValue(z),
        oddsRatio: or,
        oddFinal: oddFin,
        probOneStep: oddFin / (1 + oddFin),
      };
    }),
  ];

  // Detect extreme quasi-separation warning
  const hasHugeSe = coefficients.some((c) => !c.isIntercept && c.se > 50);

  return {
    features: validFeatures,
    coefficients,
    nullDeviance,
    residualDeviance,
    aic,
    pseudoR2,
    logLikelihood: currentLl,
    iterations,
    converged,
    oddBase,
    nObs: n,
    posCount,
    negCount,
    warning: hasHugeSe
      ? 'Advertencia: Posible separación casi-perfecta en alguna variable (errores estándar elevados en muestra pequeña).'
      : undefined,
  };
}

/**
 * Bidirectional Stepwise Selection ("both") minimizing AIC.
 */
export function runStepwiseSelection(
  rows: PreparedRow[],
  candidateFeatures: string[]
): StepwiseResult {
  let active = [...candidateFeatures];
  let currentModel = fitLogisticRegression(rows, active);
  const steps: StepwiseLogEntry[] = [
    {
      step: 0,
      action: 'Inicio',
      variable: `Modelo completo (${active.length} variables)`,
      aic: currentModel.aic,
      deltaAic: 0,
      activeCount: active.length,
    },
  ];

  const maxSteps = Math.max(10, candidateFeatures.length * 2 + 2);

  for (let s = 1; s <= maxSteps; s++) {
    let bestAction: 'Eliminar' | 'Agregar' | null = null;
    let bestVar = '';
    let bestAic = currentModel.aic;
    let bestSet = active;
    let bestModel = currentModel;

    // Backward candidates (drop 1)
    if (active.length > 1) {
      for (const f of active) {
        const subset = active.filter((x) => x !== f);
        const m = fitLogisticRegression(rows, subset);
        if (m.aic < bestAic - 1e-5) {
          bestAic = m.aic;
          bestAction = 'Eliminar';
          bestVar = f;
          bestSet = subset;
          bestModel = m;
        }
      }
    }

    // Forward candidates (add 1 back)
    const inactive = candidateFeatures.filter((x) => !active.includes(x));
    for (const f of inactive) {
      const subset = [...active, f];
      const m = fitLogisticRegression(rows, subset);
      if (m.aic < bestAic - 1e-5) {
        bestAic = m.aic;
        bestAction = 'Agregar';
        bestVar = f;
        bestSet = subset;
        bestModel = m;
      }
    }

    if (!bestAction) {
      steps.push({
        step: s,
        action: 'Final',
        variable: `Óptimo alcanzado (${active.length} variables)`,
        aic: currentModel.aic,
        deltaAic: 0,
        activeCount: active.length,
      });
      break;
    }

    const delta = bestAic - currentModel.aic;
    active = bestSet;
    currentModel = bestModel;
    steps.push({
      step: s,
      action: bestAction,
      variable: bestVar,
      aic: currentModel.aic,
      deltaAic: delta,
      activeCount: active.length,
    });
  }

  return {
    selectedFeatures: active,
    steps,
    model: currentModel,
  };
}

export function predictProbability(
  model: LogitModelResult,
  featureValues: Record<string, number>
): { eta: number; odds: number; probability: number } {
  let eta = 0;
  for (const coef of model.coefficients) {
    if (coef.isIntercept) {
      eta += coef.beta;
    } else {
      eta += coef.beta * (featureValues[coef.name] ?? 0);
    }
  }
  const odds = Math.exp(Math.max(-30, Math.min(30, eta)));
  const probability = sigmoid(eta);
  return { eta, odds, probability };
}

export function predictDataset(
  model: LogitModelResult,
  rows: PreparedRow[]
): Array<{ y: number; prob: number }> {
  return rows.map((r) => ({
    y: r.y,
    prob: predictProbability(model, r.features).probability,
  }));
}

export function computeConfusionMatrix(
  predictions: Array<{ y: number; prob: number }>,
  cutoff: number
): ConfusionMatrixMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (const p of predictions) {
    const pred = p.prob >= cutoff ? 1 : 0;
    if (pred === 1 && p.y === 1) tp++;
    else if (pred === 1 && p.y === 0) fp++;
    else if (pred === 0 && p.y === 0) tn++;
    else fn++;
  }

  const total = tp + fp + tn + fn;
  const accuracy = total > 0 ? (tp + tn) / total : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;
  const rpp = total > 0 ? (tp + fp) / total : 0;

  return {
    tp,
    fp,
    tn,
    fn,
    total,
    accuracy,
    recall,
    specificity,
    precision,
    f1,
    fpr,
    rpp,
  };
}

/**
 * Generates ROC, Gain/Lift, and Precision-Recall curves across cutoffs + trapezoidal AUC.
 */
export function computeEvaluationCurves(
  predictions: Array<{ y: number; prob: number }>
): EvaluationCurves {
  const cutoffs: number[] = [];
  for (let c = 100; c >= 0; c--) {
    cutoffs.push(c / 100);
  }

  const rocPoints: CurvePoint[] = cutoffs.map((cutoff) => {
    const m = computeConfusionMatrix(predictions, cutoff === 1 ? 1.0001 : cutoff);
    return {
      cutoff,
      tpr: m.recall,
      fpr: m.fpr,
      rpp: m.rpp,
      precision: m.tp + m.fp === 0 ? 1 : m.precision,
      recall: m.recall,
      specificity: m.specificity,
      f1: m.f1,
      accuracy: m.accuracy,
    };
  });

  // Sort by FPR ascending (then TPR ascending) for trapezoidal ROC-AUC
  const sortedRoc = [...rocPoints].sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
  let auc = 0;
  for (let i = 1; i < sortedRoc.length; i++) {
    const dx = sortedRoc[i].fpr - sortedRoc[i - 1].fpr;
    const avgY = 0.5 * (sortedRoc[i].tpr + sortedRoc[i - 1].tpr);
    auc += dx * avgY;
  }

  // PR-AUC
  const sortedPr = [...rocPoints].sort((a, b) => a.recall - b.recall || b.precision - a.precision);
  let prAuc = 0;
  for (let i = 1; i < sortedPr.length; i++) {
    const dx = sortedPr[i].recall - sortedPr[i - 1].recall;
    const avgP = 0.5 * (sortedPr[i].precision + sortedPr[i - 1].precision);
    prAuc += dx * avgP;
  }

  return {
    rocPoints,
    auc: Math.max(0, Math.min(1, auc)),
    prAuc: Math.max(0, Math.min(1, prAuc)),
  };
}

/**
 * Financial Gain Optimizer:
 * Ganancia (Wins) = P(Y=1) * Recall * (Beneficio - Costo / Precision)
 */
export function computeFinancialOptimization(
  predictions: Array<{ y: number; prob: number }>,
  beneficio: number,
  costo: number
): FinancialOptimizationResult {
  const total = predictions.length;
  const posCount = predictions.reduce((acc, p) => acc + (p.y === 1 ? 1 : 0), 0);
  const prevalence = total > 0 ? posCount / total : 0;

  const points: FinancialPoint[] = [];
  for (let c = 1; c <= 99; c++) {
    const cutoff = c / 100;
    const cm = computeConfusionMatrix(predictions, cutoff);

    let wins = 0;
    if (cm.tp > 0 && cm.precision > 0) {
      wins = prevalence * cm.recall * (beneficio - costo / cm.precision);
    } else if (cm.fp > 0) {
      // Zero true positives, only false positives incurring intervention cost
      wins = -cm.rpp * costo;
    } else {
      wins = 0;
    }

    points.push({
      cutoff,
      wins,
      precision: cm.precision,
      recall: cm.recall,
      rpp: cm.rpp,
      tp: cm.tp,
      fp: cm.fp,
    });
  }

  let optimalPoint = points[0];
  for (const pt of points) {
    if (pt.wins > optimalPoint.wins) {
      optimalPoint = pt;
    }
  }

  return {
    points,
    optimalPoint,
    prevalence,
  };
}
