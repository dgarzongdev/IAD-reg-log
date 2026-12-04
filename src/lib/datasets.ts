import * as XLSX from 'xlsx';
import { ColumnMeta, ColumnType, NullHandlingStrategy, RawRow } from '../types/logit';
import { createSeededRng, randomNormal } from './prng';

export const BASE_FINANCIAL_ROWS: RawRow[] = [
  { edad: 30, saldo: 1787, satisfecho: 1 },
  { edad: 33, saldo: 4108, satisfecho: 0 },
  { edad: 35, saldo: 1350, satisfecho: 1 },
  { edad: 30, saldo: 1476, satisfecho: 1 },
  { edad: 59, saldo: 0, satisfecho: 1 },
  { edad: 35, saldo: 747, satisfecho: 1 },
  { edad: 36, saldo: 307, satisfecho: 0 },
  { edad: 39, saldo: 147, satisfecho: 1 },
  { edad: 41, saldo: 221, satisfecho: 0 },
  { edad: 43, saldo: -88, satisfecho: 0 },
  { edad: 39, saldo: 3374, satisfecho: 1 },
  { edad: 43, saldo: 264, satisfecho: 0 },
];

function sigmoid(z: number): number {
  if (z > 30) return 1 - 1e-13;
  if (z < -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

/**
 * Calibrate intercept beta0 via bisection so average sigmoid(beta0 + eta_i) matches targetRate.
 */
function calibrateIntercept(etas: number[], targetRate: number): number {
  let low = -15;
  let high = 15;
  for (let iter = 0; iter < 40; iter++) {
    const mid = 0.5 * (low + high);
    let sumProb = 0;
    for (let i = 0; i < etas.length; i++) {
      sumProb += sigmoid(mid + etas[i]);
    }
    const meanProb = sumProb / Math.max(1, etas.length);
    if (meanProb < targetRate) {
      low = mid;
    } else {
      high = mid;
    }
  }
  return 0.5 * (low + high);
}

/**
 * Generates expanded Financial Satisfaction dataset preserving the 12 exact base rows
 * and sampling additional N - 12 observations from a coherent logistic pattern.
 */
export function generateFinancialExpandedDataset(totalN: number, seed = 1545867): RawRow[] {
  if (totalN <= 12) {
    return BASE_FINANCIAL_ROWS.map((r) => ({ ...r }));
  }
  const rng = createSeededRng(seed);
  const rows: RawRow[] = BASE_FINANCIAL_ROWS.map((r) => ({ ...r }));

  // Logistic relation coherent with base sample: slightly higher satisfaction with younger/mid age or moderate saldo, calibrated around ~58% positive
  const extraCount = totalN - BASE_FINANCIAL_ROWS.length;
  for (let i = 0; i < extraCount; i++) {
    const edad = Math.round(Math.max(22, Math.min(68, randomNormal(rng, 38.5, 7.5))));
    const saldoRaw = Math.round(randomNormal(rng, 1150, 1250));
    const saldo = Math.max(-250, Math.min(5500, saldoRaw));
    const eta = 1.65 - 0.042 * edad + 0.00028 * saldo;
    const p = sigmoid(eta);
    const satisfecho = rng() < p ? 1 : 0;
    rows.push({ edad, saldo, satisfecho });
  }
  return rows;
}

/**
 * Enterprise Portfolio / Delays dataset ("Riesgo de Cartera / Retrasos").
 */
export function generatePortfolioDelaysDataset(
  n = 500,
  positiveRate = 0.20,
  seed = 24029114
): RawRow[] {
  const rng = createSeededRng(seed);
  const clampedRate = Math.max(0.05, Math.min(0.5, positiveRate));
  const rawFeatures: Array<{
    IGUAL_DUENO: number;
    anos_direccion_actual: number;
    porc_pasivo_venta_anual: number;
    cartera_actual_insumos_A: number;
    cartera_actual_insumos_B: number;
    VENTAS_MENS_PROMEDIO: number;
    TIPO_ips: string;
    etaNoIntercept: number;
  }> = [];

  for (let i = 0; i < n; i++) {
    const IGUAL_DUENO = Number(Math.max(0.5, Math.min(28, 1.5 + rng() * 16 + randomNormal(rng, 0, 2.5))).toFixed(1));
    const anos_direccion_actual = Number(
      Math.max(0.5, Math.min(24, 1 + rng() * 14 + randomNormal(rng, 0, 2))).toFixed(1)
    );
    const porc_pasivo_venta_anual = Number(
      Math.max(4, Math.min(130, 38 + randomNormal(rng, 0, 20))).toFixed(1)
    );
    const VENTAS_MENS_PROMEDIO = Math.round(
      Math.max(25, Math.exp(5.6 + randomNormal(rng, 0, 0.75)))
    );
    const cartera_actual_insumos_A = Math.round(
      Math.max(0, VENTAS_MENS_PROMEDIO * (0.18 + rng() * 0.65) + randomNormal(rng, 0, 35))
    );
    const cartera_actual_insumos_B = Math.round(
      Math.max(0, VENTAS_MENS_PROMEDIO * (0.1 + rng() * 0.45) + randomNormal(rng, 0, 25))
    );

    const rType = rng();
    let TIPO_ips = '1';
    if (rType > 0.85) TIPO_ips = '5';
    else if (rType > 0.65) TIPO_ips = '4';
    else if (rType > 0.42) TIPO_ips = '3';
    else if (rType > 0.20) TIPO_ips = '2';

    const tipoEffect: Record<string, number> = {
      '1': -0.35,
      '2': -0.1,
      '3': 0.25,
      '4': 0.55,
      '5': 0.85,
    };

    const etaNoIntercept =
      -0.14 * IGUAL_DUENO -
      0.09 * anos_direccion_actual +
      0.042 * porc_pasivo_venta_anual +
      0.0022 * cartera_actual_insumos_A +
      0.0018 * cartera_actual_insumos_B -
      0.0012 * VENTAS_MENS_PROMEDIO +
      (tipoEffect[TIPO_ips] ?? 0);

    rawFeatures.push({
      IGUAL_DUENO,
      anos_direccion_actual,
      porc_pasivo_venta_anual,
      cartera_actual_insumos_A,
      cartera_actual_insumos_B,
      VENTAS_MENS_PROMEDIO,
      TIPO_ips,
      etaNoIntercept,
    });
  }

  const beta0 = calibrateIntercept(
    rawFeatures.map((f) => f.etaNoIntercept),
    clampedRate
  );

  return rawFeatures.map((f) => {
    const prob = sigmoid(beta0 + f.etaNoIntercept);
    const retrasos = rng() < prob ? 1 : 0;
    return {
      IGUAL_DUENO: f.IGUAL_DUENO,
      anos_direccion_actual: f.anos_direccion_actual,
      porc_pasivo_venta_anual: f.porc_pasivo_venta_anual,
      cartera_actual_insumos_A: f.cartera_actual_insumos_A,
      cartera_actual_insumos_B: f.cartera_actual_insumos_B,
      VENTAS_MENS_PROMEDIO: f.VENTAS_MENS_PROMEDIO,
      TIPO_ips: f.TIPO_ips,
      retrasos,
    };
  });
}

/**
 * Custom synthetic logistic dataset generator.
 */
export function generateCustomSyntheticDataset(params: {
  n: number;
  numPredictors: number;
  positiveRate: number;
  noiseLevel: number;
  includeCategorical: boolean;
  seed: number;
}): RawRow[] {
  const { n, numPredictors, positiveRate, noiseLevel, includeCategorical, seed } = params;
  const rng = createSeededRng(seed);
  const clampedRate = Math.max(0.05, Math.min(0.5, positiveRate));
  const numericCount = includeCategorical ? Math.max(1, numPredictors - 1) : numPredictors;

  // True slopes alternating signs and decreasing magnitudes
  const slopes: number[] = [];
  for (let j = 0; j < numericCount; j++) {
    const sign = j % 2 === 0 ? 1 : -1;
    const mag = 0.65 + (0.9 * (numericCount - j)) / numericCount;
    slopes.push(sign * mag);
  }

  const segments = ['A', 'B', 'C'];
  const segEffects: Record<string, number> = { A: -0.4, B: 0.25, C: 0.75 };

  const tempRows: { row: RawRow; eta: number }[] = [];

  for (let i = 0; i < n; i++) {
    const row: RawRow = {};
    let eta = 0;
    for (let j = 0; j < numericCount; j++) {
      const val = Number((randomNormal(rng, 0, 1) * (1 + j * 0.25)).toFixed(3));
      row[`X${j + 1}`] = val;
      eta += slopes[j] * val;
    }
    if (includeCategorical) {
      const seg = segments[Math.floor(rng() * segments.length)];
      row['segmento'] = seg;
      eta += segEffects[seg];
    }
    eta += randomNormal(rng, 0, Math.max(0.05, noiseLevel));
    tempRows.push({ row, eta });
  }

  const beta0 = calibrateIntercept(
    tempRows.map((t) => t.eta),
    clampedRate
  );

  return tempRows.map((t) => ({
    ...t.row,
    objetivo: rng() < sigmoid(beta0 + t.eta) ? 1 : 0,
  }));
}

function isMissingValue(v: unknown): boolean {
  if (v === null || v === undefined) return true;
  if (typeof v === 'number') return !Number.isFinite(v);
  const s = String(v).trim();
  return s === '' || s.toLowerCase() === 'na' || s.toLowerCase() === 'nan' || s.toLowerCase() === 'null';
}

function parseNumericCandidate(v: unknown): number | null {
  if (typeof v === 'number') return Number.isFinite(v) ? v : null;
  const s = String(v).trim().replace(',', '.');
  if (!s) return null;
  const num = Number(s);
  return Number.isFinite(num) ? num : null;
}

export function analyzeColumns(
  rows: RawRow[],
  typeOverrides?: Record<string, ColumnType>
): ColumnMeta[] {
  if (rows.length === 0) return [];
  const colSet = new Set<string>();
  for (const r of rows) {
    Object.keys(r).forEach((k) => colSet.add(k));
  }
  const colNames = Array.from(colSet);

  return colNames.map((name) => {
    let nullCount = 0;
    const nonNullValues: (string | number)[] = [];
    let allNumeric = true;
    let hasJsString = false;
    const numericVals: number[] = [];

    for (const r of rows) {
      const rawVal = r[name];
      if (isMissingValue(rawVal)) {
        nullCount++;
      } else {
        if (typeof rawVal === 'string') {
          hasJsString = true;
        }
        const parsed = parseNumericCandidate(rawVal);
        if (parsed === null) {
          allNumeric = false;
          nonNullValues.push(String(rawVal).trim());
        } else {
          numericVals.push(parsed);
          nonNullValues.push(parsed);
        }
      }
    }

    const uniqueSet = new Set(nonNullValues.map((v) => String(v)));
    const forcedCat =
      name.toLowerCase() === 'tipo_ips' ||
      (hasJsString && uniqueSet.size >= 2 && uniqueSet.size <= 12);

    const detectedType: ColumnType =
      allNumeric && numericVals.length > 0 && !forcedCat ? 'numeric' : 'categorical';
    const type: ColumnType = typeOverrides?.[name] ?? detectedType;

    const uniqueValues = Array.from(uniqueSet)
      .slice(0, 50)
      .map((s) => (type === 'numeric' ? Number(s) : s));

    const isBinaryEligible = uniqueSet.size === 2;

    let min: number | undefined;
    let max: number | undefined;
    let mean: number | undefined;
    if (type === 'numeric' && numericVals.length > 0) {
      min = Math.min(...numericVals);
      max = Math.max(...numericVals);
      mean = numericVals.reduce((acc, v) => acc + v, 0) / numericVals.length;
    }

    return {
      name,
      type,
      nullCount,
      uniqueCount: uniqueSet.size,
      uniqueValues,
      isBinaryEligible,
      min,
      max,
      mean,
    };
  });
}

export function normalizeRowsWithNullHandling(
  rows: RawRow[],
  columns: ColumnMeta[],
  strategy: NullHandlingStrategy,
  selectedColumns?: string[]
): RawRow[] {
  const activeCols = selectedColumns
    ? columns.filter((c) => selectedColumns.includes(c.name))
    : columns;

  // Compute imputation values (mean for numeric, mode for categorical)
  const imputeMap: Record<string, string | number> = {};
  for (const col of activeCols) {
    if (col.type === 'numeric') {
      imputeMap[col.name] = col.mean !== undefined ? Number(col.mean.toFixed(4)) : 0;
    } else {
      const counts = new Map<string, number>();
      for (const r of rows) {
        const v = r[col.name];
        if (!isMissingValue(v)) {
          const s = String(v).trim();
          counts.set(s, (counts.get(s) ?? 0) + 1);
        }
      }
      let mode = 'Sin_Dato';
      let best = -1;
      counts.forEach((cnt, key) => {
        if (cnt > best) {
          best = cnt;
          mode = key;
        }
      });
      imputeMap[col.name] = strategy === 'keep_category' ? 'Sin_Dato' : mode;
    }
  }

  const out: RawRow[] = [];
  for (const r of rows) {
    let hasMissing = false;
    const cleanRow: RawRow = { ...r };

    for (const col of columns) {
      const v = r[col.name];
      const missing = isMissingValue(v);
      if (missing) {
        if (activeCols.some((ac) => ac.name === col.name)) {
          hasMissing = true;
        }
        if (strategy !== 'drop') {
          cleanRow[col.name] = imputeMap[col.name] ?? null;
        } else {
          cleanRow[col.name] = null;
        }
      } else if (col.type === 'numeric') {
        cleanRow[col.name] = parseNumericCandidate(v);
      } else {
        cleanRow[col.name] = String(v).trim();
      }
    }

    if (strategy === 'drop' && hasMissing) {
      continue;
    }
    out.push(cleanRow);
  }
  return out;
}

/**
 * Parses .csv, .xlsx, or .xls File into RawRow[].
 */
export async function parseUploadedDatasetFile(file: File): Promise<RawRow[]> {
  const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
  if (ext === 'csv' || ext === 'txt') {
    const text = await file.text();
    return parseCsvText(text);
  }

  const buffer = await file.arrayBuffer();
  const workbook = XLSX.read(buffer, { type: 'array' });
  const firstSheetName = workbook.SheetNames[0];
  if (!firstSheetName) {
    throw new Error('El archivo no contiene hojas válidas.');
  }
  const sheet = workbook.Sheets[firstSheetName];
  const json = XLSX.utils.sheet_to_json<RawRow>(sheet, { defval: null });
  if (json.length === 0) {
    throw new Error('La hoja seleccionada está vacía.');
  }
  return json;
}

function parseCsvText(text: string): RawRow[] {
  const lines = text
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((l) => l.trim().length > 0);

  if (lines.length < 2) {
    throw new Error('El archivo CSV debe contener encabezados y al menos una fila de datos.');
  }

  // Auto-detect delimiter from header line
  const headerLine = lines[0];
  const candidates = [',', ';', '\t'];
  let delimiter = ',';
  let bestCount = -1;
  for (const d of candidates) {
    const count = headerLine.split(d).length;
    if (count > bestCount) {
      bestCount = count;
      delimiter = d;
    }
  }

  const splitLine = (line: string): string[] => {
    const result: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          current += '"';
          i++;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === delimiter && !inQuotes) {
        result.push(current.trim());
        current = '';
      } else {
        current += ch;
      }
    }
    result.push(current.trim());
    return result;
  };

  const headers = splitLine(headerLine).map((h, idx) => h || `col_${idx + 1}`);
  const rows: RawRow[] = [];

  for (let i = 1; i < lines.length; i++) {
    const cells = splitLine(lines[i]);
    const row: RawRow = {};
    for (let c = 0; c < headers.length; c++) {
      const raw = cells[c] ?? '';
      if (isMissingValue(raw)) {
        row[headers[c]] = null;
      } else {
        const num = parseNumericCandidate(raw);
        row[headers[c]] = num !== null && !/^0\d+/.test(raw) ? num : raw;
      }
    }
    rows.push(row);
  }
  return rows;
}
