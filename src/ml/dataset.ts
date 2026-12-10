import * as XLSX from 'xlsx';
import type { ColumnStats, RawCell, RawRow } from '../types/pace';

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleNormal(rng: () => number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(val: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, val));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    return 1 / (1 + Math.exp(-z));
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function generateClinicalDemoDataset(n = 600, seed = 202604): {
  rows: RawRow[];
  columns: string[];
} {
  const rng = createSeededRng(seed);
  const comorbiditiesPool = ['Ninguna', 'Hipertensión', 'Diabetes', 'Cardiopatía', 'EPOC'];
  const columns = [
    'edad',
    'imc',
    'proteina_c_reactiva',
    'biomarcador_inflamatorio',
    'dias_sin_control',
    'adherencia_previa',
    'comorbilidades',
    'riesgo_abandono',
  ];

  const rows: RawRow[] = [];

  for (let i = 0; i < n; i++) {
    const edad = Math.round(clamp(56 + 13.5 * sampleNormal(rng), 20, 92));
    const imcRaw = clamp(26.5 + 4.8 * sampleNormal(rng) + (rng() < 0.25 ? 3.8 : 0), 17.0, 46.5);
    const imc = Math.round(imcRaw * 10) / 10;

    // Right-skewed clinical biomarkers (realistic positive skewness > 1.4)
    const pcrRaw = clamp(Math.exp(1.05 + 0.85 * sampleNormal(rng)), 0.3, 95.0);
    const proteina_c_reactiva = Math.round(pcrRaw * 100) / 100;

    const bioRaw = clamp(Math.exp(2.75 + 0.72 * sampleNormal(rng)), 2.0, 180.0);
    const biomarcador_inflamatorio = Math.round(bioRaw * 10) / 10;

    const diasRaw = clamp(Math.round(Math.exp(3.15 + 0.82 * sampleNormal(rng))), 1, 320);
    const adherenciaRaw = clamp(Math.round(78 - (diasRaw / 25) + 14 * sampleNormal(rng)), 10, 100);

    // Comorbidity weighted by age
    const cRoll = rng() + (edad > 65 ? 0.16 : 0);
    let comorbilidades: string;
    if (cRoll < 0.34) comorbilidades = comorbiditiesPool[0];
    else if (cRoll < 0.62) comorbilidades = comorbiditiesPool[1];
    else if (cRoll < 0.82) comorbilidades = comorbiditiesPool[2];
    else if (cRoll < 0.94) comorbilidades = comorbiditiesPool[3];
    else comorbilidades = comorbiditiesPool[4];

    const comorbRisk =
      comorbilidades === 'Cardiopatía'
        ? 0.95
        : comorbilidades === 'EPOC'
          ? 0.85
          : comorbilidades === 'Diabetes'
            ? 0.55
            : comorbilidades === 'Hipertensión'
              ? 0.3
              : -0.25;

    // Realistic clinical risk score tuned for ~18% positive rate with non-linear clinical thresholds
    const nonLinearRisk =
      (proteina_c_reactiva > 10 && diasRaw > 45 ? 1.15 : 0) +
      (adherenciaRaw < 55 && edad > 60 ? 0.95 : 0);

    const logit =
      -2.25 +
      0.038 * (edad - 56) +
      0.075 * (imc - 27) +
      0.95 * (Math.log1p(proteina_c_reactiva) - 1.4) +
      0.75 * (Math.log1p(biomarcador_inflamatorio) - 2.8) +
      0.85 * (Math.log1p(diasRaw) - 3.2) +
      -0.068 * (adherenciaRaw - 72) +
      comorbRisk +
      nonLinearRisk +
      0.28 * sampleNormal(rng);

    const prob = sigmoid(logit);
    const riesgo_abandono = rng() < prob ? 1 : 0;

    // Inject realistic clinical missingness (~3-5% on select columns, never on target)
    const row: RawRow = {
      edad,
      imc: rng() < 0.035 ? null : imc,
      proteina_c_reactiva: rng() < 0.045 ? null : proteina_c_reactiva,
      biomarcador_inflamatorio: rng() < 0.04 ? null : biomarcador_inflamatorio,
      dias_sin_control: rng() < 0.02 ? null : diasRaw,
      adherencia_previa: rng() < 0.04 ? null : adherenciaRaw,
      comorbilidades: rng() < 0.03 ? null : comorbilidades,
      riesgo_abandono,
    };

    rows.push(row);
  }

  return { rows, columns };
}

export function isCellNull(val: RawCell): boolean {
  if (val === null || val === undefined) return true;
  if (typeof val === 'number') return Number.isNaN(val);
  if (typeof val === 'string') {
    const trimmed = val.trim().toLowerCase();
    return trimmed === '' || trimmed === 'null' || trimmed === 'na' || trimmed === 'n/a' || trimmed === 'nan';
  }
  return false;
}

export function toNumericOrNull(val: RawCell): number | null {
  if (isCellNull(val)) return null;
  if (typeof val === 'number') return Number.isFinite(val) ? val : null;
  if (typeof val === 'boolean') return val ? 1 : 0;
  if (typeof val === 'string') {
    const cleaned = val.trim().replace(',', '.');
    if (cleaned === '') return null;
    const num = Number(cleaned);
    return Number.isFinite(num) ? num : null;
  }
  return null;
}

export function parseSpreadsheetBuffer(buffer: ArrayBuffer, fileName: string): {
  rows: RawRow[];
  columns: string[];
} {
  const workbook = XLSX.read(buffer, { type: 'array' });
  const firstSheetName = workbook.SheetNames[0];
  if (!firstSheetName) {
    throw new Error(`El archivo "${fileName}" no contiene hojas válidas.`);
  }
  const sheet = workbook.Sheets[firstSheetName];
  const rawRows = XLSX.utils.sheet_to_json<RawRow>(sheet, { defval: null });
  if (rawRows.length === 0) {
    throw new Error(`El archivo "${fileName}" está vacío o no tiene encabezados.`);
  }
  const columnSet = new Set<string>();
  for (const row of rawRows) {
    for (const key of Object.keys(row)) {
      if (key.trim() !== '') {
        columnSet.add(key);
      }
    }
  }
  const columns = Array.from(columnSet);
  return { rows: rawRows, columns };
}

export function computeSkewness(values: number[], mean: number, stdDev: number): number {
  const n = values.length;
  if (n < 3 || stdDev === 0) return 0;
  let m3 = 0;
  for (let i = 0; i < n; i++) {
    const z = (values[i] - mean) / stdDev;
    m3 += z * z * z;
  }
  return (n / ((n - 1) * (n - 2))) * m3;
}

export function computeDescriptiveStats(rows: RawRow[], columns: string[]): ColumnStats[] {
  return columns.map((col) => {
    const nonNullValues: RawCell[] = [];
    let nullCount = 0;

    for (const row of rows) {
      const val = row[col];
      if (isCellNull(val)) {
        nullCount++;
      } else {
        nonNullValues.push(val);
      }
    }

    const numericValues: number[] = [];
    for (const v of nonNullValues) {
      const n = toNumericOrNull(v);
      if (n !== null) numericValues.push(n);
    }

    const isNumeric = nonNullValues.length > 0 && numericValues.length / nonNullValues.length >= 0.85;
    const uniqueValues = new Set(nonNullValues.map((v) => String(v).trim()));

    if (!isNumeric || numericValues.length === 0) {
      return {
        name: col,
        inferredType: 'categorical',
        count: rows.length,
        nullCount,
        nullPct: rows.length > 0 ? (nullCount / rows.length) * 100 : 0,
        uniqueCount: uniqueValues.size,
      };
    }

    const sorted = [...numericValues].sort((a, b) => a - b);
    const n = sorted.length;
    const sum = sorted.reduce((acc, x) => acc + x, 0);
    const mean = sum / n;
    const median = n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
    const variance = n > 1 ? sorted.reduce((acc, x) => acc + (x - mean) ** 2, 0) / (n - 1) : 0;
    const stdDev = Math.sqrt(variance);
    const skewness = computeSkewness(sorted, mean, stdDev);

    return {
      name: col,
      inferredType: 'numeric',
      count: rows.length,
      nullCount,
      nullPct: rows.length > 0 ? (nullCount / rows.length) * 100 : 0,
      uniqueCount: uniqueValues.size,
      mean,
      median,
      stdDev,
      min: sorted[0],
      max: sorted[n - 1],
      skewness,
    };
  });
}

export function detectBinaryTargetInfo(rows: RawRow[], targetColumn: string): {
  isValidBinary: boolean;
  positiveLabel: string;
  negativeLabel: string;
  positiveCount: number;
  negativeCount: number;
  validCount: number;
  positiveRate: number;
} {
  const counts = new Map<string, number>();
  for (const row of rows) {
    const val = row[targetColumn];
    if (isCellNull(val)) continue;
    const key = String(val).trim();
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }

  const keys = Array.from(counts.keys());
  if (keys.length === 0) {
    return {
      isValidBinary: false,
      positiveLabel: '1',
      negativeLabel: '0',
      positiveCount: 0,
      negativeCount: 0,
      validCount: 0,
      positiveRate: 0,
    };
  }

  if (keys.length !== 2) {
    // Allow single-class edge case or multi-class warning
    return {
      isValidBinary: keys.length === 2,
      positiveLabel: keys[1] ?? keys[0],
      negativeLabel: keys[0],
      positiveCount: keys.length >= 2 ? counts.get(keys[1]) ?? 0 : 0,
      negativeCount: counts.get(keys[0]) ?? 0,
      validCount: Array.from(counts.values()).reduce((a, b) => a + b, 0),
      positiveRate: 0,
    };
  }

  const posSynonyms = new Set(['1', 'true', 'si', 'sí', 'yes', 'positivo', 'positive', 'alto', 'high']);
  const negSynonyms = new Set(['0', 'false', 'no', 'negativo', 'negative', 'bajo', 'low']);

  let posKey = keys[1];
  let negKey = keys[0];

  const k0Low = keys[0].toLowerCase();
  const k1Low = keys[1].toLowerCase();

  if (posSynonyms.has(k0Low) || negSynonyms.has(k1Low)) {
    posKey = keys[0];
    negKey = keys[1];
  } else if (posSynonyms.has(k1Low) || negSynonyms.has(k0Low)) {
    posKey = keys[1];
    negKey = keys[0];
  } else {
    // Minority class is typically positive in clinical imbalance
    const c0 = counts.get(keys[0]) ?? 0;
    const c1 = counts.get(keys[1]) ?? 0;
    if (c0 < c1) {
      posKey = keys[0];
      negKey = keys[1];
    } else {
      posKey = keys[1];
      negKey = keys[0];
    }
  }

  const positiveCount = counts.get(posKey) ?? 0;
  const negativeCount = counts.get(negKey) ?? 0;
  const validCount = positiveCount + negativeCount;

  return {
    isValidBinary: true,
    positiveLabel: posKey,
    negativeLabel: negKey,
    positiveCount,
    negativeCount,
    validCount,
    positiveRate: validCount > 0 ? positiveCount / validCount : 0,
  };
}

export interface HistogramBin {
  label: string;
  count: number;
  rangeStart: number;
  rangeEnd: number;
}

export function computeHistogramBins(
  rows: RawRow[],
  column: string,
  applyLog1p: boolean,
  binCount = 12
): { bins: HistogramBin[]; skewness: number; canLogTransform: boolean } {
  const rawNums: number[] = [];
  for (const r of rows) {
    const n = toNumericOrNull(r[column]);
    if (n !== null) rawNums.push(n);
  }

  if (rawNums.length === 0) {
    return { bins: [], skewness: 0, canLogTransform: false };
  }

  const minRaw = Math.min(...rawNums);
  const canLogTransform = minRaw > -1;
  const values =
    applyLog1p && canLogTransform ? rawNums.map((v) => Math.log1p(v)) : rawNums;

  const minVal = Math.min(...values);
  const maxVal = Math.max(...values);
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const stdDev = Math.sqrt(
    values.length > 1
      ? values.reduce((a, b) => a + (b - mean) ** 2, 0) / (values.length - 1)
      : 0
  );
  const skewness = computeSkewness(values, mean, stdDev);

  if (maxVal === minVal) {
    return {
      bins: [
        {
          label: minVal.toFixed(2),
          count: values.length,
          rangeStart: minVal,
          rangeEnd: maxVal,
        },
      ],
      skewness: 0,
      canLogTransform,
    };
  }

  const step = (maxVal - minVal) / binCount;
  const bins: HistogramBin[] = Array.from({ length: binCount }, (_, idx) => {
    const start = minVal + idx * step;
    const end = minVal + (idx + 1) * step;
    return {
      label: `${start.toFixed(1)}–${end.toFixed(1)}`,
      count: 0,
      rangeStart: start,
      rangeEnd: end,
    };
  });

  for (const v of values) {
    const idx = Math.min(binCount - 1, Math.floor((v - minVal) / step));
    bins[idx].count++;
  }

  return { bins, skewness, canLogTransform };
}

export function computeCorrelationMatrix(
  rows: RawRow[],
  numericCols: string[]
): { columns: string[]; matrix: number[][] } {
  const k = numericCols.length;
  const matrix: number[][] = Array.from({ length: k }, () => Array(k).fill(0));

  for (let i = 0; i < k; i++) {
    matrix[i][i] = 1;
    for (let j = i + 1; j < k; j++) {
      const xs: number[] = [];
      const ys: number[] = [];
      for (const row of rows) {
        const xv = toNumericOrNull(row[numericCols[i]]);
        const yv = toNumericOrNull(row[numericCols[j]]);
        if (xv !== null && yv !== null) {
          xs.push(xv);
          ys.push(yv);
        }
      }

      let corr = 0;
      if (xs.length > 2) {
        const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
        const my = ys.reduce((a, b) => a + b, 0) / ys.length;
        let num = 0;
        let dx2 = 0;
        let dy2 = 0;
        for (let m = 0; m < xs.length; m++) {
          const dx = xs[m] - mx;
          const dy = ys[m] - my;
          num += dx * dy;
          dx2 += dx * dx;
          dy2 += dy * dy;
        }
        const denom = Math.sqrt(dx2 * dy2);
        corr = denom > 1e-12 ? num / denom : 0;
      }

      matrix[i][j] = corr;
      matrix[j][i] = corr;
    }
  }

  return { columns: numericCols, matrix };
}
