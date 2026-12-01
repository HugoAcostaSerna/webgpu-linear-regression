import './style.css';
import forwardShader from './shaders/forward_error.wgsl?raw';
import backwardShader from './shaders/gradient_update.wgsl?raw';
import { WebGPULinearRegression } from './core/WebGPULinearRegression';
import { benchmarkTFJS } from './benchmarks/run_tfjs';

function computeMSEandR2(X: Float32Array, y: Float32Array, theta: Float32Array, m: number, n: number) {
  let ssRes = 0;
  let yMean = 0;
  for (let i = 0; i < m; i++) yMean += y[i];
  yMean /= m;

  let ssTot = 0;
  for (let i = 0; i < m; i++) {
    let pred = 0;
    for (let j = 0; j < n; j++) {
      pred += X[i * n + j] * theta[j];
    }
    const err = y[i] - pred;
    ssRes += err * err;
    ssTot += (y[i] - yMean) * (y[i] - yMean);
  }
  return { mse: ssRes / m, r2: 1 - ssRes / ssTot };
}

async function parseAndNormalizeCSV(file: File) {
  const text = await file.text();
  const separator = text.includes(';') ? ';' : ',';

  const rawLines = text
    .trim()
    .split(/\r?\n/)
    .filter((line) => line.trim().length > 0);

  if (rawLines.length < 2) {
    throw new Error('El CSV debe tener al menos una fila de encabezado y una de datos.');
  }

  const splitRows = rawLines.map((line) =>
    line.split(separator).map((cell) => cell.trim().replace(/^["']|["']$/g, ''))
  );

  const sampleRow = splitRows[1];
  const numericColIndices: number[] = [];

  for (let col = 0; col < sampleRow.length; col++) {
    const val = Number(sampleRow[col]);
    if (sampleRow[col] !== '' && Number.isFinite(val)) {
      numericColIndices.push(col);
    }
  }

  if (numericColIndices.length < 2) {
    throw new Error(
      `Solo se encontró ${numericColIndices.length} columna numérica. Se necesitan al menos 2 (una X y una Y).`
    );
  }

  const validRows: number[][] = [];
  for (let r = 1; r < splitRows.length; r++) {
    const row = splitRows[r];
    if (row.length < sampleRow.length) continue;

    const extracted = numericColIndices.map((colIdx) => Number(row[colIdx]));
    if (extracted.every((val) => Number.isFinite(val))) {
      validRows.push(extracted);
    }
  }

  if (validRows.length === 0) {
    throw new Error('No quedaron filas válidas después de limpiar los datos.');
  }

  const m = validRows.length;
  const rawFeatures = validRows[0].length - 1;
  const n = rawFeatures + 1;

  const X = new Float32Array(m * n);
  const y = new Float32Array(m);

  let sumY = 0;
  for (let i = 0; i < m; i++) sumY += validRows[i][rawFeatures];
  const meanY = sumY / m;

  let sqDiffY = 0;
  for (let i = 0; i < m; i++) sqDiffY += (validRows[i][rawFeatures] - meanY) ** 2;
  const stdY = Math.sqrt(sqDiffY / m) || 1.0;

  for (let i = 0; i < m; i++) {
    X[i * n + 0] = 1.0;
    y[i] = (validRows[i][rawFeatures] - meanY) / stdY;
  }

  for (let j = 0; j < rawFeatures; j++) {
    let sum = 0;
    for (let i = 0; i < m; i++) sum += validRows[i][j];
    const mean = sum / m;

    let sqDiff = 0;
    for (let i = 0; i < m; i++) sqDiff += (validRows[i][j] - mean) ** 2;
    const std = Math.sqrt(sqDiff / m) || 1.0;

    for (let i = 0; i < m; i++) {
      X[i * n + (j + 1)] = (validRows[i][j] - mean) / std;
    }
  }

  return { X, y, m, n };
}

document.querySelector<HTMLDivElement>('#app')!.innerHTML = `
  <div class="dashboard">
    <header class="header">
      <div style="background: #1e293b; border-left: 4px solid #38bdf8; padding: 1rem 1.25rem; border-radius: 8px; margin-bottom: 1.5rem; font-family: 'Cambria Math', Georgia, serif; font-size: 1.05rem;">
        <div style="color: #94a3b8; font-size: 0.75rem; font-family: sans-serif; text-transform: uppercase; margin-bottom: 0.3rem;">Formulación Vectorizada Ejecutada en WGSL</div>
        <div><strong>Actualización:</strong> θ := θ − (α / m) · X<sup>T</sup>(Xθ − y)   |   <strong>Costo:</strong> MSE = (1 / m) Σ(y<sub>i</sub> − ŷ<sub>i</sub>)<sup>2</sup></div>
      </div>
      <span class="badge">GPGPU Compute Benchmark • WGSL</span>
      <h2>Regresión Lineal Vectorizada en WebGPU vs. TensorFlow.js</h2>
      <p>Evaluación de latencia por época, transferencia Host-Device y paridad numérica (fp32)</p>
    </header>

    <section class="controls-card">
      <div class="control-group">
        <label for="csvFile">Dataset Real (.CSV)</label>
        <input id="csvFile" type="file" accept=".csv" />
      </div>

      <div class="control-group">
        <label for="epochs">Épocas</label>
        <input id="epochs" type="number" value="2000" min="1" />
      </div>

      <button id="runBtn">Ejecutar Benchmark</button>
    </section>

    <section class="terminal-card">
      <div class="terminal-header">
        <span class="dot red"></span>
        <span class="dot yellow"></span>
        <span class="dot green"></span>
        <span style="margin-left: 0.5rem;">Consola de Métricas y Telemetría GPU</span>
      </div>
      <pre id="output">Listo. Selecciona tu archivo .CSV y presiona "Ejecutar Benchmark".</pre>
    </section>
  </div>
`;

const output = document.getElementById('output')!;
const runBtn = document.getElementById('runBtn') as HTMLButtonElement;

runBtn.addEventListener('click', async () => {
  runBtn.disabled = true;
  const epochs = parseInt((document.getElementById('epochs') as HTMLInputElement).value);
  const alpha = 0.005;

  try {
    const fileInput = document.getElementById('csvFile') as HTMLInputElement;
    if (!fileInput.files || fileInput.files.length === 0) {
      output.textContent = 'ERROR: Por favor selecciona un archivo .CSV antes de ejecutar.';
      return;
    }

    output.textContent = `Cargando y normalizando dataset real: ${fileInput.files[0].name}...\n`;
    const { X, y, m, n } = await parseAndNormalizeCSV(fileInput.files[0]);
    output.textContent += `Dataset listo: N=${m.toLocaleString()} instancias, D=${n} características (incluyendo bias).\n`;

    // 1. WebGPU Nativo (WGSL)
    output.textContent += `Ejecutando WebGPU Nativo (WGSL)...\n`;
    const model = new WebGPULinearRegression();
    const initMs = await model.init(forwardShader, backwardShader);
    const gpuRes = await model.fit(X, y, m, n, alpha, epochs);
    const gpuMetrics = computeMSEandR2(X, y, gpuRes.finalTheta, m, n);

    // 2. TensorFlow.js (Backend WebGPU)
    output.textContent += `Ejecutando TensorFlow.js (WebGPU)...\n`;
    const tfRes = await benchmarkTFJS(X, y, m, n, alpha, epochs);
    const tfMetrics = computeMSEandR2(X, y, new Float32Array(tfRes.finalTheta), m, n);

    output.textContent = `=== RESULTADOS (N = ${m.toLocaleString()}, D = ${n}, Épocas = ${epochs}) ===

[1] WebGPU Nativo (WGSL)
- Init & Shader Compile : ${initMs.toFixed(2)} ms
- Transferencia H2D     : ${gpuRes.hostToDeviceMs.toFixed(2)} ms
- Entrenamiento Total   : ${gpuRes.trainingLoopMs.toFixed(2)} ms (${gpuRes.msPerEpoch.toFixed(4)} ms/época)
- Transferencia D2H     : ${gpuRes.deviceToHostMs.toFixed(2)} ms
- MSE Final             : ${gpuMetrics.mse.toExponential(6)}
- R² Final              : ${gpuMetrics.r2.toFixed(6)}

[2] TensorFlow.js (Backend WebGPU)
- Transferencia H2D     : ${tfRes.hostToDeviceMs.toFixed(2)} ms
- Entrenamiento Total   : ${tfRes.trainingLoopMs.toFixed(2)} ms (${tfRes.msPerEpoch.toFixed(4)} ms/época)
- MSE Final             : ${tfMetrics.mse.toExponential(6)}
- R² Final              : ${tfMetrics.r2.toFixed(6)}

>>> Speedup (TF.js / WebGPU Nativo): ${(tfRes.trainingLoopMs / gpuRes.trainingLoopMs).toFixed(2)}x`;
  } catch (err: any) {
    output.textContent += `\nERROR: ${err.message}`;
  } finally {
    runBtn.disabled = false;
  }
});