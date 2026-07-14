let assetPromise;

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.json();
}

async function fetchBuffer(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Could not load ${path}`);
  return response.arrayBuffer();
}

function loadAssets() {
  if (!assetPromise) {
    assetPromise = Promise.all([
      fetchJson("models/hog-bank.json"),
      fetchBuffer("models/hog-bank.bin"),
      fetchJson("models/mlp.json"),
      fetchBuffer("models/mlp.bin"),
      fetchJson("models/svm.json"),
    ]).then(([bankMeta, bankBuffer, mlpMeta, mlpBuffer, svmMeta]) => ({
      bankMeta,
      bank: new Uint8Array(bankBuffer),
      mlpMeta,
      mlpWeights: new Float32Array(mlpBuffer),
      svmMeta,
    }));
  }
  return assetPromise;
}

function computeGradients(pixels, width, height) {
  const length = width * height;
  const magnitude = new Float32Array(length);
  const orientation = new Float32Array(length);
  let maximum = 0;
  for (let row = 1; row < height - 1; row += 1) {
    for (let column = 1; column < width - 1; column += 1) {
      const index = row * width + column;
      let bestMagnitude = -1;
      let bestRow = 0;
      let bestColumn = 0;
      for (let channel = 0; channel < 3; channel += 1) {
        const gradientRow = pixels[((row + 1) * width + column) * 4 + channel] - pixels[((row - 1) * width + column) * 4 + channel];
        const gradientColumn = pixels[(row * width + column + 1) * 4 + channel] - pixels[(row * width + column - 1) * 4 + channel];
        const channelMagnitude = Math.hypot(gradientRow, gradientColumn);
        if (channelMagnitude > bestMagnitude) {
          bestMagnitude = channelMagnitude;
          bestRow = gradientRow;
          bestColumn = gradientColumn;
        }
      }
      magnitude[index] = bestMagnitude;
      maximum = Math.max(maximum, bestMagnitude);
      const angle = Math.atan2(bestRow, bestColumn) * (180 / Math.PI);
      orientation[index] = (angle + 180) % 180;
    }
  }
  const edgeMap = new Uint8ClampedArray(length);
  const normalizer = maximum || 1;
  for (let index = 0; index < length; index += 1) {
    edgeMap[index] = Math.round(Math.sqrt(magnitude[index] / normalizer) * 255);
  }
  return { magnitude, orientation, edgeMap };
}

function hogDescriptor(gradients, width, height, orientations, cellSize, blockSize) {
  const cellsRow = Math.floor(height / cellSize);
  const cellsColumn = Math.floor(width / cellSize);
  const histogram = new Float32Array(cellsRow * cellsColumn * orientations);
  const binWidth = 180 / orientations;
  const cellArea = cellSize * cellSize;

  for (let cellRow = 0; cellRow < cellsRow; cellRow += 1) {
    for (let cellColumn = 0; cellColumn < cellsColumn; cellColumn += 1) {
      const histogramOffset = (cellRow * cellsColumn + cellColumn) * orientations;
      for (let row = cellRow * cellSize; row < (cellRow + 1) * cellSize; row += 1) {
        for (let column = cellColumn * cellSize; column < (cellColumn + 1) * cellSize; column += 1) {
          const pixel = row * width + column;
          const bin = Math.min(orientations - 1, Math.floor(gradients.orientation[pixel] / binWidth));
          histogram[histogramOffset + bin] += gradients.magnitude[pixel] / cellArea;
        }
      }
    }
  }

  const blocksRow = cellsRow - blockSize + 1;
  const blocksColumn = cellsColumn - blockSize + 1;
  const valuesPerBlock = blockSize * blockSize * orientations;
  const descriptor = new Float32Array(blocksRow * blocksColumn * valuesPerBlock);
  let outputOffset = 0;
  const epsilonSquared = 1e-10;

  for (let blockRow = 0; blockRow < blocksRow; blockRow += 1) {
    for (let blockColumn = 0; blockColumn < blocksColumn; blockColumn += 1) {
      let squared = 0;
      for (let localRow = 0; localRow < blockSize; localRow += 1) {
        for (let localColumn = 0; localColumn < blockSize; localColumn += 1) {
          const offset = ((blockRow + localRow) * cellsColumn + blockColumn + localColumn) * orientations;
          for (let bin = 0; bin < orientations; bin += 1) {
            const value = histogram[offset + bin];
            squared += value * value;
          }
        }
      }
      const firstNorm = Math.sqrt(squared + epsilonSquared);
      let clippedSquared = 0;
      const blockStart = outputOffset;
      for (let localRow = 0; localRow < blockSize; localRow += 1) {
        for (let localColumn = 0; localColumn < blockSize; localColumn += 1) {
          const offset = ((blockRow + localRow) * cellsColumn + blockColumn + localColumn) * orientations;
          for (let bin = 0; bin < orientations; bin += 1) {
            const clipped = Math.min(histogram[offset + bin] / firstNorm, 0.2);
            descriptor[outputOffset++] = clipped;
            clippedSquared += clipped * clipped;
          }
        }
      }
      const secondNorm = Math.sqrt(clippedSquared + epsilonSquared);
      for (let index = blockStart; index < outputOffset; index += 1) descriptor[index] /= secondNorm;
    }
  }
  return descriptor;
}

function quantize(values, scale) {
  const result = new Uint8Array(values.length);
  for (let index = 0; index < values.length; index += 1) result[index] = Math.max(0, Math.min(255, Math.round(values[index] * scale)));
  return result;
}

function predictKnn(query, assets) {
  const start = performance.now();
  const { bankMeta, bank } = assets;
  const distances = [];
  for (let sample = 0; sample < bankMeta.count; sample += 1) {
    const offset = sample * bankMeta.features;
    let distance = 0;
    for (let feature = 0; feature < bankMeta.features; feature += 1) {
      const delta = query[feature] - bank[offset + feature];
      distance += delta * delta;
    }
    distances.push({ distance, label: bankMeta.labels[sample], sample });
  }
  distances.sort((a, b) => a.distance - b.distance);
  const neighbours = distances.slice(0, bankMeta.k);
  const votes = [0, 0, 0];
  neighbours.forEach((item) => { votes[item.label] += 1; });
  const label = votes.indexOf(Math.max(...votes));
  return {
    label,
    confidence: votes[label] / bankMeta.k,
    neighbours: neighbours.map((item) => item.label),
    latency: performance.now() - start,
  };
}

function dense(input, weights, layer) {
  const output = new Float32Array(layer.output);
  for (let column = 0; column < layer.output; column += 1) {
    let value = weights[layer.biasOffset + column];
    for (let row = 0; row < layer.input; row += 1) value += input[row] * weights[layer.weightOffset + row * layer.output + column];
    output[column] = value;
  }
  return output;
}

function predictMlp(features, assets) {
  const start = performance.now();
  const { mlpMeta, mlpWeights } = assets;
  let state = new Float32Array(features.length);
  for (let index = 0; index < features.length; index += 1) state[index] = (features[index] - mlpMeta.scalerMean[index]) / (mlpMeta.scalerScale[index] || 1);

  for (let index = 0; index < mlpMeta.layers.length; index += 1) {
    state = dense(state, mlpWeights, mlpMeta.layers[index]);
    if (index < mlpMeta.layers.length - 1) {
      for (let node = 0; node < state.length; node += 1) state[node] = Math.max(0, state[node]);
    }
  }
  const maximum = Math.max(...state);
  let total = 0;
  for (let index = 0; index < state.length; index += 1) {
    state[index] = Math.exp(state[index] - maximum);
    total += state[index];
  }
  const probabilities = Array.from(state, (value) => value / total);
  const label = probabilities.indexOf(Math.max(...probabilities));
  return { label, confidence: probabilities[label], probabilities, latency: performance.now() - start };
}

function predictSvm(query, assets) {
  const start = performance.now();
  const { svmMeta, bankMeta, bank } = assets;
  const kernels = new Float64Array(svmMeta.supportIndices.length);
  const scaleSquared = bankMeta.quantScale * bankMeta.quantScale;
  for (let support = 0; support < svmMeta.supportIndices.length; support += 1) {
    const sample = svmMeta.supportIndices[support];
    const offset = sample * bankMeta.features;
    let distance = 0;
    for (let feature = 0; feature < bankMeta.features; feature += 1) {
      const delta = query[feature] - bank[offset + feature];
      distance += delta * delta;
    }
    kernels[support] = Math.exp(-svmMeta.gamma * (distance / scaleSquared));
  }

  const starts = [0];
  for (let index = 1; index < svmMeta.nSupport.length; index += 1) starts[index] = starts[index - 1] + svmMeta.nSupport[index - 1];
  const votes = new Int32Array(svmMeta.classes.length);
  let pair = 0;
  for (let left = 0; left < svmMeta.classes.length; left += 1) {
    for (let right = left + 1; right < svmMeta.classes.length; right += 1) {
      let decision = svmMeta.intercept[pair];
      for (let index = 0; index < svmMeta.nSupport[left]; index += 1) {
        const support = starts[left] + index;
        decision += svmMeta.dualCoef[right - 1][support] * kernels[support];
      }
      for (let index = 0; index < svmMeta.nSupport[right]; index += 1) {
        const support = starts[right] + index;
        decision += svmMeta.dualCoef[left][support] * kernels[support];
      }
      if (decision > 0) votes[left] += 1;
      else votes[right] += 1;
      pair += 1;
    }
  }
  const label = Array.from(votes).indexOf(Math.max(...votes));
  return { label, confidence: votes[label] / (svmMeta.classes.length - 1), votes: Array.from(votes), latency: performance.now() - start };
}

self.addEventListener("message", async ({ data }) => {
  if (data.type !== "analyse") return;
  try {
    const pixels = new Uint8ClampedArray(data.pixels);
    const assets = await loadAssets();
    const gradientStart = performance.now();
    const gradients = computeGradients(pixels, data.width, data.height);
    const classic = hogDescriptor(gradients, data.width, data.height, 9, 8, 3);
    const classicTime = performance.now() - gradientStart;
    const mlpStart = performance.now();
    const mlpFeatures = hogDescriptor(gradients, data.width, data.height, 8, 16, 1);
    const mlpFeatureTime = performance.now() - mlpStart;
    const quantized = quantize(classic, assets.bankMeta.quantScale);
    const knn = predictKnn(quantized, assets);
    const svm = predictSvm(quantized, assets);
    const mlp = predictMlp(mlpFeatures, assets);
    knn.latency += classicTime;
    svm.latency += classicTime;
    mlp.latency += mlpFeatureTime;
    self.postMessage({ id: data.id, knn, mlp, svm, hogMap: gradients.edgeMap.buffer }, [gradients.edgeMap.buffer]);
  } catch (error) {
    self.postMessage({ id: data.id, error: error.message || String(error) });
  }
});
