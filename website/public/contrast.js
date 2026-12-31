/** Pure comparison rules shared by pre-rendering and the interactive synthetic lab. */
const choices = {
  metric: ['accuracy', 'f1'],
  row: ['augmented', 'original'],
  exclude: ['none', 'original', 'augmented'],
};

/** Decode each allowed parameter once, using the first choice for invalid or repeated values. */
export function view(params) {
  const result = {};
  for (const [key, options] of Object.entries(choices)) {
    const values = params.getAll(key);
    result[key] = values.length === 1 && options.includes(values[0]) ? values[0] : options[0];
  }
  return result;
}

/** Compare the ordered original/augmented pair in proportion units. An incomplete pair has no effect estimate. */
export function difference(pair, state) {
  if (!choices.metric.includes(state.metric) || pair.length !== 2 || state.exclude !== 'none') return null;
  const a = pair[0][state.metric];
  const b = pair[1][state.metric];
  if (pair[0].id !== 'original' || pair[1].id !== 'augmented' || !Number.isFinite(a) || !Number.isFinite(b)) return null;
  return b - a;
}

/** Format a signed effect for the pinned three-decimal example, including percentage points and failure reasons. */
export function explanation(pair, state, pt) {
  const delta = difference(pair, state);
  if (state.exclude !== 'none') return pt ? 'Sem par após a exclusão.' : 'No pair remains after exclusion.';
  if (delta === null) return pt ? 'Sem comparação. Falta o F1 ponderado.' : 'Comparison unavailable. Weighted F1 is missing.';
  const sign = delta > 0 ? '+' : '';
  const amount = sign + delta.toFixed(3) + ' · ' + sign + (100 * delta).toFixed(1);
  return pt ? amount.replaceAll('.', ',') + ' pontos percentuais' : amount + ' percentage points';
}
