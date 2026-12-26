// The two models in plain JavaScript. tests/test_web.py checks them against scikit-learn.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.Screening = api;
})(typeof self !== "undefined" ? self : this, () => {
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));

  function create(model, buffer) {
    const { n, forests, ranges } = model.eye;
    const val = new Float64Array(buffer, 0, n), left = new Uint32Array(buffer, 8 * n, n);
    const right = new Uint32Array(buffer, 12 * n, n), feat = new Int8Array(buffer, 16 * n, n);

    /** Effect of each measurement on the voice score, in log-odds. */
    const voiceParts = (values) => values.map((v, i) => ((v - model.voice.mean[i]) / model.voice.scale[i]) * model.voice.coef[i]);
    const voice = (values) => sigmoid(voiceParts(values).reduce((s, x) => s + x, model.voice.bias));

    function eye(values) {
      const x = values.map((v, i) => Math.fround((v - ranges[i][1]) / ranges[i][2])); // scikit-learn trees compare 32-bit values
      const walk = (i) => { while (feat[i] >= 0) i = x[feat[i]] <= val[i] ? left[i] : right[i]; return val[i]; };
      const scores = forests.map(({ roots, a, b }) => sigmoid(-(a * (roots.reduce((s, r) => s + walk(r), 0) / roots.length) + b)));
      return scores.reduce((s, p) => s + p, 0) / scores.length;
    }
    const fuse = (v, e) => model.weights[0] * v + model.weights[1] * e;
    return { voice, voiceParts, eye, fuse };
  }
  return { create };
});
