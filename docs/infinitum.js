/*
 * Infinitum Singularity no navegador.
 *
 * O mesmo modelo do model.py (um Transformer pequeno no estilo GPT),
 * reescrito em JavaScript puro, sem nenhuma biblioteca. Lê os pesos
 * exportados pelo exportar_web.py (modelo.json + modelo.bin).
 *
 * Usa um "cache" de atenção: cada letra nova reaproveita as contas das
 * anteriores, então ele escreve rápido mesmo no celular.
 */
(function (global) {
  "use strict";

  // ---------- float16 -> float32 ----------
  const HALF = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    HALF[h] = e === 0 ? s * Math.pow(2, -14) * (f / 1024)
      : e === 31 ? (f ? NaN : s * Infinity)
      : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function erf(x) { // Abramowitz e Stegun 7.1.26
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }

  function layerNorm(x, w, b, out) {
    const n = x.length; let m = 0, v = 0;
    for (let i = 0; i < n; i++) m += x[i];
    m /= n;
    for (let i = 0; i < n; i++) { const d = x[i] - m; v += d * d; }
    const inv = 1 / Math.sqrt(v / n + 1e-5);
    for (let i = 0; i < n; i++) out[i] = (x[i] - m) * inv * w[i] + b[i];
    return out;
  }

  // y = W x + b, com W no formato do PyTorch [saida, entrada]
  function linear(x, W, b, nOut, out) {
    const nIn = x.length;
    for (let o = 0; o < nOut; o++) {
      let s = b ? b[o] : 0; const off = o * nIn;
      for (let i = 0; i < nIn; i++) s += W[off + i] * x[i];
      out[o] = s;
    }
    return out;
  }

  class Infinitum {
    constructor(meta, pesos) {
      this.meta = meta;
      this.cfg = meta.config;
      this.letras = meta.letras;
      this.indice = new Map(meta.letras.map((c, i) => [c, i]));
      this.nl = this.indice.has("\n") ? this.indice.get("\n") : -1;
      const P = (nome) => {
        const t = meta.tensores[nome];
        if (!t) throw new Error("peso que falta: " + nome);
        const n = t.shape.reduce((a, b) => a * b, 1);
        return pesos.subarray(t.offset, t.offset + n);
      };
      const C = this.cfg.n_embd;
      this.tok = P("tok_emb.weight");
      this.pos = P("pos_emb.weight");
      this.blocos = [];
      for (let l = 0; l < this.cfg.n_layer; l++) {
        const b = "blocks." + l + ".";
        this.blocos.push({
          ln1w: P(b + "ln1.weight"), ln1b: P(b + "ln1.bias"),
          qkvW: P(b + "attn.qkv.weight"), qkvB: P(b + "attn.qkv.bias"),
          projW: P(b + "attn.proj.weight"), projB: P(b + "attn.proj.bias"),
          ln2w: P(b + "ln2.weight"), ln2b: P(b + "ln2.bias"),
          fc1W: P(b + "mlp.net.0.weight"), fc1B: P(b + "mlp.net.0.bias"),
          fc2W: P(b + "mlp.net.2.weight"), fc2B: P(b + "mlp.net.2.bias"),
        });
      }
      this.lnfw = P("ln_f.weight"); this.lnfb = P("ln_f.bias");
      // memória de trabalho
      this.x = new Float32Array(C); this.h = new Float32Array(C);
      this.qkv = new Float32Array(3 * C); this.att = new Float32Array(C);
      this.tmp = new Float32Array(C); this.ff = new Float32Array(4 * C);
      this.scores = new Float32Array(this.cfg.block_size);
      this.logits = new Float32Array(this.cfg.vocab_size);
      this.limpar();
    }

    static async carregar(base, aoProgredir) {
      const rMeta = await fetch(base + "modelo.json");
      if (!rMeta.ok) throw new Error("modelo.json não encontrado");
      const meta = await rMeta.json();
      const resp = await fetch(base + "modelo.bin");
      if (!resp.ok) throw new Error("modelo.bin não encontrado");
      const total = Number(resp.headers.get("content-length")) || meta.total * 2;
      let bytes;
      if (resp.body && resp.body.getReader) {
        const leitor = resp.body.getReader(); const pedacos = []; let lido = 0;
        for (;;) {
          const { done, value } = await leitor.read();
          if (done) break;
          pedacos.push(value); lido += value.length;
          if (aoProgredir) aoProgredir(Math.min(1, lido / total));
        }
        bytes = new Uint8Array(lido); let p = 0;
        for (const c of pedacos) { bytes.set(c, p); p += c.length; }
      } else {
        bytes = new Uint8Array(await resp.arrayBuffer());
      }
      return Infinitum.deBytes(meta, bytes);
    }

    static deBytes(meta, bytes) {
      if (bytes.byteLength !== meta.total * 2) throw new Error("modelo.bin incompleto");
      const h = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1);
      const pesos = new Float32Array(h.length);
      for (let i = 0; i < h.length; i++) pesos[i] = HALF[h[i]];
      return new Infinitum(meta, pesos);
    }

    codificar(texto) {
      const ids = [];
      for (const c of texto) if (this.indice.has(c)) ids.push(this.indice.get(c));
      return ids;
    }

    decodificar(ids) { return ids.map((i) => this.letras[i]).join(""); }

    limpar() {
      const C = this.cfg.n_embd, T = this.cfg.block_size;
      this.ids = [];
      this.K = this.blocos.map(() => new Float32Array(T * C));
      this.V = this.blocos.map(() => new Float32Array(T * C));
    }

    // Processa uma letra e devolve os logits da próxima.
    passo(id) {
      const C = this.cfg.n_embd, nh = this.cfg.n_head, hs = C / nh;
      const t = this.ids.length;
      const x = this.x, h = this.h, qkv = this.qkv, att = this.att, tmp = this.tmp, ff = this.ff;
      for (let i = 0; i < C; i++) x[i] = this.tok[id * C + i] + this.pos[t * C + i];
      const escala = 1 / Math.sqrt(hs);
      for (let l = 0; l < this.blocos.length; l++) {
        const B = this.blocos[l], K = this.K[l], V = this.V[l];
        layerNorm(x, B.ln1w, B.ln1b, h);
        linear(h, B.qkvW, B.qkvB, 3 * C, qkv);
        for (let i = 0; i < C; i++) { K[t * C + i] = qkv[C + i]; V[t * C + i] = qkv[2 * C + i]; }
        for (let a = 0; a < nh; a++) {
          const o = a * hs; let max = -Infinity;
          for (let j = 0; j <= t; j++) {
            let s = 0;
            for (let d = 0; d < hs; d++) s += qkv[o + d] * K[j * C + o + d];
            s *= escala; this.scores[j] = s; if (s > max) max = s;
          }
          let soma = 0;
          for (let j = 0; j <= t; j++) { const e = Math.exp(this.scores[j] - max); this.scores[j] = e; soma += e; }
          for (let d = 0; d < hs; d++) att[o + d] = 0;
          for (let j = 0; j <= t; j++) {
            const p = this.scores[j] / soma;
            for (let d = 0; d < hs; d++) att[o + d] += p * V[j * C + o + d];
          }
        }
        linear(att, B.projW, B.projB, C, tmp);
        for (let i = 0; i < C; i++) x[i] += tmp[i];
        layerNorm(x, B.ln2w, B.ln2b, h);
        linear(h, B.fc1W, B.fc1B, 4 * C, ff);
        for (let i = 0; i < ff.length; i++) { const v = ff[i]; ff[i] = 0.5 * v * (1 + erf(v * Math.SQRT1_2)); }
        linear(ff, B.fc2W, B.fc2B, C, tmp);
        for (let i = 0; i < C; i++) x[i] += tmp[i];
      }
      layerNorm(x, this.lnfw, this.lnfb, h);
      linear(h, this.tok, null, this.cfg.vocab_size, this.logits); // a saída usa os mesmos pesos da entrada
      this.ids.push(id);
      return this.logits;
    }

    // Faz o modelo "ler" o texto. Reaproveita o que já leu, se o começo for igual.
    ler(texto, folga) {
      const T = this.cfg.block_size;
      let ids = this.codificar(texto);
      if (ids.length > T - folga) ids = ids.slice(ids.length - (T - folga));
      let igual = 0;
      while (igual < this.ids.length && igual < ids.length && this.ids[igual] === ids[igual]) igual++;
      if (igual < this.ids.length) { // o começo mudou: lê tudo de novo
        this.limpar(); igual = 0;
      }
      let logits = null;
      for (let i = igual; i < ids.length; i++) logits = this.passo(ids[i]);
      if (!logits) { // nada novo para ler: refaz a última letra
        const ultimo = this.ids.pop();
        logits = this.passo(ultimo);
      }
      return logits;
    }

    escolher(logits, temperatura, topK) {
      const n = logits.length;
      if (temperatura <= 0) { let m = 0; for (let i = 1; i < n; i++) if (logits[i] > logits[m]) m = i; return m; }
      const idx = Array.from({ length: n }, (_, i) => i).sort((a, b) => logits[b] - logits[a]).slice(0, Math.min(topK, n));
      const max = logits[idx[0]];
      const p = idx.map((i) => Math.exp((logits[i] - max) / temperatura));
      const soma = p.reduce((a, b) => a + b, 0);
      let r = Math.random() * soma;
      for (let k = 0; k < idx.length; k++) { r -= p[k]; if (r <= 0) return idx[k]; }
      return idx[idx.length - 1];
    }

    // Responde ao histórico, letra por letra. aoEscrever recebe cada letra nova.
    async responder(historico, { temperatura = 0.7, topK = 30, maxLetras = 200, aoEscrever, pausa } = {}) {
      let logits = this.ler(historico, Math.min(maxLetras, this.cfg.block_size >> 1));
      const saida = [];
      for (let n = 0; n < maxLetras; n++) {
        const id = this.escolher(logits, temperatura, topK);
        if (id === this.nl) break;
        saida.push(id);
        if (aoEscrever) aoEscrever(this.letras[id]);
        if (this.ids.length >= this.cfg.block_size) break;
        logits = this.passo(id);
        if (pausa && n % 4 === 3) await pausa(); // deixa a tela respirar
      }
      return this.decodificar(saida).trim();
    }
  }

  global.Infinitum = Infinitum;
  if (typeof module !== "undefined") module.exports = Infinitum;
})(typeof window !== "undefined" ? window : globalThis);
