/*
 * Roda o Infinitum fora da tela principal (Web Worker),
 * para o site não travar enquanto ele pensa.
 */
importScripts("infinitum.js");

let ia = null;

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.tipo === "carregar") {
      ia = await Infinitum.carregar(msg.base, (p) => self.postMessage({ tipo: "progresso", p }));
      self.postMessage({
        tipo: "pronto",
        nome: ia.meta.nome,
        passo: ia.meta.passo,
        parametros: ia.meta.total,
        contexto: ia.cfg.block_size,
      });
    } else if (msg.tipo === "responder") {
      const resposta = await ia.responder(msg.historico, {
        temperatura: msg.temperatura,
        aoEscrever: (letra) => self.postMessage({ tipo: "letra", letra }),
      });
      self.postMessage({ tipo: "fim", resposta });
    } else if (msg.tipo === "limpar") {
      if (ia) ia.limpar();
    }
  } catch (erro) {
    self.postMessage({ tipo: "erro", mensagem: String(erro && erro.message || erro) });
  }
};
