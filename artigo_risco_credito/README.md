# Sistema Nao-Parametrico de Analise e Gestao de Risco de Credito

**Autor:** Luiz Tiago Wilcke  
**Formacao:** Bacharel em Estatistica

---

## Estrutura da Pasta

```
artigo_risco_credito/
├── artigo_risco_credito.tex       # Artigo principal em LaTeX
├── anexos_provas.tex              # Anexos com provas matematicas
├── referencias.bib                # Arquivo BibTeX (17 entradas)
├── README.md                      # Este arquivo
├── codigo/
│   ├── risco_credito_nao_parametrico.py    # Codigo original
│   └── risco_credito_completo.py           # Codigo estendido
├── graficos/
│   ├── figura1_modelo_concessao.png        # PDs, ROC, Hazard, Perdas
│   ├── figura2_difusao_score.png           # Trajetorias EDE
│   ├── figura3_teste_aderencia.png         # Teste Psi_CvM
│   ├── figura4_largura_banda_calibracao.png# PCO e calibracao
│   ├── figura5_superficie_sobrevivencia.png# Superficie 3D
│   └── figura6_bootstrap_robustez.png      # Bootstrap (n=500)
└── notebook/
    └── pipeline_risco_credito.ipynb        # Notebook Jupyter
```

---

## Conteudo do Artigo

O artigo contem **8 secoes principais** + **anexos com provas**:

1. Introducao
2. Modulo 1: Selecao PCO de Largura de Banda
3. Modulo 2: Modelo de Concessao (Nadaraya-Watson)
4. Modulo 3: Estrutura a Termo de Default (Kernel Gama de Chen)
5. Modulo 4: Quantis Suaves de Risco (KDFE)
6. Modulo 5: Dinamica Estocastica do Score (EDEs)
7. Modulo 6: Teste de Aderencia Suavizado (Psi_CvM)
8. Experimento Computacional
9. Analise de Robustez via Bootstrap
10. Discussao e Conclusoes

**Anexos (anexos_provas.tex):**
- Proposicao 1: Consistencia do PCO
- Proposicao 2: Vies e Variancia do Nadaraya-Watson
- Proposicao 3: Vies do Kernel Gama de Chen
- Proposicao 4: Normalidade Assintotica do KDFE
- Proposicao 5: Consistencia da Projecao de Minimos Quadrados
- Proposicao 6: Distribuicao Limite do Psi_CvM

---

## Bibliografia (17 referencias BibTeX)

Todas as referencias estao no arquivo `referencias.bib` e devidamente citadas no texto:

1. Azzalini (1981) — KDFE, Biometrika
2. Bahadur (1966) — Representacao de quantis, Annals of Math. Stat.
3. Basel Committee (2006) — Accordo de Basileia, BIS
4. Chen (2000) — Kernel Gama assimetrico, Ann. Inst. Stat. Math.
5. Chen & Tang (2005) — Inferencia nao-parametrica de VaR, J. Financial Econometrics
6. Fan & Gijbels (1996) — Local Polynomial Modelling, Chapman & Hall
7. Ghosh (1971) — Prova da representacao de Bahadur, Annals of Math. Stat.
8. Gordy (2003) — Risk-factor models, J. Financial Intermediation
9. Iacus (2008) — Simulacao de EDEs, Springer
10. Kutoyants (2004) — Inferencia para difusoes ergodicas, Springer
11. Lacour, Massart & Rivoirard (2016) — PCO, Sankhya A
12. McNeil, Frey & Embrechts (2015) — QRM, Princeton
13. Nadaraya (1964) — Regressao de kernel, Theory Probab. Appl.
14. Scaillet (2004) — ES nao-parametrico, Mathematical Finance
15. Silverman (1986) — Density Estimation, Chapman & Hall
16. Wand & Jones (1995) — Kernel Smoothing, Chapman & Hall
17. Watson (1964) — Smooth regression, Sankhya A

---

## Como Compilar

### Artigo Principal
```bash
pdflatex artigo_risco_credito.tex
pdflatex artigo_risco_credito.tex
pdflatex artigo_risco_credito.tex
```

### Com BibTeX (opcional, se converter para .bib)
```bash
pdflatex artigo_risco_credito.tex
bibtex artigo_risco_credito
pdflatex artigo_risco_credito.tex
pdflatex artigo_risco_credito.tex
```

### Anexos (arquivo separado)
```bash
pdflatex anexos_provas.tex
```

---

## Requisitos Python

```bash
pip install numpy pandas scipy scikit-learn matplotlib
```

---

## Resultados Principais

| Metrica | Valor | IC 95% (Bootstrap) |
|---------|-------|-------------------|
| AUC | 0.6278 | [0.5863, 0.6699] |
| Brier Score | 0.2591 | [0.2358, 0.2804] |
| Credit VaR 95% | R$ 56.011,79 | — |
| Credit VaR 99% | R$ 80.632,34 | [71.522, 103.529] |
| Expected Shortfall 99% | R$ 101.355,27 | [82.892, 117.108] |
| Psi_CvM | 1.5001 | — |
| p-valor (aderencia) | 0.0907 | Nao rejeita H0 |

---

## Licenca

Este trabalho e de uso academico e educacional.
