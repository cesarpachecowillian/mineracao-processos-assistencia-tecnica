# Mineração de processos em uma assistência técnica: a fila, não o técnico

Análise de um log de eventos com **1.000 chamados** (9.551 eventos) de uma empresa de reparo de equipamentos, para descobrir por que alguns chamados demoram tanto: descoberta do processo, conformidade, desempenho e simulação de capacidade com **PM4Py**.

Trabalho final da disciplina **Mineração de Processos** da Especialização em Inteligência Artificial e Ciência de Dados da PUCPR (Prof. Cleiton dos Santos Garcia). O artigo completo está em [ShortPaper-MineracaoProcessos-Reparos.pdf](ShortPaper-MineracaoProcessos-Reparos.pdf).

![Mapa do processo por fases de negócio](figuras/fig_mapa_diretoria.png)

## O que foi investigado

* **Qualidade do log**: oito testes antes da análise, com pseudonimização dos executores por papel.
* **Descoberta**: mapa em dois níveis (diretoria e operação). São 20 variantes, e 5 delas cobrem 80% dos chamados.
* **Conformidade**: alinhamento contra um modelo de referência (87,3% dos chamados conformes, fitness 0,988) e cinco regras de negócio com o custo de cada violação.
* **Desempenho**: tempo total, trabalho e espera por tipo de equipamento, conferidos pela Lei de Little.
* **Simulação**: fila por ordem de chegada, validada contra o próprio log, para testar a realocação de técnicos.

## Principais resultados

| Medida | Valor |
|---|---|
| Lead time mediano de um chamado (p90) | 3,1 dias (10,4 dias) |
| Parte do tempo total gasta esperando a vistoria | 72,5% |
| Parte do tempo total gasta em reparo | 3,9% |
| Carga do grupo do tipo E contra a do tipo B | 272% contra 52% |
| Chamados com mais de um reparo | 127 (13,7%), 388 h sem efeito |

A demora do tipo E não vem de técnicos lentos nem de reparos mais difíceis, e sim de **fila por falta de capacidade**. Na simulação, mover dois técnicos do tipo B para o tipo E reduz a mediana do E até o fim do reparo de 144 h para 70 h (52% menos), enquanto o B sobe para 15 h.

<p>
<img src="figuras/fig_fila_e_estoque.png" width="49%" alt="Espera pela vistoria e chamados em andamento">
<img src="figuras/fig_simulacao_capacidade.png" width="49%" alt="Cenários simulados de capacidade para o tipo E">
</p>

## Limites da análise

* Os chamados entram em cerca de sete dias: o diagnóstico vale para esse pico.
* O log não tem turnos de trabalho, custo em reais nem a duração do reparo feito por terceiros.
* A simulação supõe que um técnico do tipo B, depois de treinado, repara o tipo E no mesmo tempo que um técnico do E.

## Estrutura

```
.
├── analise_reparos.py       # gera todos os números, tabelas e figuras
├── analise_reparos.ipynb    # o mesmo código em notebook, já executado
├── dados/                   # log original e log preparado (CSV e XES)
├── figuras/                 # mapas, rede de Petri e gráficos
├── resultados/              # números do artigo, qualidade, conformidade e tabela de chamados
├── ShortPaper-MineracaoProcessos-Reparos.pdf / .tex
└── requirements.txt
```

## Como executar

```bash
pip install -r requirements.txt
python analise_reparos.py
```

Os mapas precisam do [Graphviz](https://graphviz.org/download/) instalado no sistema. As saídas são gravadas em `saida/`, e a análise leva cerca de um minuto.

## Dados

`Reparos - EventLog.csv`: log de uma assistência técnica anonimizada, disponibilizado como caso da disciplina. As datas partem de 1969/1970, sinal de base deslocada ou simulada. Na versão preparada, os executores aparecem apenas pelo papel.

## Tecnologias

Python, PM4Py, pandas, NumPy, Matplotlib, Graphviz, Jupyter, LaTeX.

## Autor

**César Willian Pacheco**
