# %% [markdown]
# # Mineração de Processos: Trabalho Final
# ## Assistência técnica (log "Reparos - EventLog.csv")
#
# Script único da análise. Gera o log preparado, a ficha de qualidade, os mapas,
# as tabelas de conformidade e desempenho, a simulação de capacidade e as figuras
# usadas no short paper. Todos os números do artigo saem do arquivo resultados.json.
#
# Uso: python analise_reparos.py  (o CSV original precisa estar na mesma pasta ou em dados/)

# %%
import json, heapq, os, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pm4py
import graphviz

warnings.filterwarnings("ignore")
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
SRC = next(p for p in [BASE / "Reparos - EventLog.csv", BASE / "dados" / "Reparos - EventLog.csv",
                       BASE.parent / "log" / "Reparos - EventLog.csv", BASE / "reparos.csv"] if p.exists())
OUT = BASE / "saida"; FIG = OUT / "telas"
FIG.mkdir(parents=True, exist_ok=True)
R = {}  # resultados para o artigo

# Identidade visual: paleta categórica validada (3 primeiras posições), fonte Arial/Liberation Sans
COR = {"B": "#257de0", "E": "#f47230", "P": "#00b894"}
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9,
                     "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "figure.dpi": 150})
NOME_TIPO = {"B": "Tipo B", "E": "Tipo E", "P": "Tipo P"}

def q(s):
    s = pd.Series(s).dropna()
    return {"n": int(len(s)), "mediana": round(float(s.median()), 1), "p90": round(float(s.quantile(.9)), 1),
            "media": round(float(s.mean()), 1)}

# %% [markdown]
# ## 1. Carga e preparação

# %%
bruto = pd.read_csv(SRC, sep=";")
R["bruto"] = {"linhas": len(bruto), "colunas": bruto.shape[1], "casos": int(bruto.CASO.nunique()),
              "atividades": int(bruto.ATIVIDADE.nunique()), "recursos": int(bruto.RECURSO.nunique())}
d = bruto.copy()
d["INICIO"] = pd.to_datetime(d.INICIO); d["FIM"] = pd.to_datetime(d.FIM)
d = d.sort_values(["CASO", "INICIO", "FIM"], kind="stable").reset_index(drop=True)
d["dur_h"] = (d.FIM - d.INICIO).dt.total_seconds() / 3600
REP_INT = ["InternRepair", "ImmediateRepair"]
REP_ALL = REP_INT + ["ExternRepair"]

# Pseudonimização dos executores (teste 8, LGPD). Agrupa por papel, sem ordem de desempenho.
papel = {"Dian": "Atendimento", "Monica": "Atendimento", "FixIt": "Terceiro", "DoIt": "Terceiro", "System": "Sistema"}
tipo_tec = (d[d.ATIVIDADE == "Survey"].merge(d[d.ATIVIDADE == "MakeTicket"][["CASO", "RepairType"]], on="CASO",
            suffixes=("", "_t")).groupby("RECURSO").RepairType_t.agg(lambda s: s.mode()[0]))
pseudo = {"System": "Sistema"}
for grupo, membros in [("Atendente", ["Dian", "Monica"]), ("Terceiro", ["DoIt", "FixIt"])]:
    for i, m in enumerate(sorted(membros), 1): pseudo[m] = f"{grupo} {i}"
for t in ["B", "E", "P"]:
    for i, m in enumerate(sorted(tipo_tec[tipo_tec == t].index), 1):
        pseudo[m] = f"Técnico {t}{i}"; papel[m] = f"Técnico {t}"
d["EXECUTOR"] = d.RECURSO.map(pseudo); d["PAPEL"] = d.RECURSO.map(papel)
R["pseudonimos"] = len(pseudo)

# Tabela de casos (uma linha por chamado)
g = d.groupby("CASO")
cs = pd.DataFrame({"ini": g.INICIO.min(), "fim": g.FIM.max(), "canal": g.contact.first(),
                   "tipo": g.RepairType.first(), "decisao_interna": g.RepairInternally.first(),
                   "estimado_min": g.EstimatedRepairTime.first(), "codigo": g.RepairCode.first()})
seq = g.ATIVIDADE.apply(list)
cs["variante"] = seq.apply(lambda a: " > ".join(a))
cs["local_errado"] = seq.apply(lambda a: "InformClientWrongPlace" in a)
cs["n_reparos"] = seq.apply(lambda a: sum(x in REP_ALL for x in a))
cs["primeiro_reparo"] = seq.apply(lambda a: next((x for x in a if x in REP_ALL), None))
cs["ultimo_reparo"] = seq.apply(lambda a: next((x for x in a[::-1] if x in REP_ALL), None))
cs["lead_h"] = (cs.fim - cs.ini).dt.total_seconds() / 3600
cs["trabalho_h"] = d[~d.RECURSO.isin(["System"])].groupby("CASO").dur_h.sum().reindex(cs.index).fillna(0)
rep = cs[~cs.local_errado].copy()  # chamados que entraram no processo de reparo

# %% [markdown]
# ## 2. Ficha de qualidade do log (os oito testes da Aula 1)

# %%
inicio = seq.apply(lambda a: a[0]); fim = seq.apply(lambda a: a[-1])
t1 = int((inicio != "FirstContact").sum())
t2 = int((~fim.isin(["TicketReady", "InformClientWrongPlace"])).sum())
emp = d.groupby(["CASO", "INICIO"]).size(); casos_emp = emp[emp > 1].reset_index().CASO.nunique()
emp_par = d.assign(prox=g.ATIVIDADE.shift(-1), pini=g.INICIO.shift(-1))
emp_par = emp_par[emp_par.INICIO == emp_par.pini].groupby(["ATIVIDADE", "prox"]).size().sort_values(ascending=False)
seg_zero = bool((d.INICIO.dt.second == 0).all() and (d.FIM.dt.second == 0).all())
rept = d.groupby(["CASO", "ATIVIDADE"]).size(); rep_mesma = rept[rept > 1].reset_index().CASO.nunique()
mais_um_reparo = int((rep.n_reparos > 1).sum())
dias_entrada = cs.ini.dt.floor("D").value_counts().sort_index()
zero_dur = d[d.dur_h == 0].ATIVIDADE.value_counts()
ficha = pd.DataFrame([
    [1, "Casos sem início esperado (FirstContact)", f"{t1} casos (0%)", "Não", "Nenhuma ação"],
    [2, "Casos sem fim esperado (TicketReady ou local errado)", f"{t2} casos; 73 terminam em InformClientWrongPlace (fim legítimo)", "Não",
     "Separar os 73 do cálculo de prazo de reparo"],
    [3, "Eventos empatados no tempo", f"{casos_emp} casos com empate; pares mais comuns: " + ", ".join(f"{a} e {b} ({n})" for (a, b), n in emp_par.head(3).items()), "Baixa",
     "Ordenar por início e fim; empates são registros automáticos, não mudam o tempo"],
    [4, "Granularidade do horário", "Minuto (segundos sempre 00); início e fim por evento", "Baixa",
     "Suficiente para medir horas; não serve para etapas de segundos"],
    [5, "Retrabalho", f"{rep_mesma} casos repetem a mesma atividade; {mais_um_reparo} ({mais_um_reparo/len(rep)*100:.1f}%)".replace(".", ",") + f" têm mais de um reparo", "Média",
     "Medir as duas definições e declarar qual se usa"],
    [6, "Cobertura no tempo", f"Datas em 1969/1970 (época Unix): base deslocada ou simulada; entradas só em {len(dias_entrada)} dias", "Alta",
     "Sem análise de calendário; resultado vale para um pico de 8 dias"],
    [7, "Nomes sujos ou duplicados", f"{d.ATIVIDADE.nunique()} atividades e {d.RECURSO.nunique()} executores, sem duplicatas de grafia", "Não",
     "Nenhuma ação"],
    [8, "Identificação de pessoas (LGPD)", "Primeiro nome de 15 executores", "Média",
     "Pseudonimizados por papel (Técnico E1, Atendente 1)"],
], columns=["#", "Teste", "Achado (com número)", "Grave?", "O que fazer"])
ficha.to_csv(OUT / "ficha_qualidade.csv", sep=";", index=False, encoding="utf-8-sig")
R["qualidade"] = {"t1": t1, "t2": t2, "local_errado": int(cs.local_errado.sum()), "casos_empate": int(casos_emp),
                  "seg_zero": seg_zero, "rep_mesma_ativ": int(rep_mesma), "mais_um_reparo": mais_um_reparo,
                  "dias_entrada": int(len(dias_entrada)), "data_min": str(d.INICIO.min()), "data_max": str(d.FIM.max()),
                  "zero_dur": {k: int(v) for k, v in zero_dur.items()},
                  "arrange_max_h": round(float(d[d.ATIVIDADE == "ArrangeSurvey"].dur_h.max()), 1),
                  "arrange_med_min": round(float(d[d.ATIVIDADE == "ArrangeSurvey"].dur_h.median() * 60), 1),
                  "eventos_sistema_pct": round(float((d.RECURSO == "System").mean() * 100), 1)}

# Log preparado (o que foi usado na análise): pseudonimizado, ordenado, com fase de negócio
FASE = {"FirstContact": "Contato", "InformClientWrongPlace": "Local errado", "MakeTicket": "Abertura e agendamento",
        "ArrangeSurvey": "Abertura e agendamento", "InformClientSurvey": "Abertura e agendamento", "Survey": "Vistoria",
        "InternRepair": "Reparo interno", "ImmediateRepair": "Reparo interno", "ExternRepair": "Reparo externo",
        "RepairReady": "Encerramento", "ReadyInformClient": "Encerramento", "SendTicketToFinAdmin": "Encerramento",
        "TicketReady": "Encerramento"}
d["FASE"] = d.ATIVIDADE.map(FASE)
prep = d[["CASO", "ATIVIDADE", "FASE", "EXECUTOR", "PAPEL", "INICIO", "FIM", "EstimatedRepairTime", "RepairCode",
          "RepairInternally", "RepairOK", "RepairType", "contact", "objectKey"]]
prep.to_csv(OUT / "Reparos-EventLog-preparado.csv", sep=";", index=False, encoding="utf-8-sig")

log = pm4py.format_dataframe(d.rename(columns={"RECURSO": "_rec"}), case_id="CASO", activity_key="ATIVIDADE",
                             timestamp_key="FIM", start_timestamp_key="INICIO")
log["org:resource"] = log["EXECUTOR"]
pm4py.write_xes(pm4py.convert_to_event_log(log[["case:concept:name", "concept:name", "time:timestamp",
                "start_timestamp", "org:resource", "FASE"]]), str(OUT / "Reparos-EventLog-preparado.xes"))

# %% [markdown]
# ## 3. Descoberta: variantes e mapa em dois níveis

# %%
vc = cs.variante.value_counts(); cob = vc.cumsum() / vc.sum()
R["variantes"] = {"total": int(len(vc)), "p50": int((cob < .5).sum() + 1), "p80": int((cob < .8).sum() + 1),
                  "p95": int((cob < .95).sum() + 1), "top1_pct": round(float(vc.iloc[0] / vc.sum() * 100), 1),
                  "unico_reparo_pct": round(float((rep.n_reparos == 1).mean() * 100), 1)}
# variante "fases": o que a diretoria precisa ver
fs = d.groupby("CASO").FASE.apply(lambda a: " > ".join(pd.Series(list(a)).loc[lambda s: s != s.shift()]))
R["variantes_fases"] = {k: int(v) for k, v in fs.value_counts().items()}

fig, ax = plt.subplots(figsize=(5.2, 2.5))
x = np.arange(1, len(cob) + 1)
ax.step(x, cob.values * 100, where="post", color=COR["B"], lw=2)
for lim in (50, 80, 95):
    k = int((cob < lim / 100).sum() + 1)
    ax.plot([k], [cob.iloc[k - 1] * 100], "o", ms=5, color=COR["B"])
    ax.annotate(f"{lim}%: {k} variantes", (k, cob.iloc[k - 1] * 100), xytext=(6, -12), textcoords="offset points",
                fontsize=8, color=TXT)
ax.set_xlabel("Variantes, da mais frequente para a menos frequente"); ax.set_ylabel("% dos chamados")
ax.set_ylim(0, 102); ax.set_xticks(range(0, 21, 5))
ax.set_title("Cobertura acumulada das 20 variantes", loc="left")
fig.tight_layout(); fig.savefig(FIG / "fig_variantes_cobertura.png", dpi=200); plt.close(fig)

# Nível operação: DFG completo do PM4Py (frequência e tempo)
dfg, sa, ea = pm4py.discover_dfg(log)
pm4py.save_vis_dfg(dfg, sa, ea, str(FIG / "fig_mapa_operacao_frequencia.png"), rankdir="TB")
pdfg, sa2, ea2 = pm4py.discover_performance_dfg(log)
pm4py.save_vis_performance_dfg(pdfg, sa2, ea2, str(FIG / "fig_mapa_operacao_tempo.png"), aggregation_measure="median",
                               rankdir="TB")

# Nível operação, no mesmo estilo do mapa da diretoria: atividade a atividade, frequência e espera mediana
ev = d.assign(prox=d.groupby("CASO").ATIVIDADE.shift(-1), pini=d.groupby("CASO").INICIO.shift(-1))
ev["esp"] = (ev.pini - ev.FIM).dt.total_seconds() / 3600
arc_op = ev.dropna(subset=["prox"]).groupby(["ATIVIDADE", "prox"]).agg(n=("CASO", "size"), med=("esp", "median"))
dop = graphviz.Digraph(format="png", graph_attr={"rankdir": "TB", "fontname": "Arial", "nodesep": "0.3", "ranksep": "0.32",
                       "dpi": "200", "pad": "0.1"},
                       node_attr={"shape": "box", "style": "rounded,filled", "fontname": "Arial", "fontsize": "10",
                                  "color": "#9a9a9a", "fillcolor": "#eef4fc", "fontcolor": TXT, "height": "0.3"},
                       edge_attr={"fontname": "Arial", "fontsize": "8", "color": "#8a8a8a", "fontcolor": TXT})
for a_, n_ in d.ATIVIDADE.value_counts().items():
    dop.node(a_, f"{a_} ({n_})", fillcolor="#fde7dc" if a_ in ("ExternRepair", "InformClientWrongPlace") else "#eef4fc")
mxo = arc_op.n.max()
for (a_, b_), r in arc_op.iterrows():
    lab = f"{int(r.n)} · {r.med:.0f} h" if r.med >= 1 else f"{int(r.n)}"
    dop.edge(a_, b_, label=lab, penwidth=f"{0.6 + 3.5 * r.n / mxo:.1f}", color=COR["E"] if r.med >= 24 else "#8a8a8a")
dop.render(str(FIG / "fig_mapa_operacao"), cleanup=True)
R["arcos_operacao"] = {f"{a_} > {b_}": {"n": int(r.n), "espera_med_h": round(float(r.med), 1)} for (a_, b_), r in arc_op.iterrows()}

# Nível diretoria: fases de negócio, frequência e espera mediana entre fases
dfase = d.copy()
dfase["bloco"] = (dfase.FASE != dfase.groupby("CASO").FASE.shift()).cumsum()
fb = dfase.groupby(["CASO", "bloco"]).agg(FASE=("FASE", "first"), ini=("INICIO", "min"), fim=("FIM", "max")).reset_index()
fb["prox"] = fb.groupby("CASO").FASE.shift(-1); fb["pini"] = fb.groupby("CASO").ini.shift(-1)
fb["espera_h"] = (fb.pini - fb.fim).dt.total_seconds() / 3600
arcos = fb.dropna(subset=["prox"]).groupby(["FASE", "prox"]).agg(n=("CASO", "size"), med=("espera_h", "median"))
nos = fb.groupby("FASE").CASO.nunique()
dot = graphviz.Digraph(format="png", graph_attr={"rankdir": "LR", "fontname": "Arial", "nodesep": "0.35",
                       "ranksep": "0.45", "dpi": "200", "pad": "0.15"},
                       node_attr={"shape": "box", "style": "rounded,filled", "fontname": "Arial", "fontsize": "11",
                                  "color": "#9a9a9a", "fillcolor": "#eef4fc", "fontcolor": TXT},
                       edge_attr={"fontname": "Arial", "fontsize": "9", "color": "#8a8a8a", "fontcolor": TXT})
for f, n in nos.items():
    cor = "#fde7dc" if f in ("Local errado", "Reparo externo") else "#eef4fc"
    dot.node(f, f"{f}\n{n} chamados", fillcolor=cor)
mx = arcos.n.max()
for (a, b), r in arcos.iterrows():
    lab = f"{int(r.n)}\nespera {r.med:.0f} h" if r.med >= 1 else f"{int(r.n)}"
    w = 1 + 4 * r.n / mx
    cor = COR["E"] if r.med >= 24 else "#8a8a8a"
    dot.edge(a, b, label=lab, penwidth=f"{w:.1f}", color=cor, style="dashed" if a == b else "solid")
dot.render(str(FIG / "fig_mapa_diretoria"), cleanup=True)
R["mapa_fases"] = {f"{a} > {b}": {"n": int(r.n), "espera_med_h": round(float(r.med), 1)} for (a, b), r in arcos.iterrows()}

# %% [markdown]
# ## 4. Conformidade

# %%
# 4a. Modelo de referência (o processo como deveria ser): um único reparo, encerramento com aviso e financeiro em paralelo
tree = pm4py.parse_process_tree(
    "-> ('FirstContact', X ('InformClientWrongPlace', -> ('MakeTicket', 'ArrangeSurvey', 'InformClientSurvey', 'Survey', "
    "X ('InternRepair', 'ImmediateRepair', 'ExternRepair'), 'RepairReady', + ('ReadyInformClient', 'SendTicketToFinAdmin'), "
    "'TicketReady')))")
net, im, fm = pm4py.convert_to_petri_net(tree)
pm4py.save_vis_petri_net(net, im, fm, str(FIG / "fig_modelo_referencia_petri.png"), rankdir="LR")
al = pm4py.conformance_diagnostics_alignments(log, net, im, fm)
fit_alin = pm4py.fitness_alignments(log, net, im, fm)
conf = sum(1 for a in al if a["fitness"] == 1.0)
prec = pm4py.precision_alignments(log, net, im, fm)
desvios = {}
for a in al:
    for m, l in a["alignment"]:
        if m != l and m != ">>" and m is not None:
            desvios[f"log sem modelo: {m}"] = desvios.get(f"log sem modelo: {m}", 0) + 1
        elif m != l and l != ">>" and l is not None and m == ">>":
            desvios[f"modelo sem log: {l}"] = desvios.get(f"modelo sem log: {l}", 0) + 1
R["alinhamento"] = {"casos": len(al), "conformes": conf, "conformes_pct": round(conf / len(al) * 100, 1),
                    "fitness": round(float(fit_alin["log_fitness"]), 3), "precisao": round(float(prec), 3),
                    "desvios": dict(sorted(desvios.items(), key=lambda kv: -kv[1]))}

# 4b. Regras de negócio, cada uma medida sobre os chamados aplicáveis
rp = d[d.ATIVIDADE.isin(REP_ALL)].copy()
rp["ordem"] = rp.groupby("CASO").cumcount(); rp["n"] = rp.groupby("CASO").CASO.transform("size")
seg = pd.DataFrame({
    "ics": d[d.ATIVIDADE == "InformClientSurvey"].groupby("CASO").INICIO.min(),
    "sv_ini": d[d.ATIVIDADE == "Survey"].groupby("CASO").INICIO.min(),
    "sv_fim": d[d.ATIVIDADE == "Survey"].groupby("CASO").FIM.max(),
    "rep_ini": rp.groupby("CASO").INICIO.min(), "rep_fim": rp.groupby("CASO").FIM.max(),
    "ric": d[d.ATIVIDADE == "ReadyInformClient"].groupby("CASO").INICIO.min(),
    "tr": d[d.ATIVIDADE == "TicketReady"].groupby("CASO").INICIO.min()})
rep = rep.join(seg)
rep["espera_vistoria_h"] = (rep.sv_ini - rep.ics).dt.total_seconds() / 3600
real_int = d[d.ATIVIDADE.isin(REP_INT)].groupby("CASO").dur_h.sum() * 60
rep["reparo_int_min"] = real_int

regras = []
# R1: decisão "interno" da vistoria deve ser cumprida sem acionar terceiro
ap = rep[rep.decisao_interna == True]; v = ap[ap.ultimo_reparo == "ExternRepair"]
regras.append({"id": "R1", "regra": "Decisão interna da vistoria resolvida sem terceiro", "aplicaveis": len(ap),
               "violacoes": len(v), "exposto": f"{len(v)} acionamentos de terceiro não previstos",
               "horas_perdidas": round(float(rp[rp.CASO.isin(v.index) & (rp.ordem < rp.n - 1)].dur_h.sum()), 1)})
# R2: um único reparo por chamado (primeira tentativa resolve)
v2 = rep[rep.n_reparos > 1]; perd = rp[rp.ordem < rp.n - 1]
regras.append({"id": "R2", "regra": "Chamado resolvido com um único reparo", "aplicaveis": len(rep), "violacoes": len(v2),
               "exposto": f"{len(perd)} reparos sem efeito, {perd.dur_h.sum():.0f} h de técnico",
               "horas_perdidas": round(float(perd.dur_h.sum()), 1)})
# R3: reparo interno executado dentro do tempo estimado na vistoria
ap3 = rep[rep.reparo_int_min.notna() & rep.estimado_min.notna() & (rep.decisao_interna == True)]
exc = (ap3.reparo_int_min - ap3.estimado_min); v3 = ap3[exc > 0]
regras.append({"id": "R3", "regra": "Reparo interno dentro do tempo estimado na vistoria", "aplicaveis": len(ap3),
               "violacoes": len(v3), "exposto": f"{exc[exc>0].sum()/60:.0f} h acima do estimado",
               "horas_perdidas": round(float(exc[exc > 0].sum() / 60), 1)})
# R4: vistoria realizada em até 48 h depois de o cliente ser avisado do agendamento (SLA proposto, premissa)
SLA = 48
v4 = rep[rep.espera_vistoria_h > SLA]
regras.append({"id": "R4", "regra": f"Vistoria em até {SLA} h após o aviso ao cliente", "aplicaveis": len(rep),
               "violacoes": len(v4), "exposto": f"{(v4.espera_vistoria_h - SLA).sum()/24:.0f} chamado-dias além do prazo",
               "horas_perdidas": round(float((v4.espera_vistoria_h - SLA).sum()), 1)})
# R5: cliente avisado antes ou no mesmo minuto do encerramento do ticket (controle)
v5 = rep[rep.ric > rep.tr]
regras.append({"id": "R5", "regra": "Cliente avisado até o encerramento do ticket", "aplicaveis": len(rep),
               "violacoes": len(v5), "exposto": "nenhum", "horas_perdidas": 0.0})
for r in regras: r["pct"] = round(r["violacoes"] / r["aplicaveis"] * 100, 1)
R["regras"] = regras
pd.DataFrame(regras).to_csv(OUT / "conformidade_regras.csv", sep=";", index=False, encoding="utf-8-sig")

# Detalhe das regras: onde a violação se concentra
rep["r2"] = rep.n_reparos > 1; rep["r1"] = (rep.decisao_interna == True) & (rep.ultimo_reparo == "ExternRepair")
R["r2_por_codigo"] = rep.groupby("codigo").agg(n=("r2", "size"), pct=("r2", "mean")).assign(pct=lambda x: (x.pct*100).round(1)).reset_index().to_dict("records")
R["r2_por_primeiro"] = rep.groupby("primeiro_reparo").agg(n=("r2", "size"), pct=("r2", "mean"), r1=("r1", "mean")).assign(
    pct=lambda x: (x.pct*100).round(1), r1=lambda x: (x.r1*100).round(1)).reset_index().to_dict("records")
R["r2_por_tipo"] = rep.groupby("tipo").agg(n=("r2", "size"), pct=("r2", "mean")).assign(pct=lambda x: (x.pct*100).round(1)).reset_index().to_dict("records")
R["r2_lead"] = {"um": q(rep[~rep.r2].lead_h), "mais": q(rep[rep.r2].lead_h)}
R["r3_excesso_min"] = q(exc[exc > 0])
R["r3_por_rep"] = {k: round(float(v * 100), 1) for k, v in
                   ap3.assign(v=exc > 0).groupby("primeiro_reparo").v.mean().items()}
R["r4_por_tipo"] = rep.assign(v=rep.espera_vistoria_h > SLA).groupby("tipo").v.mean().mul(100).round(1).to_dict()
R["externo_duracao_zero"] = int((d[d.ATIVIDADE == "ExternRepair"].dur_h == 0).sum())

# %% [markdown]
# ## 5. Desempenho

# %%
H = lambda a, b: (rep[b] - rep[a]).dt.total_seconds() / 3600
etapas = pd.DataFrame({
    "Abertura e agendamento": H("ini", "ics"), "Espera pela vistoria": H("ics", "sv_ini"),
    "Vistoria": H("sv_ini", "sv_fim"), "Espera pelo reparo": H("sv_fim", "rep_ini"),
    "Reparo(s)": H("rep_ini", "rep_fim"), "Encerramento": H("rep_fim", "fim")})
assert (etapas.sum(axis=1) - rep.lead_h).abs().max() < 1e-6
rep["eficiencia"] = rep.trabalho_h / rep.lead_h
R["lead"] = q(rep.lead_h); R["lead_dias"] = {k: round(v / 24, 1) for k, v in q(rep.lead_h).items() if k != "n"}
R["trabalho"] = q(rep.trabalho_h); R["espera"] = q(rep.lead_h - rep.trabalho_h)
R["eficiencia_mediana_pct"] = round(float(rep.eficiencia.median() * 100), 1)
R["eficiencia_agregada_pct"] = round(float(rep.trabalho_h.sum() / rep.lead_h.sum() * 100), 1)
R["etapas"] = {c: {**q(etapas[c]), "pct_tempo_total": round(float(etapas[c].sum() / rep.lead_h.sum() * 100), 1)} for c in etapas}
R["lead_tipo"] = {t: q(rep[rep.tipo == t].lead_h) for t in "BEP"}
R["etapas_tipo"] = {t: {c: q(etapas.loc[rep.tipo == t, c]) for c in etapas} for t in "BEP"}
R["pct_espera_vistoria_tipo"] = {t: round(float(etapas.loc[rep.tipo == t, "Espera pela vistoria"].sum() /
                                 rep[rep.tipo == t].lead_h.sum() * 100), 1) for t in "BEP"}
R["trabalho_tipo"] = {t: q(rep[rep.tipo == t].trabalho_h) for t in "BEP"}

# Figura: composição do tempo por tipo (participação de cada etapa no tempo total)
cores_et = {"Abertura e agendamento": "#c9c9c9", "Espera pela vistoria": COR["E"], "Vistoria": "#6fa8e8",
            "Espera pelo reparo": "#f7b48f", "Reparo(s)": COR["B"], "Encerramento": "#9a9a9a"}
med_tipo = pd.DataFrame({t: etapas[rep.tipo == t].mean() for t in "BEP"}).T  # média por etapa soma a média do lead
fig, ax = plt.subplots(figsize=(6.6, 2.7))
esq = np.zeros(3)
for c in etapas.columns:
    v = med_tipo[c].values
    ax.barh([f"{NOME_TIPO[t]} ({(rep.tipo==t).sum()})" for t in "BEP"], v, left=esq, color=cores_et[c], label=c,
            edgecolor="white", linewidth=1.5, height=0.6)
    for i, (l, w) in enumerate(zip(esq, v)):
        if w > 18: ax.text(l + w / 2, i, f"{w:.0f} h", ha="center", va="center", fontsize=8, color=TXT)
    esq += v
ax.set_xlabel("Horas (média por chamado; a soma das etapas é o lead time médio)")
ax.legend(ncol=3, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.32))
ax.set_title("Onde o tempo do chamado é gasto, por tipo de equipamento", loc="left")
ax.grid(axis="y", visible=False); ax.invert_yaxis()
fig.tight_layout(); fig.savefig(FIG / "fig_composicao_tempo_tipo.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Fila e capacidade por grupo de técnicos
d_rep = d.join(cs[["tipo"]], on="CASO")
tec = d_rep[d_rep.PAPEL.str.startswith("Técnico", na=False)]
cap = tec.groupby("PAPEL").agg(pessoas=("EXECUTOR", "nunique"), horas=("dur_h", "sum"))
janela_ent = (rep.ini.max() - rep.ini.min()).total_seconds() / 3600
trab_tec = d_rep[d_rep.ATIVIDADE.isin(["Survey"] + REP_INT)].groupby("CASO").dur_h.sum()
rep["trab_tec_h"] = trab_tec
util = {}
for t in "BEP":
    sub = rep[rep.tipo == t]
    lam = len(sub) / (janela_ent / 24)                  # chamados por dia no período de entrada
    s = sub.trab_tec_h.mean()                           # horas de técnico por chamado
    c = int(cap.loc[f"Técnico {t}", "pessoas"])
    ocup = tec[tec.PAPEL == f"Técnico {t}"].groupby("EXECUTOR").agg(h=("dur_h", "sum"), a=("INICIO", "min"), b=("FIM", "max"))
    ocup["span"] = (ocup.b - ocup.a).dt.total_seconds() / 3600
    util[t] = {"pessoas": c, "chamados": len(sub), "chegada_dia": round(lam, 1), "horas_por_chamado": round(float(s), 2),
               "demanda_h_dia": round(lam * s, 1), "capacidade_h_dia": c * 24,
               "carga_pct": round(lam * s / (c * 24) * 100), "capacidade_chamados_dia": round(c * 24 / s, 1),
               "ocupacao_observada_pct": round(float(ocup.h.sum() / ocup.span.sum() * 100)),
               "ultimo_reparo": str(rep[rep.tipo == t].rep_fim.max())}
R["capacidade"] = util; R["janela_entrada_dias"] = round(janela_ent / 24, 1)

# Espera pela vistoria segundo o dia de entrada (a fila crescendo) e chamados em andamento
rep["dia"] = (rep.ini - rep.ini.min()).dt.total_seconds() // 86400 + 1
rep["dia"] = rep.dia.clip(upper=8).astype(int)
fila = rep.groupby(["tipo", "dia"]).espera_vistoria_h.median().unstack(0)
R["fila_por_dia"] = {t: {int(k): round(float(v), 1) for k, v in fila[t].items()} for t in "BEP"}
horas = pd.date_range(rep.ini.min().floor("h"), rep.fim.max().ceil("h"), freq="h")
wip = pd.DataFrame({t: [((rep.tipo == t) & (rep.ini <= h) & (rep.fim > h)).sum() for h in horas] for t in "BEP"}, index=horas)
lam_tot = len(rep) / ((rep.fim.max() - rep.ini.min()).total_seconds() / 3600)
R["little"] = {"wip_medio": round(float(wip.sum(axis=1).mean()), 1), "chegadas_h": round(lam_tot, 3),
               "lead_medio_h": round(float(rep.lead_h.mean()), 1),
               "little": round(float(lam_tot * rep.lead_h.mean()), 1), "wip_max": int(wip.sum(axis=1).max()),
               "wip_max_tipo": {t: int(wip[t].max()) for t in "BEP"}}

fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
ax = axs[0]
for t in "BEP":
    ax.plot(fila.index, fila[t], marker="o", ms=4, lw=2, color=COR[t], label=NOME_TIPO[t])
    ax.annotate(NOME_TIPO[t], (fila.index[-1], fila[t].iloc[-1]), xytext=(4, 0), textcoords="offset points",
                fontsize=8, color=TXT, va="center")
ax.set_xlabel("Dia de entrada do chamado"); ax.set_ylabel("Espera mediana (h)")
ax.set_title("Espera pela vistoria", loc="left"); ax.set_xlim(0.7, 8.3); ax.set_xticks(range(1, 8))
ax = axs[1]
dias = (wip.index - wip.index[0]).total_seconds() / 86400
for t in "BEP":
    ax.plot(dias, wip[t], lw=1.6, color=COR[t], label=NOME_TIPO[t])
ax.axvline(janela_ent / 24, color=TXT2, lw=0.8, ls="--")
ax.text(janela_ent / 24 - 0.3, wip.values.max() * 1.0, "fim das\nentradas", fontsize=7, color=TXT2, va="top", ha="right")
ax.set_xlabel("Dias desde o primeiro chamado"); ax.set_ylabel("Chamados em andamento")
ax.set_title("Estoque de chamados abertos", loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(FIG / "fig_fila_e_estoque.png", dpi=200); plt.close(fig)

# Retrabalho: dose de reparos x prazo e horas
R["retrabalho_horas"] = {"reparos_sem_efeito": int(len(perd)), "horas": round(float(perd.dur_h.sum()), 1),
                         "por_atividade": perd.groupby("ATIVIDADE").dur_h.agg(["count", "sum"]).round(1).to_dict("index"),
                         "pct_horas_reparo": round(float(perd.dur_h.sum() / d[d.ATIVIDADE.isin(REP_INT)].dur_h.sum() * 100), 1)}

# Passagem de bastão vistoria -> reparo (pessoas, sem ranking)
sv_ex = d[d.ATIVIDADE == "Survey"].set_index("CASO").EXECUTOR
r1_ex = rp[rp.ordem == 0].set_index("CASO").EXECUTOR
rep["mesmo_tecnico"] = (sv_ex.reindex(rep.index) == r1_ex.reindex(rep.index))
rep["espera_reparo_h"] = etapas["Espera pelo reparo"]
mt = rep[rep.decisao_interna == True].groupby(["tipo", "mesmo_tecnico"]).agg(
    n=("lead_h", "size"), espera_reparo_med=("espera_reparo_h", "median"), espera_reparo_p90=("espera_reparo_h", lambda x: x.quantile(.9)),
    r2=("r2", "mean"))
R["bastao"] = {f"{t}|{'mesmo' if m else 'outro'}": {k: round(float(v), 2) for k, v in r.items()} for (t, m), r in mt.iterrows()}
R["bastao_geral_mesmo_pct"] = round(float(rep[rep.decisao_interna == True].mesmo_tecnico.mean() * 100), 1)

# %% [markdown]
# ## 6. Simulação: realocar técnicos do tipo B para o tipo E (fila FIFO, trabalho contínuo, como no log)

# %%
def simula(jobs, servidores):
    j = jobs.sort_values("arr"); t0 = j.arr.min()
    a = ((j.arr - t0).dt.total_seconds() / 3600).values; s = j.svc.values
    livre = [0.0] * servidores; heapq.heapify(livre); fim = []
    for ai, si in zip(a, s):
        f = heapq.heappop(livre); st = max(f, ai); fim.append(st + si - ai); heapq.heappush(livre, st + si)
    return pd.Series(fim, index=j.index)  # horas do aviso de vistoria ao fim do trabalho do técnico

jobs = pd.DataFrame({"arr": rep.ics, "svc": rep.trab_tec_h, "tipo": rep.tipo})
real = (rep.rep_fim - rep.ics).dt.total_seconds() / 3600
val = {}
for t in "BE":
    sim = simula(jobs[jobs.tipo == t], util[t]["pessoas"])
    val[t] = {"simulado": q(sim), "real": q(real[rep.tipo == t])}
R["sim_validacao"] = val
cen = {}
fecha = etapas["Encerramento"].median()
for k in (1, 2):
    e = simula(jobs[jobs.tipo == "E"], util["E"]["pessoas"] + k); b = simula(jobs[jobs.tipo == "B"], util["B"]["pessoas"] - k)
    base_e = simula(jobs[jobs.tipo == "E"], util["E"]["pessoas"]); base_b = simula(jobs[jobs.tipo == "B"], util["B"]["pessoas"])
    cen[k] = {"E": q(e), "B": q(b), "E_base": q(base_e), "B_base": q(base_b),
              "E_reducao_mediana_pct": round(float((1 - e.median() / base_e.median()) * 100)),
              "E_reducao_p90_pct": round(float((1 - e.quantile(.9) / base_e.quantile(.9)) * 100)),
              "lead_E_estimado": q(rep[rep.tipo == "E"].lead_h - real[rep.tipo == "E"] + e.reindex(rep[rep.tipo == "E"].index)),
              "lead_B_estimado": q(rep[rep.tipo == "B"].lead_h - real[rep.tipo == "B"] + b.reindex(rep[rep.tipo == "B"].index))}
    if k == 1: sim_e1 = e
    if k == 2: sim_e2 = e
R["cenarios"] = cen

fig, ax = plt.subplots(figsize=(5.6, 2.5))
base = simula(jobs[jobs.tipo == "E"], 4)
dados_box = [real[rep.tipo == "E"], base, sim_e1, sim_e2]
nomes = ["Real (log)", "Simulado: 4 técnicos", "Simulado: 5 técnicos", "Simulado: 6 técnicos"]
bp = ax.boxplot(dados_box, vert=False, widths=0.5, patch_artist=True, showfliers=False,
                medianprops={"color": TXT, "lw": 1.5}, whis=(10, 90))
for i, b in enumerate(bp["boxes"]):
    b.set_facecolor("#e9e9e9" if i < 2 else "#fde7dc"); b.set_edgecolor(TXT2)
for i, s in enumerate(dados_box, 1):
    ax.text(s.quantile(.9) + 6, i, f"mediana {s.median():.0f} h · p90 {s.quantile(.9):.0f} h", va="center", fontsize=7.5, color=TXT)
ax.set_yticklabels(nomes); ax.invert_yaxis(); ax.set_xlim(0, 440)
ax.set_xlabel("Horas do aviso de vistoria ao fim do reparo\n(caixa: p25 a p75; linhas: p10 a p90)")
ax.set_title("Tipo E: efeito de mover técnicos do tipo B", loc="left"); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig(FIG / "fig_simulacao_capacidade.png", dpi=200); plt.close(fig)

# Gráfico de pontos (dotted chart) dos 100 chamados mais longos: a tela "casos no tempo"
top = rep.sort_values("lead_h", ascending=False).head(100).index
dd = d[d.CASO.isin(top)].join(cs[["tipo"]], on="CASO")
ordem = {c: i for i, c in enumerate(rep.loc[top].sort_values("ini").index)}
t0 = d.INICIO.min()
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for t in sorted(dd.tipo.unique()):
    s = dd[dd.tipo == t]
    ax.scatter((s.INICIO - t0).dt.total_seconds() / 86400, s.CASO.map(ordem), s=4, color=COR[t], label=NOME_TIPO[t])
ax.set_xlabel("Dias desde o primeiro chamado"); ax.set_ylabel("Chamado (ordem de entrada)")
ax.set_title("Os 100 chamados mais longos: um ponto por evento", loc="left"); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(FIG / "fig_casos_no_tempo.png", dpi=200); plt.close(fig)
R["top100_tipo"] = rep.loc[top].tipo.value_counts().to_dict()

# %%
rep.drop(columns=["variante"]).to_csv(OUT / "tabela_chamados.csv", sep=";", encoding="utf-8-sig")
with open(OUT / "resultados.json", "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str)[:20000])
