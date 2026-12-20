"""Projeto Probest - NDT M-Lab: EDA, MLE, inferencia Bayesiana conjugada e LRT.

Uso: python analise.py   (le ndt_tests_corrigido.csv, escreve figs/ e tex/)
Dependencias: numpy, pandas, scipy, matplotlib
"""
import os, re, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, special, optimize

SEED = 2026
NT = 1000                       # pacotes por teste (conversao fracao -> contagem)
A, B = "client05", "client12"   # clientes selecionados
COL = {A: "#c0392b", B: "#2471a3"}
os.makedirs("figs", exist_ok=True); os.makedirs("tex", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .25, "figure.dpi": 110})

# ---------------------------------------------------------------- dados
raw = pd.read_csv("ndt_tests_corrigido.csv")
num = ["download_throughput_bps", "rtt_download_sec", "upload_throughput_bps",
       "rtt_upload_sec", "packet_loss_percent"]
bad = (raw[num] < 0).any(axis=1) | raw[num].isna().any(axis=1)
df = raw[~bad].copy().reset_index(drop=True)
df["timestamp"] = pd.to_datetime(df.timestamp)
df["dl"] = df.download_throughput_bps / 1e6      # Mbps
df["ul"] = df.upload_throughput_bps / 1e6        # Mbps
df["rd"] = df.rtt_download_sec * 1e3             # ms
df["ru"] = df.rtt_upload_sec * 1e3               # ms
df["loss"] = df.packet_loss_percent              # %
df["X"] = np.minimum(np.round(df.loss / 100 * NT), NT).astype(int)   # perdas em NT pacotes
VARS = ["dl", "ul", "rd", "ru", "loss"]
NAME = {"dl": "Throughput de download (Mbps)", "ul": "Throughput de upload (Mbps)",
        "rd": "RTT de download (ms)", "ru": "RTT de upload (ms)", "loss": "Perda de pacotes (\\%)"}
SHORT = {"dl": "Throughput down", "ul": "Throughput up", "rd": "RTT down", "ru": "RTT up", "loss": "Perda"}
R = {"n_raw": len(raw), "n": len(df), "n_removed": int(bad.sum()),
     "t0": str(df.timestamp.min()), "t1": str(df.timestamp.max()),
     "neg": {c: int((raw[c] < 0).sum()) for c in num}}


def W(path, text):
    """grava fragmento LaTeX com virgula decimal"""
    open(path, "w").write(re.sub(r"(?<=\d)\.(?=\d)", "{,}", text))


def fmt(x, d=4):
    """formata numero em LaTeX com d algarismos significativos"""
    if x == 0: return "0"
    s = f"{x:.{d}g}"
    if "e" in s:
        m, e = s.split("e"); return f"\\ensuremath{{{m}\\times10^{{{int(e)}}}}}"
    return s


# ---------------------------------------------------------------- EDA
def desc(s):
    return [len(s), s.mean(), s.median(), s.var(ddof=1), s.std(ddof=1),
            s.quantile(.10), s.quantile(.90), s.quantile(.99)]

eda_tex = []
for v in VARS:
    rows = []
    for key, lst in (("client", sorted(df.client.unique())), ("server", sorted(df.server.unique()))):
        for g in lst:
            rows.append((g, desc(df.loc[df[key] == g, v])))
        rows.append(("mid", None))
    rows.append(("Geral", desc(df[v])))
    t = ["\\begin{longtable}{lrrrrrrrr}",
         f"\\caption{{Estat\\'isticas descritivas: {NAME[v]}.}}\\label{{tab:eda_{v}}}\\\\",
         "\\toprule Grupo & $n$ & M\\'edia & Mediana & Vari\\^ancia & DP & $Q_{0,10}$ & $Q_{0,90}$ & $Q_{0,99}$\\\\\\midrule\\endfirsthead",
         "\\toprule Grupo & $n$ & M\\'edia & Mediana & Vari\\^ancia & DP & $Q_{0,10}$ & $Q_{0,90}$ & $Q_{0,99}$\\\\\\midrule\\endhead"]
    for g, d in rows:
        if g == "mid": t.append("\\midrule"); continue
        t.append(f"{g} & {d[0]} & " + " & ".join(fmt(x, 4) for x in d[1:]) + "\\\\")
    t.append("\\bottomrule\\end{longtable}")
    eda_tex.append("\n".join(t))
W("tex/eda_tabelas.tex", "\n\n".join(eda_tex))

# resumo por grupo (para a discussao)
summ = {}
for key in ("client", "server"):
    g = df.groupby(key)
    summ[key] = pd.DataFrame({"n": g.size(), "dl": g.dl.median(), "ul": g.ul.median(), "rd": g.rd.median(),
                              "ru": g.ru.median(), "rd_q99": g.rd.quantile(.99), "loss": g.loss.mean(),
                              "loss_med": g.loss.median(), "loss_q99": g.loss.quantile(.99),
                              "loss0": g.loss.apply(lambda s: (s == 0).mean())}).round(3)
    summ[key].to_csv(f"tex/resumo_{key}.csv")

sub = {c: df[df.client == c].reset_index(drop=True) for c in (A, B)}

# --- graficos exploratorios
fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
for a, v in zip(ax.flat, VARS):
    hi = df[v].quantile(.995)
    bins = np.linspace(0, hi, 40)
    for c in (A, B):
        a.hist(sub[c][v].clip(upper=hi), bins=bins, density=True, alpha=.55, color=COL[c], label=c)
    a.set_title(NAME[v].replace("\\%", "%"), fontsize=9); a.set_ylabel("densidade")
ax.flat[-1].axis("off"); ax.flat[0].legend(loc="upper center")
fig.tight_layout(); fig.savefig("figs/eda_hist.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(11, 3.2))
for a, v in zip(ax, VARS):
    bp = a.boxplot([sub[A][v], sub[B][v]], tick_labels=[A, B], patch_artist=True, flierprops=dict(markersize=2, alpha=.4))
    for p, c in zip(bp["boxes"], (A, B)): p.set_facecolor(COL[c]); p.set_alpha(.6)
    a.set_title(SHORT[v], fontsize=9); a.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("figs/eda_box.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for c in (A, B):
    ax[0].scatter(sub[c].loss, sub[c].dl, s=6, alpha=.45, color=COL[c], label=c)
    ax[1].scatter(sub[c].rd, sub[c].dl, s=6, alpha=.45, color=COL[c], label=c)
ax[0].set_xlabel("perda de pacotes (%)"); ax[0].set_ylabel("throughput de download (Mbps)")
ax[1].set_xlabel("RTT de download (ms)"); ax[1].set_ylabel("throughput de download (Mbps)")
ax[0].legend(); fig.tight_layout(); fig.savefig("figs/eda_scatter.png", dpi=170); plt.close(fig)
R["corr"] = {c: {"loss_dl": float(sub[c][["loss", "dl"]].corr().iloc[0, 1]),
                 "rd_dl": float(sub[c][["rd", "dl"]].corr().iloc[0, 1])} for c in (A, B)}
R["corr_all"] = {"loss_dl": float(df[["loss", "dl"]].corr().iloc[0, 1]), "rd_dl": float(df[["rd", "dl"]].corr().iloc[0, 1])}
R["zeros"] = {c: float((sub[c].loss == 0).mean()) for c in (A, B)}
R["zeros_X"] = {c: float((sub[c].X == 0).mean()) for c in (A, B)}


# ---------------------------------------------------------------- MLE
def gamma_mle(y):
    """MLE Gamma(k, beta-taxa): log k - psi(k) = log(ybar) - mean(log y); beta = k/ybar"""
    s = np.log(y.mean()) - np.log(y).mean()
    k = optimize.brentq(lambda k: np.log(k) - special.digamma(k) - s, 1e-6, 1e6)
    return k, k / y.mean()


def mle(v, y):
    if v in ("dl", "ul"):
        k, b = gamma_mle(y.values); return {"k": k, "beta": b}
    if v in ("rd", "ru"):
        return {"mu": y.mean(), "s2": y.var(ddof=0)}
    return {"p": y.sum() / (NT * len(y))}      # y = contagens X


def y_of(d, v): return d["X"] if v == "loss" else d[v]


MLE = {c: {v: mle(v, y_of(sub[c], v)) for v in VARS} for c in (A, B)}
R["mle"] = MLE


def frozen(v, th):
    if v in ("dl", "ul"): return stats.gamma(a=th["k"], scale=1 / th["beta"])
    if v in ("rd", "ru"): return stats.norm(th["mu"], np.sqrt(th["s2"]))
    return stats.binom(NT, th["p"])


for c in (A, B):
    fig, ax = plt.subplots(5, 2, figsize=(8, 13))
    for i, v in enumerate(VARS):
        y = np.sort(y_of(sub[c], v).values); fr = frozen(v, MLE[c][v]); n = len(y)
        h, q = ax[i]
        if v == "loss":
            vals, cnt = np.unique(y, return_counts=True)
            h.bar(vals, cnt / n, color=COL[c], alpha=.55, width=1.0, label="dados")
            xs = np.arange(0, int(y.max()) + 1); h.plot(xs, fr.pmf(xs), "k.-", ms=3, lw=.8, label="Binomial($n_t$,$\\hat p$)")
            h.set_xlim(-1, np.quantile(y, .995) + 5); h.set_xlabel("perdas $X$ em 1000 pacotes")
        else:
            hi = np.quantile(y, .995)
            h.hist(y, bins=np.linspace(y.min(), hi, 45), density=True, color=COL[c], alpha=.55, label="dados")
            xs = np.linspace(y.min(), hi, 400); h.plot(xs, fr.pdf(xs), "k", lw=1.4, label="modelo ajustado")
            h.set_xlabel(NAME[v].replace("\\%", "%"))
        h.legend(fontsize=7); h.set_title(f"{c}: {SHORT[v]} (hist. vs modelo)", fontsize=8)
        pr = (np.arange(1, n + 1) - .5) / n; th = fr.ppf(pr)
        q.scatter(th, y, s=5, alpha=.6, color=COL[c]); lim = [min(th.min(), y.min()), max(th.max(), y.max())]
        q.plot(lim, lim, "k--", lw=.8); q.set_xlabel("quantis teóricos"); q.set_ylabel("quantis amostrais")
        q.set_title(f"{c}: {SHORT[v]} (QQ plot)", fontsize=8)
    fig.tight_layout(); fig.savefig(f"figs/mle_{c}.png", dpi=150); plt.close(fig)

# tabela MLE
t = ["\\begin{table}[H]\\centering\\small\\caption{Estimativas de m\\'axima verossimilhan\\c{c}a (amostra completa de cada cliente).}\\label{tab:mle}",
     "\\begin{tabular}{llllr}\\toprule Vari\\'avel & Modelo & Cliente & $\\hat\\theta_{\\mathrm{MLE}}$ & $n$\\\\\\midrule"]
for v in VARS:
    for c in (A, B):
        m = MLE[c][v]
        if v in ("dl", "ul"): th, mod = f"$\\hat k={fmt(m['k'])}$, $\\hat\\beta={fmt(m['beta'])}$ Mbps$^{{-1}}$", "Gama$(k,\\beta)$"
        elif v in ("rd", "ru"): th, mod = f"$\\hat\\mu={fmt(m['mu'])}$ ms, $\\hat\\sigma^2={fmt(m['s2'])}$ ms$^2$", "Normal$(\\mu,\\sigma^2)$"
        else: th, mod = f"$\\hat p={fmt(m['p'])}$ ($n_t={NT}$)", "Binomial$(n_t,p)$"
        t.append(f"{SHORT[v]} & {mod} & {c} & {th} & {len(sub[c])}\\\\")
    t.append("\\midrule" if v != "loss" else "")
t.append("\\bottomrule\\end{tabular}\\end{table}")
W("tex/mle_tabela.tex", "\n".join(t))

# ---------------------------------------------------------------- Bayes
rng = np.random.default_rng(SEED)
split = {}
for c in (A, B):
    idx = rng.permutation(len(sub[c])); ntr = int(round(.7 * len(idx)))
    split[c] = (sub[c].iloc[idx[:ntr]], sub[c].iloc[idx[ntr:]])
R["split"] = {c: [len(split[c][0]), len(split[c][1])] for c in (A, B)}

glob = {v: (df.X.mean() / NT if v == "loss" else df[v].mean()) for v in VARS}
gvar = {v: df[v].var() for v in ("rd", "ru")}
Gk = {v: gamma_mle(df[v].values)[0] for v in ("dl", "ul")}   # so para referencia


def bayes(v, tr, te, prior):
    """retorna dict com posterior, preditiva e comparacao com teste"""
    y, yt = y_of(tr, v).values, y_of(te, v).values; n = len(y); o = {"n": n}
    if v in ("dl", "ul"):
        k, bml = gamma_mle(y); o["mle"] = bml; o["k"] = k
        bref = k / glob[v]; a0 = {"fraca": 1.0, "forte": n * k, "nao": 1e-3}[prior]
        b0 = a0 / bref if prior != "nao" else 1e-3
        an, bn = a0 + n * k, b0 + y.sum()
        o.update(hyp=(a0, b0), post=(an, bn), pmean=an / bn, pvar=an / bn ** 2)
        o["E"] = k * bn / (an - 1) if an > 1 else np.nan
        o["V"] = k * (k + an - 1) * bn ** 2 / ((an - 1) ** 2 * (an - 2)) if an > 2 else np.nan
        o["pred"] = stats.betaprime(a=k, b=an, scale=bn)
        # checagem Monte Carlo da preditiva
        r = np.random.default_rng(1); be = r.gamma(an, 1 / bn, 200000); ys = r.gamma(k, 1 / be)
        o["mc"] = (ys.mean(), ys.var())
    elif v in ("rd", "ru"):
        s2 = y.var(ddof=0); o["mle"] = y.mean(); o["s2"] = s2
        mu0 = glob[v]; t0 = {"fraca": gvar[v], "forte": s2 / n, "nao": 1e6 * gvar[v]}[prior]
        tn = 1 / (1 / t0 + n / s2); mn = tn * (mu0 / t0 + n * y.mean() / s2)
        o.update(hyp=(mu0, t0), post=(mn, tn), pmean=mn, pvar=tn, E=mn, V=s2 + tn,
                 pred=stats.norm(mn, np.sqrt(s2 + tn)))
    else:
        s = y.sum(); tot = n * NT; o["mle"] = s / tot
        if prior == "fraca": a0, b0 = 1.0, 1.0
        else:
            m = glob["loss"]; st = tot if prior == "forte" else 2; a0, b0 = m * st, (1 - m) * st
        an, bn = a0 + s, b0 + tot - s
        o.update(hyp=(a0, b0), post=(an, bn), pmean=an / (an + bn), pvar=an * bn / ((an + bn) ** 2 * (an + bn + 1)),
                 E=NT * an / (an + bn), V=NT * an * bn * (an + bn + NT) / ((an + bn) ** 2 * (an + bn + 1)),
                 pred=stats.betabinom(NT, an, bn))
    o["test_mean"], o["test_var"] = float(yt.mean()), float(yt.var(ddof=0))
    o["test_n"] = len(yt)
    return o


PRI = ("fraca", "forte")
BY = {c: {v: {p: bayes(v, *split[c], p) for p in PRI} for v in VARS} for c in (A, B)}
# valida preditiva Gama-Gama por Monte Carlo
mcerr = max(abs(BY[c][v]["fraca"]["mc"][0] / BY[c][v]["fraca"]["E"] - 1) for c in (A, B) for v in ("dl", "ul"))
R["mc_rel_err_mean"] = float(mcerr)
assert mcerr < 0.02, mcerr


def clean(o):
    return {k: (list(map(float, x)) if isinstance(x, tuple) else float(x)) for k, x in o.items() if k not in ("pred", "mc")}


R["bayes"] = {c: {v: {p: clean(BY[c][v][p]) for p in PRI} for v in VARS} for c in (A, B)}

# tabelas: posterior
t = ["\\begin{table}[H]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\\caption{Hiperpar\\^ametros da prior (fraca) e par\\^ametros da posterior, ajustados no conjunto de treino (70\\%).}\\label{tab:post}",
     "\\begin{tabular}{llllll}\\toprule Vari\\'avel & Cliente & $n_{\\mathrm{treino}}$ & Prior & Posterior & $\\mathbb{E}[\\theta\\mid r]$\\\\\\midrule"]
for v in VARS:
    for c in (A, B):
        o = BY[c][v]["fraca"]
        if v in ("dl", "ul"):
            pr, po = f"$a_0={fmt(o['hyp'][0],3)}$, $b_0={fmt(o['hyp'][1],3)}$", f"$a_n={fmt(o['post'][0])}$, $b_n={fmt(o['post'][1])}$"
        elif v in ("rd", "ru"):
            pr, po = f"$\\mu_0={fmt(o['hyp'][0],3)}$, $\\tau_0^2={fmt(o['hyp'][1],3)}$", f"$\\mu_n={fmt(o['post'][0])}$, $\\tau_n^2={fmt(o['post'][1])}$"
        else:
            pr, po = "$a_0=1$, $b_0=1$", f"$a_n={fmt(o['post'][0])}$, $b_n={fmt(o['post'][1])}$"
        t.append(f"{SHORT[v]} & {c} & {o['n']} & {pr} & {po} & {fmt(o['pmean'])}\\\\")
    t.append("\\midrule" if v != "loss" else "")
t.append("\\bottomrule\\end{tabular}\\end{table}")
W("tex/bayes_post.tex", "\n".join(t))

# tabelas: preditiva vs teste
t = ["\\begin{table}[H]\\centering\\footnotesize\\caption{Preditiva posterior (prior fraca) versus dados de teste (30\\%). Para a perda, os valores s\\~ao contagens $X$ em $n^\\star=1000$ pacotes.}\\label{tab:pred}",
     "\\begin{tabular}{llrrrr}\\toprule Vari\\'avel & Cliente & $\\mathbb{E}$ preditiva & M\\'edia teste & Var. preditiva & Var. teste\\\\\\midrule"]
for v in VARS:
    for c in (A, B):
        o = BY[c][v]["fraca"]
        t.append(f"{SHORT[v]} & {c} & {fmt(o['E'])} & {fmt(o['test_mean'])} & {fmt(o['V'])} & {fmt(o['test_var'])}\\\\")
    t.append("\\midrule" if v != "loss" else "")
t.append("\\bottomrule\\end{tabular}\\end{table}")
W("tex/bayes_pred.tex", "\n".join(t))

# tabela: MLE vs Bayes (efeito da prior)
t = ["\\begin{table}[H]\\centering\\footnotesize\\caption{MLE versus m\\'edia da posterior sob duas priors (treino). A prior forte vale tanto quanto a amostra de treino e \\'e centrada na m\\'edia global do dataset.}\\label{tab:mlebayes}",
     "\\begin{tabular}{llrrrr}\\toprule Vari\\'avel & Cliente & $\\hat\\theta_{\\mathrm{MLE}}$ & Prior fraca & Prior forte & Dif. rel. forte\\\\\\midrule"]
for v in VARS:
    for c in (A, B):
        f_, s_ = BY[c][v]["fraca"], BY[c][v]["forte"]
        t.append(f"{SHORT[v]} & {c} & {fmt(f_['mle'])} & {fmt(f_['pmean'])} & {fmt(s_['pmean'])} & {100*(s_['pmean']/f_['mle']-1):.1f}\\%\\\\")
    t.append("\\midrule" if v != "loss" else "")
t.append("\\bottomrule\\end{tabular}\\end{table}")
W("tex/mle_vs_bayes.tex", "\n".join(t))

# graficos preditiva vs teste
for c in (A, B):
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for a, v in zip(ax.flat, VARS):
        o = BY[c][v]["fraca"]; yt = y_of(split[c][1], v).values
        if v == "loss":
            vals, cnt = np.unique(yt, return_counts=True)
            a.bar(vals, cnt / len(yt), color=COL[c], alpha=.55, width=1.0, label="teste")
            xs = np.arange(0, int(np.quantile(yt, .995)) + 6); a.plot(xs, o["pred"].pmf(xs), "k.-", ms=3, lw=.8, label="preditiva")
            a.set_xlim(-1, xs.max()); a.set_xlabel("perdas $X$ em 1000 pacotes")
        else:
            hi = np.quantile(yt, .995); xs = np.linspace(max(yt.min(), 0), hi, 400)
            a.hist(yt, bins=np.linspace(yt.min(), hi, 35), density=True, color=COL[c], alpha=.55, label="teste")
            a.plot(xs, o["pred"].pdf(xs), "k", lw=1.4, label="preditiva"); a.set_xlabel(NAME[v].replace("\\%", "%"))
        a.set_title(f"{c}: {SHORT[v]}", fontsize=9); a.legend(fontsize=7)
    ax.flat[-1].axis("off"); fig.tight_layout(); fig.savefig(f"figs/pred_{c}.png", dpi=150); plt.close(fig)

# ---------------------------------------------------------------- LRT
def lrt_gamma(ya, yb):
    k = gamma_mle(np.concatenate([ya, yb]))[0]       # k estimado por MLE na amostra conjunta
    na, nb = len(ya), len(yb); n = na + nb; yg = (ya.sum() + yb.sum()) / n
    W = 2 * k * (na * np.log(yg / ya.mean()) + nb * np.log(yg / yb.mean()))
    ll = lambda y, be: (len(y) * k * np.log(be) + (k - 1) * np.log(y).sum() - be * y.sum() - len(y) * special.gammaln(k))
    l0 = ll(ya, k / yg) + ll(yb, k / yg); l1 = ll(ya, k / ya.mean()) + ll(yb, k / yb.mean())
    assert abs(W - 2 * (l1 - l0)) < 1e-6 * max(1, abs(W))        # confere formula fechada
    return dict(k=k, na=na, nb=nb, ya=ya.mean(), yb=yb.mean(), yg=yg, W=W, l0=l0, l1=l1)


def lrt_normal(ya, yb):
    na, nb = len(ya), len(yb); n = na + nb
    s2 = (((ya - ya.mean()) ** 2).sum() + ((yb - yb.mean()) ** 2).sum()) / n      # MLE sob H1
    W = (na * nb / (na + nb)) * (ya.mean() - yb.mean()) ** 2 / s2
    mu = (ya.sum() + yb.sum()) / n
    ll = lambda y, m: -.5 * len(y) * np.log(2 * np.pi * s2) - ((y - m) ** 2).sum() / (2 * s2)
    l0 = ll(ya, mu) + ll(yb, mu); l1 = ll(ya, ya.mean()) + ll(yb, yb.mean())
    assert abs(W - 2 * (l1 - l0)) < 1e-6 * max(1, abs(W))
    return dict(s2=s2, na=na, nb=nb, ya=ya.mean(), yb=yb.mean(), mu=mu, W=W, l0=l0, l1=l1)


crit = float(stats.chi2.ppf(.95, 1)); R["crit"] = crit
L = {"dl": lrt_gamma(sub[A].dl.values, sub[B].dl.values), "ul": lrt_gamma(sub[A].ul.values, sub[B].ul.values),
     "rd": lrt_normal(sub[A].rd.values, sub[B].rd.values), "ru": lrt_normal(sub[A].ru.values, sub[B].ru.values)}
for k_, d in L.items():
    d["p"] = float(stats.chi2.sf(d["W"], 1)); d["rej"] = bool(d["W"] > crit)
R["lrt"] = {k_: {a: float(b) for a, b in d.items()} for k_, d in L.items()}

t = ["\\begin{table}[H]\\centering\\small\\caption{Resultados dos testes de raz\\~ao de verossimilhan\\c{c}a ($\\alpha=0{,}05$; $\\chi^2_{1;0{,}95}=" + f"{crit:.3f}".replace(".", "{,}") + "$) entre " + f"{A} (A) e {B} (B).}}\\label{{tab:lrt}}",
     "\\begin{tabular}{lrrrrrl}\\toprule Teste & $n_A$ & $n_B$ & $\\bar Y_A$ & $\\bar Y_B$ & $W_{\\mathrm{obs}}$ & Decis\\~ao ($p$-valor)\\\\\\midrule"]
for k_, nm in (("dl", "Throughput down (Gama, $\\hat k$=%s)"), ("ul", "Throughput up (Gama, $\\hat k$=%s)"), ("rd", "RTT down (Normal)"), ("ru", "RTT up (Normal)")):
    d = L[k_]; lab = nm % fmt(d["k"], 3) if "%s" in nm else nm
    pv = "$<10^{-300}$" if d["p"] < 1e-300 else fmt(d["p"], 3)
    t.append(f"{lab} & {d['na']} & {d['nb']} & {fmt(d['ya'])} & {fmt(d['yb'])} & {fmt(d['W'])} & {'Rejeitar' if d['rej'] else 'N\\~ao rejeitar'} ({pv})\\\\")
t.append("\\bottomrule\\end{tabular}\\end{table}")
W("tex/lrt.tex", "\n".join(t))

json.dump(R, open("tex/resultados.json", "w"), indent=1, default=float)
print("ok", R["n_raw"], R["n"], R["split"]); print(json.dumps(R["lrt"], indent=0)[:900])

# ---------------------------------------------------------------- tabela resumo (corpo do texto)
t = ["\\begin{table}[H]\\centering\\footnotesize\\caption{Resumo por cliente e por servidor: medianas de throughput (Mbps) e RTT de download (ms), cauda do RTT ($Q_{0,99}$), perda m\\'edia e $Q_{0,99}$ da perda (\\%) e fra\\c{c}\\~ao de testes sem perda.}\\label{tab:resumo}",
     "\\begin{tabular}{lrrrrrrrr}\\toprule Grupo & $n$ & Down med. & Up med. & RTT med. & RTT $Q_{0,99}$ & Perda m\\'ed. & Perda $Q_{0,99}$ & Sem perda\\\\\\midrule"]
for key in ("client", "server"):
    for g, r in summ[key].iterrows():
        t.append(f"{g} & {int(r.n)} & {r.dl:.0f} & {r.ul:.0f} & {r.rd:.1f} & {r.rd_q99:.0f} & {r.loss:.2f} & {r.loss_q99:.1f} & {100*r.loss0:.0f}\\%\\\\")
    t.append("\\midrule")
t[-1] = "\\bottomrule"; t.append("\\end{tabular}\\end{table}")
W("tex/resumo.tex", "\n".join(t))
for c in (A, B):
    for v in VARS:
        d = desc(sub[c][v]); print(c, v, [round(x, 3) for x in d])
