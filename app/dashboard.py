"""
PredictFlow — Painel SaaS (Streamlit).
Execute: streamlit run app/dashboard.py
"""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Produto
# ---------------------------------------------------------------------------
BRAND = "PredictFlow"
TAGLINE = "Transforme dados em decisões que aumentam seu faturamento"

ROOT = Path(__file__).resolve().parent.parent
DATA_SEG_DIR = ROOT / "data" / "segments"
DATA_MULTI = ROOT / "data" / "demanda_multisegmento.csv"
DATA_LEGACY = ROOT / "data" / "dados.csv"

SEGMENTOS = {
    "Barbearia": "barbearia",
    "Academia": "academia",
    "Clínica": "clinica",
    "Dentista": "dentista",
    "Imobiliária": "imobiliaria",
}


# ---------------------------------------------------------------------------
# Tema
# ---------------------------------------------------------------------------
def apply_theme() -> None:
    css = """
    <style>
      html, body, [class*="css"] {
        font-family: 'Segoe UI', 'Arial', sans-serif;
        color: #e2e8f0;
      }
      .stApp {
        background: #0f172a;
      }
      div[data-testid="stSidebar"] {
        background: #1e293b !important;
        border-right: 1px solid #334155;
      }
      .pf-title {
        font-family: 'Segoe UI', 'Arial', sans-serif;
        font-size: 3.2rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #f8fafc;
        margin: 0;
      }
      .pf-subtitle {
        font-family: 'Segoe UI', 'Arial', sans-serif;
        font-size: 1.15rem;
        color: #22c55e;
        margin: 0.3rem 0 1.2rem 0;
      }
      .pf-panel {
        background: #1e293b;
        border-radius: 16px;
        border: 1px solid #334155;
        padding: 22px;
        margin-bottom: 18px;
      }
      .pf-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 14px;
        margin: 1rem 0 1.4rem 0;
      }
      .pf-kpi-card {
        background: #1e293b;
        border-radius: 14px;
        border: 1px solid #334155;
        padding: 18px 20px;
      }
      .pf-kpi-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-bottom: 8px;
      }
      .pf-kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #22c55e;
      }
      .pf-kpi-help {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 6px;
      }
      .pf-alert-row {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin-top: 8px;
      }
      .pf-alert {
        flex: 1;
        min-width: 190px;
        border-radius: 12px;
        border: 1px solid #334155;
        background: #0f172a;
        padding: 12px 14px;
      }
      .pf-alert-warn { border-left: 4px solid #f59e0b; }
      .pf-alert-up { border-left: 4px solid #22c55e; }
      .pf-alert-money { border-left: 4px solid #38bdf8; }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sessão
# ---------------------------------------------------------------------------
def _init_session() -> None:
    if "logged_in" not in st.session_state:
        st.session_state["logged_in"] = False
    if "user_phone" not in st.session_state:
        st.session_state["user_phone"] = ""
    if "accounts" not in st.session_state:
        st.session_state["accounts"] = {}
    if "otp_code" not in st.session_state:
        st.session_state["otp_code"] = "1234"


# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
def _garantir_csvs_segmento() -> None:
    DATA_SEG_DIR.mkdir(parents=True, exist_ok=True)
    expected = {
        "barbearia.csv": "barbearia",
        "academia.csv": "academia",
        "clinica.csv": "clinica_dentista",
        "dentista.csv": "clinica_dentista",
        "imobiliaria.csv": "corretor_imoveis",
    }
    missing = [k for k in expected if not (DATA_SEG_DIR / k).is_file()]
    if not missing and all((DATA_SEG_DIR / k).stat().st_size > 0 for k in expected):
        return

    if DATA_MULTI.is_file():
        df = pd.read_csv(DATA_MULTI)
        if "segmento" in df.columns:
            for fname, sid in expected.items():
                out = df[df["segmento"].astype(str).str.lower() == sid.lower()].copy()
                if not out.empty:
                    out.to_csv(DATA_SEG_DIR / fname, index=False)
    if DATA_LEGACY.is_file() and not (DATA_SEG_DIR / "barbearia.csv").is_file():
        pd.read_csv(DATA_LEGACY).to_csv(DATA_SEG_DIR / "barbearia.csv", index=False)


def carregar_dados(segmento: str) -> pd.DataFrame:
    _garantir_csvs_segmento()
    mapping = {
        "barbearia": DATA_SEG_DIR / "barbearia.csv",
        "academia": DATA_SEG_DIR / "academia.csv",
        "clinica": DATA_SEG_DIR / "clinica.csv",
        "dentista": DATA_SEG_DIR / "dentista.csv",
        "imobiliaria": DATA_SEG_DIR / "imobiliaria.csv",
    }
    path = mapping[segmento]
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")

    df = pd.read_csv(path, encoding="utf-8")
    if "data" not in df.columns or "clientes" not in df.columns:
        raise ValueError("Dados inválidos: esperado colunas 'data' e 'clientes'.")

    df["data"] = pd.to_datetime(df["data"], errors="coerce")
    df = df.dropna(subset=["data"]).sort_values("data").reset_index(drop=True)
    df["clientes"] = pd.to_numeric(df["clientes"], errors="coerce")
    df["clientes"] = df["clientes"].interpolate(limit_direction="both").ffill().bfill()
    return df


# ---------------------------------------------------------------------------
# Previsão simplificada (tendência + média móvel + sazonalidade)
# ---------------------------------------------------------------------------
def prever_demanda(df: pd.DataFrame, dias: int = 10) -> pd.DataFrame:
    if df.empty:
        raise ValueError("Sem dados para calcular previsão.")

    base = df[["data", "clientes"]].copy().sort_values("data")
    base["ma7"] = base["clientes"].rolling(7, min_periods=1).mean()

    # tendência linear simples
    n = len(base)
    x = np.arange(n, dtype=float)
    y = base["clientes"].to_numpy(dtype=float)
    if n > 1:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 0.0, float(y[0])

    # sazonalidade simples por dia da semana
    base["dow"] = base["data"].dt.dayofweek
    overall_mean = float(base["clientes"].mean()) if len(base) else 1.0
    dow_mean = base.groupby("dow")["clientes"].mean().to_dict()

    last_date = pd.Timestamp(base["data"].max())
    trend_start = float(slope * n + intercept)
    ma_ref = float(base["ma7"].iloc[-1])

    rows = []
    for i in range(1, dias + 1):
        d = last_date + pd.Timedelta(days=i)
        dow = int(d.dayofweek)
        saz = float(dow_mean.get(dow, overall_mean) - overall_mean)
        trend = trend_start + float(slope) * i
        ma_pull = 0.35 * ma_ref + 0.65 * trend
        prev = max(0.0, ma_pull + saz)
        rows.append({"data": d, "previsao": round(prev, 2)})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# KPIs e inteligência
# ---------------------------------------------------------------------------
def _fmt_br_int(x: float) -> str:
    s = f"{x:,.0f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _ticket_medio_proxy(df: pd.DataFrame) -> float:
    if "ticket_medio" in df.columns:
        v = pd.to_numeric(df["ticket_medio"], errors="coerce").dropna()
        if not v.empty:
            return float(v.tail(30).mean())
    return 55.0


def gerar_kpis(df: pd.DataFrame, previsao_df: pd.DataFrame) -> str:
    prev = float(previsao_df["previsao"].iloc[0])
    ult = float(df["clientes"].iloc[-1])
    prev7 = float(df["clientes"].iloc[-8]) if len(df) >= 8 else ult
    crescimento = ((ult - prev7) / max(prev7, 1e-6)) * 100.0

    med = float(df["clientes"].median())
    if prev > med * 1.15:
        risco = "Baixo"
        risco_help = "Cenário favorável para atender mais clientes."
    elif prev < med * 0.85:
        risco = "Elevado"
        risco_help = "Vale agir para evitar queda de movimento."
    else:
        risco = "Moderado"
        risco_help = "Cenário estável e previsível."

    fat = prev * _ticket_medio_proxy(df)

    def card(t: str, v: str, h: str) -> str:
        return (
            '<div class="pf-kpi-card">'
            '<div class="pf-kpi-label">' + t + "</div>"
            '<div class="pf-kpi-value">' + v + "</div>"
            '<div class="pf-kpi-help">' + h + "</div>"
            "</div>"
        )

    html = '<div class="pf-kpi-grid">'
    html += card("Demanda prevista", _fmt_br_int(prev), "Estimativa para o próximo dia")
    html += card("Crescimento", f"{crescimento:+.1f}%".replace(".", ","), "Comparado à semana passada")
    html += card("Risco", risco, risco_help)
    html += card("Faturamento estimado", "R$ " + _fmt_br_int(fat), "Baseado no seu histórico recente")
    html += "</div>"
    return html


def gerar_recomendacoes(segmento: str, demanda: float, df: pd.DataFrame) -> list[str]:
    med = float(df["clientes"].median())
    q75 = float(df["clientes"].quantile(0.75))
    q25 = float(df["clientes"].quantile(0.25))

    recs: list[str] = []
    if demanda >= q75:
        recs.append("Aumente equipe ou horário para aproveitar o pico de movimento.")
    elif demanda <= q25:
        recs.append("Crie promoções para atrair clientes nos próximos dias.")
    else:
        recs.append("Movimento estável — mantenha ritmo e acompanhe os indicadores.")

    if segmento == "barbearia":
        recs.append("Fim de semana costuma ser mais forte — prepare agenda e equipe com antecedência.")
    elif segmento == "academia":
        recs.append("Incentive horários vazios com planos promocionais e ações de retenção.")
    elif segmento in ("clinica", "dentista"):
        recs.append("Agenda ociosa: confirme retornos e abra encaixes para aumentar ocupação.")
    elif segmento == "imobiliaria":
        recs.append("Reforce anúncios e velocidade de atendimento para melhorar conversão.")

    if demanda > med * 1.1:
        recs.append("Oportunidade de crescimento: vale ampliar disponibilidade e ofertas no curto prazo.")
    return recs[:5]


def _render_alertas(df: pd.DataFrame, previsao_df: pd.DataFrame) -> None:
    prev = float(previsao_df["previsao"].iloc[0])
    med = float(df["clientes"].median())
    ticket = _ticket_medio_proxy(df)

    if prev < med * 0.9:
        risco = "Risco de queda: movimento abaixo do padrão esperado."
    else:
        risco = "Risco de queda controlado no cenário atual."

    if prev > med * 1.05:
        crescimento = "Crescimento esperado nos próximos dias."
    else:
        crescimento = "Crescimento estável no curto prazo."

    ganho = max(0.0, (prev - med) * ticket)
    oportunidade = (
        "Oportunidade de faturamento com potencial extra de R$ " + _fmt_br_int(ganho)
        if ganho > 0 else
        "Oportunidade de faturamento depende de ações de atração e retenção."
    )

    html = (
        '<div class="pf-alert-row">'
        '<div class="pf-alert pf-alert-warn">⚠️ ' + risco + "</div>"
        '<div class="pf-alert pf-alert-up">📈 ' + crescimento + "</div>"
        '<div class="pf-alert pf-alert-money">💰 ' + oportunidade + "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Autenticação
# ---------------------------------------------------------------------------
def login() -> None:
    st.markdown('<p class="pf-title">' + BRAND + "</p>", unsafe_allow_html=True)
    st.markdown('<p class="pf-subtitle">' + TAGLINE + "</p>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="pf-panel">', unsafe_allow_html=True)
        st.subheader("Entrar")
        wa = st.text_input("Seu WhatsApp", placeholder="DDD e número", key="login_wa")
        if st.button("Receber código", use_container_width=True, type="primary"):
            d = "".join(ch for ch in wa if ch.isdigit())
            if len(d) < 10:
                st.error("Informe um número completo com DDD.")
            else:
                st.session_state["otp_code"] = "1234"
                st.success("Código enviado com sucesso.")
                st.info("Código de demonstração: **1234**")

        otp = st.text_input("Digite o código", type="password", key="login_otp")
        if st.button("Entrar", use_container_width=True):
            d = "".join(ch for ch in wa if ch.isdigit())
            if len(d) < 10:
                st.error("WhatsApp inválido.")
            elif otp.strip() != st.session_state.get("otp_code", ""):
                st.error("Código incorreto.")
            else:
                st.session_state["logged_in"] = True
                st.session_state["user_phone"] = d
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="pf-panel">', unsafe_allow_html=True)
        st.subheader("Criar conta")
        wa_new = st.text_input("WhatsApp para cadastro", placeholder="DDD e número", key="cad_wa")
        if st.button("Criar conta", use_container_width=True):
            d = "".join(ch for ch in wa_new if ch.isdigit())
            if len(d) < 10:
                st.error("Informe um WhatsApp válido.")
            else:
                st.session_state["accounts"][d] = {"ativo": True}
                st.success("Conta criada. Agora entre com o mesmo número e o código 1234.")
        st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
def _plot_historico(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["data"], y=df["clientes"], mode="lines", name="Histórico"))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        title=dict(text="Tendência do movimento do negócio", font=dict(family="Arial, sans-serif", size=20)),
        font=dict(family="Arial, sans-serif"),
        margin=dict(l=35, r=20, t=55, b=35),
    )
    return fig


def _plot_previsao(prev_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prev_df["data"], y=prev_df["previsao"], mode="lines+markers", name="Previsão"))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0f172a",
        plot_bgcolor="#1e293b",
        title=dict(text="Tendência do movimento do negócio", font=dict(family="Arial, sans-serif", size=20)),
        font=dict(family="Arial, sans-serif"),
        margin=dict(l=35, r=20, t=55, b=35),
    )
    return fig


def dashboard() -> None:
    st.markdown('<p class="pf-title">' + BRAND + "</p>", unsafe_allow_html=True)
    st.markdown('<p class="pf-subtitle">' + TAGLINE + "</p>", unsafe_allow_html=True)

    with st.sidebar:
        st.subheader("Conta ativa")
        st.write("WhatsApp: " + st.session_state.get("user_phone", "—"))
        st.success("Conta ativa")

        segmento_ui = st.selectbox("Tipo de negócio", list(SEGMENTOS.keys()))
        segmento = SEGMENTOS[segmento_ui]

        df_full = carregar_dados(segmento)
        dmin = pd.Timestamp(df_full["data"].min()).date()
        dmax = pd.Timestamp(df_full["data"].max()).date()
        dr = st.date_input("Período", value=(dmin, dmax), min_value=dmin, max_value=dmax)
        if isinstance(dr, tuple) and len(dr) == 2:
            start, end = dr
        else:
            start, end = dmin, dmax

        if st.button("Sair", use_container_width=True):
            st.session_state["logged_in"] = False
            st.session_state["user_phone"] = ""
            st.rerun()

    df = df_full[(df_full["data"] >= pd.Timestamp(start)) & (df_full["data"] <= pd.Timestamp(end))].copy()
    if df.empty:
        st.warning("Sem dados no período selecionado.")
        return

    previsao = prever_demanda(df, dias=10)

    st.markdown(gerar_kpis(df, previsao), unsafe_allow_html=True)

    st.subheader("Alertas inteligentes")
    _render_alertas(df, previsao)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Histórico")
        st.plotly_chart(_plot_historico(df), use_container_width=True)
    with c2:
        st.subheader("Previsão")
        st.plotly_chart(_plot_previsao(previsao), use_container_width=True)

    st.subheader("Recomendações para você")
    for msg in gerar_recomendacoes(segmento, float(previsao["previsao"].iloc[0]), df):
        st.markdown("- " + msg)

    st.subheader("Comece agora")
    st.markdown(
        """
- **Teste gratuito** para validar na sua operação
- **Plano mensal: R$ 59,90**
- **Sem contrato**: liberdade total para cancelar quando quiser
        """
    )

    st.subheader("Baixar relatório")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="historico", index=False)
        previsao.to_excel(writer, sheet_name="previsao_10_dias", index=False)
    buf.seek(0)
    st.download_button(
        "Baixar planilha",
        data=buf.getvalue(),
        file_name="predictflow_relatorio.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


def main() -> None:
    st.set_page_config(page_title=BRAND, layout="wide", initial_sidebar_state="expanded")
    _init_session()
    apply_theme()

    if not st.session_state["logged_in"]:
        login()
    else:
        dashboard()


if __name__ == "__main__":
    main()
