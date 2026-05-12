"""
Космічна обсерваторія: орбіти, закон Кеплера, інтерактивні графіки (українською).
Запуск: streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA_PATH = Path(__file__).resolve().parent / "data" / "planets.csv"
C_LIGHT_KM_S = 299_792.458
AU_KM = 149_597_870.7

UK_NAMES = {
    "Mercury": "Меркурій",
    "Venus": "Венера",
    "Earth": "Земля",
    "Mars": "Марс",
    "Jupiter": "Юпітер",
    "Saturn": "Сатурн",
    "Uranus": "Уран",
    "Neptune": "Нептун",
    "Pluto": "Плутон",
}

# Після «до» потрібен родовий відмінок: «до Землі», не «до Земля»
UK_NAMES_GENITIVE = {
    "Mercury": "Меркурія",
    "Venus": "Венери",
    "Earth": "Землі",
    "Mars": "Марса",
    "Jupiter": "Юпітера",
    "Saturn": "Сатурна",
    "Uranus": "Урана",
    "Neptune": "Нептуна",
    "Pluto": "Плутона",
}

BODY_LABELS_UK = {
    "rocky": "Кам'яні",
    "gas_giant": "Газові гіганти",
    "ice_giant": "Крижані гіганти",
    "dwarf": "Карликові тіла",
}

COLOR_MAP = {
    "rocky": "#fcd34d",
    "gas_giant": "#fb923c",
    "ice_giant": "#38bdf8",
    "dwarf": "#e879f9",
}

PLANET_GLYPH = {
    "Mercury": "☿",
    "Venus": "♀",
    "Earth": "⊕",
    "Mars": "♂",
    "Jupiter": "♃",
    "Saturn": "♄",
    "Uranus": "⛢",
    "Neptune": "♆",
    "Pluto": "♇",
}

PLOT_DISPLAY = "Syne, Outfit, system-ui, sans-serif"
PLOT_FONT = "Outfit, system-ui, -apple-system, sans-serif"
PLOT_Mono = "IBM Plex Mono, ui-monospace, monospace"

BG_PAPER = "rgba(10, 12, 26, 0.78)"
BG_PLOT = "rgba(6, 8, 18, 0.88)"
TEXT_MUTED = "#94a3c8"
TEXT_MAIN = "#f1f5ff"
ACCENT = "#a78bfa"
ACCENT2 = "#fbbf24"


def _plotly_base_layout(
    title: str,
    subtitle: str | None = None,
    *,
    margin: dict | None = None,
) -> dict:
    t = f"<b>{title}</b>"
    if subtitle:
        t += f"<br><span style='font-size:13px;font-weight:400;color:{TEXT_MUTED}'>{subtitle}</span>"
    m = margin if margin is not None else dict(l=32, r=32, t=132, b=72)
    return dict(
        template=None,
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(color=TEXT_MAIN, family=PLOT_FONT, size=13),
        title=dict(
            text=t,
            x=0.02,
            xanchor="left",
            xref="paper",
            yref="paper",
            # Дворазовий заголовок + підзаголовок: тримаємо блок нижче верхнього краю полотна
            y=0.98,
            yanchor="top",
            pad=dict(t=16, b=14),
            font=dict(size=17, family=PLOT_DISPLAY, color=TEXT_MAIN),
        ),
        hoverlabel=dict(
            bgcolor="rgba(22, 24, 48, 0.95)",
            bordercolor="rgba(167, 139, 250, 0.5)",
            font_size=13,
            font_family=PLOT_FONT,
            font_color=TEXT_MAIN,
        ),
        margin=m,
    )


def inject_styles() -> None:
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Outfit:wght@300;400;500;600;700&family=Syne:wght@500;600;700;800&display=swap');

:root {
  --cosmic-deep: #05050c;
  --cosmic-mid: #0c0e1a;
  --text: #f1f5ff;
  --muted: #8b9dc5;
  --violet: #8b5cf6;
  --cyan: #22d3ee;
  --amber: #fbbf24;
  --glass-edge: rgba(255,255,255,0.1);
  --glow-violet: rgba(139, 92, 246, 0.35);
}

html, body, [class*="stApp"] {
  font-family: 'Outfit', system-ui, sans-serif;
}

/* Фон: mesh + «звёзды» + лёгкое дыхание */
.stApp {
  background-color: var(--cosmic-deep) !important;
  background-image:
    radial-gradient(ellipse 100% 70% at 50% -30%, rgba(139, 92, 246, 0.22), transparent 55%),
    radial-gradient(ellipse 50% 45% at 110% 20%, rgba(34, 211, 238, 0.12), transparent 50%),
    radial-gradient(ellipse 45% 40% at -10% 60%, rgba(251, 113, 133, 0.08), transparent 45%),
    radial-gradient(ellipse 80% 50% at 50% 120%, rgba(99, 102, 241, 0.15), transparent 50%),
    linear-gradient(168deg, #04040d 0%, #0a0c18 42%, #06060f 100%) !important;
  color: var(--text);
  animation: cosmic-breathe 14s ease-in-out infinite;
}

@keyframes cosmic-breathe {
  0%, 100% { filter: saturate(1) brightness(1); }
  50% { filter: saturate(1.06) brightness(1.03); }
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  background-image: radial-gradient(1px 1px at 20% 30%, rgba(255,255,255,0.35) 50%, transparent 50%),
    radial-gradient(1px 1px at 60% 70%, rgba(255,255,255,0.2) 50%, transparent 50%),
    radial-gradient(1.5px 1.5px at 80% 15%, rgba(255,255,255,0.45) 50%, transparent 50%),
    radial-gradient(1px 1px at 40% 85%, rgba(255,255,255,0.25) 50%, transparent 50%),
    radial-gradient(1px 1px at 10% 60%, rgba(200,220,255,0.3) 50%, transparent 50%),
    radial-gradient(1px 1px at 90% 90%, rgba(255,255,255,0.2) 50%, transparent 50%);
  background-size: 100% 100%;
  pointer-events: none;
  z-index: 0;
  opacity: 0.55;
}

.block-container, section.main > div {
  position: relative;
  z-index: 1;
}

section.main > div {
  max-width: 1200px;
  padding-left: clamp(1rem, 3vw, 2.25rem) !important;
  padding-right: clamp(1rem, 3vw, 2.25rem) !important;
  padding-top: 1rem !important;
  padding-bottom: 3rem !important;
}

[data-testid="stHeader"] {
  background: rgba(5, 5, 12, 0.72) !important;
  backdrop-filter: blur(16px) saturate(1.2);
  border-bottom: 1px solid var(--glass-edge);
}

/* Hero — текст выше декора, орбита не заезжает на заголовок */
.hero-wrap {
  position: relative;
  padding: 0.35rem 0 0.5rem 0;
  margin-bottom: 0.35rem;
  padding-right: clamp(0px, 4vw, 5.5rem);
  overflow: visible;
}
@media (min-width: 900px) {
  .hero-wrap { padding-right: 6.5rem; }
}
.hero-kicker,
.hero-title,
.hero-sub {
  position: relative;
  z-index: 2;
  max-width: 100%;
}
.hero-sub {
  overflow-wrap: break-word;
  word-wrap: break-word;
}
.hero-orbit {
  position: absolute;
  width: 100px;
  height: 100px;
  right: 0;
  top: 0.5rem;
  border: 1px solid rgba(139, 92, 246, 0.2);
  border-radius: 50%;
  pointer-events: none;
  z-index: 0;
  animation: orbit-spin 28s linear infinite;
}
@media (max-width: 640px) {
  .hero-orbit { display: none; }
  .hero-wrap { padding-right: 0; }
}
.hero-orbit::after {
  content: "";
  position: absolute;
  width: 8px;
  height: 8px;
  background: var(--cyan);
  border-radius: 50%;
  top: -4px;
  left: 50%;
  box-shadow: 0 0 12px var(--cyan);
}
@keyframes orbit-spin {
  to { transform: rotate(360deg); }
}
.hero-kicker {
  font-family: 'Syne', sans-serif;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: var(--cyan);
  margin-bottom: 0.5rem;
  opacity: 0.95;
  line-height: 1.45;
}
.hero-title {
  font-family: 'Syne', sans-serif;
  font-size: clamp(1.85rem, 4.5vw, 2.85rem);
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.12;
  background: linear-gradient(115deg, #ffffff 0%, #e9d5ff 28%, #a5b4fc 52%, #fde68a 88%);
  background-size: 200% auto;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  animation: title-shine 8s ease infinite;
  margin-bottom: 0.5rem;
}
@keyframes title-shine {
  0%, 100% { background-position: 0% 50%; }
  50% { background-position: 100% 50%; }
}
.hero-sub {
  font-size: clamp(0.95rem, 2.8vw, 1.08rem);
  font-weight: 400;
  color: var(--muted);
  max-width: min(42rem, 100%);
  line-height: 1.65;
  margin-bottom: 1.35rem;
}

.badge-row { display: flex; flex-wrap: wrap; gap: 0.55rem; margin-bottom: 2rem; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.4rem 0.95rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  background: rgba(139, 92, 246, 0.14);
  border: 1px solid rgba(139, 92, 246, 0.35);
  color: #e9d5ff;
  box-shadow: 0 2px 16px rgba(139, 92, 246, 0.12);
  transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.badge:hover {
  transform: translateY(-1px);
  box-shadow: 0 6px 24px rgba(139, 92, 246, 0.2);
}
.badge-amber {
  background: rgba(251, 191, 36, 0.12);
  border-color: rgba(251, 191, 36, 0.4);
  color: #fef3c7;
  box-shadow: 0 2px 16px rgba(251, 191, 36, 0.1);
}
.badge-cyan {
  background: rgba(34, 211, 238, 0.1);
  border-color: rgba(34, 211, 238, 0.35);
  color: #cffafe;
  box-shadow: 0 2px 16px rgba(34, 211, 238, 0.1);
}

.section-label {
  font-family: 'Syne', sans-serif;
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: #6478a8;
  margin: 2.5rem 0 0.85rem 0;
  padding: 0.35rem 0 0.35rem 1rem;
  position: relative;
  line-height: 1.5;
  overflow-wrap: break-word;
}
.section-label::before {
  content: "";
  position: absolute;
  left: 0;
  top: 0.45rem;
  bottom: 0.45rem;
  width: 3px;
  border-radius: 3px;
  background: linear-gradient(180deg, var(--violet), var(--cyan));
  box-shadow: 0 0 12px rgba(34, 211, 238, 0.35);
}

.glass-panel {
  background: linear-gradient(145deg, rgba(139, 92, 246, 0.12) 0%, rgba(34, 211, 238, 0.05) 100%);
  border: 1px solid var(--glass-edge);
  border-radius: 20px;
  padding: 1.4rem 1.65rem;
  margin: 1.35rem 0 1.85rem 0;
  backdrop-filter: blur(12px) saturate(1.15);
  box-shadow: 0 8px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255,255,255,0.06);
  overflow-wrap: break-word;
  word-break: break-word;
  line-height: 1.65;
}
.glass-panel strong { color: #faf5ff; }
.glass-panel code {
  color: var(--amber);
  background: rgba(0,0,0,0.35);
  padding: 0.12em 0.4em;
  border-radius: 6px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.9em;
}

.light-card {
  position: relative;
  background: linear-gradient(155deg, rgba(30, 27, 65, 0.55) 0%, rgba(12, 14, 32, 0.92) 100%);
  border: 1px solid var(--glass-edge);
  border-radius: 24px;
  padding: 2rem 2rem 1.85rem;
  text-align: center;
  margin: 0.5rem 0 1.1rem 0;
  overflow: hidden;
  box-shadow: 0 24px 64px rgba(0,0,0,0.45), inset 0 1px 0 rgba(255,255,255,0.08);
}
.light-card::before {
  content: "";
  position: absolute;
  width: 200px;
  height: 200px;
  left: 50%;
  top: -80px;
  transform: translateX(-50%);
  background: radial-gradient(circle, var(--glow-violet) 0%, transparent 70%);
  opacity: 0.35;
  pointer-events: none;
}
.light-card .glyph {
  position: relative;
  font-size: 3.25rem;
  line-height: 1;
  margin-bottom: 0.6rem;
  filter: drop-shadow(0 0 20px rgba(34, 211, 238, 0.35));
}
.light-card .big {
  position: relative;
  font-family: 'IBM Plex Mono', monospace;
  font-size: clamp(2.5rem, 6vw, 3.1rem);
  font-weight: 500;
  letter-spacing: -0.02em;
  background: linear-gradient(100deg, #c4b5fd, #22d3ee, #fde68a);
  background-size: 150% auto;
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  animation: title-shine 10s ease infinite;
}
.light-card .lbl {
  position: relative;
  font-size: 0.88rem;
  color: var(--muted);
  margin-top: 0.65rem;
  padding-bottom: 0.35rem;
  line-height: 1.5;
  max-width: 36rem;
  margin-left: auto;
  margin-right: auto;
  overflow-wrap: break-word;
}

.planet-card {
  display: flex;
  flex-wrap: wrap;
  gap: 1.25rem;
  align-items: stretch;
  background: linear-gradient(135deg, rgba(18, 20, 38, 0.92), rgba(8, 10, 22, 0.96));
  border: 1px solid var(--glass-edge);
  border-radius: 24px;
  padding: 1.5rem 1.5rem;
  margin-top: 0.85rem;
  backdrop-filter: blur(10px);
  box-shadow: 0 16px 48px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05);
}
.planet-card > div:last-child {
  flex: 1 1 220px;
  min-width: 0;
  overflow-wrap: break-word;
}
.planet-card-left {
  flex: 0 0 auto;
  min-width: 100px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  border-radius: 18px;
  background: rgba(0,0,0,0.28);
  border: 1px solid rgba(255,255,255,0.07);
}
.planet-card-left .g { font-size: 2.75rem; line-height: 1; }
.planet-card-left .nm { font-family: 'Syne', sans-serif; font-weight: 700; font-size: 1.05rem; margin-top: 0.4rem; }

/* Plotly: рамка + відступ зверху, щоб заголовок графіка не обрізався */
[data-testid="stPlotlyChart"] {
  border-radius: 22px !important;
  overflow: visible !important;
  border: 1px solid rgba(255,255,255,0.1) !important;
  box-shadow: 0 16px 48px rgba(0,0,0,0.38), 0 0 0 1px rgba(139, 92, 246, 0.08) !important;
  background: rgba(8, 10, 22, 0.4) !important;
  margin-bottom: 1.25rem;
  padding: 12px 6px 8px 6px !important;
}
[data-testid="stPlotlyChart"] .js-plotly-plot,
[data-testid="stPlotlyChart"] .plotly {
  border-radius: 20px;
  overflow: hidden;
}

div[data-testid="stExpander"] details {
  background: rgba(10, 12, 26, 0.75);
  border: 1px solid var(--glass-edge);
  border-radius: 16px;
  backdrop-filter: blur(8px);
}
div[data-testid="stExpander"] summary {
  font-family: 'Syne', sans-serif;
  font-weight: 600;
  letter-spacing: 0.04em;
}

.stDataFrame {
  border-radius: 16px !important;
  overflow: hidden !important;
  border: 1px solid var(--glass-edge) !important;
  box-shadow: 0 12px 40px rgba(0,0,0,0.3) !important;
}

[data-testid="stNumberInput"] label p {
  font-size: 1rem !important;
  font-weight: 600 !important;
  color: var(--text) !important;
}
[data-testid="stNumberInput"] input {
  font-family: 'IBM Plex Mono', monospace !important;
  font-size: 1.1rem !important;
  border-radius: 12px !important;
}

[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(145deg, rgba(139, 92, 246, 0.1) 0%, rgba(34, 211, 238, 0.05) 100%) !important;
  border: 1px solid rgba(139, 92, 246, 0.25) !important;
  border-radius: 20px !important;
  padding: 1rem 1.15rem 1.15rem 1.15rem !important;
  margin-bottom: 1rem !important;
  backdrop-filter: blur(12px) !important;
  box-shadow: 0 12px 40px rgba(0,0,0,0.28) !important;
}

/* Слайдер и select */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
  background: linear-gradient(135deg, var(--violet), var(--cyan)) !important;
  box-shadow: 0 0 16px var(--glow-violet) !important;
}
[data-baseweb="select"] > div {
  border-radius: 12px !important;
  border-color: rgba(139, 92, 246, 0.35) !important;
  background: rgba(8, 10, 22, 0.85) !important;
}

.stCaption { color: var(--muted) !important; opacity: 0.92; }

[data-testid="stSlider"] { margin-bottom: 1.1rem !important; }
.block-container p { line-height: 1.6; }

.footer-hint {
  text-align: center;
  font-size: 0.8rem;
  color: #5c6a8e;
  margin-top: 3rem;
  padding-top: 1.5rem;
  border-top: 1px solid rgba(255,255,255,0.06);
  letter-spacing: 0.06em;
}
</style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def load_planets() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["period_years"] = df["period_days"] / 365.256
    df["light_time_min"] = (df["distance_au"] * AU_KM / C_LIGHT_KM_S) / 60.0
    df["weight_ratio"] = df["surface_gravity_ms2"] / 9.806
    df["color"] = df["body_type"].map(COLOR_MAP)
    df["name_uk"] = df["name"].map(UK_NAMES)
    return df


def _axis_title(text: str, *, standoff: int = 28) -> dict:
    """Відступ підпису осі від підписів делень — без накладання."""
    return dict(text=text, font=dict(size=12, color=TEXT_MUTED), standoff=standoff)


def fig_orbit_map(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    order = ["rocky", "gas_giant", "ice_giant", "dwarf"]
    for btype in order:
        sub = df[df["body_type"] == btype].sort_values("distance_au")
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["distance_au"],
                y=sub["period_years"],
                mode="markers",
                name=BODY_LABELS_UK.get(btype, btype),
                marker=dict(
                    size=sub["radius_earth"].clip(lower=10, upper=78),
                    color=sub["color"],
                    opacity=0.95,
                    line=dict(width=2, color="rgba(255,255,255,0.5)"),
                ),
                customdata=np.stack(
                    [
                        sub["name_uk"].values,
                        sub["mass_earth"].values,
                        sub["moons"].values,
                        sub["radius_earth"].values,
                        sub["light_time_min"].values,
                    ],
                    axis=1,
                ),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "a = %{x:.3f} а.о.<br>"
                    "Рік %{y:.2f} земних<br>"
                    "M %{customdata[1]:.3g} M⊕ · R %{customdata[3]:.2f} R⊕<br>"
                    "Супутників %{customdata[2]} · Світло ~%{customdata[4]:.1f} хв<br>"
                    "<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        **_plotly_base_layout(
            "Карта орбіт",
            "логарифмічні осі · маркер ∝ радіусу · назви в підказці",
            margin=dict(l=68, r=48, t=138, b=104),
        ),
        xaxis=dict(
            title=_axis_title("Велика піввісь a, а.о.", standoff=14),
            type="log",
            automargin=True,
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            showline=True,
            linecolor="rgba(255,255,255,0.12)",
            tickfont=dict(family=PLOT_Mono, size=11, color=TEXT_MUTED),
            showspikes=True,
            spikesnap="cursor",
            spikecolor="rgba(167,139,250,0.35)",
        ),
        yaxis=dict(
            title=_axis_title("Період обертання, земних років", standoff=36),
            type="log",
            automargin=True,
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            showline=True,
            linecolor="rgba(255,255,255,0.12)",
            tickfont=dict(family=PLOT_Mono, size=11, color=TEXT_MUTED),
            showspikes=True,
            spikesnap="cursor",
            spikecolor="rgba(167,139,250,0.35)",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            x=0.5,
            xanchor="center",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        ),
        height=580,
        hovermode="closest",
    )
    return fig


def fig_kepler(df: pd.DataFrame, slope_fit: float, intercept_fit: float) -> go.Figure:
    log_a = np.log10(df["distance_au"].values)
    log_t = np.log10(df["period_years"].values)
    a_line = np.linspace(log_a.min() - 0.06, log_a.max() + 0.06, 100)
    theory = 1.5 * a_line
    fit_line = slope_fit * a_line + intercept_fit

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=log_a,
            y=log_t,
            mode="markers",
            marker=dict(
                size=20,
                color=df["color"],
                line=dict(width=2, color="rgba(255,255,255,0.55)"),
            ),
            customdata=np.stack([df["name_uk"].values, df["period_years"].values, df["distance_au"].values], axis=1),
            name="Дані",
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "lg a = %{x:.3f}<br>"
                "lg T = %{y:.3f}<br>"
                "a ≈ %{customdata[2]:.3f} а.о., рік ≈ %{customdata[1]:.3f}<br>"
                "<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=a_line,
            y=theory,
            mode="lines",
            name="Теорія · нахил 1.50",
            line=dict(dash="6px 4px", width=2.5, color=ACCENT2),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=a_line,
            y=fit_line,
            mode="lines",
            name=f"МНК · {slope_fit:.3f}",
            line=dict(width=2, color=ACCENT),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        **_plotly_base_layout(
            "III закон Кеплера",
            "у логарифмах період і піввісь на одній прямій · деталі в підказці",
            margin=dict(l=92, r=52, t=138, b=104),
        ),
        xaxis=dict(
            title=_axis_title("lg (a / 1 а.о.)", standoff=22),
            automargin=True,
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            showline=True,
            linecolor="rgba(255,255,255,0.12)",
            tickfont=dict(family=PLOT_Mono, size=11, color=TEXT_MUTED),
            showspikes=True,
            spikesnap="cursor",
            spikecolor="rgba(167,139,250,0.25)",
        ),
        yaxis=dict(
            title=_axis_title("lg (T / 1 рік)", standoff=52),
            automargin=True,
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            showline=True,
            linecolor="rgba(255,255,255,0.12)",
            tickfont=dict(family=PLOT_Mono, size=11, color=TEXT_MUTED),
            showspikes=True,
            spikesnap="cursor",
            spikecolor="rgba(167,139,250,0.25)",
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            x=0.5,
            xanchor="center",
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=TEXT_MUTED),
        ),
        height=580,
    )
    return fig


def fig_weights(wdf: pd.DataFrame, body_by_name: pd.Series, name_key: str = "name_uk") -> go.Figure:
    rev = wdf.iloc[::-1].reset_index(drop=True)
    colors = [COLOR_MAP[body_by_name[n]] for n in rev["name"]]
    labels = rev[name_key].tolist()
    xmax = float(rev["apparent_kg"].max()) * 1.18
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=rev["apparent_kg"],
            orientation="h",
            marker=dict(
                color=colors,
                opacity=0.95,
                line=dict(color="rgba(255,255,255,0.45)", width=1.2),
            ),
            customdata=rev["name"].tolist(),
            text=[f"{v:.1f} кг" for v in rev["apparent_kg"]],
            # Підписи збоку на темному фоні — не зливаються з жовтим/блакитним стовпчиком
            textposition="outside",
            textangle=0,
            cliponaxis=False,
            textfont=dict(family=PLOT_Mono, size=12, color="#e8ecff"),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "≈ %{x:.1f} кг на вагах<br>"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        **_plotly_base_layout(
            "Вага на побутових вагах",
            "якщо відкалібрували на Землі й перенесли прилад",
            # Великий верхній відступ — заголовок не накриває перший ряд (Меркурій)
            margin=dict(l=14, r=36, t=178, b=88),
        ),
        xaxis=dict(
            title=_axis_title("Показання, кг", standoff=18),
            range=[0, xmax],
            automargin=True,
            gridcolor="rgba(255,255,255,0.06)",
            zeroline=False,
            showline=True,
            linecolor="rgba(255,255,255,0.1)",
            tickfont=dict(family=PLOT_Mono, size=11, color=TEXT_MUTED),
        ),
        yaxis=dict(
            title="",
            automargin=True,
            tickfont=dict(family=PLOT_FONT, size=12, color=TEXT_MAIN),
            side="left",
        ),
        height=540,
        bargap=0.36,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Сонячна система",
        page_icon="🪐",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_styles()

    df = load_planets()

    st.markdown(
        """
<div class="hero-wrap">
  <div class="hero-orbit" aria-hidden="true"></div>
  <div class="hero-kicker">Інтерактивна обсерваторія</div>
  <div class="hero-title">Космос у цифрах</div>
  <div class="hero-sub">Орбіти, III закон Кеплера, затримка світла й «вага» на інших світах — у спокійному скляному інтерфейсі. Величини зведені до реальних порядків із відкритих планетних довідників.</div>
</div>
<div class="badge-row">
  <span class="badge">Кеплер</span>
  <span class="badge badge-amber">NASA · JPL</span>
  <span class="badge badge-cyan">Pandas · Plotly</span>
  <span class="badge">Streamlit</span>
</div>
        """,
        unsafe_allow_html=True,
    )

    log_a = np.log10(df["distance_au"].values)
    log_t = np.log10(df["period_years"].values)
    slope_fit, intercept_fit = np.polyfit(log_a, log_t, 1)
    resid = log_t - (slope_fit * log_a + intercept_fit)
    rmse = float(np.sqrt(np.mean(resid**2)))

    chart_cfg = {
        "scrollZoom": True,
        "displayModeBar": True,
        "displaylogo": False,
        "doubleClick": "reset",
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {
            "format": "png",
            "filename": "cosmic_chart",
            "height": 900,
            "width": 1400,
            "scale": 2,
        },
    }

    k1, k2 = st.columns(2, gap="large", vertical_alignment="top")
    with k1:
        st.plotly_chart(fig_orbit_map(df), use_container_width=True, config=chart_cfg)
    with k2:
        st.plotly_chart(fig_kepler(df, slope_fit, intercept_fit), use_container_width=True, config=chart_cfg)

    st.markdown(
        f"""
<div class="glass-panel">
<strong>Перевірка на даних:</strong> модель <code>lg T ≈ {slope_fit:.3f}·lg a + {intercept_fit:.3f}</code>
— нахил має збігатися з <code>1.500</code>. Середня похибка в логарифмі <code>{rmse:.4f}</code>.
Точки лежать на одній прямій — саме так виглядає III закон Кеплера на масштабах Сонячної системи.
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-label">Затримка сигналу</p>', unsafe_allow_html=True)
    sel = st.select_slider(
        "Оберіть об'єкт",
        options=df["name"].tolist(),
        value="Earth",
        format_func=lambda x: UK_NAMES.get(x, x),
        help="Час польоту світла від Сонця до об'єкта за середньої відстані (спрощено, вакуум).",
    )
    row = df[df["name"] == sel].iloc[0]
    lt = row["light_time_min"]
    gl = PLANET_GLYPH.get(sel, "✦")
    nm_do = UK_NAMES_GENITIVE.get(sel, row["name_uk"])
    st.markdown(
        f"""
<div class="light-card">
  <div class="glyph">{gl}</div>
  <div class="big">{lt:.1f} хв</div>
  <div class="lbl">сонячне світло до <b>{nm_do}</b> · вакуум · середня відстань</div>
</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Розрахунок: а.о. у кілометрах і швидкість світла. Для зв'язку з місіями додаються орбіти, ретранслятори й апаратні затримки."
    )

    st.markdown('<p class="section-label">Інтерактив</p>', unsafe_allow_html=True)
    with st.container(border=True):
        st.caption("МАСА ТІЛА · КГ")
        mass_kg = st.number_input(
            "Ваша маса (кг)",
            min_value=1.0,
            max_value=200.0,
            value=70.0,
            step=0.5,
            format="%.2f",
            help="На Землі побутові ваги показують те саме число, що й маса спокою. Розділювач десятків залежить від мови системи.",
        )
    names_ordered = df.sort_values("distance_au")["name"].tolist()
    g_idx = df.set_index("name")["surface_gravity_ms2"]
    body_idx = df.set_index("name")["body_type"]
    wdf = pd.DataFrame(
        {
            "name": names_ordered,
            "name_uk": [UK_NAMES[n] for n in names_ordered],
            "apparent_kg": [g_idx[n] / 9.806 * mass_kg for n in names_ordered],
        }
    )
    st.plotly_chart(fig_weights(wdf, body_idx), use_container_width=True, config=chart_cfg)

    st.markdown('<p class="section-label">Картка світу</p>', unsafe_allow_html=True)
    pick = st.selectbox(
        "Об'єкт",
        df["name"].tolist(),
        index=2,
        format_func=lambda x: UK_NAMES.get(x, x),
        label_visibility="collapsed",
    )
    p = df[df["name"] == pick].iloc[0]
    rot = p["rotation_days"]
    rot_note = " · ретроградне обертання" if rot < 0 else ""
    glyph = PLANET_GLYPH.get(pick, "✦")
    bc = p["color"]
    st.markdown(
        f"""
<div class="planet-card">
  <div class="planet-card-left" style="border-color: {bc}55; box-shadow: inset 0 0 32px {bc}22;">
    <div class="g">{glyph}</div>
    <div class="nm" style="color:{bc}">{p['name_uk']}</div>
  </div>
  <div style="flex:1;min-width:0;">
    <p style="margin:0 0 0.75rem 0;font-size:0.95rem;color:#9ca8c9;line-height:1.55;overflow-wrap:break-word;">
      <strong style="color:#e8ecff;">g</strong> {p['surface_gravity_ms2']} м/с²
      &nbsp;·&nbsp; <strong style="color:#e8ecff;">вісь</strong> {p['axial_tilt_deg']}°
      &nbsp;·&nbsp; <strong style="color:#e8ecff;">T</strong> ~ {p['mean_temp_c']} °C
      &nbsp;·&nbsp; <strong style="color:#e8ecff;">доба</strong> ~ {abs(rot):.3g} зем.{rot_note}
    </p>
    <p style="margin:0;font-size:1.02rem;line-height:1.6;color:#c7cbde;overflow-wrap:break-word;">{p['note_uk']}</p>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="section-label">Таблиця даних</p>', unsafe_allow_html=True)
    show = df.drop(columns=["weight_ratio", "color"]).copy()
    show.insert(0, "назва", show["name_uk"])
    show["тип"] = show["body_type"].map(BODY_LABELS_UK)
    show = show.drop(columns=["body_type", "name", "name_uk"])
    show["period_years"] = show["period_years"].round(4)
    show["light_time_min"] = show["light_time_min"].round(2)
    st.dataframe(
        show,
        use_container_width=True,
        hide_index=True,
        height=360,
        column_config={
            "назва": st.column_config.TextColumn("Назва", width="small"),
            "тип": st.column_config.TextColumn("Тип", width="medium"),
            "distance_au": st.column_config.NumberColumn("a, а.о.", format="%.4f"),
            "period_days": st.column_config.NumberColumn("Період, доба"),
            "mass_earth": st.column_config.NumberColumn("M, M⊕", format="%.4f"),
            "radius_earth": st.column_config.NumberColumn("R, R⊕", format="%.4f"),
            "moons": st.column_config.NumberColumn("Супутники"),
            "surface_gravity_ms2": st.column_config.NumberColumn("g", format="%.2f"),
            "rotation_days": st.column_config.NumberColumn("Доба, земн.", format="%.4f"),
            "axial_tilt_deg": st.column_config.NumberColumn("Нахил °", format="%.2f"),
            "mean_temp_c": st.column_config.NumberColumn("°C"),
            "period_years": st.column_config.NumberColumn("Рік, земн.", format="%.4f"),
            "light_time_min": st.column_config.NumberColumn("Світло, хв", format="%.2f"),
            "note_uk": st.column_config.TextColumn("Цікавий факт", width="large"),
        },
    )

    with st.expander("Джерела й застереження"):
        st.markdown(
            """
            - **Орбіти й маси** — оглядові значення NASA Planetary Fact Sheet / HORIZONS, заокруглені.
            - **Температура** — орієнтовна середня оцінка, не кліматична модель.
            - **Вага на вагах** — метафора через відношення поверхневого **g** до земного.
            """
        )

    st.markdown(
        '<p class="footer-hint">Для тих, хто дивиться на дані як на зоряне небо · 2026</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
