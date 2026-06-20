import streamlit as st
import pandas as pd
import numpy as np
import joblib

# 1. Configuração da Página
st.set_page_config(page_title="Sports Analytics | Value Bet Finder", layout="wide")
st.title("⚽ Simulador Total de Confrontos")
st.markdown(
    "Selecione duas equipas. O sistema extrai o *Rating Elo* absoluto e a forma recente de cada uma para gerar as probabilidades do jogo!")


# 2. Carregar o Modelo, Scaler e Tradutor
@st.cache_resource
def load_assets():
    scaler = joblib.load('bd/modelos/scaler_rf.pkl')
    modelo = joblib.load('bd/modelos/random_forest_otimizado.pkl')
    le_teams = joblib.load('bd/modelos/le_teams.pkl')
    return scaler, modelo, le_teams


@st.cache_data
def load_data(_le_teams):
    # Carregar Dataset Preparado
    df = pd.read_csv('bd/dataset_preparado.csv')
    df['MatchDate'] = pd.to_datetime(df['MatchDate'])
    df = df.sort_values('MatchDate')

    # Descodificar equipas
    df['HomeTeam_Name'] = _le_teams.inverse_transform(df['HomeTeam'])
    df['AwayTeam_Name'] = _le_teams.inverse_transform(df['AwayTeam'])
    todas_equipas = sorted(list(set(df['HomeTeam_Name'].unique()) | set(df['AwayTeam_Name'].unique())))

    # Carregar Ratings Elo Originais
    elo_df = pd.read_csv('bd/EloRatings.csv')
    elo_df['date'] = pd.to_datetime(elo_df['date'])

    return df, elo_df, todas_equipas


scaler, modelo_rf, le_teams = load_assets()
df, elo_df, todas_equipas = load_data(le_teams)

# 3. Construtor do Confronto (Seleção de Equipas)
st.subheader("🔍 1. Criar Confronto")
col_t1, col_t2 = st.columns(2)

with col_t1:
    home_team = st.selectbox("🏠 Equipa da Casa:", todas_equipas, index=0)
with col_t2:
    away_team = st.selectbox("✈️ Equipa Visitante:", todas_equipas, index=1)


# Extrair Elo Ratings mais recentes da base de dados original
elo_home_data = elo_df[elo_df['club'] == home_team].sort_values('date')
elo_home_val = float(elo_home_data.iloc[-1]['elo']) if not elo_home_data.empty else 1500.0

elo_away_data = elo_df[elo_df['club'] == away_team].sort_values('date')
elo_away_val = float(elo_away_data.iloc[-1]['elo']) if not elo_away_data.empty else 1500.0

# O Cálculo Mágico do Diferencial!
elo_diff_calc = elo_home_val - elo_away_val

# Extrair o estado de Forma mais recente da Equipa da Casa
df_home = df[df['HomeTeam_Name'] == home_team]
if not df_home.empty:
    last_home = df_home.iloc[-1]
    home_record_val = float(last_home['HomeRecord'])
    form_home_val = float(last_home['FormMomentumHome'])
    gf5_home_val = int(last_home['GF5Home'])
    ga5_home_val = int(last_home['GA5Home'])
    shot_acc_home_val = float(last_home['ShotAccuracyHome'])
    # Estimativa de remates em casa
    shots_diff_home_avg = float(df_home.tail(5)['ShotsDifference'].mean())
else:
    home_record_val, form_home_val, gf5_home_val, ga5_home_val, shot_acc_home_val, shots_diff_home_avg = 7.0, 0.0, 5, 5, 0.3, 0.0

# Extrair o estado de Forma mais recente da Equipa Visitante
df_away = df[df['AwayTeam_Name'] == away_team]
if not df_away.empty:
    last_away = df_away.iloc[-1]
    away_record_val = float(last_away['AwayRecord'])
    form_away_val = float(last_away['FormMomentumAway'])
    gf5_away_val = int(last_away['GF5Away'])
    ga5_away_val = int(last_away['GA5Away'])
    shot_acc_away_val = float(last_away['ShotAccuracyAway'])
    # Estimativa de remates fora
    shots_diff_away_avg = float(df_away.tail(5)['ShotsDifference'].mean())
else:
    away_record_val, form_away_val, gf5_away_val, ga5_away_val, shot_acc_away_val, shots_diff_away_avg = 7.0, 0.0, 5, 5, 0.3, 0.0

# Cálculo estimado do diferencial de remates para este jogo específico
shots_diff_calc = (shots_diff_home_avg + shots_diff_away_avg) / 2

st.divider()

# Interface de Variáveis (Apenas para visualização/pequenos ajustes)
st.subheader("📊 2. Variáveis Preditivas do Modelo (Auto-Calculadas)")
st.success(
    f"✅ **Diferencial de Elo Calculado:** {home_team} ({elo_home_val:.2f}) - {away_team} ({elo_away_val:.2f}) = **{elo_diff_calc:.2f}**")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Qualidade e Contexto**")
    elo_diff = st.number_input("Diferencial de Elo (EloDifference)", value=elo_diff_calc, format="%.2f")
    home_record = st.number_input("Registo Casa (Pontos)", min_value=0.0, max_value=15.0, value=home_record_val)
    away_record = st.number_input("Registo Fora (Pontos)", min_value=0.0, max_value=15.0, value=away_record_val)
    form_home = st.number_input("Momento Forma Casa", value=form_home_val, format="%.2f")

with col2:
    st.markdown("**Eficácia Recente (Últ. 5 Jogos)**")
    gf5_home = st.number_input("Golos Marcados Casa", min_value=0, value=gf5_home_val)
    ga5_home = st.number_input("Golos Sofridos Casa", min_value=0, value=ga5_home_val)
    gf5_away = st.number_input("Golos Marcados Fora", min_value=0, value=gf5_away_val)
    ga5_away = st.number_input("Golos Sofridos Fora", min_value=0, value=ga5_away_val)

with col3:
    st.markdown("**Domínio e Cinismo**")
    shots_diff = st.number_input("Diferencial de Remates (Estimativa)", value=shots_diff_calc, format="%.2f")
    form_away = st.number_input("Momento Forma Fora", value=form_away_val, format="%.2f")
    shot_acc_home = st.number_input("Precisão Remate Casa", min_value=0.0, max_value=1.0, value=shot_acc_home_val)
    shot_acc_away = st.number_input("Precisão Remate Fora", min_value=0.0, max_value=1.0, value=shot_acc_away_val)

st.divider()

# Mercado Financeiro
st.subheader("💰 3. Mercado Financeiro (Odds ao Vivo)")
st.info("Insira as Odds atuais oferecidas pela Casa de Apostas para verificar se existe margem de lucro.")
col_odd1, col_odd2, col_odd3 = st.columns(3)

with col_odd1:
    odd_home = st.number_input("Odd Vitória Casa", min_value=1.01, value=2.10, format="%.2f")
with col_odd2:
    odd_draw = st.number_input("Odd Empate", min_value=1.01, value=3.40, format="%.2f")
with col_odd3:
    odd_away = st.number_input("Odd Vitória Fora", min_value=1.01, value=3.20, format="%.2f")

st.divider()

# O Motor Lógico Preditor
if st.button("🚀 Simular Confronto e Procurar Value Bet"):

    input_data = pd.DataFrame([[
        elo_diff, form_home, form_away, home_record, away_record,
        gf5_home, ga5_home, gf5_away, ga5_away,
        shots_diff, shot_acc_home, shot_acc_away
    ]], columns=[
        'EloDifference', 'FormMomentumHome', 'FormMomentumAway', 'HomeRecord', 'AwayRecord',
        'GF5Home', 'GA5Home', 'GF5Away', 'GA5Away',
        'ShotsDifference', 'ShotAccuracyHome', 'ShotAccuracyAway'
    ])

    input_scaled = scaler.transform(input_data)
    prob_modelo = modelo_rf.predict_proba(input_scaled)[0]
    prob_mercado = [1 / odd_home, 1 / odd_draw, 1 / odd_away]

    st.subheader("🎯 Resultados da Auditoria")

    res_col1, res_col2, res_col3 = st.columns(3)
    classes = [f"Vitória {home_team}", "Empate", f"Vitória {away_team}"]
    odds = [odd_home, odd_draw, odd_away]

    edge_seguranca = 0.02
    aposta_recomendada = None
    maior_vantagem = 0

    for i in range(3):
        nossa_p = prob_modelo[i]
        mercado_p = prob_mercado[i]
        vantagem = nossa_p - mercado_p

        with [res_col1, res_col2, res_col3][i]:
            st.markdown(f"### {classes[i]}")
            st.write(f"**Nossa Probabilidade:** {nossa_p * 100:.2f}%")
            st.write(f"**Prob. Mercado:** {mercado_p * 100:.2f}%")

            if vantagem > edge_seguranca:
                st.success(f"✅ Edge Positivo: +{vantagem * 100:.2f}%")
                if vantagem > maior_vantagem:
                    maior_vantagem = vantagem
                    aposta_recomendada = (classes[i], odds[i], vantagem)
            else:
                st.error(f"❌ Sem Valor (Edge: {vantagem * 100:.2f}%)")

    st.divider()
    if aposta_recomendada:
        st.info(
            f"🏆 **APOSTA DE VALOR DETETADA:** Recomendamos investir em **{aposta_recomendada[0]}** ({aposta_recomendada[1]:.2f}). O modelo detetou uma ineficiência de mercado de **{aposta_recomendada[2] * 100:.2f}%** a teu favor!")
    else:
        st.warning(
            "⛔ **PASSE:** O modelo não detetou nenhuma Ineficiência com margem superior a 2% para estas Odds. O mercado está bem calibrado.")