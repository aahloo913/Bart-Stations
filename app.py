import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="BART Dashboard", page_icon="🚇", layout="wide")

# ── Load data ──────────────────────────────────────────────────
@st.cache_data
def load():
    monthly    = pd.read_parquet('bart_monthly.parquet')
    merged     = pd.read_parquet('bart_merged.parquet')
    ghg_county = pd.read_parquet('bart_ghg_county.parquet')
    annual     = pd.read_parquet('bart_annual.parquet')
    monthly['date'] = pd.to_datetime(monthly['date'])
    merged['date']  = pd.to_datetime(merged['date'])
    return monthly, merged, ghg_county, annual

monthly, merged, ghg_county, annual_bart = load()

# ── Sidebar ────────────────────────────────────────────────────
st.sidebar.title("🚇 BART Dashboard")
st.sidebar.markdown("---")

year_range = st.sidebar.slider("Year range",
    int(monthly.year.min()), int(monthly.year.max()),
    (int(monthly.year.min()), int(monthly.year.max())))

era_filter = st.sidebar.multiselect("Era",
    ['Pre-COVID', 'COVID', 'Recovery'],
    default=['Pre-COVID', 'COVID', 'Recovery'])

st.sidebar.markdown("---")
st.sidebar.caption(f"Data: {monthly.year.min()}–{monthly.year.max()}")

# ── Filter ─────────────────────────────────────────────────────
fm = monthly[monthly.year.between(*year_range) & monthly.era.isin(era_filter)]
fm_merged = merged[merged.year.between(*year_range)]

ERA_COLORS = {
    'Pre-COVID': '#00b4d8',
    'COVID':     '#e74c3c',
    'Recovery':  '#2a9d5c'
}

# ── Tabs ───────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🌦️ Weather",
    "💼 Unemployment",
    "🌿 Greenhouse Gas",
    "🤖 Predictions"
])

# ══════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
with tab1:
    st.title("🚇 BART — Why It Still Matters")
    st.markdown("Ridership is down but the system is more essential than ever.")

    # KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Trips", f"{fm.trips.sum()/1e6:.1f}M")
    c2.metric("Avg Monthly", f"{fm.trips.mean()/1e3:.0f}K")
    c3.metric("Peak Year", str(fm.groupby('year')['trips'].sum().idxmax()))
    if 2019 in fm.year.values:
        base = fm[fm.year==2019].trips.sum()
        latest = fm[fm.year==fm.year.max()].trips.sum()
        c4.metric("Recovery vs 2019", f"{latest/base*100:.0f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Annual ridership")
        annual = fm.groupby(['year','era'])['trips'].sum().reset_index()
        fig = px.bar(annual, x='year', y='trips', color='era',
                     color_discrete_map=ERA_COLORS,
                     template='plotly_white',
                     labels={'trips':'Total trips','year':'Year','era':'Era'})
        fig.update_layout(yaxis_tickformat='.2s', height=350,
                          legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Monthly trend")
        fig2 = px.line(fm.sort_values('date'), x='date', y='trips',
                       color='era', color_discrete_map=ERA_COLORS,
                       template='plotly_white',
                       labels={'trips':'Trips','date':'Date','era':'Era'})
        fig2.update_layout(yaxis_tickformat='.2s', height=350,
                           legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Monthly ridership heatmap")
    pivot = fm.pivot_table(index='year', columns='month',
                           values='trips', aggfunc='sum').fillna(0)
    pivot.columns = ['Jan','Feb','Mar','Apr','May','Jun',
                     'Jul','Aug','Sep','Oct','Nov','Dec']
    fig3 = px.imshow(pivot/1e6, color_continuous_scale='YlOrRd',
                     text_auto='.1f', aspect='auto',
                     labels=dict(color='Trips (M)'))
    fig3.update_layout(height=300)
    st.plotly_chart(fig3, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Year-over-year change")
        yoy = fm.groupby('year')['trips'].sum().pct_change().mul(100).dropna().reset_index()
        yoy.columns = ['year','pct']
        yoy['color'] = yoy.pct.apply(lambda x: 'Increase' if x>=0 else 'Decrease')
        fig4 = px.bar(yoy, x='year', y='pct', color='color',
                      color_discrete_map={'Increase':'#2a9d5c','Decrease':'#e74c3c'},
                      template='plotly_white',
                      labels={'pct':'% change','year':'Year'})
        fig4.add_hline(y=0, line_color='gray')
        fig4.update_layout(yaxis_ticksuffix='%', height=320, showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        st.subheader("Pre vs post COVID comparison")
        era_totals = fm.groupby('era')['trips'].sum().reset_index()
        fig5 = px.pie(era_totals, values='trips', names='era',
                      color='era', color_discrete_map=ERA_COLORS,
                      template='plotly_white')
        fig5.update_layout(height=320)
        st.plotly_chart(fig5, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# TAB 2 — WEATHER
# ══════════════════════════════════════════════════════════════
with tab2:
    st.title("🌦️ Weather Effects on Ridership")
    wx = fm_merged.dropna(subset=['temp_avg','precip_total'])

    if len(wx) == 0:
        st.warning("No weather data found — make sure bart_merged.parquet has weather columns.")
    else:
        corr_temp = wx['temp_avg'].corr(wx['trips'])
        corr_prcp = wx['precip_total'].corr(wx['trips'])

        c1, c2 = st.columns(2)
        c1.metric("Temp correlation", f"{corr_temp:.3f}")
        c2.metric("Precipitation correlation", f"{corr_prcp:.3f}")

        st.info("Correlation close to -1 means more rain = fewer riders. "
                "Close to +1 means more of that = more riders. "
                "Close to 0 means no relationship.")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            fig = px.scatter(wx, x='temp_avg', y='trips',
                             color='era', color_discrete_map=ERA_COLORS,
                             opacity=0.6,
                             template='plotly_white',
                             labels={'temp_avg':'Avg temperature (°C)',
                                     'trips':'Monthly trips','era':'Era'},
                             title='Temperature vs ridership')
            fig.update_layout(height=380, yaxis_tickformat='.2s')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.scatter(wx, x='precip_total', y='trips',
                              color='era', color_discrete_map=ERA_COLORS,
                              opacity=0.6,
                              template='plotly_white',
                              labels={'precip_total':'Monthly precipitation (mm)',
                                      'trips':'Monthly trips','era':'Era'},
                              title='Precipitation vs ridership')
            fig2.update_layout(height=380, yaxis_tickformat='.2s')
            st.plotly_chart(fig2, use_container_width=True)

        st.info("💡 On rainy days driving gets worse — accidents, congestion, parking — "
                "while BART becomes more attractive. The Bay Area gets ~25 rainy days "
                "per winter month, making BART essential weather-proof transit.")

# ══════════════════════════════════════════════════════════════
# TAB 3 — UNEMPLOYMENT
# ══════════════════════════════════════════════════════════════
with tab3:
    st.title("💼 Unemployment & Ridership")
    econ = fm_merged.dropna(subset=['unemployment'])

    if len(econ) == 0:
        st.warning("No unemployment data found in bart_merged.parquet.")
    else:
        pre  = econ[econ.year <= 2019]
        post = econ[econ.year >= 2022]
        corr_all  = econ['unemployment'].corr(econ['trips'])
        corr_pre  = pre['unemployment'].corr(pre['trips']) if len(pre) > 2 else None
        corr_post = post['unemployment'].corr(post['trips']) if len(post) > 2 else None

        c1, c2, c3 = st.columns(3)
        c1.metric("Overall correlation", f"{corr_all:.3f}")
        if corr_pre:  c2.metric("Pre-COVID correlation", f"{corr_pre:.3f}")
        if corr_post: c3.metric("Post-COVID correlation", f"{corr_post:.3f}")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            econ_sorted = econ.sort_values('date')
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Scatter(x=econ_sorted.date, y=econ_sorted.trips/1e6,
                           name='BART trips (M)',
                           line=dict(color='#00b4d8', width=2)),
                secondary_y=False)
            fig.add_trace(
                go.Scatter(x=econ_sorted.date, y=econ_sorted.unemployment,
                           name='Unemployment',
                           line=dict(color='#e74c3c', width=2, dash='dash')),
                secondary_y=True)
            fig.update_layout(title='Ridership vs unemployment over time',
                              height=400, template='plotly_white',
                              legend=dict(orientation='h', y=1.1))
            fig.update_yaxes(title_text='Trips (millions)', secondary_y=False)
            fig.update_yaxes(title_text='Unemployment (thousands)', secondary_y=True)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.scatter(econ, x='unemployment', y='trips',
                              color='era', color_discrete_map=ERA_COLORS,
                              opacity=0.7,
                              template='plotly_white',
                              labels={'unemployment':'Unemployment (thousands)',
                                      'trips':'Monthly trips','era':'Era'},
                              title='Unemployment vs ridership by era')
            fig2.update_layout(height=400, yaxis_tickformat='.2s')
            st.plotly_chart(fig2, use_container_width=True)

        if corr_pre and corr_post:
            st.info(
                f"💡 **The WFH disconnect:** Pre-COVID, unemployment and ridership had a "
                f"strong inverse relationship (r = {corr_pre:.2f}) — more jobs = more riders. "
                f"Post-COVID this weakened (r = {corr_post:.2f}) because people have jobs "
                f"but work from home. This means ridership can still recover further as "
                f"return-to-office expands — BART's infrastructure is ready."
            )

# ══════════════════════════════════════════════════════════════
# TAB 4 — GREENHOUSE GAS
# ══════════════════════════════════════════════════════════════
with tab4:
    st.title("🌿 The Environmental Case for BART")
    st.markdown("Every BART trip is a car trip — and its emissions — not taken.")

    AVG_TRIP_MILES     = 15
    CAR_CO2_KG_PER_MI  = 0.404
    BART_CO2_KG_PER_MI = 0.090
    SOLO_DRIVER_RATE   = 0.75
    savings_per_trip   = (CAR_CO2_KG_PER_MI - BART_CO2_KG_PER_MI) \
                         * AVG_TRIP_MILES * SOLO_DRIVER_RATE

    annual_co2 = fm.groupby(['year','era'])['trips'].sum().reset_index()
    annual_co2['co2_saved_mt'] = annual_co2.trips * savings_per_trip / 1000

    baseline_co2 = annual_co2[annual_co2.year==2019]['co2_saved_mt'].values[0] \
                   if 2019 in annual_co2.year.values else None

    c1, c2, c3 = st.columns(3)
    c1.metric("CO2 saved per trip", f"{savings_per_trip:.1f} kg")
    c2.metric("Total CO2 saved", f"{annual_co2.co2_saved_mt.sum()/1000:.0f}K metric tons")
    if baseline_co2:
        latest_co2 = annual_co2[annual_co2.year==annual_co2.year.max()]['co2_saved_mt'].values[0]
        c3.metric("vs 2019 savings",
                  f"{latest_co2/baseline_co2*100:.0f}%",
                  delta=f"{(latest_co2-baseline_co2)/1000:.1f}K ton gap")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(annual_co2, x='year', y='co2_saved_mt',
                     color='era', color_discrete_map=ERA_COLORS,
                     template='plotly_white',
                     labels={'co2_saved_mt':'Metric tons CO2 saved',
                             'year':'Year','era':'Era'},
                     title='Estimated CO2 saved by BART annually')
        if baseline_co2:
            fig.add_hline(y=baseline_co2, line_dash='dash',
                          line_color='gray', annotation_text='2019 baseline')
        fig.update_layout(height=380, yaxis_tickformat='.2s',
                          legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if len(ghg_county) > 0:
            bart_counties = ['Alameda County','Contra Costa County',
                             'San Francisco County','San Mateo County',
                             'Santa Clara County']
            ghg_sub = ghg_county[ghg_county.county.isin(bart_counties)]
            fig2 = px.line(ghg_sub, x='year',
                           y='ghg_transport_metrictons',
                           color='county',
                           markers=True, template='plotly_white',
                           labels={'ghg_transport_metrictons':'Transport emissions (MT)',
                                   'year':'Year','county':'County'},
                           title='Transport emissions by BART county (2010–2015)')
            fig2.update_layout(height=380, yaxis_tickformat='.2s',
                               legend=dict(orientation='h', y=1.1,
                                           font=dict(size=9)))
            st.plotly_chart(fig2, use_container_width=True)

    if baseline_co2:
        annual_co2['co2_gap'] = baseline_co2 - annual_co2['co2_saved_mt']
        gap = annual_co2[annual_co2.year >= 2020]
        fig3 = px.bar(gap, x='year', y='co2_gap',
                      color='co2_gap', color_continuous_scale='Reds',
                      template='plotly_white',
                      labels={'co2_gap':'CO2 savings gap (MT)','year':'Year'},
                      title='CO2 savings lost vs 2019 — the climate cost of reduced ridership')
        fig3.update_layout(height=320, coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    st.info(
        f"🌿 Each BART trip saves ~{savings_per_trip:.1f} kg CO2 vs driving "
        f"(EPA vehicle emissions: {CAR_CO2_KG_PER_MI} kg/mi, "
        f"BART on renewable energy: {BART_CO2_KG_PER_MI} kg/mi, "
        f"over {AVG_TRIP_MILES} avg trip miles). "
        f"Every ridership recovery point is a direct climate win."
    )

# ══════════════════════════════════════════════════════════════
# TAB 5 — PREDICTIONS
# ══════════════════════════════════════════════════════════════
with tab5:
    st.title("🤖 Ridership Prediction Model")
    st.markdown("Random Forest + Linear Regression trained on your actual BART data.")

    col1, col2, col3 = st.columns(3)

    model_df = fm_merged.copy()
    model_df['is_summer']         = model_df.month.isin([6,7,8]).astype(int)
    model_df['is_winter']         = model_df.month.isin([12,1,2]).astype(int)
    model_df['years_since_covid'] = (model_df.year - 2020).clip(lower=0)
    model_df['recovery_month']    = ((model_df.year-2022)*12+model_df.month).clip(lower=0)
    model_df['month_sin']         = np.sin(2*np.pi*model_df.month/12)
    model_df['month_cos']         = np.cos(2*np.pi*model_df.month/12)
    model_df = model_df.sort_values(['year','month']).reset_index(drop=True)
    model_df['trips_lag1']        = model_df.trips.shift(1)
    model_df['trips_lag12']       = model_df.trips.shift(12)

    FEATURES = ['year','month','quarter','is_covid','post_covid',
                'month_sin','month_cos','is_summer','is_winter',
                'years_since_covid','recovery_month']

    if 'temp_avg' in model_df.columns:
        FEATURES += ['temp_avg','precip_total','rainy_days']
    if 'unemployment' in model_df.columns:
        FEATURES += ['unemployment']

    FEATURES = [f for f in FEATURES if f in model_df.columns]
    model_df = model_df.dropna(subset=FEATURES+['trips'])

    X = model_df[FEATURES]
    y = model_df['trips']

    if len(X) < 20:
        st.warning("Not enough data — expand your year range in the sidebar.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=True, random_state=42)

    with st.spinner("Training model..."):
        rf = RandomForestRegressor(n_estimators=n_trees, max_depth=max_depth,
                                    random_state=42, n_jobs=-1)
        lr = LinearRegression()
        rf.fit(X_train, y_train)
        lr.fit(X_train, y_train)
        rf_preds = rf.predict(X_test)
        lr_preds = lr.predict(X_test)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RF R²",  f"{r2_score(y_test, rf_preds):.3f}")
    m2.metric("RF MAE", f"{mean_absolute_error(y_test, rf_preds)/1e3:.1f}K trips/mo")
    m3.metric("LR R²",  f"{r2_score(y_test, lr_preds):.3f}")
    m4.metric("LR MAE", f"{mean_absolute_error(y_test, lr_preds)/1e3:.1f}K trips/mo")

    st.markdown("---")
    col1, col2 = st.columns(2)
# Sort test set by date so the chart looks clean
test_df = model_df.loc[X_test.index].copy()
test_df['rf_pred'] = rf_preds
test_df['lr_pred'] = lr_preds
test_df = test_df.sort_values('date')

with col1:
        fig = go.Figure()
        fig.add_scatter(x=test_df.date, y=test_df.trips/1e6,
                name='Actual', line=dict(color='white', width=2))
        fig.add_scatter(x=test_df.date, y=test_df.rf_pred/1e6,
                name='Random Forest',
                line=dict(color='#00b4d8', width=2, dash='dash'))
        fig.add_scatter(x=test_df.date, y=test_df.lr_pred/1e6,
                name='Linear Regression',
                line=dict(color='#f4a523', width=2, dash='dot'))
        fig.update_layout(title='Actual vs predicted (test set)',
                  height=400, template='plotly_white',
                  yaxis_title='Trips (millions)',
                  xaxis_title='Date',
                  legend=dict(orientation='h', y=1.1))
        st.plotly_chart(fig, use_container_width=True)

with col2:
        feat_imp = pd.DataFrame({'feature': FEATURES, 'importance': rf.feature_importances_}).sort_values('importance')
        fig2 = px.bar(feat_imp, x='importance', y='feature',
              orientation='h', color='importance',
              color_continuous_scale='Blues',
              template='plotly_white',
              labels={'importance':'Importance','feature':'Feature'},
              title='What drives ridership — feature importance')
        fig2.update_layout(height=400, coloraxis_showscale=False)
        fig2.update_layout(height=400, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

st.info(
        f"🤖 R² = {r2_score(y_test, rf_preds):.2f} means the model explains "
        f"{r2_score(y_test, rf_preds)*100:.0f}% of ridership variance. "
        "The top features tell the real story — COVID and year dominate, "
        "confirming the pandemic was the single biggest structural shock. "
        "Adjust the sliders above and watch the model update live."
    )

with st.expander("What do these features mean?"):
        st.markdown("""
        | Feature | What it captures |
        |---------|-----------------|
        | `year` | Long-term growth/decline trend |
        | `is_covid` | 1 if 2020–2021, the covid years |
        | `post_covid` | 1 if 2022+, recovery years |
        | `month_sin/cos` | Cyclical month — Dec and Jan are close together |
        | `temp_avg` | Warmer months tend to have different ridership |
        | `precip_total` | Rain affects whether people drive or take BART |
        | `unemployment` | Fewer workers = fewer commuters |
        """)

st.markdown("---")
st.caption("Data: BART Monthly Ridership · NOAA Weather · BLS Unemployment · CARB GHG · Built with Streamlit")