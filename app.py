import streamlit as st
import pandas as pd
import json
import numpy as np
import matplotlib.pyplot as plt

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="Dashboard Perbandingan S-Box",
    page_icon="🔐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FUNGSI LOAD DATA ASLI ---
@st.cache_data
def load_data():
    try:
        with open("results.json", "r") as f:
            results_data = json.load(f)
        df_ga = pd.read_csv("best_sbox_ga.csv")
        df_rn = pd.read_csv("best_sbox_resnet.csv")
        return results_data, df_ga, df_rn
    except FileNotFoundError:
        return None, None, None

results_data, df_ga, df_rn = load_data()

# --- SIDEBAR: PENGATURAN PARAMETER ---
st.sidebar.title("⚙️ Pengaturan Parameter")
st.sidebar.markdown("Atur parameter untuk memfilter hasil evaluasi model:")

# Input Parameter
st.sidebar.subheader("Genetic Algorithm (GA)")
ga_pop_size = st.sidebar.number_input("Ukuran Populasi (Population Size)", min_value=10, max_value=1000, value=100, step=10)
ga_generations = st.sidebar.number_input("Jumlah Generasi (Generations)", min_value=10, max_value=2000, value=300, step=10)

st.sidebar.subheader("ResNet")
rn_epochs = st.sidebar.number_input("Jumlah Epochs", min_value=10, max_value=2000, value=300, step=10)

if st.sidebar.button("🚀 Terapkan Pengaturan", use_container_width=True):
    st.sidebar.success("Tampilan diperbarui sesuai parameter!")

st.sidebar.divider()
st.sidebar.caption("Dashboard S-Box Generator © 2026")

# --- MAIN CONTENT: DASHBOARD ---
st.title("📊 Dashboard Perbandingan S-Box: GA vs ResNet")

if results_data is None:
    st.error("⚠️ File hasil tidak ditemukan. Pastikan `results.json`, `best_sbox_ga.csv`, dan `best_sbox_resnet.csv` ada di direktori yang sama.")
else:
    # 0. LOGIKA PEMOTONGAN DATA (SLICING) BERDASARKAN INPUT
    # Mengambil batas maksimal yang ada di file JSON
    max_ga_available = len(results_data['ga_results']['history_best']['nl'])
    max_rn_available = len(results_data['resnet_results']['history_best']['nl'])

    # Menentukan batas plot (tidak boleh melebihi data asli yang ada di JSON)
    limit_ga = min(ga_generations, max_ga_available)
    limit_rn = min(rn_epochs, max_rn_available)

    ga_hist_best = results_data['ga_results']['history_best']
    ga_hist_avg = results_data['ga_results']['history_avg']
    rn_hist_best = results_data['resnet_results']['history_best']
    rn_hist_avg = results_data['resnet_results']['history_avg']

    # Fungsi pembantu untuk mengambil nilai terakhir sesuai batas
    def get_last_metric(hist, key, limit):
        arr = hist.get(key, [])
        return arr[:limit][-1] if len(arr) > 0 else 0.0

    st.info(f"💡 **Info Tampilan:** Menampilkan data GA hingga Generasi ke-{limit_ga} dan ResNet hingga Epoch ke-{limit_rn} (Berdasarkan parameter sidebar).")

    # 1. TABEL PERBANDINGAN METRIK
    st.subheader("🏆 Hasil Akhir Metrik Evaluasi")
    
    metrics_data = {
        "Metrik": ["Nonlinearity (NL) ↑", "Strict Avalanche Criterion (SAC) → 0.5", "BIC-NL ↑", "Differential Approx. Prob (DAP) ↓", "Linear Approx. Prob (LAP) ↓", "Algebraic Degree (DEG) ↑", "Transparency Order (TO) ↓", "Signal-to-Noise Ratio (SNR) ↑"],
        "Target Ideal": ["Mendekati 112", "0.50000", "Mendekati 112", "Mendekati 0", "Mendekati 0", "Mendekati 7", "Mendekati 0", "Maksimal"],
        f"Hasil GA (Gen {limit_ga})": [
            f"{get_last_metric(ga_hist_best, 'nl', limit_ga):.6f}", f"{get_last_metric(ga_hist_best, 'sac', limit_ga):.6f}",
            f"{get_last_metric(ga_hist_best, 'bic', limit_ga):.6f}", f"{get_last_metric(ga_hist_best, 'dap', limit_ga):.6f}",
            f"{get_last_metric(ga_hist_best, 'lap', limit_ga):.6f}", f"{get_last_metric(ga_hist_best, 'deg', limit_ga):.6f}",
            f"{get_last_metric(ga_hist_best, 'to', limit_ga):.6f}", f"{get_last_metric(ga_hist_best, 'snr', limit_ga):.6f}"
        ], 
        f"Hasil ResNet (Epoch {limit_rn})": [
            f"{get_last_metric(rn_hist_best, 'nl', limit_rn):.6f}", f"{get_last_metric(rn_hist_best, 'sac', limit_rn):.6f}",
            f"{get_last_metric(rn_hist_best, 'bic', limit_rn):.6f}", f"{get_last_metric(rn_hist_best, 'dap', limit_rn):.6f}",
            f"{get_last_metric(rn_hist_best, 'lap', limit_rn):.6f}", f"{get_last_metric(rn_hist_best, 'deg', limit_rn):.6f}",
            f"{get_last_metric(rn_hist_best, 'to', limit_rn):.6f}", f"{get_last_metric(rn_hist_best, 'snr', limit_rn):.6f}"
        ]
    }
    st.table(pd.DataFrame(metrics_data))

    st.divider()

    # 2. GRAFIK DINAMIS 8 METRIK
    st.subheader("📈 Riwayat Eksplorasi 8 Metrik (Terpotong Sesuai Parameter)")

    gens_ga = np.arange(1, limit_ga + 1)
    gens_rn = np.arange(1, limit_rn + 1)

    plt.style.use('dark_background')
    fig_metrics = plt.figure(figsize=(22, 12))
    fig_metrics.patch.set_facecolor('#0E1117')

    COLORS = {
        'ga_best': '#58A6FF', 'ga_avg': '#1F6FEB', 'rn_best': '#39D353', 'rn_avg': '#238636',
        'target': '#F85149', 'bg': '#161B22', 'text': '#C9D1D9', 'border': '#30363D'
    }

    metrics_keys = ['nl', 'sac', 'bic', 'dap', 'lap', 'deg', 'to', 'snr']
    metrics_titles = [
        '1. Nonlinearity (NL)', '2. Strict Avalanche Criterion (SAC)', 
        '3. Bit Independence (BIC-NL)', '4. Differential Approx. Probability (DAP)',
        '5. Linear Approx. Probability (LAP)', '6. Algebraic Degree (DEG)',
        '7. Transparency Order (TO)', '8. Signal-to-Noise Ratio (SNR)'
    ]

    for i, (key, title) in enumerate(zip(metrics_keys, metrics_titles)):
        ax = fig_metrics.add_subplot(2, 4, i + 1)
        ax.set_facecolor(COLORS['bg'])
        
        # Plot GA (hanya sepanjang limit_ga)
        if key in ga_hist_best and len(ga_hist_best[key]) > 0:
            ax.plot(gens_ga, ga_hist_best[key][:limit_ga], color=COLORS['ga_best'], lw=2.5, label='GA - Terbaik')
        if key in ga_hist_avg and len(ga_hist_avg[key]) > 0:
            ax.plot(gens_ga, ga_hist_avg[key][:limit_ga], color=COLORS['ga_avg'], lw=1.5, ls='--', alpha=0.6, label='GA - Rata-rata')

        # Plot ResNet (hanya sepanjang limit_rn)
        if key in rn_hist_best and len(rn_hist_best[key]) > 0:
            ax.plot(gens_rn, rn_hist_best[key][:limit_rn], color=COLORS['rn_best'], lw=2.5, label='ResNet - Terbaik')
        if key in rn_hist_avg and len(rn_hist_avg[key]) > 0:
            ax.plot(gens_rn, rn_hist_avg[key][:limit_rn], color=COLORS['rn_avg'], lw=1.5, ls='--', alpha=0.6, label='ResNet - Rata-rata')

        # Garis Target
        if key == 'sac': ax.axhline(0.5, color=COLORS['target'], ls=':', lw=1.5, label='Target Ideal (0.5)')
        elif key in ['nl', 'bic']: ax.axhline(112, color='#E3B341', ls=':', lw=1.5, label='Standar AES (112)')
        elif key == 'deg': ax.axhline(7, color=COLORS['target'], ls=':', lw=1.5, label='Max Degree (7)')

        ax.set_title(title, color=COLORS['text'], fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel('Generasi / Epoch', color=COLORS['text'], fontsize=9)
        ax.tick_params(colors=COLORS['text'], labelsize=9)
        ax.grid(True, alpha=0.1, color='#8B949E')
        for spine in ax.spines.values(): spine.set_edgecolor(COLORS['border'])

        if i == 0: ax.legend(fontsize=9, facecolor=COLORS['bg'], labelcolor=COLORS['text'], loc='lower right')

    plt.tight_layout()
    st.pyplot(fig_metrics)

    st.divider()

    # 3. TAMPILAN MATRIKS S-BOX
    st.subheader("🧩 S-Box Terbaik yang Dihasilkan")
    col1, col2 = st.columns(2)
    
    cols_hex = [hex(i)[2:].upper() for i in range(16)]

    with col1:
        st.markdown("**Hasil Genetic Algorithm (GA)**")
        matrix_ga = np.array(df_ga['value']).reshape(16, 16)
        st.dataframe(pd.DataFrame(matrix_ga, columns=cols_hex, index=cols_hex), use_container_width=True)

    with col2:
        st.markdown("**Hasil ResNet**")
        matrix_rn = np.array(df_rn['value']).reshape(16, 16)
        st.dataframe(pd.DataFrame(matrix_rn, columns=cols_hex, index=cols_hex), use_container_width=True)