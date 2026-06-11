import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
import io
import os

# ================= CONFIGURATION & CSS =================
st.set_page_config(
    page_title="Hệ thống Phát hiện Giao dịch Bất thường (FADS)",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS cho giao diện cao cấp (Glassmorphism & Sleek Dark theme)
st.markdown("""
<style>
    /* Styling cho thẻ tổng quan (KPI) */
    .kpi-card {
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.08);
        text-align: center;
        transition: transform 0.3s ease;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
    }
    .kpi-card.blue {
        background: rgba(99, 102, 241, 0.08);
        border: 1px solid rgba(99, 102, 241, 0.25);
    }
    .kpi-card.green {
        background: rgba(16, 185, 129, 0.08);
        border: 1px solid rgba(16, 185, 129, 0.25);
    }
    .kpi-card.warning {
        background: rgba(245, 158, 11, 0.08);
        border: 1px solid rgba(245, 158, 11, 0.25);
    }
    .kpi-card.danger {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgba(239, 68, 68, 0.3);
    }
    .kpi-title {
        font-size: 14px;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .kpi-value {
        font-size: 28px;
        font-weight: 700;
        color: var(--text-color);
    }
    .kpi-value.anomaly { color: #EA580C; }
    .kpi-value.emergency {
        color: #DC2626;
        text-shadow: 0 0 10px rgba(220, 38, 38, 0.15);
    }
    .kpi-value.normal { color: #059669; }
    
    /* Giao diện tiêu đề */
    .title-container {
        background: linear-gradient(135deg, #1E1B4B 0%, #0F172A 100%);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.2);
        margin-bottom: 25px;
    }
    
    @media (max-width: 768px) {
        .kpi-value { font-size: 20px; }
    }
</style>
""", unsafe_allow_html=True)

# ================= CORE FUNCTIONS =================

@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Lỗi khi đọc file tải lên: {e}")
            return None
            
    default_path = "transactions_Q1_demo.csv"
    if os.path.exists(default_path):
        try:
            df = pd.read_csv(default_path)
            return df
        except Exception as e:
            st.error(f"Lỗi khi đọc file mặc định '{default_path}': {e}")
            return None
    else:
        st.warning(f"Không tìm thấy file dữ liệu mặc định '{default_path}'. Vui lòng tải file CSV lên ở sidebar.")
        return None

@st.cache_data
def preprocess_data(df):
    if df is None:
        return None
    
    df_clean = df.copy()
    
    # Chuẩn hóa định dạng ngày tháng an toàn
    df_clean['transaction_date'] = pd.to_datetime(df_clean['transaction_date'], dayfirst=True, errors='coerce')
    df_clean['gio_giao_dich'] = df_clean['transaction_date'].dt.hour
    df_clean['gio_giao_dich'] = df_clean['gio_giao_dich'].fillna(12).astype(int)
    
    # Tạo đặc trưng số cho trạng thái nhân viên
    if 'is_employee' in df_clean.columns:
        if df_clean['is_employee'].dtype == object:
            df_clean['co_nhan_vien'] = df_clean['is_employee'].astype(str).str.upper().map({'TRUE': 1, 'FALSE': 0}).fillna(0).astype(int)
        else:
            df_clean['co_nhan_vien'] = df_clean['is_employee'].astype(int)
    else:
        df_clean['co_nhan_vien'] = 0
        
    return df_clean

# Cơ chế tối ưu cache xử lý dữ liệu và huấn luyện
@st.cache_data
def process_anomaly_detection(df_preprocessed, contamination, n_estimators, random_state):
    df_res = df_preprocessed.copy()
    X = df_res[['amount', 'gio_giao_dich', 'co_nhan_vien']]
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_scaled)
    
    df_res['anomaly_score'] = model.decision_function(X_scaled)
    df_res['is_anomaly'] = model.predict(X_scaled) == -1
    
    df_anomalies = df_res[df_res['is_anomaly'] == True]
    if len(df_anomalies) > 0:
        emergency_threshold = df_anomalies['anomaly_score'].quantile(0.20)
        df_res['risk_level'] = np.where(
            ~df_res['is_anomaly'], 'Bình thường',
            np.where(df_res['anomaly_score'] <= emergency_threshold, 'Khẩn cấp', 'Cảnh báo')
        )
    else:
        df_res['risk_level'] = 'Bình thường'
        
    return df_res

def to_excel(df_to_export):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_to_export.to_excel(writer, index=False, sheet_name='Anomalies')
    return output.getvalue()

# ================= SIDEBAR CONFIGURATION =================
st.sidebar.markdown("<h2 style='text-align: center; color: #6366F1;'>🛡️ Cấu hình FADS</h2>", unsafe_allow_html=True)
st.sidebar.write("Hệ thống Phát hiện Giao dịch Tài chính Bất thường.")
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader("📂 Tải lên file dữ liệu giao dịch mới (CSV):", type=["csv"])

st.sidebar.markdown("### ⚙️ Tham số mô hình")
contamination = st.sidebar.slider(
    "Tỷ lệ bất thường dự kiến (Contamination):",
    min_value=0.001, max_value=0.050, value=0.010, step=0.001, format="%.3f"
)
n_estimators = st.sidebar.number_input(
    "Số lượng cây quyết định (n_estimators):",
    min_value=50, max_value=500, value=200, step=50
)
random_state = st.sidebar.number_input(
    "Mã ngẫu nhiên (random_state):",
    min_value=1, max_value=999, value=42, step=1
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Thuật toán Isolation Forest:**\n"
    "Cách ly (isolate) các điểm dữ liệu dị biệt. Các giao dịch có giá trị đột biến "
    "hoặc thực hiện vào khung giờ bất thường sẽ dễ bị cô lập, dẫn tới điểm số rủi ro thấp."
)

# ================= MAIN PAGE LAYOUT =================
st.markdown("""
<div class="title-container">
    <h1 style="margin: 0; color: #F8FAFC; font-size: 32px;">🛡️ HỆ THỐNG PHÁT HIỆN GIAO DỊCH BẤT THƯỜNG</h1>
    <p style="margin: 10px 0 0 0; color: #94A3B8; font-size: 16px;">
        Học máy ứng dụng trong giám sát tài chính và phòng chống gian lận.
    </p>
</div>
""", unsafe_allow_html=True)

raw_data = load_data(uploaded_file)

if raw_data is not None:
    df_preprocessed = preprocess_data(raw_data)
    
    with st.spinner("Đang tối ưu và thực thi thuật toán học máy..."):
        df_result = process_anomaly_detection(
            df_preprocessed, 
            contamination=contamination, 
            n_estimators=n_estimators, 
            random_state=random_state
        )
    
    df_normal = df_result[df_result['is_anomaly'] == False]
    df_anomaly = df_result[df_result['is_anomaly'] == True]
    df_emergency = df_result[df_result['risk_level'] == 'Khẩn cấp']
    
    tab_overview, tab_list, tab_explain = st.tabs([
        "📊 Tổng Quan Dashboard", 
        "🔍 Danh Sách Bất Thường", 
        "💡 Giải Thích & Chi Tiết"
    ])
    
    # ================= TAB 1: OVERVIEW DASHBOARD =================
    with tab_overview:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="kpi-card blue"><div class="kpi-title">Tổng số giao dịch</div><div class="kpi-value">{len(df_result):,}</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="kpi-card green"><div class="kpi-title">Giao dịch Bình thường</div><div class="kpi-value normal">{len(df_normal):,}</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="kpi-card warning"><div class="kpi-title">Tổng số Bất thường</div><div class="kpi-value anomaly">{len(df_anomaly):,} ({len(df_anomaly)/len(df_result)*100:.2f}%)</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="kpi-card danger"><div class="kpi-title">Mức độ Khẩn cấp</div><div class="kpi-value emergency">{len(df_emergency):,}</div></div>', unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        col_chart1, col_chart2 = st.columns(2)
        with col_chart1:
            st.markdown("### 🕒 Số lượng giao dịch theo giờ trong ngày")
            hour_counts = df_result['gio_giao_dich'].value_counts().sort_index().reset_index()
            hour_counts.columns = ['Giờ', 'Số lượng giao dịch']
            fig_hour = px.bar(hour_counts, x='Giờ', y='Số lượng giao dịch', color='Số lượng giao dịch',
                              color_continuous_scale=px.colors.sequential.Viridis, template="plotly_dark")
            fig_hour.update_layout(margin=dict(l=20, r=20, t=10, b=20), height=350, coloraxis_showscale=False)
            st.plotly_chart(fig_hour, use_container_width=True)
            
        with col_chart2:
            st.markdown("### 🧭 Chỉ số Tỷ lệ Bất thường (Anomaly Rate)")
            
            # Tính toán tỷ lệ phần trăm giao dịch bất thường thực tế
            total_txns = len(df_result)
            count_anomaly = len(df_anomaly)
            anomaly_percentage = (count_anomaly / total_txns) * 100 if total_txns > 0 else 0
            
            # Khởi tạo biểu đồ quạt (Gauge Chart) phân vùng rủi ro
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = anomaly_percentage,
                number = {'suffix': "%", 'font': {'size': 45, 'color': "#EA580C"}, 'valueformat': ".2f"},
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Mức độ rủi ro hệ thống", 'font': {'size': 18, 'color': "#94A3B8"}},
                gauge = {
                    'axis': {'range': [0, 5], 'tickwidth': 1, 'tickcolor': "#94A3B8"}, 
                    'bar': {'color': "#EA580C", 'thickness': 0.5}, 
                    'bgcolor': "rgba(255,255,255,0.05)",
                    'borderwidth': 1,
                    'bordercolor': "#475569",
                    'steps': [
                        {'range': [0, 1], 'color': "rgba(5, 150, 105, 0.4)"},   # Xanh lục - An toàn
                        {'range': [1, 2.5], 'color': "rgba(245, 158, 11, 0.4)"}, # Vàng - Cảnh báo
                        {'range': [2.5, 5], 'color': "rgba(220, 38, 38, 0.4)"}  # Đỏ - Nguy hiểm
                    ],
                    'threshold': {
                        'line': {'color': "white", 'width': 3},
                        'thickness': 0.75,
                        'value': contamination * 100  # Vị trí ngưỡng thiết lập từ Slider sidebar
                    }
                }
            ))

            fig_gauge.update_layout(
                paper_bgcolor = 'rgba(0,0,0,0)',
                plot_bgcolor = 'rgba(0,0,0,0)',
                font = {'color': "white", 'family': "Arial"},
                margin = dict(l=30, r=30, t=40, b=0),
                height = 350
            )
            st.plotly_chart(fig_gauge, use_container_width=True)
            
        st.markdown("### 🌌 Không gian đặc trưng phân loại bất thường (3D Space Analysis)")
        sample_size = min(5000, len(df_normal))
        df_normal_sample = df_normal.sample(n=sample_size, random_state=42) if len(df_normal) > 0 else df_normal
        df_plot_3d = pd.concat([df_normal_sample, df_anomaly])
        
        fig_3d = px.scatter_3d(
            df_plot_3d, x='gio_giao_dich', y='amount', z='co_nhan_vien', color='risk_level',
            color_discrete_map={'Bình thường': '#34D399', 'Cảnh báo': '#FBBF24', 'Khẩn cấp': '#EF4444'},
            symbol='risk_level', opacity=0.7, template="plotly_dark",
            labels={'gio_giao_dich': 'Giờ', 'amount': 'Số tiền (VND)', 'co_nhan_vien': 'Nhân viên (1=Có)', 'risk_level': 'Rủi ro'}
        )
        fig_3d.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=600, legend=dict(orientation="h", yanchor="bottom", y=0.9, xanchor="center", x=0.5))
        fig_3d.update_scenes(yaxis_type="log")
        st.plotly_chart(fig_3d, use_container_width=True)

    # ================= TAB 2: ANOMALY LIST =================
    with tab_list:
        st.markdown("### 🔍 Bộ lọc tìm kiếm giao dịch bất thường")
        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        
        with col_f1:
            risk_filter = st.multiselect("Mức độ rủi ro:", options=['Khẩn cấp', 'Cảnh báo'], default=['Khẩn cấp', 'Cảnh báo'])
        with col_f2:
            location_options = sorted(df_anomaly['location'].dropna().unique()) if 'location' in df_anomaly.columns else []
            location_filter = st.multiselect("Chi nhánh / Địa điểm:", options=location_options, default=location_options[:3] if len(location_options) > 3 else location_options)
        with col_f3:
            channel_options = sorted(df_anomaly['channel'].dropna().unique()) if 'channel' in df_anomaly.columns else []
            channel_filter = st.multiselect("Kênh giao dịch:", options=channel_options, default=channel_options)
        with col_f4:
            emp_filter = st.radio("Là nhân viên ngân hàng?", options=['Tất cả', 'Có', 'Không'], index=0, horizontal=True)
            
        filtered_df = df_anomaly[df_anomaly['risk_level'].isin(risk_filter)]
        if location_filter and 'location' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['location'].isin(location_filter)]
        if channel_filter and 'channel' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['channel'].isin(channel_filter)]
        if emp_filter == 'Có' and 'is_employee' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['is_employee'] == True]
        elif emp_filter == 'Không' and 'is_employee' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['is_employee'] == False]
            
        st.markdown(f"Đang hiển thị **{len(filtered_df):,}** giao dịch bất thường phù hợp bộ lọc.")
        
        if len(filtered_df) > 0:
            display_df = filtered_df.copy()
            display_df['amount_formatted'] = display_df['amount'].apply(lambda x: f"{x:,.0f} VND")
            display_df['transaction_date_str'] = display_df['transaction_date'].dt.strftime('%d/%m/%Y %H:%M')
            
            cols_to_show = [c for c in ['transaction_id', 'transaction_date_str', 'customer_id_hash', 'amount_formatted', 'transaction_type', 'channel', 'counterparty_bank', 'location', 'is_employee', 'risk_level', 'anomaly_score'] if c in display_df.columns]
            
            df_table = display_df[cols_to_show].rename(columns={
                'transaction_id': 'Mã GD', 'transaction_date_str': 'Thời gian', 'customer_id_hash': 'Mã KH (Hash)',
                'amount_formatted': 'Số tiền', 'transaction_type': 'Loại giao dịch', 'channel': 'Kênh',
                'counterparty_bank': 'Ngân hàng đối tác', 'location': 'Chi nhánh', 'is_employee': 'Nhân viên?',
                'risk_level': 'Mức độ rủi ro', 'anomaly_score': 'Điểm rủi ro'
            })
            
            st.dataframe(df_table, use_container_width=True)
            
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(label="📥 Tải xuống danh sách đã lọc (CSV)", data=filtered_df.to_csv(index=False).encode('utf-8'), file_name="anomaly_transactions_filtered.csv", mime="text/csv", use_container_width=True)
            with col_dl2:
                st.download_button(label="📥 Tải xuống danh sách đã lọc (Excel)", data=to_excel(filtered_df), file_name="anomaly_transactions_filtered.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)
        else:
            st.info("Không có giao dịch nào khớp với bộ lọc hiện tại.")

    # ================= TAB 3: ANALYSIS & EXPLAINABILITY =================
    with tab_explain:
        st.markdown("### 💡 Giải thích & Truy vết chi tiết Giao dịch")
        
        if len(df_anomaly) > 0:
            anomaly_list = df_anomaly.copy()
            anomaly_list['selection_label'] = anomaly_list.apply(lambda r: f"{r['transaction_id']} | {r['amount']:,.0f} VND | {r['risk_level']}", axis=1)
            
            selected_option = st.selectbox("Chọn mã giao dịch để phân tích:", options=anomaly_list['selection_label'].values)
            
            if selected_option:
                selected_id = selected_option.split(" | ")[0]
                txn_detail = df_anomaly[df_anomaly['transaction_id'] == selected_id].iloc[0]
                
                mean_normal_amount = df_normal['amount'].mean() if len(df_normal) > 0 else 1
                ratio_amount = txn_detail['amount'] / mean_normal_amount
                
                col_det1, col_det2 = st.columns(2)
                with col_det1:
                    st.markdown("#### 📝 Chi tiết giao dịch")
                    st.markdown(f"""
                    <div style="background: rgba(255,255,255,0.03); padding: 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05);">
                        <p><b>Mã giao dịch:</b> <span style="color: #6366F1;">{txn_detail.get('transaction_id','N/A')}</span></p>
                        <p><b>Mã khách hàng (Hash):</b> {txn_detail.get('customer_id_hash','N/A')}</p>
                        <p><b>Thời gian:</b> {txn_detail['transaction_date'].strftime('%d/%m/%Y %H:%M')}</p>
                        <p><b>Số tiền giao dịch:</b> <span style="font-size: 18px; font-weight: bold; color: #F87171;">{txn_detail['amount']:,.0f} VND</span></p>
                        <p><b>Loại giao dịch:</b> {txn_detail.get('transaction_type','N/A')}</p>
                        <p><b>Chi nhánh:</b> {txn_detail.get('location','N/A')}</p>
                        <p><b>Nhân viên hệ thống:</b> {'Có' if txn_detail.get('is_employee', False) else 'Không'}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                with col_det2:
                    st.markdown("#### 🚨 Đánh giá rủi ro từ Hệ thống")
                    color_risk = "#EF4444" if txn_detail['risk_level'] == "Khẩn cấp" else "#FBBF24"
                    st.markdown(f"""
                    <div style="background: rgba(255,255,255,0.03); padding: 20px; border-radius: 12px; border: 1px solid {color_risk}33;">
                        <p><b>Mức độ rủi ro:</b> <span style="color: {color_risk}; font-weight: bold; font-size: 20px; text-transform: uppercase;">{txn_detail['risk_level']}</span></p>
                        <p><b>Điểm Anomaly Score:</b> <code>{txn_detail['anomaly_score']:.6f}</code></p>
                        <hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 15px 0;">
                        <p style="font-weight: 500;"><b>Các yếu tố định lượng gây nghi vấn:</b></p>
                        <ul>
                            <li>Số tiền lớn gấp <b>{ratio_amount:.1f} lần</b> mức trung bình thông thường ({mean_normal_amount:,.0f} VND).</li>
                            <li>Thực hiện vào khung giờ thấp điểm: <b>{txn_detail['gio_giao_dich']} Giờ</b>.</li>
                            <li>Đối tượng thực hiện: <b>{'Nhân viên Ngân hàng' if txn_detail.get('is_employee', False) else 'Khách hàng ngoài'}</b>.</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("<br>#### 📊 Trực quan hóa độ lệch thông số đặc trưng", unsafe_allow_html=True)
                col_chart_comp1, col_chart_comp2 = st.columns(2)
                
                with col_chart_comp1:
                    fig_comp_amount = go.Figure()
                    fig_comp_amount.add_trace(go.Bar(name='Giao dịch này', x=['Số tiền'], y=[txn_detail['amount']], marker_color='#F87171'))
                    fig_comp_amount.add_trace(go.Bar(name='Mức bình thường', x=['Số tiền'], y=[mean_normal_amount], marker_color='#34D399'))
                    fig_comp_amount.update_layout(title="So sánh quy mô dòng tiền (VND)", template="plotly_dark", height=280, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_comp_amount, use_container_width=True)
                    
                with col_chart_comp2:
                    fig_comp_hour = go.Figure()
                    fig_comp_hour.add_trace(go.Bar(name='Giờ', x=['Giờ'], y=[txn_detail['gio_giao_dich']], marker_color='#FBBF24'))
                    fig_comp_hour.add_trace(go.Bar(name='Mức bình thường', x=['Giờ'], y=[df_normal['gio_giao_dich'].mean() if len(df_normal)>0 else 12], marker_color='#34D399'))
                    fig_comp_hour.update_layout(title="So sánh thời điểm phát sinh (Giờ trong ngày)", template="plotly_dark", height=280, margin=dict(l=20, r=20, t=40, b=20), yaxis=dict(range=[0, 24]))
                    st.plotly_chart(fig_comp_hour, use_container_width=True)
        else:
            st.info("Không có giao dịch bất thường nào để phân tích.")
else:
    st.info("Hệ thống đang chờ kiểm thử dữ liệu. Vui lòng cung cấp file dữ liệu hợp lệ tại thanh Sidebar.")
