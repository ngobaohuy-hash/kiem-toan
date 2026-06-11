import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
import io
import os

# Cấu hình trang web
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
    .kpi-value.anomaly {
        color: #EA580C;
    }
    .kpi-value.emergency {
        color: #DC2626;
        text-shadow: 0 0 10px rgba(220, 38, 38, 0.15);
    }
    .kpi-value.normal {
        color: #059669;
    }
    
    /* Giao diện tiêu đề */
    .title-container {
        background: linear-gradient(135deg, #1E1B4B 0%, #0F172A 100%);
        padding: 30px;
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.2);
        margin-bottom: 25px;
    }
    
    /* Responsive styling */
    @media (max-width: 768px) {
        .kpi-value {
            font-size: 20px;
        }
    }
</style>
""", unsafe_allow_html=True)

# Hàm tải dữ liệu mặc định hoặc từ file người dùng upload
@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Lỗi khi đọc file tải lên: {e}")
            return None
            
    # Tải file mặc định trong workspace
    default_path = "transactions_Q1_demo.csv"
    if os.path.exists(default_path):
        try:
            # Đọc dữ liệu và parse ngày tháng
            df = pd.read_csv(default_path)
            return df
        except Exception as e:
            st.error(f"Lỗi khi đọc file mặc định '{default_path}': {e}")
            return None
    else:
        st.warning(f"Không tìm thấy file dữ liệu mặc định '{default_path}'. Vui lòng tải file CSV lên ở sidebar.")
        return None

# Tiền xử lý dữ liệu và trích xuất đặc trưng
@st.cache_data
def preprocess_data(df):
    if df is None:
        return None
    
    df_clean = df.copy()
    
    # Chuyển đổi định dạng ngày tháng
    df_clean['transaction_date'] = pd.to_datetime(df_clean['transaction_date'], dayfirst=True, errors='coerce')
    
    # Tạo đặc trưng: giờ giao dịch
    df_clean['gio_giao_dich'] = df_clean['transaction_date'].dt.hour
    # Dự phòng nếu lỗi parse ngày tháng
    df_clean['gio_giao_dich'] = df_clean['gio_giao_dich'].fillna(12).astype(int)
    
    # Tạo đặc trưng: là nhân viên (dạng số)
    if 'is_employee' in df_clean.columns:
        # Xử lý cả boolean, string 'TRUE'/'FALSE' hoặc 1/0
        if df_clean['is_employee'].dtype == object:
            df_clean['co_nhan_vien'] = df_clean['is_employee'].str.upper().map({'TRUE': 1, 'FALSE': 0}).fillna(0).astype(int)
        else:
            df_clean['co_nhan_vien'] = df_clean['is_employee'].astype(int)
    else:
        df_clean['co_nhan_vien'] = 0
        
    return df_clean

# Huấn luyện mô hình Isolation Forest
@st.cache_resource
def train_model(X_scaled, contamination=0.01, n_estimators=200, random_state=42):
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1
    )
    iso.fit(X_scaled)
    return iso

# Chạy quy trình phát hiện bất thường
def detect_anomalies(df, contamination=0.01, n_estimators=200, random_state=42):
    X = df[['amount', 'gio_giao_dich', 'co_nhan_vien']]
    
    # Chuẩn hóa đặc trưng
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Huấn luyện mô hình
    model = train_model(X_scaled, contamination, n_estimators, random_state)
    
    # Dự đoán điểm bất thường & nhãn bất thường
    df_res = df.copy()
    df_res['anomaly_score'] = model.decision_function(X_scaled)
    df_res['is_anomaly'] = model.predict(X_scaled) == -1
    
    # Phân loại mức độ bất thường
    df_anomalies = df_res[df_res['is_anomaly'] == True]
    
    if len(df_anomalies) > 0:
        # Ngưỡng khẩn cấp: 20% giao dịch có điểm anomaly score thấp nhất trong tập bất thường
        emergency_threshold = df_anomalies['anomaly_score'].quantile(0.20)
        df_res['risk_level'] = df_res.apply(
            lambda r: 'Khẩn cấp' if (r['is_anomaly'] and r['anomaly_score'] <= emergency_threshold) 
                      else ('Cảnh báo' if r['is_anomaly'] else 'Bình thường'),
            axis=1
        )
    else:
        df_res['risk_level'] = 'Bình thường'
        
    return df_res

# Hàm xuất dữ liệu ra Excel bằng Openpyxl
def to_excel(df_to_export):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_to_export.to_excel(writer, index=False, sheet_name='Anomalies')
    processed_data = output.getvalue()
    return processed_data

# ================= SIDEBAR CONFIGURATION =================
st.sidebar.markdown("<h2 style='text-align: center; color: #6366F1;'>🛡️ Cấu hình FADS</h2>", unsafe_allow_html=True)
st.sidebar.write("Hệ thống Phát hiện Giao dịch Tài chính Bất thường.")

st.sidebar.markdown("---")

# Tải file CSV mới
uploaded_file = st.sidebar.file_uploader("📂 Tải lên file dữ liệu giao dịch mới (CSV):", type=["csv"])

# Thiết lập Siêu tham số cho mô hình
st.sidebar.markdown("### ⚙️ Tham số mô hình")
contamination = st.sidebar.slider(
    "Tỷ lệ bất thường dự kiến (Contamination):",
    min_value=0.001,
    max_value=0.050,
    value=0.010,
    step=0.001,
    format="%.3f"
)

n_estimators = st.sidebar.number_input(
    "Số lượng cây quyết định (n_estimators):",
    min_value=50,
    max_value=500,
    value=200,
    step=50
)

random_state = st.sidebar.number_input(
    "Mã ngẫu nhiên (random_state):",
    min_value=1,
    max_value=999,
    value=42,
    step=1
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Thuật toán Isolation Forest:**\n"
    "Phương pháp phát hiện bất thường bằng cách cách ly (isolate) các điểm dữ liệu. "
    "Các giao dịch có giá trị khác biệt lớn hoặc xảy ra vào khung giờ bất thường sẽ dễ bị cô lập hơn và có điểm anomaly score thấp."
)

# ================= MAIN PAGE CONTROLLERS =================

# Tiêu đề chính của ứng dụng
st.markdown("""
<div class="title-container">
    <h1 style="margin: 0; color: #F8FAFC; font-size: 32px;">🛡️ HỆ THỐNG PHÁT HIỆN GIAO DỊCH BẤT THƯỜNG</h1>
    <p style="margin: 10px 0 0 0; color: #94A3B8; font-size: 16px;">
        Học máy ứng dụng trong giám sát tài chính và phòng chống gian lận. Phân tích dữ liệu lịch sử và chấm điểm rủi ro.
    </p>
</div>
""", unsafe_allow_html=True)

# Tải dữ liệu ban đầu
raw_data = load_data(uploaded_file)

if raw_data is not None:
    # Tiền xử lý dữ liệu
    df_preprocessed = preprocess_data(raw_data)
    
    # Dự đoán giao dịch bất thường
    with st.spinner("Đang chạy mô hình học máy Isolation Forest..."):
        df_result = detect_anomalies(
            df_preprocessed, 
            contamination=contamination, 
            n_estimators=n_estimators, 
            random_state=random_state
        )
    
    # Phân loại dữ liệu
    df_normal = df_result[df_result['is_anomaly'] == False]
    df_anomaly = df_result[df_result['is_anomaly'] == True]
    df_emergency = df_result[df_result['risk_level'] == 'Khẩn cấp']
    df_warning = df_result[df_result['risk_level'] == 'Cảnh báo']
    
    # Chia tab hiển thị
    tab_overview, tab_list, tab_explain = st.tabs([
        "📊 Tổng Quan Dashboard", 
        "🔍 Danh Sách Bất Thường", 
        "💡 Giải Thích & Chi Tiết"
    ])
    
    # ================= TAB 1: OVERVIEW DASHBOARD =================
    with tab_overview:
        # Hàng 1: Thẻ KPI
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f"""
            <div class="kpi-card blue">
                <div class="kpi-title">Tổng số giao dịch</div>
                <div class="kpi-value">{len(df_result):,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col2:
            st.markdown(f"""
            <div class="kpi-card green">
                <div class="kpi-title">Giao dịch Bình thường</div>
                <div class="kpi-value normal">{len(df_normal):,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col3:
            st.markdown(f"""
            <div class="kpi-card warning">
                <div class="kpi-title">Tổng số Bất thường</div>
                <div class="kpi-value anomaly">{len(df_anomaly):,} ({len(df_anomaly)/len(df_result)*100:.2f}%)</div>
            </div>
            """, unsafe_allow_html=True)
            
        with col4:
            st.markdown(f"""
            <div class="kpi-card danger">
                <div class="kpi-title">Mức độ Khẩn cấp (20%)</div>
                <div class="kpi-value emergency">{len(df_emergency):,}</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Hàng 2: Biểu đồ thống kê
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("### 🕒 Số lượng giao dịch theo giờ trong ngày")
            hour_counts = df_result['gio_giao_dich'].value_counts().sort_index().reset_index()
            hour_counts.columns = ['Giờ', 'Số lượng giao dịch']
            
            fig_hour = px.bar(
                hour_counts, 
                x='Giờ', 
                y='Số lượng giao dịch',
                labels={'Giờ': 'Giờ giao dịch (0h - 23h)', 'Số lượng giao dịch': 'Số lượng giao dịch'},
                color='Số lượng giao dịch',
                color_continuous_scale=px.colors.sequential.Viridis,
                template="plotly_dark"
            )
            fig_hour.update_layout(
                margin=dict(l=20, r=20, t=10, b=20),
                height=350,
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_hour, use_container_width=True)
            
        with col_chart2:
            st.markdown("### 🍰 Tỷ lệ giao dịch bất thường (Anomaly Proportion)")
            
            # Đếm số lượng giao dịch theo trạng thái
            anomaly_dist = df_result['is_anomaly'].value_counts().reset_index()
            anomaly_dist.columns = ['Trạng thái', 'Số lượng']
            anomaly_dist['Trạng thái'] = anomaly_dist['Trạng thái'].map({False: 'Bình thường', True: 'Bất thường'})
            
            fig_dist = px.pie(
                anomaly_dist,
                names='Trạng thái',
                values='Số lượng',
                color='Trạng thái',
                color_discrete_map={'Bình thường': '#059669', 'Bất thường': '#EA580C'},
                hole=0.4,  # Biến thành donut chart trông hiện đại hơn
                template="plotly_dark"
            )
            fig_dist.update_layout(
                margin=dict(l=20, r=20, t=10, b=20),
                height=350,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_dist, use_container_width=True)
            
        # Hàng 3: Biểu đồ Scatter 3D phân tích các chiều đặc trưng
        st.markdown("### 🌌 Không gian đặc trưng phân loại bất thường (3D Space Analysis)")
        st.write(
            "Biểu đồ trực quan hóa 3 chiều đặc trưng mà mô hình Isolation Forest sử dụng để học: "
            "**Số tiền (Amount)**, **Giờ giao dịch (Hour)** và **Nhân viên (Employee status)**."
        )
        
        # Để vẽ 3D nhẹ hơn và dễ nhìn, lấy mẫu 5000 mẫu ngẫu nhiên bình thường + tất cả bất thường
        sample_size = min(5000, len(df_normal))
        df_normal_sample = df_normal.sample(n=sample_size, random_state=42)
        df_plot_3d = pd.concat([df_normal_sample, df_anomaly])
        
        fig_3d = px.scatter_3d(
            df_plot_3d, 
            x='gio_giao_dich', 
            y='amount', 
            z='co_nhan_vien',
            color='risk_level',
            color_discrete_map={'Bình thường': '#34D399', 'Cảnh báo': '#FBBF24', 'Khẩn cấp': '#EF4444'},
            symbol='risk_level',
            opacity=0.7,
            labels={
                'gio_giao_dich': 'Giờ giao dịch',
                'amount': 'Số tiền (VND)',
                'co_nhan_vien': 'Là nhân viên (1: Có, 0: Không)',
                'risk_level': 'Mức độ rủi ro'
            },
            template="plotly_dark"
        )
        fig_3d.update_layout(
            margin=dict(l=0, r=0, t=10, b=0),
            height=600,
            legend=dict(orientation="h", yanchor="bottom", y=0.9, xanchor="center", x=0.5)
        )
        # Giới hạn scale tiền để biểu đồ dễ nhìn hơn trong 3D
        fig_3d.update_scenes(yaxis_type="log")
        st.plotly_chart(fig_3d, use_container_width=True)

    # ================= TAB 2: ANOMALY LIST =================
    with tab_list:
        st.markdown("### 🔍 Bộ lọc tìm kiếm giao dịch bất thường")
        
        # Hàng lọc
        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        
        with col_f1:
            risk_filter = st.multiselect(
                "Mức độ rủi ro:",
                options=['Khẩn cấp', 'Cảnh báo'],
                default=['Khẩn cấp', 'Cảnh báo']
            )
            
        with col_f2:
            location_options = sorted(df_anomaly['location'].dropna().unique())
            location_filter = st.multiselect(
                "Chi nhánh / Địa điểm:",
                options=location_options,
                default=location_options[:3] if len(location_options) > 3 else location_options
            )
            
        with col_f3:
            channel_options = sorted(df_anomaly['channel'].dropna().unique())
            channel_filter = st.multiselect(
                "Kênh giao dịch:",
                options=channel_options,
                default=channel_options
            )
            
        with col_f4:
            emp_filter = st.radio(
                "Là nhân viên ngân hàng?",
                options=['Tất cả', 'Có', 'Không'],
                index=0,
                horizontal=True
            )
            
        # Áp dụng bộ lọc
        filtered_df = df_anomaly[df_anomaly['risk_level'].isin(risk_filter)]
        
        if location_filter:
            filtered_df = filtered_df[filtered_df['location'].isin(location_filter)]
        if channel_filter:
            filtered_df = filtered_df[filtered_df['channel'].isin(channel_filter)]
            
        if emp_filter == 'Có':
            filtered_df = filtered_df[filtered_df['is_employee'] == True]
        elif emp_filter == 'Không':
            filtered_df = filtered_df[filtered_df['is_employee'] == False]
            
        # Hiển thị số lượng bản ghi sau khi lọc
        st.markdown(f"Đang hiển thị **{len(filtered_df):,}** giao dịch bất thường phù hợp bộ lọc.")
        
        # Format cột tiền tệ và ngày tháng trước khi hiển thị
        display_df = filtered_df.copy()
        display_df['amount_formatted'] = display_df['amount'].apply(lambda x: f"{x:,.0f} VND")
        display_df['transaction_date_str'] = display_df['transaction_date'].dt.strftime('%d/%m/%Y %H:%M')
        
        # Chọn các cột hiển thị đẹp mắt
        cols_to_show = [
            'transaction_id', 'transaction_date_str', 'customer_id_hash', 
            'amount_formatted', 'transaction_type', 'channel', 
            'counterparty_bank', 'location', 'is_employee', 'risk_level', 'anomaly_score'
        ]
        
        df_table = display_df[cols_to_show].rename(columns={
            'transaction_id': 'Mã GD',
            'transaction_date_str': 'Thời gian',
            'customer_id_hash': 'Mã KH (Hash)',
            'amount_formatted': 'Số tiền',
            'transaction_type': 'Loại giao dịch',
            'channel': 'Kênh',
            'counterparty_bank': 'Ngân hàng đối tác',
            'location': 'Chi nhánh',
            'is_employee': 'Nhân viên?',
            'risk_level': 'Mức độ rủi ro',
            'anomaly_score': 'Điểm rủi ro'
        })
        
        # Hiển thị bảng
        st.dataframe(
            df_table, 
            use_container_width=True,
            column_config={
                "Mức độ rủi ro": st.column_config.SelectboxColumn(
                    "Mức độ rủi ro",
                    help="Phân cấp rủi ro của giao dịch",
                    width="medium",
                    options=["Khẩn cấp", "Cảnh báo"]
                )
            }
        )
        
        # Download reports
        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            csv = filtered_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Tải xuống danh sách đã lọc (CSV)",
                data=csv,
                file_name="anomaly_transactions_filtered.csv",
                mime="text/csv",
                use_container_width=True
            )
            
        with col_dl2:
            excel_data = to_excel(filtered_df)
            st.download_button(
                label="📥 Tải xuống danh sách đã lọc (Excel)",
                data=excel_data,
                file_name="anomaly_transactions_filtered.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

    # ================= TAB 3: ANALYSIS & EXPLAINABILITY =================
    with tab_explain:
        st.markdown("### 💡 Giải thích & Truy vết chi tiết Giao dịch")
        st.write("Chọn một giao dịch bị đánh dấu bất thường từ hộp chọn dưới đây để xem phân tích chi tiết nguyên nhân từ mô hình học máy:")
        
        # Tạo danh sách lựa chọn các giao dịch bất thường
        anomaly_list = df_anomaly.copy()
        anomaly_list['selection_label'] = anomaly_list.apply(
            lambda r: f"{r['transaction_id']} | {r['amount']:,.0f} VND | {r['risk_level']}", axis=1
        )
        
        selected_option = st.selectbox(
            "Chọn mã giao dịch để phân tích:",
            options=anomaly_list['selection_label'].values if len(anomaly_list) > 0 else ["Không có giao dịch bất thường"]
        )
        
        if len(anomaly_list) > 0 and selected_option != "Không có giao dịch bất thường":
            selected_id = selected_option.split(" | ")[0]
            txn_detail = df_anomaly[df_anomaly['transaction_id'] == selected_id].iloc[0]
            
            # Tính toán so sánh với trung bình giao dịch bình thường
            mean_normal_amount = df_normal['amount'].mean()
            ratio_amount = txn_detail['amount'] / mean_normal_amount
            
            col_det1, col_det2 = st.columns([1, 1])
            
            with col_det1:
                st.markdown("#### 📝 Chi tiết giao dịch")
                
                # Card thông tin chi tiết dạng HTML
                st.markdown(f"""
                <div style="background: rgba(255,255,255,0.03); padding: 20px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05);">
                    <p><b>Mã giao dịch:</b> <span style="color: #6366F1;">{txn_detail['transaction_id']}</span></p>
                    <p><b>Mã khách hàng (Hash):</b> {txn_detail['customer_id_hash']}</p>
                    <p><b>Tài khoản đối tác:</b> {txn_detail['account_no_hash']}</p>
                    <p><b>Thời gian:</b> {txn_detail['transaction_date'].strftime('%d/%m/%Y %H:%M')}</p>
                    <p><b>Số tiền giao dịch:</b> <span style="font-size: 18px; font-weight: bold; color: #F87171;">{txn_detail['amount']:,.0f} VND</span></p>
                    <p><b>Loại giao dịch:</b> {txn_detail['transaction_type']}</p>
                    <p><b>Kênh giao dịch:</b> {txn_detail['channel']}</p>
                    <p><b>Ngân hàng đối tác:</b> {txn_detail['counterparty_bank']}</p>
                    <p><b>Chi nhánh thực hiện:</b> {txn_detail['location']}</p>
                    <p><b>Là nhân viên ngân hàng:</b> {'Có' if txn_detail['is_employee'] else 'Không'}</p>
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
                    <p style="font-weight: 500;"><b>Các yếu tố gây nghi vấn:</b></p>
                    <ul>
                        <li>Số tiền giao dịch lớn gấp <b>{ratio_amount:.1f} lần</b> trung bình giao dịch thông thường ({mean_normal_amount:,.0f} VND).</li>
                        <li>Giao dịch diễn ra vào lúc <b>{txn_detail['gio_giao_dich']} giờ sáng/đêm</b> (khung giờ có lưu lượng giao dịch thấp và có độ rủi ro cao).</li>
                        <li>Đối tượng thực hiện là <b>{'Nhân viên Ngân hàng' if txn_detail['is_employee'] else 'Khách hàng thông thường'}</b>.</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
                
            # So sánh thuộc tính bằng biểu đồ cột
            st.markdown("<br>#### 📊 So sánh giao dịch này với mức trung bình hệ thống", unsafe_allow_html=True)
            
            compare_data = pd.DataFrame({
                'Chỉ số': ['Số tiền (VND)', 'Giờ giao dịch', 'Là nhân viên'],
                'Giao dịch được chọn': [txn_detail['amount'], txn_detail['gio_giao_dich'], txn_detail['co_nhan_vien']],
                'Trung bình bình thường': [mean_normal_amount, df_normal['gio_giao_dich'].mean(), df_normal['co_nhan_vien'].mean()]
            })
            
            # Vẽ biểu đồ so sánh tiền (Log scale vì lượng tiền thường chênh lệch rất lớn)
            fig_comp_amount = go.Figure()
            fig_comp_amount.add_trace(go.Bar(
                name='Giao dịch này',
                x=['Số tiền'],
                y=[txn_detail['amount']],
                marker_color='#F87171'
            ))
            fig_comp_amount.add_trace(go.Bar(
                name='Trung bình bình thường',
                x=['Số tiền'],
                y=[mean_normal_amount],
                marker_color='#34D399'
            ))
            fig_comp_amount.update_layout(
                title="So sánh số tiền giao dịch (VND)",
                template="plotly_dark",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20)
            )
            
            # Vẽ biểu đồ so sánh giờ
            fig_comp_hour = go.Figure()
            fig_comp_hour.add_trace(go.Bar(
                name='Giao dịch này',
                x=['Giờ giao dịch'],
                y=[txn_detail['gio_giao_dich']],
                marker_color='#FBBF24'
            ))
            fig_comp_hour.add_trace(go.Bar(
                name='Trung bình bình thường',
                x=['Giờ giao dịch'],
                y=[df_normal['gio_giao_dich'].mean()],
                marker_color='#34D399'
            ))
            fig_comp_hour.update_layout(
                title="So sánh thời điểm giao dịch (Giờ trong ngày)",
                template="plotly_dark",
                height=300,
                margin=dict(l=20, r=20, t=40, b=20),
                yaxis=dict(range=[0, 24])
            )
            
            col_chart_comp1, col_chart_comp2 = st.columns(2)
            with col_chart_comp1:
                st.plotly_chart(fig_comp_amount, use_container_width=True)
            with col_chart_comp2:
                st.plotly_chart(fig_comp_hour, use_container_width=True)
else:
    st.info("Vui lòng đảm bảo file CSV dữ liệu đã được tải lên ở sidebar để hiển thị phân tích.")
