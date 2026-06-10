# Financial Anomaly Detection System (FADS)

Ứng dụng web tương tác được phát triển trên nền tảng **Streamlit** nhằm phát hiện các giao dịch tài chính bất thường (Anomaly Detection) bằng thuật toán học máy không giám sát **Isolation Forest**.

Hệ thống được chuyển đổi và tối ưu hóa từ quy trình phân tích trong Jupyter Notebook `Phat_hien_bat_thuong.ipynb`, sử dụng tập dữ liệu giao dịch `transactions_Q1_demo.csv`.

## 🚀 Tính năng nổi bật

1. **Dashboard Tổng quan:** Hiển thị biểu đồ thống kê giao dịch theo giờ, biểu đồ phân phối điểm rủi ro (anomaly score) và không gian đặc trưng 3D tương tác.
2. **Bộ lọc tìm kiếm nâng cao:** Lọc danh sách giao dịch bất thường theo mức độ rủi ro (Khẩn cấp vs Cảnh báo), Chi nhánh, Kênh giao dịch và Vai trò (Nhân viên ngân hàng).
3. **Giải thích chi tiết (Explainability):** Chấm điểm rủi ro cho từng giao dịch được chọn và đưa ra lý do gợi ý (ví dụ: giao dịch số tiền quá lớn, khung giờ đêm/sáng nhạy cảm).
4. **Xuất báo cáo:** Hỗ trợ tải báo cáo giao dịch bất thường ra định dạng Excel hoặc CSV.
5. **Khả năng mở rộng:** Cho phép tải lên tệp CSV giao dịch mới để mô hình phân tích trực tiếp.

## 🛠️ Hướng dẫn cài đặt và chạy cục bộ (Local)

### 1. Yêu cầu hệ thống
* Python 3.8 trở lên.

### 2. Cài đặt các thư viện cần thiết
Mở terminal tại thư mục dự án và chạy lệnh:
```bash
pip install -r requirements.txt
```

### 3. Khởi chạy ứng dụng Streamlit
Chạy lệnh sau để khởi động máy chủ thử nghiệm cục bộ:
```bash
streamlit run app.py
```
Sau khi chạy, ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ mặc định: `http://localhost:8501`.

## ☁️ Hướng dẫn deploy lên Streamlit Community Cloud

Để chạy ứng dụng công khai, bạn có thể triển khai lên dịch vụ Cloud miễn phí của Streamlit:

1. **Đưa mã nguồn lên GitHub:**
   * Tạo một repository mới trên GitHub (ví dụ: `financial-anomaly-detection`).
   * Đưa 4 tệp sau lên GitHub:
     * `app.py`
     * `requirements.txt`
     * `transactions_Q1_demo.csv` (dữ liệu mẫu mặc định)
     * `README.md`
2. **Deploy trên Streamlit Cloud:**
   * Truy cập [share.streamlit.io](https://share.streamlit.io/) và đăng nhập bằng tài khoản GitHub của bạn.
   * Nhấp vào **"New app"**.
   * Chọn Repository, Branch (thường là `main` hoặc `master`), và tệp chạy chính là `app.py`.
   * Nhấp vào **"Deploy!"**. Ứng dụng của bạn sẽ hoạt động trực tuyến sau vài phút cài đặt.
