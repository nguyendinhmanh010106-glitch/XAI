
- **Bộ dữ liệu:** UNSW-NB15
- **Mô hình AI:** Random Forest (Chính), XGBoost (So sánh)
- **Phương pháp XAI:** SHAP (Toàn cục & Cục bộ), LIME (Cục bộ)

---

## Cấu trúc thư mục

XAI/
│
├── outputs/                       # Thư mục chứa kết quả (Tự động sinh ra khi chạy code)
│   ├── model_comparison.csv       # Bảng so sánh điểm số 2 mô hình
│   ├── shap_summary.png           # Biểu đồ SHAP tổng quan
│   ├── shap_waterfall.png         # Biểu đồ SHAP mổ xẻ 1 mẫu tấn công
│   └── lime_explanation.png       # Biểu đồ LIME
│
├── UNSW_NB15_training-set.csv     # File dữ liệu huấn luyện (Nằm ngoài)
├── UNSW_NB15_testing-set.csv      # File dữ liệu kiểm thử (Nằm ngoài)
├── main.py                        # File code chính chạy toàn bộ pipeline
├── requirements.txt               # Danh sách thư viện cần cài
├── .gitignore                     # Cấu hình bỏ qua file rác khi đẩy lên Git
└── README.md                      # File hướng dẫn này