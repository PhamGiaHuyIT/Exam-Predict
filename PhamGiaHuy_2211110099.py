import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

expected_columns = ['toan', 'ngu_van', 'ngoai_ngu', 'vat_li', 'hoa_hoc', 'sinh_hoc', 'lich_su', 'dia_li', 'gdcd']
block_columns = {
    'A00': ['toan', 'vat_li', 'hoa_hoc'],
    'A01': ['toan', 'vat_li', 'ngoai_ngu'],
    'A02': ['toan', 'vat_li', 'sinh_hoc'],
    'A03': ['toan', 'vat_li', 'lich_su'],
    'A04': ['toan', 'vat_li', 'dia_li'],
    'A05': ['toan', 'hoa_hoc', 'lich_su'],
    'B00': ['toan', 'hoa_hoc', 'sinh_hoc'],
    'C00': ['ngu_van', 'lich_su', 'dia_li'],
    'D01': ['ngu_van', 'toan', 'ngoai_ngu']
}

def analyze_and_label_data(uploaded_file):
    try:
        df = pd.read_csv(uploaded_file)
        available_columns = [col for col in expected_columns if col in df.columns]

        if not available_columns:
            return None, None, "File không chứa cột điểm nào!"

        df_scores = df[available_columns].copy()
        for block, subjects in block_columns.items():
            selected_columns = [col for col in subjects if col in available_columns]
            if len(selected_columns) > 2:
                has_missing = df_scores[selected_columns].isna().any(axis=1)
                df_scores[f'avg_{block}'] = np.where(
                    has_missing,
                    np.nan,
                    df_scores[selected_columns].mean(axis=1, skipna=False)
                )
            else:
                df_scores[f'avg_{block}'] = np.nan

        df_scores['eligible_blocks'] = df_scores[[f'avg_{block}' for block in block_columns.keys()]].apply(
            lambda row: ','.join(
                [block for block, avg in zip(block_columns.keys(), row) if pd.notna(avg) and avg >= 5]),
            axis=1
        )

        df_scores = df_scores.dropna(how='all', subset=available_columns)
        if df_scores.empty:
            return None, None, "Không có dữ liệu hợp lệ sau khi lọc!"

        columns_to_drop = [col for col in available_columns if col in df.columns]
        df_final = pd.concat([df.drop(columns=columns_to_drop, errors='ignore'), df_scores], axis=1)

        output_file = "analyzed_data.csv"
        df_final.to_csv(output_file, index=False)

        return df_final, output_file, None
    except Exception as e:
        return None, None, f"Lỗi: {str(e)}"

def build_model(df, block):
    if df is None or f'avg_{block}' not in df.columns:
        return None, None, None

    selected_columns = [col for col in block_columns[block] if col in df.columns]
    if len(selected_columns) < 2:
        return None, None, None

    df_block = df[selected_columns + [f'avg_{block}']].dropna(subset=selected_columns)
    if df_block.empty:
        return None, None, None

    X = df_block[selected_columns]
    y = (df_block[f'avg_{block}'] >= 5).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Điều chỉnh Random Forest để tránh dự đoán cực đoan
    model = RandomForestClassifier(n_estimators=500, min_samples_split=5, min_samples_leaf=2, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    return model, scaler, accuracy

def predict_pass(model, scaler, new_data):
    if model is None or scaler is None:
        return {'pass': False, 'probability': 0.0}

    # Chuẩn hóa dữ liệu mới
    scaled_new_data = scaler.transform([new_data])
    model_probability = model.predict_proba(scaled_new_data)[0][1]

    # Tính trung bình điểm
    avg_score = sum(new_data) / len(new_data)

    # Tính xác suất tuyến tính dựa trên trung bình
    # Trung bình từ 0 đến 10, xác suất từ 0% đến 100%
    linear_probability = avg_score / 10  # Tỷ lệ từ 0.0 đến 1.0
    linear_probability = max(0.0, min(1.0, linear_probability))  # Giới hạn trong [0, 1]

    # Kết hợp xác suất từ mô hình và tuyến tính (trọng số 0.5 - 0.5)
    final_probability = (model_probability + linear_probability) / 2
    prediction = final_probability >= 0.5

    return {'pass': prediction, 'probability': final_probability}

def main():
    st.title("Dự đoán khả năng đậu kỳ thi")

    tab1, tab2, tab3 = st.tabs(["Phân tích dữ liệu", "Huấn luyện mô hình", "Dự đoán cá nhân"])

    with tab1:
        st.header("Phân tích dữ liệu từ file CSV")
        uploaded_file = st.file_uploader("Tải file CSV", type=["csv"], key="tab1")

        if uploaded_file:
            df_analyzed, output_file, error = analyze_and_label_data(uploaded_file)

            if error:
                st.error(error)
            else:
                st.success("Đã phân tích dữ liệu!")
                st.write("Dữ liệu (avg_{block} = điểm trung bình khối, eligible_blocks = các khối đủ điều kiện):")
                st.dataframe(df_analyzed.head())

                st.download_button(
                    label="Tải file CSV đã phân tích",
                    data=open(output_file, "rb").read(),
                    file_name="analyzed_data.csv",
                    mime="text/csv"
                )
                st.session_state['df_analyzed'] = df_analyzed

    with tab2:
        st.header("Huấn luyện mô hình")

        data_source = st.radio("Chọn nguồn dữ liệu:", ["Tải file CSV mới", "Dùng dữ liệu từ Tab 1"])
        block_options = list(block_columns.keys())
        block = st.selectbox("Chọn khối để huấn luyện:", block_options, key="tab2_block")

        block_subjects = {
            'A00': ['Toán', 'Vật lý', 'Hóa học'],
            'A01': ['Toán', 'Vật lý', 'Ngoại ngữ'],
            'B00': ['Toán', 'Hóa học', 'Sinh học'],
            'C00': ['Ngữ văn', 'Lịch sử', 'Địa lý'],
            'D01': ['Ngữ văn', 'Toán', 'Ngoại ngữ'],
            'A02': ['Toán', 'Vật lý', 'Sinh học'],
            'A03': ['Toán', 'Vật lý', 'Lịch sử'],
            'A04': ['Toán', 'Vật lý', 'Địa lý'],
            'A05': ['Toán', 'Hóa học', 'Lịch sử']
        }
        st.write(f"Khối {block}: {', '.join(block_subjects[block])}")

        df_to_train = None

        if data_source == "Tải file CSV mới":
            uploaded_file = st.file_uploader("Tải file CSV chứa điểm", type=["csv"], key="tab2")
            if uploaded_file:
                df_analyzed, _, error = analyze_and_label_data(uploaded_file)
                if error:
                    st.error(error)
                else:
                    df_to_train = df_analyzed
                    st.write("Dữ liệu đã tải:")
                    st.dataframe(df_to_train.head())
        else:
            if 'df_analyzed' in st.session_state:
                df_to_train = st.session_state['df_analyzed']
                st.write("Dữ liệu từ Tab 1:")
                st.dataframe(df_to_train.head())
            else:
                st.warning("Chưa có dữ liệu từ Tab 1. Vui lòng phân tích dữ liệu trước!")

        if df_to_train is not None:
            if st.button("Huấn luyện", key="train_btn"):
                model, scaler, accuracy = build_model(df_to_train, block)
                if model:
                    st.success(f"Đã huấn luyện mô hình cho khối {block}!")
                    st.write(f"Tỉ lệ chính xác của mô hình trên tập kiểm tra: {accuracy:.2%}")
                    st.session_state['model'] = model
                    st.session_state['scaler'] = scaler
                    st.session_state['trained_block'] = block
                    st.session_state['trained_columns'] = block_columns[block]
                else:
                    st.error(f"Không đủ dữ liệu hợp lệ để huấn luyện cho khối {block}!")

    with tab3:
        st.header("Dự đoán khả năng đậu cá nhân")
        if 'model' not in st.session_state or 'scaler' not in st.session_state:
            st.warning("Vui lòng huấn luyện mô hình ở Tab 2 trước!")
        else:
            st.subheader("Nhập điểm của bạn")
            block = st.selectbox("Chọn khối thi để dự đoán:", block_options, key="tab3_block")
            st.write(f"Khối {block}: {', '.join(block_subjects[block])}")

            if 'trained_block' in st.session_state and block != st.session_state['trained_block']:
                st.warning(
                    f"Mô hình được huấn luyện cho khối {st.session_state['trained_block']}, không phải {block}. Kết quả có thể không chính xác!")

            selected_columns = block_columns[block]
            scores = [0] * len(selected_columns)
            subject_names = ['Toán', 'Ngữ văn', 'Ngoại ngữ', 'Vật lý', 'Hóa học', 'Sinh học', 'Lịch sử', 'Địa lý',
                             'GDCD']
            column_map = dict(zip(expected_columns, range(9)))

            cols = st.columns(min(3, len(selected_columns)))
            for i, col_name in enumerate(selected_columns):
                col_idx = i % 3
                with cols[col_idx]:
                    score = st.number_input(subject_names[column_map[col_name]],
                                            min_value=0.0, max_value=10.0, value=None, step=0.1, key=f"tab3_{col_name}")
                    scores[i] = score if score is not None else 0

            if st.button("Dự đoán", key="predict_btn"):
                # Kiểm tra điểm <= 1
                low_score_subjects = [
                    subject_names[column_map[col_name]]
                    for i, col_name in enumerate(selected_columns)
                    if scores[i] <= 1
                ]

                if low_score_subjects:
                    for subject in low_score_subjects:
                        st.error(f"Bạn có môn {subject} dưới điểm yêu cầu (<= 1 điểm)!")
                else:
                    if set(selected_columns) == set(st.session_state['trained_columns']):
                        result = predict_pass(st.session_state['model'], st.session_state['scaler'], scores)
                        if result['pass']:
                            st.success(f"ĐẬU - Tỉ lệ đậu: {result['probability']:.2%}")
                        else:
                            st.error(f"TRƯỢT - Tỉ lệ đậu: {result['probability']:.2%}")
                    else:
                        st.error("Các môn nhập vào không khớp với mô hình đã huấn luyện!")

if __name__ == "__main__":
    main()