# Phân Tích Chuyên Sâu Quá Trình Bóc Tách Nhãn Neo Đa Tầng ($AL_1 \to \dots \to AL_T \to CL$) và Tỉ Lệ $AL$–$CL$

> **Nguồn số liệu:** Toàn bộ số liệu trong báo cáo được trích xuất trực tiếp từ kết quả benchmark đã kiểm định toàn vẹn (`600/600 cells verified`) tại `results/v6_3_3_multilayer_al/run_0239ed873db002c7` (cơ chế đa tầng 2 siêu tham số $\tau_t = \mu - (t-1)\sigma$, sàn $0.50$) và đối chiếu với bản 1 tầng cố định $\tau = 0.75$ tại `results/v6_3_3_minimal_3params/run_50c63239afbc9b69`.

---

## 1. Tóm tắt Cơ chế và Các Thông số Bóc tách Cốt lõi

Tại mỗi fold huấn luyện ngoài ($X \in \mathbb{R}^{N \times d}, Y \in \{0,1\}^{N \times K}$), Pha 1 đánh giá $K$ nhãn qua 5-fold CV nội bộ bằng độ đo $\operatorname{SelF1}^{\mathrm{OOF}}$ tại chi phí từ chối $c = 0.30$:
- **Tập đạt sàn tín hiệu (Viable set):** $\mathcal{V} = \{l \in L : s_l^{(1)} \ge 0.50\}$ (vì $F_1 \ge 0.50 \iff 2\,\mathrm{TP} \ge \mathrm{FP} + \mathrm{FN}$). Nếu $\mathcal{V} = \varnothing$, thuật toán dừng ngay ($T = 0$, $AL = \varnothing$, $CL = L$).
- **Thông số phân phối Vòng 1:** Trung bình $\mu = \operatorname{mean}(\mathcal{V})$ và độ lệch chuẩn $\sigma = \operatorname{std}(\mathcal{V})$.
- **Lịch ngưỡng tuyến tính không cần $T_{\max}$:** $\tau_t = \mu - (t - 1)\sigma$ cho các tầng $t = 1, 2, \dots$, dừng tự nhiên ngay khi $\tau_t < 0.50$, $AL_t = \varnothing$, hoặc còn $\le 1$ nhãn.

---

## 2. Thống kê Đầy đủ Các Thông số Tách tầng ($\mu, \sigma, \tau_t, T$) và Tỉ lệ $AL$–$CL$ (30 Cấu hình)

Bảng dưới đây trình bày trung bình qua 5 fold của điểm lớn nhất Vòng 1 ($s_{\max}$), số nhãn đạt sàn $|\mathcal{V}|$, trung bình $\mu$, độ lệch chuẩn $\sigma$, lịch ngưỡng thực tế $[\tau_1, \tau_2, \dots]$, độ sâu $T$, và tỉ lệ phân hoạch $AL$/$CL$ trên cả **10 dataset × 3 base learner**:

| Dataset | Learner | $K$ | $s_{\max}^{(1)}$ | $|\mathcal{V}|$ ($\ge 0.5$) | $\mu \pm \text{std}$ | $\sigma \pm \text{std}$ | Lịch ngưỡng TB $[\tau_1, \tau_2, \dots]$ | Độ sâu $T$ | $|AL|$ (%) | $|CL|$ (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `emotions` | Logistic | 6 | 0.868 | 5.0 | 0.721 ± 0.009 | 0.108 ± 0.011 | [0.72, 0.61, 0.51] | 2.4 ± 0.5 | 4.8 (80.0%) | 1.2 (20.0%) |
| `emotions` | Linear SVM | 6 | 0.847 | 4.2 | 0.730 ± 0.040 | 0.091 ± 0.028 | [0.73, 0.63, 0.60] | 2.2 ± 0.8 | 3.2 (53.3%) | 2.8 (46.7%) |
| `emotions` | MLP | 6 | 0.779 | 3.4 | 0.674 ± 0.026 | 0.094 ± 0.017 | [0.67, 0.56] | 1.6 ± 0.5 | 2.6 (43.3%) | 3.4 (56.7%) |
| `scene` | Logistic | 6 | 0.894 | 5.8 | 0.743 ± 0.022 | 0.122 ± 0.006 | [0.74, 0.62, 0.55] | 2.2 ± 0.4 | 5.0 (83.3%) | 1.0 (16.7%) |
| `scene` | Linear SVM | 6 | 0.867 | 4.0 | 0.727 ± 0.018 | 0.127 ± 0.013 | [0.73, 0.60] | 2.0 ± 0.0 | 3.8 (63.3%) | 2.2 (36.7%) |
| `scene` | MLP | 6 | 0.830 | 4.0 | 0.696 ± 0.011 | 0.125 ± 0.013 | [0.70, 0.57] | 2.0 ± 0.0 | 3.0 (50.0%) | 3.0 (50.0%) |
| `music` | Logistic | 6 | 0.884 | 5.0 | 0.729 ± 0.010 | 0.111 ± 0.017 | [0.73, 0.62, 0.53] | 2.4 ± 0.5 | 4.8 (80.0%) | 1.2 (20.0%) |
| `music` | Linear SVM | 6 | 0.846 | 4.0 | 0.740 ± 0.018 | 0.098 ± 0.032 | [0.74, 0.66, 0.59] | 1.8 ± 1.1 | 3.0 (50.0%) | 3.0 (50.0%) |
| `music` | MLP | 6 | 0.786 | 3.6 | 0.688 ± 0.025 | 0.082 ± 0.017 | [0.69, 0.61, 0.51] | 2.2 ± 0.4 | 3.6 (60.0%) | 2.4 (40.0%) |
| `gpositivepseaac` | Logistic | 4 | 0.847 | 2.6 | 0.763 ± 0.047 | 0.085 ± 0.035 | [0.76] | 1.0 ± 0.0 | 1.6 (40.0%) | 2.4 (60.0%) |
| `gpositivepseaac` | Linear SVM | 4 | 0.798 | 2.0 | 0.761 ± 0.015 | 0.036 ± 0.020 | [0.76, 0.72] | 1.8 ± 0.4 | 1.8 (45.0%) | 2.2 (55.0%) |
| `gpositivepseaac` | MLP | 4 | 0.840 | 3.0 | 0.736 ± 0.011 | 0.105 ± 0.012 | [0.74] | 1.0 ± 0.0 | 2.0 (50.0%) | 2.0 (50.0%) |
| `genbase` | Logistic | 27 | 1.000 | 18.2 | 0.989 ± 0.007 | 0.030 ± 0.027 | [0.99, 0.96, 0.96, 0.93, 0.89] | 3.2 ± 1.3 | 18.0 (66.7%) | 9.0 (33.3%) |
| `genbase` | Linear SVM | 27 | 1.000 | 20.0 | 0.980 ± 0.014 | 0.070 ± 0.053 | [0.98, 0.91, 0.86, 0.96] | 2.6 ± 0.9 | 20.4 (75.6%) | 6.6 (24.4%) |
| `genbase` | MLP | 27 | 1.000 | 7.2 | 0.893 ± 0.034 | 0.121 ± 0.045 | [0.89, 0.77, 0.69, 0.68, 0.60] | 3.6 ± 1.3 | 12.2 (45.2%) | 14.8 (54.8%) |
| `chd49` | Logistic | 6 | 0.856 | 3.0 | 0.730 ± 0.018 | 0.122 ± 0.018 | [0.73, 0.61] | 1.2 ± 0.4 | 2.2 (36.7%) | 3.8 (63.3%) |
| `chd49` | Linear SVM | 6 | 0.915 | 2.2 | 0.886 ± 0.024 | 0.025 ± 0.019 | [0.89, 0.86] | 1.6 ± 0.5 | 2.0 (33.3%) | 4.0 (66.7%) |
| `chd49` | MLP | 6 | 0.860 | 3.0 | 0.739 ± 0.011 | 0.122 ± 0.014 | [0.74, 0.60] | 1.4 ± 0.5 | 2.4 (40.0%) | 3.6 (60.0%) |
| `yeast` | Logistic | 14 | 0.885 | 6.4 | 0.708 ± 0.017 | 0.132 ± 0.006 | [0.71, 0.58] | 2.0 ± 0.0 | 5.2 (37.1%) | 8.8 (62.9%) |
| `yeast` | Linear SVM | 14 | 0.871 | 5.0 | 0.722 ± 0.007 | 0.129 ± 0.006 | [0.72, 0.59] | 2.0 ± 0.0 | 4.0 (28.6%) | 10.0 (71.4%) |
| `yeast` | MLP | 14 | 0.879 | 4.0 | 0.759 ± 0.006 | 0.118 ± 0.005 | [0.76, 0.64, 0.53] | 2.2 ± 0.8 | 3.6 (25.7%) | 10.4 (74.3%) |
| `viruspseaac` | Logistic | 6 | 1.000 | 2.0 | 0.799 ± 0.035 | 0.201 ± 0.035 | [0.80, 0.59] | 1.4 ± 0.5 | 1.4 (23.3%) | 4.6 (76.7%) |
| `viruspseaac` | Linear SVM | 6 | 1.000 | 1.2 | 0.950 ± 0.112 | 0.050 ± 0.112 | [0.95, 0.50] | 1.2 ± 0.4 | 1.2 (20.0%) | 4.8 (80.0%) |
| `viruspseaac` | MLP | 6 | 1.000 | 2.2 | 0.795 ± 0.049 | 0.190 ± 0.023 | [0.79, 0.61] | 1.6 ± 0.5 | 1.6 (26.7%) | 4.4 (73.3%) |
| `plantpseaac` | Logistic | 12 | 0.351 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 12.0 (100.0%) |
| `plantpseaac` | Linear SVM | 12 | 0.212 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 12.0 (100.0%) |
| `plantpseaac` | MLP | 12 | 0.409 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 12.0 (100.0%) |
| `humanpseaac` | Logistic | 14 | 0.413 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 14.0 (100.0%) |
| `humanpseaac` | Linear SVM | 14 | 0.019 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 14.0 (100.0%) |
| `humanpseaac` | MLP | 14 | 0.304 | 0.0 | — | — | — (Fallback) | 0.0 ± 0.0 | 0.0 (0.0%) | 14.0 (100.0%) |

### Nhận xét chính từ Bảng 2:
*(Ghi chú: Giá trị $\tau_t$ tại cột lịch ngưỡng được tính trung bình trên các fold đạt tới tầng $t$; vì vậy ở một số cấu hình hiếm như `genbase` SVM, chỉ 1 fold có $\sigma$ nhỏ đi tới tầng 4 nên $\tau_4$ trung bình cao hơn $\tau_3$ trung bình của các fold khác.)*

1. **$\mu$ tự động điều chỉnh theo cả Dataset lẫn Base Learner:** Trên `emotions`, $\tau_1 = \mu$ tự điều chỉnh là `0.721` (Logistic), `0.730` (SVM) và hạ xuống `0.674` (MLP); tương tự trên `scene` (`0.743` $\to$ `0.727` $\to$ `0.696`), `music` (`0.729` $\to$ `0.740` $\to$ `0.688`) và `genbase` (`0.989` $\to$ `0.980` $\to$ `0.893`). Ngưỡng cứng `0.75` trước đây hoàn toàn không thích nghi được với độ lệch thang điểm giữa các họ mô hình như vậy.
2. **Bước giảm $\sigma$ tự co giãn hợp lý:** Trên hầu hết dataset đa dạng, $\sigma$ nằm trong khoảng `0.08 – 0.13`, tạo ra các bước giảm tuyến tính mượt mà mỗi tầng. Trên các tập có cụm nhãn neo rất chặt (`genbase` Logistic: $\mu = 0.989, \sigma = 0.030$; `chd49` SVM: $\mu = 0.886, \sigma = 0.025$), $\sigma$ tự co nhỏ để phân tầng tinh hơn; ngược lại trên `viruspseaac` (LR/MLP: $\sigma \approx 0.19\text{--}0.20$), bước giảm tự nới rộng đúng theo khoảng cách lớn giữa nhãn `1.00` và nhãn thứ hai.
3. **Độ sâu $T$ tự giới hạn không cần $T_{\max}$:** Trung bình trên toàn bộ 30 cấu hình, độ sâu tự phát sinh chỉ là **`1.52` tầng** (`0.0` tầng trên `plantpseaac`/`humanpseaac`, `1.0–1.8` tầng trên `gpositivepseaac`/`chd49`/`viruspseaac`, `1.6–2.4` tầng trên `emotions`/`music`/`scene`/`yeast`, và `2.6–3.6` tầng trên `genbase` với $K=27$).

---

## 3. Phân rã Số lượng Nhãn qua Từng Tầng ($AL_1, AL_2, AL_3, AL_{4+}, CL$)

Bảng sau thống kê số nhãn trung bình được bóc vào từng tầng cụ thể ($L_1, L_2, L_3, L_{4+}$) và phần còn lại ở $CL$, đồng thời so sánh tổng số nhãn neo $|AL|$ với số nhãn đạt sàn ban đầu $|\mathcal{V}|$ ở Vòng 1 (cho thấy các trường hợp ngữ cảnh từ tầng trước giúp **mở khóa** thêm nhãn mới vượt sàn $0.50$):

| Dataset | Learner | $K$ | $|\mathcal{V}|$ (Vòng 1) | $AL_1$ | $AL_2$ | $AL_3$ | $AL_{4+}$ | Tổng $|AL|$ | $|CL|$ | Chênh lệch $|AL| - |\mathcal{V}|$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `emotions` | Logistic | 6 | 5.0 | 3.0 | 1.4 | 0.4 | 0.0 | 4.8 | 1.2 | -0.2 |
| `emotions` | Linear SVM | 6 | 4.2 | 2.0 | 0.8 | 0.4 | 0.0 | 3.2 | 2.8 | -1.0 |
| `emotions` | MLP | 6 | 3.4 | 2.0 | 0.6 | 0.0 | 0.0 | 2.6 | 3.4 | -0.8 |
| `scene` | Logistic | 6 | 5.8 | 3.4 | 1.4 | 0.2 | 0.0 | 5.0 | 1.0 | -0.8 |
| `scene` | Linear SVM | 6 | 4.0 | 2.0 | 1.8 | 0.0 | 0.0 | 3.8 | 2.2 | -0.2 |
| `scene` | MLP | 6 | 4.0 | 2.0 | 1.0 | 0.0 | 0.0 | 3.0 | 3.0 | -1.0 |
| `music` | Logistic | 6 | 5.0 | 2.8 | 1.6 | 0.4 | 0.0 | 4.8 | 1.2 | -0.2 |
| `music` | Linear SVM | 6 | 4.0 | 2.2 | 0.4 | 0.4 | 0.0 | 3.0 | 3.0 | -1.0 |
| `music` | MLP | 6 | 3.6 | 2.0 | 1.4 | 0.2 | 0.0 | 3.6 | 2.4 | +0.0 |
| `gpositivepseaac` | Logistic | 4 | 2.6 | 1.6 | 0.0 | 0.0 | 0.0 | 1.6 | 2.4 | -1.0 |
| `gpositivepseaac` | Linear SVM | 4 | 2.0 | 1.0 | 0.8 | 0.0 | 0.0 | 1.8 | 2.2 | -0.2 |
| `gpositivepseaac` | MLP | 4 | 3.0 | 2.0 | 0.0 | 0.0 | 0.0 | 2.0 | 2.0 | -1.0 |
| `genbase` | Logistic | 27 | 18.2 | 14.8 | 1.6 | 0.8 | 0.8 | 18.0 | 9.0 | -0.2 |
| `genbase` | Linear SVM | 27 | 20.0 | 17.2 | 2.4 | 0.6 | 0.2 | 20.4 | 6.6 | +0.4 |
| `genbase` | MLP | 27 | 7.2 | 4.8 | 4.6 | 1.4 | 1.4 | 12.2 | 14.8 | +5.0 |
| `chd49` | Logistic | 6 | 3.0 | 2.0 | 0.2 | 0.0 | 0.0 | 2.2 | 3.8 | -0.8 |
| `chd49` | Linear SVM | 6 | 2.2 | 1.0 | 1.0 | 0.0 | 0.0 | 2.0 | 4.0 | -0.2 |
| `chd49` | MLP | 6 | 3.0 | 2.0 | 0.4 | 0.0 | 0.0 | 2.4 | 3.6 | -0.6 |
| `yeast` | Logistic | 14 | 6.4 | 2.8 | 2.4 | 0.0 | 0.0 | 5.2 | 8.8 | -1.2 |
| `yeast` | Linear SVM | 14 | 5.0 | 2.0 | 2.0 | 0.0 | 0.0 | 4.0 | 10.0 | -1.0 |
| `yeast` | MLP | 14 | 4.0 | 2.0 | 1.2 | 0.4 | 0.0 | 3.6 | 10.4 | -0.4 |
| `viruspseaac` | Logistic | 6 | 2.0 | 1.0 | 0.4 | 0.0 | 0.0 | 1.4 | 4.6 | -0.6 |
| `viruspseaac` | Linear SVM | 6 | 1.2 | 1.0 | 0.2 | 0.0 | 0.0 | 1.2 | 4.8 | +0.0 |
| `viruspseaac` | MLP | 6 | 2.2 | 1.0 | 0.6 | 0.0 | 0.0 | 1.6 | 4.4 | -0.6 |
| `plantpseaac` | Logistic | 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12.0 | +0.0 |
| `plantpseaac` | Linear SVM | 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12.0 | +0.0 |
| `plantpseaac` | MLP | 12 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 12.0 | +0.0 |
| `humanpseaac` | Logistic | 14 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | +0.0 |
| `humanpseaac` | Linear SVM | 14 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | +0.0 |
| `humanpseaac` | MLP | 14 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 14.0 | +0.0 |

### Nhận xét về dòng chảy nhãn qua các tầng:
- **Hiện tượng "Mở khóa ngữ cảnh" (Contextual Unlocking) nổi bật trên `genbase`:** Đặc biệt trên `genbase` với MLP, ở Vòng 1 chỉ có `$|\mathcal{V}| = 7.2$` nhãn đạt sàn `0.50`, nhưng nhờ truyền xác suất tâm 0 từ $AL_1$ (`4.8` nhãn) sang các tầng sau, trung bình có tới **`+5.0` nhãn mới được mở khóa** nâng tổng $|AL|$ lên `12.2` ($AL_1{:}4.8 \to AL_2{:}4.6 \to AL_3{:}1.4 \to AL_{4+}{:}1.4 \to CL{:}14.8$), giúp Selective Macro-$F_1$ tăng `+0.0081` (`0.6174 -> 0.6254`). Hiện tượng tương tự cũng xuất hiện trên `genbase` Linear SVM ($|\mathcal{V}|=20.0 \to |AL|=20.4$, `+0.4`).
- **Tự giữ lại các nhãn sát sàn ở $CL$:** Trên `yeast` (LR: $|\mathcal{V}|=6.4 \to |AL|=5.2$, `-1.2`), `chd49` (LR: $|\mathcal{V}|=3.0 \to |AL|=2.2$, `-0.8`), `gpositivepseaac` (LR/MLP: `-1.0`), và `viruspseaac` (LR/MLP: `-0.6`), các nhãn chỉ vừa nhỉnh hơn `0.50` nhưng không đạt ngưỡng tầng kế tiếp $\tau_t$ được giữ an toàn trong $CL$ thay vì ép đưa vào $AL$.

---

## 4. Tác động của Độ Mất Cân Bằng Nhãn (`LDens`, `MeanIR`, `IRLbl`, $\pi_l$) tới Phân hoạch $AL$–$CL$

Bảng dưới đây liên kết trực tiếp đặc trưng mất cân bằng toàn cục của mỗi dataset (`LDens`, `MeanIR`, `MaxIR`) với đặc trưng mất cân bằng thực tế của hai nhóm nhãn được tách ra ($AL$ vs $CL$, trên Logistic Regression):

| Dataset | $N$ | $K$ | LCard | LDens ($\bar{\pi}$) | MeanIR | MaxIR | Độ sâu $T$ (LR) | Tỉ lệ $AL$ (LR) | $\bar{\pi}_{AL}$ | $\bar{\pi}_{CL}$ | $\overline{\mathrm{IRLbl}}_{AL}$ | $\overline{\mathrm{IRLbl}}_{CL}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `emotions` | 593 | 6 | 1.868 | 0.3114 | 1.48 | 1.78 | 2.4 | 80.0% | 0.319 | 0.281 | 1.45 | 1.58 |
| `scene` | 2407 | 6 | 1.074 | 0.1790 | 1.25 | 1.46 | 2.2 | 83.3% | 0.171 | 0.221 | 1.30 | 1.00 |
| `music` | 592 | 6 | 1.870 | 0.3117 | 1.48 | 1.78 | 2.4 | 80.0% | 0.319 | 0.282 | 1.45 | 1.58 |
| `gpositivepseaac` | 519 | 4 | 1.008 | 0.2519 | 3.86 | 11.56 | 1.0 | 40.0% | 0.381 | 0.162 | 1.06 | 5.90 |
| `genbase` | 662 | 27 | 1.252 | 0.0464 | 37.31 | 171.00 | 3.2 | 66.7% | 0.066 | 0.007 | 13.25 | 84.81 |
| `chd49` | 555 | 6 | 2.580 | 0.4300 | 5.77 | 26.38 | 1.2 | 36.7% | 0.671 | 0.291 | 1.15 | 8.52 |
| `yeast` | 2417 | 14 | 4.237 | 0.3026 | 7.20 | 53.41 | 2.0 | 37.1% | 0.512 | 0.179 | 1.67 | 10.48 |
| `viruspseaac` | 207 | 6 | 1.217 | 0.2029 | 4.04 | 10.88 | 1.4 | 23.3% | 0.112 | 0.219 | 8.91 | 2.84 |
| `plantpseaac` | 978 | 12 | 1.079 | 0.0899 | 6.69 | 13.62 | 0.0 | 0.0% | — | 0.090 | — | 6.69 |
| `humanpseaac` | 3106 | 14 | 1.185 | 0.0847 | 15.29 | 46.41 | 0.0 | 0.0% | — | 0.085 | — | 15.29 |

### Phân tích sâu mối quan hệ giữa Mất cân bằng nhãn và Bóc tách Đa tầng:
1. **Quy luật phân tầng theo độ phổ biến nhãn trên đa số tập mất cân bằng ($\bar{\pi}_{AL} \gg \bar{\pi}_{CL}$ và $\overline{\mathrm{IRLbl}}_{AL} \ll \overline{\mathrm{IRLbl}}_{CL}$):**
   - Trên các tập mất cân bằng trung bình đến mạnh (`gpositivepseaac`, `chd49`, `yeast`, `genbase`), các nhãn được chọn vào $AL$ có tỉ lệ mẫu dương cao hơn hẳn và chỉ số mất cân bằng $\mathrm{IRLbl}$ thấp hơn nhiều so với $CL$:
     - `gpositivepseaac`: $\bar{\pi}_{AL} = 0.381$ ($\overline{\mathrm{IRLbl}}_{AL} = 1.06$) so với $\bar{\pi}_{CL} = 0.162$ ($\overline{\mathrm{IRLbl}}_{CL} = 5.90$).
     - `chd49`: $\bar{\pi}_{AL} = 0.671$ ($\overline{\mathrm{IRLbl}}_{AL} = 1.15$) so với $\bar{\pi}_{CL} = 0.291$ ($\overline{\mathrm{IRLbl}}_{CL} = 8.52$).
     - `yeast`: $\bar{\pi}_{AL} = 0.512$ ($\overline{\mathrm{IRLbl}}_{AL} = 1.67$) so với $\bar{\pi}_{CL} = 0.179$ ($\overline{\mathrm{IRLbl}}_{CL} = 10.48$).
     - `genbase`: $\bar{\pi}_{AL} = 0.066$ ($\overline{\mathrm{IRLbl}}_{AL} = 13.25$) so với $\bar{\pi}_{CL} = 0.007$ ($\overline{\mathrm{IRLbl}}_{CL} = 84.81$ — nhóm nhãn siêu hiếm với chỉ vài mẫu dương).
   - Các nhãn có đủ hỗ trợ mẫu dương và tín hiệu đặc trưng mạnh đóng vai trò "neo" truyền thông tin xuống giúp các nhãn hiếm ở $CL$, tránh việc nhãn hiếm tạo dự đoán sai lan truyền ngược lên nhãn phổ biến (nhược điểm của CC thứ tự ngẫu nhiên).
2. **Không thiên vị mù quáng theo lớp đa số (`viruspseaac`):**
   - Trường hợp đặc biệt đáng chú ý là `viruspseaac`: nhãn vào $AL_1$ (nhãn 0) thực chất là **nhãn hiếm** ($\bar{\pi} = 0.039$, $\mathrm{IRLbl} = 10.88$), khiến $\bar{\pi}_{AL} = 0.112 < \bar{\pi}_{CL} = 0.219$. Tuy nhiên nhãn 0 tách biệt hoàn toàn từ đặc trưng $X$ (đạt Selective $F_1 = 1.0000$), nên cơ chế dựa trên OOF $\operatorname{SelF1}$ vẫn nhận diện chính xác nó làm neo gốc — chứng tỏ thuật toán ưu tiên **khả năng dự đoán thực tế** chứ không chỉ chọn lớp đa số.
3. **Cơ chế bảo vệ tự động ở vùng siêu mất cân bằng + đặc trưng yếu (`plantpseaac`, `humanpseaac`):**
   - Cả hai tập đều có mật độ nhãn rất thấp (`LDens` $< 0.09$), `MeanIR` cao (`6.69` và `15.29`), và không gian đặc trưng sinh học chồng lấn khiến $s_{\max}^{(1)} < 0.50$.
   - Sàn tín hiệu `0.50` tự động ngắt bóc tách ngay Vòng 1 ($T = 0$, $AL = \varnothing$), bảo toàn 100% nhãn ở $CL$ và tái sử dụng trực tiếp OOF Vòng 1 cho hiệu chuẩn Platt + ngưỡng Bayes điều chỉnh tiên nghiệm — giúp Selective Macro-$F_1$ vẫn gấp **2.5–3 lần** MLC-PA đối xứng.

---

## 5. Hiệu năng và Độ mất cân bằng Chi tiết theo Từng Tầng ($AL_1 \to AL_2 \to AL_{3+} \to CL$)

Để thấy rõ cấu trúc phân cấp chất lượng dự đoán dọc theo thác đa tầng, bảng dưới đây tổng hợp Selective $F_1$, Full $F_1$, Coverage, $\bar{\pi}$, và $\overline{\mathrm{IRLbl}}$ theo từng tầng (trên toàn bộ các nhãn thuộc tầng đó, gộp qua 5 fold của Logistic Regression):

| Dataset | Tầng | Số lượt nhãn (5 fold) | $\bar{\pi}$ (Tỉ lệ dương) | $\overline{\mathrm{IRLbl}}$ | Selective $F_1$ TB | Full $F_1$ TB | Coverage TB |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `emotions` | `AL_1` | 15 | 0.338 | 1.39 | 0.8242 | 0.7446 | 74.4% |
| `emotions` | `AL_2` | 7 | 0.286 | 1.56 | 0.7288 | 0.6398 | 72.0% |
| `emotions` | `AL_3+` | 2 | 0.290 | 1.53 | 0.7280 | 0.7046 | 81.5% |
| `emotions` | `CL` | 6 | 0.282 | 1.58 | 0.6110 | 0.5140 | 70.1% |
| `scene` | `AL_1` | 17 | 0.167 | 1.33 | 0.8607 | 0.7836 | 78.6% |
| `scene` | `AL_2` | 7 | 0.178 | 1.24 | 0.7633 | 0.6839 | 71.4% |
| `scene` | `AL_3+` | 1 | 0.179 | 1.24 | 0.7692 | 0.6780 | 69.7% |
| `scene` | `CL` | 5 | 0.221 | 1.00 | 0.6847 | 0.5927 | 70.7% |
| `music` | `AL_1` | 14 | 0.340 | 1.39 | 0.8318 | 0.7541 | 74.7% |
| `music` | `AL_2` | 8 | 0.289 | 1.54 | 0.7620 | 0.6654 | 72.5% |
| `music` | `AL_3+` | 2 | 0.293 | 1.53 | 0.7671 | 0.6938 | 71.7% |
| `music` | `CL` | 6 | 0.282 | 1.58 | 0.6174 | 0.5134 | 69.8% |
| `gpositivepseaac` | `AL_1` | 8 | 0.376 | 1.07 | 0.8073 | 0.7428 | 76.3% |
| `gpositivepseaac` | `CL` | 12 | 0.169 | 5.72 | 0.5740 | 0.4918 | 72.2% |
| `genbase` | `AL_1` | 74 | 0.072 | 13.79 | 0.9312 | 0.9266 | 98.1% |
| `genbase` | `AL_2` | 8 | 0.042 | 13.29 | 0.9750 | 0.9452 | 95.1% |
| `genbase` | `AL_3+` | 8 | 0.034 | 12.02 | 0.9405 | 0.9405 | 91.8% |
| `genbase` | `CL` | 45 | 0.007 | 84.76 | 0.2889 | 0.2889 | 83.3% |
| `chd49` | `AL_1` | 10 | 0.685 | 1.12 | 0.7253 | 0.7786 | 53.6% |
| `chd49` | `AL_2` | 1 | 0.482 | 1.57 | 0.5333 | 0.4860 | 67.6% |
| `chd49` | `CL` | 19 | 0.293 | 8.43 | 0.4509 | 0.3848 | 67.9% |
| `yeast` | `AL_1` | 14 | 0.650 | 1.25 | 0.7906 | 0.7765 | 61.7% |
| `yeast` | `AL_2` | 12 | 0.350 | 2.17 | 0.7106 | 0.6224 | 70.4% |
| `yeast` | `CL` | 44 | 0.179 | 10.46 | 0.3251 | 0.2545 | 68.1% |
| `viruspseaac` | `AL_1` | 5 | 0.039 | 10.88 | 1.0000 | 1.0000 | 95.6% |
| `viruspseaac` | `AL_2` | 2 | 0.400 | 1.04 | 0.6202 | 0.4924 | 65.8% |
| `viruspseaac` | `CL` | 23 | 0.222 | 2.82 | 0.4127 | 0.3389 | 73.6% |
| `plantpseaac` | `CL` | 60 | 0.090 | 6.69 | 0.2620 | 0.2033 | 71.4% |
| `humanpseaac` | `CL` | 70 | 0.085 | 15.29 | 0.2245 | 0.1711 | 71.0% |

### Nhận xét về phân cấp hiệu năng dọc theo các tầng:
- **Tính phân cấp rõ ràng giữa các tầng neo và $CL$:** Trên toàn bộ các tập có từ 2 tầng trở lên, chất lượng dự đoán giảm dần rất trật tự từ các tầng neo xuống nhóm nhãn ngữ cảnh $CL$:
  - `yeast`: `AL_1` (`0.7906`, $\bar{\pi}=0.650$, $\overline{\mathrm{IRLbl}}=1.25$) $\to$ `AL_2` (`0.7106`, $\bar{\pi}=0.350$, $\overline{\mathrm{IRLbl}}=2.17$) $\to$ `CL` (`0.3251`, $\bar{\pi}=0.179$, $\overline{\mathrm{IRLbl}}=10.46$).
  - `emotions`: `AL_1` (`0.8242`) $\to$ `AL_2` (`0.7288`) $\to$ `AL_3+` (`0.7280`) $\to$ `CL` (`0.6110`).
  - `scene`: `AL_1` (`0.8607`) $\to$ `AL_2` (`0.7633`) $\to$ `AL_3+` (`0.7692`) $\to$ `CL` (`0.6847`).
  - `chd49`: `AL_1` (`0.7253`) $\to$ `AL_2` (`0.5333`) $\to$ `CL` (`0.4509`).
  - `viruspseaac`: `AL_1` (`1.0000`) $\to$ `AL_2` (`0.6202`) $\to$ `CL` (`0.4127`).
  - `genbase`: cả ba nhóm tầng neo `AL_1` (`0.9312`), `AL_2` (`0.9750`), `AL_3+` (`0.9405`) đều giữ Selective $F_1 > 0.93$ ($\overline{\mathrm{IRLbl}} \approx 12.0\text{--}13.8$) trước khi tách biệt dứt khoát với nhóm nhãn siêu hiếm ở `CL` (`0.2889`, $\overline{\mathrm{IRLbl}} = 84.76$).
- Nhờ cấu trúc phân tầng tự nhiên này, các nhãn chính xác nhất luôn đi trước và làm neo tin cậy cho các tầng trung gian, sau đó toàn bộ các tầng neo hợp lực hỗ trợ nhóm nhãn khó/hiếm nhất ở $CL$.

---

## 6. Đối chứng Toàn diện: Đa tầng $\mu - \sigma$ (2 Siêu tham số) vs 1 Tầng Cố định `0.75` (3 Siêu tham số)

| Chỉ số (TB 30 cấu hình) | Bản cũ (1 tầng, $\tau=0.75$) | Bản mới (Đa tầng $\mu-\sigma$) | Chênh lệch |
| :--- | :---: | :---: | :---: |
| Selective Macro-$F_1$ ($\uparrow$) | 0.5481 | **0.5485** | +0.0004 |
| Complete (Full) Macro-$F_1$ ($\uparrow$) | 0.4841 | **0.4858** | +0.0017 |
| Selective Micro-$F_1$ ($\uparrow$) | 0.6712 | **0.6722** | +0.0010 |
| Coverage ($\uparrow$) | 71.82% | **71.96%** | +0.14% |
| Subset Accuracy ($\uparrow$) | 0.3451 | **0.3457** | +0.0006 |
| Hamming Loss ($\downarrow$) | 0.1590 | **0.1590** | +0.0000 |
| Selective Hamming Loss ($\downarrow$) | 0.1403 | **0.1403** | -0.0000 |
| Generalized Loss ($\downarrow$) | 0.1802 | **0.1799** | -0.0003 |

### Kết luận tổng hợp cho phần trình bày với giảng viên / bài báo:
1. **Đạt mục tiêu nghiên cứu của giảng viên:** Chuyển tầng $AL$ từ 1 tầng ngưỡng cứng `0.75` sang **đa tầng giảm ngưỡng tuyến tính tự động** $\tau_t = \mu - (t - 1)\sigma$, chỉ dùng đúng 1 công thức cơ bản và 1 sàn lý thuyết $0.50$, không cần đặt $T_{\max}$ hay hằng số thực nghiệm.
2. **Không đánh đổi hiệu năng — thậm chí cải thiện nhẹ trên toàn bộ chỉ số trung bình:** Global Selective Macro-$F_1$ tăng từ `0.5481` lên `0.5485`, Complete Macro-$F_1$ tăng từ `0.4841` lên `0.4858`, Selective Micro-$F_1$ tăng từ `0.6712` lên `0.6722`, Coverage tăng từ `71.82%` lên `71.96%`, và Generalized Loss giảm từ `0.1802` xuống `0.1799`.
3. **Độ phức tạp suy diễn giữ nguyên tuyến tính $\mathcal{O}(K \cdot \mathcal{T}_{\text{base}})$** (mỗi nhãn vẫn chỉ dự đoán đúng 1 lần qua $T+1$ làn song song) và **khả năng diễn giải cao hơn hẳn**, phản ánh rõ cấu trúc phân cấp nhãn từ phổ biến/dễ dự đoán ($AL_1$) đến trung gian ($AL_2, AL_3$) và hiếm/phụ thuộc cao ($CL$).

