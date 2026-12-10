# TÀI LIỆU ĐẶC TẢ KỸ THUẬT: GSI-MLC-PA VỚI KIẾN TRÚC ĐA TẦNG NEO THÍCH NGHI (2 SIÊU THAM SỐ)

**Tên dự án:** GSI-MLC-PA (Grouping & Selective Inference for Multi-Label Classification with Partial Abstention)  
**Tập tin đặc tả:** `spec/spec_v6_3_3.md`  
**Trạng thái:** Đặc tả kỹ thuật cập nhật (Tối giản còn 2 siêu tham số bài toán: `cost`, `gamma_min`; ngưỡng bóc tách neo đa tầng tự động theo $\tau_t = \mu - (t - 1)\sigma$)

---

## 1. Kiến Trúc Tổng Thể (4 Pha – 2 Siêu Tham Số Bài Toán)

```mermaid
flowchart TD
    A["Tập huấn luyện In-Fold (X_train, Y_train)"] --> B["PHA 1: Bóc tách Nhãn Neo Đa Tầng Thích Nghi (AL_1 -> ... -> AL_T)<br/>Sàn SNR=1 (0.50), ngưỡng tuyến tính tau_t = mu - (t - 1) * sigma"]
    B --> C["Tích lũy đặc trưng ngữ cảnh đối xứng tâm 0:<br/>X^(t+1) = [X, 2 * P_OOF(AL_1:t) - 1]"]
    C --> D["PHA 2: Suy diễn Nhãn Ngữ Cảnh — Contextual Labels (CL)<br/>(Tái sử dụng OOF ngay khi tầng dừng rỗng)"]
    B & D --> E["PHA 3: Hiệu chuẩn Căn bậc hai Đối xứng Thống nhất<br/>Unified Smooth Identity-Regularized Platt"]
    E --> F["PHA 4: Ngưỡng Bayes Đóng Không Tham Số + Sàn Độ Phủ gamma_min<br/>Đầu ra Y_pred in {-1, 0, 1}"]
```

Toàn bộ mô hình chỉ sử dụng **2 siêu tham số xác định bài toán**:
1. **`cost`** ($c \in (0, 0.5)$, mặc định `0.30`): Chi phí từ chối dự đoán theo định nghĩa bài toán Partial Abstention.
2. **`gamma_min`** ($\gamma_{\min} \in [0, 1]$, mặc định `0.70`): Sàn độ phủ mục tiêu trên xác suất OOF huấn luyện ở tầng ra quyết định.

---

## 2. Bóc Tách Đa Tầng Thích Nghi: Anchor Layers (`AL_1, ..., AL_T`) & Contextual Labels (`CL`)

1. **Pha 1 — Bóc tách Nhãn Neo Đa Tầng ($\mathcal{L}_{\text{anc}} = AL_1 \cup \dots \cup AL_T$):**
   - Khởi tạo tập ứng viên $\mathcal{R}_1 = \mathcal{L}$, $X^{(1)} = X$. Ở Vòng 1, đánh giá độc lập từng nhãn qua $K$-fold CV trên $X$ tại chi phí từ chối $c$ để thu $s_l^{(1)} = \text{Selective-F1}_{\text{OOF}}^{(1)}$.
   - Lọc tập đạt sàn tín hiệu $\mathcal{V} = \{l \in \mathcal{L} : s_l^{(1)} \ge 0.50\}$ (điểm hòa vốn $F_1 \ge 0.50 \iff 2\text{TP} \ge \text{FP}+\text{FN}$). Nếu $\mathcal{V} = \emptyset$, dừng ngay ($AL = \emptyset$, $CL = \mathcal{L}$).
   - Tính trung bình $\mu = \operatorname{mean}(\mathcal{V})$ và độ lệch chuẩn $\sigma = \operatorname{std}(\mathcal{V})$. Tại mỗi tầng $t = 1, 2, \dots$, áp dụng ngưỡng giảm tuyến tính:
     $$\tau_t = \mu - (t - 1)\sigma$$
   - Tách $AL_t = \{l \in \mathcal{R}_t : s_l^{(t)} \ge \tau_t\}$, nối xác suất OOF tâm 0 cho tầng sau:
     $$X^{(t+1)} = \big[\,X,\; 2\hat{P}_{\text{OOF}}(AL_{1:t}) - 1\,\big]$$
   - Lặp đến khi $\tau_t < 0.50$, hoặc $AL_t = \emptyset$, hoặc $|\mathcal{R}_t| \le 1$.
2. **Pha 2 — Suy diễn Ngữ cảnh Tâm 0 ($\mathcal{L}_{\text{ctx}} = \mathcal{L} \setminus \mathcal{L}_{\text{anc}}$, ký hiệu `CL`):**
   - Khi vòng lặp dừng vì $AL_t = \emptyset$ (bao gồm trường hợp $\mathcal{V} = \emptyset$), tái sử dụng trực tiếp xác suất OOF vừa tính trên $X^{(t)}$ cho toàn bộ $CL$ mà không chạy lặp CV dư thừa.
   - Khi dừng vì $\tau_t < 0.50$ hoặc $|\mathcal{R}_t| = 1$, chạy 1 lượt CV trên $X^{(T+1)}$ để thu xác suất OOF cho $CL$ và huấn luyện bộ phân loại cuối trên $X^{(T+1)}$.

---

## 3. Bộ Hiệu Chuẩn Xác Suất Đuôi Thống Nhất (Unified Smooth Balanced-Root Platt)

Với mỗi nhãn $l$ có $N_1$ mẫu dương, $N_0$ mẫu âm và $z_i = \log\frac{p_i}{1 - p_i}$:

$$w_i = \begin{cases} \sqrt{N_0 / N_1}, & y_i = 1 \\ 1, & y_i = 0 \end{cases}, \qquad \tilde{w}_i = \frac{w_i}{\frac{1}{N}\sum_{k=1}^N w_k}$$

$$\min_{a \in [a_{\min}, a_{\max}],\, b} \; \frac{1}{N}\sum_{i=1}^N \tilde{w}_i \big(\log(1 + e^{a z_i + b}) - y_i(a z_i + b)\big) + \frac{\lambda_a}{2}(a - 1)^2 + \frac{\lambda_b}{2} b^2$$

- Liên tục trơn trên toàn miền $\pi_l \in (0, 1)$, thỏa mãn đối xứng kép chính xác $f(1 - p; 1 - y) = 1 - f(p; y)$.
- Khóa hệ số góc $a = 1.0$ khi $\min(N_1, N_0) < 3$ để chống overfit mẫu siêu hiếm.

---

## 4. Ngưỡng Quyết Định Bayes Đóng Không Tham Số & Rào Chắn Độ Phủ

1. **Công thức đóng Bayes điều chỉnh theo tiên nghiệm $\pi_l$ (không cần siêu tham số phụ):**
   $$\tau_0(\pi_l, c) = \min\!\left(0.50,\; \frac{c\,\pi_l}{c\,\pi_l + (1-c)(1-\pi_l)}\right), \qquad \tau_1(\pi_l, c) = \max\!\left(0.50,\; \frac{(1-c)\,\pi_l}{(1-c)\,\pi_l + c(1-\pi_l)}\right)$$
   - Tự động trùng khớp quy tắc Chow đối xứng $[c, 1-c]$ tại $\pi_l = 0.50$ và liên tục toàn cục trên $(0, 1)$.
   - Thỏa mãn đối xứng kép $\tau_0(1-\pi_l, c) = 1 - \tau_1(\pi_l, c)$ mà không cần rẽ nhánh chế độ hay trộn Sigmoid.
2. **Sàn độ phủ OOF ($\gamma_{\min}$):** Co hẹp $[\tau_0, \tau_1]$ trên xác suất OOF huấn luyện khi độ phủ thực nghiệm $< \gamma_{\min}$, luôn bảo toàn bất biến $\tau_0 \le 0.50 \le \tau_1$.
