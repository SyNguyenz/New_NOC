# Công thức của mô hình cuối (`nf`)

Tài liệu này tả đúng đường chạy trong `models/set_transformer.py`, `train_set_transformer.py`, `features/enrich.py`,
`decode_layer.py`, `gen_law.py` và `phi_rerank.py`.

## 0. Ký hiệu

| ký hiệu | nghĩa |
|---|---|
| $N$ | số đỉnh của một profile ($\le 224$) |
| $K = 45$ | số donor trong danh sách (panel) |
| $d = 128$ | bề rộng mô hình |
| $\ell_n,\ \alpha_n,\ h_n$ | marker, nhãn alen, chiều cao (RFU) của đỉnh $n$ |
| $\mathcal F$ | tập đỉnh mà ít nhất một donor trong panel mang |
| $\sigma(\cdot)$ | sigmoid |
| LN | LayerNorm |

## A. Token (`features/enrich.py`)

Mỗi đỉnh có 8 trường: $\ell_n$, $\alpha_n$, $\log(1+h_n)$ và 5 trường quan hệ. Với $\mathcal F_\ell$ là các đỉnh của
$\mathcal F$ tại marker $\ell$:

$$
\mathrm{Hb}_n=\frac{h_n}{\sum_{m\in\mathcal F_{\ell_n}}h_m},\qquad
\mathrm{SR}_n=\min\!\Big(\frac{h_n}{h_{\text{allele }\alpha_n+1}},\,3\Big)\ (0 \text{ nếu không có đỉnh đó}),
$$

$$
\mathrm{rank\_inv}_n=\frac{1}{\text{hạng chiều cao tại marker (1 = cao nhất)}},\qquad
\mathrm{n}_n=\frac{|\mathcal F_{\ell_n}|}{10},\qquad
\mathrm{glob}_n=\frac{h_n}{\max_{m\in\mathcal F}h_m}.
$$

Đỉnh ngoài $\mathcal F$ có cả 5 trường bằng 0. Mọi đỉnh vẫn là một token.

## B. Nhúng token

Bảy trường liên tục được chuẩn hoá theo trung bình và độ lệch chuẩn trên tập train: $\tilde x_{nj}$. Mỗi trường qua một
lớp tuyến tính riêng và ReLU:

$$
r_{nj}=\mathrm{ReLU}(w_j\,\tilde x_{nj}+b_j)\in\mathbb R^{8},\qquad
x_n=W_{\text{in}}\,[\,E_{\ell_n};\,r_{n1};\dots;r_{n7}\,]+b_{\text{in}}\in\mathbb R^{128},
$$

$E_\ell\in\mathbb R^{16}$ là nhúng marker. Vị trí đệm (padding) bằng 0.

## C. Encoder: 2 khối ISAB (Lee và cs., 2019)

$$
\mathrm{MAB}(X,Y)=\mathrm{LN}\big(H+\mathrm{FF}(H)\big),\qquad H=\mathrm{LN}\big(X+\mathrm{MHA}(X,Y,Y)\big),
$$

$$
\mathrm{ISAB}(X)=\mathrm{MAB}\big(X,\ \mathrm{MAB}(I,X)\big),\qquad I\in\mathbb R^{32\times128}.
$$

MHA có 4 head, dropout 0.1, che các khoá ở vị trí đệm; FF là $128\to512\to128$ với ReLU. Hai khối nối tiếp trên toàn bộ
đỉnh cho $h_n\in\mathbb R^{128}$. Encoder equivariant theo hoán vị đỉnh.

## D. Đầu quy gán (attribution)

$$
a_n=W_a\,\mathrm{Dropout}(h_n)+b_a\in\mathbb R^{K+1},\qquad A_n=\mathrm{softmax}(a_n).
$$

Cột thứ $K+1$ là nền.

## E. Decoder: một slot cho mỗi donor, một lượt

Slot khởi tạo $s^0_c\in\mathbb R^{128}$ là tham số học được, chung cho mọi profile. Bỏ cột nền, rồi với mỗi donor $c$:

$$
m_c=W_m\Big(\sum_{n}A_{nc}\,h_n\Big)+b_m,\qquad
\gamma_c=\sigma\big(w_g^\top m_c+b_g\big),\qquad
s_c=s^0_c+\gamma_c\,m_c .
$$

Không có vòng slot attention. Đầu ra:

$$
z_c=w^\top\mathrm{LN}(s_c)+b,\qquad p_c=\sigma(z_c),\qquad
\hat k=\mathrm{clip}\Big(\mathrm{round}\sum_c p_c,\ 1,\ 5\Big).
$$

Số tham số được train: **839,856**.

## F. Huấn luyện

### F.1 Hàm mất mát

$$
\mathcal L=\mathcal L_{\text{BCE}}+\mathcal L_{\text{attr}} .
$$

$$
\mathcal L_{\text{BCE}}=\text{trung bình trên batch và }K\text{ của }\ -\big[y_c\log p_c+(1-y_c)\log(1-p_c)\big],
$$

$$
\mathcal L_{\text{attr}}=\frac{1}{\#\text{đỉnh}}\sum_{n}\Big(-\sum_{j=1}^{K+1}q_{nj}\log A_{nj}\Big).
$$

Nhãn mềm $q_n$:
- hỗn hợp in-silico có phần chia thật: $q_{nc}$ = phần chiều cao của đỉnh do donor $c$ tạo ra, phần còn lại vào nền;
- trường hợp khác: $q_{nc}\propto\varphi_c\cdot\mathrm{CN}_c(\ell_n,\alpha_n)$ ($\varphi_c$ tỉ lệ góp, CN số bản sao alen);
- không người góp nào mang alen đó: toàn bộ vào nền.

Không có số hạng đếm, không có trọng số bất định.

### F.2 Che đỉnh

Đỉnh "private" là đỉnh đúng một donor trong panel mang. Các đỉnh còn lại bị bỏ ngẫu nhiên với xác suất 0.15; đỉnh private
không bao giờ bị bỏ. Nếu còn dưới 8 đỉnh thì giữ nguyên profile.

### F.3 Tối ưu và chọn checkpoint

AdamW, learning rate $6\times10^{-4}$, weight decay $10^{-4}$, batch 256, 150 epoch, clip gradient norm 1.
Learning rate giảm một nửa khi điểm chọn không tăng sau 5 epoch (tối thiểu $10^{-6}$).

Điểm chọn trên validation: với $k$ thật, lấy $k$ donor có $p_c$ cao nhất, tính recall từng mẫu, trung bình theo từng NoC
rồi trung bình trên các NoC. (Nếu sau epoch 30 mô hình sụp thì dừng.)

## G. Decode layer (`decode_layer.py`)

Không có trọng số huấn luyện. Mọi tham số chọn trên validation. $\lambda_c=\mathrm{logit}(p_c)$.

### G.1 D1: phạt

Đóng góp của đỉnh $t$ vào donor $c$: $g_{ct}=\partial z_c/\partial w_t$, với $w_t=1$ nhân vào đầu ra của lớp chiếu vào.

$$
u_c=\frac{\max_t g_{ct}^+}{\sum_t g_{ct}^+},\qquad t^*=\arg\max_t g_{ct}^+ .
$$

Khi $u_c\ge u_{\min}$, đỉnh $t^*$ là neo. Nếu neo không phải alen của $c$ thì $\pi_c=0$. Ngược lại, trừ các "major"
($p>0.5$) và stutter của chúng khỏi profile, suy mức của $c$ từ neo, rồi

$$
\pi_c=1-\frac{\sum_{r}P_{\text{pres}}(r)\,\mathbf 1[\text{alen }r\text{ vắng}]}{\sum_r P_{\text{pres}}(r)}
$$

trên các alen còn lại $r$ của $c$; $P_{\text{pres}}$ là đường cong có mặt theo chiều cao kỳ vọng, khớp logistic trên
profile đơn nguồn. Một alen "đứng" khi cao hơn 10 RFU.

$$
\lambda_c\leftarrow\lambda_c-a\,u_c\,(1-\pi_c)\,\mathbf 1[u_c\ge u_{\min}].
$$

### G.2 D2: thưởng

- $\mathrm{cov}_c$: tỉ lệ alen của $c$ đang đứng; $q$: trung vị cov của các donor không phải major;
  $f^{(1)}_c=\mathrm{clip}\big((\mathrm{cov}_c-q)/(1-q),0,1\big)$.
- $f^{(2)}_c$: tỉ lệ góp của $c$ trong fit NNLS chung với các major (theo phần chiều cao mỗi marker, đã trừ stutter), chia
  cho major nhỏ nhất, cắt về $[0,1]$.
- $f^{(3)}_c=p_c/\max p$, lấy max trên các donor có $f^{(2)}\ge f_{2,\min}$.

$$
\lambda_c\leftarrow\lambda_c+b\,\max(f^{(1)}_c,0.05)\,f^{(2)}_c\,f^{(3)}_c\,\mathbf 1[f^{(2)}_c\ge f_{2,\min}],\qquad
\hat k_0=\mathrm{clip}\Big(\mathrm{round}\sum_c\sigma(\lambda_c),1,5\Big).
$$

### G.3 Thứ tự donor và D3: bỏ

Chọn tham lam tối đa 6 donor. Lượt đầu theo điểm xếp hạng $R_c$; các lượt sau theo $R_c+1.5\,\mathrm{gain}_c$, với
$\mathrm{gain}_c$ = tổng chiều cao (chia trung vị của profile) của các alen $c$ giải thích thêm, chia số alen của $c$.

$$
R_c=z(z_c)+\alpha\,z(\log\varphi^{\text{EM}}_c),
$$

$z(\cdot)$ là chuẩn hoá z trong một profile, $\varphi^{\text{EM}}$ là tỉ lệ góp ước lượng bằng EM trên chiều cao và kiểu
gen (`phi_rerank.py`), không dùng mạng.

D3: nếu $\hat k_0\ge2$ và gain của donor thứ $\hat k_0$ không quá $t$ thì $\hat k=\hat k_0-1$, ngược lại $\hat k=\hat k_0$.
Tập dự đoán là $\hat k$ donor đầu.

**Lưu ý về số trong bài:** số đếm và bảng ablation của decode layer tính với $\alpha=0$ (không xếp hạng lại bằng EM).
Code mặc định chọn $\alpha$ trên validation.

### G.4 Thứ tự chọn tham số

1. $\alpha$: exact set tại $k$ thật trên hỗn hợp validation.
2. $t$: exact set trên validation, đếm bằng $\sum p$ chưa hiệu chỉnh.
3. $(u_{\min},a,f_{2,\min},b)$: macro exact set của NoC 2–5 trên validation, lưới
   $u_{\min}\in\{.05,.075,.1,.15\}$, $a\in\{8,16,32,64\}$, $f_{2,\min}\in\{.1,.3,.5,.9\}$, $b\in\{16,32,64,128\}$.

## H. Điểm ngoài danh sách (open-set)

Sáu đặc trưng, mỗi cái lớn hơn khi có người ngoài panel: tỉ phần chiều cao mà đầu quy gán cho vào nền; tỉ phần chiều cao
ở alen không donor nào trong panel mang; chiều cao alen mà tập đã decode không giải thích được; $\sum_c p_c$; $p$ lớn thứ
6; $-\log$ của $p$ lớn thứ $k$ (với $k=\mathrm{round}\sum p$).

$$
\text{score}=\sum_{j=1}^{6}\max\!\Big(\frac{x_j-\mu_j}{\sigma_j},\,0\Big),
$$

$\mu_j,\sigma_j$ trên validation; gắn cờ khi score vượt phân vị 95 của validation. Không dùng mẫu open để học hay chọn.

## I. Luật stutter dùng trong decode (`gen_law.py`)

Chụp lại từ generator của fold: với mỗi offset, $\log(\text{tỉ lệ phát}\times\text{tỉ số})$ theo từng alen mẹ; offset
theo alen được áp ở thang logit cho tỉ lệ phát; có hệ số tăng ở lượng khuôn thấp. `stutter_of` trả chiều cao stutter kỳ
vọng từ một vectơ chiều cao alen.
