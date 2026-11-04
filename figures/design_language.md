# Design language cho figure của paper (FSI:G)

Bản 1, 04/11/2026. Viết cho người hoặc AI vẽ figure sau này: đọc file này rồi vẽ, không cần khảo sát lại.
Tạp chí đích: **Forensic Science International: Genetics** (FSI:G, Elsevier). Hình phương pháp vẽ bằng draw.io
(`figures/arch/*.drawio`), hình kết quả vẽ bằng matplotlib (`figures/data/`). Cả hai dùng chung token ở mục 4.

Thứ tự đọc: mục 4 (token) và mục 5 (mức chi tiết) là luật; mục 6 là nội dung từng hình; mục 7 là cách làm trong
draw.io; mục 8 là checklist. Mục 1–3 giải thích vì sao luật như vậy.

---

## 1. Corpus khảo sát (chỉ FSI:G)

Hình tải từ CDN của Elsevier (`https://ars.els-cdn.com/content/image/1-s2.0-<PII>-gr<N>.jpg`). ScienceDirect và
fsigenetics.com chặn bằng CAPTCHA, nên không đọc được caption online. Caption của PACE, PROVEDIt, Slooten và deepNoC
lấy từ PDF trong máy. Bản sao hình và contact sheet nằm ở scratchpad của phiên này; không commit vì là hình có bản quyền.

| Mã | Bài (FSI:G) | DOI | Hình phương pháp | Hình kết quả |
|---|---|---|---|---|
| deepNoC | Taylor & Humphries 2026, deepNoC | 10.1016/j.fsigen.2026.103434 | 1: kiến trúc dạng cột layer xanh nhạt, chú giải inputs/outputs/NN layer | 8: boxplot theo NoC, đường cong train, learning curve, xác suất từng mẫu xếp theo NoC thật, giải thích chồng lên EPG |
| NonPar | Non-parametric simulation of mixtures from one-person traces, 2026 | 10.1016/j.fsigen.2026.103508 | 1 (gr3): peak tam giác tô **xếp chồng theo màu người đóng góp**, ô vuông + mũi tên, khung nền đào | 11: facet theo NoC × xử lý, CDF LR, scatter real–sim, bar theo marker |
| Kruijver | Decision trees for NoC, 2021 | 10.1016/j.fsigen.2020.102407 | cây quyết định, EPG có ô allele | boxplot accuracy theo cỡ tập train |
| Benschop | RFC19, automated NoC by ML, 2019 | 10.1016/j.fsigen.2019.102150 | EPG chú thích đặc trưng | confusion matrix (True × Predicted NOC, xanh một màu), bar xác suất từng mẫu xếp theo NoC thật (xám + gạch chéo) |
| Valtl | Developmental validation tests for NoC platforms (NOCIt, NN), 2021 | 10.1016/j.fsigen.2021.102556 | 1: sơ đồ mạng bằng hộp đơn giản | APP theo NoC thật, histogram, scatter MAC |
| NOCIt | Swaminathan et al. 2015 | 10.1016/j.fsigen.2014.11.010 | 1 (gr6): flowchart 5 hộp | bar accuracy theo NoC và thời gian nạp |
| PACE | Marciano & Adelman 2017 | 10.1016/j.fsigen.2016.11.006 | — | learning curve có dải SD, bar accuracy theo NoC |
| PROVEDIt | Alfonse et al. 2018 | (PDF trong máy) | — | density theo NoC × kit × số chu kỳ, pie |
| ANN-EPG | Taylor et al. 2017, ANN identifies alleles | 10.1016/j.fsigen.2017.07.002 | sơ đồ neuron cổ điển; dải màu dye làm input | EPG tô nền theo lớp, heatmap |
| MHCNN | Taylor et al. 2022, multi-head CNN | 10.1016/j.fsigen.2021.102605 | sơ đồ CNN, đầu ra theo lớp | EPG tô nền theo lớp |
| ANN+PG | Taylor & Buckleton 2023 | 10.1016/j.fsigen.2022.102787 | 1 peak minh hoạ + bảng genotype (text) | phân bố, đường cong |
| Volgin | NN for STR typing, 2021 | 10.1016/j.fsigen.2021.102591 | 1: quy trình với người đọc (icon người) | scatter, density |
| XAI | XAI for allele identification, 2025 | 10.1016/j.fsigen.2025.103289 | — | learning curve, confusion matrix, ROC |
| DNANet | Making AI accessible for forensic DNA profile analysis, 2026 | PII S1872497325001255 | U-Net dạng khối, có shape | EPG + dải dự đoán, Bland–Altman |
| ML review | Barash et al. 2024 | 10.1016/j.fsigen.2023.102994 | taxonomy, minh hoạ | — |
| MH-sim | Simulated microhaplotype data + ML, 2024 | 10.1016/j.fsigen.2024.103008 | — | stacked bar, heatmap lưới |
| EFM | EuroForMix, Bleka et al. 2016 | 10.1016/j.fsigen.2015.11.008 | EPG peak tam giác có nhãn allele | PP-plot, ảnh chụp GUI |
| VI | Variational inference for deconvolution, 2023 | 10.1016/j.fsigen.2023.102890 | Venn, cartoon VI/SVGD | boxplot, beeswarm |

Ngoài ra có PDF trong máy (`~/Downloads`): hai bài của Slooten (2019, 2022; chỉ có hình kết quả) và preprint deepNoC
(`figures/arch/ref/2412.09803v1.pdf`, kèm `Figure1–6.pptx`).

## 2. Kết quả khảo sát

### 2.1 Bài FSI:G nhấn vào bài toán và kiểm định, không vào kiến trúc
- Mỗi bài chỉ có **0–2 hình phương pháp**. Phần lớn hình là kết quả: chia theo NoC, confusion matrix, xác suất
  từng mẫu, learning curve, so với MAC/NOCIt/PG, so real với mô phỏng.
- Hình phương pháp vẽ ở **mức thao tác mà người làm pháp y nhận ra được**: peak, allele, locus, người đóng góp,
  quy trình đọc hồ sơ. Kiến trúc mạng vẽ tối đa tới mức khối/layer (deepNoC, Valtl, DNANet). Không bài nào vẽ cơ chế
  attention, phương trình trong hộp hay đường loss.
- Hình phương pháp gần ta nhất về nội dung là **NonPar gr3**, vì nó cũng dựng hỗn hợp từ hồ sơ một người. Hình này
  không có thuật ngữ ML: chỉ có peak tam giác tô màu theo người đóng góp, mũi tên "origin → target", và khung nền màu
  nhạt cho mỗi trường hợp.

### 2.2 Quy ước thị giác lặp lại
| Quy ước | Thấy ở | Áp dụng |
|---|---|---|
| Nhãn panel **chữ in hoa đậm A, B, C** ở góc trên trái | deepNoC, Benschop, Valtl, PROVEDIt, XAI, DNANet, ANN+PG | Bắt buộc. Hình cũ dùng a, b (kiểu Nature) → đổi |
| Nền trắng, nét đen, màu chỉ để **mã hoá loại** (NoC, người, lớp peak) | gần như mọi bài | Bắt buộc |
| Peak vẽ **tam giác**, nhãn allele đặt **dưới**, thường trong ô nhỏ (kiểu GeneMapper) | NonPar, EFM, ANN+PG, Kruijver, Volgin | Bắt buộc cho mọi EPG minh hoạ |
| Peak **tô xếp chồng** theo phần của từng người | NonPar | Dùng để vẽ nhãn per-peak và phép cộng hỗn hợp |
| Thanh tên locus phía trên trục | Kruijver, ANN+PG, deepNoC gr8 | Dùng khi vẽ nhiều locus |
| Icon người, tô màu theo vai | Volgin | Dùng cho donor, người ngoài panel, drop-in |
| Kiến trúc mạng: khối chữ nhật màu xanh nhạt, có chú giải 3 loại | deepNoC gr1, DNANet gr2 | Khối mạng = xanh nhạt |
| Kết quả chia theo NoC thật trên trục x hoặc theo facet | mọi bài NoC | Bắt buộc cho hình kết quả |
| Confusion matrix True NOC × Predicted NOC, một tông màu, ghi số đếm trong ô | Benschop, XAI | Dùng cho đếm |
| Xác suất từng mẫu xếp theo NoC thật (stacked bar) | Benschop gr2, deepNoC gr6, Valtl gr3 | Dùng ở Results |
| Tiêu đề chỉ ở caption, không vẽ trên hình (có thể có tiêu đề facet) | Guide for Authors; đa số bài | Bắt buộc |

### 2.3 Lỗi cần tránh (thấy trong corpus)
- Bảng màu cầu vồng/neon (ANN-EPG gr5, MHCNN gr7) hoặc gradient bóng (NOCIt gr6): khó đọc khi in, không thân
  thiện với người mù màu.
- Chữ quá nhỏ khi thu về cỡ cột (DNANet gr2, MHCNN gr4).
- Ảnh chụp GUI, clip-art (EFM gr2, ML review gr3/gr6).

### 2.4 Chẩn đoán bộ hình cũ (`figures/arch`, 12/10/2026)
- **Lỗi thời về nội dung.** Hình cũ còn CoSA, Sinkhorn, gate head tách riêng có nhiễu Gumbel, ASL, w_gate 0,05 và bước
  ④ Drop. N0 = n0b không còn các thứ này (`paper/OUTLINE_METHOD_FIRST.md` §1–2): slot tự do cho mỗi donor, slot
  attention softmax, một logit cho mỗi donor là xác suất có mặt, NoC = Σσ(z_c), BCE, decode D1–D3 + điểm open.
- **Lệch ngôn ngữ.** Hình cũ dùng nhãn a/b chữ thường, khung module viền đứt màu, hộp loss đỏ, kí hiệu ML (ISAB++,
  GSANet, CoSA, ℝ^(N×128)) làm nhãn chính, EPG tô màu dye cầu vồng. Kiểu này hợp với NeurIPS/Nature, không hợp FSI:G.
- **Thứ tự lệch với outline.** Outline bản 4 xếp Fig. 1 bài toán + tổng quan, Fig. 2 generator, Fig. 3 mạng, Fig. 4
  decode. Bộ cũ xếp encoder/decoder trước, generator sau.

## 3. Luật cứng của FSI:G / Elsevier

Nguồn: FSI:G Guide for Authors và Elsevier Artwork instructions (tóm tắt trong `figures/arch/journal_standards.md`,
đọc 12/10/2026; kiểm lại phần font và độ dày nét ngày 04/11/2026).

1. Mỗi hình một file `Figure_1.pdf`, `Figure_2.pdf`…, đánh số theo thứ tự xuất hiện. Hình phụ lục là Fig. A.1.
2. Hình vector nộp **PDF hoặc EPS, nhúng font**. Ảnh bitmap ≥ 300 dpi, line art bitmap ≥ 1000 dpi.
3. Chiều rộng in: **90 mm** (1 cột), **140 mm** (1,5 cột), **190 mm** (2 cột).
4. Chữ ở cỡ in **7 pt**, chỉ số trên/dưới **≥ 6 pt**. Font: Arial/Helvetica, Times, Symbol, Courier.
5. Nét **0,10–1,5 pt**. Ta dùng tối thiểu 0,5 pt cho nét chính để in rõ.
6. Tiêu đề hình nằm trong caption, **không vẽ trên hình**. Caption giải thích mọi kí hiệu và chữ viết tắt.
7. Không gộp nhiều hình không liên quan vào một file, trừ khi các panel dùng để so sánh với nhau.
8. Màu phải đọc được với người mù màu.
9. Graphical abstract nên có (file riêng). Dùng bản rút gọn của Fig. 1.

## 4. Token thiết kế

### 4.1 Kích thước (quy theo bề rộng nội dung, không phụ thuộc cách draw.io scale)
Cỡ chữ khi in = `font_px × W_in_pt / W_px`, trong đó `W_in_pt` = 539 (190 mm), 397 (140 mm) hoặc 255 (90 mm).
Đã đo: draw.io export PDF ở khoảng 0,70 pt/px, nhưng Elsevier co hình về đúng bề rộng cột, nên chỉ tỉ lệ trên là
quan trọng.

| Bề rộng in | Bề rộng nội dung draw.io (W_px) | Chữ thường | Nhãn phụ, chỉ số | Tiêu đề panel | Nhãn panel A/B |
|---|---|---|---|---|---|
| 190 mm (mặc định, Fig. 1–4) | **770 px** | 10,5 px (7,3 pt) | 10,5 px xám; chỉ số trên/dưới 9 px (6,3 pt) | 11 px đậm | 13 px đậm (9 pt) |
| 140 mm (Fig. A.1) | **567 px** | 10,5 px | như trên | 11 px đậm | 13 px đậm |
| 90 mm | **364 px** | 10,5 px | như trên | 11 px đậm | 13 px đậm |

Chiều cao tối đa 230 mm (trang FSI:G). Nên giữ tỉ lệ ngang:dọc ≥ 1,6 cho hình 2 cột.
**Mọi chữ ≥ 10,5 px; chỉ số trên/dưới là chữ duy nhất được 9 px.** 10 px chỉ ra đúng 7,0 pt, và fitz đo được 6,9 pt
do làm tròn metric, nên dùng 10,5 px để có biên an toàn. Không kéo dãn hình sau khi vẽ: vẽ đúng W_px ngay từ đầu.
Không ô nào được vượt ra ngoài [0, W_px]. Nếu vượt, `--crop` sẽ nới trang, Elsevier co hình lại và chữ nhỏ đi.

### 4.2 Font
- **Arial** cho mọi chữ (`fontFamily=Arial`), viết sentence case ("Peak tokens", không viết "Peak Tokens").
- Biến viết nghiêng, chỉ số viết thẳng: `<i>z</i><sub>c</sub>`, `<i>p</i><sub>c</sub>`, <i>k̂</i>. Dùng dấu trừ Unicode
  (−), dấu nhân (×), ≥.
- Tối đa 3 cỡ chữ trong một hình (10,5 / 11 đậm / 13 đậm), cộng 9 px cho chỉ số. Chữ phụ cùng cỡ chữ chính, chỉ
  khác màu xám `#4D4D4D`. Chỉ số `<sub>` phải ghi rõ cỡ 9 px, vì mặc định trình duyệt cho ra dưới 6 pt.

### 4.3 Màu
Mỗi màu gắn với **một vai trò**, giữ nguyên trên mọi hình kể cả hình kết quả. Bảng người đóng góp là Okabe–Ito
(an toàn với người mù màu).

| Vai trò | Fill | Stroke/chữ | Ghi chú |
|---|---|---|---|
| Mực (nét, chữ, mũi tên) | — | `#000000` | chữ phụ `#4D4D4D` |
| Đối tượng dữ liệu (hồ sơ, bảng, panel tham chiếu) | `#FFFFFF` | `#000000` | |
| **Khối có trọng số học** (mạng) | `#DCEAF7` | `#2F5D8A` | theo deepNoC "NN layer" |
| **Luật cố định / không có trọng số học** (generator, decode) | `#FBE3C8` | `#A65E1F` | theo khung nền đào của NonPar |
| Khung panel (nếu cần) | `#F5F5F5` hoặc không fill | `#BFBFBF` | nét liền mảnh, bo góc nhỏ |
| Người đóng góp 1 | `#0072B2` | | xanh dương |
| Người đóng góp 2 | `#E69F00` | | cam |
| Người đóng góp 3 | `#009E73` | | xanh lục ngả lam |
| Người đóng góp 4 | `#CC79A7` | | tím hồng |
| Người đóng góp 5 | `#56B4E9` | | xanh da trời |
| Người ngoài panel / chưa biết | `#999999` | | icon xám + "?" |
| Artefact và nền (stutter, nhiễu, pull-up, drop-in) | `#BFBFBF` | | xám nhạt; drop-in vẽ là **một người** màu xám |
| Bị loại / bị hạ / decoy | — | `#D55E00` | đỏ cam Okabe–Ito; chỉ dùng để đánh dấu, không tô khối |
| Real vs sinh (hình kết quả) | real `#000000` | sinh `#0072B2` | real luôn đen, sinh luôn xanh |
| Thang tuần tự (confusion matrix, heatmap) | trắng → `#0072B2` | | một tông, có số trong ô |

Không dùng màu dye (6-FAM/VIC/NED/TAZ/SID) cho EPG minh hoạ: chúng trùng với màu người đóng góp. EPG minh hoạ vẽ
trục đen, peak tô theo người. Chỉ dùng màu dye khi đúng là vẽ kênh màu.

### 4.4 Nét và mũi tên
| Loại | Style | Nghĩa |
|---|---|---|
| Luồng dữ liệu | liền, `#000000`, 1 px, mũi tên `block` đặc, cỡ 5 | dữ liệu đi qua lúc suy luận |
| Chỉ khi train | đứt `4 3`, `#4D4D4D`, 1 px | giám sát, dữ liệu train, nhãn |
| Tra cứu panel | chấm `1 2`, `#4D4D4D`, 1 px | đọc panel tham chiếu hoặc luật đã hiệu chuẩn |

Một hình dùng **tối đa 3 loại nét**, và có chú giải nếu dùng nhiều hơn một loại. Mũi tên đi ngang trái → phải trước,
rồi trên → dưới. Đường gấp khúc vuông góc (`edgeStyle=orthogonalEdgeStyle`), không dùng đường cong. Không để hai
mũi tên cắt nhau.

### 4.5 Hình khối và glyph
| Glyph | Cách vẽ |
|---|---|
| Khối xử lý | chữ nhật bo góc nhỏ (`rounded=1;arcSize=8`), nét 1 px. Dòng 1 là **chức năng bằng lời thường**, dòng 2 tuỳ chọn là tên kỹ thuật (xám), ví dụ "Encode peak sets / ISAB ×2" |
| Peak | tam giác cân (`triangle;direction=north`), đáy nằm trên baseline. Peak của nhiều người là các tam giác cùng đáy **chồng nhau**, phần trên là người góp ít hơn (như NonPar) |
| Nhãn allele | ô nhỏ có chữ, viền `#4D4D4D`, đặt dưới peak (kiểu GeneMapper) |
| Locus | baseline đen + thanh tên locus xám nhạt `#E6E6E6` phía trên |
| Người | icon người đơn giản (hình tròn + thân bo), tô màu người; ngoài panel tô xám + "?" |
| Panel tham chiếu | bảng nhỏ donor × locus ghi genotype ("14,15"), 3–4 hàng + "⋮" |
| Slot của donor | hình tròn nhỏ, viền màu người, fill theo xác suất có mặt (đặc = có mặt, rỗng = vắng) |
| Tập peak / token | dãy ô vuông nhỏ (8 px), xám nhạt; ô của tập riêng/chung phân biệt bằng fill trắng/xám, không bằng màu mới |
| Kho dữ liệu | không dùng hình trụ; dùng chồng 2–3 hồ sơ lệch nhau ("×50,000") |

### 4.6 Nhãn panel, tiêu đề, chú giải
- Nhãn panel: **A, B, C…** Arial 13 px đậm, góc trên trái, ngoài khung panel 2–4 px. Caption gọi là "(A)".
- Tiêu đề panel (tuỳ chọn): 11 px đậm, trái, ngay cạnh nhãn panel. Ngắn, là danh từ ("Tube conditions").
- Không có tiêu đề hình trên hình.
- Chú giải nét/màu: một hàng không viền ở góc ít chật nhất, chữ xám.
- Ghi chú phạm vi dữ liệu (ví dụ "no real mixture") viết nghiêng xám, đặt cạnh đúng đối tượng nó nói tới.

## 5. Mức chi tiết

| Trên hình | Ở caption / text / Appendix |
|---|---|
| Đối tượng pháp y: peak, allele, locus, donor, panel, hồ sơ đơn nguồn, hỗn hợp | Siêu tham số (m = 32, 4 head, lr…) |
| Mỗi bước là một hành động có tên bằng lời thường | Shape tensor (ℝ^(N×128)) — **không bao giờ vẽ** |
| Tên kỹ thuật ở dòng phụ, mỗi tên **một lần** | Phương trình đầy đủ (Appendix A) |
| Đúng **một** quan hệ định nghĩa nếu nó là đóng góp: NoC = Σ<sub>c</sub> <i>p</i><sub>c</sub> | Hàm loss và trọng số loss |
| Ranh giới dữ liệu: cái gì chỉ dùng lúc train, cái gì fit trên NOC1 | Số liệu kết quả |
| Một ví dụ cụ thể nhỏ (một locus, 3 người) cho mỗi cơ chế mới | Danh sách 8 luật tăng thêm (bảng), lưới tham số decode |

Phép thử: một nhà di truyền học pháp y không biết ML, chỉ đọc hình và caption, phải nói lại được (1) đầu vào là gì,
(2) cái gì được học, cái gì là luật cố định, (3) đầu ra là gì.

Ngân sách: tối đa 4 hình phương pháp trong main text (Fig. 1–4). Hiệu chuẩn chuyển sang Fig. A.1. Mỗi hình ≤ 5 panel,
≤ 60 chữ trên hình (không kể nhãn allele).

## 6. Nội dung từng hình (theo N0 = n0b, outline bản 4)

Tên file: `figures/arch/Figure_<n>_<slug>.drawio` → `figures/arch/pdf/Figure_<n>.pdf`. Bộ cũ cất ở
`figures/arch/_old_2026-10-12/`.

**Fig. 1 — Problem and overview (190 mm).**
- (A) Bài toán: một locus của hỗn hợp (peak chồng 3 màu, có peak artefact xám) và panel tham chiếu → ba câu hỏi:
  *how many?*, *who?*, *anyone outside the panel?*
- (B) Luồng xử lý: hồ sơ đơn nguồn của các donor trong panel → generator (luật cố định, fit trên NOC1) → hỗn hợp
  in-silico + nhãn per-peak (nét đứt: chỉ khi train) → mạng đánh chỉ số theo donor (xanh) → xác suất có mặt
  <i>p</i><sub>c</sub> của từng donor có tên, NoC = Σ <i>p</i><sub>c</sub> → decode (đào, không có trọng số học) →
  <i>k̂</i>, tập donor, cờ người ngoài panel.
- Ghi chú phạm vi: "no real mixture used for training or tuning".

**Fig. 2 — Mixture generator (190 mm).**
- (A) Điều kiện ống: số người, tỷ lệ, tổng template, thời gian nạp, xử lý và Q; lấy từ lưới thiết kế PROVEDIt.
- (B) Từng người: hồ sơ đơn nguồn thật của chính donor → chiều cao trên một bản sao → đếm bản sao (allele đứng khi
  ≥ 1 bản sao, có suy giảm theo Q) → phần allele của người đó.
- (C) Hồ sơ cộng: cộng các người (peak chồng màu) → stutter phát từ cha đã cộng → nền nhiễu → **drop-in là một người**
  (icon xám, vài peak mờ) → **bộ lọc pull-up của phần mềm phân tích** → ngưỡng phân tích.
- (D) Nhãn: tập donor, NoC, phần của từng donor trong từng peak (chính là peak chồng màu; artefact thuộc người góp vào
  peak cha của nó).
- (E) Twin test: hỗn hợp thật ↔ twin sinh từ đặc tả của chính mẫu đó; so với hai lần nạp thật của cùng sản phẩm PCR,
  dùng làm trần.

**Fig. 3 — Donor-indexed network (190 mm hoặc 140 mm).**
- (A) Peak thành token: 8 trường bằng lời thường (locus, allele, height, heterozygote balance, back-stutter ratio,
  rank in locus, peaks at locus, height / max height). Token không chứa thông tin panel.
- (B) Tra panel: số donor trong panel mang allele đó: 0 → bỏ, 1 → tập riêng, ≥ 2 → tập chung. Mỗi tập qua cùng một
  encoder tập hợp (dòng phụ: "ISAB ×2, sigmoid attention to inducing points"), cộng lại.
- (C) Attribution: mỗi peak chia cho 45 donor + nền. Nét đứt: giám sát bằng nhãn per-peak lúc train.
- (D) Một slot cho mỗi donor trong panel; slot nhận dẫn hướng từ attribution, rồi qua 3 vòng slot attention
  (softmax). Mỗi slot cho một logit <i>z</i><sub>c</sub>, <i>p</i><sub>c</sub> = σ(<i>z</i><sub>c</sub>);
  NoC = Σ <i>p</i><sub>c</sub> (nét đứt: giám sát bằng NoC thật lúc train).

**Fig. 4 — Training-free decoding (190 mm hoặc 140 mm).**
- (A) Đầu vào: <i>p</i><sub>c</sub>, gradient × input trên từng peak, attribution, chiều cao peak, panel, các luật đo
  trên hồ sơ đơn nguồn.
- (B) D1, sửa xác suất: ví dụ một decoy có một peak gánh gần hết xác suất (gradient × input) trong khi các allele
  khác của người đó không đứng được theo luật → hạ xuống (đánh dấu `#D55E00`). Ngược lại, người khớp chung với các
  major thì được nâng. Rồi <i>k̂</i> = round(Σ <i>p′</i><sub>c</sub>).
- (C) D2, xếp hạng: logit gộp với tỷ lệ hỗn hợp ước lượng bằng EM. D3, chọn tập: lần lượt thêm donor giải thích được
  nhiều chiều cao mới nhất cho tới khi đủ <i>k̂</i>.
- (D) Điểm open: các đặc trưng độ khớp với panel, chuẩn hoá trên val, chỉ tính phần lệch về phía open; gắn cờ khi
  vượt phân vị 95 của val.
- Ghi chú: "all parameters chosen on validation (real single-source + in-silico mixtures)".

**Fig. A.1 — Calibration (140 mm).** Luật gốc đo trực tiếp trên NOC1 → 8 luật tăng thêm, mỗi luật fit trên phần
chênh real − twin của NOC1, theo thứ tự cố định. Chỉ vẽ trình tự và nguyên tắc "chỉ tính phần tăng thêm"; tên từng
luật để trong Table A.1.

Hình kết quả (Fig. 5 trở đi) theo mục 2.2: trục x là NoC thật; real đen, sinh xanh; confusion matrix một tông; xác
suất từng mẫu xếp theo NoC thật. Dùng `figures/data/figS_fidelity_*.png` làm mẫu, nhưng sửa màu cho đúng mục 4.3.

## 7. Cách làm trong draw.io

- Mặc định trang: `pageWidth` = W_px của bề rộng đích (770 / 567 / 364), grid 5, `fontFamily=Arial` trên mọi cell,
  `fontSize=10.5`.
- Style mẫu (chép nguyên):
  - Khối mạng: `rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#DCEAF7;strokeColor=#2F5D8A;strokeWidth=1;fontFamily=Arial;fontSize=10.5;fontColor=#000000;`
  - Khối luật cố định: như trên với `fillColor=#FBE3C8;strokeColor=#A65E1F;`
  - Đối tượng dữ liệu: `rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;fontFamily=Arial;fontSize=10.5;`
  - Khung panel: `rounded=1;arcSize=3;html=1;fillColor=none;strokeColor=#BFBFBF;strokeWidth=1;`
  - Nhãn panel: `text;html=1;fontFamily=Arial;fontSize=13;fontStyle=1;align=left;verticalAlign=top;`
  - Chữ thường: `text;html=1;whiteSpace=wrap;fontFamily=Arial;fontSize=10.5;align=center;verticalAlign=middle;`
  - Chữ phụ: `text;html=1;whiteSpace=wrap;fontFamily=Arial;fontSize=10.5;fontColor=#4D4D4D;`
  - Luồng dữ liệu: `edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;strokeColor=#000000;strokeWidth=1;endArrow=block;endFill=1;endSize=5;`
  - Chỉ khi train: thêm `dashed=1;dashPattern=4 3;strokeColor=#4D4D4D;`
  - Tra cứu: thêm `dashed=1;dashPattern=1 2;strokeColor=#4D4D4D;`
  - Peak: `triangle;direction=north;html=1;strokeColor=none;fillColor=<màu người>;` (rộng 10–14 px)
- Bộ dựng: `figures/arch/build_figures.py` sinh các file `.drawio` từ token ở trên. Sửa nhỏ thì sửa thẳng trong
  draw.io; sửa lớn hoặc đổi token thì sửa script rồi sinh lại, để mọi hình vẫn chung một ngôn ngữ.
- Export: `draw.io.exe --export --format pdf --crop --embed-svg-fonts true --output pdf/Figure_<n>.pdf Figure_<n>_<slug>.drawio`
  rồi chạy `python figures/arch/check_figures.py` (kiểm font nhúng và cỡ chữ in ≥ 7 pt / ≥ 6 pt).

## 8. Checklist trước khi nộp

- [ ] Nhãn panel là A, B, C; trên hình không có tiêu đề hình.
- [ ] Mọi chữ ≥ 7 pt khi in, chỉ số ≥ 6 pt (chạy `check_figures.py`); font nhúng trong PDF.
- [ ] Màu đúng vai trò ở mục 4.3; ảnh chuyển sang thang xám vẫn đọc được; không có cặp đỏ–lục.
- [ ] Khối học = xanh, khối luật = đào, ở mọi hình.
- [ ] Không có shape tensor, không có siêu tham số, không có hộp loss.
- [ ] Mỗi tên kỹ thuật xuất hiện một lần, ở dòng phụ.
- [ ] Nét đứt (chỉ khi train) có chú giải; ranh giới "no real mixture" ghi đúng chỗ.
- [ ] Nội dung khớp N0 (outline §1–2) và `decode_layer.py`; caption giải thích mọi kí hiệu.
- [ ] File `Figure_<n>.pdf`, đánh số đúng thứ tự gọi trong bài.
