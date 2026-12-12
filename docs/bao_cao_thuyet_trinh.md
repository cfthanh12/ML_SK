# Báo cáo thuyết trình

## Dự đoán điểm sức khỏe tinh thần của sinh viên từ thói quen sử dụng mạng xã hội

**Đồ án học máy — phiên bản 1.2.0**

Thời lượng gợi ý: 10–12 phút, chia làm 4 phần: phát biểu bài toán, giới thiệu dữ liệu, thử nghiệm, kết luận.

> Ghi chú khi đọc: các con số trong bài đều lấy từ `reports/metrics.json` và `reports/experiments.json` của mô hình hiện tại. Tên biến giữ nguyên như trong dữ liệu để khớp với bảng, hình và API.

---

## Mở đầu (30 giây)

Kính thưa thầy/cô và các bạn. Hôm nay tôi trình bày đồ án dự đoán **điểm sức khỏe tinh thần** của sinh viên từ các thói quen số hằng ngày: dùng mạng xã hội bao nhiêu giờ, mở khóa điện thoại bao nhiêu lần, ngủ bao nhiêu, học bao nhiêu và vận động bao nhiêu.

Bài trình bày gồm bốn phần: thứ nhất là phát biểu bài toán, thứ hai là giới thiệu bộ dữ liệu, thứ ba là các thử nghiệm và kết quả, và cuối cùng là kết luận.

---

## 1. Phát biểu bài toán

### 1.1. Bối cảnh

Mạng xã hội đã trở thành một phần thường ngày trong đời sống sinh viên: học tập, giải trí, liên lạc và cả thời gian rảnh đều đi qua màn hình điện thoại. Câu hỏi đặt ra không phải là mạng xã hội tốt hay xấu, mà là **những thói quen số cụ thể đi kèm với mức điểm sức khỏe tinh thần như thế nào**.

Bộ dữ liệu của đồ án là một cuộc khảo sát **5.000 sinh viên**, ghi lại đồng thời thói quen sử dụng mạng xã hội, học tập, giấc ngủ, vận động và một điểm tự đánh giá về sức khỏe tinh thần trên thang 0–10. Điểm này nằm trong khoảng **3,6 đến 9,4**, trung bình **6,23**.

### 1.2. Mục tiêu và định nghĩa bài toán

Vì dữ liệu đã có sẵn nhãn, bài toán phù hợp để giải bằng **học có giám sát**. Đồ án chọn hướng **hồi quy** thay vì phân loại vì nhãn là một điểm liên tục: dự đoán một con số giữ lại được nhiều thông tin hơn là gán sinh viên vào ba bốn nhóm rời rạc, và cho phép đánh giá bằng sai số có đơn vị rõ ràng trên thang điểm gốc.

Cụ thể:

- **Đầu vào:** hồ sơ của một sinh viên gồm **12 biến**, trong đó có **6 biến số** và **6 biến phân loại**.
- **Đầu ra:** một số thực là điểm `Mental_Health_Score` trong khoảng **[0, 10]**, cao hơn là tốt hơn.
- **Yêu cầu triển khai:** mô hình phải chạy được sau một **REST API** và được một **ứng dụng giao diện** gọi tới.

| Nhóm biến | Các biến |
|---|---|
| Biến số | `Age`, `Avg_Daily_Usage_Hours`, `Daily_Unlocks`, `Study_Hours`, `Physical_Activity_Hours`, `Sleep_Hours_Per_Night` |
| Biến phân loại | `Gender`, `Country`, `Academic_Level`, `Most_Used_Platform`, `Purpose_Of_Use`, `Stress_Level` |
| Biến mục tiêu | `Mental_Health_Score` (0–10) |

### 1.3. Câu hỏi nghiên cứu

Bài trình bày xoay quanh ba câu hỏi:

1. Mô hình dự đoán điểm sức khỏe tinh thần tốt đến mức nào trên dữ liệu này, so với một baseline dự đoán bằng trung bình?
2. Biến nào đóng góp nhiều nhất vào khả năng dự đoán, và biến `Stress_Level` có thực sự cần thiết khi đã biết số giờ dùng mạng xã hội và số giờ ngủ?
3. Có thể đóng gói toàn bộ quy trình thành một hệ thống gồm notebook, REST API và giao diện demo, với kết quả tái lập được không?

### 1.4. Phạm vi và giới hạn

Cần nói rõ ngay từ đầu: đây là **bài tập học máy có kiểm chứng**, không phải công cụ chẩn đoán, sàng lọc hay tư vấn sức khỏe tinh thần.

- Dữ liệu chỉ gồm sinh viên **18–24 tuổi**.
- Mô hình chỉ mô tả **tương quan**, không chứng minh quan hệ nhân quả.
- Không đảm bảo dự đoán ngoài phân phối: quốc gia chưa từng xuất hiện, độ tuổi ngoài 18–24.
- Điểm số là **tự đánh giá** của người trả lời, không phải thang đo lâm sàng.
- R² cao trên dữ liệu khảo sát không đồng nghĩa mô hình dùng được trong thực tế.

---

## 2. Giới thiệu bộ dữ liệu

### 2.1. Nguồn và quy mô

Dữ liệu là bộ **Student Social Media & Mental Health Impact** công bố trên Kaggle.

- **5.000 dòng**, **13 cột**: 12 biến đầu vào và 1 biến mục tiêu.
- Không có giá trị thiếu.
- Trang dataset mô tả đây là dữ liệu hành vi của sinh viên nhằm khảo sát quan hệ giữa thói quen mạng xã hội và sức khỏe tinh thần, nhưng **không kèm mô tả chi tiết về phương pháp thu thập hay cách tạo điểm số**. Đây là một hạn chế của đồ án.

### 2.2. Các biến trong dữ liệu

| Biến | Kiểu | Miền giá trị | Ý nghĩa |
|---|---|---|---|
| `Age` | số nguyên | 18–24 | Tuổi sinh viên |
| `Gender` | phân loại | Female, Male | Giới tính |
| `Country` | phân loại | 111 giá trị | Quốc gia |
| `Academic_Level` | phân loại | High School, Undergraduate, Graduate | Bậc học |
| `Most_Used_Platform` | phân loại | 12 nền tảng | Nền tảng dùng nhiều nhất |
| `Purpose_Of_Use` | phân loại | Education, Entertainment, Networking, News | Mục đích sử dụng |
| `Avg_Daily_Usage_Hours` | số thực | 1,0–8,8 giờ | Giờ dùng mạng xã hội mỗi ngày |
| `Daily_Unlocks` | số nguyên | 62–273 lần | Số lần mở khóa điện thoại mỗi ngày |
| `Study_Hours` | số thực | 0,3–8,3 giờ | Giờ học mỗi ngày |
| `Physical_Activity_Hours` | số thực | −0,4–4,1 giờ | Giờ vận động mỗi ngày |
| `Sleep_Hours_Per_Night` | số thực | 3,6–9,9 giờ | Giờ ngủ mỗi đêm |
| `Stress_Level` | phân loại | Low, Medium, High, Very High | Mức căng thẳng tự khai |
| `Mental_Health_Score` | số thực | 3,6–9,4 | Điểm sức khỏe tinh thần tự đánh giá |

### 2.3. Chất lượng dữ liệu

Kiểm tra sơ bộ phát hiện bốn vấn đề, và cách xử lý đều tuân theo một nguyên tắc: **không sửa dữ liệu gốc**, mọi hiệu chỉnh diễn ra trong pipeline huấn luyện để có thể chạy lại từ CSV.

| Vấn đề | Số lượng | Cách xử lý |
|---|---|---|
| Dòng trùng hoàn toàn | 2 dòng | Giữ nguyên, không sửa CSV gốc |
| `Physical_Activity_Hours` âm | 10 giá trị | Chặn về 0 khi chuẩn bị dữ liệu huấn luyện |
| `Country` phân tán | 111 giá trị; 1.880 dòng là “Other” | One-Hot với `handle_unknown="ignore"` |
| Target không phủ 0–10 | thực tế 3,6–9,4 | API kẹp dự đoán về [0, 10] |

Đáng chú ý nhất là `Country`: có **111 quốc gia** nhưng **85 quốc gia có dưới 30 dòng**, và **Việt Nam chỉ có 5 dòng**. Đây là ví dụ rõ của dữ liệu không đại diện, nên kết quả cho sinh viên Việt Nam có độ tin cậy thấp.

### 2.4. Những phát hiện chính từ phân tích khám phá

**Thứ nhất, quan hệ giữa thói quen và điểm số rất mạnh và khá đều.** Khi gom theo nhóm giờ dùng mạng xã hội:

| Giờ dùng/ngày | Điểm trung bình |
|---|---|
| 0–2 giờ | 7,99 |
| 2–3 giờ | 7,98 |
| 3–4 giờ | 7,41 |
| 4–5 giờ | 6,49 |
| 5–6 giờ | 5,75 |
| 6–7 giờ | 4,98 |
| 7–9 giờ | 4,98 |

Điểm giảm gần như tuyến tính từ khoảng 8 giờ xuống 5 giờ, rồi **đi ngang từ 6 giờ trở lên**. Đây là lý do hồi quy tuyến tính sẽ kém hơn các mô hình cây: hệ số tương quan Pearson chỉ đo quan hệ tuyến tính, không thể hiện được đoạn đi ngang này.

![Điểm trung bình theo nhóm giờ dùng mạng xã hội](report/figures/10_usage_threshold.png)

**Thứ hai, giấc ngủ tương quan dương rõ rệt.** Nhóm ngủ từ 7 giờ trở lên có điểm trung bình **7,31**, còn nhóm ngủ dưới 7 giờ chỉ **5,44**.

**Thứ ba, `Stress_Level` vừa liên quan đến điểm số vừa liên quan đến thói quen.** Điểm trung bình giảm từ **7,84** ở mức Low xuống **5,05** ở mức Very High; đồng thời giờ dùng mạng xã hội trung bình tăng từ **2,78 giờ** lên **6,87 giờ**. Vì vậy tương quan không cho biết biến nào gây ra biến nào, và căng thẳng có thể mang phần lớn thông tin đã có trong giờ dùng.

**Thứ tư, nền tảng và quốc gia bị trùng nhau.** LINE có điểm trung bình cao nhất (8,02) nhưng chỉ có 50 dòng và **100% người dùng LINE đến từ Nhật Bản**. Tương tự, KakaoTalk chỉ có ở Hàn Quốc, WeChat chỉ ở Trung Quốc, VKontakte chỉ ở Nga. Vì vậy dữ liệu **không cho phép tách tác động của nền tảng khỏi tác động của quốc gia**.

> Nhận xét quan trọng: quan hệ mạnh và đều như vậy là dấu hiệu dữ liệu được tổng hợp hoặc mô phỏng theo một công thức. Vì thế R² cao ở phần sau là kết quả trên dữ liệu này, không phải bằng chứng cho quan hệ nhân quả ngoài đời thực.

---

## 3. Thử nghiệm

### 3.1. Giao thức đánh giá

Để kết quả đáng tin, đồ án dùng giao thức sau:

- Chia dữ liệu **80/20** với seed 42: **4.000 dòng huấn luyện**, **1.000 dòng holdout**.
- Holdout được tách ra trước và **chỉ mở đúng một lần để báo cáo**, không dùng để chọn mô hình.
- Chọn mô hình bằng **5-fold cross-validation** trên tập train, tiêu chí là RMSE trung bình thấp nhất.
- Toàn bộ tiền xử lý — One-Hot, chặn giá trị âm — được đặt **bên trong pipeline**, chỉ fit trên phần train của từng fold, nên không rò rỉ dữ liệu.

### 3.2. Các mô hình so sánh

Bốn ứng viên được chọn để bao phủ các mức độ linh hoạt khác nhau:

| Mô hình | Vai trò |
|---|---|
| Dummy (dự đoán bằng trung bình) | Baseline thấp nhất |
| Linear Regression | Kiểm tra quan hệ có gần tuyến tính không |
| Random Forest | Mô hình phi tuyến mạnh, ổn định |
| HistGradientBoosting | Boosting trên dữ liệu dạng bảng |

### 3.3. Kết quả cross-validation

| Mô hình | CV MAE | CV RMSE | CV R² |
|---|---|---|---|
| **Random Forest** | **0,2923 ± 0,0105** | **0,3932 ± 0,0134** | **0,9036 ± 0,0077** |
| HistGradientBoosting | 0,3162 ± 0,0093 | 0,4223 ± 0,0121 | 0,8888 ± 0,0079 |
| Linear Regression | 0,4730 ± 0,0111 | 0,6035 ± 0,0127 | 0,7732 ± 0,0104 |
| Dummy (baseline) | 1,0556 ± 0,0199 | 1,2690 ± 0,0248 | −0,0017 ± 0,0011 |

Random Forest đứng đầu với RMSE **0,3932**, thấp hơn HistGradientBoosting **0,029** và thấp hơn hồi quy tuyến tính **0,210**. Độ lệch chuẩn giữa các fold chỉ khoảng **3,4%** giá trị trung bình, cho thấy kết quả ổn định, không phụ thuộc vào một cách chia may mắn.

### 3.4. Kết quả trên tập holdout

Mô hình được chọn — Random Forest đã tinh chỉnh — đạt trên 1.000 dòng holdout:

| Chỉ số | Giá trị | Ý nghĩa |
|---|---|---|
| MAE | **0,2761** | Mỗi dự đoán lệch trung bình khoảng 0,28 điểm |
| RMSE | **0,3762** | Sai số bình phương trung bình, phạt nặng sai số lớn |
| R² | **0,9184** | Giải thích khoảng 92% phương sai điểm số |
| R² hiệu chỉnh | **0,9057** | Vẫn cao sau khi phạt 134 cột sau One-Hot |

Kết quả holdout tốt hơn CV một chút; chênh lệch này nằm trong dao động thông thường giữa các lần chia dữ liệu, không phải dấu hiệu rò rỉ.

### 3.5. Tinh chỉnh siêu tham số

Sau khi CV cho thấy Random Forest là họ mô hình tốt nhất, đồ án tinh chỉnh bằng `RandomizedSearchCV` với **12 tổ hợp**, chấm bằng 3-fold CV **chỉ trên tập train**.

Tổ hợp tốt nhất:

- `n_estimators = 200`
- `max_features = 0.5`
- `min_samples_leaf = 1`
- `max_depth = None`

Tinh chỉnh nâng R² holdout từ **0,9101** lên **0,9184**, đồng thời giảm thời gian huấn luyện từ khoảng **3,61 giây** xuống **1,76 giây**. Điều quan trọng là tập holdout **không tham gia** vào việc chọn tham số.

### 3.6. Biến nào quan trọng nhất?

Đồ án dùng **permutation importance**: xáo trộn ngẫu nhiên một biến trên holdout và đo mức tăng RMSE. Cách này đặt mọi biến về cùng một đơn vị và đọc được theo từng biến gốc.

| Biến | Mức tăng RMSE khi hoán vị |
|---|---|
| `Avg_Daily_Usage_Hours` | **0,5487** |
| `Sleep_Hours_Per_Night` | **0,3736** |
| `Country` | 0,2093 |
| `Daily_Unlocks` | 0,1598 |
| `Most_Used_Platform` | 0,0541 |
| `Study_Hours` | 0,0478 |
| `Age` | 0,0381 |
| `Physical_Activity_Hours` | 0,0287 |
| `Purpose_Of_Use` | 0,0264 |
| `Stress_Level` | 0,0243 |
| `Gender` | 0,0230 |
| `Academic_Level` | 0,0187 |

![Permutation importance trên tập holdout](report/figures/09_importance.png)

Hai biến đóng góp lớn nhất là **số giờ dùng mạng xã hội** và **số giờ ngủ**. `Country` đứng thứ ba nhưng cần thận trọng, vì **37,6% số dòng** nằm trong nhóm “Other”, nên mức ảnh hưởng này có thể phản ánh cách gộp dữ liệu chứ không phải khác biệt thực sự giữa các quốc gia.

### 3.7. Ablation: bỏ `Stress_Level` có sao không?

| Biến thể | MAE | RMSE | R² |
|---|---|---|---|
| Có `Stress_Level` | 0,2761 | 0,3762 | 0,9184 |
| Bỏ `Stress_Level` | 0,2741 | 0,3762 | 0,9184 |

Khi bỏ `Stress_Level`, R² **gần như không đổi** và RMSE cũng không đổi. Mức chênh lệch nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold. Kết luận: **`Stress_Level` gần như dư thừa** khi mô hình đã biết giờ dùng mạng xã hội và giờ ngủ, vì giờ dùng trung bình tăng đều theo mức căng thẳng.

Ngược lại, khi bỏ `Country`, R² giảm từ **0,9184** xuống **0,8845**, ngay cả khi xét R² hiệu chỉnh (0,9057 so với 0,8809). Vì vậy `Country` được giữ lại.

### 3.8. Kiểm thử hành vi: mô hình có học đúng chiều không?

Chỉ số R² không trả lời được câu hỏi này. Đồ án thay đổi một biến trên toàn bộ 1.000 mẫu holdout và giữ nguyên các biến còn lại:

| Phép thử | Kết quả |
|---|---|
| Giờ dùng mạng xã hội 2 → 7 giờ | Điểm **giảm ở 100% mẫu**, trung bình **−1,51 điểm** |
| Giờ ngủ 5 → 8 giờ | Điểm **tăng ở 96,4% mẫu**, trung bình **+0,83 điểm** |
| Đổi giới tính | Thay đổi trung bình chỉ **0,073 điểm** |
| Nhiễu ±0,25 giờ | Thay đổi trung bình **0,115 điểm** |
| Giờ dùng 8,8 giờ so với 20 giờ | Chênh lệch **0** — mô hình không ngoại suy |

Mô hình học đúng chiều và gần như không phụ thuộc giới tính. Hai giới hạn được ghi nhận:

- Ở bước nhỏ 0,5 giờ, mô hình không đơn điệu hoàn toàn vì Random Forest tạo hàm bậc thang.
- Mô hình **không ngoại suy**: mọi giá trị giờ dùng lớn hơn 8,8 giờ đều cho cùng một điểm. Đây là lý do API trả cảnh báo khi đầu vào nằm ngoài khoảng huấn luyện.

![What-if: điểm dự đoán khi thay đổi giờ dùng mạng xã hội](report/figures/12_what_if_usage.png)

### 3.9. Phân tích lỗi và learning curve

- **83,1%** dự đoán lệch không quá **0,5 điểm**; **98%** lệch không quá **1 điểm**.
- Sai số trung bình trên holdout gần 0 (**−0,006**), không thiên lệch hệ thống.
- Tuy vậy, mô hình **kéo dự đoán về trung bình** ở hai đầu thang điểm: dự đoán cao hơn thực tế khoảng **0,29 điểm** ở nhóm điểm 3–5, và thấp hơn thực tế khoảng **0,35 điểm** ở nhóm điểm 8–10.

![Learning curve: MAE huấn luyện và MAE xác thực theo số mẫu](report/figures/11_learning_curve.png)

Trên learning curve, ở 4.000 mẫu, MAE xác thực là **0,275** trong khi MAE huấn luyện chỉ **0,101**, và đường xác thực vẫn còn đi xuống. Đây là dấu hiệu **phương sai là vấn đề chính**, không phải độ chệch: thu thập thêm dữ liệu nhiều khả năng còn cải thiện được mô hình.

### 3.10. Triển khai

Kết quả không chỉ nằm trong notebook. Toàn bộ quy trình được đóng gói thành ba sản phẩm dùng chung một nguồn sự thật về mô hình:

- **REST API FastAPI:** `/predict`, `/predict/batch`, `/model-info`, `/health`. API trả JSON kèm `warnings` khi biến số nằm ngoài khoảng huấn luyện hoặc quốc gia chưa gặp/có dưới 30 dòng.
- **Ứng dụng Streamlit:** form 12 trường, ba kịch bản mẫu, cảnh báo và biểu đồ what-if gọi qua `/predict/batch`.
- **Ba notebook:** khảo sát dữ liệu, huấn luyện và so sánh mô hình, suy luận và gọi API.

Ngoài ra có **90 test tự động**, Dockerfile để đóng gói API và model card mô tả mục đích, hạn chế, cách dùng đúng.

---

## 4. Kết luận

### 4.1. Trả lời ba câu hỏi nghiên cứu

**Câu hỏi 1 — Mô hình tốt đến mức nào?**

Random Forest đã tinh chỉnh đạt **RMSE 0,3932** trong cross-validation và **MAE 0,2761, RMSE 0,3762, R² 0,9184** trên holdout. So với baseline dự đoán bằng trung bình (RMSE **1,2690**), mức cải thiện là rất lớn. So với hồi quy tuyến tính, mô hình phi tuyến tốt hơn **0,210 RMSE**, cho thấy dữ liệu có quan hệ phi tuyến và có tương tác giữa các biến.

**Câu hỏi 2 — Biến nào quan trọng?**

Hai biến đóng góp nhiều nhất là **số giờ dùng mạng xã hội** và **số giờ ngủ**. `Stress_Level` chỉ làm R² thay đổi **0,00001** khi bị loại bỏ, nên **gần như dư thừa** khi đã có hai biến kia. `Country` có ảnh hưởng đáng kể nên được giữ, nhưng cần thận trọng khi diễn giải vì phần lớn dữ liệu bị gộp vào “Other”.

**Câu hỏi 3 — Có tái lập và triển khai được không?**

Có. Toàn bộ kết quả tái lập được bằng một lệnh, có kiểm thử tự động, artifact tự mô tả, REST API và giao diện demo gọi API.

### 4.2. Đóng góp chính

- Xây dựng quy trình học máy hoàn chỉnh: khảo sát dữ liệu, tiền xử lý, so sánh mô hình, tinh chỉnh, đánh giá và triển khai.
- Chọn mô hình **bằng cross-validation trên tập train**, chỉ báo cáo trên holdout — tránh kết quả bị lạc quan.
- Đánh giá vượt ra ngoài R²: permutation importance, ablation, phân tích lỗi theo nhóm, kiểm thử hành vi và learning curve.
- Đóng gói thành **ba sản phẩm** theo yêu cầu môn học, dùng chung một pipeline để notebook và API không cho ra hai mô hình khác nhau.

### 4.3. Hạn chế

- **Tương quan không phải nhân quả:** mô hình cho biết thói quen nào đi kèm với điểm số nào, không cho biết thay đổi thói quen sẽ làm điểm số thay đổi ra sao.
- **Dữ liệu có dấu hiệu tổng hợp:** quan hệ mạnh và đều bất thường, nên chỉ số cao không chuyển được sang bối cảnh khác.
- **Phạm vi tuổi hẹp:** chỉ 18–24; API chủ động từ chối tuổi ngoài khoảng này.
- **`Country` bị phân tán:** 85/111 quốc gia có dưới 30 dòng, Việt Nam chỉ có 5 dòng.
- **Nền tảng và quốc gia trùng nhau:** không tách được tác động của nền tảng khỏi quốc gia.
- **Kéo về trung bình ở hai đầu thang điểm:** nếu dùng để sàng lọc, đúng nhóm điểm thấp lại dễ bị bỏ sót.
- **Không ngoại suy:** mọi giá trị ngoài khoảng huấn luyện cho cùng một kết quả; API chỉ có thể cảnh báo.

### 4.4. Hướng phát triển

- Thu thập dữ liệu thật theo bảng hỏi có kiểm định, ghi rõ định nghĩa từng biến và quy trình tạo điểm.
- Bổ sung kiểm định thống kê và mô hình nhân quả thay vì chỉ dự đoán tương quan.
- Trả về **khoảng tin cậy** hoặc calibration thay vì một điểm duy nhất.
- Giải thích từng dự đoán riêng lẻ bằng SHAP.
- Thu thập dữ liệu sinh viên Việt Nam để mô hình dùng được trong bối cảnh trong nước.
- Giám sát khi triển khai: tổng hợp tỉ lệ cảnh báo theo ngày để phát hiện dịch chuyển phân phối.
- Deploy giao diện lên Hugging Face Spaces hoặc Streamlit Community Cloud để có đường dẫn demo công khai.

### 4.5. Thông điệp kết

Giá trị lớn nhất của đồ án không nằm ở con số R², mà ở **cách đi đến con số đó**: chọn mô hình bằng cross-validation trên tập train, chỉ báo cáo trên holdout, đo mức ảnh hưởng bằng permutation importance và kiểm chứng bằng ablation cùng kiểm thử hành vi. Những bước này giúp phân biệt một mô hình thực sự có cơ sở với một mô hình chỉ tình cờ khớp dữ liệu.

Cuối cùng, xin nhấn mạnh lại: đây là demo học máy dựa trên dữ liệu khảo sát, **không phải công cụ chẩn đoán hay tư vấn sức khỏe tinh thần**. Kết quả là ước lượng thống kê, không chứng minh quan hệ nhân quả.

Xin cảm ơn thầy/cô và các bạn đã lắng nghe.

---

## Phụ lục: Kịch bản nói gọn theo thời lượng

| Phần | Thời lượng | Nội dung cần nói |
|---|---|---|
| Mở đầu | 30 giây | Giới thiệu tên đồ án, mục tiêu, bốn phần |
| 1. Phát biểu bài toán | 2 phút | Bối cảnh, đầu vào 12 biến, đầu ra 0–10, ba câu hỏi, giới hạn |
| 2. Giới thiệu dữ liệu | 2–3 phút | 5.000 dòng, 12 biến, 4 vấn đề chất lượng, ba phát hiện EDA chính |
| 3. Thử nghiệm | 4–5 phút | Giao thức 80/20 + 5-fold CV, so sánh 4 mô hình, kết quả holdout, importance, ablation, kiểm thử hành vi |
| 4. Kết luận | 1,5–2 phút | Trả lời ba câu hỏi, đóng góp, hạn chế, hướng phát triển, thông điệp kết |

### Ba câu chốt nên nhớ

1. **“Mô hình đạt R² 0,9184 trên holdout, MAE 0,2761 — mỗi dự đoán lệch khoảng 0,28 điểm trên thang 10.”**
2. **“Hai tín hiệu chính là giờ dùng mạng xã hội và giờ ngủ; Stress_Level gần như dư thừa khi đã có hai biến này.”**
3. **“Đây là tương quan trên dữ liệu khảo sát, không phải quan hệ nhân quả và không dùng để chẩn đoán.”**

### Câu hỏi thường gặp và cách trả lời

**Vì sao chọn Random Forest mà không dùng mô hình sâu?**
Dữ liệu dạng bảng, 5.000 dòng, 12 biến; Random Forest phù hợp hơn, huấn luyện nhanh, ổn định và dễ diễn giải. Mô hình sâu cần nhiều dữ liệu hơn và khó kiểm chứng hơn trong phạm vi đồ án.

**Vì sao R² cao như vậy?**
Vì dữ liệu khảo sát có quan hệ rất mạnh và khá đều giữa thói quen và điểm số, có dấu hiệu được tổng hợp sẵn. Con số này không chuyển được sang dữ liệu thu thập tự do ngoài đời thực.

**Vì sao bỏ Stress_Level mà kết quả không đổi?**
Vì giờ dùng mạng xã hội trung bình tăng đều theo mức căng thẳng, nên thông tin của stress đã nằm sẵn trong giờ dùng và giờ ngủ.

**Mô hình có dùng được cho người ngoài 18–24 tuổi không?**
Không. API từ chối tuổi ngoài khoảng 18–24 vì mô hình chưa từng học phân phối đó.

**Kết quả có phải quan hệ nhân quả không?**
Không. Đây là tương quan. Muốn nói nhân quả cần thiết kế thí nghiệm hoặc mô hình nhân quả, không chỉ hồi quy trên dữ liệu quan sát.
