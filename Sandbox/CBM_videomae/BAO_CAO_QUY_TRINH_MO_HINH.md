# Báo cáo quy trình dự đoán concept trong video lớp học

**Thực nghiệm trên EduAction · Phiên bản 31 concept · 14/11/2026**

## Tóm tắt

Hệ thống dùng CLIP để tạo nhãn mềm cho các concept có thể quan sát trong video lớp học, sau đó huấn luyện một lớp tuyến tính dự đoán các concept từ đặc trưng VideoMAE. Thực nghiệm sử dụng 206 clip và bộ từ vựng gồm 16 concept Object và 15 concept Relation. Checkpoint được chọn ở bước 50, đạt cosine-cubed trung bình 0,5184 trên validation và 0,4016 trên 32 clip test nội bộ khi đối chiếu với nhãn mềm sau sigmoid. Lớp concept đã tạo đủ 31 điểm dự đoán cho mỗi clip. Các điểm này được xuất cùng nhãn hành vi và thông tin chia tập để dùng cho bộ phân loại hành vi ở giai đoạn tiếp theo.

## 1. Mục tiêu và phạm vi

Mục tiêu của đề tài là dự đoán hành vi thông qua các khái niệm mà người dùng có thể đọc và kiểm tra, chẳng hạn *Laptop*, *Bottle near mouth* và *Hand holding pen*. Thiết kế dựa trên Concept Bottleneck Models (CBM), trong đó mô hình dự đoán biểu diễn concept trung gian trước khi dự đoán nhãn tác vụ. DANCE áp dụng hướng này vào video, dùng VLM tạo nhãn mềm Object và Scene để giám sát lớp concept. Thực nghiệm lớp học sử dụng Object và Relation cho nhánh thị giác. Motion thuộc quy trình khung xương riêng. [1, 2]

| Nhóm | Số concept | Ví dụ |
|---|---:|---|
| Object | 16 | Water bottle, Laptop, Smartphone, Whiteboard |
| Relation | 15 | Bottle near mouth, Laptop on desk, Hand holding pen |

Bộ từ vựng thực tế được cung cấp qua [classroom_candidates.json](classroom_candidates.json). Mỗi mục gồm ID, tên và định nghĩa. Khâu đề xuất và chỉnh sửa concept diễn ra trước thực nghiệm. Lần chạy được báo cáo bắt đầu bằng việc đọc danh sách ứng viên JSON đã chuẩn bị.

## 2. Dữ liệu và chia tập

File VideoMAE-B/16 được cung cấp có 224 embedding, mỗi embedding gồm 768 giá trị và mang metadata fold 1. Trong đó có 206 video ghép được với thư mục frame tương ứng. Mười video thuộc `sleeping` và tám video thuộc `talking` chưa có thư mục frame khớp ID, nên không có nhãn mềm trong lần chạy này. Mỗi clip được chấm từ bốn frame lấy mẫu, tổng cộng 824 frame. ID dạng `drinking/drinking (26)` dùng để ghép frame, embedding, nhãn mềm và kết quả dự đoán. [Báo cáo ghép dữ liệu](Results/data_summary.json) · [Danh sách chia tập](Results/split.json)

| Hành vi | Train | Validation | Test nội bộ | Tổng |
|---|---:|---:|---:|---:|
| drinking | 22 | 5 | 5 | 32 |
| lecture | 22 | 5 | 5 | 32 |
| play_phone | 22 | 5 | 5 | 32 |
| sleeping | 16 | 3 | 3 | 22 |
| talking | 16 | 4 | 4 | 24 |
| watch_computer | 22 | 5 | 5 | 32 |
| writing | 22 | 5 | 5 | 32 |
| **Tổng** | **142** | **32** | **32** | **206** |

Các tập được chia theo clip, có cân đối theo nhóm hành vi, với seed 42. Nhãn hành vi được lưu để phục vụ bước phân loại sau này. CLIP chấm concept từ ảnh và mô tả văn bản mà không dùng tên thư mục hành vi làm bằng chứng. Toàn bộ 206 clip nhận nhãn mềm, nhưng lớp concept chỉ học trên train và chọn checkpoint trên validation.

## 3. Luồng xử lý

```mermaid
flowchart TD
    V["Clip lớp học"] --> I["4 frame lấy mẫu mỗi clip"]
    C["JSON ứng viên<br/>16 Object và 15 Relation"] --> S["CLIP chấm ảnh và văn bản"]
    I --> S
    S --> Y["Gộp điểm frame và áp dụng sigmoid<br/>31 nhãn mềm mỗi clip"]
    V --> B["Embedding VideoMAE có sẵn<br/>768 chiều mỗi clip"]
    B -->|Đầu vào| T["Huấn luyện Concept Layer"]
    Y -->|Nhãn mục tiêu| T
    T --> W["Checkpoint concept_model.pt"]
    B -->|Đầu vào suy luận| P["Dự đoán 31 điểm concept"]
    W --> P
    P --> J["JSON dự đoán<br/>scores, raw_scores, action_label, split"]
    J -.-> A["Giai đoạn tiếp theo<br/>Huấn luyện Action Layer"]
```

### 3.1. CLIP tạo nhãn mềm

Script tạo ba prompt tiếng Anh cho mỗi concept từ tên và định nghĩa trong JSON. Text encoder của **CLIP ViT-B/32** mã hóa từng prompt. Script chuẩn hóa L2 từng embedding, lấy trung bình ba vector rồi chuẩn hóa lại thành vector concept. Image encoder mã hóa từng frame và chuẩn hóa vector ảnh. Hai loại vector nằm trong cùng không gian biểu diễn. [3]

Gọi $z_i$ là embedding ảnh đã chuẩn hóa của frame $i$ và $t_c$ là embedding đã chuẩn hóa của concept $c$. Điểm từng frame là $s_{i,c}=z_i^\top t_c$. Điểm CLIP cho clip là trung bình của $K=\lceil n\,r\rceil$ điểm frame cao nhất, với $n$ là số frame hợp lệ và $r=0{,}2$. Lần chạy này có đúng bốn frame mỗi clip, nên $K=1$. Điểm clip thực tế là **điểm của frame cao nhất cho từng concept**. Các concept khác nhau có thể lấy điểm từ các frame khác nhau.

Ngưỡng 0,25 và yêu cầu ít nhất một frame đạt ngưỡng dùng để lập danh sách `matches` trong báo cáo. Ma trận huấn luyện vẫn giữ điểm liên tục của đủ 31 concept, kể cả điểm dưới ngưỡng. Điểm cosine gốc nằm trong khoảng 0,1351–0,3412. Sau khi áp dụng $\sigma(s)=1/(1+e^{-s})$, nhãn mềm nằm trong khoảng 0,5337–0,5845. Hai ma trận đều có kích thước **206 × 31**. [Báo cáo CLIP](Results/concepts_31/vlm_report.json) · [Nhãn mềm sau sigmoid](Results/concepts_31/vlm_activations_sigmoid.pt)

### 3.2. Huấn luyện Concept Layer từ đặc trưng VideoMAE

Embedding VideoMAE-B/16 có sẵn đóng vai trò đặc trưng đầu vào cố định. Với clip $v$, mô hình học ánh xạ $z_v=W_c x_v$, trong đó $x_v$ có 768 chiều và $z_v$ có 31 chiều. Lớp `Linear(768, 31, bias=False)` có **23.808 trọng số** trong ma trận **31 × 768**. Mỗi hàng của $W_c$ tương ứng với một concept theo `concept_order`. Vai trò của VideoMAE là biểu diễn clip, còn nhãn mềm CLIP cung cấp tín hiệu giám sát. [2, 4]

Hàm mất mát tính độ khớp theo từng concept qua nhiều clip. Với mỗi cột concept, script trừ trung bình trên chiều clip cho cả điểm dự đoán và nhãn mềm, lập phương từng phần tử rồi tính cosine similarity giữa hai cột. Loss là số đối của cosine trung bình qua các concept được giám sát. Do phép so sánh diễn ra sau khi căn giữa và chuẩn hóa, mô hình có thể học xu hướng biến thiên của concept mà điểm tuyến tính vẫn có thang đo khác nhãn mềm. Cách tính này theo nhánh Object/Scene trong mã nguồn DANCE. [Mã loss DANCE](https://github.com/KHU-VLL/DANCE/blob/main/CBM_training/utils/similarity.py#L4-L21) · [Script huấn luyện của dự án](../../Scripts/train_concept_layer.py)

Lệnh thực nghiệm dùng Adam với learning rate 0,001, seed 42 và ngân sách 500 bước. Script đánh giá trên validation ở bước đầu, sau mỗi 50 bước và ở bước cuối. Trọng số có cosine-cubed validation tốt nhất được ghi vào `concept_model.pt`. Checkpoint lưu thứ tự concept, thông tin backbone, nguồn nhãn mềm và danh sách clip dùng để huấn luyện hoặc chọn mô hình. [Checkpoint 31 concept](Results/concepts_31/concept_model.pt)

### 3.3. Dự đoán và xuất dữ liệu cho Action Layer

Khi suy luận, Concept Layer nhận embedding VideoMAE và dùng trọng số đã học để tạo 31 điểm tuyến tính. CLIP đã hoàn thành vai trò tạo nhãn mềm ở bước huấn luyện. Với clip mới, cần trích embedding bằng cùng checkpoint VideoMAE và quy trình tiền xử lý tương ứng.

File [stage3_concept_predictions.json](Results/concepts_31/stage3_concept_predictions.json) lưu 206 dự đoán. Mỗi dòng gồm `video_id`, `split`, `action_label`, `raw_scores` và `scores`. `raw_scores` là điểm tuyến tính dùng để đối chiếu. `scores` là sigmoid áp dụng lên **điểm do Concept Layer dự đoán**. Đây là phép sigmoid ở giai đoạn xuất kết quả, bên cạnh phép sigmoid trên **nhãn mềm CLIP** ở bước trước khi train.

| Clip ví dụ | Concept | Điểm tuyến tính | Điểm sau sigmoid |
|---|---|---:|---:|
| `drinking/drinking (26)` | O01 · Water bottle | 4,7788 | 0,9917 |
| `drinking/drinking (26)` | R01 · Bottle near mouth | 0,4580 | 0,6125 |

Sigmoid được áp dụng độc lập cho từng concept vì nhiều concept có thể cùng xuất hiện. Tổng 31 điểm có thể khác 1. Các giá trị này là điểm trên thang 0–1, chưa được hiệu chỉnh theo nhãn concept do người gán.

## 4. Kết quả thực nghiệm

Các chỉ số dưới đây dùng checkpoint đã lưu và điểm tuyến tính của Concept Layer để đối chiếu với **nhãn mềm CLIP sau sigmoid**. Điểm validation được đọc từ checkpoint. Điểm test được tính lại từ dự đoán và nhãn mềm trên 32 clip giữ riêng, ghép theo `video_id` và `concept_order`. Bước kiểm tra cũng xác nhận ma trận nhãn mềm sau sigmoid khớp với phép biến đổi trên file CLIP gốc và các điểm dự đoán khớp với checkpoint đã lưu.

| Chỉ số | Giá trị |
|---|---:|
| Cosine-cubed trung bình trên validation trước huấn luyện | 0,0015 |
| Cosine-cubed trung bình tốt nhất trên validation | **0,5184** |
| Bước được chọn | **50** |
| Cosine-cubed trung bình trên test nội bộ, đủ 31 concept | **0,4016** |
| Cosine-cubed trung bình trên test, 16 Object | 0,4567 |
| Cosine-cubed trung bình trên test, 15 Relation | 0,3428 |

Trên tập test nội bộ này, nhánh Object khớp nhãn mềm CLIP hơn nhánh Relation. Ví dụ, `Computer mouse` đạt 0,7746 và `Bottle near mouth` đạt 0,5941, trong khi `Book held by student` đạt 0,1595. Đây là **độ khớp với mô hình tạo nhãn**, chưa phải độ chính xác nhận diện concept. Kết quả hiện tại cũng chưa đo accuracy hay F1 cho bảy hành vi.

Bước chấm CLIP dùng lại embedding ảnh từ cache ở **206/206 clip**. Embedding VideoMAE cũng đã có sẵn, và chỉ lớp tuyến tính được tối ưu trong lần chạy này. Điều đó giải thích vì sao thay bộ concept và huấn luyện lại diễn ra nhanh. [Thông tin cache và mô hình](Results/concepts_31/vlm_report.json)

## 5. Giới hạn và giai đoạn tiếp theo

- Bộ chấm CLIP xem từng frame toàn cảnh. Quan hệ cục bộ như tay cầm điện thoại có thể khó phân biệt với trường hợp tay và điện thoại cùng xuất hiện trong ảnh. Với bốn frame và $K=1$, một frame chấm nhầm có thể quyết định điểm của cả clip.
- Tập test nội bộ được giữ riêng khi train Concept Layer, nhưng lấy từ file embedding fold 1 được đặt tên là tập train. Metadata hiện chưa có ID người tham gia, buổi quay hoặc thông tin đầy đủ về dữ liệu đã dùng để huấn luyện backbone. Vì vậy, chưa thể kết luận kết quả này tổng quát hóa sang người hoặc buổi quay mới.
- Cần nhãn concept do người gán nếu muốn kiểm tra độ chính xác có/vắng mặt, so sánh các cách tổng hợp frame hoặc hiệu chỉnh điểm sigmoid. Kết quả cosine-cubed hiện tại phản ánh mức độ học theo CLIP.

**Action Layer là phần tiếp theo của pipeline.** Với thiết kế hiện tại, đầu vào là 31 giá trị `scores` theo đúng `concept_order`, còn mục tiêu là `action_label`. Concept Layer được giữ cố định trong lúc huấn luyện bộ phân loại. Có thể dùng một lớp tuyến tính 31 → 7 với cross-entropy và áp dụng softmax trên bảy điểm hành vi lúc cần phân phối xác suất. Dùng tập train để học, validation để chọn cấu hình và test để đánh giá cuối. Đây là giai đoạn huấn luyện bộ phân loại hành vi tương ứng với Stage 2 trong mục 3.3 của DANCE. [2]

| Tệp | Vai trò |
|---|---|
| [backbone_features.pt](Results/backbone_features.pt) | Embedding VideoMAE theo clip, 206 × 768. |
| [vlm_activations.pt](Results/concepts_31/vlm_activations.pt) | Điểm CLIP gốc, 206 × 31. |
| [vlm_activations_sigmoid.pt](Results/concepts_31/vlm_activations_sigmoid.pt) | Nhãn mềm dùng để train Concept Layer, 206 × 31. |
| [concept_model.pt](Results/concepts_31/concept_model.pt) | Trọng số Concept Layer, 31 × 768. |
| [stage3_concept_predictions.json](Results/concepts_31/stage3_concept_predictions.json) | Điểm concept dự đoán và nhãn hành vi để chuẩn bị huấn luyện Action Layer. |

## Tài liệu tham khảo

1. Koh, P. W. và cộng sự (2020). *Concept Bottleneck Models*. ICML. [PMLR](https://proceedings.mlr.press/v119/koh20a.html)
2. Lee, J. và cộng sự (2025). *Disentangled Concepts Speak Louder Than Words: Explainable Video Action Recognition*. NeurIPS. [Bài báo DANCE](https://arxiv.org/html/2511.03725v2)
3. Radford, A. và cộng sự (2021). *Learning Transferable Visual Models From Natural Language Supervision*. ICML. [PMLR](https://proceedings.mlr.press/v139/radford21a.html)
4. Tong, Z. và cộng sự (2022). *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*. NeurIPS. [Bài báo VideoMAE](https://arxiv.org/abs/2203.12602)
5. Wang, C. và cộng sự (2026). *Concept Bottleneck Models for Explainable Decision Making: A Survey of Progress, Taxonomy, and Future Directions*. IJCAI Survey Track. [Tổng quan về xây dựng và đánh giá concept](https://ijcai.org/proceedings/2026/892)
6. Nguyen, T. và cộng sự (2024). *Video-Language Understanding: A Survey from Model Architecture, Model Training, and Data Perspectives*. Findings of ACL. [Tổng quan về mô hình video–ngôn ngữ](https://aclanthology.org/2024.findings-acl.217/)
