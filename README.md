# VLM đối chiếu concept Object và Relation

## Chạy bản chính với 31 concept

Bản chính đọc bộ 16 Object và 15 Relation từ [Concepts/classroom_candidates.json](Concepts/classroom_candidates.json), ghép frame trong `Dataset/EduAction_img` với ba cặp embedding VideoMAE và CSV chỉ mục trong `Embeddings`. Bản EduAction hiện tại có 350 clip, giữ nguyên 224 train, 56 validation và 70 test từ các file embedding. Checkpoint CLIP dùng cho lần chạy offline nằm trong `Models/clip-vit-base-patch32`.

```powershell
Set-Location 'D:\AI\Research'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$out = 'D:\AI\Research\Results\concepts_31_full'
.\.venv\Scripts\python.exe -B -u .\Scripts\run_concept_pipeline.py --local-files-only --output-dir $out
```

[run_concept_pipeline.py](Scripts/run_concept_pipeline.py) ghép clip theo ID, tạo điểm CLIP và nhãn mềm sigmoid, huấn luyện Concept Layer, đánh giá trên tập test rồi xuất JSON. Chạy lại cùng lệnh sẽ cập nhật kết quả trong `$out` và dùng lại cache embedding ảnh hợp lệ. Đổi `$out` để lưu riêng một lần chạy. Bỏ `--output-dir` để dùng `Results/concepts_31`.

- `backbone_features.pt` và `split.json` lưu embedding VideoMAE và danh sách clip train, validation và test.
- `vlm_report.json`, `vlm_activations.pt` và `vlm_activations_sigmoid.pt` lưu kết quả chấm CLIP và nhãn mềm dùng để huấn luyện.
- `concept_model.pt` lưu trọng số Concept Layer đã học.
- `metrics.json` đo độ khớp với nhãn mềm trên 70 clip test.
- `stage3_concept_predictions.json` lưu dự đoán để huấn luyện Action Layer. Đọc `scores` theo `concept_order`, dùng `action_label` làm nhãn và giữ cách chia tập trong `split`. `raw_scores` lưu điểm tuyến tính trước khi áp dụng sigmoid.

[Scripts/vlm_concept_matcher.py](Scripts/vlm_concept_matcher.py) đọc JSON ứng viên từ LLM và các thư mục frame, dùng **OpenAI CLIP ViT-B/32** để chấm mức độ phù hợp, rồi xuất một vector kích hoạt cho mỗi clip. Mỗi cột của vector tương ứng với một concept cố định để dùng làm đặc trưng đầu vào hoặc nhãn mềm cho Concept Bottleneck Model (CBM).

## Đầu vào

### Dataset

Thư mục mặc định là `Dataset/EduAction_img`. Script quét đệ quy các ảnh `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif` và `.tiff`. Các ảnh có chung thư mục cha trực tiếp tạo thành một clip.

```text
Dataset/EduAction_img/
  drinking/
    drinking (1)/
      drinking (1)_00001.jpg
      drinking (1)_00002.jpg
  writing/
    writing (1)/
      writing (1)_00001.jpg
```

Mặc định, script sắp xếp theo thứ tự tự nhiên của tên frame và lấy tối đa 16 frame cách đều từ đầu đến cuối clip. Dùng `--max-frames-per-clip 0` để lấy toàn bộ. Tên thư mục hành động được giữ làm metadata. Encoder nhận ảnh và prompt concept.

### JSON ứng viên

**Object** là vật thể hoặc thực thể nhìn thấy trong ảnh, chẳng hạn bình nước, điện thoại, bút hoặc bàn tay. **Relation** là quan hệ có thể quan sát trong một frame, chẳng hạn tay ở gần bình nước hoặc điện thoại nằm trên bàn. Nên dùng tên và định nghĩa tiếng Anh ngắn, nêu đặc điểm có thể nhìn thấy.

```json
{
  "Object": [
    {
      "ID": "O01",
      "Concept": "Water bottle",
      "Definition": "A water bottle on or near a classroom desk."
    }
  ],
  "Relation": [
    {
      "ID": "R01",
      "Concept": "Hand near water bottle",
      "Definition": "A student's hand is close to a water bottle on the desk."
    }
  ]
}
```

Lưu danh sách thực tế do LLM tạo vào `Concepts/object_relation_candidates.json`. Script cũng đọc danh sách phẳng có trường `category` hoặc ID nhận dạng được như `O01`, `R01`, `OBJECT_001` và `RELATE_001`. Tên concept có thể dùng `Concept`, `name`, `label` hoặc `concept_name`. `Concepts/relate.json` hiện là một nguồn ứng viên Relation. `Concepts/candidates_temp.json` do script trích xuất cũ tạo gồm `motion` và `relate`, nên khi dùng file đó, vector chỉ có cột Relation. Để chấm cả Object và Relation, dùng JSON chứa hai nhóm theo mẫu trên.

Nên cấp ID ổn định ngay từ bước LLM. Mục thiếu ID được cấp ID tự động. Nếu cùng một ID xuất hiện nhiều lần, script giữ bản đầu khi nội dung tương đương và báo lỗi khi nội dung mâu thuẫn. So sánh ID bỏ qua hoa thường. Hai ID khai báo khác nhau vẫn tạo hai cột, kể cả khi cùng mô tả. Các mục không có ID trùng nội dung được gộp.

### Ghép với nhánh Motion

Các mục khai báo là Motion hoặc mang ID như `M01` và `MOTION_001` được bỏ qua và đếm trong `motion_candidates_skipped`. Đưa các hành động cần chuỗi thời gian như “raising hand” vào nhánh Motion riêng. Khi kết hợp hai nhánh cho CBM, ghép theo `video_id` là đường dẫn thư mục clip tương đối so với cùng một thư mục gốc dataset, với dấu `/` làm dấu phân cách. Chẳng hạn, cả hai nhánh có thể dùng `drinking/drinking (1)`. Kiểm tra ID trùng hoặc thiếu trước khi nối hai vector, rồi lưu thứ tự cột của từng nhánh cùng mô hình CBM.

## Cách tính điểm

CLIP có hai encoder với các lớp chiếu đưa ảnh và văn bản vào cùng không gian biểu diễn. Script mã hóa từng frame hợp lệ một lần, tạo ba prompt cho mỗi concept và mã hóa toàn bộ prompt theo lô. Với frame $I_i$, prompt $p_{c,j}$ và $\operatorname{norm}(x)=x/\|x\|_2$, vector ảnh và vector concept được tính như sau.

$$
z_i=\operatorname{norm}(E_I(I_i)),\qquad
t_c=\operatorname{norm}\!\left(\frac{1}{3}\sum_{j=1}^{3}\operatorname{norm}(E_T(p_{c,j}))\right)
$$

Mỗi điểm frame–concept là cosine similarity giữa hai vector đã chuẩn hóa.

$$
s_{i,c}=z_i^\top t_c
$$

Có hai cách tổng hợp lên clip $v$ với $n$ frame hợp lệ.

- **`--aggregation topk`** mặc định. Với `--topk-fraction` $r=0.2$, đặt $K=\max(1,\lceil nr\rceil)$. Lấy trung bình $K$ điểm frame cao nhất của từng concept.

  $$
  S_{v,c}=\frac{1}{K}\sum_{i\in\operatorname{TopK}(s_{:,c},K)}s_{i,c}
  $$

  Mỗi concept có thể lấy điểm từ các frame khác nhau. Cách này giữ tín hiệu của vật thể hoặc quan hệ chỉ xuất hiện trong một phần clip.

- **`--aggregation mean-embedding`**. Gộp các vector ảnh thành một vector clip dùng chung, chuẩn hóa rồi tính cosine với từng concept.

  $$
  z_v=\operatorname{norm}\!\left(\frac{1}{n}\sum_{i=1}^{n}z_i\right),\qquad
  S_{v,c}=z_v^\top t_c
  $$

  Cả hai chế độ dùng image encoder CLIP trên từng ảnh. Phép tổng hợp bỏ qua thứ tự của các frame đã lấy mẫu.

Với thứ tự concept $(c_1,\ldots,c_C)$, vector đầu vào cho CBM của clip $v$ là $a_v=(S_{v,c_1},\ldots,S_{v,c_C})$. Các điểm nằm trong $[-1,1]$. Mỗi concept được chấm độc lập, nên điểm có thể âm và tổng các điểm có thể khác 1. Nếu cần xác suất, cần hiệu chuẩn trên dữ liệu có nhãn phù hợp.

Script cũng giữ kết quả lọc để rà soát. Một concept vào `matches` khi $S_{v,c}\geq\tau$ và có ít nhất $m$ frame đạt $s_{i,c}\geq\tau$, với $\tau$ là `--threshold` mặc định `0.25` và $m$ là `--min-support-frames` mặc định `1`. Các điều kiện này chỉ tác động đến kết quả rà soát. Vector kích hoạt giữ điểm của mọi concept, kể cả khi dưới ngưỡng.

## Đầu ra và cách đưa vào CBM

### Báo cáo JSON

Mỗi phần tử của `clip_results` có dạng gần như ví dụ sau. Các giá trị điểm trong ví dụ là minh họa.

```json
{
  "schema_version": "2.0",
  "concept_order": [
    {"concept_id": "O01", "concept": "Water bottle", "category": "Object"},
    {"concept_id": "R01", "concept": "Hand near water bottle", "category": "Relation"}
  ],
  "clip_results": [
    {
      "video_id": "drinking/drinking (1)",
      "concept_activations": [
        {"concept_id": "O01", "concept": "Water bottle", "score": 0.28},
        {"concept_id": "R01", "concept": "Hand near water bottle", "score": 0.19}
      ],
      "activation_vector": [0.28, 0.19]
    }
  ]
}
```

- `concept_order` xác định ID và ý nghĩa của từng cột trên mọi clip. `concept_activations` và `activation_vector` luôn dùng cùng thứ tự. Nên lưu danh sách cột cùng CBM và dùng lại JSON ứng viên cho train, validation, test và suy luận.
- `clip_results` còn giữ `clip_id`, nhãn thư mục hành động, số frame và `matches` với các frame bằng chứng. `video_id` dùng cùng giá trị với `clip_id` để ghép dữ liệu.
- `concepts` chứa các ứng viên đạt điều kiện ở ít nhất một clip đã chấm. `candidate_audit` ghi thống kê của mọi ứng viên. `clip_prevalence` là tỷ lệ clip đã chấm đạt điều kiện lọc của concept.
- `dataset` ghi số clip phát hiện, số clip được chọn và số clip đã chấm. Clip được chọn mà không đọc được frame lấy mẫu nào nằm trong `skipped_clips`. Dùng `--max-frames-per-clip 0` để thử các frame nằm ngoài mẫu ban đầu. Khi không chấm được clip nào, chương trình báo lỗi và giữ nguyên file kết quả cũ nếu có.
- `model`, `matching` và `embedding_cache` ghi cấu hình chạy và số lượt dùng lại cache. Dùng `--include-clip-scores` nếu cần bản sao điểm và số frame hỗ trợ cho từng clip trong `candidate_audit`.

Đọc ma trận $N\times C$ cho CBM, với $N$ là số clip đã chấm và $C$ là số concept.

```python
import json
from pathlib import Path

import torch

payload = json.loads(Path("Results/concepts_final.json").read_text(encoding="utf-8"))
concept_ids = [column["concept_id"] for column in payload["concept_order"]]
clips = payload["clip_results"]
video_ids = [clip["video_id"] for clip in clips]
activations = torch.tensor(
    [clip["activation_vector"] for clip in clips], dtype=torch.float32
)
if activations.shape != (len(video_ids), len(concept_ids)):
    raise ValueError("Kích thước vector không khớp với concept_order.")
```

Ở đây `activation_vector` là dãy **điểm kích hoạt của một clip**. Trong phương pháp TCAV, CAV của một concept là một hướng trong không gian đặc trưng dùng để đo độ nhạy theo hướng đó. [Kim et al., ICML 2018](https://proceedings.mlr.press/v80/kim18d.html).

### File PyTorch `.pt` để huấn luyện

Thêm `--training-output Results/concept_activations.pt` để xuất file `.pt` cùng báo cáo JSON. File chứa `activations`, một tensor CPU `float32` có kích thước `[số clip đã chấm, số concept]`. Tensor giữ điểm trước khi làm tròn và gồm cả các concept dưới ngưỡng. `video_ids` xác định thứ tự hàng, `concept_order` xác định thứ tự cột, và `action_folders` ghi tên thư mục hành động theo từng hàng. File cũng lưu thông tin model, dataset và cách tổng hợp điểm.

```python
import torch

data = torch.load("Results/concept_activations.pt", map_location="cpu", weights_only=True)
activations = data["activations"]
video_ids = data["video_ids"]
concept_ids = [column["concept_id"] for column in data["concept_order"]]
```

Khi huấn luyện lớp dự đoán concept, ghép đặc trưng backbone hoặc clip đầu vào với từng hàng bằng `video_id`, rồi dùng `activations` làm nhãn mềm. Khi huấn luyện bộ phân loại hành vi trực tiếp trên các concept, dùng `activations` làm đầu vào và ghép nhãn hành vi theo `video_id`. Các giá trị trong file là điểm tương đồng; trọng số mô hình được tạo ở bước huấn luyện sau.

## Chạy trên Windows PowerShell

Dùng môi trường Python có `torch`, `transformers` và `pillow`. Môi trường `.venv` hiện tại đã chạy được với Python 3.13, PyTorch 2.13 CPU, Transformers 5.22.2 và Pillow 13.0. Nếu cần cài vào môi trường khác, chạy lệnh sau trong môi trường đó.

```powershell
python -m pip install torch transformers pillow
```

Chạy từ thư mục `Research` sau khi lưu JSON ứng viên của LLM. Lần đầu chạy trực tuyến, Transformers tải checkpoint CLIP về cache Hugging Face.

```powershell
Set-Location 'D:\AI\Research'
python Scripts/vlm_concept_matcher.py `
  --dataset Dataset/EduAction_img `
  --candidates Concepts/object_relation_candidates.json `
  --output Results/concepts_final.json `
  --training-output Results/concept_activations.pt
```

Thử tối đa ba clip bằng file ứng viên và cache sẵn có trong `Sandbox/VLM_smoke`. Lệnh dùng Python của `.venv` hiện có trong `Research`.

```powershell
Set-Location 'D:\AI\Research'
$env:HF_HOME = (Resolve-Path '.\Sandbox\VLM_smoke\hf_cache').Path
.\.venv\Scripts\python.exe Scripts/vlm_concept_matcher.py `
  --candidates Sandbox/VLM_smoke/Concepts/smoke_candidates.json `
  --max-clips 3 `
  --max-frames-per-clip 8 `
  --local-files-only `
  --output Results/activation_smoke.json
```

- `--device auto` mặc định chọn CUDA nếu PyTorch nhận được GPU, hoặc chọn CPU. Có thể dùng `--device cpu` hoặc `--device cuda`. Giảm `--batch-size` nếu bộ nhớ hạn chế.
- `--aggregation mean-embedding` dùng một vector ảnh đại diện mỗi clip. `--topk-fraction` điều khiển số điểm được gộp trong chế độ `topk`.
- `--evidence-frames` đổi số frame bằng chứng, mặc định tối đa ba frame mỗi match. Dùng `--max-clips` để chạy thử một phần dataset.
- Cache embedding ảnh nằm ở `.vlm_embedding_cache` cạnh file output, hoặc trong thư mục chỉ định qua `--cache-dir`. Cache dùng lại được khi đổi ứng viên, ngưỡng hoặc cách gộp và giữ nguyên model, frame và cấu hình mã hóa ảnh. Dùng `--no-embedding-cache` để bỏ qua cache này. Cache checkpoint của Hugging Face nằm ở `HF_HOME` nếu đã đặt.

Chạy bộ kiểm thử hợp đồng JSON và công thức tổng hợp bằng encoder giả lập.

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s Scripts -p 'test_vlm_concept_matcher.py' -v
```

## Huấn luyện lớp dự đoán concept theo DANCE

Script [train_concept_layer.py](Scripts/train_concept_layer.py) học lớp tuyến tính không bias từ đặc trưng clip sang các điểm Object/Relation. Nó ghép đặc trưng với nhãn mềm từ VLM bằng `video_id`. Loss trừ trung bình theo chiều clip, lập phương từng phần tử, rồi tính cosine cho từng cột concept và lấy trung bình âm. Checkpoint được chọn theo cosine trung bình trên validation. Chỉ số này đo độ khớp với nhãn mềm CLIP. [Mã loss DANCE](https://github.com/KHU-VLL/DANCE/blob/main/CBM_training/utils/similarity.py#L5-L21) · [Mã huấn luyện DANCE](https://github.com/KHU-VLL/DANCE/blob/main/CBM_training/model/learning_concept_layer.py#L148-L194)

Bản thử trong `Sandbox/CBM_step2` có 42 clip, 4 frame mỗi clip và 14 concept. Lệnh `extract` lấy vector 768 chiều của encoder ảnh CLIP ViT-B/32 trước phép chiếu ảnh–văn bản, rồi lấy trung bình các frame. DANCE dùng backbone video riêng. Để dùng backbone riêng trong script huấn luyện, cung cấp file `--features` chứa tensor hai chiều `features` và danh sách `video_ids` tương ứng.

```powershell
Set-Location 'D:\AI\Research\Sandbox\CBM_step2'
$env:HF_HOME = (Resolve-Path '..\VLM_smoke\hf_cache').Path
$python = '..\..\.venv\Scripts\python.exe'
& $python -B ..\..\Scripts\vlm_concept_matcher.py `
  --dataset Dataset --candidates Concepts\classroom_candidates.json `
  --output Results\vlm_report.json --training-output Results\vlm_activations.pt `
  --max-frames-per-clip 4 --local-files-only --no-embedding-cache
& $python -B ..\..\Scripts\train_concept_layer.py extract `
  --dataset Dataset --activations Results\vlm_activations.pt `
  --output Results\backbone_features.pt --local-files-only
& $python -B ..\..\Scripts\train_concept_layer.py train `
  --activations Results\vlm_activations.pt --features Results\backbone_features.pt `
  --output Results\concept_model.pt --steps 500
```

`concept_model.pt` chứa trọng số đã học, thứ tự concept, thống kê chuẩn hóa điểm và danh sách clip theo tập. Dùng đúng encoder và cách tổng hợp đã ghi trong `feature_config` khi suy luận. Ví dụ sau chạy trên vector đặc trưng của các clip đã trích xuất.

```python
import torch

checkpoint = torch.load("Results/concept_model.pt", map_location="cpu", weights_only=True)
features = torch.load("Results/backbone_features.pt", map_location="cpu", weights_only=True)
layer = torch.nn.Linear(checkpoint["input_dim"], len(checkpoint["concept_order"]), bias=False)
layer.load_state_dict(checkpoint["state_dict"])
with torch.inference_mode():
    concept_scores = layer(features["features"])
```

Khi chạy thực nghiệm trên tập đầy đủ, truyền `--split-json` với hai danh sách `train` và `validation` chứa `video_id`. Mỗi tập cần ít nhất ba clip. Nếu có ID người tham gia hoặc buổi quay, chia theo các nhóm đó và giữ riêng tập test. Nếu không truyền file chia tập, script chia theo clip, có cân đối theo thư mục hành động nếu metadata này có trong file nhãn mềm. Kết quả chạy thử 42 clip chỉ dùng để kiểm tra bước huấn luyện và suy luận.

## Dùng kết quả trong thực nghiệm

- Đánh giá Relation trên các clip có nhãn người gán, gồm các clip có cả hai vật thể nhưng không có quan hệ. Ví dụ, so các clip tay gần bình với các clip thấy cả tay và bình nhưng chúng ở xa nhau. Điểm CLIP trên ảnh toàn cảnh phản ánh mức khớp ảnh–văn bản. Các quan hệ cục bộ, che khuất hoặc có nhiều người trong cùng cảnh cần được kiểm tra kỹ hơn. [Thrush et al., Winoground, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Thrush_Winoground_Probing_Vision_and_Language_Models_for_Visio-Linguistic_Compositionality_CVPR_2022_paper.html).
- Nếu dùng `concepts` hoặc `candidate_audit` để chọn cột, thực hiện việc chọn trên tập train và chốt cột trước khi đánh giá test. Chọn ngưỡng hoặc phương pháp gộp trên validation. `0.25` là giá trị khởi đầu của script. Nếu đổi ngưỡng và cần số frame hỗ trợ mới, chạy lại bước chấm điểm với cache embedding ảnh.
- Với CBM tuyến tính, classifier có thể lấy các điểm kích hoạt làm đầu vào, chẳng hạn $\hat y=\operatorname{softmax}(W a_v+b)$. Nếu có backbone riêng, cũng có thể dùng $a_v$ làm nhãn mềm để huấn luyện tầng dự đoán concept của backbone. Script hiện thực hiện bước tính các điểm $a_v$.

## Tài liệu phương pháp

- Koh et al. mô tả kiến trúc từ dữ liệu sang concept rồi sang nhãn và cách can thiệp lên giá trị concept trung gian. [Concept Bottleneck Models, ICML 2020](https://proceedings.mlr.press/v119/koh20a.html).
- Radford et al. giới thiệu các encoder ảnh–văn bản của CLIP và cơ chế đưa ảnh, văn bản vào không gian chung. [Learning Transferable Visual Models From Natural Language Supervision, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html).
- Oikarinen et al. dùng tích vô hướng giữa embedding ảnh và embedding văn bản để tạo ma trận kích hoạt concept trước bước học tầng CBM. Yang et al. dùng LLM sinh concept rồi dùng CLIP chấm từng ảnh với các concept. [Label-Free Concept Bottleneck Models, ICLR 2023](https://openreview.net/pdf/f6e0ef2be0578f171a67040f6fc6873a70f1ac9c.pdf), [Language in a Bottle, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Yang_Language_in_a_Bottle_Language_Model_Guided_Concept_Bottlenecks_for_CVPR_2023_paper.html).
- DANCE tách Motion, Object và Scene khi nhận diện hành động trong video. Mục 3.2.2 mô tả tạo nhãn mềm Object và Scene bằng cách nhân ma trận embedding concept với embedding video. Nghiên cứu này dùng hai nhóm Object và Relation cho nhánh CLIP. [Disentangled Concepts Speak Louder Than Words, NeurIPS 2025](https://proceedings.nips.cc/paper_files/paper/2025/hash/a5e146ca55a2b18be41942cfa677123d-Abstract-Conference.html).
