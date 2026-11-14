# Thử nghiệm Concept Layer với VideoMAE

Sandbox này ghép embedding VideoMAE-B/16 của fold 1 với điểm Object/Relation do CLIP ViT-B/32 tạo. Lớp tuyến tính nhận vector 768 chiều và dự đoán 14 concept. Script dùng cosine-cubed loss để học từ nhãn mềm, chọn checkpoint trên validation rồi đo mức khớp với CLIP trên các clip giữ riêng.

## Dữ liệu

- 206 trong 224 embedding có thư mục frame trùng ID. [Báo cáo dữ liệu](Results/data_summary.json) liệt kê 18 ID còn thiếu.
- Tối đa 4 frame cách đều được sao chép vào sandbox cho mỗi clip. Bộ ứng viên gồm 7 Object và 7 Relation, lấy từ lần chạy thử trước.
- [Danh sách chia tập](Results/split.json) có 142 clip train, 32 validation và 32 holdout. Các tập được chia theo clip và cân đối theo nhóm hành vi, với seed 42.
- Holdout được lấy từ file embedding có tên `train` của fold 1. Metadata chưa có ID người tham gia hoặc buổi quay. Cần kiểm tra checkpoint VideoMAE đã được huấn luyện trên dữ liệu nào trước khi dùng kết quả làm đánh giá độc lập.

## Kết quả

Checkpoint được chọn ở bước 50 với cosine-cubed trung bình trên validation là 0,551. Kết quả trên 32 clip giữ riêng là 0,386 cho toàn bộ concept, 0,407 cho Object và 0,365 cho Relation. Dù điểm train tiếp tục tăng, điểm validation giảm còn 0,402 ở bước 500.

- `Results/backbone_features.pt` chứa embedding VideoMAE và thứ tự video.
- `Results/vlm_activations.pt` chứa 14 điểm mềm trên từng clip, gồm cả các điểm dưới ngưỡng.
- `Results/concept_model.pt` lưu trọng số lớp tuyến tính và thứ tự concept.
- `Results/metrics.json` ghi cosine-cubed theo concept và theo nhóm Object/Relation trên holdout. Chỉ số đo độ khớp với CLIP. Đo khả năng nhận diện concept cần nhãn do người gán.

## Dự đoán concept

Script `predict_concepts.py` nạp checkpoint và embedding VideoMAE. Mặc định, script lưu dự đoán cho 32 clip giữ riêng vào [concept_predictions.json](Results/concept_predictions.json). Tra tên của mỗi ID trong `concept_order`.

- `scores` chứa 14 điểm gốc từ lớp tuyến tính.
- `sigmoid_scores` chứa giá trị sigmoid của từng điểm gốc, đưa điểm về khoảng 0–1 khi xuất báo cáo. Các concept có thể cùng xuất hiện, nên mỗi điểm được tính độc lập và tổng có thể khác 1. Muốn diễn giải các điểm này như xác suất có mặt hoặc chọn ngưỡng có/vắng mặt, cần tập validation có nhãn concept do người gán.

DANCE dùng sigmoid cho nhánh Motion khi huấn luyện với nhãn 0/1. Nhánh Object/Scene đưa điểm tuyến tính vào cosine-cubed loss. Softmax áp dụng cho các lớp hành vi ở bộ phân loại cuối. [Bài báo DANCE](https://arxiv.org/html/2511.03725v2#S3.SS3) · [Mã huấn luyện Object/Scene](https://github.com/KHU-VLL/DANCE/blob/main/CBM_training/model/learning_concept_layer.py#L148-L166)

```powershell
Set-Location 'D:\AI\Research\Sandbox\CBM_videomae'
$env:PYTHONPATH = (Resolve-Path '..\..\Scripts').Path
..\..\.venv\Scripts\python.exe -B predict_concepts.py
```

Dùng `--video-id` và `--output` để xuất một clip vào file khác. Với clip mới, cung cấp `--features` chứa tensor `features` và danh sách `video_ids`, được trích từ cùng checkpoint VideoMAE và quy trình tiền xử lý như lúc train.

### JSON đầu vào cho bộ phân loại hành vi

Sau khi train Concept Layer, chạy `predict_concepts.py --stage3-export` để tạo [stage3_concept_predictions.json](Results/stage3_concept_predictions.json). File gồm 206 clip, mỗi clip có `video_id`, `split`, `action_label` và 14 điểm concept do checkpoint dự đoán. Nhãn hành vi lấy từ metadata thư mục và được ghép theo `video_id`.

Trong file Stage 3, `scores` chứa điểm sigmoid của từng concept trong khoảng 0–1. Điểm tuyến tính gốc nằm trong `raw_scores` để đối chiếu. Sigmoid được tính độc lập, nên 14 điểm trong một clip có thể có tổng khác 1. Các điểm chưa được hiệu chỉnh theo nhãn concept do người gán.

Dùng `scores` theo thứ tự `concept_order` làm đầu vào và `action_label` làm nhãn cho bộ phân loại. Huấn luyện trên 142 dòng `train`, chọn cấu hình trên 32 dòng `validation` và đánh giá cuối trên 32 dòng `test`. Nếu chuẩn hóa điểm, tính trung bình và độ lệch chuẩn trên tập train rồi áp dụng cho cả ba tập.

## Chạy lại với dữ liệu đã chuẩn bị

```powershell
Set-Location 'D:\AI\Research\Sandbox\CBM_videomae'
$env:HF_HOME = (Resolve-Path '..\VLM_smoke\hf_cache').Path
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:PYTHONPATH = (Resolve-Path '..\..\Scripts').Path
$python = '..\..\.venv\Scripts\python.exe'
& $python -B ..\..\Scripts\vlm_concept_matcher.py --dataset Dataset --candidates classroom_candidates.json --output Results\vlm_report.json --training-output Results\vlm_activations.pt --max-frames-per-clip 4 --device cpu --local-files-only
& $python -B ..\..\Scripts\train_concept_layer.py train --activations Results\vlm_activations.pt --features Results\backbone_features.pt --split-json Results\split.json --output Results\concept_model.pt --device cpu --steps 500
& $python -B evaluate.py
& $python -B predict_concepts.py --stage3-export
```

Script `prepare_data.py` dùng để dựng lại bộ dữ liệu từ embedding gốc, CSV và thư mục chứa frame vào sandbox mới.

## Train lại bằng nhãn mềm sigmoid

`retrain_sigmoid.py` áp dụng sigmoid cho tensor `activations` trong file nhãn mềm CLIP. Script dùng cùng embedding VideoMAE, cùng tập chia 142/32/32 và cùng cấu hình huấn luyện để so sánh hai lần train. Kết quả nằm trong [Results/sigmoid_teacher](Results/sigmoid_teacher), gồm nhãn mềm đã biến đổi, checkpoint mới, JSON Stage 3 và báo cáo so sánh.

```powershell
Set-Location 'D:\AI\Research\Sandbox\CBM_videomae'
$env:PYTHONPATH = (Resolve-Path '..\..\Scripts').Path
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
..\..\.venv\Scripts\python.exe -B retrain_sigmoid.py
```

Nhãn mềm sau sigmoid nằm trong khoảng 0,5382–0,5845. Cả hai checkpoint được chọn ở bước 50. Trên cùng 32 clip test và cùng nhãn CLIP gốc, cosine-cubed là 0,3861 cho bản gốc và 0,3857 cho bản train bằng nhãn sigmoid. Trong JSON Stage 3 mới, `scores` là sigmoid của điểm do checkpoint mới dự đoán. `raw_scores` là điểm tuyến tính của checkpoint đó.
