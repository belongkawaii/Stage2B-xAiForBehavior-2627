# VLM_RelationNew

Sandbox Object độc lập: đọc video RGB hoặc chuỗi frame RGB, phát hiện đồ vật quan trọng trong vùng phía trước người học được chọn, kiểm chứng crop bằng CLIP và gán ID qua thời gian. Đầu ra gồm bbox theo ảnh gốc, tên Object được chấp nhận, nhãn detector thô, track ID, thời gian và trạng thái quan sát.

Tám Object bật mặc định: **Bottle, Cup, Smartphone, Laptop, Computer mouse, Pen, Book, Notebook**. Desk và Chair bị tắt tracking; định nghĩa của chúng vẫn tham gia so khớp CLIP như concept đối chứng. Nhánh mặc định dùng **Grounding DINO Tiny**, nhận query văn bản cho từng loại vật. Pen và Notebook đã có query riêng; khả năng tạo proposal zero-shot cần được kiểm chứng trên ảnh thực, chưa phải cam kết độ chính xác.

Luồng này không chạy Relation Layer, Qwen participation labels, Medoid, Motion Clustering, VideoMAE, pose hoặc luật tay–miệng. Các kết quả Object được giữ để bước Relation riêng có thể sử dụng sau.

```mermaid
flowchart TD
    RGB["Video / frame RGB"] --> DET["Grounding DINO: query Object + person → bbox"]
    DET --> SUBJECT["Chọn một người học từ person bbox"]
    SUBJECT --> ROI["Vùng làm việc phía trước theo ảnh 2D"]
    DET --> IMPORTANT["Proposal của Object quan trọng"]
    ROI --> FRONT["Tâm bbox trong vùng + phần diện tích trong vùng ≥ 0.5"]
    IMPORTANT --> FRONT
    FRONT --> CLIP["CLIP crop: cosine ≥ 0.20 + global margin ≥ -0.02"]
    VOC["Toàn vocabulary, gồm Desk / Chair đối chứng"] --> CLIP
    CLIP --> ACCEPT["Chỉ Object được chấp nhận"]
    ACCEPT --> TRACK["Ghép instance theo concept + hình học + appearance"]
    TRACK --> OUT["Frame JSONL + tracks + preview / video"]
```

## Phần tái sử dụng và phần mới

| Thành phần | Nguồn / thay đổi |
| --- | --- |
| 10 Object concepts | Giữ ID, tên và định nghĩa từ `LLM_Relation/Results_object_v2/object_candidates.json`, cũng là đầu vào Unified; 8 concept bật tracking, Desk/Chair làm đối chứng |
| CLIP ViT-B/32 và 3 prompt Object | Tái sử dụng cách so khớp của `Research/Scripts/vlm_concept_matcher.py`; áp dụng cho từng bbox crop thay cho trung bình cả clip |
| Ghép instance | Mở rộng ý tưởng IoU/vận tốc trong `BottleTracker` của Unified: Hungarian một-một, appearance CLIP, nhiều loại vật và lost records |
| Đọc frame / xuất JSON | Giữ thứ tự số học, bổ sung video decoder, chỉ số nguồn và FPS rõ ràng |
| Grounding DINO Tiny | Detector mới, dùng query văn bản để tạo bbox; không phải checkpoint Relation cũ |
| EfficientDet-Lite2 / YOLO26s | Giữ làm backend đối chiếu, chỉ chạy khi chọn tường minh |

`reused_sources.json` lưu đường dẫn, SHA256 và phạm vi tái sử dụng. Các sandbox cũ và model dùng chung được đọc, không bị sửa. Object model VideoMAE cấp clip không cung cấp bbox hoặc instance ID nên không được dùng làm detector. Ollama không cần chạy vì vocabulary Object đã có.

## Nguyên nhân bỏ sót chai đang cầm

Chẩn đoán `drinking/drinking (16)` cho thấy EfficientDet-Lite2 ở threshold `0.3` chỉ có proposal Bottle cho chai đang cầm trên 1/18 ảnh; threshold `0.15` cho 2/18 ảnh. So sánh tiled views ở 4 ảnh đại diện không tìm thêm chai đó. Một số frame chỉ tạo proposal Cup cho phần chai được nâng, trong khi CLIP chọn Bottle. Hạ ngưỡng, tăng crop hoặc sửa tracker vì vậy chưa giải quyết đầy đủ thiếu bbox từ detector.

YOLO26s được thử như backend đối chiếu nhưng lượt thử chưa cung cấp đủ bằng chứng rằng nó giữ được chai đang nâng xuyên suốt clip, nên không được chọn làm nhánh mặc định. Đổi checkpoint hoặc tăng kích thước inference cần được đo lại trên chai đang cầm, thay vì suy chất lượng từ tổng số chai trên bàn được phát hiện.

Grounding DINO đã tạo proposal cho chai đang cầm ở các frame đại diện được kiểm tra. Bằng chứng cuối phải đến từ kết quả chạy đầy đủ và đối chiếu reference; không suy coverage toàn clip từ một vài frame. Cấu hình mặc định mới là inference size `640`, proposal threshold `0.20`, rồi áp dụng lọc người học, vùng ảnh và CLIP trước tracker.

Prototype CSRT/KCF/optical flow được giữ trong `Results/diagnostics_hand_bottle` để chẩn đoán và **không tích hợp vào pipeline**. Các phương pháp đó có thể trôi lên mặt hoặc mép chai khi chai xoay; CLIP vẫn có thể chấp nhận crop sai vị trí. Pipeline chỉ xuất bbox đo được bởi detector ở frame hiện tại. Mất dấu xuất `bbox=null`, không biến dự đoán chuyển động thành phép đo.

Video gốc đã xác minh ở `Document/dataset/EduAction-A-college-student-action-dataset-for-classroom-attention-estimation/drinking/drinking (16).mp4`: **224×224, 25 FPS, 88 frame**. Bộ 18 JPG lấy mẫu mỗi 5 frame, có offset: ảnh thứ `i` tương ứng native frame `2 + 5*(i-1)`. Chạy video gốc giữ nhiều quan sát thời gian hơn; resize inference không tạo thêm chi tiết ảnh nguồn.

## Model và dependency

Grounding DINO được đọc từ thư mục local:

```text
Research/Sandbox/VLM_RelationNew/Models/grounding-dino-tiny
```

Checkpoint nguồn: `IDEA-Research/grounding-dino-tiny`, revision cố định:

```text
a2bb814dd30d776dcf7e30523b00659f4f141c71
```

SHA256 của `model.safetensors`:

```text
1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3
```

Thư mục này có model, processor/tokenizer và `model_manifest.json` từ bước chuẩn bị. Pipeline dùng tài sản local; không tự tải checkpoint khi chạy inference. Notebook có bước tải model công khai theo revision, kiểm tra file/hash rồi tải local để chạy.

Nhánh chính cần torch, torchvision tương thích, transformers, Pillow, NumPy, SciPy và OpenCV. **Không cần Ultralytics hoặc MediaPipe cho Grounding DINO.** `requirements.txt` mô tả môi trường mới; khi dùng môi trường hiện có hoặc Colab, giữ cặp torch/torchvision tương thích thay vì cài thay torch GPU bằng bản CPU. Máy Windows hiện dùng torch `2.13.0+cpu`; torchvision tương ứng `0.28.0` nằm trong `.deps_yolo` đã chuẩn bị.

Tên `.deps_yolo` là đường dẫn dependency lịch sử. `--vision-deps` nhận thư mục vision dependency tùy chọn đó; `--yolo-deps` vẫn là alias tương thích. Có thể dùng thư viện đã cài trong môi trường khi không cần thư mục riêng.

## Chạy trên máy Windows hiện tại

Dùng video gốc để giữ toàn bộ quan sát:

```powershell
Set-Location 'D:\AI\Research'
& '.\.venv\Scripts\python.exe' -B '.\Sandbox\VLM_RelationNew\run_objects.py' `
  --detector grounded `
  --video 'D:\AI\Document\dataset\EduAction-A-college-student-action-dataset-for-classroom-attention-estimation\drinking\drinking (16).mp4' `
  --output '.\Sandbox\VLM_RelationNew\Results\my_grounded_video' `
  --preview --annotated-video
```

Chạy trên bộ 18 frame để so sánh với kết quả cũ:

```powershell
Set-Location 'D:\AI\Research'
& '.\.venv\Scripts\python.exe' -B '.\Sandbox\VLM_RelationNew\run_objects.py' `
  --video-id 'drinking/drinking (16)' `
  --output '.\Sandbox\VLM_RelationNew\Results\my_grounded_frames' `
  --preview
```

`--detector grounded` là mặc định. Các đường dẫn mặc định khác:

```text
Research/.venv/Scripts/python.exe
Research/Models/clip-vit-base-patch32
Research/Sandbox/VLM_RelationNew/Models/grounding-dino-tiny
Research/Sandbox/VLM_RelationNew/.deps_yolo
```

Mỗi lần chạy chọn output **mới** trong sandbox. Dùng `--video` lặp lại cho nhiều video; `--video-id` cho clip dưới `--dataset`; `--clip` cho trực tiếp thư mục frame; `--all-clips` cho mọi clip trong dataset. `--max-frames` giúp chạy thử ít frame trước.

`--device cuda` chọn GPU cho CLIP; detector theo device đó khi `--detector-device auto`. Có thể chọn riêng `--detector-device cpu` hoặc `cuda`. CPU chạy được nhưng Grounding DINO theo từng frame sẽ chậm hơn GPU. Mặc định: `--detector-imgsz 640`, `--detection-threshold 0.2`, `--max-age 12`. NMS detector dùng `0.4`; NMS sau khi xác nhận concept dùng `--verified-nms-iou 0.35` và loại box bao phủ ít nhất 85% box nhỏ hơn, giúp tránh hai ID cho các phần chồng nhau của cùng chai.

Video được đọc qua OpenCV. `--annotated-video` cần FPS hợp lệ trong video hoặc `--fps` đã biết. Frame folder không có FPS xuất timestamp `null`. Với bộ JPG đã lấy mẫu, chỉ cung cấp tốc độ của chuỗi ảnh đó; không gán `25 FPS` của video gốc cho chuỗi JPG khoảng `5 FPS`.

Các backend cũ được chọn tường minh để đối chiếu:

```powershell
& '.\.venv\Scripts\python.exe' -B '.\Sandbox\VLM_RelationNew\run_objects.py' `
  --video-id 'drinking/drinking (16)' `
  --detector yolo `
  --object-model '.\Sandbox\VLM_RelationNew\Models\yolo26s.pt' `
  --detector-imgsz 960 --detection-threshold 0.12 `
  --output '.\Sandbox\VLM_RelationNew\Results\my_yolo_comparison' --preview
```

YOLO cần Ultralytics riêng. EfficientDet dùng `--detector efficientdet`, file `LLM_Relation_BodyPart/Models/efficientdet_lite2.tflite` và `--mediapipe-deps` trỏ đến `.deps` BodyPart. MediaPipe chỉ cần cho backend này. Không dùng kết quả EfficientDet để khẳng định chất lượng của backend Grounding DINO.

## Một file chạy trên Google Colab

`Colab/VLM_RelationNew_Colab.ipynb` đóng gói chương trình và vocabulary trong một notebook. Upload một file này vào Colab, chọn GPU nếu có và chạy các cell theo thứ tự. Notebook dùng Grounding DINO + CLIP, chuẩn bị model đã cố định revision/hash và không cần thư mục Unified, Ultralytics hoặc MediaPipe.

Ba chế độ `INPUT_MODE`:

- `upload_video`: chọn một video RGB từ máy.
- `drive_video`: đọc video từ đường dẫn Google Drive.
- `drive_frames`: đọc thư mục frame có số từ Google Drive.

Notebook kiểm tra GPU/CPU, giữ bộ torch/torchvision tương thích của runtime, lưu artifact và cho tải ZIP hoặc lưu vào Drive. Kiểm tra notebook local xác minh mã đóng gói; chỉ gọi là đã chạy trên Colab khi đã có lượt thực thi thật trong runtime Colab.

## Chọn người học và vùng ảnh

Pipeline chọn một người học nổi trội từ bbox `person`, rồi khóa theo vị trí/kích thước. Nếu không thấy hoặc chưa chọn chắc chắn, frame đó không có Object mới được chấp nhận. Track cũ có thể có record `lost`; bbox cũ chỉ nằm trong trường lịch sử.

Có thể khai báo `--subject-box x1 y1 x2 y2` chuẩn hóa `[0,1]` nếu vị trí người học cố định. Đây là bbox tĩnh do người dùng chọn, không phải tự nhận diện người học ở mỗi frame.

Với bbox người học rộng `w`, cao `h`, vùng làm việc mở ngang mỗi bên `0.12w`, từ `y1 + 0.20h` đến `y2 + 0.15h`, cắt theo biên ảnh. Object cần có tâm trong vùng và phần diện tích bbox nằm trong vùng ít nhất `--front-overlap 0.5`.

Đây là heuristic **ảnh 2D**, chưa đo chiều sâu, hướng nhìn hoặc vị trí phía trước cơ thể trong 3D. Vật nền có hình chiếu chồng vùng có thể lọt qua; cần nhãn độc lập để đánh giá.

## So khớp Object và tạo track

`--include-concept` thu hẹp trong tám concept quan trọng bằng tên hoặc ID. Ví dụ `--include-concept Bottle --include-concept O003`. Nó không bật lại Desk/Chair; `--scope all` không được hỗ trợ.

| Object | Query / nhãn dùng để mapping |
| --- | --- |
| Bottle | bottle |
| Cup | cup |
| Smartphone | cell phone |
| Laptop | laptop |
| Computer mouse | mouse |
| Pen | pen |
| Book | book |
| Notebook | notebook |
| Desk / Chair | Tắt tracking, giữ đối chứng CLIP |

Grounding DINO tạo proposal theo query. Pen/Notebook có thể được hỏi trực tiếp, nhưng proposal zero-shot vẫn có thể thiếu hoặc sai. Các backend COCO cũ không có class Pen/Notebook tương ứng; `detector_coverage.json` mô tả khả năng mapping của backend đang chạy.

CLIP so khớp crop với concept tương thích và chấm toàn vocabulary, gồm Desk/Chair. Bottle/Cup được phép sửa nhãn có giới hạn nếu concept thắng CLIP nằm trong nhóm này, đang bật và đạt các ngưỡng. `concept_assignment`, `raw_compatible_concept_id` và `raw_compatible_similarity` giữ bằng chứng trước/sau sửa. `detector_label` và `detector_score` luôn giữ kết quả thô; `association_label` dùng concept được chấp nhận để ghép ID.

Điều kiện trước tracker:

- Proposal đạt `--detection-threshold 0.20` và lọc vùng người học.
- Concept được chấp nhận và global-best CLIP đều nằm trong nhóm Object đang chọn.
- `clip_similarity >= --min-clip-similarity 0.20`.
- `clip_global_margin >= --min-global-margin -0.02` khi có đối chứng.
- `clip_margin >= --min-clip-margin 0.0` khi có nhiều concept tương thích.

`clip_global_margin` là điểm concept được chọn trừ điểm đối thủ tốt nhất trên toàn vocabulary. Dung sai `-0.02` cho phép gần hòa giữa Object đang chọn; global-best là Desk/Chair hoặc concept tắt thì luôn loại. `clip_margin` dùng nhóm tương thích; một ứng viên có margin `null`. Cosine CLIP là số đo so khớp, không phải xác suất.

Object bị loại không vào tracker hay preview; `filter_rejection_counts` ghi lý do. `class` dùng tên concept đã chấp nhận, `detector_label` giữ nhãn thô. Tham số vùng, detector, CLIP và tracking vẫn cần hiệu chỉnh trên development set độc lập.

## Đầu ra

```text
Results/<run>/
  run_manifest.json         # completed / failed, tham số, phiên bản, hash model/code
  object_candidates.json   # snapshot Object
  detector_coverage.json
  object_tracks.json        # chỉ mục các video và đường dẫn JSONL
  clips/0001/
    frames.jsonl            # một dòng cho mỗi frame được xử lý
    tracks.json             # vòng đời các instance
    preview.jpg             # --preview
    annotated.mp4           # --annotated-video
```

Mỗi frame ghi `frame_index`, `timestamp_seconds`, `image_size`, `subject`, lý do lọc và mảng `objects`. Object quan sát được có `track_id`, `class`, bbox, raw detector label/score, CLIP scores, accepted concept, `valid=true`, `state="observed"`. `valid` xác nhận có phép đo vượt các bộ lọc, không xác nhận đúng với ground truth.

`bbox=[x1,y1,x2,y2]` theo pixel ảnh RGB gốc; `bbox_normalized` chia theo kích thước ảnh. `track_id` chỉ duy nhất trong một video; ghép `(video_id, track_id)` làm khóa instance. ID concept chỉ loại vật, không định danh một chai cụ thể.

Khi mất dấu: `valid=false`, `state="lost"`, `bbox=null`, acceptance và score hiện tại null. `last_observed_bbox`, `last_seen_frame`, `last_*` chỉ là lịch sử. Sau khi quá tuổi track, instance cũ kết thúc; xuất hiện lại được cấp ID mới. Chỉ dùng index có `status="completed"` cho bước sau; `.partial` là dữ liệu chưa hoàn tất.

Frame folder giữ số cuối tên ảnh; video dùng index `0,1,2,…`. Stride không đánh lại số. Timestamp video theo FPS tốc độ cố định; chưa xuất presentation timestamp riêng cho video variable-frame-rate. `--max-age` tính bằng chênh lệch index nguồn: mặc định `12`, tương đương `0.48s` ở 25 FPS. CLI yêu cầu `max_age >= stride`; frame bị bỏ qua không được nội suy thành quan sát. Khi tìm lại một phép đo sau khoảng mất dấu, tracker xét cả vị trí đo cuối và dự đoán vận tốc, đồng thời giữ các điều kiện class/appearance và ghép một-một.

Ghép track dùng concept được chấp nhận, vận tốc/IoU, khoảng cách tâm và appearance CLIP theo Hungarian một-một. Mất dấu dài, vật giống hệt nhau, đổi concept hoặc camera chuyển mạnh vẫn có thể làm tách ID. Không thay số đo detector bằng bbox dự đoán.

## Kiểm chứng chai đang cầm

```powershell
Set-Location 'D:\AI\Research\Sandbox\VLM_RelationNew'
& '..\..\..\.venv\Scripts\python.exe' -B -m unittest discover -s tests -v
```

Hai lượt chạy detector thật đã hoàn tất tại `Results/hand_bottle_grounded_frames` (18 ảnh) và `Results/hand_bottle_grounded_video` (toàn bộ 88 frame video gốc). Sau khi sửa lọc box trùng và phục hồi ID, phép đo detector đã lưu được đưa lại qua CLIP/NMS/tracker hiện tại bằng `Evaluation/replay_verified_measurements.py`; kết quả cuối là `Results/hand_bottle_final_frames_v2` và `Results/hand_bottle_final_video_v2`. Manifest ghi rõ nguồn/hash và việc tái sử dụng các proposal đã được chấp nhận, không ghi là chạy detector mới. Tọa độ phép đo được giữ nguyên; CLIP được tính lại từ ảnh RGB thật và ID được cấp lại. [Results/latest.json](Results/latest.json) trỏ đến các kết quả cuối.

| Đối chiếu chai đang cầm | Trước sửa | Sau sửa |
| --- | --- | --- |
| 18 ảnh reference | 1/18 frame khớp | 17/18 frame khớp; cùng ID `O001`; frame 15 vẫn mất dấu |
| 18 thời điểm reference trong video gốc | 1/18 ảnh baseline | 16/18 thời điểm khớp; cùng ID `O001`; thời điểm ứng với ảnh 15–16 vẫn mất dấu |
| Video đầy đủ | Chưa có detector tốt cho chai nâng | Đã xử lý 88 frame; track `O001` có 67 quan sát thật, frame còn thiếu giữ `bbox=null` |
| Unit/integration tests | — | 126/126 đạt |
| Notebook tự chứa | — | 8 tests notebook đạt; payload độc lập đã chạy thật một frame RGB trên CPU |

Đây là kết quả của clip kiểm tra và bộ bbox thủ công xấp xỉ dưới đây, không phải mAP/F1 hay độ chính xác toàn bộ dataset. [Ảnh kết quả](Results/hand_bottle_final_frames_v2/clips/0001/preview.jpg), [so sánh ảnh mẫu](Results/hand_bottle_final_frames_v2/comparison.json), [so sánh video](Results/hand_bottle_final_video_v2/comparison.json), [kiểm chứng notebook](Colab/validation.json).

`Evaluation/hand_bottle_drinking16_reference.json` chứa 18 bbox **vẽ thủ công xấp xỉ** cho chai đang cầm, độc lập với proposal của detector. Đây không phải annotation chính thức hay benchmark toàn dataset. `Evaluation/evaluate_hand_bottle.py` so bbox Bottle quan sát được với reference ở IoU ≥ `0.25`, nên chai trên bàn không được tính là tìm đúng chai đang nâng.

```powershell
& '..\..\..\.venv\Scripts\python.exe' -B '.\Evaluation\evaluate_hand_bottle.py' `
  --reference '.\Evaluation\hand_bottle_drinking16_reference.json' `
  --baseline '.\Results\important_front_objects\object_tracks.json' `
  --improved '.\Results\hand_bottle_final_frames_v2\object_tracks.json' `
  --output '.\Results\hand_bottle_final_frames_v2\approximate_reference_comparison.json'
```

Evaluator ánh xạ 18 reference frame sang video bằng offset/stride đã xác minh. Mẫu số coverage luôn là 18 ảnh reference; 88 frame video được báo riêng, không làm tăng mẫu số hoặc tự tạo thêm nhãn. Báo cáo gồm frame tìm đúng/bỏ sót, các track ID khớp chai đó, số ID, chuỗi reference liên tiếp và tỷ lệ của ID chiếm nhiều nhất. Chỉ số này phục vụ chẩn đoán clip; kết quả cuối lấy từ JSON của lượt đã hoàn tất.

Smoke kiểm tra thực thi/schema/ID. Đánh giá chất lượng tổng quát vẫn cần nhãn độc lập, tiêu chí rõ ràng và tập test tách khỏi dữ liệu chọn cấu hình. Bằng chứng một clip hoặc vài frame không đủ để khẳng định detector mới chính xác trên mọi video.
