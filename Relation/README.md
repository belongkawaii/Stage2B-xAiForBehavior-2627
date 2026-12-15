# Relation · Quan hệ quan sát được trong video lớp học

Tay đặt sát chai trên bàn. Khi nào có thể nói sinh viên có vẻ đang cầm chai? Hệ thống đo khoảng cách, theo dõi tay và chai qua nhiều khung hình, rồi kiểm tra chúng có di chuyển cùng nhau hay không. Nếu cả hai đứng yên từ đầu, chỉ riêng vị trí chưa đủ để kết luận cầm.

**Thử ngay** · [Mở trên Colab](https://colab.research.google.com/github/belongkawaii/Stage2B-xAiForBehavior-2627/blob/relation-predicates-v1/Relation/Relation.ipynb) · [Đọc cơ sở lý thuyết và luật](METHOD.md) · [Từ điển quan hệ](src/catalog.json) · [Câu tiếng Anh minh họa](phrases_en.csv)

![Luồng xử lý và hai ví dụ](flow.png)

[Sơ đồ có thể chỉnh sửa trong draw.io](flow.drawio)

## Chạy thử trong thư mục Relation

Dùng Python 3.11 hoặc 3.12. Ví dụ mặc định tạo 9 khung hình mô phỏng tay và chai cùng nâng lên. Không cần video, kết nối mạng hoặc thư viện bổ sung.

```sh
python src/run.py
python -m unittest discover -s src -v
```

Mỗi lượt tạo một thư mục riêng trong `outputs/`. Ở mốc 320 ms, ví dụ mô phỏng cho một ứng viên cầm. Dưới đây là các trường chính của một bản ghi.

```json
{
  "subject": "student_1/left_hand",
  "predicate": "holding",
  "object": "bottle/demo",
  "status": "True",
  "scope": "candidate",
  "evidence_start_ms": 0,
  "start_ms": 320,
  "end_ms": 320,
  "text_en": "The student's left hand appears to be holding the bottle."
}
```

## Chạy với MP4 riêng

Cần FFmpeg và FFprobe trong PATH. Chạy trong môi trường Python riêng. Thay `clip.mp4` bằng đường dẫn thật. Cờ `--download-models` cho phép tải ba mô hình MediaPipe từ Google, kiểm tra SHA-256 theo [danh sách](src/models.json) rồi lưu vào `models/`. Có thể dùng `--models` để chỉ tới thư mục đã có đủ tệp.

```sh
python -m pip install -r requirements.txt
python src/run.py --video clip.mp4 --download-models
```

Bản thử dành cho video có một sinh viên chính. FFmpeg đọc hình theo chiều pixel gốc, không tự xoay. Pose Landmarker ước lượng khớp, EfficientDet Lite2 tạo hộp vật và Face Landmarker cung cấp dấu hiệu hướng mặt. Luật sử dụng thời gian gốc, tọa độ, ID và mức hợp lệ của quan sát. Không cần huấn luyện thêm.

**Tùy chọn hỗ trợ.** Tạo `scene.json` nếu đã biết vị trí thật. Ví dụ dưới đây minh họa một điểm đầu bút và vùng giấy ở ảnh 224 × 224. Phải chọn lại cho video khác. Mốc frame bắt đầu từ 0, vùng ảnh dùng [trái, trên, phải, dưới] theo pixel.

```json
{"pen":{"frame":0,"hand":"right","tip":[135,192],"page":[100,186,164,207]}}
```

```sh
python src/run.py --video clip.mp4 --scene scene.json
```

Các trường tùy chọn khác gồm `teaching` (left, front hoặc right theo hướng trên ảnh đã xác nhận), `screen` (hộp màn hình) và `regions` (hai hộp `head` và `support` ở frame 0). Bỏ trường thiếu thông tin. Đánh dấu một vùng gần đầu chưa chứng minh có tiếp xúc hoặc ngủ.

## Đầu ra và cách ghép với Motion

- `relations.json` lưu những đoạn đạt, bộ ba quan hệ và câu tiếng Anh. Nhiều quan hệ có thể đồng thời đúng. Danh sách rỗng có `empty_reason`.
- `frames.jsonl` lưu từng phép xét, lý do và số đo. `True` là đạt, `False` là có căn cứ bác điều kiện cụ thể và `Unknown` là chưa đủ bằng chứng. Dò theo thư mục lượt chạy, `subject + predicate + object + frame_idx`. Khi mất ID hoặc đứt chuỗi, không điền tiếp kết quả trước đó.
- `start_ms` và `end_ms` là thời điểm mẫu đạt đầu và cuối, tính cả hai đầu. `evidence_start_ms` có thể sớm hơn thời điểm xác nhận. Không suy rộng một mẫu thành cả khoảng quan sát.
- MP4 tạo thêm số đo trung gian trong thư mục lượt chạy. Giữ các tệp này cục bộ. Chỉ dùng `relations.json` và `frames.jsonl` làm đầu ra chuẩn 1.0.

Muốn gắn khóa video hiện tại của nhóm, truyền thêm `--motion-index` trỏ đến thư mục có ba tệp `{train,val,test}_motion_index.csv` và `--dataset-root` trỏ đến thư mục gốc video. Dùng đường dẫn tương đối để tra đúng `split`, `sample_id` và `relative_path`. Nếu chưa tra chỉ mục, các trường này có giá trị null. Tên tệp, nhãn thật và split không tham gia tính quan hệ.

`alignment = clip_only` chỉ xác nhận khóa video. Để dùng tọa độ Motion thay cho pose hiện tại, cần kiểm tra người được theo dõi, tên khớp, bên trái/phải theo cơ thể, hệ pixel, độ tin cậy và ánh xạ frame theo thời gian. Tầng tổng hợp hành vi sẽ được hai nhánh thực hiện sau. Cần tránh tính hai lần cùng tín hiệu cổ tay.

## Phạm vi bản thử

- 7 quan hệ đã chạy tự động trên những loại cặp được hỗ trợ. Hai quan hệ về đầu bút cần người chọn điểm và vùng. `tapping` và `swiping` mới có định nghĩa.
- [Bảng đếm thử nghiệm](pilot_counts.csv) tổng hợp 15 clip, 2.251 frame. Hai lượt hỗ trợ trên cùng bộ clip được ghi riêng. Đơn vị đếm là một quan hệ trên một cặp trong một frame. Các số đếm chưa đo độ chính xác.
- Video nghiên cứu, tọa độ gốc, tệp trọng số và chỉ mục riêng của nhóm không đi kèm. Có thể tái hiện ví dụ mô phỏng và chạy video của mình. Muốn tái hiện bảng đếm cần đúng dữ liệu nghiên cứu và vùng đã chọn.
- Các mã 5xx trong tên tệp chỉ bước nghiên cứu ban đầu. [run.py](src/run.py) điều phối đầu vào, [observations.py](src/observations.py) ghép số đo, [predicates.py](src/predicates.py) tính quan hệ và gom đoạn. [Bài kiểm thử](src/test_predicates.py) dùng dữ liệu mô phỏng.
