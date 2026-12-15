# Bộ quan hệ độc lập cho 7 tình huống

Một sinh viên cầm bút và ngẩng đầu về phía bảng. Có lúc đầu bút nằm trong vùng giấy nhưng đứng yên. Có lúc đầu bút di chuyển. Nếu chỉ được chọn một hành vi từ đầu, ta mất thông tin về tay hoặc hướng đầu. Relation giữ từng quan sát cùng thời điểm, để nhóm có thể xem lại căn cứ.

**Bản thử 1.0 · 15/12/2026.** Có 11 tên quan hệ tiếng Anh. Bảy quan hệ đã được tính từ số đo tự động của 15 clip. Hai quan hệ về đầu bút cần người đánh dấu ban đầu. Hai thao tác điện thoại mới có định nghĩa. Việc một luật đã chạy chỉ cho biết phần mềm đã tính được điều kiện đó.

[Chạy thử](README.md) · [Từ điển tiếng Anh](src/catalog.json) · [Cụm từ và câu mẫu tiếng Anh](phrases_en.csv) · [Sơ đồ chỉnh sửa](flow.drawio) · [Bảng kết quả](pilot_counts.csv)

## 1. Luồng hoạt động

![Sơ đồ luồng xét từng cặp và ví dụ C15, C03](flow.png)

**Cách đọc.** Chọn hai thực thể A, B trên cùng ảnh, đo quan hệ của chúng và lưu mốc thời gian. Một thực thể có thể là cổ tay, chai, đầu bút, vùng giấy, đầu người, một người khác hoặc vùng giảng dạy đã xác nhận. Vì vậy, nhóm vẫn có thể đo quan hệ giữa hai bộ phận khi không phát hiện vật ngoài cơ thể. Cần đủ điểm để mô tả đúng hai bộ phận đó.

- **Một cặp, nhiều câu hỏi.** Tay có gần chai ngay lúc này không? Tay đã ở gần suốt một đoạn chưa? Cổ tay và chai có di chuyển cùng nhau không? Từ “độc lập” ở đây nghĩa là mỗi quan hệ có bản ghi riêng và có thể dùng lại giữa các nhãn. Các quan hệ có thể dùng chung số đo và phụ thuộc nhau về logic.
- **Ba kết quả.** Với một cặp đã xác định, `True` là đạt điều kiện, `False` là quan sát đủ để bác điều kiện cụ thể, `Unknown` là thiếu căn cứ. Ví dụ, hai vật đứng yên không cho biết chúng có cùng di chuyển khi được nhấc lên. Vì vậy luật đồng chuyển động trả `Unknown`. Một điều kiện bị bác không phủ định cả hành vi.
- **Không có đích.** Không tự tạo ID người, bút hoặc bảng. Bỏ qua cặp chưa xác lập. Nếu toàn clip không có quan hệ đạt, lưu `relations: []` cùng lý do. Khi biết cặp mà mất dấu, giữ `Unknown` trong dữ liệu từng frame. Chỉ phát câu khẳng định cho đoạn `True`. Câu ứng viên dùng từ “appears” hoặc diễn đạt mức phù hợp.
- **Bằng chứng hỗ trợ.** Mắt nhắm, tư thế cúi, hàm chuyển động và chuyển động đầu ít là thuộc tính theo thời gian của một người. Có thể giữ chúng trong bảng đo. Không tạo một vật giả để biến chúng thành bộ ba. Các tín hiệu này chưa nằm trong danh sách quan hệ xuất ra.

Cách ghi `(subject, predicate, object)` kèm thời gian dựa trên [bài toán phát hiện quan hệ trong video](https://videorelation.nextcenter.org/mm20-gdc/task1). Việc cho phép bộ phận và vùng ảnh làm hai đầu của cặp, ba trạng thái và các luật dưới đây là thiết kế thử của nhóm. Các bước gồm ghép cặp, đo đặc trưng, `Primitive Predicate Grounding`, `Rule-based Logic`, gom đoạn, xuất bộ ba và câu.

## 2. Bảy tình huống cần quan sát gì?

Bảng này dùng để thiết kế phép đo và giải thích kết quả. Chương trình xét các cặp có dữ liệu trên mọi clip. Tên lớp, thư mục chứa clip và nhãn thật không tham gia tính quan hệ. Các quan hệ cùng dòng có thể xuất hiện ở các thời điểm khác nhau.

| Tình huống | Quan hệ cần xét | Cách hiểu và giới hạn |
|---|---|---|
| `writing` | `near`, `stays_near`, `co_moving_with`, `holding` giữa tay và bút. `inside_region`, `moving_over` giữa đầu bút và giấy. | Tìm chuyển động của đầu bút trong vùng giấy và bằng chứng tay điều khiển đúng bút đó. Bút rê trên không, chỉ vào chữ hoặc giấy bị kéo đi đều có thể tạo chuyển động. Khi viết, ngón có thể cử động dù cổ tay ít di chuyển. Đừng bắt buộc phải thấy pha nhấc bút. |
| `drinking` | `near`, `stays_near`, `co_moving_with`, `holding` cho tay và chai. `approaching`, `near`, `stays_near`, `moving_away_from` cho chai và miệng. | Khi thấy đủ diễn biến, so thời điểm tay và chai cùng nâng, chai gần miệng rồi rời đi. Hướng lên đọc từ độ dịch chuyển theo trục dọc. Nếu clip bắt đầu giữa chừng, chỉ giữ những quan hệ thực sự thấy. Hạ chai là thông tin bổ sung. |
| `play_phone` | `near`, `stays_near`, `co_moving_with`, `holding`, `facing`, `tapping`, `swiping`. | Điện thoại có thể nằm trên bàn. Tách hướng đầu, việc cầm máy và thao tác ngón. Ngón trùng hình chiếu màn hình chưa chứng minh có chạm. Bản chạy hiện chỉ xét tay gần máy và hướng đầu phù hợp. |
| `watch_computer` | `facing` giữa đầu và màn hình hoặc laptop, kèm thời gian duy trì. | Không cần bàn tay ở sát máy. Nếu chỉ có hộp bao laptop, nói “laptop”. Muốn nói “screen” cần biết vùng màn hình. Cúi đọc tài liệu trước máy có thể cho cùng hướng đầu. |
| `lecture` | `facing` giữa đầu và vùng giảng dạy đã biết. | Xem tư thế phù hợp với nghe giảng. Có thể nhìn giảng viên, bảng hoặc slide rồi quay lại sau lúc ghi chép. Với ảnh cắt riêng một người và chưa biết hướng giảng dạy, không tự lấy phía trước làm bảng. |
| `sleeping` | `near`, `stays_near` giữa đầu và tay, cẳng tay hoặc vùng đỡ nếu nhìn thấy. | Có thể không có cặp nào. Chống cằm và ngồi im vẫn có thể đang thức. Không bắt buộc bàn, túi hoặc ghế. Mắt bị che thì giữ chưa rõ trạng thái mắt. |
| `talking` | `facing` giữa đầu và người khác nếu có. | Có thể không có đích trong khung hình. Hướng đầu có thể xuất hiện ở cả người nói lẫn người nghe. Giữ dao động hàm riêng. Khi nhóm chưa chốt tín hiệu mắt, môi hoặc âm thanh, chưa suy ra đang nói hay nói với ai. |

**Quy ước của nhóm.** Giữ mọi quan hệ đồng thời. Chỉ khi tầng tổng hợp sau này cần một nhãn chính và đủ căn cứ cho cả viết lẫn nghe giảng, nhóm ưu tiên `writing`. Chưa có ưu tiên cho cặp khác. Bản này không cộng trọng số và không chọn nhãn cuối.

## 3. Cách xác định 11 quan hệ

**Đơn vị.** Mỗi tọa độ được đo bằng pixel trên cùng ảnh gốc. Gọi S là khoảng cách giữa hai vai. Cùng một khoảng cách thật có thể chiếm nhiều pixel hơn khi người ngồi gần camera, nên nhóm chia một số khoảng cách cho S. Nếu thiếu vai, không dùng số đo cần S. Khi người xoay nghiêng, S có thể co lại và làm tăng tỉ số. Phép đo không cần S vẫn có thể chạy.

### Vị trí và hướng ở một frame

| Tên xuất | Dấu hiệu để ghi True | Vì sao và khi nào cần dè chừng? |
|---|---|---|
| `near` | Đo đoạn ngắn nhất từ điểm đến hộp. Với tay, cổ tay cách hộp ≤ 0,15 S, hoặc ≤ 0,35 S và ít nhất 2/3 điểm ngón cách hộp ≤ 0,15 S. Với miệng, đo từ trung điểm hai khóe miệng đến hộp chai, ngưỡng 0,15 S. | Cổ tay nằm sau các ngón. Hai điểm ngón giúp nhận ra bàn tay bên rìa vật. Trong vùng cần bỏ phiếu, nếu điểm mất có thể làm đổi kết quả, trả `Unknown`. Khoảng cách bằng 0 chỉ cho biết điểm nằm trong hình chiếu hộp. |
| `inside_region` | Với trang hình chữ nhật, kiểm tra x nằm giữa biên trái và phải, y giữa biên trên và dưới, kể cả biên. Cần điểm và vùng cùng hệ tọa độ. | Đây là phép thử hình học. Đầu bút có thể ở trên không. Nếu trang di chuyển thì cần cập nhật vùng trang trước khi đo tiếp. |
| `facing` | So hướng mặt ước lượng với hướng tới đích. Với thiết bị, xét lệch ngang và độ cúi. Với người khác, phiên bản hiện chỉ xét hướng quay trái hoặc phải. Với vùng dạy, cần biết hướng thật trước. | Đây là dấu hiệu tương thích về hướng đầu trên ảnh. Nhiều người, điện thoại hoặc sách có thể nằm cùng phía. Các đích phù hợp được lưu riêng, không suy ra đích nhìn duy nhất. |

**Cách tính khoảng cách.** Với điểm (x,y) và hộp có biên trái L, trên T, phải R, dưới B, lấy `dx = max(L − x, 0, x − R)` và `dy = max(T − y, 0, y − B)`. Khoảng cách là `√(dx² + dy²)`. Chọn mép gần nhất vì tay có thể chạm cạnh một vật lớn khi vẫn ở xa tâm của vật.

**Trường hợp C12.** Khi có người chọn vùng đầu và vùng có thể đỡ đầu, nhóm xấp xỉ đầu bằng elip. Dùng điểm gần tâm đầu nhất trong vùng thứ hai. Chia độ lệch ngang và dọc cho chiều rộng và chiều cao đầu, lấy độ dài vector rồi trừ 0,5 và chặn dưới ở 0. Giá trị ≤ 0,10 được xem là gần. Cần ít nhất ba điểm theo dõi còn tin cậy ở mỗi vùng. Hình elip giảm ảnh hưởng các góc trống của hộp đầu. Đây là phép đo khác đơn vị với khoảng cách tay–vật. Xem [mã đo](src/regions.py).

### Diễn biến qua nhiều frame

Bản thử lấy khoảng lịch sử ngắn nhất bao phủ **ít nhất 300 ms**, có ≥ 6 mẫu liên tiếp, cùng cặp và không có bước thời gian > 100 ms. Mốc 300 ms kế thừa thử nghiệm nâng chai để giữ chuyển động ngắn. Sáu mẫu cho phép ước lượng xu thế từ nhiều điểm. Giới hạn bước thời gian tránh bắc cầu qua đoạn mất dấu. Đây là cấu hình chung ban đầu cần đánh giá riêng cho từng loại cặp. Mất ID thì tách chuỗi. Các luật tức thời vẫn được xét.

| Tên xuất | Điều kiện trong cửa sổ | Cơ sở và giới hạn |
|---|---|---|
| `approaching` | Khoảng cách giữa hai điểm ở cuối trừ ở đầu, chia S cuối. Kết quả ≤ −0,06. | Khoảng cách ròng giảm. Chưa thể biết bên nào chủ động tiến tới. Với chai, dùng tâm hộp để tránh khoảng cách tới cạnh bị kẹt ở 0 khi hai hình đã chồng nhau. |
| `moving_away_from` | Cùng phép đo, kết quả ≥ +0,06. | Khoảng cách ròng tăng. Di chuyển vòng rồi quay lại có thể cho thay đổi nhỏ. Hai phép thử đều có thể `False`. |
| `stays_near` | Mọi mẫu đều có `near = True`. Nếu thiếu lịch sử hoặc có mẫu chưa rõ, giữ `Unknown`. Nếu đủ mẫu xác định và có mẫu xa thì `False`. | Phân biệt một lần lướt qua và một đoạn ở gần. Cấu hình nghiêm ngặt này nhạy với lỗi theo dõi. Chưa khẳng định tiếp xúc, đứng yên hay tựa đầu. |
| `co_moving_with` | Cả cổ tay và tâm vật dịch chuyển ≥ 0,06 S, lệch hướng ≤ 30°, tỉ số quãng ngắn trên dài ≥ 0,5 và độ phân tán tương đối ≤ 0,5. | Khi hai điểm gắn với nhau, hướng thường giống nhau và khoảng lệch khá ổn định. Nếu cả hai gần đứng yên, hướng không đáng tin nên giữ `Unknown`. Camera rung có thể tạo đồng chuyển động giả. |
| `moving_over` | Điểm đầu bút ở trong vùng giấy suốt cửa sổ. Tổng quãng đường đi qua các mẫu nằm trong khoảng 0,035–0,65 S cuối. | Bút đưa qua rồi trở lại vẫn có tổng đường đi lớn dù hai đầu gần nhau. Mức dưới lọc rung nhỏ. Trên mức trên, nghi mất dấu nên giữ `Unknown`. Giả định trang giấy đứng yên. |

**Cách so chuyển động.** Với mỗi trục, lấy trung vị vận tốc giữa tất cả các cặp mốc rồi nhân thời lượng cửa sổ để ước lượng vector dịch chuyển. Cách lấy trung vị hạn chế ảnh hưởng một điểm nhảy. Dùng S trung vị cho độ lớn hai vector. Lấy góc giữa hai vector bằng tích vô hướng. Tại từng frame, lấy vector cổ tay trừ tâm hộp, đo độ lệch của nó so với vector trung vị. Phân vị 80% của độ lệch chia cho độ dài vector chuyển động lớn hơn là độ phân tán. Tỉ số độ lớn và độ phân tán cùng giúp loại trường hợp hai vật chỉ tình cờ đi cùng hướng. [Mã tính](src/holding_trajectory.py)

### Quan hệ tương tác cần nhiều bằng chứng

| Tên xuất | Cách nhận biết | Điều chưa được khẳng định |
|---|---|---|
| `holding` | Tay ở gần, duy trì gần, cổ tay và tâm vật cùng di chuyển, cùng ID được chọn cho tay đó trong cả cửa sổ. Phát câu “appears to be holding”. | Chỉ là ứng viên cầm. Tay có thể đẩy vật hoặc đi theo vật đang trượt. Cả hai đứng yên từ đầu suốt 10 giây vẫn thiếu bằng chứng để khởi tạo. |
| `tapping` | Đề xuất kiểm tra ngón tiến đến, có căn cứ chạm ngắn, rút ra và không kéo thành đường. Cần video đủ rõ hoặc đối chiếu sự kiện chạm của thiết bị. | Chưa có bộ đo tiếp xúc. Ngón che màn hình chưa đủ. Không tự tách tín hiệu cũ `touch_or_swipe` thành hai loại. |
| `swiping` | Đề xuất kiểm tra tiếp xúc, ngón trượt trên màn hình rồi rời đi. Theo dõi trong hệ tọa độ màn hình để loại chuyển động chung của cả điện thoại. | Thiếu quỹ đạo ngón, biên màn hình hoặc căn cứ tiếp xúc thì chưa xác định được. Chưa đặt ngưỡng độ dài hay thời gian. |

**Khi một tay gần hai chai.** Giữ cả hai kết quả `near`. Bộ chọn cũ xem vị trí tương đối với tay qua 200 ms, vị trí trong ảnh và điểm phát hiện. Nếu không tách được hai ứng viên, không xác nhận `holding` cho một chai chỉ vì nó gần hơn. Một cặp ở xa rõ ràng có thể bác điều kiện gần ngay cả khi chưa có lịch sử. Nếu tay ở gần nhưng không có chuyển động kiểm chứng được, giữ ứng viên cầm ở `Unknown`. [Luật chọn vật](src/associate_526.py)

**Phạm vi thực thi.** Bản tự động xét từng loại cặp. Tay–chai có `near`, `stays_near`, `approaching`, `moving_away_from`, `co_moving_with`, `holding`. Chai–miệng có bốn quan hệ đầu. Tay–điện thoại có `near`. Hướng đầu với thiết bị và người khác dùng `facing`. Hai lượt hỗ trợ thêm đầu–vùng đánh dấu và đầu bút–trang giấy. Không chuyển nguyên ngưỡng chai sang bút. Bản này chưa tự động xác định tay cầm bút.

## 4. Cơ sở lý thuyết và giới hạn

**Tài liệu giúp chọn câu hỏi cần đo.** Các quy tắc và con số trong phần 3 do nhóm thử trên dữ liệu dự án. Không có tài liệu nào dưới đây xác nhận các ngưỡng đó cho lớp học của nhóm.

| Căn cứ | Cách áp dụng vào Relation |
|---|---|
| [Van de Weghe và cộng sự về quan hệ quỹ đạo](https://matwbn.icm.edu.pl/ksiazki/cc/cc35/cc3516.pdf) mô tả tiến gần và rời xa qua thay đổi khoảng cách. | Dùng dấu thay đổi ròng để mô tả cặp trên ảnh. Bản đơn giản này không tách đóng góp của từng bên như mô hình đầy đủ. Khoảng ±0,06 S là vùng bỏ qua thay đổi nhỏ, mượn từ luật nâng chai để thử tính đối xứng. |
| [Shan và cộng sự về bàn tay và tiếp xúc](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shan_Understanding_Human_Hands_in_Contact_at_Internet_Scale_CVPR_2020_paper.pdf) phân biệt bên tay, trạng thái tiếp xúc và đối tượng tương tác. | Tách gần, di chuyển cùng và ứng viên cầm. Nguyên lý ổn định tương đối khi cầm chắc là giả thuyết hình học của nhóm. Ngưỡng góc và các tỉ số cho phép sai số theo dõi và vật xoay nhẹ. |
| [Seok và cộng sự về theo dõi chữ viết qua camera](https://ailab.kaist.ac.kr/papers/pdfs/SLKK2008.pdf) phân biệt quỹ đạo đầu bút với đoạn tạo vệt mực. | Tách ở trong vùng giấy, di chuyển trong vùng giấy và thực sự viết. Bản hiện tại chưa phát hiện vệt mực. |
| [Động học của động tác uống](https://pmc.ncbi.nlm.nih.gov/articles/PMC5933268/) phân tách tiếp cận, đưa ly tới miệng, uống và đưa ly trở lại. | Giữ quan hệ theo từng giai đoạn. Cho phép chỉ mô tả pha nhìn thấy khi clip bị cắt đầu hoặc cuối. |
| [Chong và cộng sự về đích nhìn trong video](https://openaccess.thecvf.com/content_CVPR_2020/papers/Chong_Detecting_Attended_Visual_Targets_in_Video_CVPR_2020_paper.pdf) xét cả đích ngoài khung. [Rosengrant và cộng sự](https://digitalcommons.kennesaw.edu/facpubs/2729/) quan sát nhiều đích nhìn khi nghe giảng. | Dùng `facing` cho hướng đầu tương thích với một đích đã biết. Đầu hướng về bảng chưa chứng minh đang tập trung nghe. |
| [TalkNet](https://arxiv.org/abs/2107.06592) nghiên cứu việc xác định người nói bằng âm thanh và hình ảnh theo thời gian. [Tổng quan về chỉ báo nhắm mắt](https://pmc.ncbi.nlm.nih.gov/articles/PMC6449631/) nêu hạn chế khi đo mắt. | Hướng về người khác hoặc mở miệng cũng xảy ra khi không nói. Che mắt và nhắm mắt là hai tình trạng khác nhau. Bản thử không chạy TalkNet hay đo trạng thái giấc ngủ. |
| [Mô tả thao tác trên màn hình cảm ứng](https://support.apple.com/en-ie/guide/iphone/iph75e97af9b/ios) phân biệt chạm ngắn với vuốt. | Dùng làm định nghĩa thao tác cho người đánh dấu. Đây chưa phải phương pháp phát hiện thao tác từ video lớp học. |

**Khác biệt so với code cũ.** Ở [5.2.5](src/holding_candidate.py), cửa sổ 500 ms cho phép gần trong 80% số mẫu. Bản này dùng cửa sổ 300 ms nghiêm hơn về độ liên tục để thử khả năng phát hiện sớm. Khi thiếu phiếu ngón có thể làm đổi kết luận, bản này giữ `Unknown`. Bản này cũng không nối ID hoặc giữ giả thuyết sau khi dừng như bản Drinking cũ. Đổi lại, đoạn có thể ngắn và bị ngắt. Cần so trực tiếp hai cấu hình trên cùng nhãn quan hệ trước khi chốt.

**Giới hạn của hướng đầu.** [Mã đo mặt](src/vision7.py) dùng vị trí mũi so với đường nối hai mốc mắt để ước lượng hướng ngang và độ cúi. [Hàm thử hướng](src/observations.py) còn phụ thuộc vào điều kiện của từng đích. Với thiết bị, có trường hợp thiếu mặt, mắt không rõ hoặc đích quá cao đều trả `Unknown`. Với người khác, xét hướng ngang rất thô. Điểm `True` chỉ biểu thị phù hợp với hướng đó. Các điểm mắt của Motion Upper-11 chưa đủ để thay toàn bộ phép đo này.

## 5. Kết quả đã chạy và cách đọc câu tiếng Anh

Bảng đếm được tính từ số đo lưu của 15 clip, tổng cộng 2.251 frame. Chạy thêm hai lượt có người chọn vùng trên C12 và C15 thuộc chính bộ đó. Khi tính lại bảng đếm, nhóm dùng các quan sát đã trích xuất từ video. Dữ liệu Motion P1 và nhãn hành vi không tham gia tính luật. [Bảng đếm đầy đủ](pilot_counts.csv) tính theo **một quan hệ trên một cặp trong một frame**. Có thể có nhiều cặp trên cùng ảnh.

### C15 · Đầu bút trong vùng giấy

| Mốc | Số đo | Điều có thể nói |
|---|---|---|
| F0–121 | 122/122 frame có điểm nằm trong vùng đã đánh dấu | “The tracked pen tip is inside the page region in the image.” |
| F112 → F113 | Tổng đường đi trong cửa sổ tăng từ 0,031 S lên 0,042 S, vượt mức thử 0,035 S | Điều kiện di chuyển bắt đầu đạt. Cả hai frame đều đã nằm trong vùng giấy. |
| F113–120 · 4.520–4.800 ms | 8 frame đạt, 76 frame không đạt và 38 frame chưa rõ trên toàn clip | “The tracked pen tip moves within the page region in the image.” |

Người xem đã chọn điểm (135, 192) và vùng giấy (100, 186) đến (164, 207) ở F0. Thuật toán [theo dõi điểm](src/pen7.py) có thể bám nhầm hoa văn nếu đầu bút bị che. Chưa kiểm tra độc lập từng vị trí.

### C03 · Từ ở gần tới ứng viên cầm

Tại **F78, 3.144 ms**, cổ tay trái cách hộp chai 0,066 S. Chín quan sát từ F70 đến F78 kéo dài 322 ms. Góc giữa hai chuyển động là 6,8°, tỉ số độ lớn 0,79 và độ phân tán 0,128. Bộ chọn giữ cùng mã `track_0012`. Cùng lúc đó, khoảng cách tâm chai đến miệng giảm khoảng 0,333 S.

| Quan hệ cùng lúc | Câu tiếng Anh đã xuất |
|---|---|
| `near` | The student's left hand is near the bottle in the image. |
| `co_moving_with` | The student's left wrist and the bottle center move together in the image. |
| `holding` · candidate | The student's left hand appears to be holding the bottle. |
| `approaching` | The distance between the bottle center and the student's mouth decreases in the image. |

Có thể vừa `near` vừa chưa đạt `stays_near`. Ở F78, chai vừa đến gần miệng, còn tay đã gần chai suốt cửa sổ.

### Các tình huống còn lại

| Clip | Bằng chứng và giới hạn |
|---|---|
| C05 | Có 77 frame có điện thoại. Trong 154 cặp tay–máy, 3 lượt gần, 19 lượt không đạt và 132 lượt chưa rõ. Hướng về điện thoại chưa rõ ở cả 77 frame. |
| C01 | Có laptop ở 79 frame, chưa đủ hướng mặt để dùng làm căn cứ đang xem. |
| C11 | Chưa biết vị trí bảng hoặc giảng viên. Không tạo cặp với bảng. Toàn clip không có đoạn đạt trong bản này, lưu `relations: []` và `no_positive_rule`. |
| C12 | Người xem chọn đầu và vùng chiếc túi trên bàn. `stays_near` đạt ở 97/105 frame, 8 frame đầu thiếu lịch sử. Câu xuất “The student's head stays near the marked region in the image.” Phép này chỉ xét gần trong 300 ms. Bài thử nghỉ 2 giây trước đây còn xét độ ổn định. |
| C13 | Có 8 lượt hướng đầu phù hợp với phía một người khác. Chưa xác nhận người đối thoại hay ai đang nói. |

**Điều chưa đo được.** Trên cả bộ chính, `holding` đạt ở 14 lượt cặp–frame thuộc C03 và C10, chia thành bốn đoạn. Đây là số lượt thỏa luật. Chưa có người gán nhãn độc lập cho các cặp đó. Hộp bị phát hiện sai, ảnh rung, mất điểm vai hoặc đổi ID đều có thể làm sai kết quả. Không dùng số lượt đạt để báo cáo độ chính xác.
