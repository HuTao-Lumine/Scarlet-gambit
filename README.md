# Silver Palace — Scarlet Gambit Overlay Deck Tracker & AI Advisor

Overlay hỗ trợ chơi minigame **Scarlet Gambit** trong **Silver Palace**: tự động nhận diện bài trên tay, đếm bài còn lại trong bộ theo thời gian thực, đọc điểm trận đấu bằng OCR và tính toán chiến thuật đánh / đổi bài (Discard) tối ưu.

---

## Tính năng chính

- **Nhận diện bài tự động (Computer Vision):** Quét thời gian thực các lá bài trên tay (hỗ trợ độ phân giải `1920x1080` và mọi tỷ lệ `16:9` khác như `720p`, `1440p`), kể cả khi lá bài đang được chọn/nhô lên (`1.15x`).
- **Đếm bộ bài (Deck Tracker):** Hiển thị bảng ma trận 52 lá (4 chất: `Rose 🌹`, `Feather 🪶`, `Snowflake ❄`, `Moon ☽`), tự động trừ các lá đã rút trong lượt và hỗ trợ chỉnh sửa bộ bài vĩnh viễn (thêm/xóa bản sao từ *Wax Seals / Table Service*).
- **Tự động làm mới lượt (Auto Round Reset):** Tự nhận diện banner `Round Start` và `Success` để hồi bộ bài khi sang lượt mới.
- **Đọc HUD & Buff tự động (EasyOCR):**
  - Đọc điểm `You`, mục tiêu `Opponent`, số lượt `Play` và `Discard` còn lại.
  - Tự động bắt popup nâng cấp tay bài (*Hand Level-Up*) giữa các lượt và cập nhật ngay `Chips × Integrity`.
- **AI Tư vấn chiến thuật 4 tầng:**
  1. **WIN NOW:** Báo ngay khi tay bài đủ điểm thắng lượt (giữ tối đa Play nhận thêm Insider Info).
  2. **Nhịp điểm (Pace):** Đánh giá điểm cần ghi mỗi lượt đánh còn lại.
  3. **Tối ưu Discard:** Tính xác suất chính xác (khi bỏ 1–2 lá) và mô phỏng Monte Carlo (khi bỏ 3–5 lá) dựa trên đúng các lá còn lại trong bộ.
  4. **Kẹp xả bài rác (Play-as-Discard):** Gợi ý các lá rác nên kẹp theo khi đánh tay bài `< 5` lá (có nút bật/tắt).
- **Overlay gọn nhẹ, không chặn quay màn hình:** Giao diện luôn nổi (`Always-on-top`), chỉnh được độ trong suốt, thu gọn, thay đổi kích thước và mặc định không chặn NVIDIA ShadowPlay / OBS.

---

## Yêu cầu hệ thống

- **Hệ điều hành:** Windows 10 / 11 (khuyến nghị)
- **Python:** Python `3.10` – `3.12` (có kèm `tkinter` mặc định khi cài từ [python.org](https://www.python.org/downloads/) — nhớ tick **"Add python.exe to PATH"**)
- **Game:** Chạy ở tỷ lệ màn hình `16:9` (tốt nhất là `1920x1080` Windowed hoặc Borderless Fullscreen)

---

## Cài đặt & Chạy nhanh (Fork & Run)

### Cách 1: Chạy 1-click trên Windows (Khuyến nghị)

1. Clone hoặc tải repo này về máy:
   ```bash
   git clone <URL_REPO_CUA_BAN>
   cd "Scarlet gambit"
   ```
2. Nhấp đúp vào **`Start_Tracker.bat`**.
   - Nếu máy chưa cài thư viện, script sẽ tự động tạo môi trường ảo `.venv` và cài toàn bộ thư viện trong `requirements.txt`.
   - Lần chạy đầu tiên, EasyOCR sẽ tự tải model tiếng Anh (~100 MB) một lần duy nhất.

### Cách 2: Cài đặt & chạy thủ công bằng Terminal

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

---

## Phím tắt toàn cục (Hotkeys)

| Phím tắt | Chức năng |
| :---: | :--- |
| **`F8`** | Quét thủ công ngay lập tức (Manual Scan) |
| **`F9`** | Bắt đầu Lượt mới — hồi toàn bộ lá về bộ bài hiện tại (New Round) |
| **`F10`** | Bật / Tạm dừng tự động quét (Toggle Auto Scan) |
| **`F11`** | Ẩn / Hiện cửa sổ Overlay |

---

## Tùy chọn dòng lệnh (CLI)

```bash
# Chạy bình thường (mặc định quét mỗi 0.15 giây)
python main.py

# Chỉnh chu kỳ quét (giây)
python main.py --interval 0.2

# Tắt OCR đọc điểm HUD nếu muốn chạy siêu nhẹ (chỉ nhận diện bài & tính điểm)
python main.py --no-ocr

# Xem thử overlay với một ảnh chụp màn hình tĩnh
python main.py --test-image path/to/screenshot.png
```

### Kiểm tra cài đặt (Test Suite)

Chạy bộ test tự kiểm tra để xác nhận toàn bộ template, bộ tính điểm, trình theo dõi bài, AI chiến thuật và giao diện hoạt động tốt:

```bash
python test_suite.py
```

---

## Cấu trúc thư mục

```text
├── main.py                  # Điểm khởi chạy ứng dụng
├── Start_Tracker.bat        # Script 1-click tự cài thư viện & mở Overlay trên Windows
├── requirements.txt         # Danh sách thư viện Python cần thiết
├── test_suite.py            # Bộ kiểm thử tự động (templates, evaluator, advisor, UI)
├── src/
│   ├── config.py            # Quy tắc trò chơi, bảng điểm cơ bản, cấu hình vùng quét
│   ├── detector.py          # Chụp màn hình & nhận diện bài / banner / popup Level-Up
│   ├── deck_tracker.py      # Quản lý bộ bài vĩnh viễn, bài đã rút & cấp độ tay bài
│   ├── evaluator.py         # Tính điểm tất cả tổ hợp tay bài & Draw Outs
│   ├── advisor.py           # AI chiến thuật 4 tầng & tối ưu Discard
│   ├── hud_reader.py        # EasyOCR đọc điểm HUD & popup nâng cấp tay bài
│   ├── overlay.py           # Giao diện Overlay Tkinter luôn nổi
│   └── extract_templates.py # Công cụ phụ để tạo lại template từ ảnh mẫu (nếu cần)
└── templates/               # Bộ mẫu nhận diện có sẵn (13 Ranks, 4 Suits, 3 Banners)
```

---

## Lưu ý & Khắc phục sự cố

- **Màn hình game không được nhận diện:** Chuyển game sang chế độ **Borderless Fullscreen** hoặc **Windowed** ở tỷ lệ `16:9` (chế độ Exclusive Fullscreen có thể không cho Overlay nổi lên trên).
- **Tránh che vùng lá bài:** Mặc định chế độ `Quay MH: OK` đang bật để không chặn phần mềm quay màn hình (ShadowPlay / OBS). Hãy đặt Overlay ở góc trên-trái hoặc màn hình phụ để không che dãy bài phía dưới. Nếu muốn đặt đè lên game, bấm nút `Quay MH: OK` để bật chế độ nhìn xuyên (`Xuyên: BẬT`).
- **Tốc độ nạp OCR lần đầu:** Cửa sổ Overlay sẽ mở lên ngay lập tức; EasyOCR chạy ngầm trên CPU (`gpu=False`) nên tương thích mọi máy tính và sẽ báo sẵn sàng sau vài giây.
