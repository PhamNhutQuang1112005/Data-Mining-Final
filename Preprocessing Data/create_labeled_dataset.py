"""
╔══════════════════════════════════════════════════════════════════════╗
║         TẠO DATASET CÓ GÁN NHÃN — Groceries Vietnam Extended       ║
║  Nhãn 1: Phân loại sản phẩm  (keyword matching)                    ║
║  Nhãn 2: Khách hàng quay lại (RFM Recency — 90 ngày)               ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import warnings
from openpyxl import Workbook
from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side)
from openpyxl.utils import get_column_letter

warnings.filterwarnings('ignore')

INPUT_FILE = 'Preprocessing_data.csv'
OUT_FILE   = 'Labeled_Dataset.xlsx'

# ════════════════════════════════════════════════════════════════════
# BƯỚC 1: ĐỌC DỮ LIỆU
# ════════════════════════════════════════════════════════════════════
print("📥 Đọc dữ liệu...")
df = pd.read_csv(INPUT_FILE, dtype={'Member_number': int})
df['Date'] = pd.to_datetime(df['Date'])
print(f"   {len(df):,} dòng | {df['transaction_id'].nunique():,} giao dịch | {df['itemDescription'].nunique()} sản phẩm")


# ════════════════════════════════════════════════════════════════════
# NHÃN 1: PHÂN LOẠI SẢN PHẨM — Keyword Matching
# ════════════════════════════════════════════════════════════════════
CATEGORY_RULES = [
    ("Sữa & Đồ uống từ sữa",     ["sữa", "phô mai", "pho mát", "bơ lạt", "kem tươi",
                                    "kem đánh bông", "kem chua", "bơ thực vật", "bơ",
                                    "váng sữa", "sữa bơ"]),
    ("Thịt & Hải sản",            ["thịt", "cá", "tôm", "cua", "mực", "nghêu", "bạch tuộc",
                                    "sò huyết", "xúc xích", "lạp xưởng", "giò", "giăm bông",
                                    "ruốc", "cánh gà", "sườn", "thịt hộp"]),
    ("Rau củ quả",                ["rau", "củ", "cà chua", "cà rốt", "bông cải", "dưa leo",
                                    "cà tím", "khoai", "bí", "hành", "tỏi", "sả", "ớt tươi",
                                    "ớt chuông", "su hào", "giá đỗ", "đậu cô ve", "bắp cải",
                                    "cải thảo", "hành lá", "mướp hương", "ngô ngọt",
                                    "giá", "nấm", "ngô"]),
    ("Trái cây",                  ["trái cây", "chuối", "táo", "nho", "kiwi", "dâu",
                                    "việt quất", "quả mọng", "chanh", "cam", "quýt", "bưởi",
                                    "xoài", "sầu riêng", "nhãn", "vải", "chôm chôm", "thanh long",
                                    "dứa", "ổi", "lê", "mận", "dưa hấu", "dưa lưới", "đào",
                                    "khế"]),
    ("Bánh & Đồ nướng",           ["bánh", "mì trắng", "mì đen", "baguette", "croissant",
                                    "sandwich", "muffin", "donut", "cupcake", "bánh bông lan",
                                    "bánh flan", "cookies", "bánh quế", "bánh xốp",
                                    "bánh tart", "bánh mì hoa cúc"]),
    ("Mì, Gạo & Ngũ cốc",        ["gạo", "mì", "bún", "phở", "miến", "nui", "hủ tiếu",
                                    "mì ống", "spaghetti", "ngũ cốc", "mì gói", "bánh tráng",
                                    "mì chính", "bột ngọt"]),
    ("Đồ uống",                   ["nước ngọt", "bia", "nước ép", "nước dừa", "nước tăng lực",
                                    "trà xanh đóng chai", "cà phê lon", "trà sữa đóng chai",
                                    "nước đóng chai", "sinh tố", "nước khoáng", "nước lọc",
                                    "nước chanh muối", "đồ uống", "nước ngô", "rượu vang",
                                    "rượu", "cà phê sữa đá"]),
    ("Cà phê & Trà",              ["cà phê", "trà", "đồ uống ca cao", "cacao"]),
    ("Gia vị & Dầu ăn",           ["dầu ăn", "nước mắm", "tương", "muối", "đường", "giấm",
                                    "tiêu", "ớt khô", "sa tế", "bột cà ri", "bột nghệ",
                                    "hạt nêm", "mì chính", "bột ngọt", "dầu hào", "dầu mè",
                                    "dầu oliu", "dầu dừa", "gừng", "sả", "vani",
                                    "nước sốt", "mù tạt", "mật ong", "xi-rô", "me vắt",
                                    "tương hoisin", "sốt mayonnaise", "tương đậu",
                                    "tương cà", "nước tương"]),
    ("Bột & Nguyên liệu làm bánh",["bột mì", "bột nở", "bột bắp", "bột năng", "bột pudding",
                                    "bột giặt", "kem phết"]),
    ("Đồ ăn vặt & Kẹo",          ["kẹo", "snack", "hạt", "bỏng ngô", "đồ ăn vặt",
                                    "sô cô la", "bánh quy giòn", "thanh ngũ cốc",
                                    "bánh gan", "đồ ăn nhẹ"]),
    ("Sản phẩm đông lạnh",        ["đông lạnh", "kem que", "kem hộp", "pizza đông lạnh",
                                    "há cảo", "sủi cảo", "tráng miệng đông lạnh",
                                    "khoai tây chiên đông lạnh"]),
    ("Trứng & Chế phẩm",         ["trứng"]),
    ("Chăm sóc cá nhân & Mỹ phẩm",["dầu gội", "dầu xả", "sữa tắm", "kem đánh răng",
                                     "bàn chải", "mỹ phẩm", "chăm sóc da", "kem dưỡng",
                                     "toner", "tẩy trang", "son dưỡng", "kem chống nắng",
                                     "dao cạo", "keo xịt", "nước súc miệng",
                                     "chỉ nha khoa", "chăm sóc răng", "đồ vệ sinh cá nhân"]),
    ("Vệ sinh nhà cửa",           ["bột giặt", "nước giặt", "nước xả", "nước rửa chén",
                                    "nước rửa bát", "nước lau sàn", "chất tẩy rửa",
                                    "nước tẩy", "sản phẩm dọn nhà", "xà phòng",
                                    "nước rửa tay", "cồn", "giẻ lau", "khăn"]),
    ("Đồ dùng gia đình & Văn phòng",["túi mua hàng", "túi đựng rác", "màng bọc",
                                      "băng keo", "nến", "pin", "bóng đèn",
                                      "dụng cụ nhà bếp", "bát đĩa", "đồ nấu bếp",
                                      "vở", "bút"]),
    ("Thức ăn thú cưng",          ["thức ăn mèo", "thức ăn chó", "cát vệ sinh",
                                    "vòng cổ thú cưng", "dây dắt chó",
                                    "chăm sóc thú cưng"]),
    ("Sản phẩm em bé",            ["sữa bột trẻ em", "tã", "khăn ướt em bé", "mỹ phẩm trẻ em"]),
    ("Y tế & Sức khỏe",           ["khẩu trang", "băng vệ sinh", "sản phẩm vệ sinh phụ nữ",
                                    "cồn y tế"]),
    ("Đồ hộp & Chế biến sẵn",    ["hộp", "ăn liền", "thực phẩm ăn liền"]),
    ("Khác",                      []),
]

def classify_item(item: str) -> str:
    item_lower = item.lower()
    for cat, keywords in CATEGORY_RULES:
        if cat == "Khác":
            continue
        for kw in keywords:
            if kw in item_lower:
                return cat
    return "Khác"

df['category_label'] = df['itemDescription'].apply(classify_item)
cat_dist = df['category_label'].value_counts()
print(f"\n✅ Nhãn 1 — Phân loại sản phẩm: {df['category_label'].nunique()} danh mục")
print(cat_dist.to_string())


# ════════════════════════════════════════════════════════════════════
# NHÃN 2: KHÁCH HÀNG QUAY LẠI — RFM Recency
# ════════════════════════════════════════════════════════════════════
ref_date = df['Date'].max()
last_purchase = df.groupby('Member_number')['Date'].max().reset_index()
last_purchase.columns = ['Member_number', 'last_purchase_date']
last_purchase['days_since_last'] = (ref_date - last_purchase['last_purchase_date']).dt.days
last_purchase['return_label'] = (last_purchase['days_since_last'] <= 90).astype(int)
last_purchase['return_label_text'] = last_purchase['return_label'].map(
    {1: 'Active (≤90 ngày)', 0: 'Churned (>90 ngày)'}
)

df = df.merge(last_purchase[['Member_number', 'last_purchase_date',
                              'days_since_last', 'return_label',
                              'return_label_text']], on='Member_number', how='left')

active_ratio = df['return_label'].mean()
print(f"\n✅ Nhãn 2 — Quay lại: {active_ratio:.1%} Active | {1-active_ratio:.1%} Churned")
print(f"   Ngày tham chiếu: {ref_date.date()} | Ngưỡng: 90 ngày")


# ════════════════════════════════════════════════════════════════════
# XUẤT EXCEL
# ════════════════════════════════════════════════════════════════════
print("\n📊 Xuất Excel...")

# ── Helpers ──────────────────────────────────────────────────────────
HEADER_FILL  = PatternFill("solid", fgColor="1F4E79")
SUBHDR_FILL  = PatternFill("solid", fgColor="2E75B6")
ALT_FILL     = PatternFill("solid", fgColor="EBF3FB")
WHITE_FILL   = PatternFill("solid", fgColor="FFFFFF")
GREEN_FILL   = PatternFill("solid", fgColor="E2EFDA")
ORANGE_FILL  = PatternFill("solid", fgColor="FCE4D6")
HEADER_FONT  = Font(name="Arial", bold=True, color="FFFFFF", size=10)
TITLE_FONT   = Font(name="Arial", bold=True, color="1F4E79", size=12)
NORMAL_FONT  = Font(name="Arial", size=9)
BOLD_FONT    = Font(name="Arial", bold=True, size=9)
CENTER_ALIGN = Alignment(horizontal="center", vertical="center", wrap_text=True)
LEFT_ALIGN   = Alignment(horizontal="left",   vertical="center", wrap_text=True)
thin_side    = Side(style="thin", color="BDD7EE")
THIN_BORDER  = Border(left=thin_side, right=thin_side,
                       top=thin_side, bottom=thin_side)

def write_df_to_sheet(ws, df_data, start_row=1):
    cols = list(df_data.columns)
    for ci, col in enumerate(cols, 1):
        c = ws.cell(row=start_row, column=ci, value=col)
        c.fill      = HEADER_FILL
        c.font      = HEADER_FONT
        c.alignment = CENTER_ALIGN
        c.border    = THIN_BORDER

    for ri, (_, row_data) in enumerate(df_data.iterrows(), start_row + 1):
        fill = ALT_FILL if ri % 2 == 0 else WHITE_FILL
        for ci, val in enumerate(row_data, 1):
            if isinstance(val, (np.integer,)): val = int(val)
            elif isinstance(val, (np.floating,)): val = None if np.isnan(val) else float(val)
            c = ws.cell(row=ri, column=ci, value=val)
            c.font      = NORMAL_FONT
            c.fill      = fill
            c.alignment = LEFT_ALIGN
            c.border    = THIN_BORDER

def set_col_widths(ws, widths):
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width

wb = Workbook()

# ════════════════════════════════════════════════════
# SHEET 1: DATASET CHÍNH
# ════════════════════════════════════════════════════
ws1 = wb.active
ws1.title = "Dataset_Labeled"
ws1.freeze_panes = "A3"

ws1.merge_cells("A1:I1")
title_cell = ws1["A1"]
title_cell.value = "DATASET CÓ GÁN NHÃN — Groceries Vietnam Extended"
title_cell.font  = TITLE_FONT
title_cell.alignment = CENTER_ALIGN
title_cell.fill  = PatternFill("solid", fgColor="D6E4F0")

export_cols = ['transaction_id', 'Member_number', 'Date', 'itemDescription',
               'category_label', 'return_label', 'return_label_text',
               'last_purchase_date', 'days_since_last']

df_export = df[export_cols].copy()
df_export['Date']               = df_export['Date'].dt.strftime('%Y-%m-%d')
df_export['last_purchase_date'] = df_export['last_purchase_date'].dt.strftime('%Y-%m-%d')

write_df_to_sheet(ws1, df_export, start_row=2)
ws1.row_dimensions[1].height = 28
ws1.row_dimensions[2].height = 36

set_col_widths(ws1, {
    'A': 22, 'B': 16, 'C': 14, 'D': 32,
    'E': 26, 'F': 14, 'G': 22, 'H': 20, 'I': 18
})


# ════════════════════════════════════════════════════
# SHEET 2: NHÃN 1 — PHÂN LOẠI SẢN PHẨM
# ════════════════════════════════════════════════════
ws2 = wb.create_sheet("Nhãn1_Phân_Loại_SP")
ws2.freeze_panes = "A3"

ws2.merge_cells("A1:F1")
ws2["A1"].value     = "NHÃN 1 — PHÂN LOẠI SẢN PHẨM (Keyword Matching)"
ws2["A1"].font      = TITLE_FONT
ws2["A1"].alignment = CENTER_ALIGN
ws2["A1"].fill      = PatternFill("solid", fgColor="D6E4F0")
ws2.row_dimensions[1].height = 28

item_cat = df[['itemDescription', 'category_label']].drop_duplicates().sort_values('category_label')
item_cat.columns = ['Sản phẩm', 'Danh mục']
write_df_to_sheet(ws2, item_cat, start_row=2)
set_col_widths(ws2, {'A': 38, 'B': 30})

CAT_COLORS = {
    "Sữa & Đồ uống từ sữa":          "D6E4F0",
    "Thịt & Hải sản":                 "FCE4D6",
    "Rau củ quả":                     "E2EFDA",
    "Trái cây":                       "FFF2CC",
    "Bánh & Đồ nướng":                "F8CBAD",
    "Mì, Gạo & Ngũ cốc":             "FFE699",
    "Đồ uống":                        "BDD7EE",
    "Cà phê & Trà":                   "C6EFCE",
    "Gia vị & Dầu ăn":                "EDEDED",
    "Bột & Nguyên liệu làm bánh":     "FFF9C4",
    "Đồ ăn vặt & Kẹo":               "FFDDC1",
    "Sản phẩm đông lạnh":             "CCE5FF",
    "Trứng & Chế phẩm":              "FFFFCC",
    "Chăm sóc cá nhân & Mỹ phẩm":    "F0D9FF",
    "Vệ sinh nhà cửa":                "DDEEFF",
    "Đồ dùng gia đình & Văn phòng":   "E8E8E8",
    "Thức ăn thú cưng":               "D5F5E3",
    "Sản phẩm em bé":                 "FADADD",
    "Y tế & Sức khỏe":                "FFCCCC",
    "Đồ hộp & Chế biến sẵn":         "E6D5C3",
    "Khác":                           "F5F5F5",
}

for row_i in range(3, 3 + len(item_cat)):
    cat_val = ws2.cell(row=row_i, column=2).value
    color = CAT_COLORS.get(cat_val, "FFFFFF")
    for c in [1, 2]:
        ws2.cell(row=row_i, column=c).fill      = PatternFill("solid", fgColor=color)
        ws2.cell(row=row_i, column=c).font      = NORMAL_FONT
        ws2.cell(row=row_i, column=c).border    = THIN_BORDER
        ws2.cell(row=row_i, column=c).alignment = LEFT_ALIGN

# Thống kê bên phải
ws2["D2"].value = "Thống kê danh mục"; ws2["D2"].fill = SUBHDR_FILL; ws2["D2"].font = HEADER_FONT; ws2["D2"].alignment = CENTER_ALIGN
ws2["E2"].value = "Số sản phẩm";       ws2["E2"].fill = SUBHDR_FILL; ws2["E2"].font = HEADER_FONT; ws2["E2"].alignment = CENTER_ALIGN
ws2["F2"].value = "Số giao dịch";      ws2["F2"].fill = SUBHDR_FILL; ws2["F2"].font = HEADER_FONT; ws2["F2"].alignment = CENTER_ALIGN

cat_stats = df.groupby('category_label').agg(
    so_san_pham=('itemDescription', 'nunique'),
    so_giao_dich=('transaction_id', 'nunique')
).reset_index().sort_values('so_giao_dich', ascending=False)

for ri, (_, row_d) in enumerate(cat_stats.iterrows(), 3):
    ws2.cell(row=ri, column=4, value=row_d['category_label']).font = NORMAL_FONT
    ws2.cell(row=ri, column=5, value=int(row_d['so_san_pham'])).font  = NORMAL_FONT
    ws2.cell(row=ri, column=6, value=int(row_d['so_giao_dich'])).font = NORMAL_FONT
    fill_c = CAT_COLORS.get(row_d['category_label'], "FFFFFF")
    for c in [4, 5, 6]:
        ws2.cell(row=ri, column=c).fill      = PatternFill("solid", fgColor=fill_c)
        ws2.cell(row=ri, column=c).border    = THIN_BORDER
        ws2.cell(row=ri, column=c).alignment = LEFT_ALIGN

set_col_widths(ws2, {'D': 30, 'E': 16, 'F': 16})


# ════════════════════════════════════════════════════
# SHEET 3: NHÃN 2 — QUAY LẠI THEO KHÁCH HÀNG
# ════════════════════════════════════════════════════
ws3 = wb.create_sheet("Nhãn2_Quay_Lại")
ws3.freeze_panes = "A3"

ws3.merge_cells("A1:F1")
ws3["A1"].value     = f"NHÃN 2 — KHÁCH HÀNG QUAY LẠI (RFM Recency, ngưỡng 90 ngày, ref={ref_date.date()})"
ws3["A1"].font      = TITLE_FONT
ws3["A1"].alignment = CENTER_ALIGN
ws3["A1"].fill      = PatternFill("solid", fgColor="D6E4F0")
ws3.row_dimensions[1].height = 28

cust_df = df[['Member_number', 'last_purchase_date', 'days_since_last',
              'return_label', 'return_label_text']].drop_duplicates('Member_number')
cust_df = cust_df.sort_values('days_since_last')
cust_df['last_purchase_date'] = cust_df['last_purchase_date'].dt.strftime('%Y-%m-%d')
cust_df.columns = ['Mã KH', 'Ngày mua cuối', 'Số ngày kể từ lần cuối',
                   'Nhãn (0/1)', 'Nhãn văn bản']

write_df_to_sheet(ws3, cust_df, start_row=2)

for row_i in range(3, 3 + len(cust_df)):
    label_val = ws3.cell(row=row_i, column=4).value
    fill_c = GREEN_FILL if label_val == 1 else ORANGE_FILL
    for c in range(1, 6):
        ws3.cell(row=row_i, column=c).fill      = fill_c
        ws3.cell(row=row_i, column=c).font      = NORMAL_FONT
        ws3.cell(row=row_i, column=c).border    = THIN_BORDER
        ws3.cell(row=row_i, column=c).alignment = LEFT_ALIGN

set_col_widths(ws3, {'A': 14, 'B': 18, 'C': 24, 'D': 14, 'E': 24})

n_active  = (cust_df['Nhãn (0/1)'] == 1).sum()
n_churned = (cust_df['Nhãn (0/1)'] == 0).sum()
ws3["G2"].value = "Tóm tắt";           ws3["G2"].fill = SUBHDR_FILL; ws3["G2"].font = HEADER_FONT; ws3["G2"].alignment = CENTER_ALIGN
ws3["H2"].value = "Số lượng";          ws3["H2"].fill = SUBHDR_FILL; ws3["H2"].font = HEADER_FONT; ws3["H2"].alignment = CENTER_ALIGN
ws3["G3"].value = "Active (quay lại)"; ws3["G3"].fill = GREEN_FILL;  ws3["G3"].font = NORMAL_FONT; ws3["G3"].border = THIN_BORDER
ws3["H3"].value = int(n_active);       ws3["H3"].fill = GREEN_FILL;  ws3["H3"].font = NORMAL_FONT; ws3["H3"].border = THIN_BORDER; ws3["H3"].alignment = CENTER_ALIGN
ws3["G4"].value = "Churned (rời đi)";  ws3["G4"].fill = ORANGE_FILL; ws3["G4"].font = NORMAL_FONT; ws3["G4"].border = THIN_BORDER
ws3["H4"].value = int(n_churned);      ws3["H4"].fill = ORANGE_FILL; ws3["H4"].font = NORMAL_FONT; ws3["H4"].border = THIN_BORDER; ws3["H4"].alignment = CENTER_ALIGN
ws3["G5"].value = "Tổng";              ws3["G5"].fill = WHITE_FILL;  ws3["G5"].font = BOLD_FONT;   ws3["G5"].border = THIN_BORDER
ws3["H5"].value = '=H3+H4';            ws3["H5"].fill = WHITE_FILL;  ws3["H5"].font = BOLD_FONT;   ws3["H5"].border = THIN_BORDER; ws3["H5"].alignment = CENTER_ALIGN
ws3["G6"].value = "Tỷ lệ Active";      ws3["G6"].fill = WHITE_FILL;  ws3["G6"].font = NORMAL_FONT; ws3["G6"].border = THIN_BORDER
ws3["H6"].value = '=H3/H5';            ws3["H6"].fill = WHITE_FILL;  ws3["H6"].font = NORMAL_FONT; ws3["H6"].border = THIN_BORDER; ws3["H6"].alignment = CENTER_ALIGN
ws3["H6"].number_format = "0.0%"
set_col_widths(ws3, {'G': 22, 'H': 14})


# ════════════════════════════════════════════════════
# SHEET 4: PHƯƠNG PHÁP LUẬN (README)
# ════════════════════════════════════════════════════
ws4 = wb.create_sheet("📖 Phương pháp luận")

content = [
    ("GIẢI THÍCH PHƯƠNG PHÁP GÁN NHÃN", True, "1F4E79", 14),
    ("", False, None, 9),
    ("══════════════════════════════════════════════════════════════", False, "7F7F7F", 9),
    ("NHÃN 1 — PHÂN LOẠI SẢN PHẨM: Keyword Matching", True, "1F4E79", 11),
    ("══════════════════════════════════════════════════════════════", False, "7F7F7F", 9),
    ("Phương pháp: Rule-based Keyword Matching (khớp từ khóa tiếng Việt)", False, None, 9),
    ("", False, None, 9),
    ("Cách hoạt động:", True, None, 9),
    ("  • Mỗi itemDescription được quét qua danh sách ~20 danh mục", False, None, 9),
    ("  • Mỗi danh mục có một tập từ khóa đặc trưng (VD: 'sữa', 'phô mai' → Sữa & Đồ uống từ sữa)", False, None, 9),
    ("  • Danh mục đầu tiên có từ khóa khớp (theo thứ tự ưu tiên) sẽ được gán", False, None, 9),
    ("  • Không khớp từ khóa nào → gán 'Khác'", False, None, 9),
    ("", False, None, 9),
    ("Lý do chọn:", True, None, 9),
    ("  ✅ Tên sản phẩm tiếng Việt rất minh bạch về nghĩa → không cần ML", False, None, 9),
    ("  ✅ Dễ giải thích, dễ kiểm tra, dễ mở rộng thêm danh mục", False, None, 9),
    ("  ✅ Độ chính xác cao với dữ liệu tên sản phẩm chuẩn", False, None, 9),
    ("  ⚠️  Hạn chế: phụ thuộc chất lượng từ khóa, có thể bỏ sót tên sản phẩm lạ", False, None, 9),
    ("", False, None, 9),
    ("Cột output: category_label (Sheet Dataset_Labeled, Sheet Nhãn1_Phân_Loại_SP)", False, "2E75B6", 9),
    ("", False, None, 9),
    ("══════════════════════════════════════════════════════════════", False, "7F7F7F", 9),
    ("NHÃN 2 — KHÁCH HÀNG QUAY LẠI: RFM Recency (90 ngày)", True, "1F4E79", 11),
    ("══════════════════════════════════════════════════════════════", False, "7F7F7F", 9),
    ("Phương pháp: Recency-based labeling (thành phần R của mô hình RFM)", False, None, 9),
    ("", False, None, 9),
    ("Công thức:", True, None, 9),
    ("  Ngày tham chiếu  = max(Date) trong toàn bộ dataset", False, None, 9),
    ("  Recency(khách k) = Ngày tham chiếu − Ngày mua cuối(k)  [đơn vị: ngày]", False, None, 9),
    ("  return_label     = 1 nếu Recency ≤ 90, ngược lại = 0", False, None, 9),
    ("", False, None, 9),
    ("Lý do chọn ngưỡng 90 ngày:", True, None, 9),
    ("  • Hàng FMCG (tiêu dùng nhanh) có chu kỳ mua trung bình 1–3 tháng", False, None, 9),
    ("  • 90 ngày = 3 tháng là ngưỡng phổ biến trong retail analytics", False, None, 9),
    ("  • Khách không mua trong 90 ngày cuối → có nguy cơ 'rời bỏ' cao", False, None, 9),
    ("", False, None, 9),
    ("Lưu ý:", True, None, 9),
    ("  • Nhãn gán ở cấp độ KHÁCH HÀNG, sau đó join về từng dòng giao dịch", False, None, 9),
    ("  ⚠️  Đây là nhãn proxy, không phải ground-truth thực sự về hành vi tương lai", False, None, 9),
    ("", False, None, 9),
    ("Cột output: return_label (0/1), return_label_text, last_purchase_date, days_since_last", False, "2E75B6", 9),
]

ws4.column_dimensions['A'].width = 90
for ri, (text, bold, color, size) in enumerate(content, 1):
    cell = ws4.cell(row=ri, column=1, value=text)
    cell.font      = Font(name="Arial", bold=bold,
                          color=color if color else "000000", size=size)
    cell.alignment = LEFT_ALIGN
    ws4.row_dimensions[ri].height = 16


# ════════════════════════════════════════════════════
# LƯU FILE
# ════════════════════════════════════════════════════
wb.save(OUT_FILE)
print(f"\n✅ Đã xuất: {OUT_FILE}")
print(f"   Sheet 1: Dataset_Labeled      — {len(df_export):,} dòng, 9 cột")
print(f"   Sheet 2: Nhãn1_Phân_Loại_SP  — {len(item_cat):,} sản phẩm, {df['category_label'].nunique()} danh mục")
print(f"   Sheet 3: Nhãn2_Quay_Lại      — {len(cust_df):,} khách hàng")
print(f"   Sheet 4: Phương pháp luận    — Giải thích chi tiết")
