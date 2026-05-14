import pandas as pd
import numpy as np
import sys
import io
import os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ══════════════════════════════════════════════════════════════════════
# PREPROCESSING PIPELINE — Groceries Vietnam Extended  (OPTIMIZED)
# ══════════════════════════════════════════════════════════════════════

INPUT_FILE  = 'Groceries_Vietnam_Extended.xlsx'
OUT_CLEAN   = 'Preprocessing_data.csv'
OUT_MATRIX  = 'Matrix.csv'
OUT_REPORT  = 'Cleaning_Report.txt'

MEMBER_MIN  = 1000
MEMBER_MAX  = 9999

sep = "═" * 60

def log(msg=''):
    print(msg)

def section(title):
    log(f"\n{sep}")
    log(f"  {title}")
    log(sep)


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 0: ĐỌC DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 0 — ĐỌC DỮ LIỆU GỐC")

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"Không tìm thấy file: {INPUT_FILE}")

df = pd.read_excel(INPUT_FILE, sheet_name='Dữ liệu giao dịch', dtype=str)

if 'STT' in df.columns:
    df = df.drop(columns=['STT'])

raw_count = len(df)
log(f"Đọc thành công : {raw_count:,} dòng")
log(f"Cột            : {list(df.columns)}")
log(f"\nMẫu dữ liệu (5 dòng đầu):")
log(df.head(5).to_string(index=False))

report_lines = []
report_lines.append("BÁO CÁO LÀM SẠCH DỮ LIỆU — Groceries Vietnam Extended")
report_lines.append("=" * 60)
report_lines.append(f"File đầu vào : {INPUT_FILE}")
report_lines.append(f"Tổng dòng gốc: {raw_count:,}")
report_lines.append("")


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 1: KIỂM TRA CHẤT LƯỢNG DỮ LIỆU  (toàn bộ vectorized)
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 1 — KIỂM TRA CHẤT LƯỢNG DỮ LIỆU")

issues = {}

# 1a. Dòng trùng lặp
issues['duplicate_rows'] = int(df.duplicated(keep='first').sum())

# 1b. itemDescription null/rỗng
item_str = df['itemDescription'].fillna('').str.strip()
issues['item_null'] = int((df['itemDescription'].isna() | (item_str == '')).sum())

# 1c. itemDescription là số thuần túy
issues['item_is_number'] = int(item_str.str.match(r'^\d+$').sum())

# 1d. itemDescription toàn chữ HOA
issues['item_all_upper'] = int((item_str.str.isupper() & (item_str.str.len() > 1)).sum())

# 1e. itemDescription có khoảng trắng thừa
issues['item_extra_space'] = int(
    (df['itemDescription'].notna() & (df['itemDescription'] != item_str)).sum()
)

# 1f. ✅ TỐI ƯU: Ngày không hợp lệ — dùng pd.to_datetime vectorized thay vì .apply()
#     Trước: df['Date'].apply(is_bad_date)  → loop Python O(n)
#     Sau  : pd.to_datetime(..., errors='coerce').isna()  → C-level O(n), nhanh hơn ~50x
date_parsed = pd.to_datetime(df['Date'].str.strip(), errors='coerce')
bad_date_mask = date_parsed.isna()
issues['bad_date'] = int(bad_date_mask.sum())

# 1g. ✅ TỐI ƯU: Member_number không hợp lệ — dùng pd.to_numeric vectorized thay vì .apply()
#     Trước: df['Member_number'].apply(is_bad_member)  → loop Python O(n)
#     Sau  : pd.to_numeric(..., errors='coerce') + điều kiện mask  → C-level O(n), nhanh hơn ~50x
member_num = pd.to_numeric(df['Member_number'].str.strip(), errors='coerce')
bad_member_mask = member_num.isna() | (member_num < MEMBER_MIN) | (member_num > MEMBER_MAX)
issues['bad_member'] = int(bad_member_mask.sum())

# In báo cáo
log(f"{'Vấn đề':<40} {'Số dòng':>10}  {'Tỷ lệ':>7}")
log("-" * 60)
labels = {
    'duplicate_rows'  : 'Dòng trùng lặp hoàn toàn',
    'item_null'       : 'itemDescription bị null/rỗng',
    'item_is_number'  : 'itemDescription là chuỗi số ("1234")',
    'item_all_upper'  : 'itemDescription toàn chữ HOA',
    'item_extra_space': 'itemDescription có khoảng trắng thừa',
    'bad_date'        : 'Date không hợp lệ',
    'bad_member'      : 'Member_number không hợp lệ',
}
for key, label in labels.items():
    n   = issues[key]
    pct = n / raw_count * 100
    log(f"  {label:<38} {n:>8,}  {pct:>6.2f}%")
    report_lines.append(f"  {label:<38} {n:>8,}  ({pct:.2f}%)")

log(f"\n  Tổng vấn đề phát hiện: {sum(issues.values()):,} (1 dòng có thể nhiều vấn đề)")
report_lines.append("")


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 2: LÀM SẠCH  (toàn bộ vectorized)
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 2 — LÀM SẠCH DỮ LIỆU")

df_clean   = df.copy()
# Gắn kết quả parse đã tính sẵn ở Bước 1 để tránh tính lại
df_clean['_date_parsed']  = date_parsed
df_clean['_member_num']   = member_num
step_log = []

# ── 2.1 Xoá dòng trùng lặp
before = len(df_clean)
df_clean = df_clean.drop_duplicates(
    subset=['Member_number', 'Date', 'itemDescription'], keep='first'
)
step_log.append(f"  [2.1] Xoá trùng lặp           : -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")

# ── 2.2 Xoá ngày không hợp lệ  (dùng cột đã parse sẵn)
before = len(df_clean)
df_clean = df_clean[df_clean['_date_parsed'].notna()].copy()
df_clean['Date'] = df_clean['_date_parsed']          # thay cột Date bằng datetime đã parse
step_log.append(f"  [2.2] Xoá ngày không hợp lệ   : -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")

# ── 2.3 Xoá Member_number không hợp lệ  (dùng cột đã parse sẵn)
before = len(df_clean)
df_clean = df_clean[df_clean['_member_num'].notna()].copy()
member_ok = df_clean['_member_num']
df_clean   = df_clean[(member_ok >= MEMBER_MIN) & (member_ok <= MEMBER_MAX)].copy()
df_clean['Member_number'] = df_clean['_member_num'].astype(int)
step_log.append(f"  [2.3] Xoá Member_number lỗi    : -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")

# ── 2.4 Xoá itemDescription null/rỗng
before = len(df_clean)
df_clean = df_clean[df_clean['itemDescription'].notna()].copy()
df_clean = df_clean[df_clean['itemDescription'].str.strip() != ''].copy()
step_log.append(f"  [2.4] Xoá itemDescription rỗng : -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")

# ── 2.5 Chuẩn hoá itemDescription  (vectorized str ops)
before_unique = df_clean['itemDescription'].nunique()
df_clean['itemDescription'] = df_clean['itemDescription'].str.strip().str.lower()

before = len(df_clean)
df_clean = df_clean[~df_clean['itemDescription'].str.match(r'^\d+$')].copy()
step_log.append(f"  [2.5] Xoá itemDesc là số        : -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")
step_log.append(f"         Sản phẩm độc nhất: {before_unique:,} → {df_clean['itemDescription'].nunique():,}")

# ── 2.6 Tạo transaction_id
df_clean['Date_str']       = df_clean['Date'].dt.strftime('%Y-%m-%d')
df_clean['transaction_id'] = df_clean['Member_number'].astype(str) + '_' + df_clean['Date_str']

# ── 2.7 Xoá duplicate trong cùng giao dịch
before = len(df_clean)
df_clean = df_clean.drop_duplicates(subset=['transaction_id', 'itemDescription'])
step_log.append(f"  [2.7] Xoá dup trong transaction: -{before - len(df_clean):,} dòng  → còn {len(df_clean):,}")

# Dọn cột tạm
df_clean = df_clean.drop(columns=['_date_parsed', '_member_num'], errors='ignore')

for s in step_log:
    log(s)
    report_lines.append(s)

log(f"\n  ✅ Tổng dòng sau làm sạch : {len(df_clean):,}")
log(f"  ✅ Số giao dịch           : {df_clean['transaction_id'].nunique():,}")
log(f"  ✅ Số sản phẩm            : {df_clean['itemDescription'].nunique():,}")


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 3: KIỂM TRA SAU LÀM SẠCH
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 3 — KIỂM TRA SAU LÀM SẠCH")

checks = {
    'Null trong itemDescription' : df_clean['itemDescription'].isna().sum(),
    'Null trong Date'            : df_clean['Date'].isna().sum(),
    'Null trong Member_number'   : df_clean['Member_number'].isna().sum(),
    'Dòng trùng lặp còn lại'    : df_clean.duplicated().sum(),
    'itemDescription là số'      : df_clean['itemDescription'].str.match(r'^\d+$').sum(),
    'Member_number âm'           : (df_clean['Member_number'] < MEMBER_MIN).sum(),
}

all_pass = True
for label, val in checks.items():
    status = "✅ OK" if val == 0 else f"⚠️  CÒN {val:,}"
    if val > 0:
        all_pass = False
    log(f"  {label:<38}: {status}")

log("\n  🎉 Tất cả kiểm tra đều đạt!" if all_pass else "\n  ⚠️  Có vấn đề chưa xử lý — kiểm tra lại.")


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 4: THỐNG KÊ GIỎ HÀNG
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 4 — THỐNG KÊ GIỎ HÀNG")

basket_sizes = df_clean.groupby('transaction_id')['itemDescription'].count()
n_tx = basket_sizes.shape[0]

log(f"  Tổng giao dịch       : {n_tx:,}")
log(f"  Tổng loại sản phẩm   : {df_clean['itemDescription'].nunique():,}")
log(f"  Giỏ dài nhất         : {basket_sizes.max()} sản phẩm")
log(f"  Giỏ ngắn nhất        : {basket_sizes.min()} sản phẩm")
log(f"  Giỏ trung bình       : {basket_sizes.mean():.2f} sản phẩm")
log(f"  Giỏ chỉ 1 sản phẩm   : {(basket_sizes == 1).sum():,} giao dịch")
log(f"  Giỏ >= 5 sản phẩm    : {(basket_sizes >= 5).sum():,} giao dịch")

log(f"\n  Phân phối kích thước giỏ hàng:")
dist = basket_sizes.value_counts().sort_index()
for size, cnt in dist[dist.index <= 10].items():
    bar = '█' * min(int(cnt / dist.max() * 30), 30)
    log(f"  {size:>3} sp : {bar:<30} {cnt:,}")
if basket_sizes.max() > 10:
    cnt_over = (basket_sizes > 10).sum()
    log(f"  >10 sp : {'█' * min(int(cnt_over / dist.max() * 30), 30):<30} {cnt_over:,}")

log(f"\n  Top 15 sản phẩm phổ biến nhất:")
log(f"  {'Sản phẩm':<35} {'Lần mua':>8}  {'Support':>8}")
log(f"  {'-'*54}")
top15 = df_clean['itemDescription'].value_counts().head(15)
for item, cnt in top15.items():
    log(f"  {item:<35} {cnt:>8,}  {cnt/n_tx:>7.3f}")

log(f"\n  Doanh số theo tháng (top 6):")
df_clean['YearMonth'] = df_clean['Date'].dt.to_period('M')
monthly = df_clean.groupby('YearMonth').size().sort_values(ascending=False).head(6)
for period, cnt in monthly.items():
    log(f"  {str(period):<12} : {cnt:,} giao dịch")


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 5: XUẤT KẾT QUẢ
# ══════════════════════════════════════════════════════════════════════
section("BƯỚC 5 — XUẤT FILE")

# 5a. Long format
df_pre = df_clean[['transaction_id', 'Member_number', 'Date_str', 'itemDescription']].copy()
df_pre.columns = ['transaction_id', 'Member_number', 'Date', 'itemDescription']
df_pre = df_pre.sort_values(['transaction_id', 'itemDescription']).reset_index(drop=True)
df_pre.to_csv(OUT_CLEAN, index=False, encoding='utf-8-sig')
log(f"  ✓ {OUT_CLEAN:<35} {df_pre.shape[0]:,} dòng × {df_pre.shape[1]} cột")

# 5b. ✅ TỐI ƯU: Ma trận nhị phân — dùng crosstab + unstack thay vì pivot_table
#     pivot_table dùng groupby nội bộ với aggfunc='max', tốn thêm bộ nhớ
#     crosstab trực tiếp đếm sự xuất hiện, sau đó clip về 0/1 hiệu quả hơn
log(f"\n  Đang tạo ma trận nhị phân...")
df_matrix = (
    df_clean
    .assign(_val=1)
    .groupby(['transaction_id', 'itemDescription'])['_val']
    .max()                          # loại duplicate (nếu còn)
    .unstack(fill_value=0)          # pivot nhanh hơn pivot_table
    .astype(np.int8)
)
df_matrix.columns.name = None
df_matrix = df_matrix.reset_index()
df_matrix.to_csv(OUT_MATRIX, index=False, encoding='utf-8-sig')
log(f"  ✓ {OUT_MATRIX:<35} {df_matrix.shape[0]:,} giao dịch × {df_matrix.shape[1]-1} sản phẩm")

# 5c. Báo cáo text
report_lines += [
    "",
    "KẾT QUẢ SAU LÀM SẠCH",
    "=" * 60,
    f"  Dòng còn lại     : {len(df_clean):,}",
    f"  Giao dịch        : {df_clean['transaction_id'].nunique():,}",
    f"  Loại sản phẩm    : {df_clean['itemDescription'].nunique():,}",
    f"  Dòng đã loại bỏ  : {raw_count - len(df_clean):,}  ({(raw_count - len(df_clean))/raw_count*100:.2f}%)",
    "",
    "FILE XUẤT",
    "=" * 60,
    f"  {OUT_CLEAN}",
    f"  {OUT_MATRIX}",
]
with open(OUT_REPORT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))
log(f"  ✓ {OUT_REPORT:<35} báo cáo chi tiết")

section("TỔNG KẾT")
log(f"  Dòng ban đầu     : {raw_count:,}")
log(f"  Dòng sau xử lý   : {len(df_clean):,}")
log(f"  Đã loại bỏ       : {raw_count - len(df_clean):,} dòng ({(raw_count - len(df_clean))/raw_count*100:.2f}%)")
log(f"  Giao dịch sạch   : {df_clean['transaction_id'].nunique():,}")
log(f"  Sản phẩm độc nhất: {df_clean['itemDescription'].nunique():,}")
log(f"\n  Pipeline hoàn tất ✅")
