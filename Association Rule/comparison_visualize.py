"""
╔══════════════════════════════════════════════════════════════════════╗
║     SO SÁNH & VISUALIZE — APRIORI vs FP-GROWTH                     ║
║     Groceries Vietnam Extended                                      ║
║     Chạy sau khi đã chạy apriori_vn.py và fpgrowth_vn.py          ║
║     Output : output_comparison/  (PNG)                             ║
╚══════════════════════════════════════════════════════════════════════╝

HƯỚNG DẪN CHỈNH THAM SỐ:
  Tất cả tham số có thể thay đổi được đánh dấu bằng  # ★ PARAM
  Tìm nhanh: Ctrl+F → "★ PARAM"

CÁCH SỬ DỤNG:
  Bước 1: Chạy  python apriori.py
  Bước 2: Chạy  python fpgrowth.py
  Bước 3: Chạy  python comparison_visualize.py
  
  Script này sẽ tự động:
  - Chạy benchmark nhiều ngưỡng support khác nhau
  - Đọc kết quả từ output_apriori/ và output_fpgrowth/
  - Vẽ 8 biểu đồ so sánh tổng hợp
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import time, tracemalloc, os, warnings, sys, io, json

warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

import matplotlib.font_manager as fm
VN_FONTS = ['DejaVu Sans', 'Arial', 'Liberation Sans', 'FreeSans']
available = {f.name for f in fm.fontManager.ttflist}
chosen_font = next((f for f in VN_FONTS if f in available), 'DejaVu Sans')
plt.rcParams.update({
    'font.family'       : chosen_font,
    'axes.unicode_minus': False,
    'figure.dpi'        : 150,
    'axes.spines.top'   : False,
    'axes.spines.right' : False,
})

# ══════════════════════════════════════════════════════════════════════
# ★★★  KHU VỰC THAM SỐ — CHỈNH TẠI ĐÂY  ★★★
# ══════════════════════════════════════════════════════════════════════

# --- Đường dẫn ---
INPUT_FILE   = 'Preprocessing_data.csv'   # ★ PARAM
OUT_DIR      = 'output_comparison'            # ★ PARAM
AP_DIR       = 'output_apriori'              # ★ PARAM — thư mục output của apriori_vn.py
FP_DIR       = 'output_fpgrowth'             # ★ PARAM — thư mục output của fpgrowth_vn.py

# --- Dải support để benchmark hiệu năng ---
# Liệt kê các giá trị min_support muốn so sánh (từ cao → thấp)
SUPPORT_RANGE = [0.05, 0.04, 0.03, 0.025, 0.02, 0.015, 0.01]   # ★ PARAM
# Gợi ý thêm ngưỡng thấp (cẩn thận: ngưỡng < 0.01 sẽ rất chậm với Apriori):
# SUPPORT_RANGE = [0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.015, 0.01, 0.008]

# --- Tham số khai thác luật khi benchmark ---
BENCH_CONFIDENCE = 0.20   # ★ PARAM — confidence khi chạy benchmark
BENCH_MAX_LEN    = 3      # ★ PARAM — max_len khi chạy benchmark (giới hạn để nhanh hơn)

# --- Tham số chính để so sánh chất lượng luật ---
# (nên giống với tham số trong apriori_vn.py và fpgrowth_vn.py)
MAIN_SUPPORT    = 0.01    # ★ PARAM
MAIN_CONFIDENCE = 0.20    # ★ PARAM
MAIN_LIFT       = 1.0     # ★ PARAM
MAIN_MAX_LEN    = 4       # ★ PARAM

# --- Màu sắc cho biểu đồ ---
COLOR_APRIORI  = '#e74c3c'   # ★ PARAM — Màu đỏ cho Apriori
COLOR_FPGROWTH = '#2980b9'   # ★ PARAM — Màu xanh cho FP-Growth
COLOR_SPEEDUP  = '#27ae60'   # ★ PARAM — Màu xanh lá cho speedup

# ══════════════════════════════════════════════════════════════════════
# KẾT THÚC KHU VỰC THAM SỐ
# ══════════════════════════════════════════════════════════════════════

os.makedirs(OUT_DIR, exist_ok=True)
sep_line  = '═' * 68
sep2_line = '─' * 68

def section(title):
    print(f'\n{sep_line}')
    print(f'  {title}')
    print(sep_line)

def savefig(name, tight=True):
    path = os.path.join(OUT_DIR, name)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  ✓ {name}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 1: TẢI DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 1 — TẢI DỮ LIỆU')

df = pd.read_csv(INPUT_FILE, dtype={'Member_number': int})
print(f'  Giao dịch : {df["transaction_id"].nunique():,}')
print(f'  Sản phẩm  : {df["itemDescription"].nunique():,}')

baskets = df.groupby('transaction_id')['itemDescription'] \
            .apply(list).reset_index(name='items')
transactions = baskets['items'].tolist()

te = TransactionEncoder()
te_array = te.fit_transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

print(f'  Ma trận   : {df_encoded.shape[0]:,} × {df_encoded.shape[1]}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 2: BENCHMARK HIỆU NĂNG THEO DẢI SUPPORT
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 2 — BENCHMARK HIỆU NĂNG')

print(f'\n  Tham số benchmark:')
print(f'  ├── SUPPORT_RANGE    = {SUPPORT_RANGE}')
print(f'  ├── BENCH_CONFIDENCE = {BENCH_CONFIDENCE}')
print(f'  └── BENCH_MAX_LEN    = {BENCH_MAX_LEN}')
print()
print(f'  {"Support":<10} {"AP(s)":>8} {"FP(s)":>8}  {"AP(MB)":>9} {"FP(MB)":>9}  '
      f'{"AP items":>9} {"FP items":>9}  {"Speedup":>8}')
print(f'  {sep2_line}')

bench_results = []
for sup in SUPPORT_RANGE:
    # ── Apriori ──────────────────────────────────────────────────────
    tracemalloc.start()
    t0 = time.perf_counter()
    fi_ap = apriori(df_encoded, min_support=sup, use_colnames=True, max_len=BENCH_MAX_LEN)
    t_ap  = time.perf_counter() - t0
    mem_ap = tracemalloc.get_traced_memory()[1] / 1024**2
    tracemalloc.stop()

    # ── FP-Growth ────────────────────────────────────────────────────
    tracemalloc.start()
    t0 = time.perf_counter()
    fi_fp = fpgrowth(df_encoded, min_support=sup, use_colnames=True, max_len=BENCH_MAX_LEN)
    t_fp  = time.perf_counter() - t0
    mem_fp = tracemalloc.get_traced_memory()[1] / 1024**2
    tracemalloc.stop()

    # ── Luật kết hợp ─────────────────────────────────────────────────
    try:
        rules_ap = association_rules(fi_ap, metric='confidence',
                                     min_threshold=BENCH_CONFIDENCE,
                                     num_itemsets=len(fi_ap))
        n_rules_ap = len(rules_ap)
    except Exception:
        n_rules_ap = 0

    try:
        rules_fp = association_rules(fi_fp, metric='confidence',
                                     min_threshold=BENCH_CONFIDENCE,
                                     num_itemsets=len(fi_fp))
        n_rules_fp = len(rules_fp)
    except Exception:
        n_rules_fp = 0

    speedup = t_ap / t_fp if t_fp > 0 else 0
    bench_results.append({
        'support'    : sup,
        'time_ap'    : t_ap,
        'time_fp'    : t_fp,
        'mem_ap'     : mem_ap,
        'mem_fp'     : mem_fp,
        'n_items_ap' : len(fi_ap),
        'n_items_fp' : len(fi_fp),
        'n_rules_ap' : n_rules_ap,
        'n_rules_fp' : n_rules_fp,
        'speedup'    : speedup,
        'mem_ratio'  : mem_ap / mem_fp if mem_fp > 0 else 0,
    })
    print(f'  {sup:<10.4f} {t_ap:>8.3f} {t_fp:>8.3f}  '
          f'{mem_ap:>9.2f} {mem_fp:>9.2f}  '
          f'{len(fi_ap):>9,} {len(fi_fp):>9,}  {speedup:>8.2f}×')

df_bench = pd.DataFrame(bench_results)
avg_speedup  = df_bench['speedup'].mean()
avg_mem_save = (df_bench['mem_ap'] - df_bench['mem_fp']).mean()

print(f'\n  Tốc độ FP-Growth nhanh hơn Apriori (TB): {avg_speedup:.2f}×')
print(f'  Bộ nhớ FP-Growth tiết kiệm hơn (TB)    : {avg_mem_save:.2f} MB')
df_bench.to_csv(os.path.join(OUT_DIR, 'benchmark_results.csv'),
                index=False, encoding='utf-8-sig')
print(f'  ✓ benchmark_results.csv')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 3: SO SÁNH CHẤT LƯỢNG LUẬT (tham số MAIN_*)
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 3 — SO SÁNH CHẤT LƯỢNG LUẬT')

print(f'  Khai thác với tham số:')
print(f'  min_support={MAIN_SUPPORT}  min_confidence={MAIN_CONFIDENCE}  '
      f'min_lift={MAIN_LIFT}  max_len={MAIN_MAX_LEN}')

fi_ap_main = apriori(df_encoded, min_support=MAIN_SUPPORT,
                     use_colnames=True, max_len=MAIN_MAX_LEN)
fi_fp_main = fpgrowth(df_encoded, min_support=MAIN_SUPPORT,
                      use_colnames=True, max_len=MAIN_MAX_LEN)

def extract_rules(fi):
    if len(fi) == 0:
        return pd.DataFrame()
    r = association_rules(fi, metric='confidence',
                          min_threshold=MAIN_CONFIDENCE,
                          num_itemsets=len(fi))
    r = r[r['lift'] >= MAIN_LIFT].copy()
    r['antecedents_str'] = r['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    r['consequents_str'] = r['consequents'].apply(lambda x: ', '.join(sorted(x)))
    r['rule_key'] = r['antecedents_str'] + ' → ' + r['consequents_str']
    return r.sort_values('lift', ascending=False).reset_index(drop=True)

rules_ap_main = extract_rules(fi_ap_main)
rules_fp_main = extract_rules(fi_fp_main)

print(f'\n  {"Chỉ số":<22} {"Apriori":>12}  {"FP-Growth":>12}')
print(f'  {sep2_line[:50]}')
print(f'  {"Frequent itemsets":<22} {len(fi_ap_main):>12,}  {len(fi_fp_main):>12,}')
print(f'  {"Luat ket hop":<22} {len(rules_ap_main):>12,}  {len(rules_fp_main):>12,}')

if len(rules_ap_main) > 0 and len(rules_fp_main) > 0:
    for metric in ['support', 'confidence', 'lift']:
        ap_mean = rules_ap_main[metric].mean()
        fp_mean = rules_fp_main[metric].mean()
        print(f'  {f"Avg {metric}":<22} {ap_mean:>12.4f}  {fp_mean:>12.4f}')
    
    # Luật chung
    keys_ap = set(rules_ap_main['rule_key'])
    keys_fp = set(rules_fp_main['rule_key'])
    common  = keys_ap & keys_fp
    only_ap = keys_ap - keys_fp
    only_fp = keys_fp - keys_ap
    print(f'\n  Luat chung (2 thuat toan cung tim): {len(common):,}')
    print(f'  Chi Apriori tim duoc               : {len(only_ap):,}')
    print(f'  Chi FP-Growth tim duoc             : {len(only_fp):,}')
else:
    common, only_ap, only_fp = set(), set(), set()
    print('  (Khong du luat de so sanh chi tiet)')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 4: VISUALIZE SO SÁNH
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 4 — VISUALIZE SO SÁNH')

x_labels = [f'{s:.3f}' for s in df_bench['support']]
x_pos    = np.arange(len(x_labels))
w        = 0.35

# ─── [C1] Thời gian thực thi theo support ────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].bar(x_pos - w/2, df_bench['time_ap'], w, label='Apriori',
            color=COLOR_APRIORI, alpha=0.85)
axes[0].bar(x_pos + w/2, df_bench['time_fp'], w, label='FP-Growth',
            color=COLOR_FPGROWTH, alpha=0.85)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(x_labels, rotation=35, fontsize=8)
axes[0].set_ylabel('Thoi gian (giay)', fontsize=10)
axes[0].set_title('Thoi Gian Thuc Thi', fontsize=11, fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].set_xlabel('min_support', fontsize=9)

# Bộ nhớ
axes[1].bar(x_pos - w/2, df_bench['mem_ap'], w, label='Apriori',
            color=COLOR_APRIORI, alpha=0.85)
axes[1].bar(x_pos + w/2, df_bench['mem_fp'], w, label='FP-Growth',
            color=COLOR_FPGROWTH, alpha=0.85)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(x_labels, rotation=35, fontsize=8)
axes[1].set_ylabel('Bo nho peak (MB)', fontsize=10)
axes[1].set_title('Bo Nho Su Dung', fontsize=11, fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].set_xlabel('min_support', fontsize=9)

# Speedup line
axes[2].plot(df_bench['support'], df_bench['speedup'],
             color=COLOR_SPEEDUP, marker='o', lw=2.5, ms=8, label='FP-Growth speedup')
axes[2].axhline(1.0, color='gray', ls='--', lw=1, alpha=0.6, label='Baseline (1×)')
axes[2].fill_between(df_bench['support'], 1, df_bench['speedup'],
                     alpha=0.15, color=COLOR_SPEEDUP)
for x_val, y_val in zip(df_bench['support'], df_bench['speedup']):
    axes[2].annotate(f'{y_val:.1f}×', (x_val, y_val),
                     textcoords='offset points', xytext=(0, 8),
                     ha='center', fontsize=8, color=COLOR_SPEEDUP)
axes[2].set_xlabel('min_support', fontsize=10)
axes[2].set_ylabel('Speedup (AP / FP)', fontsize=10)
axes[2].set_title('FP-Growth Nhanh Hon Apriori Bao Nhieu?', fontsize=11, fontweight='bold')
axes[2].invert_xaxis()
axes[2].legend(fontsize=9)

plt.suptitle('So Sanh Hieu Nang: Apriori vs FP-Growth', fontsize=13,
             fontweight='bold', y=1.02)
savefig('C1_performance_time_memory_speedup.png')

# ─── [C2] Số lượng itemsets & rules theo support ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(df_bench['support'], df_bench['n_items_ap'],
             color=COLOR_APRIORI, marker='s', lw=2, ms=7, label='Apriori')
axes[0].plot(df_bench['support'], df_bench['n_items_fp'],
             color=COLOR_FPGROWTH, marker='o', lw=2, ms=7, label='FP-Growth', ls='--')
axes[0].invert_xaxis()
axes[0].set_xlabel('min_support', fontsize=10)
axes[0].set_ylabel('So luong frequent itemsets', fontsize=10)
axes[0].set_title('So Luong Frequent Itemsets Theo Support', fontsize=11, fontweight='bold')
axes[0].legend(fontsize=9)
axes[0].set_yscale('log')

axes[1].plot(df_bench['support'], df_bench['n_rules_ap'],
             color=COLOR_APRIORI, marker='s', lw=2, ms=7, label='Apriori')
axes[1].plot(df_bench['support'], df_bench['n_rules_fp'],
             color=COLOR_FPGROWTH, marker='o', lw=2, ms=7, label='FP-Growth', ls='--')
axes[1].invert_xaxis()
axes[1].set_xlabel('min_support', fontsize=10)
axes[1].set_ylabel('So luong luat ket hop', fontsize=10)
axes[1].set_title('So Luong Luat Ket Hop Theo Support', fontsize=11, fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].set_yscale('log')

plt.suptitle('Tan So Ket Qua Khai Thac: Apriori vs FP-Growth', fontsize=13,
             fontweight='bold', y=1.02)
savefig('C2_itemsets_rules_count.png')

# ─── [C3] Radar chart: chất lượng luật (MAIN params) ─────────────────
if len(rules_ap_main) > 0 and len(rules_fp_main) > 0:
    categories = ['Avg Support', 'Avg Confidence', 'Avg Lift (norm)',
                  'Max Lift (norm)', 'Rule Count (norm)']
    
    max_lift_all  = max(rules_ap_main['lift'].max(), rules_fp_main['lift'].max())
    max_rules_all = max(len(rules_ap_main), len(rules_fp_main))

    vals_ap = [
        rules_ap_main['support'].mean(),
        rules_ap_main['confidence'].mean(),
        min(rules_ap_main['lift'].mean() / 5, 1.0),
        min(rules_ap_main['lift'].max() / max_lift_all, 1.0),
        len(rules_ap_main) / max_rules_all,
    ]
    vals_fp = [
        rules_fp_main['support'].mean(),
        rules_fp_main['confidence'].mean(),
        min(rules_fp_main['lift'].mean() / 5, 1.0),
        min(rules_fp_main['lift'].max() / max_lift_all, 1.0),
        len(rules_fp_main) / max_rules_all,
    ]

    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(1, 1, figsize=(8, 8), subplot_kw=dict(polar=True))
    vals_ap_plot = vals_ap + vals_ap[:1]
    vals_fp_plot = vals_fp + vals_fp[:1]
    ax.plot(angles, vals_ap_plot, 'o-', lw=2, color=COLOR_APRIORI, label='Apriori')
    ax.fill(angles, vals_ap_plot, alpha=0.20, color=COLOR_APRIORI)
    ax.plot(angles, vals_fp_plot, 's--', lw=2, color=COLOR_FPGROWTH, label='FP-Growth')
    ax.fill(angles, vals_fp_plot, alpha=0.20, color=COLOR_FPGROWTH)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title('Radar Chart: Chat Luong Luat Ket Hop\n(Apriori vs FP-Growth)',
                 fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
    savefig('C3_radar_quality_comparison.png')

# ─── [C4] Phân phối Lift: Box plot so sánh ───────────────────────────
if len(rules_ap_main) > 0 and len(rules_fp_main) > 0:
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for ax, metric in zip(axes, ['lift', 'confidence', 'support']):
        data_ap = rules_ap_main[metric].clip(upper=np.percentile(rules_ap_main[metric], 99))
        data_fp = rules_fp_main[metric].clip(upper=np.percentile(rules_fp_main[metric], 99))
        
        bp = ax.boxplot([data_ap, data_fp], labels=['Apriori', 'FP-Growth'],
                        patch_artist=True, notch=False,
                        medianprops=dict(color='black', linewidth=2))
        bp['boxes'][0].set_facecolor(COLOR_APRIORI)
        bp['boxes'][1].set_facecolor(COLOR_FPGROWTH)
        bp['boxes'][0].set_alpha(0.7)
        bp['boxes'][1].set_alpha(0.7)
        ax.set_ylabel(metric.capitalize(), fontsize=10)
        ax.set_title(f'Phan Phoi {metric.capitalize()}', fontsize=11, fontweight='bold')
    
    plt.suptitle('Phan Phoi Chi So Luat: Apriori vs FP-Growth', fontsize=13,
                 fontweight='bold', y=1.02)
    savefig('C4_distribution_boxplots.png')

# ─── [C5] Venn-style: Số luật chung / riêng ──────────────────────────
if len(rules_ap_main) > 0 and len(rules_fp_main) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Bar chart
    cats   = ['Chi Apriori', 'Chung', 'Chi FP-Growth']
    counts = [len(only_ap), len(common), len(only_fp)]
    colors_venn = [COLOR_APRIORI, '#8e44ad', COLOR_FPGROWTH]
    bars_v = axes[0].bar(cats, counts, color=colors_venn, alpha=0.85, width=0.5)
    for bar, cnt in zip(bars_v, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     str(cnt), ha='center', fontsize=11, fontweight='bold')
    axes[0].set_ylabel('So luong luat', fontsize=10)
    axes[0].set_title('Luat Chung vs Rieng', fontsize=11, fontweight='bold')

    # Pie chart
    if sum(counts) > 0:
        axes[1].pie(counts, labels=cats, colors=colors_venn,
                    autopct='%1.1f%%', startangle=90,
                    textprops={'fontsize': 10}, pctdistance=0.8)
        axes[1].set_title('Ti Le Luat Chung / Rieng', fontsize=11, fontweight='bold')

    plt.suptitle('Phan Tich Overlap Luat Ket Hop: Apriori vs FP-Growth',
                 fontsize=13, fontweight='bold', y=1.02)
    savefig('C5_rules_overlap.png')

# ─── [C6] Heatmap chênh lệch Lift của luật chung ─────────────────────
if len(common) >= 5:
    common_ap = rules_ap_main[rules_ap_main['rule_key'].isin(common)].set_index('rule_key')
    common_fp = rules_fp_main[rules_fp_main['rule_key'].isin(common)].set_index('rule_key')
    
    diff_df = pd.DataFrame({
        'lift_ap'   : common_ap['lift'],
        'lift_fp'   : common_fp['lift'],
        'conf_ap'   : common_ap['confidence'],
        'conf_fp'   : common_fp['confidence'],
    }).dropna()
    diff_df['lift_diff'] = diff_df['lift_ap'] - diff_df['lift_fp']
    diff_df['conf_diff'] = diff_df['conf_ap'] - diff_df['conf_fp']
    
    top_diff = diff_df.reindex(diff_df['lift_diff'].abs().sort_values(ascending=False).index).head(25)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    
    # Scatter: Lift AP vs Lift FP
    axes[0].scatter(diff_df['lift_ap'], diff_df['lift_fp'],
                    alpha=0.5, s=25, color='#8e44ad')
    max_lift = max(diff_df['lift_ap'].max(), diff_df['lift_fp'].max())
    axes[0].plot([0, max_lift], [0, max_lift], 'k--', lw=1, alpha=0.5, label='y=x (bang nhau)')
    axes[0].set_xlabel('Lift — Apriori', fontsize=10)
    axes[0].set_ylabel('Lift — FP-Growth', fontsize=10)
    axes[0].set_title('Tuong Quan Lift: Apriori vs FP-Growth', fontsize=11, fontweight='bold')
    axes[0].legend(fontsize=9)
    
    # Bar: Top 25 luật có chênh lệch lift lớn nhất
    colors_diff = [COLOR_APRIORI if v > 0 else COLOR_FPGROWTH for v in top_diff['lift_diff']]
    axes[1].barh(range(len(top_diff)), top_diff['lift_diff'].values,
                 color=colors_diff, alpha=0.8)
    axes[1].axvline(0, color='black', lw=0.8)
    axes[1].set_yticks(range(len(top_diff)))
    labels_diff = [k[:55] + '…' if len(k) > 55 else k for k in top_diff.index]
    axes[1].set_yticklabels(labels_diff, fontsize=7)
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Chenh lech Lift (Apriori − FP-Growth)', fontsize=9)
    axes[1].set_title('Top 25 Luat Co Lift Chenh Lech Nhieu Nhat', fontsize=11, fontweight='bold')
    
    ap_patch = mpatches.Patch(color=COLOR_APRIORI, alpha=0.8, label='Apriori cao hon')
    fp_patch = mpatches.Patch(color=COLOR_FPGROWTH, alpha=0.8, label='FP-Growth cao hon')
    axes[1].legend(handles=[ap_patch, fp_patch], fontsize=8)
    
    plt.suptitle('So Sanh Chi Tiet Lift: Luat Chung cua 2 Thuat Toan',
                 fontsize=13, fontweight='bold', y=1.01)
    savefig('C6_lift_comparison_common_rules.png')

# ─── [C7] Tổng quan dashboard ─────────────────────────────────────────
fig = plt.figure(figsize=(18, 12))
gs  = GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.38)

# 7a — Thời gian (line)
ax7a = fig.add_subplot(gs[0, :2])
ax7a.semilogy(df_bench['support'], df_bench['time_ap'],
              color=COLOR_APRIORI, marker='s', lw=2, ms=7, label='Apriori')
ax7a.semilogy(df_bench['support'], df_bench['time_fp'],
              color=COLOR_FPGROWTH, marker='o', lw=2, ms=7, label='FP-Growth')
ax7a.invert_xaxis()
ax7a.set_xlabel('min_support'); ax7a.set_ylabel('Thoi gian (s) [log]')
ax7a.set_title('Thoi Gian Thuc Thi (Log Scale)', fontweight='bold')
ax7a.legend()

# 7b — Speedup
ax7b = fig.add_subplot(gs[0, 2:])
ax7b.bar(x_labels, df_bench['speedup'], color=COLOR_SPEEDUP, alpha=0.8)
ax7b.axhline(1, color='gray', ls='--', lw=1)
ax7b.set_xlabel('min_support'); ax7b.set_ylabel('Speedup FP/AP')
ax7b.set_title(f'Speedup Trung Binh: {avg_speedup:.2f}×', fontweight='bold')
ax7b.tick_params(axis='x', rotation=40, labelsize=8)
for i, v in enumerate(df_bench['speedup']):
    ax7b.text(i, v + 0.02, f'{v:.1f}×', ha='center', fontsize=8)

# 7c — Số itemsets
ax7c = fig.add_subplot(gs[1, :2])
ax7c.semilogy(df_bench['support'], df_bench['n_items_ap'],
              color=COLOR_APRIORI, marker='s', lw=2, label='Apriori')
ax7c.semilogy(df_bench['support'], df_bench['n_items_fp'],
              color=COLOR_FPGROWTH, marker='o', lw=2, ls='--', label='FP-Growth')
ax7c.invert_xaxis()
ax7c.set_xlabel('min_support'); ax7c.set_ylabel('Freq. Itemsets [log]')
ax7c.set_title('So Luong Frequent Itemsets', fontweight='bold')
ax7c.legend()

# 7d — Số rules
ax7d = fig.add_subplot(gs[1, 2:])
ax7d.semilogy(df_bench['support'], df_bench['n_rules_ap'],
              color=COLOR_APRIORI, marker='s', lw=2, label='Apriori')
ax7d.semilogy(df_bench['support'], df_bench['n_rules_fp'],
              color=COLOR_FPGROWTH, marker='o', lw=2, ls='--', label='FP-Growth')
ax7d.invert_xaxis()
ax7d.set_xlabel('min_support'); ax7d.set_ylabel('Luat Ket Hop [log]')
ax7d.set_title('So Luong Luat Ket Hop', fontweight='bold')
ax7d.legend()

# 7e — Bộ nhớ
ax7e = fig.add_subplot(gs[2, :2])
ax7e.plot(df_bench['support'], df_bench['mem_ap'],
          color=COLOR_APRIORI, marker='s', lw=2, label='Apriori')
ax7e.plot(df_bench['support'], df_bench['mem_fp'],
          color=COLOR_FPGROWTH, marker='o', lw=2, ls='--', label='FP-Growth')
ax7e.fill_between(df_bench['support'], df_bench['mem_fp'], df_bench['mem_ap'],
                  alpha=0.12, color=COLOR_APRIORI, label='Chenh lech bo nho')
ax7e.invert_xaxis()
ax7e.set_xlabel('min_support'); ax7e.set_ylabel('Bo nho peak (MB)')
ax7e.set_title('Bo Nho Su Dung', fontweight='bold')
ax7e.legend()

# 7f — Summary bar
ax7f = fig.add_subplot(gs[2, 2:])
summary_metrics = ['time_ap', 'time_fp', 'mem_ap', 'mem_fp']
summary_labels  = ['AP Time', 'FP Time', 'AP Mem', 'FP Mem']
summary_colors  = [COLOR_APRIORI, COLOR_FPGROWTH, COLOR_APRIORI, COLOR_FPGROWTH]
# Normalize để so sánh được
row_main = df_bench[df_bench['support'] == SUPPORT_RANGE[-1]].iloc[0]
summary_vals = [row_main['time_ap'], row_main['time_fp'],
                row_main['mem_ap'] / 10, row_main['mem_fp'] / 10]
bars_s = ax7f.bar(summary_labels, summary_vals, color=summary_colors, alpha=0.85)
for bar, val in zip(bars_s, summary_vals):
    ax7f.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
              f'{val:.3f}', ha='center', fontsize=9, fontweight='bold')
ax7f.set_title(f'Tom Tat tai support={SUPPORT_RANGE[-1]}\n(Mem / 10 de de nhin)',
               fontweight='bold')
ax7f.set_ylabel('Gia tri')

fig.suptitle('DASHBOARD TONG HOP — Apriori vs FP-Growth', fontsize=15,
             fontweight='bold', y=1.01)
savefig('C7_dashboard_overview.png')

# ─── [C8] Bảng so sánh tổng kết (table visual) ───────────────────────
fig, ax = plt.subplots(figsize=(14, 7))
ax.axis('off')

table_data = [
    ['Tieu chi', 'Apriori', 'FP-Growth', 'Nhan xet'],
    ['Thuat toan',
     'Generate & Test\n(candidate itemsets)',
     'FP-Tree (chia nho\nbai toan)',
     'FP-Growth khong sinh\ncandidate'],
    ['Do phuc tap',
     'O(2^n) trong\nworst case',
     'O(n × T) voi T\n= chieu cao cay',
     'FP-Growth hieu qua\nhon voi du lieu lon'],
    ['Thoi gian',
     f'{df_bench["time_ap"].mean():.3f}s (TB)',
     f'{df_bench["time_fp"].mean():.3f}s (TB)',
     f'FP-Growth nhanh\nhon {avg_speedup:.1f}× (TB)'],
    ['Bo nho',
     f'{df_bench["mem_ap"].mean():.1f} MB (TB)',
     f'{df_bench["mem_fp"].mean():.1f} MB (TB)',
     f'FP-Growth tiet kiem\nhon {avg_mem_save:.1f} MB (TB)'],
    ['So luong luat',
     f'{len(rules_ap_main):,}' if len(rules_ap_main) > 0 else 'N/A',
     f'{len(rules_fp_main):,}' if len(rules_fp_main) > 0 else 'N/A',
     'Ket qua nhu nhau\nvoi cung tham so'],
    ['Kha nang mo rong',
     'Kho voi du lieu\nlon/sparse',
     'Tot hon voi\ndu lieu dense',
     'FP-Growth phu hop\nhon cho san xuat'],
    ['Uu diem',
     'Don gian, de hieu\nde debug',
     'Nhanh, it bo nho\nkhong sinh candidate',
     '-'],
    ['Nhuoc diem',
     'Cham khi support\nnho, nhieu scan',
     'Ton RAM khi xay\nFP-Tree ban dau',
     '-'],
]

col_widths = [0.22, 0.23, 0.23, 0.32]
row_height = 0.10
colors_row = ['#2c3e50', '#ecf0f1', '#dfe6e9', '#ecf0f1',
              '#dfe6e9', '#ecf0f1', '#dfe6e9', '#ecf0f1', '#dfe6e9']
text_colors = ['white'] + ['black'] * (len(table_data) - 1)

y_start = 0.98
for r_idx, (row_data, bg, tc) in enumerate(zip(table_data, colors_row, text_colors)):
    x_start = 0.0
    for c_idx, (cell, cw) in enumerate(zip(row_data, col_widths)):
        rect = plt.Rectangle((x_start, y_start - row_height), cw, row_height,
                              linewidth=1, edgecolor='white', facecolor=bg)
        ax.add_patch(rect)
        ax.text(x_start + cw/2, y_start - row_height/2, cell,
                ha='center', va='center', fontsize=8.5,
                color=tc, fontweight='bold' if r_idx == 0 else 'normal',
                wrap=True)
        x_start += cw
    y_start -= row_height

ax.set_xlim(0, 1)
ax.set_ylim(y_start - 0.01, 1.01)
ax.set_title('Bang So Sanh Tong Hop: Apriori vs FP-Growth',
             fontsize=14, fontweight='bold', pad=15, color='#2c3e50')
savefig('C8_comparison_table.png')


# ══════════════════════════════════════════════════════════════════════
# TỔNG KẾT
# ══════════════════════════════════════════════════════════════════════
section('TỔNG KẾT — SO SÁNH')
print(f'''
  ┌─────────────────────────────────────────────────────────────┐
  │  THAM SỐ ĐÃ DÙNG                                           │
  │    SUPPORT_RANGE    = {str(SUPPORT_RANGE)[:38]}  │
  │    BENCH_CONFIDENCE = {BENCH_CONFIDENCE}  (★ PARAM)                    │
  │    BENCH_MAX_LEN    = {BENCH_MAX_LEN}  (★ PARAM)                    │
  │    MAIN_SUPPORT     = {MAIN_SUPPORT}  (★ PARAM)                    │
  │    MAIN_CONFIDENCE  = {MAIN_CONFIDENCE}  (★ PARAM)                    │
  ├─────────────────────────────────────────────────────────────┤
  │  KẾT QUẢ BENCHMARK                                         │
  │    FP-Growth nhanh hon AP (TB) : {avg_speedup:>6.2f}×                  │
  │    FP-Growth tiet kiem mem (TB): {avg_mem_save:>6.2f} MB               │
  ├─────────────────────────────────────────────────────────────┤
  │  SO SANH CHAT LUONG LUAT (support={MAIN_SUPPORT})           │
  │    Luat AP    : {len(rules_ap_main):>10,}                         │
  │    Luat FP    : {len(rules_fp_main):>10,}                         │
  │    Luat chung : {len(common):>10,}                         │
  │    Chi AP     : {len(only_ap):>10,}                         │
  │    Chi FP     : {len(only_fp):>10,}                         │
  ├─────────────────────────────────────────────────────────────┤
  │  OUTPUT : {OUT_DIR}/                                  │
  │    C1_performance_time_memory_speedup.png               │
  │    C2_itemsets_rules_count.png                          │
  │    C3_radar_quality_comparison.png                      │
  │    C4_distribution_boxplots.png                         │
  │    C5_rules_overlap.png                                 │
  │    C6_lift_comparison_common_rules.png                  │
  │    C7_dashboard_overview.png                            │
  │    C8_comparison_table.png                              │
  │    benchmark_results.csv                                │
  └─────────────────────────────────────────────────────────────┘
''')
