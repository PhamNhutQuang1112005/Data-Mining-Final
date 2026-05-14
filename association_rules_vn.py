"""
╔══════════════════════════════════════════════════════════════════════╗
║        KHAI THÁC LUẬT KẾT HỢP — GROCERIES VIETNAM EXTENDED         ║
║        Thuật toán: Apriori & FP-Growth                              ║
║        Phân tích: Frequent Itemsets, Rules, So sánh hiệu năng       ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import networkx as nx
import time, tracemalloc, os, warnings, sys, io

warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
from mlxtend.preprocessing import TransactionEncoder

# ─── Cấu hình font tiếng Việt ───────────────────────────────────────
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

INPUT_FILE = 'Preprocessing_data_VN.csv'
OUT_DIR    = 'output_rules'
os.makedirs(OUT_DIR, exist_ok=True)

sep  = '═' * 68
sep2 = '─' * 68

def section(title):
    print(f'\n{sep}')
    print(f'  {title}')
    print(sep)


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 1: ĐỌC & CHUẨN BỊ DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 1 — ĐỌC & CHUẨN BỊ DỮ LIỆU')

df = pd.read_csv(INPUT_FILE, dtype={'Member_number': int})
print(f'  Dòng đọc vào  : {len(df):,}')
print(f'  Giao dịch     : {df["transaction_id"].nunique():,}')
print(f'  Sản phẩm      : {df["itemDescription"].nunique():,}')

# Nhóm thành danh sách giỏ hàng
baskets = df.groupby('transaction_id')['itemDescription'] \
            .apply(list).reset_index(name='items')
transactions = baskets['items'].tolist()

# One-hot encode
te = TransactionEncoder()
te_array = te.fit_transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

print(f'  Ma trận one-hot: {df_encoded.shape[0]:,} × {df_encoded.shape[1]}')
print(f'  Mật độ (density): {df_encoded.values.mean():.4f}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 2: GỢI Ý NGƯỠNG TỐI ƯU DỰA TRÊN DATA
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 2 — GỢI Ý NGƯỠNG TỐI ƯU')

n_tx = df_encoded.shape[0]
item_support = df_encoded.mean().sort_values(ascending=False)

print(f'\n  Thống kê support của {len(item_support)} sản phẩm:')
print(f'  {"Phân vị":<18} {"Support":>10}  {"≈ số giao dịch":>16}')
print(f'  {sep2}')
for pct in [99, 95, 90, 75, 50, 25, 10, 5]:
    val = np.percentile(item_support.values, pct)
    print(f'  Top {100-pct:>3}% items   {val:>10.4f}  {int(val*n_tx):>14,}')

# Gợi ý ngưỡng: chọn support sao cho ~100–300 frequent itemsets
SUGGESTED_SUPPORT    = round(float(np.percentile(item_support.values, 90)), 4)
SUGGESTED_CONFIDENCE = 0.30
SUGGESTED_LIFT       = 1.0

print(f'\n  ┌── GỢI Ý NGƯỠNG ──────────────────────────────────────────┐')
print(f'  │  min_support    = {SUGGESTED_SUPPORT}  (top 10% sản phẩm phổ biến)  │')
print(f'  │  min_confidence = {SUGGESTED_CONFIDENCE}                                   │')
print(f'  │  min_lift       = {SUGGESTED_LIFT}                                   │')
print(f'  └──────────────────────────────────────────────────────────┘')

MIN_SUPPORT    = SUGGESTED_SUPPORT
MIN_CONFIDENCE = SUGGESTED_CONFIDENCE
MIN_LIFT       = SUGGESTED_LIFT


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 3: PHÂN TÍCH FREQUENT ITEMSETS
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 3 — PHÂN TÍCH FREQUENT ITEMSETS (FP-GROWTH)')

tracemalloc.start()
t0 = time.perf_counter()
freq_items = fpgrowth(df_encoded, min_support=MIN_SUPPORT, use_colnames=True)
t_fp_freq  = time.perf_counter() - t0
mem_fp     = tracemalloc.get_traced_memory()[1] / 1024**2
tracemalloc.stop()

freq_items['length'] = freq_items['itemsets'].apply(len)
freq_items = freq_items.sort_values('support', ascending=False).reset_index(drop=True)

print(f'  Tổng frequent itemsets: {len(freq_items):,}')
print(f'\n  Phân bổ theo độ dài:')
for l, cnt in freq_items['length'].value_counts().sort_index().items():
    bar = '█' * min(int(cnt / freq_items['length'].value_counts().max() * 28), 28)
    label = f'{l}-itemset'
    print(f'  {label:<12} {bar:<28} {cnt:,}')

print(f'\n  Top 20 Frequent Itemsets:')
print(f'  {"#":<4} {"Itemset":<50} {"Support":>8}')
print(f'  {sep2}')
for i, row in freq_items.head(20).iterrows():
    items_str = ', '.join(sorted(row['itemsets']))
    if len(items_str) > 48:
        items_str = items_str[:45] + '...'
    print(f'  {i+1:<4} {items_str:<50} {row["support"]:>8.4f}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 4: KHAI THÁC LUẬT KẾT HỢP
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 4 — KHAI THÁC LUẬT KẾT HỢP')

rules = association_rules(freq_items, metric='confidence',
                          min_threshold=MIN_CONFIDENCE,
                          num_itemsets=len(freq_items))
rules = rules[rules['lift'] >= MIN_LIFT].copy()
rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)

# Thêm cột tiện ích
rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))
rules['rule_str']        = rules['antecedents_str'] + '  →  ' + rules['consequents_str']
rules['leverage']        = rules['leverage'].round(6)
rules['conviction']      = rules['conviction'].round(4)

print(f'  Tổng luật tìm được: {len(rules):,}')
print(f'\n  Thống kê chỉ số luật:')
print(f'  {"Chỉ số":<16} {"Min":>8}  {"Mean":>8}  {"Median":>8}  {"Max":>8}')
print(f'  {sep2}')
for col in ['support', 'confidence', 'lift', 'leverage', 'conviction']:
    s = rules[col].replace([np.inf, -np.inf], np.nan).dropna()
    print(f'  {col:<16} {s.min():>8.4f}  {s.mean():>8.4f}  {s.median():>8.4f}  {s.max():>8.4f}')

# Phân loại luật theo strength
def classify_rule(row):
    if row['lift'] >= 3 and row['confidence'] >= 0.5:
        return 'Rất mạnh'
    elif row['lift'] >= 2:
        return 'Mạnh'
    elif row['lift'] >= 1.5:
        return 'Trung bình'
    else:
        return 'Yếu'

rules['strength'] = rules.apply(classify_rule, axis=1)
strength_counts = rules['strength'].value_counts()
print(f'\n  Phân loại độ mạnh luật:')
for s, cnt in strength_counts.items():
    pct = cnt / len(rules) * 100
    print(f'  {s:<14} : {cnt:>5,} luật ({pct:.1f}%)')

print(f'\n  Top 20 Luật (sắp xếp theo Lift):')
print(f'  {"#":<4} {"Luật":<52} {"Sup":>6}  {"Conf":>6}  {"Lift":>6}')
print(f'  {sep2}')
for i, row in rules.head(20).iterrows():
    rule = row['rule_str']
    if len(rule) > 50:
        rule = rule[:47] + '...'
    print(f'  {i+1:<4} {rule:<52} {row["support"]:>6.3f}  {row["confidence"]:>6.3f}  {row["lift"]:>6.2f}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 5: SO SÁNH HIỆU NĂNG APRIORI VS FP-GROWTH
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 5 — SO SÁNH HIỆU NĂNG APRIORI vs FP-GROWTH')

support_thresholds = [0.05, 0.04, 0.03, 0.02, 0.015, MIN_SUPPORT]
results_perf = []

print(f'\n  {"Support":<10} {"Apriori(s)":>11} {"FPG(s)":>9}  {"Apriori(MB)":>12} {"FPG(MB)":>9}  {"#Items"}')
print(f'  {sep2}')

for sup in support_thresholds:
    # Apriori
    tracemalloc.start()
    t0 = time.perf_counter()
    fi_ap = apriori(df_encoded, min_support=sup, use_colnames=True)
    t_ap  = time.perf_counter() - t0
    mem_ap = tracemalloc.get_traced_memory()[1] / 1024**2
    tracemalloc.stop()

    # FP-Growth
    tracemalloc.start()
    t0 = time.perf_counter()
    fi_fp = fpgrowth(df_encoded, min_support=sup, use_colnames=True)
    t_fp  = time.perf_counter() - t0
    mem_fp2 = tracemalloc.get_traced_memory()[1] / 1024**2
    tracemalloc.stop()

    n_items = len(fi_fp)
    speedup = t_ap / t_fp if t_fp > 0 else 0
    results_perf.append({
        'support'   : sup,
        'time_ap'   : t_ap,
        'time_fp'   : t_fp,
        'mem_ap'    : mem_ap,
        'mem_fp'    : mem_fp2,
        'n_items'   : n_items,
        'speedup'   : speedup,
    })
    print(f'  {sup:<10.4f} {t_ap:>11.3f} {t_fp:>9.3f}  {mem_ap:>12.2f} {mem_fp2:>9.2f}  {n_items:,}')

df_perf = pd.DataFrame(results_perf)
avg_speedup = df_perf['speedup'].mean()
print(f'\n  Tốc độ FP-Growth nhanh hơn Apriori trung bình: {avg_speedup:.2f}×')
print(f'  Bộ nhớ FP-Growth ít hơn Apriori trung bình  : '
      f'{(df_perf["mem_ap"] - df_perf["mem_fp"]).mean():.2f} MB')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 6: VISUALIZE
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 6 — VISUALIZE (lưu vào thư mục output_rules/)')

CMAP_MAIN = LinearSegmentedColormap.from_list('vn', ['#e8f4f8', '#1a6fa8'])

# ── Hàm lưu hình ────────────────────────────────────────────────────
def savefig(name, tight=True):
    path = os.path.join(OUT_DIR, name)
    if tight:
        plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'  ✓ {name}')

# ─────────────────────────────────────────────────────────────────────
# [V1] Top 20 Frequent Items
# ─────────────────────────────────────────────────────────────────────
top20_items = item_support.head(20)
fig, ax = plt.subplots(figsize=(11, 6))
colors = plt.cm.Blues(np.linspace(0.4, 0.85, len(top20_items)))[::-1]
bars = ax.barh(range(len(top20_items)), top20_items.values, color=colors, height=0.7)
ax.set_yticks(range(len(top20_items)))
ax.set_yticklabels(top20_items.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Support', fontsize=10)
ax.set_title('Top 20 Sản Phẩm Phổ Biến Nhất', fontsize=13, fontweight='bold', pad=12)
for bar, val in zip(bars, top20_items.values):
    ax.text(val + 0.0005, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=8, color='#333')
ax.set_xlim(0, top20_items.values[0] * 1.15)
savefig('V1_top20_frequent_items.png')

# ─────────────────────────────────────────────────────────────────────
# [V2] Phân phối kích thước giỏ hàng
# ─────────────────────────────────────────────────────────────────────
basket_sz = df.groupby('transaction_id')['itemDescription'].count()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Histogram
axes[0].hist(basket_sz[basket_sz <= 15], bins=15, color='#2980b9',
             edgecolor='white', linewidth=0.6, alpha=0.85)
axes[0].axvline(basket_sz.mean(), color='#e74c3c', lw=2, ls='--',
                label=f'Trung bình: {basket_sz.mean():.2f}')
axes[0].axvline(basket_sz.median(), color='#f39c12', lw=2, ls='-.',
                label=f'Trung vị: {basket_sz.median():.0f}')
axes[0].set_xlabel('Số sản phẩm / giỏ hàng', fontsize=10)
axes[0].set_ylabel('Số giao dịch', fontsize=10)
axes[0].set_title('Phân Phối Kích Thước Giỏ Hàng', fontsize=12, fontweight='bold')
axes[0].legend(fontsize=9)

# Boxplot theo năm
df['Year'] = pd.to_datetime(df['Date']).dt.year
year_basket = df.groupby(['transaction_id', 'Year'])['itemDescription'].count().reset_index()
year_basket.columns = ['transaction_id', 'Year', 'n_items']
years = sorted(year_basket['Year'].unique())
data_by_year = [year_basket[year_basket['Year'] == y]['n_items'].values for y in years]
bp = axes[1].boxplot(data_by_year, labels=years, patch_artist=True, notch=False,
                     medianprops=dict(color='#e74c3c', linewidth=2))
colors_box = plt.cm.Blues(np.linspace(0.3, 0.8, len(years)))
for patch, color in zip(bp['boxes'], colors_box):
    patch.set_facecolor(color)
axes[1].set_xlabel('Năm', fontsize=10)
axes[1].set_ylabel('Số sản phẩm / giỏ hàng', fontsize=10)
axes[1].set_title('Kích Thước Giỏ Hàng Theo Năm', fontsize=12, fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
plt.suptitle('Phân Tích Giỏ Hàng', fontsize=14, fontweight='bold', y=1.02)
savefig('V2_basket_distribution.png')

# ─────────────────────────────────────────────────────────────────────
# [V3] Scatter plot: Support vs Confidence (màu = Lift)
# ─────────────────────────────────────────────────────────────────────
rules_plot = rules[rules['conviction'] < 10].copy()
fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(
    rules_plot['support'], rules_plot['confidence'],
    c=rules_plot['lift'].clip(upper=5),
    cmap='RdYlGn', alpha=0.65, s=40, edgecolors='none'
)
cb = plt.colorbar(sc, ax=ax)
cb.set_label('Lift', fontsize=10)
ax.set_xlabel('Support', fontsize=11)
ax.set_ylabel('Confidence', fontsize=11)
ax.set_title('Phân Bố Luật Kết Hợp: Support vs Confidence\n(màu = Lift, xanh = cao)',
             fontsize=12, fontweight='bold')
# Đánh dấu vùng "rules mạnh"
from matplotlib.patches import FancyArrowPatch
ax.axhline(0.5, color='gray', lw=0.8, ls='--', alpha=0.5)
ax.axvline(rules_plot['support'].median(), color='gray', lw=0.8, ls='--', alpha=0.5)
savefig('V3_scatter_support_confidence_lift.png')

# ─────────────────────────────────────────────────────────────────────
# [V4] Top 20 rules theo Lift — bar chart ngang
# ─────────────────────────────────────────────────────────────────────
top20_rules = rules.head(20).copy()
fig, ax = plt.subplots(figsize=(13, 8))
y_pos = range(len(top20_rules))
colors_r = plt.cm.YlOrRd(top20_rules['lift'].values / top20_rules['lift'].max())
bars = ax.barh(y_pos, top20_rules['lift'].values, color=colors_r, height=0.65)
labels = [f"{row['antecedents_str']}  →  {row['consequents_str']}"
          for _, row in top20_rules.iterrows()]
labels = [l[:72] + '…' if len(l) > 72 else l for l in labels]
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('Lift', fontsize=11)
ax.set_title('Top 20 Luật Kết Hợp Mạnh Nhất (theo Lift)', fontsize=13, fontweight='bold', pad=12)
for bar, row in zip(bars, top20_rules.itertuples()):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f'Lift={row.lift:.2f}  Conf={row.confidence:.2f}',
            va='center', fontsize=7.5, color='#333')
ax.set_xlim(0, top20_rules['lift'].max() * 1.22)
savefig('V4_top20_rules_lift.png')

# ─────────────────────────────────────────────────────────────────────
# [V5] Heatmap Confidence: Top antecedents × Top consequents
# ─────────────────────────────────────────────────────────────────────
top_ant = rules['antecedents_str'].value_counts().head(12).index.tolist()
top_con = rules['consequents_str'].value_counts().head(12).index.tolist()
heat_df = rules[
    rules['antecedents_str'].isin(top_ant) & rules['consequents_str'].isin(top_con)
].pivot_table(index='antecedents_str', columns='consequents_str',
              values='confidence', aggfunc='max').fillna(0)

fig, ax = plt.subplots(figsize=(13, 7))
sns.heatmap(heat_df, cmap='Blues', annot=True, fmt='.2f', linewidths=0.4,
            linecolor='#ddd', ax=ax, annot_kws={'size': 8},
            cbar_kws={'label': 'Confidence'})
ax.set_title('Heatmap Confidence — Top Antecedents × Consequents',
             fontsize=13, fontweight='bold', pad=14)
ax.set_xlabel('Consequents (hàng kết quả)', fontsize=10)
ax.set_ylabel('Antecedents (điều kiện)', fontsize=10)
ax.tick_params(axis='x', rotation=40, labelsize=8)
ax.tick_params(axis='y', rotation=0, labelsize=8)
savefig('V5_heatmap_confidence.png')

# ─────────────────────────────────────────────────────────────────────
# [V6] Network Graph — Top 40 luật
# ─────────────────────────────────────────────────────────────────────
top_net = rules.head(40)
G = nx.DiGraph()
edge_weights, edge_colors = [], []

for _, row in top_net.iterrows():
    ant = row['antecedents_str']
    con = row['consequents_str']
    G.add_edge(ant, con, weight=row['lift'], confidence=row['confidence'])
    edge_weights.append(row['lift'])
    edge_colors.append(row['confidence'])

node_freq = {}
for node in G.nodes():
    mask = (rules['antecedents_str'] == node) | (rules['consequents_str'] == node)
    node_freq[node] = mask.sum()

node_sizes  = [200 + node_freq.get(n, 1) * 40 for n in G.nodes()]
node_colors = [node_freq.get(n, 1) for n in G.nodes()]

fig, ax = plt.subplots(figsize=(16, 11))
pos = nx.spring_layout(G, k=2.2, seed=42, iterations=80)

nx.draw_networkx_nodes(G, pos, node_size=node_sizes,
                       node_color=node_colors, cmap='Blues',
                       alpha=0.85, ax=ax)
nx.draw_networkx_edges(G, pos,
                       width=[1 + w * 0.4 for w in edge_weights],
                       edge_color=edge_colors, edge_cmap=plt.cm.YlOrRd,
                       alpha=0.7, arrows=True,
                       arrowstyle='->', arrowsize=12, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=7, font_color='#1a1a2e', ax=ax)

sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd,
     norm=plt.Normalize(min(edge_colors), max(edge_colors)))
sm.set_array([])
plt.colorbar(sm, ax=ax, label='Confidence', shrink=0.6, pad=0.01)
ax.set_title('Network Graph — Luật Kết Hợp (Top 40, độ dày cạnh = Lift)',
             fontsize=13, fontweight='bold', pad=14)
ax.axis('off')
savefig('V6_network_graph.png')

# ─────────────────────────────────────────────────────────────────────
# [V7] So sánh hiệu năng Apriori vs FP-Growth
# ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
x_labels  = [f'{s:.3f}' for s in df_perf['support']]
x          = np.arange(len(x_labels))
w          = 0.35

# Thời gian
axes[0].bar(x - w/2, df_perf['time_ap'], w, label='Apriori',  color='#e74c3c', alpha=0.85)
axes[0].bar(x + w/2, df_perf['time_fp'], w, label='FP-Growth', color='#2980b9', alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(x_labels, rotation=35, fontsize=8)
axes[0].set_ylabel('Thời gian (giây)', fontsize=10)
axes[0].set_title('Thời Gian Thực Thi', fontsize=11, fontweight='bold')
axes[0].legend(fontsize=9)

# Bộ nhớ
axes[1].bar(x - w/2, df_perf['mem_ap'], w, label='Apriori',  color='#e74c3c', alpha=0.85)
axes[1].bar(x + w/2, df_perf['mem_fp'], w, label='FP-Growth', color='#2980b9', alpha=0.85)
axes[1].set_xticks(x); axes[1].set_xticklabels(x_labels, rotation=35, fontsize=8)
axes[1].set_ylabel('Bộ nhớ peak (MB)', fontsize=10)
axes[1].set_title('Bộ Nhớ Sử Dụng', fontsize=11, fontweight='bold')
axes[1].legend(fontsize=9)

# Speedup
axes[2].plot(df_perf['support'], df_perf['speedup'],
             color='#27ae60', marker='o', lw=2.5, ms=8, label='FP-Growth speedup')
axes[2].axhline(1.0, color='gray', ls='--', lw=1, alpha=0.6)
axes[2].fill_between(df_perf['support'], 1, df_perf['speedup'],
                      alpha=0.15, color='#27ae60')
axes[2].set_xlabel('min_support', fontsize=10)
axes[2].set_ylabel('Speedup (Apriori / FP-Growth)', fontsize=10)
axes[2].set_title('FP-Growth Nhanh Hơn Apriori Bao Nhiêu Lần?',
                  fontsize=11, fontweight='bold')
axes[2].invert_xaxis()

for ax_ in axes:
    ax_.set_xlabel('min_support', fontsize=9)

plt.suptitle('So Sánh Hiệu Năng: Apriori vs FP-Growth', fontsize=13,
             fontweight='bold', y=1.02)
savefig('V7_performance_comparison.png')

# ─────────────────────────────────────────────────────────────────────
# [V8] Phân tích theo mùa / tháng
# ─────────────────────────────────────────────────────────────────────
df['Month'] = pd.to_datetime(df['Date']).dt.month
df['Season'] = df['Month'].map({
    12:'Đông', 1:'Đông', 2:'Đông',
    3:'Xuân', 4:'Xuân', 5:'Xuân',
    6:'Hè',  7:'Hè',  8:'Hè',
    9:'Thu', 10:'Thu', 11:'Thu',
})
season_top = df.groupby('Season')['itemDescription'] \
               .value_counts().groupby(level=0) \
               .head(5).reset_index(name='count')
season_top.columns = ['Season', 'item', 'count']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
season_order = ['Xuân', 'Hè', 'Thu', 'Đông']
colors_s = {'Xuân': '#27ae60', 'Hè': '#e74c3c', 'Thu': '#f39c12', 'Đông': '#2980b9'}
for ax_, season in zip(axes.flat, season_order):
    data = season_top[season_top['Season'] == season].sort_values('count')
    ax_.barh(data['item'], data['count'], color=colors_s[season], alpha=0.85)
    ax_.set_title(f'Mùa {season}', fontsize=12, fontweight='bold',
                  color=colors_s[season])
    ax_.set_xlabel('Số lần xuất hiện', fontsize=9)
    ax_.tick_params(axis='y', labelsize=8)
plt.suptitle('Top 5 Sản Phẩm Phổ Biến Theo Mùa', fontsize=14, fontweight='bold')
savefig('V8_seasonal_top_items.png')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 7: XUẤT KẾT QUẢ
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 7 — XUẤT KẾT QUẢ')

# CSV đầy đủ
out_rules = rules[['antecedents_str', 'consequents_str', 'support',
                    'confidence', 'lift', 'leverage', 'conviction',
                    'strength', 'rule_str']].copy()
out_rules.columns = ['Antecedents', 'Consequents', 'Support', 'Confidence',
                     'Lift', 'Leverage', 'Conviction', 'Strength', 'Rule']
out_rules.to_csv(os.path.join(OUT_DIR, 'association_rules_all.csv'),
                 index=False, encoding='utf-8-sig')
print(f'  ✓ association_rules_all.csv   ({len(out_rules):,} luật)')

# Top 50 luật mạnh nhất
out_rules.head(50).to_csv(os.path.join(OUT_DIR, 'top50_rules.csv'),
                           index=False, encoding='utf-8-sig')
print(f'  ✓ top50_rules.csv             (50 luật mạnh nhất)')

# Frequent itemsets
freq_out = freq_items.copy()
freq_out['itemsets'] = freq_out['itemsets'].apply(lambda x: ', '.join(sorted(x)))
freq_out.to_csv(os.path.join(OUT_DIR, 'frequent_itemsets.csv'),
                index=False, encoding='utf-8-sig')
print(f'  ✓ frequent_itemsets.csv       ({len(freq_out):,} itemsets)')

# Performance
df_perf.to_csv(os.path.join(OUT_DIR, 'performance_comparison.csv'),
               index=False, encoding='utf-8-sig')
print(f'  ✓ performance_comparison.csv')


# ══════════════════════════════════════════════════════════════════════
# TỔNG KẾT
# ══════════════════════════════════════════════════════════════════════
section('TỔNG KẾT')

print(f'''
  ┌─────────────────────────────────────────────────────────────┐
  │  THAM SỐ SỬ DỤNG                                           │
  │    min_support    = {MIN_SUPPORT}                                 │
  │    min_confidence = {MIN_CONFIDENCE}                                  │
  │    min_lift       = {MIN_LIFT}                                    │
  ├─────────────────────────────────────────────────────────────┤
  │  KẾT QUẢ KHAI THÁC                                         │
  │    Giao dịch      : {df["transaction_id"].nunique():>10,}                         │
  │    Sản phẩm       : {df["itemDescription"].nunique():>10,}                         │
  │    Frequent sets  : {len(freq_items):>10,}                         │
  │    Luật kết hợp   : {len(rules):>10,}                         │
  │      - Rất mạnh   : {strength_counts.get("Rất mạnh", 0):>10,}                         │
  │      - Mạnh       : {strength_counts.get("Mạnh", 0):>10,}                         │
  │      - Trung bình : {strength_counts.get("Trung bình", 0):>10,}                         │
  ├─────────────────────────────────────────────────────────────┤
  │  HIỆU NĂNG (trung bình)                                     │
  │    FP-Growth nhanh hơn Apriori  : {avg_speedup:.2f}×                    │
  ├─────────────────────────────────────────────────────────────┤
  │  FILE XUẤT (thư mục: output_rules/)                         │
  │    association_rules_all.csv  │  top50_rules.csv           │
  │    frequent_itemsets.csv      │  performance_comparison.csv│
  │    V1–V8 *.png (8 biểu đồ)                                 │
  └─────────────────────────────────────────────────────────────┘
''')
