"""
╔══════════════════════════════════════════════════════════════════════╗
║         LUẬT KẾT HỢP — THUẬT TOÁN APRIORI                          ║
║         Groceries Vietnam Extended                                  ║
║         Output : output_apriori/  (CSV + PNG)                      ║
╚══════════════════════════════════════════════════════════════════════╝

HƯỚNG DẪN CHỈNH THAM SỐ:
  Tất cả tham số có thể thay đổi được đánh dấu bằng  # ★ PARAM
  Tìm nhanh: Ctrl+F → "★ PARAM"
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
import time, tracemalloc, os, warnings, sys, io, json

warnings.filterwarnings('ignore')
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# ─── Font tiếng Việt ─────────────────────────────────────────────────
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

# --- Đường dẫn dữ liệu ---
INPUT_FILE = 'Preprocessing_data.csv'          # ★ PARAM — file đầu vào
OUT_DIR    = 'output_apriori'                      # ★ PARAM — thư mục kết quả

# --- Ngưỡng khai thác chính ---
MIN_SUPPORT    = 0.01   # ★ PARAM — [0.005 ~ 0.10]  Càng nhỏ → càng nhiều itemsets, càng chậm
MIN_CONFIDENCE = 0.20   # ★ PARAM — [0.10  ~ 0.80]  Ngưỡng độ tin cậy tối thiểu
MIN_LIFT       = 1.0    # ★ PARAM — [1.0   ~ 3.0]   Lift >= 1 mới là luật có ích

# --- Ngưỡng độ dài itemset ---
MAX_LEN        = 4      # ★ PARAM — [2 ~ 5]  Độ dài tập phổ biến tối đa (None = không giới hạn)

# --- Phân loại độ mạnh luật (có thể tùy chỉnh ngưỡng) ---
STRENGTH_VERY_STRONG_LIFT  = 3.0   # ★ PARAM — Lift >= X và Conf >= Y → "Rất mạnh"
STRENGTH_VERY_STRONG_CONF  = 0.5   # ★ PARAM
STRENGTH_STRONG_LIFT       = 2.0   # ★ PARAM — Lift >= X → "Mạnh"
STRENGTH_MEDIUM_LIFT       = 1.5   # ★ PARAM — Lift >= X → "Trung bình"

# --- Visualize ---
TOP_N_RULES_BAR     = 20    # ★ PARAM — Top N luật trong bar chart
TOP_N_RULES_NETWORK = 40    # ★ PARAM — Top N luật trong network graph
TOP_N_HEATMAP       = 12    # ★ PARAM — Top N antecedents/consequents trong heatmap
TOP_N_ITEMS         = 20    # ★ PARAM — Top N sản phẩm phổ biến trong bar chart

# --- Xuất file ---
EXPORT_TOP_N        = 50    # ★ PARAM — Số luật mạnh nhất xuất sang CSV riêng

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
# BƯỚC 1: ĐỌC & CHUẨN BỊ DỮ LIỆU
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 1 — ĐỌC & CHUẨN BỊ DỮ LIỆU')

df = pd.read_csv(INPUT_FILE, dtype={'Member_number': int})
print(f'  Dòng đọc vào  : {len(df):,}')
print(f'  Giao dịch     : {df["transaction_id"].nunique():,}')
print(f'  Sản phẩm      : {df["itemDescription"].nunique():,}')

baskets = df.groupby('transaction_id')['itemDescription'] \
            .apply(list).reset_index(name='items')
transactions = baskets['items'].tolist()

te = TransactionEncoder()
te_array = te.fit_transform(transactions)
df_encoded = pd.DataFrame(te_array, columns=te.columns_)

print(f'  Ma trận one-hot: {df_encoded.shape[0]:,} × {df_encoded.shape[1]}')
print(f'  Mật độ (density): {df_encoded.values.mean():.4f}')

item_support = df_encoded.mean().sort_values(ascending=False)


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 2: KHAI THÁC FREQUENT ITEMSETS — APRIORI
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 2 — KHAI THÁC FREQUENT ITEMSETS (APRIORI)')

print(f'\n  Tham số đang dùng:')
print(f'  ├── min_support    = {MIN_SUPPORT}')
print(f'  ├── min_confidence = {MIN_CONFIDENCE}')
print(f'  ├── min_lift       = {MIN_LIFT}')
print(f'  └── max_len        = {MAX_LEN}')

tracemalloc.start()
t_start = time.perf_counter()

freq_items = apriori(
    df_encoded,
    min_support=MIN_SUPPORT,
    use_colnames=True,
    max_len=MAX_LEN        # ★ PARAM được truyền vào đây
)

t_elapsed = time.perf_counter() - t_start
mem_peak   = tracemalloc.get_traced_memory()[1] / 1024**2
tracemalloc.stop()

freq_items['length'] = freq_items['itemsets'].apply(len)
freq_items = freq_items.sort_values('support', ascending=False).reset_index(drop=True)

print(f'\n  Kết quả:')
print(f'  ├── Tổng frequent itemsets : {len(freq_items):,}')
print(f'  ├── Thời gian thực thi     : {t_elapsed:.4f} giây')
print(f'  └── Bộ nhớ peak            : {mem_peak:.2f} MB')

print(f'\n  Phân bổ theo độ dài itemset:')
length_counts = freq_items['length'].value_counts().sort_index()
max_cnt = length_counts.max()
for l, cnt in length_counts.items():
    bar = '█' * min(int(cnt / max_cnt * 28), 28)
    print(f'  {l}-itemset  {bar:<28} {cnt:,}')

print(f'\n  Top 20 Frequent Itemsets:')
print(f'  {"#":<4} {"Itemset":<50} {"Support":>8}')
print(f'  {sep2_line}')
for i, row in freq_items.head(20).iterrows():
    items_str = ', '.join(sorted(row['itemsets']))
    if len(items_str) > 48:
        items_str = items_str[:45] + '...'
    print(f'  {i+1:<4} {items_str:<50} {row["support"]:>8.4f}')

# Ghi metadata để comparison script đọc lại
_meta = {
    'algorithm'     : 'apriori',
    'min_support'   : MIN_SUPPORT,
    'min_confidence': MIN_CONFIDENCE,
    'min_lift'      : MIN_LIFT,
    'max_len'       : MAX_LEN,
    'time_sec'      : round(t_elapsed, 6),
    'mem_mb'        : round(mem_peak, 4),
    'n_freq_items'  : int(len(freq_items)),
}


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 2.5: TẬP PHỔ BIẾN TỐI ĐẠI (MAXIMAL FREQUENT ITEMSETS)
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 2.5 — TẬP PHỔ BIẾN TỐI ĐẠI (MAXIMAL FREQUENT ITEMSETS)')

# Tập tối đại: itemset phổ biến mà KHÔNG có superset nào còn phổ biến
# Thuật toán: với mỗi itemset, kiểm tra xem có itemset nào khác chứa nó không
all_itemsets = list(freq_items['itemsets'])

def is_maximal(itemset, all_itemsets_set_list):
    """Trả về True nếu itemset không có superset phổ biến nào."""
    for other in all_itemsets_set_list:
        if itemset < other:   # itemset là tập con thực sự của other
            return False
    return True

print('  Đang tính tập tối đại...')
t_max_start = time.perf_counter()

all_frozen = [set(s) for s in all_itemsets]
maximal_mask = []
for fs in all_frozen:
    maximal_mask.append(is_maximal(fs, all_frozen))

maximal_items = freq_items[maximal_mask].copy().reset_index(drop=True)
t_max_elapsed = time.perf_counter() - t_max_start

print(f'  ├── Tổng frequent itemsets   : {len(freq_items):,}')
print(f'  ├── Tập tối đại tìm được     : {len(maximal_items):,}')
print(f'  ├── Tỷ lệ nén                : {len(maximal_items)/len(freq_items)*100:.1f}% (so với tổng)')
print(f'  └── Thời gian tính           : {t_max_elapsed:.4f} giây')

print(f'\n  Phân bổ tập tối đại theo độ dài:')
max_length_counts = maximal_items['length'].value_counts().sort_index()
max_cnt_m = max_length_counts.max()
for l, cnt in max_length_counts.items():
    bar = '█' * min(int(cnt / max_cnt_m * 28), 28)
    print(f'  {l}-itemset  {bar:<28} {cnt:,}')

print(f'\n  Top 20 Tập Tối Đại (sắp xếp theo Support):')
print(f'  {"#":<4} {"Itemset":<50} {"Support":>8}  {"Độ dài":>7}')
print(f'  {sep2_line}')
for i, row in maximal_items.head(20).iterrows():
    items_str = ', '.join(sorted(row['itemsets']))
    if len(items_str) > 48:
        items_str = items_str[:45] + '...'
    print(f'  {i+1:<4} {items_str:<50} {row["support"]:>8.4f}  {row["length"]:>7}')

# Xuất file CSV tập tối đại
maximal_out = maximal_items.copy()
maximal_out['itemsets'] = maximal_out['itemsets'].apply(lambda x: ', '.join(sorted(x)))
maximal_out.to_csv(os.path.join(OUT_DIR, 'apriori_maximal_itemsets.csv'),
                   index=False, encoding='utf-8-sig')
print(f'\n  ✓ apriori_maximal_itemsets.csv  ({len(maximal_items):,} tập tối đại)')

# Cập nhật metadata
_meta['n_maximal_items'] = int(len(maximal_items))


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 3: KHAI THÁC LUẬT KẾT HỢP
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 3 — KHAI THÁC LUẬT KẾT HỢP')

rules = association_rules(
    freq_items,
    metric='confidence',
    min_threshold=MIN_CONFIDENCE,
    num_itemsets=len(freq_items)
)
rules = rules[rules['lift'] >= MIN_LIFT].copy()
rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)

rules['antecedents_str'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
rules['consequents_str'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))
rules['rule_str']        = rules['antecedents_str'] + '  →  ' + rules['consequents_str']
rules['leverage']        = rules['leverage'].round(6)
rules['conviction']      = rules['conviction'].round(4)

def classify_rule(row):
    if row['lift'] >= STRENGTH_VERY_STRONG_LIFT and row['confidence'] >= STRENGTH_VERY_STRONG_CONF:
        return 'Rất mạnh'
    elif row['lift'] >= STRENGTH_STRONG_LIFT:
        return 'Mạnh'
    elif row['lift'] >= STRENGTH_MEDIUM_LIFT:
        return 'Trung bình'
    else:
        return 'Yếu'

rules['strength'] = rules.apply(classify_rule, axis=1)
strength_counts   = rules['strength'].value_counts()

_meta['n_rules'] = int(len(rules))

print(f'  Tổng luật tìm được: {len(rules):,}')
print(f'\n  Thống kê chỉ số luật:')
print(f'  {"Chỉ số":<16} {"Min":>8}  {"Mean":>8}  {"Median":>8}  {"Max":>8}')
print(f'  {sep2_line}')
for col in ['support', 'confidence', 'lift', 'leverage', 'conviction']:
    s = rules[col].replace([np.inf, -np.inf], np.nan).dropna()
    print(f'  {col:<16} {s.min():>8.4f}  {s.mean():>8.4f}  {s.median():>8.4f}  {s.max():>8.4f}')

print(f'\n  Phân loại độ mạnh luật:')
for s, cnt in strength_counts.items():
    pct = cnt / len(rules) * 100
    bar = '█' * min(int(pct / 2), 30)
    print(f'  {s:<14} {bar:<30} {cnt:>5,} ({pct:.1f}%)')

print(f'\n  Top 20 Luật (sắp xếp theo Lift):')
print(f'  {"#":<4} {"Luật":<52} {"Sup":>6}  {"Conf":>6}  {"Lift":>6}')
print(f'  {sep2_line}')
for i, row in rules.head(20).iterrows():
    rule = row['rule_str']
    if len(rule) > 50:
        rule = rule[:47] + '...'
    print(f'  {i+1:<4} {rule:<52} {row["support"]:>6.3f}  {row["confidence"]:>6.3f}  {row["lift"]:>6.2f}')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 4: VISUALIZE — APRIORI SPECIFIC
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 4 — VISUALIZE')

CMAP_MAIN = LinearSegmentedColormap.from_list('ap', ['#ffeaa7', '#d63031'])

# ─── [A1] Top N sản phẩm phổ biến ────────────────────────────────────
top_items = item_support.head(TOP_N_ITEMS)
fig, ax = plt.subplots(figsize=(11, 6))
colors = plt.cm.Reds(np.linspace(0.35, 0.85, len(top_items)))[::-1]
bars = ax.barh(range(len(top_items)), top_items.values, color=colors, height=0.7)
ax.set_yticks(range(len(top_items)))
ax.set_yticklabels(top_items.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel('Support', fontsize=10)
ax.set_title(f'Top {TOP_N_ITEMS} San Pham Pho Bien Nhat — Apriori', fontsize=13, fontweight='bold', pad=12)
for bar, val in zip(bars, top_items.values):
    ax.text(val + 0.0003, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=8, color='#333')
ax.set_xlim(0, top_items.values[0] * 1.15)
savefig('A1_top_frequent_items.png')

# ─── [A2] Phân bổ itemset theo độ dài ────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
length_dist = freq_items['length'].value_counts().sort_index()
axes[0].bar(length_dist.index, length_dist.values,
            color=plt.cm.Reds(np.linspace(0.4, 0.8, len(length_dist))), edgecolor='white')
axes[0].set_xlabel('Do dai itemset', fontsize=10)
axes[0].set_ylabel('So luong', fontsize=10)
axes[0].set_title('Phan Bo Frequent Itemsets (Apriori)', fontsize=11, fontweight='bold')
for i, (l, cnt) in enumerate(length_dist.items()):
    axes[0].text(l, cnt + 0.5, str(cnt), ha='center', fontsize=9, fontweight='bold')

support_by_len = freq_items.groupby('length')['support']
bp_data = [support_by_len.get_group(l).values for l in sorted(support_by_len.groups)]
bp = axes[1].boxplot(bp_data, labels=sorted(support_by_len.groups), patch_artist=True)
colors_bp = plt.cm.Reds(np.linspace(0.3, 0.8, len(bp_data)))
for patch, c in zip(bp['boxes'], colors_bp):
    patch.set_facecolor(c)
axes[1].set_xlabel('Do dai itemset', fontsize=10)
axes[1].set_ylabel('Support', fontsize=10)
axes[1].set_title('Phan Phoi Support Theo Do Dai (Apriori)', fontsize=11, fontweight='bold')
plt.suptitle('Phan Tich Frequent Itemsets — Apriori', fontsize=13, fontweight='bold', y=1.01)
savefig('A2_itemset_distribution.png')

# ─── [A3] Scatter Support vs Confidence vs Lift ───────────────────────
rules_plot = rules[rules['conviction'] < 10].copy()
fig, ax = plt.subplots(figsize=(10, 7))
sc = ax.scatter(
    rules_plot['support'], rules_plot['confidence'],
    c=rules_plot['lift'].clip(upper=5),
    cmap='YlOrRd', alpha=0.65, s=40, edgecolors='none'
)
cb = plt.colorbar(sc, ax=ax)
cb.set_label('Lift', fontsize=10)
ax.set_xlabel('Support', fontsize=11)
ax.set_ylabel('Confidence', fontsize=11)
ax.axhline(MIN_CONFIDENCE, color='#e17055', lw=1.2, ls='--', alpha=0.7,
           label=f'min_confidence={MIN_CONFIDENCE}')
ax.axhline(0.5, color='gray', lw=0.8, ls=':', alpha=0.5)
ax.legend(fontsize=9)
ax.set_title('Phan Bo Luat Ket Hop — Apriori\n(mau = Lift)', fontsize=12, fontweight='bold')
savefig('A3_scatter_sup_conf_lift.png')

# ─── [A4] Top N rules theo Lift ──────────────────────────────────────
top_rules = rules.head(TOP_N_RULES_BAR).copy()
fig, ax = plt.subplots(figsize=(13, 8))
y_pos = range(len(top_rules))
colors_r = plt.cm.YlOrRd(top_rules['lift'].values / top_rules['lift'].max())
bars2 = ax.barh(y_pos, top_rules['lift'].values, color=colors_r, height=0.65)
labels = [f"{row['antecedents_str']}  →  {row['consequents_str']}"
          for _, row in top_rules.iterrows()]
labels = [l[:72] + '…' if len(l) > 72 else l for l in labels]
ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel('Lift', fontsize=11)
ax.set_title(f'Top {TOP_N_RULES_BAR} Luat Ket Hop Manh Nhat — Apriori', fontsize=13, fontweight='bold', pad=12)
for bar, row in zip(bars2, top_rules.itertuples()):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f'Lift={row.lift:.2f}  Conf={row.confidence:.2f}',
            va='center', fontsize=7.5, color='#333')
ax.set_xlim(0, top_rules['lift'].max() * 1.22)
savefig('A4_top_rules_lift.png')

# ─── [A5] Heatmap Confidence ─────────────────────────────────────────
top_ant = rules['antecedents_str'].value_counts().head(TOP_N_HEATMAP).index.tolist()
top_con = rules['consequents_str'].value_counts().head(TOP_N_HEATMAP).index.tolist()
heat_df = rules[
    rules['antecedents_str'].isin(top_ant) & rules['consequents_str'].isin(top_con)
].pivot_table(index='antecedents_str', columns='consequents_str',
              values='confidence', aggfunc='max').fillna(0)

if not heat_df.empty:
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(heat_df, cmap='Reds', annot=True, fmt='.2f', linewidths=0.4,
                linecolor='#ddd', ax=ax, annot_kws={'size': 8},
                cbar_kws={'label': 'Confidence'})
    ax.set_title('Heatmap Confidence — Apriori', fontsize=13, fontweight='bold', pad=14)
    ax.set_xlabel('Consequents', fontsize=10)
    ax.set_ylabel('Antecedents', fontsize=10)
    ax.tick_params(axis='x', rotation=40, labelsize=8)
    savefig('A5_heatmap_confidence.png')

# ─── [A6] Network Graph ──────────────────────────────────────────────
top_net = rules.head(TOP_N_RULES_NETWORK)
G = nx.DiGraph()
edge_weights, edge_colors = [], []
for _, row in top_net.iterrows():
    G.add_edge(row['antecedents_str'], row['consequents_str'],
               weight=row['lift'], confidence=row['confidence'])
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
                       node_color=node_colors, cmap='Reds',
                       alpha=0.85, ax=ax)
nx.draw_networkx_edges(G, pos,
                       width=[1 + w * 0.4 for w in edge_weights],
                       edge_color=edge_colors, edge_cmap=plt.cm.YlOrRd,
                       alpha=0.7, arrows=True,
                       arrowstyle='->', arrowsize=12, ax=ax)
nx.draw_networkx_labels(G, pos, font_size=7, font_color='#1a1a2e', ax=ax)
if edge_colors:
    sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd,
         norm=plt.Normalize(min(edge_colors), max(edge_colors)))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Confidence', shrink=0.6, pad=0.01)
ax.set_title(f'Network Graph — Apriori (Top {TOP_N_RULES_NETWORK} luat, do day = Lift)',
             fontsize=13, fontweight='bold', pad=14)
ax.axis('off')
savefig('A6_network_graph.png')


# ══════════════════════════════════════════════════════════════════════
# BƯỚC 5: XUẤT KẾT QUẢ
# ══════════════════════════════════════════════════════════════════════
section('BƯỚC 5 — XUẤT KẾT QUẢ')

out_rules = rules[['antecedents_str', 'consequents_str', 'support',
                    'confidence', 'lift', 'leverage', 'conviction',
                    'strength', 'rule_str']].copy()
out_rules.columns = ['Antecedents', 'Consequents', 'Support', 'Confidence',
                     'Lift', 'Leverage', 'Conviction', 'Strength', 'Rule']
out_rules.to_csv(os.path.join(OUT_DIR, 'apriori_rules_all.csv'),
                 index=False, encoding='utf-8-sig')
print(f'  ✓ apriori_rules_all.csv        ({len(out_rules):,} luat)')

out_rules.head(EXPORT_TOP_N).to_csv(
    os.path.join(OUT_DIR, f'apriori_top{EXPORT_TOP_N}_rules.csv'),
    index=False, encoding='utf-8-sig')
print(f'  ✓ apriori_top{EXPORT_TOP_N}_rules.csv')

freq_out = freq_items.copy()
freq_out['itemsets'] = freq_out['itemsets'].apply(lambda x: ', '.join(sorted(x)))
freq_out.to_csv(os.path.join(OUT_DIR, 'apriori_frequent_itemsets.csv'),
                index=False, encoding='utf-8-sig')
print(f'  ✓ apriori_frequent_itemsets.csv ({len(freq_out):,} itemsets)')

# (đã xuất trong Bước 2.5)
print(f'  ✓ apriori_maximal_itemsets.csv  ({len(maximal_items):,} tập tối đại)')

# Ghi metadata JSON để comparison script đọc
with open(os.path.join(OUT_DIR, 'apriori_meta.json'), 'w', encoding='utf-8') as f:
    json.dump(_meta, f, ensure_ascii=False, indent=2)
print(f'  ✓ apriori_meta.json')


# ══════════════════════════════════════════════════════════════════════
# TỔNG KẾT
# ══════════════════════════════════════════════════════════════════════
section('TỔNG KẾT — APRIORI')
print(f'''
  ┌─────────────────────────────────────────────────────────────┐
  │  THAM SỐ ĐÃ DÙNG                                           │
  │    min_support    = {MIN_SUPPORT:<8}  (★ PARAM)                    │
  │    min_confidence = {MIN_CONFIDENCE:<8}  (★ PARAM)                    │
  │    min_lift       = {MIN_LIFT:<8}  (★ PARAM)                    │
  │    max_len        = {str(MAX_LEN):<8}  (★ PARAM)                    │
  ├─────────────────────────────────────────────────────────────┤
  │  KẾT QUẢ                                                    │
  │    Frequent itemsets : {len(freq_items):>10,}                         │
  │    Tập tối đại       : {len(maximal_items):>10,}                         │
  │    Luat ket hop      : {len(rules):>10,}                         │
  │      Rat manh        : {strength_counts.get("Rất mạnh", 0):>10,}                         │
  │      Manh            : {strength_counts.get("Mạnh", 0):>10,}                         │
  │      Trung binh      : {strength_counts.get("Trung bình", 0):>10,}                         │
  │      Yeu             : {strength_counts.get("Yếu", 0):>10,}                         │
  ├─────────────────────────────────────────────────────────────┤
  │  HIEU NANG                                                  │
  │    Thoi gian         : {t_elapsed:>10.4f} giay                   │
  │    Bo nho peak       : {mem_peak:>10.2f} MB                      │
  ├─────────────────────────────────────────────────────────────┤
  │  OUTPUT : {OUT_DIR}/                                    │
  │    apriori_rules_all.csv | apriori_top{EXPORT_TOP_N}_rules.csv  │
  │    apriori_frequent_itemsets.csv | apriori_meta.json       │
  │    apriori_maximal_itemsets.csv                            │
  │    A1–A6 *.png                                             │
  └─────────────────────────────────────────────────────────────┘
''')
