"""
╔══════════════════════════════════════════════════════════════════════╗
║   SMART BASKET v2 — Hệ Thống Gợi Ý Sản Phẩm Thông Minh            ║
║   ✓ SQLite DB (lịch sử, khách hàng, phiên mua)                     ║
║   ✓ Gợi ý cá nhân hóa theo lịch sử                                 ║
║   ✓ Upload data + tiền xử lý + chọn thuật toán                     ║
║   ✓ Sắp xếp gian hàng (Store Layout)                               ║
║   ✓ Analytics Dashboard                                             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os, json, pickle, warnings, uuid, io, re
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import sqlite3
from contextlib import contextmanager
from flask import Flask, request, jsonify, render_template_string, session
from mlxtend.frequent_patterns import fpgrowth, association_rules, apriori
from mlxtend.preprocessing import TransactionEncoder

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────────
# CẤU HÌNH
# ──────────────────────────────────────────────────────────────────────
DATA_FILE      = "Preprocessing_data.csv"
CACHE_FILE     = "rules_cache.pkl"
DB_FILE        = "smartbasket.db"
MIN_SUPPORT    = 0.005
MIN_CONFIDENCE = 0.05
MIN_LIFT       = 1.0
TOP_K          = 8
PORT           = 5000
SECRET_KEY     = "smartbasket_secret_2024"

app = Flask(__name__)
app.secret_key = SECRET_KEY

# ──────────────────────────────────────────────────────────────────────
# KHỞI TẠO DATABASE
# ──────────────────────────────────────────────────────────────────────
def init_db():
    with sqlite3.connect(DB_FILE) as con:
        cur = con.cursor()
        # Bảng khách hàng
        cur.execute("""
            CREATE TABLE IF NOT EXISTS customers (
                id TEXT PRIMARY KEY,
                name TEXT,
                created_at TEXT DEFAULT (datetime('now','localtime')),
                visit_count INTEGER DEFAULT 0
            )
        """)
        # Bảng phiên mua sắm
        cur.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                customer_id TEXT,
                started_at TEXT DEFAULT (datetime('now','localtime')),
                finished_at TEXT,
                total_items INTEGER DEFAULT 0,
                items_json TEXT
            )
        """)
        # Bảng lịch sử sản phẩm đã mua / đã lưu
        cur.execute("""
            CREATE TABLE IF NOT EXISTS purchase_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                session_id TEXT,
                item TEXT,
                added_at TEXT DEFAULT (datetime('now','localtime')),
                source TEXT DEFAULT 'manual'
            )
        """)
        # Bảng feedback: khách hàng có mua gợi ý không
        cur.execute("""
            CREATE TABLE IF NOT EXISTS recommendation_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                session_id TEXT,
                recommended_item TEXT,
                accepted INTEGER DEFAULT 0,
                created_at TEXT DEFAULT (datetime('now','localtime'))
            )
        """)
        # Bảng custom datasets được upload
        cur.execute("""
            CREATE TABLE IF NOT EXISTS custom_datasets (
                id TEXT PRIMARY KEY,
                name TEXT,
                uploaded_at TEXT DEFAULT (datetime('now','localtime')),
                n_transactions INTEGER,
                n_items INTEGER,
                algorithm TEXT,
                min_support REAL,
                min_confidence REAL,
                min_lift REAL,
                n_rules INTEGER,
                rules_json TEXT,
                items_freq_json TEXT
            )
        """)
        # Bảng store layout zones
        cur.execute("""
            CREATE TABLE IF NOT EXISTS store_zones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                zone_name TEXT UNIQUE,
                zone_color TEXT,
                position_x INTEGER,
                position_y INTEGER,
                width INTEGER DEFAULT 120,
                height INTEGER DEFAULT 80
            )
        """)
        # Bảng phân công sản phẩm vào zone
        cur.execute("""
            CREATE TABLE IF NOT EXISTS product_zones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item TEXT UNIQUE,
                zone_id INTEGER,
                FOREIGN KEY (zone_id) REFERENCES store_zones(id)
            )
        """)
        con.commit()

        # Seed default zones nếu chưa có
        cur.execute("SELECT COUNT(*) FROM store_zones")
        if cur.fetchone()[0] == 0:
            default_zones = [
                ("Rau & Củ quả",  "#22c55e", 50,  50),
                ("Thịt & Hải sản","#ef4444", 220, 50),
                ("Sữa & Trứng",   "#3b82f6", 390, 50),
                ("Bánh & Mứt",    "#f59e0b", 560, 50),
                ("Đồ uống",       "#8b5cf6", 50,  200),
                ("Gia vị & Dầu",  "#ec4899", 220, 200),
                ("Đồ khô & Ngũ cốc","#14b8a6", 390, 200),
                ("Đông lạnh",     "#6366f1", 560, 200),
            ]
            cur.executemany(
                "INSERT OR IGNORE INTO store_zones(zone_name,zone_color,position_x,position_y) VALUES (?,?,?,?)",
                default_zones
            )
            con.commit()

init_db()

@contextmanager
def get_db():
    con = sqlite3.connect(DB_FILE)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()

# ──────────────────────────────────────────────────────────────────────
# KHỞI TẠO MÔ HÌNH GỐC
# ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("  ĐANG KHỞI TẠO SMART BASKET v2 ...")
print("=" * 60)

df_raw = None
ALL_ITEMS = []
ITEM_FREQ = {}
TOTAL_TX  = 0
rules_df  = pd.DataFrame()
freq_items_global = pd.DataFrame()

def load_default_model():
    global df_raw, ALL_ITEMS, ITEM_FREQ, TOTAL_TX, rules_df, freq_items_global
    if not os.path.exists(DATA_FILE):
        print(f"  ⚠ Không tìm thấy {DATA_FILE}. Chạy preprocessing trước.")
        return

    df_raw   = pd.read_csv(DATA_FILE)
    ALL_ITEMS = sorted(df_raw["itemDescription"].dropna().unique().tolist())
    ITEM_FREQ = df_raw["itemDescription"].value_counts().to_dict()
    TOTAL_TX  = df_raw["transaction_id"].nunique()

    if os.path.exists(CACHE_FILE):
        print("  ✓ Load rules từ cache ...")
        with open(CACHE_FILE, "rb") as f:
            rules_df, freq_items_global = pickle.load(f)
    else:
        print("  ⏳ Đang tính FP-Growth ...")
        baskets = df_raw.groupby("transaction_id")["itemDescription"].apply(list).tolist()
        te = TransactionEncoder()
        te_arr = te.fit_transform(baskets)
        df_enc = pd.DataFrame(te_arr, columns=te.columns_)
        freq_items_global = fpgrowth(df_enc, min_support=MIN_SUPPORT, use_colnames=True)
        rules_df = association_rules(freq_items_global, metric="confidence",
                                     min_threshold=MIN_CONFIDENCE,
                                     num_itemsets=len(freq_items_global))
        rules_df = rules_df[rules_df["lift"] >= MIN_LIFT].copy()
        rules_df = rules_df.sort_values("lift", ascending=False).reset_index(drop=True)
        rules_df["ant_list"] = rules_df["antecedents"].apply(frozenset)
        rules_df["con_list"] = rules_df["consequents"].apply(frozenset)
        with open(CACHE_FILE, "wb") as f:
            pickle.dump((rules_df, freq_items_global), f)
        print(f"  ✓ Lưu cache ({len(rules_df)} luật)")

    print(f"  ✓ Sản phẩm   : {len(ALL_ITEMS)}")
    print(f"  ✓ Giao dịch  : {TOTAL_TX:,}")
    print(f"  ✓ Luật KH    : {len(rules_df)}")

load_default_model()

# ── Labeled dataset: item → category mapping ──────────────────────────
ITEM_CATEGORY_MAP = {}   # {item_lower → category_label}

CATEGORY_ZONE_MAP = {
    "rau củ quả"                  : "Rau & Củ quả",
    "trái cây"                    : "Rau & Củ quả",
    "thịt & hải sản"              : "Thịt & Hải sản",
    "sữa & đồ uống từ sữa"        : "Sữa & Trứng",
    "trứng & chế phẩm"            : "Sữa & Trứng",
    "bánh & đồ nướng"             : "Bánh & Mứt",
    "đồ ăn vặt & kẹo"             : "Bánh & Mứt",
    "bột & nguyên liệu làm bánh"  : "Bánh & Mứt",
    "đồ uống"                     : "Đồ uống",
    "cà phê & trà"                : "Đồ uống",
    "gia vị & dầu ăn"             : "Gia vị & Dầu",
    "mì, gạo & ngũ cốc"           : "Đồ khô & Ngũ cốc",
    "đồ hộp & chế biến sẵn"       : "Đồ khô & Ngũ cốc",
    "sản phẩm đông lạnh"          : "Đông lạnh",
}

def load_labeled_categories():
    global ITEM_CATEGORY_MAP
    labeled_file = "Labeled_Dataset.xlsx"
    if not os.path.exists(labeled_file):
        print("  ⚠ Không tìm thấy Labeled_Dataset.xlsx — bỏ qua dự đoán nhãn")
        return
    try:
        df_lb = pd.read_excel(labeled_file, header=1)
        if "itemDescription" in df_lb.columns and "category_label" in df_lb.columns:
            pairs = df_lb[["itemDescription", "category_label"]].dropna().drop_duplicates()
            ITEM_CATEGORY_MAP = {
                str(r["itemDescription"]).strip().lower(): str(r["category_label"]).strip()
                for _, r in pairs.iterrows()
            }
            print(f"  ✓ Labeled map : {len(ITEM_CATEGORY_MAP)} sản phẩm")
    except Exception as e:
        print(f"  ⚠ Lỗi load labeled data: {e}")

load_labeled_categories()
print("=" * 60)

# ── Active dataset state (reset khi khởi động lại server) ─────────────
_active_dataset_id     = None
_active_rules_override = None   # pd.DataFrame hoặc None → dùng rules_df mặc định
_active_item_freq      = None   # dict {item: count} hoặc None → dùng ITEM_FREQ mặc định
_active_total_tx       = None   # int hoặc None → dùng TOTAL_TX mặc định

# ──────────────────────────────────────────────────────────────────────
# HÀM GỢI Ý
# ──────────────────────────────────────────────────────────────────────
def get_recommendations(cart_items, top_k=TOP_K, customer_id=None, use_rules=None):
    """
    Gợi ý kết hợp:
      1. Luật kết hợp từ giỏ hàng hiện tại
      2. Cá nhân hóa theo lịch sử khách hàng
      3. Fallback phổ biến
    """
    _rules = use_rules if use_rules is not None else rules_df
    _freq  = _active_item_freq if _active_item_freq is not None else ITEM_FREQ
    _total = _active_total_tx  if _active_total_tx  is not None else TOTAL_TX

    if not cart_items:
        popular = sorted(_freq.items(), key=lambda x: -x[1])
        return [
            {"item": k, "score": round(v / max(_total, 1), 4),
             "type": "popular", "rule": "Sản phẩm bán chạy nhất"}
            for k, v in popular[:top_k]
        ]

    cart_set = frozenset(cart_items)
    results  = {}

    # Gợi ý từ luật
    if not _rules.empty:
        for _, row in _rules.iterrows():
            ant = row.get("ant_list", frozenset(row["antecedents"]))
            con = row.get("con_list", frozenset(row["consequents"]))
            if ant.issubset(cart_set):
                for item in con:
                    if item not in cart_set:
                        score = row["lift"] * row["confidence"] * (row["support"] ** 0.3)
                        if item not in results or results[item]["score"] < score:
                            results[item] = {
                                "item"   : item,
                                "score"  : round(score, 4),
                                "type"   : "rule",
                                "rule"   : f"{', '.join(sorted(ant))} → {item}",
                                "lift"   : round(row["lift"], 2),
                                "conf"   : round(row["confidence"], 4),
                                "support": round(row["support"], 4),
                            }

    # Boost cá nhân hóa
    if customer_id:
        history_items = get_customer_history_items(customer_id)
        for item, count in history_items.items():
            if item not in cart_set:
                boost = min(count * 0.3, 2.0)
                if item in results:
                    results[item]["score"] += boost
                    results[item]["type"] = "personalized"
                    results[item]["rule"] += f" (mua {count}x)"
                else:
                    results[item] = {
                        "item"   : item,
                        "score"  : round(boost, 4),
                        "type"   : "personalized",
                        "rule"   : f"Bạn hay mua ({count} lần)",
                        "lift"   : None, "conf": None, "support": None,
                    }

    recs = sorted(results.values(), key=lambda x: -x["score"])

    if len(recs) < top_k:
        existing = cart_set | {r["item"] for r in recs}
        popular  = sorted(_freq.items(), key=lambda x: -x[1])
        for k, v in popular:
            if k not in existing:
                recs.append({
                    "item"   : k,
                    "score"  : round(v / max(_total, 1), 4),
                    "type"   : "popular",
                    "rule"   : f"Sản phẩm phổ biến (mua {v:,} lần)",
                    "lift"   : None, "conf": None, "support": None,
                })
            if len(recs) >= top_k:
                break

    return recs[:top_k]


def get_customer_history_items(customer_id):
    """Trả về dict {item: count} từ lịch sử mua hàng."""
    with get_db() as con:
        rows = con.execute(
            "SELECT item, COUNT(*) as cnt FROM purchase_history WHERE customer_id=? GROUP BY item ORDER BY cnt DESC LIMIT 30",
            (customer_id,)
        ).fetchall()
    return {r["item"]: r["cnt"] for r in rows}


# ──────────────────────────────────────────────────────────────────────
# PREPROCESSING & MINING CHO CUSTOM DATA
# ──────────────────────────────────────────────────────────────────────
def preprocess_uploaded(df_input, options):
    """
    Tiền xử lý dữ liệu upload:
      options: dict { remove_duplicates, remove_nulls, normalize_case,
                      remove_numeric, remove_short, min_items_per_tx }
    Trả về (df_clean, report)
    """
    df = df_input.copy()
    report = []
    original = len(df)

    # Chuẩn hóa tên cột
    col_map = {}
    for c in df.columns:
        c_lower = c.lower().strip()
        if any(k in c_lower for k in ["item", "product", "sp", "hang", "sản phẩm"]):
            col_map[c] = "itemDescription"
        elif any(k in c_lower for k in ["member", "customer", "khach", "kh", "id"]):
            if "itemDescription" not in col_map.values():
                pass
            col_map[c] = col_map.get(c, "member_id")
        elif any(k in c_lower for k in ["date", "ngay", "time"]):
            col_map[c] = col_map.get(c, "date")
    df = df.rename(columns=col_map)

    if "itemDescription" not in df.columns:
        raise ValueError("Không tìm thấy cột sản phẩm (item/product/itemDescription).")

    if "member_id" not in df.columns:
        df["member_id"] = "tx_" + df.index.astype(str)
    if "date" not in df.columns:
        df["date"] = "2024-01-01"

    df["transaction_id"] = df["member_id"].astype(str) + "_" + df["date"].astype(str)

    # Xóa null
    if options.get("remove_nulls", True):
        before = len(df)
        df = df.dropna(subset=["itemDescription"])
        df = df[df["itemDescription"].astype(str).str.strip() != ""]
        removed = before - len(df)
        if removed: report.append(f"Xóa {removed:,} dòng null/rỗng")

    # Normalize case
    if options.get("normalize_case", True):
        df["itemDescription"] = df["itemDescription"].astype(str).str.strip().str.lower()
        report.append("Chuẩn hóa chữ thường")

    # Xóa trùng
    if options.get("remove_duplicates", True):
        before = len(df)
        df = df.drop_duplicates(subset=["transaction_id", "itemDescription"])
        removed = before - len(df)
        if removed: report.append(f"Xóa {removed:,} dòng trùng lặp")

    # Xóa item là số
    if options.get("remove_numeric", False):
        before = len(df)
        df = df[~df["itemDescription"].astype(str).str.match(r'^\d+$')]
        removed = before - len(df)
        if removed: report.append(f"Xóa {removed:,} item là số")

    # Xóa item quá ngắn
    min_len = int(options.get("min_item_len", 2))
    if min_len > 0:
        before = len(df)
        df = df[df["itemDescription"].astype(str).str.len() >= min_len]
        removed = before - len(df)
        if removed: report.append(f"Xóa {removed:,} item quá ngắn (<{min_len} ký tự)")

    # Lọc giao dịch có ít nhất N sản phẩm
    min_items = int(options.get("min_items_per_tx", 1))
    if min_items > 1:
        tx_counts = df.groupby("transaction_id")["itemDescription"].count()
        valid_tx  = tx_counts[tx_counts >= min_items].index
        before = len(df)
        df = df[df["transaction_id"].isin(valid_tx)]
        removed = before - len(df)
        if removed: report.append(f"Xóa {removed:,} dòng từ giao dịch < {min_items} sản phẩm")

    report.append(f"Còn lại: {len(df):,} dòng / {original:,} ban đầu ({100*len(df)/max(original,1):.1f}%)")
    return df, report


def mine_rules(df_clean, algorithm="fpgrowth", min_support=0.01,
               min_confidence=0.05, min_lift=1.0):
    """Khai thác luật kết hợp với Apriori hoặc FP-Growth."""
    baskets = df_clean.groupby("transaction_id")["itemDescription"].apply(list).tolist()
    te = TransactionEncoder()
    te_arr = te.fit_transform(baskets)
    df_enc = pd.DataFrame(te_arr, columns=te.columns_)

    if algorithm == "apriori":
        fi = apriori(df_enc, min_support=min_support, use_colnames=True)
    else:
        fi = fpgrowth(df_enc, min_support=min_support, use_colnames=True)

    if fi.empty:
        return pd.DataFrame(), fi

    rules = association_rules(fi, metric="confidence",
                              min_threshold=min_confidence,
                              num_itemsets=len(fi))
    rules = rules[rules["lift"] >= min_lift].copy()
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
    rules["ant_list"] = rules["antecedents"].apply(frozenset)
    rules["con_list"] = rules["consequents"].apply(frozenset)
    return rules, fi


# ──────────────────────────────────────────────────────────────────────
# STORE LAYOUT OPTIMIZER
# ──────────────────────────────────────────────────────────────────────
def get_layout_suggestions():
    """
    Gợi ý đặt sản phẩm gần nhau dựa trên luật kết hợp.
    Kèm thông tin zone hiện tại của từng sản phẩm.
    """
    _rules = _active_rules_override if _active_rules_override is not None else rules_df
    if _rules.empty:
        return []

    # Lấy zone assignment hiện tại
    with get_db() as con:
        pz_rows = con.execute("""
            SELECT pz.item, pz.zone_id, sz.zone_name
            FROM product_zones pz
            JOIN store_zones sz ON pz.zone_id = sz.id
        """).fetchall()
    item_zone = {r["item"]: {"zone_id": r["zone_id"], "zone_name": r["zone_name"]}
                 for r in pz_rows}

    seen = set()
    suggestions = []
    for _, row in _rules.head(80).iterrows():
        ants = sorted(row["ant_list"])
        cons = sorted(row["con_list"])
        for a in ants:
            for c in cons:
                key = tuple(sorted([a, c]))
                if key in seen:
                    continue
                seen.add(key)
                za = item_zone.get(a)
                zc = item_zone.get(c)
                same_zone = bool(za and zc and za["zone_id"] == zc["zone_id"])
                suggestions.append({
                    "item_a"   : a,
                    "item_b"   : c,
                    "lift"     : round(row["lift"], 2),
                    "conf"     : round(row["confidence"], 3),
                    "zone_a"   : za["zone_name"] if za else None,
                    "zone_b"   : zc["zone_name"] if zc else None,
                    "zone_a_id": za["zone_id"] if za else None,
                    "zone_b_id": zc["zone_id"] if zc else None,
                    "same_zone": same_zone,
                })

    # Ưu tiên: lift cao + chưa cùng zone
    suggestions.sort(key=lambda x: (-x["lift"], x["same_zone"]))
    return suggestions[:30]


# ──────────────────────────────────────────────────────────────────────
# API ROUTES
# ──────────────────────────────────────────────────────────────────────

# ── Gợi ý sản phẩm ───────────────────────────────────────────────────
@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    data = request.get_json(force=True)
    cart = data.get("cart", [])
    top_k = int(data.get("top_k", TOP_K))
    customer_id = data.get("customer_id") or session.get("customer_id")
    session_id  = data.get("session_id")

    use_rules = _active_rules_override  # None → dùng rules_df mặc định
    recs = get_recommendations(cart, top_k, customer_id, use_rules)

    if customer_id and session_id:
        with get_db() as con:
            for r in recs:
                con.execute(
                    "INSERT OR IGNORE INTO recommendation_feedback(customer_id,session_id,recommended_item) VALUES(?,?,?)",
                    (customer_id, session_id, r["item"])
                )
            con.commit()

    n_rules_active = len(use_rules) if use_rules is not None else len(rules_df)
    return jsonify({
        "cart"           : cart,
        "recommendations": recs,
        "total_items"    : len(ALL_ITEMS),
        "total_rules"    : n_rules_active,
        "active_dataset" : _active_dataset_id,
    })


# ── Lưu giỏ hàng / phiên mua ─────────────────────────────────────────
@app.route("/api/session/save", methods=["POST"])
def api_session_save():
    data = request.get_json(force=True)
    cart = data.get("cart", [])
    customer_id = data.get("customer_id", "guest_" + str(uuid.uuid4())[:8])
    session_id  = data.get("session_id")  or str(uuid.uuid4())
    source      = data.get("source", "manual")

    with get_db() as con:
        # Upsert customer
        con.execute("""
            INSERT INTO customers(id, name) VALUES(?,?)
            ON CONFLICT(id) DO UPDATE SET visit_count = visit_count + 1
        """, (customer_id, data.get("customer_name", customer_id)))

        # Lưu phiên
        con.execute("""
            INSERT OR REPLACE INTO sessions(id, customer_id, total_items, items_json)
            VALUES(?,?,?,?)
        """, (session_id, customer_id, len(cart), json.dumps(cart, ensure_ascii=False)))

        # Lưu từng sản phẩm vào lịch sử
        for item in cart:
            con.execute("""
                INSERT INTO purchase_history(customer_id, session_id, item, source)
                VALUES(?,?,?,?)
            """, (customer_id, session_id, item, source))

        con.commit()

    return jsonify({"ok": True, "session_id": session_id, "customer_id": customer_id})


# ── Lịch sử khách hàng ───────────────────────────────────────────────
@app.route("/api/customer/<customer_id>", methods=["GET"])
def api_customer(customer_id):
    with get_db() as con:
        cust = con.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
        sessions = con.execute(
            "SELECT * FROM sessions WHERE customer_id=? ORDER BY started_at DESC LIMIT 20",
            (customer_id,)
        ).fetchall()
        hist = con.execute(
            "SELECT item, COUNT(*) as cnt FROM purchase_history WHERE customer_id=? GROUP BY item ORDER BY cnt DESC LIMIT 15",
            (customer_id,)
        ).fetchall()
        feedback = con.execute(
            "SELECT recommended_item, SUM(accepted) as accepted, COUNT(*) as total FROM recommendation_feedback WHERE customer_id=? GROUP BY recommended_item",
            (customer_id,)
        ).fetchall()

    if not cust:
        return jsonify({"error": "Không tìm thấy khách hàng"}), 404

    return jsonify({
        "customer"       : dict(cust),
        "sessions"       : [dict(s) for s in sessions],
        "top_items"      : [dict(h) for h in hist],
        "feedback"       : [dict(f) for f in feedback],
    })


# ── Danh sách khách hàng ─────────────────────────────────────────────
@app.route("/api/customers", methods=["GET"])
def api_customers():
    with get_db() as con:
        rows = con.execute(
            "SELECT id, name, visit_count, created_at FROM customers ORDER BY visit_count DESC LIMIT 50"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


# ── Feedback: khách có mua gợi ý không ──────────────────────────────
@app.route("/api/feedback", methods=["POST"])
def api_feedback():
    data = request.get_json(force=True)
    with get_db() as con:
        con.execute("""
            UPDATE recommendation_feedback SET accepted=1
            WHERE customer_id=? AND session_id=? AND recommended_item=?
        """, (data["customer_id"], data["session_id"], data["item"]))
        con.commit()
    return jsonify({"ok": True})


# ── Danh sách sản phẩm ───────────────────────────────────────────────
@app.route("/api/items", methods=["GET"])
def api_items():
    q = request.args.get("q", "").lower()
    filtered = [i for i in ALL_ITEMS if q in i.lower()] if q else ALL_ITEMS
    return jsonify(filtered[:50])


# ── Overview / Stats ─────────────────────────────────────────────────
@app.route("/api/overview", methods=["GET"])
def api_overview():
    strength = []
    for _, row in rules_df.iterrows():
        if row["lift"] >= 3 and row["confidence"] >= 0.5:
            s = "Rất mạnh"
        elif row["lift"] >= 2:
            s = "Mạnh"
        elif row["lift"] >= 1.5:
            s = "Trung bình"
        else:
            s = "Yếu"
        strength.append(s)
    counts = pd.Series(strength).value_counts().to_dict() if strength else {}

    top_rules = []
    for _, row in rules_df.head(10).iterrows():
        top_rules.append({
            "ant"    : ", ".join(sorted(row["ant_list"])),
            "con"    : ", ".join(sorted(row["con_list"])),
            "lift"   : round(row["lift"], 2),
            "conf"   : round(row["confidence"], 4),
            "support": round(row["support"], 4),
        })

    popular = [
        {"item": k, "freq": v, "support": round(v / max(TOTAL_TX, 1), 4)}
        for k, v in sorted(ITEM_FREQ.items(), key=lambda x: -x[1])[:10]
    ]

    # DB stats
    with get_db() as con:
        n_customers = con.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        n_sessions  = con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        n_purchases = con.execute("SELECT COUNT(*) FROM purchase_history").fetchone()[0]
        rec_acc     = con.execute("SELECT AVG(accepted)*100 FROM recommendation_feedback WHERE accepted IS NOT NULL").fetchone()[0]

    return jsonify({
        "total_transactions"   : TOTAL_TX,
        "total_items"          : len(ALL_ITEMS),
        "total_rules"          : len(rules_df),
        "strength_distribution": counts,
        "top_rules"            : top_rules,
        "popular_items"        : popular,
        "params"               : {"min_support": MIN_SUPPORT, "min_confidence": MIN_CONFIDENCE, "min_lift": MIN_LIFT},
        "db_stats"             : {
            "customers": n_customers,
            "sessions" : n_sessions,
            "purchases": n_purchases,
            "rec_acceptance_rate": round(rec_acc or 0, 1),
        }
    })


# ── Upload & phân tích data ──────────────────────────────────────────
@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "Không có file được gửi"}), 400

    f = request.files["file"]
    algo      = request.form.get("algorithm", "fpgrowth")
    min_sup   = float(request.form.get("min_support", 0.01))
    min_conf  = float(request.form.get("min_confidence", 0.05))
    min_lift_ = float(request.form.get("min_lift", 1.0))

    prep_opts = {
        "remove_duplicates": request.form.get("remove_duplicates") == "true",
        "remove_nulls"     : request.form.get("remove_nulls", "true") == "true",
        "normalize_case"   : request.form.get("normalize_case", "true") == "true",
        "remove_numeric"   : request.form.get("remove_numeric") == "true",
        "min_item_len"     : int(request.form.get("min_item_len", 2)),
        "min_items_per_tx" : int(request.form.get("min_items_per_tx", 1)),
    }

    try:
        filename = f.filename.lower()
        if filename.endswith(".csv"):
            df_input = pd.read_csv(f, dtype=str)
        elif filename.endswith((".xlsx", ".xls")):
            df_input = pd.read_excel(f, dtype=str)
        else:
            return jsonify({"error": "Chỉ hỗ trợ CSV hoặc Excel (.xlsx/.xls)"}), 400

        df_clean, prep_report = preprocess_uploaded(df_input, prep_opts)
        rules, fi = mine_rules(df_clean, algo, min_sup, min_conf, min_lift_)

        n_tx    = df_clean["transaction_id"].nunique()
        n_items = df_clean["itemDescription"].nunique()
        n_rules = len(rules)

        # Serialize rules để lưu DB
        rules_out = []
        if not rules.empty:
            for _, row in rules.head(100).iterrows():
                rules_out.append({
                    "ant" : ", ".join(sorted(row["ant_list"])),
                    "con" : ", ".join(sorted(row["con_list"])),
                    "lift": round(row["lift"], 3),
                    "conf": round(row["confidence"], 4),
                    "sup" : round(row["support"], 4),
                })

        freq_dict = df_clean["itemDescription"].value_counts().head(50).to_dict()

        ds_id = str(uuid.uuid4())[:8]
        with get_db() as con:
            con.execute("""
                INSERT INTO custom_datasets(id,name,n_transactions,n_items,algorithm,
                    min_support,min_confidence,min_lift,n_rules,rules_json,items_freq_json)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """, (
                ds_id, f.filename, n_tx, n_items, algo,
                min_sup, min_conf, min_lift_, n_rules,
                json.dumps(rules_out, ensure_ascii=False),
                json.dumps({k: int(v) for k, v in freq_dict.items()}, ensure_ascii=False)
            ))
            con.commit()

        return jsonify({
            "ok"          : True,
            "dataset_id"  : ds_id,
            "n_transactions": n_tx,
            "n_items"     : n_items,
            "n_rules"     : n_rules,
            "algorithm"   : algo,
            "prep_report" : prep_report,
            "top_rules"   : rules_out[:20],
            "top_items"   : [{"item": k, "freq": v} for k, v in freq_dict.items()][:15],
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/datasets", methods=["GET"])
def api_datasets():
    with get_db() as con:
        rows = con.execute(
            "SELECT id,name,uploaded_at,n_transactions,n_items,algorithm,n_rules FROM custom_datasets ORDER BY uploaded_at DESC LIMIT 20"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/datasets/<ds_id>", methods=["GET"])
def api_dataset_detail(ds_id):
    with get_db() as con:
        row = con.execute("SELECT * FROM custom_datasets WHERE id=?", (ds_id,)).fetchone()
    if not row:
        return jsonify({"error": "Không tìm thấy dataset"}), 404
    d = dict(row)
    d["rules_json"]      = json.loads(d["rules_json"] or "[]")
    d["items_freq_json"] = json.loads(d["items_freq_json"] or "{}")
    return jsonify(d)


# ── Store Layout ─────────────────────────────────────────────────────
@app.route("/api/layout/zones", methods=["GET"])
def api_zones():
    with get_db() as con:
        zones = con.execute("SELECT * FROM store_zones ORDER BY id").fetchall()
        prod_zones = con.execute("""
            SELECT pz.item, pz.zone_id, sz.zone_name, sz.zone_color
            FROM product_zones pz JOIN store_zones sz ON pz.zone_id=sz.id
        """).fetchall()
    return jsonify({
        "zones"        : [dict(z) for z in zones],
        "product_zones": [dict(p) for p in prod_zones],
    })


@app.route("/api/layout/assign", methods=["POST"])
def api_assign_zone():
    data = request.get_json(force=True)
    item    = data.get("item")
    zone_id = data.get("zone_id")
    if not item or not zone_id:
        return jsonify({"error": "Thiếu item hoặc zone_id"}), 400
    with get_db() as con:
        con.execute("""
            INSERT INTO product_zones(item, zone_id) VALUES(?,?)
            ON CONFLICT(item) DO UPDATE SET zone_id=excluded.zone_id
        """, (item, zone_id))
        con.commit()
    return jsonify({"ok": True})


@app.route("/api/layout/suggestions", methods=["GET"])
def api_layout_suggestions():
    return jsonify(get_layout_suggestions())


@app.route("/api/layout/remove", methods=["POST"])
def api_remove_from_zone():
    data = request.get_json(force=True)
    item = data.get("item")
    if not item:
        return jsonify({"error": "Thiếu item"}), 400
    with get_db() as con:
        con.execute("DELETE FROM product_zones WHERE item=?", (item,))
        con.commit()
    return jsonify({"ok": True})


@app.route("/api/layout/suggest_zone", methods=["GET"])
def api_suggest_zone():
    """
    Gợi ý zone cho sản phẩm theo 2 nguồn:
    1. Dữ liệu đã gán nhãn (labeled dataset) — độ chính xác cao
    2. Luật kết hợp từ sản phẩm liên quan đã được phân zone
    """
    item = request.args.get("item", "").strip()
    if not item:
        return jsonify({"labeled_prediction": None, "suggestions": [], "current_zone": None})

    _rules = _active_rules_override if _active_rules_override is not None else rules_df

    with get_db() as con:
        cur = con.execute("""
            SELECT pz.zone_id, sz.zone_name, sz.zone_color
            FROM product_zones pz JOIN store_zones sz ON pz.zone_id = sz.id
            WHERE pz.item = ?
        """, (item,)).fetchone()
        all_pz = con.execute("""
            SELECT pz.item, pz.zone_id, sz.zone_name, sz.zone_color
            FROM product_zones pz JOIN store_zones sz ON pz.zone_id = sz.id
        """).fetchall()
        all_zones = con.execute("SELECT * FROM store_zones ORDER BY id").fetchall()

    zone_name_map = {r["zone_name"]: dict(r) for r in all_zones}
    item_to_zone  = {r["item"]: {"zone_id": r["zone_id"], "zone_name": r["zone_name"],
                                  "zone_color": r["zone_color"]}
                     for r in all_pz}

    # ── 1. Dự đoán từ dữ liệu đã gán nhãn ───────────────────
    labeled_prediction = None
    item_lower = item.strip().lower()
    if item_lower in ITEM_CATEGORY_MAP:
        category = ITEM_CATEGORY_MAP[item_lower]
        mapped_zone = CATEGORY_ZONE_MAP.get(category.strip().lower())
        if mapped_zone and mapped_zone in zone_name_map:
            z = zone_name_map[mapped_zone]
            labeled_prediction = {
                "category"  : category,
                "zone_id"   : z["id"],
                "zone_name" : z["zone_name"],
                "zone_color": z["zone_color"],
            }

    # ── 2. Gợi ý từ luật kết hợp ─────────────────────────────
    zone_scores = {}
    if not _rules.empty:
        for _, row in _rules.iterrows():
            ant = row["ant_list"]
            con_ = row["con_list"]
            related = set()
            if item in ant:
                related.update(con_ - {item})
            if item in con_:
                related.update(ant - {item})
            score_contrib = float(row["lift"]) * float(row["confidence"])
            for rel in related:
                if rel not in item_to_zone:
                    continue
                z = item_to_zone[rel]
                zid = z["zone_id"]
                if zid not in zone_scores:
                    zone_scores[zid] = {
                        "zone_id"   : zid,
                        "zone_name" : z["zone_name"],
                        "zone_color": z["zone_color"],
                        "score"     : 0.0,
                        "count"     : 0,
                        "items"     : [],
                    }
                zone_scores[zid]["score"] += score_contrib
                zone_scores[zid]["count"] += 1
                if rel not in zone_scores[zid]["items"]:
                    zone_scores[zid]["items"].append(rel)

    suggestions = sorted(zone_scores.values(), key=lambda x: -x["score"])
    for s in suggestions:
        s["score"] = round(s["score"], 3)
        s["items"] = s["items"][:4]

    return jsonify({
        "labeled_prediction": labeled_prediction,
        "suggestions"       : suggestions[:4],
        "current_zone"      : dict(cur) if cur else None,
    })


@app.route("/api/layout/zones/update", methods=["POST"])
def api_update_zone():
    data = request.get_json(force=True)
    with get_db() as con:
        con.execute("""
            UPDATE store_zones SET position_x=?, position_y=?, width=?, height=?
            WHERE id=?
        """, (data["x"], data["y"], data.get("w", 120), data.get("h", 80), data["id"]))
        con.commit()
    return jsonify({"ok": True})


# ── Analytics: luật kết hợp filter ──────────────────────────────────
@app.route("/api/rules", methods=["GET"])
def api_rules():
    q = request.args.get("q", "").lower()
    limit = int(request.args.get("limit", 50))
    source = _active_rules_override if _active_rules_override is not None else rules_df
    out = []
    for _, row in source.iterrows():
        ant = ", ".join(sorted(row["ant_list"]))
        con_ = ", ".join(sorted(row["con_list"]))
        if q and q not in ant.lower() and q not in con_.lower():
            continue
        out.append({"ant": ant, "con": con_,
                    "lift": round(row["lift"], 2),
                    "conf": round(row["confidence"], 4),
                    "support": round(row["support"], 4)})
        if len(out) >= limit:
            break
    return jsonify(out)


# ── Quản lý Active Dataset ────────────────────────────────────────────
@app.route("/api/active_dataset", methods=["GET"])
def api_active_dataset():
    if not _active_dataset_id:
        return jsonify({"active": False, "n_rules": len(rules_df), "name": "Mặc định"})
    with get_db() as con:
        row = con.execute(
            "SELECT id, name, algorithm, n_rules FROM custom_datasets WHERE id=?",
            (_active_dataset_id,)
        ).fetchone()
    if not row:
        return jsonify({"active": False, "n_rules": len(rules_df), "name": "Mặc định"})
    return jsonify({"active": True, **dict(row)})


@app.route("/api/switch_dataset/<ds_id>", methods=["POST"])
def api_switch_dataset(ds_id):
    global _active_dataset_id, _active_rules_override, _active_item_freq, _active_total_tx
    with get_db() as con:
        row = con.execute("SELECT * FROM custom_datasets WHERE id=?", (ds_id,)).fetchone()
    if not row:
        return jsonify({"error": "Không tìm thấy dataset"}), 404
    d = dict(row)
    rules_list = json.loads(d["rules_json"] or "[]")
    if not rules_list:
        return jsonify({"error": "Dataset này không có luật nào. Thử giảm min_support."}), 400
    rows_out = []
    for r in rules_list:
        ant_set = frozenset(a.strip() for a in r["ant"].split(","))
        con_set = frozenset(c.strip() for c in r["con"].split(","))
        rows_out.append({
            "ant_list"  : ant_set,
            "con_list"  : con_set,
            "lift"      : float(r["lift"]),
            "confidence": float(r["conf"]),
            "support"   : float(r["sup"]),
        })
    _active_rules_override = pd.DataFrame(rows_out)
    _active_dataset_id     = ds_id
    _active_item_freq      = json.loads(d["items_freq_json"] or "{}")
    _active_total_tx       = int(d["n_transactions"] or 1)
    return jsonify({"ok": True, "dataset_id": ds_id, "n_rules": len(rows_out), "name": d["name"]})


@app.route("/api/reset_dataset", methods=["POST"])
def api_reset_dataset():
    global _active_dataset_id, _active_rules_override, _active_item_freq, _active_total_tx
    _active_dataset_id     = None
    _active_rules_override = None
    _active_item_freq      = None
    _active_total_tx       = None
    return jsonify({"ok": True, "n_rules": len(rules_df)})


# ── Trang chính ──────────────────────────────────────────────────────
HTML = open("index.html", encoding="utf-8").read()

@app.route("/")
def index():
    return render_template_string(HTML)


if __name__ == "__main__":
    print(f"\n  🌐  Mở trình duyệt: http://localhost:{PORT}")
    print(f"  📌  Nhấn Ctrl+C để dừng\n")
    app.run(host="0.0.0.0", port=PORT, debug=False)
