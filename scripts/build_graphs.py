"""Build node and edge tables for each dataset. Run from the Temporal-SHARE folder.
Output: graphs/<dataset>/nodes_<type>.csv (idx,id) and edges_<src>__<rel>__<dst>.csv
(src,dst,valid_from). An empty valid_from means no date: static. At origin t0 keep
rows with valid_from empty or <= t0. Reverse edges are not stored; add them at load time."""
import os, json
import pandas as pd

summary = {}

def nodes(ds, t, ids):
    ids = list(dict.fromkeys(ids))
    os.makedirs(f"graphs/{ds}", exist_ok=True)
    pd.DataFrame({"idx": range(len(ids)), "id": ids}).to_csv(f"graphs/{ds}/nodes_{t}.csv", index=False)
    summary.setdefault(ds, {})[f"nodes:{t}"] = len(ids)
    return {v: i for i, v in enumerate(ids)}

def edges(ds, name, src, dst, date=None, folder=None):
    e = pd.DataFrame({"src": src.values, "dst": dst.values,
                      "valid_from": "" if date is None else date.astype(str).str[:10].values})
    assert e.src.notna().all() and e.dst.notna().all(), (ds, name, "unmapped id")
    e = e.astype({"src": int, "dst": int}).sort_values("valid_from").drop_duplicates(["src", "dst"])
    d = f"graphs/{ds}" + (f"/{folder}" if folder else "")
    os.makedirs(d, exist_ok=True)
    e.sort_values(["src", "dst"]).to_csv(f"{d}/edges_{name}.csv", index=False)
    summary[ds][(f"{folder}/" if folder else "") + name] = len(e)

# 1) Synthetic
S, D = "db/Synthetic/", "synthetic"
ch = pd.read_csv(S + "sourcing_channels.csv")
C = nodes(D, "channel", ch.channel_id)
U = nodes(D, "supplier", pd.read_csv(S + "suppliers.csv").supplier_id)
P = nodes(D, "part", pd.read_csv(S + "parts.csv").part_id)
L = nodes(D, "plant", pd.read_csv(S + "plants.csv").plant_id)
for rel, t, col, m in [("sourced_from", "supplier", "supplier_id", U),
                       ("supplies", "part", "part_id", P),
                       ("delivers_to", "plant", "plant_id", L)]:
    edges(D, f"channel__{rel}__{t}", ch.channel_id.map(C), ch[col].map(m), ch.effective_from)
up = pd.read_csv(S + "supplier_upstream.csv")
edges(D, "supplier__depends_on__supplier", up.supplier_id.map(U), up.upstream_supplier_id.map(U),
      up.known_since, "ablation")
pp = pd.read_csv(S + "part_plant.csv")
edges(D, "part__stocked_at__plant", pp.part_id.map(P), pp.plant_id.map(L), pp.effective_from, "ablation")

# 2) SupplyGraph
B, D = "db/SupplyGraph/Raw Dataset/Homogenoeus/", "supplygraph"
ni = pd.read_csv(B + "Nodes/NodesIndex.csv")
# POP001L12P is listed twice in the source and the edge files cannot tell the two apart,
# so it is one node here (40 nodes). Its two series columns (.1 is the second) are untouched.
ni = ni.drop_duplicates(["Node", "NodeIndex"]).sort_values("NodeIndex")
assert list(ni.NodeIndex) == list(range(len(ni)))
nodes(D, "product", ni.Node)
for f, rel, folder in [("Plant", "same_plant", None), ("Product Group", "same_group", None),
                       ("Product Sub-Group", "same_subgroup", None),
                       ("Storage Location", "same_storage", "ablation")]:
    e = pd.read_csv(B + f"Edges/EdgesIndex/Edges ({f}).csv")
    e = e[e.node1 != e.node2]
    a, b = e[["node1", "node2"]].min(axis=1), e[["node1", "node2"]].max(axis=1)
    assert a.min() >= 0 and b.max() < len(ni)
    edges(D, f"product__{rel}__product", a, b, folder=folder)

# 3) Olist
O, D = "db/Olist/", "olist"
o = pd.read_csv(O + "olist_orders_dataset.csv", usecols=["order_id", "order_purchase_timestamp"])
m = (pd.read_csv(O + "olist_order_items_dataset.csv")
     .merge(o, on="order_id")
     .merge(pd.read_csv(O + "olist_products_dataset.csv")[["product_id", "product_category_name"]], on="product_id")
     .merge(pd.read_csv(O + "olist_sellers_dataset.csv"), on="seller_id"))
t = m.order_purchase_timestamp
m = m[(t >= "2017-01-02") & (t < "2018-08-27") & m.product_category_name.notna()]
K = nodes(D, "category", sorted(m.product_category_name.unique()))
R = nodes(D, "seller", sorted(m.seller_id.unique()))
Z = nodes(D, "state", sorted(m.seller_state.unique()))
edges(D, "seller__sells__category", m.seller_id.map(R), m.product_category_name.map(K), m.order_purchase_timestamp)
edges(D, "seller__located_in__state", m.seller_id.map(R), m.seller_state.map(Z), m.order_purchase_timestamp)

# 4) DataCo
D = "dataco"
d = pd.read_csv("db/DataCo/DataCoSupplyChainDataset.csv", encoding="latin-1",
                usecols=["Product Card Id", "Category Id", "Department Id", "Order Region", "order date (DateOrders)"])
when = pd.to_datetime(d["order date (DateOrders)"]).dt.strftime("%Y-%m-%d")
P = nodes(D, "product", sorted(d["Product Card Id"].unique()))
K = nodes(D, "category", sorted(d["Category Id"].unique()))
Q = nodes(D, "department", sorted(d["Department Id"].unique()))
G = nodes(D, "region", sorted(d["Order Region"].unique()))
edges(D, "product__in__category", d["Product Card Id"].map(P), d["Category Id"].map(K), when)
edges(D, "category__in__department", d["Category Id"].map(K), d["Department Id"].map(Q), when)
edges(D, "product__ordered_in__region", d["Product Card Id"].map(P), d["Order Region"].map(G), when)

json.dump(summary, open("graphs/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
