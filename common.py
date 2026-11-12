import numpy as np
from descriptors import *


def to_plan(rec):
    """ Converte un record del file .mat in un dizionario plan:
    types (n,) tipo di ogni stanza; boxes (n,4) x0,y0,x1,y1 su canvas 256x256;
    edges (m,3) = (stanza u, stanza v, relazione). Gli indici sono posizioni, non tipi."""
    
    types = np.ravel(rec["rType"][0, 0]).astype(int)
    boxes = rec["gtBoxNew"][0, 0].astype(float)
    edges = rec["rEdge"][0, 0].astype(int)
    return {"types" : types, "boxes" : boxes, "edges" : edges}


def drop_rooms(plan, k, rng):
    """ Toglie k stanze a caso (ne lascia almeno una). Filtra gli archi che coinvolgono
    stanze tolte e rinumera gli altri. Restituisce un nuovo plan, edges (0,3) se vuoti."""
    
    n = len(plan["types"])
    m = max(1, n - k)
    keep = np.sort(rng.permutation(n)[:m])
       
    types = plan["types"][keep]
    boxes = plan["boxes"][keep]
    
    remap = np.full(n, -1)
    remap[keep] = np.arange(len(keep))
    
    edg = plan["edges"].copy()
    u_new = remap[edg[:,0]]
    v_new = remap[edg[:,1]]
    mask  = (u_new >= 0) & (v_new >= 0)
    
    plan_dropped = dict(plan)
    plan_dropped["types"] = types
    plan_dropped["boxes"] = boxes
    plan_dropped["edges"] = np.stack((u_new[mask], v_new[mask], edg[mask, 2]), axis=1)
    
    return plan_dropped


def composition_coverage(q, r):
    """ Quota delle stanze della query (conteggio per tipo) presente nel risultato:
    sum(min(c_q, c_r)) / sum(c_q). 1 = il risultato ha almeno tutte le stanze della query."""
    
    c_q = np.bincount(q["types"], minlength=13)
    c_r = np.bincount(r["types"], minlength=13)
    return (np.minimum(c_q,c_r).sum() / c_q.sum())


def adjacency_preserved(q, r):
    """ Stessa idea della copertura ma sulle adiacenze tra coppie di tipi (91 conteggi grezzi).
    nan se la query non ha archi."""
    
    a_q = plan_adj(q, normalize=False)
    a_r = plan_adj(r, normalize=False)
    if a_q.sum() > 0:
        return (np.minimum(a_q,a_r).sum() / a_q.sum())
    else:
        return np.nan


def n_rooms(p):
    """ Numero di stanze di una pianta."""
    
    return len(p["types"])


def n_edges(p):
    """ Numero di archi (adiacenze) di una pianta."""
    
    return len(p["edges"])


def occupancy(plan, size=64):
    """Maschera booleana (size,size): True dove il raster non è sfondo (dentro una stanza)."""

    return (rasterize(plan, size) != 242).any(axis=2)      # 242 = grigio dello sfondo


def structure_cov(q, r):
    """ Copertura strutturale: pixel occupati sia dalla query sia dal risultato / pixel della query.
    A senso unico, coordinate assolute, ignora i tipi."""
    
    oq, orr = occupancy(q), occupancy(r)
    return (oq & orr).sum() / oq.sum()


def structure_iou(q, r):
    """ IoU delle impronte: pixel in comune / pixel in almeno uno dei due. Penalizza i risultati più grandi."""
    
    oq, orr = occupancy(q), occupancy(r)
    return (oq & orr).sum() / (oq | orr).sum()


def retrieve(Zq, Zg, n=10):
    """ Per ogni query restituisce gli indici dei n migliori della galleria
    (coseno su vettori normalizzati). Output (n_query, n)."""
    
    Gn = Zg / np.linalg.norm(Zg, axis=1, keepdims=True)
    Qn = Zq / np.linalg.norm(Zq, axis=1, keepdims=True)
    return np.argsort(-(Qn @ Gn.T), axis=1)[:, :n]


def recall_from_top(top, truth):
    """ Recall@1 e Recall@10 date le classifiche top (n_query, 10) e la posizione giusta
    di ogni query (truth, forma (n_query,))."""
    
    return (top[:, 0] == truth).mean(), (top == truth[:, None]).any(axis=1).mean()


def semantic(top, queries, plans, k):
    """ Copertura e adiacenze medie del top-1: confronta ogni query con plans[top[j, 0]].
    Adiacenze con nanmean."""
    
    cov = np.mean([composition_coverage(queries[k][j], plans[top[j, 0]]) for j in range(len(top))])
    adj = np.nanmean([adjacency_preserved(queries[k][j], plans[top[j, 0]]) for j in range(len(top))])
    return cov, adj


