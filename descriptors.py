import numpy as np
import matplotlib.pyplot as plt


palette = np.array([
    [230,  25,  75],   # 0  LivingRoom
    [ 67,  99, 216],   # 1  MasterRoom
    [255, 225,  25],   # 2  Kitchen
    [ 60, 180,  75],   # 3  Bathroom
    [245, 130,  49],   # 4  DiningRoom
    [145,  30, 180],   # 5  ChildRoom
    [ 70, 240, 240],    # 6  StudyRoom
    [240,  50, 230],   # 7  SecondRoom
    [188, 246,  12],   # 8  GuestRoom
    [  0, 128, 128],   # 9  Balcony
    [154,  99,  36],   # 10 Entrance
    [128,   0,   0],   # 11 Storage
    [128, 128,   0],   # 12 WalkIn
    [242, 242, 242],   # 13 fuori
], dtype=np.uint8)


def overlap(box, cell):
    x0, y0, x1, y1 = box
    cx0, cy0, cx1, cy1 = cell
    
    width = min(x1, cx1) - max(x0, cx0)
    height = min(y1, cy1) - max(y0, cy0)
    
    if width < 0 or height < 0:
        return 0
    return height * width


# Data una pianta e un rettangolo (la cella), restituisce un vettore da 13 numeri. 
# La posizione t dice quale frazione della cella è coperta da stanze di tipo t.
def cell_vector(plan, cell):
    # Per ogni stanza calcola quanta area del suo box cade dentro la cella
    areas = np.array([overlap(b, cell) for b in plan["boxes"]])
    
    cx0, cy0, cx1, cy1 = cell
    cell_area = (cx1 - cx0) * (cy1 - cy0)
    
    # Per ogni stanza k, prende il suo tipo types[k] e somma areas[k] in quella posizione del vettore. 
    # Stanze dello stesso tipo si sommano
    return np.bincount(plan["types"], weights=areas, minlength=13) / cell_area



def compute_pyramid(plan, levels=(1, 2, 4)):
    parts = []
    
    for l in levels:
        side = 256 / l
        for i in range(l):
            for j in range(l):
                cell = [j * side, i * side, (j + 1) * side, (i + 1) * side]
                vector = cell_vector(plan, cell)
                parts.append(vector)
    return np.concatenate(parts)


def plan_adj(plan, normalize=True):
    m = np.zeros((13,13))
    e = plan["edges"]
    t = plan["types"]
    
    for i in e:
        a, b = sorted((t[i[0]], t[i[1]]))
        m[a, b] += 1
    if np.sum(m) > 0 and normalize is True:
        return m[np.triu_indices(13)] / np.sum(m)
    else:
        return m[np.triu_indices(13)]


def room_histogram(plan):
    bins = np.bincount(plan["types"], minlength=13)
    return bins / np.sum(bins)


def plan_geom(plan):
    b = plan["boxes"]
    a = (b[:,2]-b[:,0]) * (b[:,3]-b[:,1]) / 256**2
    
    x0 = b[:,0].min()
    y0 = b[:,1].min()
    x1 = b[:,2].max()
    y1 = b[:,3].max()
    w = (x1 - x0) / 256
    h = (y1 - y0) / 256
    
    bb = w * h
    fr = a.sum() / bb
    
    return np.array([len(a), a.sum(), a.mean(), a.std(), a.min(), a.max(), w, h, w / h, fr])


def raw_vector(plan):
    return np.concatenate((room_histogram(plan), plan_geom(plan),
                           compute_pyramid(plan), plan_adj(plan)))


def rotate90(plan):
    b = plan["boxes"]
    p0 = np.stack([256 - b[:, 1], b[:, 0]], axis=1)   # angolo (x0, y0) ruotato
    p1 = np.stack([256 - b[:, 3], b[:, 2]], axis=1)   # angolo (x1, y1) ruotato
    new = dict(plan)
    new["boxes"] = np.concatenate([np.minimum(p0, p1), np.maximum(p0, p1)], axis=1)
    return new


def mild_transform(plan, rng, c = 128):
    b = plan["boxes"]
    dx, dy = rng.uniform(-8, 8, size=2)
    s = rng.uniform(0.95, 1.05)
    
    shift = np.array([dx, dy, dx, dy])
    boxes_shifted = b + shift
    boxes_mild = c + (boxes_shifted - c) * s
    
    new = dict(plan)
    new["boxes"] = boxes_mild
    return new


def cosine(a, b):
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b))


def embed(plan, mu, sd, pca):
    e = raw_vector(plan)
    en = (e - mu) / sd
    # reshape perché transform si aspetta un vettore 2D quindi passiamo da shape (387,) a (1, 387)
    # che poi diventa attraverso pca (1, 26)
    # attraverso lo [0] tengo solo la prima riga del vettore che diventa di shape (26,)
    z = pca.transform(en.reshape(1, -1))[0]
    zn = z / np.linalg.norm(z)
    return zn


def rasterize(plan, size = 64):
    r = np.full((size, size), 13)                   # 13 è un valore oob
    
    b = plan["boxes"]
    areas = (b[:,2] - b[:,0]) * (b[:,3] - b[:,1])   # calcolo l'area di ciascuna stanza
    order = np.argsort(areas, descending=True)      # ordino le aree per grandezza descrescente
    
    scale = size / 256
    
    for i in order:
        x0, y0, x1, y1 = np.round(b[i] * scale).astype(int)
        r[y0:y1, x0:x1] = plan["types"][i]
    
    rgb = palette[r]    
    # ksplt.imshow(rgb)
    return rgb