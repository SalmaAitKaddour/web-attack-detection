import argparse
import random
import time
import uuid
from collections import Counter

import requests

BASE = "http://127.0.0.1:8080"
RUN = uuid.uuid4().hex[:6]
TIMEOUT = 10

HARD_NORMALS = [
    "select a gift card", "union jack mug", "order by price", "drop shipping",
    "where to buy juice", "delete my account", "insert coin sticker",
    "or maybe apple", "and banana", "from germany", "table cloth",
    "update on my order", "like new t-shirt", "limit one per customer",
    "o'reilly mug", "it's a juice", "don't panic sticker", "rock 'n' roll mug",
    "5 -- 10 euros", "juice; apple", "100% natural", "fruit #1", "a = b",
    "1 = 1 juice", "--help", "/* sale */", "select_all", "null",
]

SEARCHES = [
    "apple", "juice", "banana", "lemon", "orange", "carrot", "melon",
    "Apple Juice", "GIFT CARD", "t-shirt", "mug", "sticker", "café",
    "o'brien juice", "kid's mug", "men's t-shirt", "l'orange", "what's new",
    "fruit & veg", "20% off", "50% juice", "juice - 1l", "fruit + veg",
    "apple, banana", "juice (1l)",
]

NAMES = ["salma", "youssef", "amine", "sara", "karim", "imane", "omar",
         "lina", "mehdi", "nora"]
PASSWORDS = ["Passw0rd!{i}", "Mon-Mot2Passe#{i}", "azerty_{i}!A",
             "It's-Mine{i}$", "P@ss w0rd {i}", "Résumé{i}&Co"]
SHORT_PASSWORDS = ["x", "123456", "password", "azerty"]

SQL_WORDS = ["select", "union", "order by", "drop", "delete", "insert",
             "update", "where", "from", "table", "and", "or", "like",
             "limit", "null", "having", "join", "create", "alter", "exec"]

REVIEWS = [
    "Très bon produit, je recommande", "Livraison rapide, merci",
    "Goût excellent", "Not bad, but a bit expensive", "I love it!",
    "Parfait pour l'été", "It's okay, nothing special",
    "Great value for money", "Emballage abîmé mais produit correct",
    "Je rachèterai sûrement", "Too sweet for me", "Délicieux !!",
    "5 stars - will buy again", "Meilleur jus que j'ai goûté",
    "Ça vaut le prix (10 euros)",
]
FEEDBACKS = [
    "Super site, très pratique", "Le paiement a été simple",
    "J'ai eu un problème de connexion hier", "Please add more products",
    "The search is slow sometimes", "Interface claire, bravo",
    "Could you add a dark mode?", "Page produit un peu lente",
    "Merci pour la livraison rapide", "It's a great shop, I'll come back",
    "Il manque des filtres de prix", "Don't change anything, it's perfect",
]

stats = Counter()


def call(session, method, path, scenario, token=None, **kwargs):
    headers = {"X-Label": "0", "X-Scenario": scenario, "X-Run": RUN}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        r = session.request(method, BASE + path, headers=headers,
                            timeout=TIMEOUT, **kwargs)
        stats[(scenario, r.status_code)] += 1
        return r
    except requests.RequestException as e:
        stats[(scenario, "erreur")] += 1
        print("erreur réseau :", scenario, e)
        return None


def identity(i):
    name = random.choice(NAMES)
    sep = random.choice([".", "_", "+", ""])
    email = f"{name}{sep}{RUN}{i}@example.com"
    if random.random() < 0.3:
        email = email.capitalize()
    pwd = random.choice(PASSWORDS).format(i=i)
    return email, pwd


def random_query(words):
    w = random.choice(words)
    r = random.random()
    if r < 0.30:
        return w
    if r < 0.45:
        return f"{w} {random.choice(words)}"
    if r < 0.55:
        return w.capitalize()
    if r < 0.65:
        return f"{w}, {random.choice(words)}"
    if r < 0.75:
        return f"{random.choice([5, 10, 20, 50])}% {w}"
    if r < 0.85:
        return f"{w} & {random.choice(words)}"
    if r < 0.92:
        return f"{w}'s"
    return f"{w} {random.choice(['1l', '500ml', 'pack', 'new', 'cheap'])}"


def hard_normal_term(words):
    w = random.choice(words)
    k = random.choice(SQL_WORDS)
    forms = [
        f"{k} {w}",                      # select apple
        f"{w} {k}",                      # juice union
        f"{k} {w} {random.choice(words)}",
        f"{w}'s {k}",                    # apple's select
        f"o'{w}",                        # o'banana
        f"{w}; {random.choice(words)}",
        f"{random.randint(1, 99)} {k} {w}",
        f"{w} -- {random.randint(1, 50)} euros",
        f"{k.upper()} {w}",
        f"{w} # {random.randint(1, 20)}",
    ]
    return random.choice(forms)


def hard_normal_searches(s, words, n=4):
    terms = {random.choice(HARD_NORMALS) if random.random() < 0.2
             else hard_normal_term(words) for _ in range(n)}
    for term in terms:
        call(s, "GET", "/rest/products/search", "search_hard",
             params={"q": term})
        time.sleep(random.uniform(0.05, 0.3))


def normal_review(s, ids):
    # moitié des avis sur le produit 1, pour ne pas trahir les attaques
    pid = 1 if random.random() < 0.5 else random.choice(ids)
    msg = random.choice(REVIEWS)
    if random.random() < 0.5:
        msg += random.choice([" !", " :)", " (vraiment)", " - merci", ""])
    call(s, "PUT", f"/rest/products/{pid}/reviews", "review_normal",
         json={"message": msg})


def normal_feedback(s):
    comment = random.choice(FEEDBACKS)
    if random.random() < 0.4:
        comment += random.choice([" !", ".", " :)", " (merci)", " 10/10"])
    # rating à 3 dans la majorité des cas, comme les requêtes d'attaque
    rating = 3 if random.random() < 0.7 else random.randint(1, 5)
    call(s, "POST", "/api/Feedbacks", "feedback_normal",
         json={"comment": comment, "rating": rating})


def normal_trackorder(s):
    oid = f"{random.randint(1000, 9999)}-{uuid.uuid4().hex[:16]}"
    call(s, "GET", f"/rest/track-order/{oid}", "trackorder_normal")


def one_user(i):
    s = requests.Session()
    email, pwd = identity(i)

    r = call(s, "GET", "/api/Products", "catalogue")
    products = []
    if r is not None and r.status_code == 200:
        products = r.json().get("data", [])
    ids = [p["id"] for p in products] or list(range(1, 11))
    call(s, "GET", f"/api/Products/{random.choice(ids)}", "product_detail")

    call(s, "POST", "/api/Users", "register",
         json={"email": email, "password": pwd, "passwordRepeat": pwd})

    # inscription sans passwordRepeat (même forme de corps que les attaques)
    if random.random() < 0.3:
        e2, p2 = identity(i + 100000)
        call(s, "POST", "/api/Users", "register_short",
             json={"email": e2, "password": p2})

    if random.random() < 0.3:
        call(s, "POST", "/rest/user/login", "login_wrong_password",
             json={"email": email, "password": pwd + "x"})

    # connexion avec un mot de passe court (dont "x", comme les attaques)
    if random.random() < 0.3:
        call(s, "POST", "/rest/user/login", "login_short_password",
             json={"email": email,
                   "password": random.choice(SHORT_PASSWORDS)})

    r = call(s, "POST", "/rest/user/login", "login_valid",
             json={"email": email, "password": pwd})
    token = bid = None
    if r is not None and r.status_code == 200:
        auth = r.json().get("authentication", {})
        token, bid = auth.get("token"), auth.get("bid")

    if token and bid:
        for pid in random.sample(ids, random.randint(1, 3)):
            call(s, "POST", "/api/BasketItems", "basket_add", token=token,
                 json={"ProductId": pid, "BasketId": bid,
                       "quantity": random.randint(1, 3)})
        call(s, "GET", f"/rest/basket/{bid}", "basket_view", token=token)

    words = {w.lower() for p in products
             for w in p["name"].replace("(", " ").replace(")", " ").split()
             if len(w) > 3}
    words = sorted(words) or ["apple", "juice"]

    for _ in range(3):
        term = (random_query(words) if random.random() < 0.7
                else random.choice(SEARCHES))
        call(s, "GET", "/rest/products/search", "search", params={"q": term})
        time.sleep(random.uniform(0.05, 0.3))

    hard_normal_searches(s, words)

    if random.random() < 0.8:
        normal_review(s, ids)
    if random.random() < 0.8:
        normal_feedback(s)
    if random.random() < 0.8:
        normal_trackorder(s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20, help="nombre d'utilisateurs")
    n = ap.parse_args().n
    for i in range(n):
        one_user(i)
    print(f"\nlot {RUN} terminé : {n} utilisateurs")
    for (scenario, code), count in sorted(stats.items(), key=str):
        print(f"  {scenario:22} {code}  x{count}")