"""Tests de normalize.py - lancer avec : pytest"""
from src.preprocessing.normalize import (
    flatten_json_body, looks_like_injection, normalize_method, normalize_request,
    url_decode_repeated,
)


def test_put_devient_post():
    assert normalize_method("PUT") == "post"
    assert normalize_method("GET") == "get"


def test_decodage_double():
    # %253C -> %3C -> <
    assert url_decode_repeated("%253Cscript%253E") == "<script>"


def test_normalisation_complete():
    txt = normalize_request("GET", "http://localhost:8080/tienda1/index.jsp?id=1%27+OR+1%3D1 HTTP/1.1")
    assert txt == "get /tienda1/index.jsp?id=1' or 1=1"


def test_corps_nan_ignore():
    # content peut être NaN (float) pour les GET
    assert normalize_request("GET", "/a?b=1", float("nan")) == "get /a?b=1"


def test_filtre_injection():
    assert looks_like_injection("get /a?id=1' or 1=1 --")
    assert looks_like_injection("get /a?q=<script>alert(1)</script>")
    assert not looks_like_injection("get /tienda1/publico/vaciar.jsp?b2=vaciar carrito")
    assert not looks_like_injection("get /web-inf/web.xml")


# --- Corps JSON (Juice Shop) -------------------------------------------------

def test_json_aplati():
    assert flatten_json_body('{"email": "a@b.com", "n": 2}') == "email=a@b.com&n=2"
    assert flatten_json_body("a=1&b=2") is None          # formulaire CSIC : inchangé
    assert flatten_json_body("{pas du json") is None     # JSON cassé : pas d'erreur


def test_json_plus_reste_plus():
    # '+' d'un email JSON ne doit PAS devenir un espace
    txt = normalize_request("POST", "/rest/user/login", '{"email": "Karim+x@example.com", "password": "p"}')
    assert txt == "post /rest/user/login email=karim+x@example.com&password=p"


def test_json_echappement_unicode():
    # \\u0027 (JSON) = ' : une injection cachée ainsi doit être vue
    txt = normalize_request("POST", "/rest/user/login", '{"email": "\\u0027 OR 1=1--", "password": "x"}')
    assert "' or 1=1--" in txt
    assert looks_like_injection(txt)


def test_json_url_encode_et_double():
    simple = normalize_request("POST", "/login", '{"email": "%27%20OR%201%3D1--"}')
    double = normalize_request("POST", "/login", '{"email": "%2527%2520OR%25201%253D1--"}')
    assert simple == double == "post /login email=' or 1=1--"


def test_json_tabulation_encodee():
    txt = normalize_request("POST", "/login", '{"email": "\'%09OR%091=1--"}')
    assert txt == "post /login email=' or 1=1--"


def test_json_imbrique_et_types():
    txt = normalize_request("POST", "/x", '{"a": {"b": [1, true, null]}}')
    assert txt == "post /x a.b[0]=1&a.b[1]=true&a.b[2]="


def test_formulaire_garde_plus_espace():
    # comportement CSIC inchangé : '+' = espace dans un corps de formulaire
    assert normalize_request("POST", "/a", "q=hello+world") == "post /a q=hello world"
