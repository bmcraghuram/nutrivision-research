"""Open Food Facts lookup with explicit product selection and bounded requests."""
import json
import math
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

NUTRIENTS = [('energy-kcal', 'Energy', 'kcal'), ('proteins', 'Protein', 'g'),
             ('carbohydrates', 'Carbohydrates', 'g'), ('sugars', 'Sugars', 'g'),
             ('fat', 'Fat', 'g'), ('saturated-fat', 'Saturated fat', 'g'),
             ('fiber', 'Fiber', 'g'), ('sodium', 'Sodium', 'g')]


class LookupError(RuntimeError):
    pass


def request_json(url, opener=urlopen, user_agent=None):
    agent = user_agent or os.environ.get('OFF_USER_AGENT')
    if not agent:
        raise LookupError('Set OFF_USER_AGENT to your app name/version and contact URL or email.')
    try:
        request = Request(url, headers={'User-Agent': agent, 'Accept': 'application/json'})
        with opener(request, timeout=10) as response:
            data = json.load(response)
        if not isinstance(data, dict):
            raise ValueError('Expected JSON object')
        return data
    except (HTTPError, URLError, TimeoutError, ValueError, OSError) as exc:
        raise LookupError('Product lookup failed. Please try again later.') from exc


def product_by_barcode(code, fetch=request_json):
    code = str(code).strip()
    if not code.isascii() or not code.isdigit() or len(code) not in (8, 12, 13, 14):
        raise ValueError('Enter an 8, 12, 13, or 14 digit product barcode.')
    data = fetch('https://world.openfoodfacts.org/api/v2/product/' + code + '.json')
    product = data.get('product')
    if data.get('status') != 1 or not isinstance(product, dict) or not product:
        return None
    return product


def search_products(query, fetch=request_json):
    query = query.strip()
    if not query:
        return []
    params = urlencode({'search_terms': query, 'search_simple': 1, 'action': 'process',
                        'json': 1, 'page_size': 5})
    data = fetch('https://world.openfoodfacts.org/cgi/search.pl?' + params)
    products = data.get('products', [])
    if not isinstance(products, list):
        raise LookupError('Unexpected product-search response.')
    return [p for p in products if isinstance(p, dict) and p.get('product_name')]


def nutrient_rows(product):
    values = product.get('nutriments') or {}
    if not isinstance(values, dict):
        values = {}
    output = []
    for key, name, unit in NUTRIENTS:
        value = values.get(key + '_100g')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            value = None
        output.append({'Nutrient': name, 'Value': value, 'Unit': unit})
    return output
