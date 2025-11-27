# feature_extraction.py
import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    'login','signin','bank','update','secure','confirm','account','webscr','verify','ebayisapi',
    'paypal','wp-admin','admin','user','signin','click'
]

def has_ip(url):
    hostname = urlparse(url).hostname or ''
    return 1 if re.match(r'^\d+\.\d+\.\d+\.\d+$', hostname) else 0

def count_digits(s):
    return sum(c.isdigit() for c in s)

def count_special_chars(s):
    return sum(1 for c in s if not c.isalnum() and c not in '/:.?-_')

def count_tokens(url):
    parsed = urlparse(url)
    path = parsed.path or ''
    return len([t for t in path.split('/') if t])

def count_suspicious_words(url):
    url_lower = url.lower()
    return sum(1 for w in SUSPICIOUS_WORDS if w in url_lower)

def extract_features_from_url(url):
    parsed = urlparse(url)
    hostname = parsed.hostname or ''
    path = parsed.path or ''
    scheme = parsed.scheme or ''
    query = parsed.query or ''

    features = {}
    features['url'] = url
    features['url_length'] = len(url)
    features['hostname_length'] = len(hostname)
    features['path_length'] = len(path)
    features['have_ip'] = has_ip(url)
    features['count_dots'] = hostname.count('.')
    features['count_hyphen'] = url.count('-')
    features['count_at'] = url.count('@')
    features['count_question'] = url.count('?')
    features['count_equal'] = url.count('=')
    features['count_digits'] = count_digits(url)
    features['count_special'] = count_special_chars(url)
    features['ratio_digits'] = features['count_digits'] / max(1, features['url_length'])
    features['token_count'] = count_tokens(url)
    features['suspicious_words_count'] = count_suspicious_words(url)
    features['has_https'] = 1 if scheme.lower() == 'https' else 0
    features['num_subdomains'] = max(0, features['count_dots'] - 1)
    return features

if __name__ == "__main__":
    test_urls = [
        "https://www.bank-example.com/login",
        "http://192.168.0.1/login.php?user=1",
        "https://secure-paypal.com/confirm"
    ]
    for u in test_urls:
        print(extract_features_from_url(u))