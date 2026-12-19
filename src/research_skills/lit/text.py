"""String helpers for comparing titles and author names."""
import re
import unicodedata
from difflib import SequenceMatcher


def normalize(s):
    """Lowercase, strip accents, HTML tags and punctuation, collapse spaces."""
    s = re.sub(r"<[^>]+>", " ", s or "")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^\w\s]", " ", s.lower())
    return " ".join(s.split())


def title_similarity(a, b):
    """SequenceMatcher ratio of normalized strings, in [0, 1]."""
    return SequenceMatcher(None, normalize(a), normalize(b)).ratio()


def family_from_display(name):
    """Best guess at a family name from 'Given Middle Family' display names."""
    parts = (name or "").replace(",", " ").split()
    return parts[-1] if parts else ""


def resolve_first_author(openalex_family, crossref_family):
    """Reconcile the two sources' first-author family names.

    Crossref's deposited family name is preferred when it is a plausible name
    that ends with OpenAlex's last-token guess ('Ferreira de Lima' vs 'Lima').
    Returns None when the two disagree (different person, or junk such as an
    affiliation in the name field): such records are left out of the benchmark.
    """
    oa = normalize(openalex_family)
    if not crossref_family:
        return openalex_family or None
    cr = normalize(crossref_family)
    plausible = cr and len(crossref_family) <= 40 and not re.search(r"\d", crossref_family)
    if plausible and (cr == oa or cr.endswith(" " + oa)):
        return crossref_family
    return None


def same_family(a, b):
    return bool(a) and bool(b) and normalize(a) == normalize(b)
