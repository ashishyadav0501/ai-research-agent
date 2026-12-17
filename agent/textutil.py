"""Small helpers for cleaning LLM output (special spaces/hyphens/quotes) so it
prints correctly on Windows consoles and compares cleanly in the eval harness.

Note the ORDER: our explicit replacements run BEFORE unicode normalization.
NFKC turns U+2011 (non-breaking hyphen) into U+2010 (a different hyphen), which
would then slip past a replacement table that only knew about U+2011.
"""

import unicodedata

_REPLACEMENTS = {
    "\u202f": " ",  # narrow no-break space
    "\u00a0": " ",  # no-break space
    "\u2009": " ",  # thin space
    "\u2010": "-",  # hyphen
    "\u2011": "-",  # non-breaking hyphen
    "\u2012": "-",  # figure dash
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
}


def clean_text(text: str) -> str:
    text = text or ""
    for bad, good in _REPLACEMENTS.items():
        text = text.replace(bad, good)
    text = unicodedata.normalize("NFKC", text)
    for bad, good in _REPLACEMENTS.items():  # catch anything NFKC newly produced
        text = text.replace(bad, good)
    return text
