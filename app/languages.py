"""Readable names for the ISO 639-1 codes langid returns (only the ones the demo is likely to see)."""

LANGUAGE_NAMES = {
    "ar": "Arabic",
    "ceb": "Cebuano",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pt": "Portuguese",
    "ru": "Russian",
    "sk": "Slovak",
    "sr": "Serbian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tl": "Tagalog",
    "tr": "Turkish",
    "zh": "Chinese",
}


def language_name(code: str) -> str:
    """Full English name for a language code, or the code itself when it is not in the table."""
    return LANGUAGE_NAMES.get(code, code)
