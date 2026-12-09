from mner.infer import split_words


def words(text):
    return [w for w, _, _ in split_words(text)]


def test_offsets_point_back_into_the_text():
    text = "Angela Merkel visited Paris, France."
    for w, start, end in split_words(text):
        assert text[start:end] == w


def test_english_punctuation_is_detached_but_hyphens_and_apostrophes_stay():
    assert words("O'Brien met Jean-Luc in Paris.") == ["O'Brien", "met", "Jean-Luc", "in", "Paris", "."]


def test_devanagari_vowel_signs_stay_inside_words():
    # A naive \w+ split breaks "गांधी" apart because vowel signs are combining marks.
    assert words("राहुल गांधी ने दिल्ली में रैली की।") == ["राहुल", "गांधी", "ने", "दिल्ली", "में", "रैली", "की", "।"]


def test_chinese_is_split_per_character():
    assert words("习近平访问北京。") == ["习", "近", "平", "访", "问", "北", "京", "。"]


def test_arabic():
    assert words("زار محمد القاهرة.") == ["زار", "محمد", "القاهرة", "."]


def test_empty_text():
    assert split_words("   ") == []
