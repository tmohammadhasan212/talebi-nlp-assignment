import unittest
from sentiment.text import canonical_key, normalize, tokenize


class TextTests(unittest.TestCase):
    def test_persian_variants_diacritics_and_zwnj(self):
        self.assertEqual(normalize('  كِتاب\u200cهاي يكي  '), 'کتاب های یکی')
        self.assertEqual(canonical_key('كِتاب\u200cها'), canonical_key('کتاب ها'))

    def test_negation_policies(self):
        text = 'این غذا خوب نیست و من راضی نبودم نه'
        self.assertIn('نیست', tokenize(text))
        self.assertIn('نه', tokenize(text))
        self.assertNotIn('نیست', tokenize(text, stopwords='all'))
        self.assertNotIn('نه', tokenize(text, stopwords='all'))
        self.assertIn('این', tokenize(text, stopwords='none'))
        self.assertNotIn('این', tokenize(text))

    def test_emotion_signals(self):
        self.assertEqual(tokenize('خوب!!! بد؟؟ 😡 :) :D <3', stopwords='none', stemming=False), ['خوب', '!', 'بد', '?', '😡', ':)', ':d', '<3'])

    def test_conservative_stem(self):
        self.assertEqual(tokenize('ساندویچها کتابهای تنها', stopwords='none'), ['ساندویچ', 'کتاب', 'تنها'])
        self.assertEqual(tokenize('کتابها', stemming=False), ['کتابها'])
        self.assertEqual(tokenize('كِتاب', normalization=False), ['ك', 'تاب'])

    def test_invalid_policy(self):
        with self.assertRaises(ValueError):
            tokenize('متن', stopwords='unknown')
