import unittest
from dmbind.generator import generate_dataset
from dmbind.validation import validate_rows

class CoreTests(unittest.TestCase):
    def setUp(self): self.rows=generate_dataset(8,20260816,"### END OF HISTORIES ###","v1_base",6)
    def test_valid(self): self.assertEqual(validate_rows(self.rows),[])
    def test_size(self): self.assertEqual(len(self.rows),8*3*2)
    def test_query_after_options(self):
        for r in self.rows:
            p=r["prompt_text"]; self.assertLess(p.index("Option A:"),p.index("Queried identity:")); self.assertLess(p.index("Option B:"),p.index("Queried identity:"))

if __name__=="__main__": unittest.main()
